module tileir.pass;

import std;

namespace tileir {
namespace {

constexpr int32_t kUnresolvedAxis = -2;
constexpr int32_t kUnitAxis = -1;

inline int32_t ceil_div_i32(int32_t a, int32_t b) noexcept {
  return (b <= 0) ? 1 : ((a + b - 1) / b);
}

struct AxisInfo {
  bool is_loop = false;
  bool retilable = false;
  SmallVec<OpId, 4> for_oids;
  int32_t old_tile = 1;
  int32_t extent = -1;
};

struct TileAxes {
  int32_t r = kUnresolvedAxis;
  int32_t c = kUnresolvedAxis;
};

struct DiscoveredAxes {
  OpId map_oid = kInvalidOp;
  int32_t num_spatial = 0;
  std::vector<AxisInfo> axes;
  std::vector<int32_t> coord_axis;  // per ValId
  std::vector<TileAxes> val_axes;   // per ValId
  bool has_unstructured_2d_mem = false;
};

bool discover_axes(const KernelIR& ir, DiscoveredAxes& out) {
  // 1. Locate single root MapOp.
  for (OpId oid : ir.regions[ir.root_region].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    if (op.is<MapOp>()) {
      if (out.map_oid != kInvalidOp) return false;
      out.map_oid = oid;
    }
  }
  if (out.map_oid == kInvalidOp) return false;

  const MapOp& mop = ir.ops[out.map_oid].as<MapOp>();
  out.num_spatial = static_cast<int32_t>(mop.grid.size());
  out.axes.resize(static_cast<size_t>(out.num_spatial));
  for (int32_t d = 0; d < out.num_spatial; ++d) {
    out.axes[d].is_loop = false;
    out.axes[d].retilable = (mop.grid[d].sym_id < 0 && mop.grid[d].max_val > 0);
    out.axes[d].old_tile = 0;  // discovered from IndexOp
  }

  // 2. Discover direct child ForOps (all direct child loops sit at dim_idx = num_spatial).
  // Group sibling ForOps sharing (lb=0, ub, step) under the same loop axis so multi-pass
  // fused reductions (RMSNorm, LayerNorm, Online Softmax) retile atomically together.
  AxisInfo loop_ai;
  bool saw_loop = false;
  for (OpId oid : ir.regions[mop.body].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased || !op.is<ForOp>()) continue;
    const auto& fop = op.as<ForOp>();
    const bool ok = (fop.lb == 0 && fop.ub > 0 && fop.step > 0 && fop.ub_val == kInvalidVal);
    if (!saw_loop) {
      saw_loop = true;
      loop_ai.is_loop = true;
      loop_ai.old_tile = fop.step;
      loop_ai.extent = fop.ub;
      loop_ai.retilable = ok;
      loop_ai.for_oids.push_back(oid);
    } else {
      if (!ok || fop.ub != loop_ai.extent || fop.step != loop_ai.old_tile) {
        loop_ai.retilable = false;
      }
      loop_ai.for_oids.push_back(oid);
    }
  }
  if (saw_loop) out.axes.push_back(loop_ai);
  const int32_t num_axes = static_cast<int32_t>(out.axes.size());

  // 3. Tag IndexOp outputs and discover spatial old_tile scales.
  out.coord_axis.assign(ir.values.size(), kUnresolvedAxis);
  for (const Op& op : ir.ops) {
    if (op.erased || !op.is<IndexOp>()) continue;
    const auto& idx = op.as<IndexOp>();
    if (idx.dim_idx < 0 || idx.dim_idx >= num_axes) continue;
    AxisInfo& ai = out.axes[idx.dim_idx];
    if (!ai.is_loop) {
      if (idx.scale > 1) {
        if (ai.old_tile == 0) {
          ai.old_tile = idx.scale;
        } else if (ai.old_tile != idx.scale) {
          ai.retilable = false;
        }
        out.coord_axis[idx.output] = idx.dim_idx;
      }
    } else if (idx.scale == 1) {
      out.coord_axis[idx.output] = idx.dim_idx;
    }
  }
  for (int32_t d = 0; d < out.num_spatial; ++d) {
    if (out.axes[d].old_tile <= 1) {
      out.axes[d].old_tile = 1;
      out.axes[d].retilable = false;  // untiled axis (e.g. batch dim)
    }
  }

  // 4. Seed 2D tile Value axis tags and exact logical extents from structured LoadOp/StoreOp.
  out.val_axes.assign(ir.values.size(), TileAxes{});
  auto merge_axis = [&](ValId v, int32_t r, int32_t c) -> bool {
    if (v == kInvalidVal || v >= out.val_axes.size() || !ir.values[v].type.is_tile()) return false;
    bool ch = false;
    if (out.val_axes[v].r == kUnresolvedAxis && r != kUnresolvedAxis) {
      out.val_axes[v].r = r;
      ch = true;
    }
    if (out.val_axes[v].c == kUnresolvedAxis && c != kUnresolvedAxis) {
      out.val_axes[v].c = c;
      ch = true;
    }
    return ch;
  };

  auto record_extent = [&](int32_t axis, int32_t static_bound) {
    if (axis < 0 || axis >= out.num_spatial || static_bound <= 0) return;
    AxisInfo& ai = out.axes[axis];
    if (ai.extent < 0) {
      ai.extent = static_bound;
    } else if (ai.extent != static_bound) {
      ai.retilable = false;
    }
  };

  for (const Op& op : ir.ops) {
    if (op.erased) continue;
    if (op.is<LoadOp>()) {
      const auto& lo = op.as<LoadOp>();
      if (lo.tile_shape.size() != 2) continue;
      if (!lo.coord_addr) {
        out.has_unstructured_2d_mem = true;
        continue;
      }
      int32_t dr = (lo.tile_shape[0] == 1)
                       ? kUnitAxis
                       : ((lo.coord_r < out.coord_axis.size()) ? out.coord_axis[lo.coord_r]
                                                               : kUnresolvedAxis);
      int32_t dc = (lo.tile_shape[1] == 1)
                       ? kUnitAxis
                       : ((lo.coord_c < out.coord_axis.size()) ? out.coord_axis[lo.coord_c]
                                                               : kUnresolvedAxis);
      merge_axis(lo.output, dr, dc);
      record_extent(dr, lo.static_bound_r);
      record_extent(dc, lo.static_bound_c);
    } else if (op.is<StoreOp>()) {
      const auto& so = op.as<StoreOp>();
      if (so.tile_shape.size() != 2) continue;
      if (!so.coord_addr) {
        out.has_unstructured_2d_mem = true;
        continue;
      }
      int32_t dr = (so.tile_shape[0] == 1)
                       ? kUnitAxis
                       : ((so.coord_r < out.coord_axis.size()) ? out.coord_axis[so.coord_r]
                                                               : kUnresolvedAxis);
      int32_t dc = (so.tile_shape[1] == 1)
                       ? kUnitAxis
                       : ((so.coord_c < out.coord_axis.size()) ? out.coord_axis[so.coord_c]
                                                               : kUnresolvedAxis);
      merge_axis(so.value, dr, dc);
      record_extent(dr, so.static_bound_r);
      record_extent(dc, so.static_bound_c);
    }
  }

  // Fill exact extents for spatial axes that had no static bounds (exact grid multiple).
  for (int32_t d = 0; d < out.num_spatial; ++d) {
    AxisInfo& ai = out.axes[d];
    if (!ai.retilable) continue;
    if (ai.extent < 0) {
      ai.extent = mop.grid[d].max_val * ai.old_tile;
    }
    if (ceil_div_i32(ai.extent, ai.old_tile) != mop.grid[d].max_val) {
      ai.retilable = false;
    }
  }

  // Build parent ForOp map for YieldOp propagation.
  std::vector<OpId> region_for_op(ir.regions.size(), kInvalidOp);
  for (OpId oid = 0; oid < ir.ops.size(); ++oid) {
    if (!ir.ops[oid].erased && ir.ops[oid].is<ForOp>()) {
      region_for_op[ir.ops[oid].as<ForOp>().body] = oid;
    }
  }

  // 5. Relational fixed-point propagation across all tile-producing/consuming ops.
  for (int iter = 0; iter < 8; ++iter) {
    bool progress = false;
    for (const Op& op : ir.ops) {
      if (op.erased) continue;
      if (op.is<CastOpNode>()) {
        const auto& c = op.as<CastOpNode>();
        progress |= merge_axis(c.output, out.val_axes[c.input].r, out.val_axes[c.input].c);
        progress |= merge_axis(c.input, out.val_axes[c.output].r, out.val_axes[c.output].c);
      } else if (op.is<ElemOpNode>()) {
        const auto& e = op.as<ElemOpNode>();
        int32_t rr = out.val_axes[e.output].r;
        int32_t cc = out.val_axes[e.output].c;
        if (ir.values[e.output].type.is_tile()) {
          if (ir.values[e.output].type.shape[0] == 1) rr = kUnitAxis;
          if (ir.values[e.output].type.shape[1] == 1) cc = kUnitAxis;
        }
        for (ValId in : e.inputs) {
          if (in < out.val_axes.size() && ir.values[in].type.is_tile()) {
            if (rr == kUnresolvedAxis && out.val_axes[in].r != kUnitAxis) rr = out.val_axes[in].r;
            if (cc == kUnresolvedAxis && out.val_axes[in].c != kUnitAxis) cc = out.val_axes[in].c;
          }
        }
        progress |= merge_axis(e.output, rr, cc);
        for (ValId in : e.inputs) {
          if (in < out.val_axes.size() && ir.values[in].type.is_tile()) {
            int32_t ir_r = (ir.values[in].type.shape[0] == 1) ? kUnitAxis : rr;
            int32_t ir_c = (ir.values[in].type.shape[1] == 1) ? kUnitAxis : cc;
            progress |= merge_axis(in, ir_r, ir_c);
          }
        }
      } else if (op.is<DotOpNode>()) {
        const auto& d = op.as<DotOpNode>();
        int32_t m_ax = out.val_axes[d.output].r;
        int32_t n_ax = out.val_axes[d.output].c;
        if (d.acc != kInvalidVal) {
          if (m_ax == kUnresolvedAxis) m_ax = out.val_axes[d.acc].r;
          if (n_ax == kUnresolvedAxis) n_ax = out.val_axes[d.acc].c;
        }
        int32_t lhs_m = d.trans_a ? out.val_axes[d.lhs].c : out.val_axes[d.lhs].r;
        int32_t lhs_k = d.trans_a ? out.val_axes[d.lhs].r : out.val_axes[d.lhs].c;
        int32_t rhs_k = d.trans_b ? out.val_axes[d.rhs].c : out.val_axes[d.rhs].r;
        int32_t rhs_n = d.trans_b ? out.val_axes[d.rhs].r : out.val_axes[d.rhs].c;
        if (m_ax == kUnresolvedAxis) m_ax = lhs_m;
        if (n_ax == kUnresolvedAxis) n_ax = rhs_n;
        int32_t k_ax = (lhs_k != kUnresolvedAxis) ? lhs_k : rhs_k;

        progress |= merge_axis(d.output, m_ax, n_ax);
        if (d.acc != kInvalidVal) progress |= merge_axis(d.acc, m_ax, n_ax);
        progress |= merge_axis(d.lhs, d.trans_a ? k_ax : m_ax, d.trans_a ? m_ax : k_ax);
        progress |= merge_axis(d.rhs, d.trans_b ? n_ax : k_ax, d.trans_b ? k_ax : n_ax);
      } else if (op.is<ReduceOpNode>()) {
        const auto& r = op.as<ReduceOpNode>();
        if (ir.values[r.input].type.is_tile() && ir.values[r.output].type.is_tile()) {
          if (r.axis == 0) {
            int32_t c_ax = (out.val_axes[r.input].c != kUnresolvedAxis) ? out.val_axes[r.input].c
                                                                        : out.val_axes[r.output].c;
            progress |= merge_axis(r.output, kUnitAxis, c_ax);
            progress |= merge_axis(r.input, out.val_axes[r.input].r, c_ax);
          } else if (r.axis == 1) {
            int32_t r_ax = (out.val_axes[r.input].r != kUnresolvedAxis) ? out.val_axes[r.input].r
                                                                        : out.val_axes[r.output].r;
            progress |= merge_axis(r.output, r_ax, kUnitAxis);
            progress |= merge_axis(r.input, r_ax, out.val_axes[r.input].c);
          }
        }
      } else if (op.is<ForOp>()) {
        const auto& f = op.as<ForOp>();
        for (size_t i = 0; i < f.iter_args.size(); ++i) {
          ValId ia = f.iter_args[i];
          ValId iv = (i < f.init_args.size()) ? f.init_args[i] : kInvalidVal;
          ValId ov = (i < f.outputs.size()) ? f.outputs[i] : kInvalidVal;
          int32_t rr = out.val_axes[ia].r, cc = out.val_axes[ia].c;
          if (iv < out.val_axes.size()) {
            if (rr == kUnresolvedAxis) rr = out.val_axes[iv].r;
            if (cc == kUnresolvedAxis) cc = out.val_axes[iv].c;
          }
          if (ov < out.val_axes.size()) {
            if (rr == kUnresolvedAxis) rr = out.val_axes[ov].r;
            if (cc == kUnresolvedAxis) cc = out.val_axes[ov].c;
          }
          progress |= merge_axis(ia, rr, cc);
          progress |= merge_axis(iv, rr, cc);
          progress |= merge_axis(ov, rr, cc);
        }
      } else if (op.is<YieldOp>()) {
        OpId f_oid = (op.parent_region < region_for_op.size()) ? region_for_op[op.parent_region]
                                                               : kInvalidOp;
        if (f_oid != kInvalidOp) {
          const auto& f = ir.ops[f_oid].as<ForOp>();
          const auto& y = op.as<YieldOp>();
          for (size_t i = 0; i < y.values.size() && i < f.iter_args.size(); ++i) {
            ValId yv = y.values[i];
            ValId ia = f.iter_args[i];
            progress |= merge_axis(yv, out.val_axes[ia].r, out.val_axes[ia].c);
            progress |= merge_axis(ia, out.val_axes[yv].r, out.val_axes[yv].c);
          }
        }
      }
    }
    if (!progress) break;
  }

  return true;
}

int32_t resolve_axis_tile(int32_t ax, std::span<const int32_t> new_tiles) noexcept {
  if (ax == kUnitAxis) return 1;
  if (ax >= 0 && static_cast<size_t>(ax) < new_tiles.size()) return new_tiles[ax];
  return 0;
}

int32_t resolve_axis_bound(const KernelIR& ir, const MapOp& mop, int32_t ax,
                           ValId coord_val, int32_t prev_bound,
                           const std::vector<AxisInfo>& axes) noexcept {
  if (ax >= 0 && static_cast<size_t>(ax) < axes.size()) return axes[ax].extent;
  if (ax == kUnitAxis) {
    if (prev_bound > 0) return prev_bound;
    if (coord_val != kInvalidVal && coord_val < ir.values.size()) {
      OpId def = ir.values[coord_val].def_op;
      if (def != kInvalidOp && ir.ops[def].is<IndexOp>()) {
        const auto& idx = ir.ops[def].as<IndexOp>();
        if (idx.dim_idx >= 0 && static_cast<size_t>(idx.dim_idx) < mop.grid.size() &&
            idx.scale == 1 && mop.grid[idx.dim_idx].sym_id < 0 &&
            mop.grid[idx.dim_idx].max_val > 0) {
          return mop.grid[idx.dim_idx].max_val;
        }
      }
    }
    return 1;
  }
  return -1;
}

bool axis_needs_bound(int32_t ax, const std::vector<AxisInfo>& axes,
                      std::span<const int32_t> new_tiles) noexcept {
  if (ax < 0 || static_cast<size_t>(ax) >= axes.size()) return false;
  const int32_t nt = new_tiles[ax];
  const int32_t ext = axes[ax].extent;
  return ext > 0 && nt > 0 && (ext % nt) != 0;
}

Result<bool> apply_retile(KernelIR& ir, AnalysisManager& am, const DiscoveredAxes& da,
                          std::span<const int32_t> req_tiles) {
  const size_t n_axes = da.axes.size();
  std::vector<int32_t> new_tiles(n_axes);
  bool any_change = false;

  // Soundness: if an axis feeds a ReduceOpNode through fused prologue arithmetic (f(pad) != id),
  // introducing new out-of-bounds padded lanes would corrupt the reduction. Clamp to a divisor of extent.
  std::vector<bool> require_exact_div(n_axes, false);
  for (const Op& op : ir.ops) {
    if (op.erased || !op.is<ReduceOpNode>()) continue;
    const ValId in_v = op.as<ReduceOpNode>().input;
    if (in_v == kInvalidVal || in_v >= ir.values.size()) continue;
    const OpId def = ir.values[in_v].def_op;
    if (def != kInvalidOp && !ir.ops[def].is<LoadOp>()) {
      const auto t = da.val_axes[in_v];
      if (t.r >= 0 && static_cast<size_t>(t.r) < n_axes) require_exact_div[t.r] = true;
      if (t.c >= 0 && static_cast<size_t>(t.c) < n_axes) require_exact_div[t.c] = true;
    }
  }

  for (size_t a = 0; a < n_axes; ++a) {
    int32_t req = (a < req_tiles.size() && req_tiles[a] > 0) ? req_tiles[a] : da.axes[a].old_tile;
    if (req != da.axes[a].old_tile) {
      if (!da.axes[a].retilable || da.axes[a].extent <= 0) return false;
      req = std::min(req, da.axes[a].extent);
      if (require_exact_div[a] && (da.axes[a].extent % req) != 0) {
        int32_t best_div = da.axes[a].old_tile;
        for (int32_t d = req; d >= da.axes[a].old_tile; --d) {
          if ((da.axes[a].extent % d) == 0) {
            best_div = d;
            break;
          }
        }
        req = best_div;
      }
    }
    new_tiles[a] = req;
    if (new_tiles[a] != da.axes[a].old_tile) any_change = true;
  }
  if (!any_change) return false;
  if (da.has_unstructured_2d_mem) return false;

  // Every live 2D tile value must have resolved axes before mutating IR.
  for (size_t v = 0; v < ir.values.size(); ++v) {
    if (!ir.values[v].type.is_tile()) continue;
    OpId def = ir.values[v].def_op;
    if (def != kInvalidOp && ir.ops[def].erased) continue;
    if (da.val_axes[v].r == kUnresolvedAxis || da.val_axes[v].c == kUnresolvedAxis) {
      return false;
    }
  }

  // Commit retiling atomically.
  auto& mop = ir.ops[da.map_oid].as<MapOp>();
  for (int32_t a = 0; a < static_cast<int32_t>(n_axes); ++a) {
    if (new_tiles[a] == da.axes[a].old_tile) continue;
    if (!da.axes[a].is_loop) {
      mop.grid[a].max_val = ceil_div_i32(da.axes[a].extent, new_tiles[a]);
    } else {
      for (OpId foid : da.axes[a].for_oids) {
        ir.ops[foid].as<ForOp>().step = new_tiles[a];
      }
    }
  }

  for (size_t v = 0; v < ir.values.size(); ++v) {
    if (!ir.values[v].type.is_tile()) continue;
    OpId def = ir.values[v].def_op;
    if (def != kInvalidOp && ir.ops[def].erased) continue;
    ir.values[v].type.shape[0] = resolve_axis_tile(da.val_axes[v].r, new_tiles);
    ir.values[v].type.shape[1] = resolve_axis_tile(da.val_axes[v].c, new_tiles);
  }

  for (Op& op : ir.ops) {
    if (op.erased) continue;
    if (op.is<IndexOp>()) {
      auto& idx = op.as<IndexOp>();
      if (idx.dim_idx >= 0 && idx.dim_idx < da.num_spatial &&
          idx.scale == da.axes[idx.dim_idx].old_tile &&
          new_tiles[idx.dim_idx] != da.axes[idx.dim_idx].old_tile) {
        idx.scale = new_tiles[idx.dim_idx];
      }
    } else if (op.is<ConstF32Op>()) {
      auto& c = op.as<ConstF32Op>();
      if (c.tile_shape.size() == 2) {
        c.tile_shape[0] = resolve_axis_tile(da.val_axes[c.output].r, new_tiles);
        c.tile_shape[1] = resolve_axis_tile(da.val_axes[c.output].c, new_tiles);
      }
    } else if (op.is<ConstI32Op>()) {
      auto& c = op.as<ConstI32Op>();
      if (c.tile_shape.size() == 2) {
        c.tile_shape[0] = resolve_axis_tile(da.val_axes[c.output].r, new_tiles);
        c.tile_shape[1] = resolve_axis_tile(da.val_axes[c.output].c, new_tiles);
      }
    } else if (op.is<LoadOp>()) {
      auto& lo = op.as<LoadOp>();
      if (lo.tile_shape.size() == 2) {
        const auto t = da.val_axes[lo.output];
        lo.tile_shape[0] = resolve_axis_tile(t.r, new_tiles);
        lo.tile_shape[1] = resolve_axis_tile(t.c, new_tiles);
        if (lo.bound_r == kInvalidVal && lo.bound_c == kInvalidVal) {
          const bool need_b = axis_needs_bound(t.r, da.axes, new_tiles) ||
                              axis_needs_bound(t.c, da.axes, new_tiles);
          if (need_b) {
            lo.static_bound_r = resolve_axis_bound(ir, mop, t.r, lo.coord_r, lo.static_bound_r, da.axes);
            lo.static_bound_c = resolve_axis_bound(ir, mop, t.c, lo.coord_c, lo.static_bound_c, da.axes);
          } else {
            lo.static_bound_r = -1;
            lo.static_bound_c = -1;
          }
        }
      }
    } else if (op.is<StoreOp>()) {
      auto& so = op.as<StoreOp>();
      if (so.tile_shape.size() == 2) {
        const auto t = da.val_axes[so.value];
        so.tile_shape[0] = resolve_axis_tile(t.r, new_tiles);
        so.tile_shape[1] = resolve_axis_tile(t.c, new_tiles);
        if (so.bound_r == kInvalidVal && so.bound_c == kInvalidVal) {
          const bool need_b = axis_needs_bound(t.r, da.axes, new_tiles) ||
                              axis_needs_bound(t.c, da.axes, new_tiles);
          if (need_b) {
            so.static_bound_r = resolve_axis_bound(ir, mop, t.r, so.coord_r, so.static_bound_r, da.axes);
            so.static_bound_c = resolve_axis_bound(ir, mop, t.c, so.coord_c, so.static_bound_c, da.axes);
          } else {
            so.static_bound_r = -1;
            so.static_bound_c = -1;
          }
        }
      }
    }
  }

  am.invalidate_all();
  return true;
}

class RetilePass final : public IKernelPass {
 public:
  std::string_view name() const noexcept override { return "retile"; }

  Result<PassResult> run(KernelIR& ir, AnalysisManager& am) override {
    if (!ir.schedule.has_value()) return PassResult{false};
    const ScheduleConfig& cfg = *ir.schedule;
    if (cfg.block_m == 0 && cfg.block_n == 0 && cfg.block_k == 0) {
      return PassResult{false};
    }

    DiscoveredAxes da;
    if (!discover_axes(ir, da)) return PassResult{false};

    std::vector<int32_t> spatial_axes;
    std::vector<int32_t> loop_axes;
    for (int32_t a = 0; a < static_cast<int32_t>(da.axes.size()); ++a) {
      if (!da.axes[a].retilable) continue;
      if (da.axes[a].is_loop) loop_axes.push_back(a);
      else spatial_axes.push_back(a);
    }
    if (spatial_axes.empty() && loop_axes.empty()) return PassResult{false};

    std::vector<int32_t> targets(da.axes.size(), 0);
    if (spatial_axes.size() >= 2) {
      if (cfg.block_m > 0) {
        targets[spatial_axes[spatial_axes.size() - 2]] = static_cast<int32_t>(cfg.block_m);
      }
      if (cfg.block_n > 0) {
        targets[spatial_axes[spatial_axes.size() - 1]] = static_cast<int32_t>(cfg.block_n);
      }
    } else if (spatial_axes.size() == 1 && cfg.block_n > 0) {
      targets[spatial_axes[0]] = static_cast<int32_t>(cfg.block_n);
    }
    if (!loop_axes.empty() && cfg.block_k > 0) {
      targets[loop_axes[0]] = static_cast<int32_t>(cfg.block_k);
    }

    auto changed = apply_retile(ir, am, da, targets);
    if (!changed) return std::unexpected(changed.error());
    return PassResult{*changed};
  }
};

}  // namespace

Result<bool> retile_kernel(KernelIR& ir, AnalysisManager& am,
                           std::span<const int32_t> new_axis_tiles) {
  DiscoveredAxes da;
  if (!discover_axes(ir, da)) return false;
  return apply_retile(ir, am, da, new_axis_tiles);
}

std::unique_ptr<IKernelPass> make_retile_pass() {
  return std::make_unique<RetilePass>();
}

}  // namespace tileir
