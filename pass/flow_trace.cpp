module tileir.pass.cost_model;

import std;

namespace tileir {
namespace {

uint64_t val_numel(const KernelIR& ir, ValId v) noexcept {
  if (v == kInvalidVal || v >= ir.values.size()) return 1;
  const Shape& sh = ir.values[v].type.shape;
  if (sh.empty()) return 1;
  uint64_t n = shape_numel(sh);
  return n > 0 ? n : 1;
}

bool val_is_tile(const KernelIR& ir, ValId v) noexcept {
  if (v == kInvalidVal || v >= ir.values.size()) return false;
  return ir.values[v].type.is_tile();
}

std::optional<int32_t> try_const_i32(const KernelIR& ir, ValId v) noexcept {
  if (v == kInvalidVal || v >= ir.values.size()) return std::nullopt;
  OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return std::nullopt;
  const Op& op = ir.ops[def];
  if (op.is<ConstI32Op>() && op.as<ConstI32Op>().scalar_idx < 0) {
    return op.as<ConstI32Op>().value;
  }
  return std::nullopt;
}

uint64_t resolve_trip_count(const KernelIR& ir, const ForOp& fop) noexcept {
  int32_t step = std::max(1, fop.step);
  int32_t ub = fop.ub;
  if (fop.ub_val != kInvalidVal) {
    if (auto c = try_const_i32(ir, fop.ub_val)) {
      ub = *c;
    } else if (ub <= fop.lb) {
      // Dynamic upper bound with no static upper hint: conservative fallback.
      return 64;
    }
  }
  if (ub <= fop.lb) return 1;
  return static_cast<uint64_t>((ub - fop.lb + step - 1) / step);
}

DType trace_storage_dtype(const KernelIR& ir, ValId v, int depth = 0) noexcept {
  if (v == kInvalidVal || v >= ir.values.size() || depth > 4) return DType::F32;
  OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return ir.values[v].type.storage_dtype;
  const Op& op = ir.ops[def];
  if (op.is<LoadOp>()) {
    uint32_t pidx = op.as<LoadOp>().param_idx;
    if (pidx < ir.params.size()) return ir.params[pidx].storage_dtype;
  } else if (op.is<CastOpNode>()) {
    return trace_storage_dtype(ir, op.as<CastOpNode>().input, depth + 1);
  } else if (op.is<ElemOpNode>() && !op.as<ElemOpNode>().inputs.empty()) {
    return trace_storage_dtype(ir, op.as<ElemOpNode>().inputs[0], depth + 1);
  }
  return ir.values[v].type.storage_dtype;
}

DType narrower_float_dtype(DType a, DType b) noexcept {
  auto rank = [](DType dt) -> int {
    if (dt == DType::F16 || dt == DType::BF16) return 1;
    return 2;
  };
  return rank(a) <= rank(b) ? a : b;
}

struct LivenessTable {
  std::vector<uint32_t> def_pos;
  std::vector<uint32_t> last_use;
  std::vector<uint32_t> op_pos;
};

LivenessTable build_liveness_table(const KernelIR& ir, RegionId root_rid) {
  LivenessTable lt;
  lt.def_pos.assign(ir.values.size(), 0);
  lt.last_use.assign(ir.values.size(), 0);
  lt.op_pos.assign(ir.ops.size(), 0);
  uint32_t cursor = 1;

  auto walk = [&](auto&& self, RegionId rid) -> std::pair<uint32_t, uint32_t> {
    if (rid >= ir.regions.size()) return {cursor, cursor};
    uint32_t start = cursor;
    std::vector<ValId> region_uses;
    for (OpId oid : ir.regions[rid].ops) {
      const Op& op = ir.ops[oid];
      if (op.erased) continue;
      uint32_t pos = cursor++;
      lt.op_pos[oid] = pos;
      for_each_def(op, [&](ValId v) {
        if (v < lt.def_pos.size()) {
          lt.def_pos[v] = pos;
          if (lt.last_use[v] < pos) lt.last_use[v] = pos;
        }
      });
      for_each_use(op, [&](ValId v) {
        if (v < lt.last_use.size()) {
          if (lt.last_use[v] < pos) lt.last_use[v] = pos;
          region_uses.push_back(v);
        }
      });
      if (op.is<ForOp>()) {
        auto [f_start, f_end] = self(self, op.as<ForOp>().body);
        // Any value defined outside the loop and used inside must stay live until loop exit.
        for (ValId v : op.as<ForOp>().iter_args) {
          if (v < lt.last_use.size() && lt.last_use[v] < f_end) lt.last_use[v] = f_end;
        }
        // Extend outer values used inside the loop body.
        for (ValId v = 0; v < lt.def_pos.size(); ++v) {
          if (lt.def_pos[v] > 0 && lt.def_pos[v] < f_start &&
              lt.last_use[v] >= f_start && lt.last_use[v] < f_end) {
            lt.last_use[v] = f_end;
          }
        }
      } else if (op.is<MapOp>()) {
        self(self, op.as<MapOp>().body);
      }
    }
    return {start, cursor};
  };

  walk(walk, root_rid);
  return lt;
}

AccessPattern classify_mem_pattern(const std::vector<AffineStride>& strides_tbl,
                                   bool is_2d_tile, const Strides& op_strides,
                                   ValId offset_val, size_t inner_dim,
                                   int32_t& out_inner_stride) noexcept {
  if (is_2d_tile) {
    int32_t st = op_strides.size() >= 2 ? op_strides[1] : 1;
    out_inner_stride = st;
    if (st == 1) return AccessPattern::Coalesced;
    if (st == 0) return AccessPattern::Broadcast;
    return AccessPattern::Strided;
  }
  if (offset_val != kInvalidVal && offset_val < strides_tbl.size()) {
    const AffineStride& as = strides_tbl[offset_val];
    if (as.is_unit()) {
      out_inner_stride = 1;
      return AccessPattern::Coalesced;
    }
    if (as.is_uniform()) {
      out_inner_stride = 0;
      return AccessPattern::Broadcast;
    }
    if (as.is_affine) {
      out_inner_stride = as.stride;
      return AccessPattern::Strided;
    }
    out_inner_stride = 0;
    return AccessPattern::Irregular;
  }
  int32_t st = inner_dim < op_strides.size() ? op_strides[inner_dim] : 0;
  out_inner_stride = st;
  if (st == 1) return AccessPattern::Coalesced;
  if (st == 0) return AccessPattern::Broadcast;
  return AccessPattern::Strided;
}

void aggregate_loop_flow(const LoopFlow& lf, uint64_t mult, FlowTrace& out) noexcept {
  const uint64_t m = mult * std::max<uint64_t>(1, lf.trip_count);
  out.total_vec_flops_per_pt += lf.vec_flops * m;
  out.total_sfu_ops_per_pt += lf.sfu_ops * m;
  out.total_tensor_flops_per_pt += lf.tensor_flops * m;
  out.total_reduce_elems_per_pt += lf.reduce_elems * m;
  for (const auto& ma : lf.mem_accesses) {
    const uint64_t bytes = ma.bytes_per_exec * m;
    if (ma.is_write) {
      out.total_mem_write_bytes_per_pt += bytes;
    } else {
      out.total_mem_read_bytes_per_pt += bytes;
    }
    if (ma.pattern == AccessPattern::Strided || ma.pattern == AccessPattern::Irregular) {
      out.uncoalesced_mem_bytes_per_pt += bytes;
    }
  }
  for (const auto& sub : lf.sub_loops) {
    aggregate_loop_flow(sub, m, out);
  }
}

}  // namespace

FlowTrace trace_compute_flow(const KernelIR& ir) {
  FlowTrace trace;
  trace.static_local_bytes = ir.local_bytes;

  // 1. Global buffer footprint
  for (const auto& p : ir.params) {
    if (p.space != MemSpace::Global) continue;
    ++trace.num_global_params;
    uint64_t n = shape_numel(p.shape);
    if (n == 0) n = 1;
    trace.total_global_footprint_bytes += n * dtype_bytes(p.storage_dtype);
  }

  // 2. Locate root MapOp (if any)
  RegionId body_rid = ir.root_region;
  for (OpId oid : ir.regions[ir.root_region].ops) {
    const Op& op = ir.ops[oid];
    if (!op.erased && op.is<MapOp>()) {
      const MapOp& mop = op.as<MapOp>();
      body_rid = mop.body;
      trace.grid_points = 1;
      for (const DimSpec& d : mop.grid) {
        int32_t dim_v = std::max(1, d.max_val);
        trace.grid_dims.push_back(dim_v);
        trace.grid_points *= static_cast<uint64_t>(dim_v);
      }
      break;
    }
  }
  if (trace.grid_dims.empty()) {
    trace.grid_dims.push_back(1);
    trace.grid_points = 1;
  }

  const size_t inner_dim = trace.grid_dims.size() - 1;
  const std::vector<AffineStride> strides_tbl = analyze_region_strides(ir, body_rid, inner_dim);
  const LivenessTable lt = build_liveness_table(ir, body_rid);

  // 3. Single-pass hierarchical trace + O(N) live-set pressure
  uint64_t cur_tile_elems = 0;
  uint32_t cur_scalars = 0;
  std::vector<uint8_t> val_live(ir.values.size(), 0);

  auto mark_def = [&](ValId v) {
    if (v == kInvalidVal || v >= ir.values.size() || val_live[v]) return;
    val_live[v] = 1;
    if (val_is_tile(ir, v)) {
      cur_tile_elems += val_numel(ir, v);
      trace.peak_live_tile_elems = std::max(trace.peak_live_tile_elems, cur_tile_elems);
    } else {
      ++cur_scalars;
      trace.peak_live_scalar_vals = std::max(trace.peak_live_scalar_vals, cur_scalars);
    }
  };

  auto expire_uses_at = [&](const Op& op, uint32_t pos) {
    for_each_use(op, [&](ValId v) {
      if (v < val_live.size() && val_live[v] && lt.last_use[v] <= pos) {
        val_live[v] = 0;
        if (val_is_tile(ir, v)) {
          uint64_t n = val_numel(ir, v);
          cur_tile_elems = (cur_tile_elems >= n) ? (cur_tile_elems - n) : 0;
        } else {
          cur_scalars = (cur_scalars > 0) ? (cur_scalars - 1) : 0;
        }
      }
    });
  };

  auto trace_region = [&](auto&& self, RegionId rid, uint64_t outer_trip_mult) -> LoopFlow {
    LoopFlow lf;
    if (rid >= ir.regions.size()) return lf;

    for (OpId oid : ir.regions[rid].ops) {
      const Op& op = ir.ops[oid];
      if (op.erased) continue;
      const uint32_t pos = lt.op_pos[oid];

      std::visit([&](const auto& p) {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, LoadOp>) {
          if (p.param_idx < ir.params.size() && ir.params[p.param_idx].space == MemSpace::Global) {
            MemAccessFlow ma;
            ma.param_idx = p.param_idx;
            ma.is_write = false;
            ma.storage_dtype = ir.params[p.param_idx].storage_dtype;
            ma.is_2d_tile = (p.tile_shape.size() == 2);
            ma.has_bounds_mask = (p.bound_r != kInvalidVal || p.bound_c != kInvalidVal || p.static_bound_r > 0 || p.static_bound_c > 0 ||
                                  p.mask_val != kInvalidVal);
            if (ma.is_2d_tile) {
              ma.tile_r = static_cast<uint32_t>(std::max(1, p.tile_shape[0]));
              ma.tile_c = static_cast<uint32_t>(std::max(1, p.tile_shape[1]));
              trace.has_2d_tiles = true;
            }
            ma.bytes_per_exec = static_cast<uint64_t>(ma.tile_r) * ma.tile_c *
                                dtype_bytes(ma.storage_dtype);
            ma.pattern = classify_mem_pattern(strides_tbl, ma.is_2d_tile, p.strides,
                                              p.offset_val, inner_dim, ma.inner_stride);
            lf.mem_accesses.push_back(ma);
          }
          mark_def(p.output);
        } else if constexpr (std::is_same_v<T, StoreOp>) {
          if (p.param_idx < ir.params.size() && ir.params[p.param_idx].space == MemSpace::Global) {
            MemAccessFlow ma;
            ma.param_idx = p.param_idx;
            ma.is_write = true;
            ma.storage_dtype = ir.params[p.param_idx].storage_dtype;
            ma.is_2d_tile = (p.tile_shape.size() == 2);
            ma.has_bounds_mask = (p.bound_r != kInvalidVal || p.bound_c != kInvalidVal || p.static_bound_r > 0 || p.static_bound_c > 0 ||
                                  p.mask_val != kInvalidVal);
            if (ma.is_2d_tile) {
              ma.tile_r = static_cast<uint32_t>(std::max(1, p.tile_shape[0]));
              ma.tile_c = static_cast<uint32_t>(std::max(1, p.tile_shape[1]));
              trace.has_2d_tiles = true;
              trace.work_tile_m = std::max(trace.work_tile_m, ma.tile_r);
              trace.work_tile_n = std::max(trace.work_tile_n, ma.tile_c);
            }
            ma.bytes_per_exec = static_cast<uint64_t>(ma.tile_r) * ma.tile_c *
                                dtype_bytes(ma.storage_dtype);
            ma.pattern = classify_mem_pattern(strides_tbl, ma.is_2d_tile, p.strides,
                                              p.offset_val, inner_dim, ma.inner_stride);
            lf.mem_accesses.push_back(ma);
          }
        } else if constexpr (std::is_same_v<T, AtomicRmwOp>) {
          trace.has_atomic = true;
          if (p.param_idx < ir.params.size() && ir.params[p.param_idx].space == MemSpace::Global) {
            MemAccessFlow ma;
            ma.param_idx = p.param_idx;
            ma.is_write = true;
            ma.is_atomic = true;
            ma.storage_dtype = ir.params[p.param_idx].storage_dtype;
            ma.bytes_per_exec = dtype_bytes(ma.storage_dtype);
            ma.pattern = AccessPattern::Irregular;
            lf.mem_accesses.push_back(ma);
          }
        } else if constexpr (std::is_same_v<T, ElemOpNode>) {
          const uint64_t n = val_numel(ir, p.output);
          if (p.op == ElemOp::Div || p.op == ElemOp::Sqrt || is_transcendental_elem_op(p.op)) {
            lf.sfu_ops += n;
          } else if (p.op == ElemOp::Fma || p.op == ElemOp::Fms || p.op == ElemOp::Fnma) {
            lf.vec_flops += 2 * n;
          } else {
            lf.vec_flops += n;
          }
          mark_def(p.output);
        } else if constexpr (std::is_same_v<T, IntElemOpNode>) {
          lf.vec_flops += val_numel(ir, p.output);
          mark_def(p.output);
        } else if constexpr (std::is_same_v<T, CastOpNode>) {
          lf.vec_flops += val_numel(ir, p.output);
          mark_def(p.output);
        } else if constexpr (std::is_same_v<T, ReduceOpNode>) {
          trace.has_reduce = true;
          lf.reduce_elems += val_numel(ir, p.input);
          mark_def(p.output);
        } else if constexpr (std::is_same_v<T, DotOpNode>) {
          trace.has_dot = true;
          trace.has_2d_tiles = true;
          DotFlow df;
          const Shape& ls = ir.values[p.lhs].type.shape;
          const Shape& rs = ir.values[p.rhs].type.shape;
          if (ls.size() == 2 && rs.size() == 2) {
            df.tile_m = static_cast<uint32_t>(std::max(1, p.trans_a ? ls[1] : ls[0]));
            df.tile_k = static_cast<uint32_t>(std::max(1, p.trans_a ? ls[0] : ls[1]));
            df.tile_n = static_cast<uint32_t>(std::max(1, p.trans_b ? rs[0] : rs[1]));
          }
          df.lhs_storage = trace_storage_dtype(ir, p.lhs);
          df.rhs_storage = trace_storage_dtype(ir, p.rhs);
          df.flops = 2ull * df.tile_m * df.tile_n * df.tile_k;
          lf.tensor_flops += df.flops;
          lf.dots.push_back(df);

          trace.work_tile_m = std::max(trace.work_tile_m, df.tile_m);
          trace.work_tile_n = std::max(trace.work_tile_n, df.tile_n);
          trace.problem_k = std::max(trace.problem_k, outer_trip_mult * df.tile_k);
          DType dt = narrower_float_dtype(df.lhs_storage, df.rhs_storage);
          trace.dot_operand_dtype = narrower_float_dtype(trace.dot_operand_dtype, dt);
          mark_def(p.output);
        } else if constexpr (std::is_same_v<T, BarrierOp>) {
          ++lf.sync_count;
        } else if constexpr (std::is_same_v<T, ForOp>) {
          for (ValId v : p.iter_args) mark_def(v);
          if (p.lb == 0 && p.ub > 0 && p.step > 1 && p.ub_val == kInvalidVal) {
            trace.problem_k = std::max<uint64_t>(trace.problem_k, static_cast<uint64_t>(p.ub));
          }
          const uint64_t trips = resolve_trip_count(ir, p);
          LoopFlow sub = self(self, p.body, outer_trip_mult * trips);
          sub.lb = p.lb;
          sub.ub = p.ub;
          sub.step = std::max(1, p.step);
          sub.trip_count = trips;
          lf.sub_loops.push_back(std::move(sub));
          for (ValId v : p.outputs) mark_def(v);
        } else if constexpr (std::is_same_v<T, IndexOp> || std::is_same_v<T, ConstF32Op> ||
                             std::is_same_v<T, ConstI32Op>) {
          mark_def(p.output);
        }
      }, op.payload);

      expire_uses_at(op, pos);
    }
    return lf;
  };

  trace.body = trace_region(trace_region, body_rid, 1);
  aggregate_loop_flow(trace.body, 1, trace);

  // Infer problem M, N from grid * work_tile (clamping padded tail tiles against 2D output param shape)
  if (trace.grid_dims.size() >= 2) {
    const size_t n_dims = trace.grid_dims.size();
    trace.problem_m = static_cast<uint64_t>(trace.grid_dims[n_dims - 2]) * trace.work_tile_m;
    trace.problem_n = static_cast<uint64_t>(trace.grid_dims[n_dims - 1]) * trace.work_tile_n;
  } else {
    trace.problem_m = static_cast<uint64_t>(trace.grid_dims[0]) * trace.work_tile_m;
    trace.problem_n = trace.work_tile_n;
  }
  if (trace.has_2d_tiles) {
    for (const auto& ma : trace.body.mem_accesses) {
      if (ma.is_write && ma.is_2d_tile && ma.param_idx < ir.params.size()) {
        const Shape& ps = ir.params[ma.param_idx].shape;
        if (ps.size() >= 2) {
          const uint64_t pm = static_cast<uint64_t>(std::max(1, ps[ps.size() - 2]));
          const uint64_t pn = static_cast<uint64_t>(std::max(1, ps[ps.size() - 1]));
          if (pm <= trace.problem_m) trace.problem_m = pm;
          if (pn <= trace.problem_n) trace.problem_n = pn;
          break;
        }
      }
    }
  }

  return trace;
}

}  // namespace tileir
