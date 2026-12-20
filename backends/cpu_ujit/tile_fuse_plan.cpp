module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;
import :tile_fuse_internal;

namespace tileir::ujit_detail {

namespace {

bool is_pure_scalar_op(const KernelIR& ir, const Op& op) {
  if (op.is<IndexOp>()) return true;
  if (op.is<ConstF32Op>()) return !is_tile_val(ir, op.as<ConstF32Op>().output);
  if (op.is<ConstI32Op>()) return !is_tile_val(ir, op.as<ConstI32Op>().output);
  if (op.is<ElemOpNode>()) return !is_tile_val(ir, op.as<ElemOpNode>().output);
  if (op.is<IntElemOpNode>()) return !is_tile_val(ir, op.as<IntElemOpNode>().output);
  if (op.is<CastOpNode>()) return !is_tile_val(ir, op.as<CastOpNode>().output);
  return false;
}

bool get_clusterable_tile_op_dims(const EmitCtx& ctx, const Op& op, int32_t& tm, int32_t& tn) {
  const KernelIR& ir = ctx.ir;
  if (op.is<LoadOp>()) {
    const auto& p = op.as<LoadOp>();
    if (!is_tile_val(ir, p.output)) return false;
    const int32_t sc = p.strides.size() > 1 ? p.strides[1] : 1;
    const DType sdt = ir.params[p.param_idx].storage_dtype;
    if (sc != 1 || p.mask_val != kInvalidVal || !can_vec_load_dtype(sdt, ctx.has_f16c)) return false;
    std::tie(tm, tn) = fuse_tile_dims(ir.values[p.output].type.shape);
    return tm >= 1 && tn >= 1;
  }
  if (op.is<StoreOp>()) {
    const auto& p = op.as<StoreOp>();
    if (!is_tile_val(ir, p.value)) return false;
    const int32_t sc = p.strides.size() > 1 ? p.strides[1] : 1;
    const DType sdt = ir.params[p.param_idx].storage_dtype;
    if (sc != 1 || p.mask_val != kInvalidVal || !can_vec_store_dtype(sdt, ctx.has_f16c)) return false;
    std::tie(tm, tn) = fuse_tile_dims(ir.values[p.value].type.shape);
    return tm >= 1 && tn >= 1;
  }
  if (op.is<ElemOpNode>()) {
    const auto& p = op.as<ElemOpNode>();
    if (!is_tile_val(ir, p.output)) return false;
    std::tie(tm, tn) = fuse_tile_dims(ir.values[p.output].type.shape);
    return tm >= 1 && tn >= 1;
  }
  if (op.is<IntElemOpNode>()) {
    const auto& p = op.as<IntElemOpNode>();
    if (!is_tile_val(ir, p.output)) return false;
    if (p.op == IntOp::Div || p.op == IntOp::Mod) return false;
    if (p.op == IntOp::Shl || p.op == IntOp::Shr) {
      const OpId def = ir.values[p.inputs[1]].def_op;
      if (def == kInvalidOp || !ir.ops[def].is<ConstI32Op>() ||
          ir.ops[def].as<ConstI32Op>().scalar_idx >= 0) {
        return false;
      }
    }
    std::tie(tm, tn) = fuse_tile_dims(ir.values[p.output].type.shape);
    return tm >= 1 && tn >= 1;
  }
  if (op.is<CastOpNode>()) {
    const auto& p = op.as<CastOpNode>();
    if (!is_tile_val(ir, p.output) || !is_tile_val(ir, p.input)) return false;
    std::tie(tm, tn) = fuse_tile_dims(ir.values[p.output].type.shape);
    return tm >= 1 && tn >= 1;
  }
  if (op.is<ReduceOpNode>()) {
    const auto& p = op.as<ReduceOpNode>();
    if (!is_tile_val(ir, p.input)) return false;
    if (p.axis != -1 && p.axis != 1) return false;
    std::tie(tm, tn) = fuse_tile_dims(ir.values[p.input].type.shape);
    return tm >= 1 && tn >= 1;
  }
  return false;
}

}  // namespace

int32_t fuse_estimate_cluster_peak_live(const KernelIR& ir, const TileCluster& cl) {
  std::vector<int32_t> last_use(ir.values.size(), -1);
  std::vector<uint8_t> is_def(ir.values.size(), 0);
  for (size_t i = 0; i < cl.tile_ops.size(); ++i) {
    const OpId oid = cl.tile_ops[i];
    for_each_def(ir.ops[oid], [&](ValId v) {
      if (is_tile_val(ir, v)) is_def[v] = 1;
    });
    for_each_use(ir.ops[oid], [&](ValId v) {
      if (is_tile_val(ir, v) && is_def[v]) last_use[v] = static_cast<int32_t>(i);
    });
  }
  int32_t live = 0, peak = 1;
  for (size_t i = 0; i < cl.tile_ops.size(); ++i) {
    const OpId oid = cl.tile_ops[i];
    for_each_def(ir.ops[oid], [&](ValId v) {
      if (is_tile_val(ir, v)) ++live;
    });
    peak = std::max(peak, live);
    for_each_use(ir.ops[oid], [&](ValId v) {
      if (is_tile_val(ir, v) && is_def[v] && last_use[v] == static_cast<int32_t>(i)) {
        last_use[v] = -2;
        if (live > 0) --live;
      }
    });
  }
  return peak;
}

int32_t fuse_choose_acc_ways(const EmitCtx& ctx, int32_t tn, int32_t peak_live) {
  const int32_t n_vec = tn / ctx.vl;
  if (n_vec <= 1) return 1;
  if (ctx.is_avx512) return std::min<int32_t>(n_vec, 4);
  if (ctx.is_avx2) return std::min<int32_t>(n_vec, 2);
  return (peak_live <= 8) ? 2 : 1;
}

RegionTilePlan fuse_analyze_region_tile_clusters(
    const EmitCtx& ctx, RegionId rid, const std::vector<VerticalRedPromo>* promos) {
  const KernelIR& ir = ctx.ir;
  RegionTilePlan plan;
  const auto& r_ops = ir.regions[rid].ops;

  std::vector<uint8_t> skip_combine(ir.ops.size(), 0);
  std::vector<uint8_t> is_promo_red(ir.ops.size(), 0);
  if (promos != nullptr) {
    for (const auto& pr : *promos) {
      skip_combine[pr.combine_oid] = 1;
      is_promo_red[pr.reduce_oid] = 1;
    }
  }

  TileCluster cur;
  bool cur_open = false;
  std::vector<uint8_t> in_cur_defs(ir.values.size(), 0);
  std::vector<uint8_t> cur_red_defs(ir.values.size(), 0);
  std::vector<uint32_t> cur_stored_params;

  auto flush_cluster = [&]() {
    if (!cur_open) return;
    if (cur.tile_ops.size() >= 2 || cur.has_promoted_reduce) {
      size_t idx = plan.clusters.size();
      plan.clusters.push_back(std::move(cur));
      plan.items.push_back(PlanItem{true, kInvalidOp, idx});
      plan.has_any_cluster = true;
    } else {
      for (OpId oid : cur.pre_scalar_ops) plan.items.push_back(PlanItem{false, oid, 0});
      for (OpId oid : cur.tile_ops) plan.items.push_back(PlanItem{false, oid, 0});
    }
    cur = TileCluster{};
    cur_open = false;
    std::fill(in_cur_defs.begin(), in_cur_defs.end(), 0);
    std::fill(cur_red_defs.begin(), cur_red_defs.end(), 0);
    cur_stored_params.clear();
  };

  auto has_stored_param = [&](uint32_t pidx) {
    return std::find(cur_stored_params.begin(), cur_stored_params.end(), pidx) !=
           cur_stored_params.end();
  };

  for (OpId oid : r_ops) {
    const Op& op = ir.ops[oid];
    if (op.erased || skip_combine[oid]) continue;

    if (cur_open && is_pure_scalar_op(ir, op)) {
      bool deps_cur = false;
      for_each_use(op, [&](ValId v) {
        if (v < in_cur_defs.size() && in_cur_defs[v]) deps_cur = true;
      });
      if (!deps_cur) {
        cur.pre_scalar_ops.push_back(oid);
        continue;
      }
      flush_cluster();
      plan.items.push_back(PlanItem{false, oid, 0});
      continue;
    }

    int32_t tm = 0, tn = 0;
    if (get_clusterable_tile_op_dims(ctx, op, tm, tn)) {
      bool can_append = cur_open && (cur.TM == tm && cur.TN == tn);
      if (can_append) {
        for_each_use(op, [&](ValId v) {
          if (v < cur_red_defs.size() && cur_red_defs[v]) can_append = false;
        });
        if (op.is<LoadOp>() && has_stored_param(op.as<LoadOp>().param_idx)) can_append = false;
        if (op.is<StoreOp>() && has_stored_param(op.as<StoreOp>().param_idx)) can_append = false;
      }
      if (!can_append) {
        flush_cluster();
        cur.TM = tm;
        cur.TN = tn;
        cur_open = true;
      }
      cur.tile_ops.push_back(oid);
      if (is_promo_red[oid]) cur.has_promoted_reduce = true;
      for_each_def(op, [&](ValId v) {
        if (v < in_cur_defs.size()) {
          in_cur_defs[v] = 1;
          if (op.is<ReduceOpNode>()) cur_red_defs[v] = 1;
        }
      });
      if (op.is<StoreOp>()) cur_stored_params.push_back(op.as<StoreOp>().param_idx);
      continue;
    }

    flush_cluster();
    plan.items.push_back(PlanItem{false, oid, 0});
  }
  flush_cluster();

  if (plan.has_any_cluster) {
    std::vector<int32_t> op_cluster(ir.ops.size(), -1);
    for (size_t ci = 0; ci < plan.clusters.size(); ++ci) {
      for (OpId oid : plan.clusters[ci].tile_ops) op_cluster[oid] = static_cast<int32_t>(ci);
    }
    std::vector<uint8_t> escapes(ir.values.size(), 0);
    for (OpId oid = 0; oid < ir.ops.size(); ++oid) {
      const Op& op = ir.ops[oid];
      if (op.erased || skip_combine[oid]) continue;
      const int32_t use_ci = op_cluster[oid];
      for_each_use(op, [&](ValId v) {
        if (!is_tile_val(ir, v)) return;
        const OpId def = ir.values[v].def_op;
        if (def == kInvalidOp || def >= ir.ops.size()) return;
        const int32_t def_ci = op_cluster[def];
        if (def_ci >= 0 && def_ci != use_ci) escapes[v] = 1;
      });
    }
    for (auto& cl : plan.clusters) {
      for (OpId oid : cl.tile_ops) {
        for_each_def(ir.ops[oid], [&](ValId v) {
          if (is_tile_val(ir, v) && escapes[v]) cl.escaping_tiles.push_back(v);
        });
      }
    }
  }
  return plan;
}

std::vector<VerticalRedPromo> fuse_analyze_for_vertical_reductions(
    const EmitCtx& ctx, const ForOp& op) {
  const KernelIR& ir = ctx.ir;
  std::vector<VerticalRedPromo> promos;
  if (op.iter_args.empty()) return promos;

  const YieldOp* yield_p = nullptr;
  for (OpId oid : ir.regions[op.body].ops) {
    const Op& bo = ir.ops[oid];
    if (!bo.erased && bo.is<YieldOp>()) {
      yield_p = &bo.as<YieldOp>();
      break;
    }
  }
  if (yield_p == nullptr || yield_p->values.size() != op.iter_args.size()) return promos;

  std::vector<uint8_t> in_body(ir.ops.size(), 0);
  for (OpId oid : ir.regions[op.body].ops) {
    if (!ir.ops[oid].erased) in_body[oid] = 1;
  }

  for (size_t i = 0; i < op.iter_args.size(); ++i) {
    const ValId iv = op.iter_args[i];
    const ValId yv = yield_p->values[i];
    if (is_tile_val(ir, iv) || ir.values[iv].type.dtype != DType::F32) continue;
    if (count_val_uses_in_region(ir, op.body, iv) != 1) continue;
    if (count_val_uses_in_region(ir, op.body, yv) != 1) continue;

    const OpId comb_oid = ir.values[yv].def_op;
    if (comb_oid == kInvalidOp || !in_body[comb_oid]) continue;
    const Op& comb_op = ir.ops[comb_oid];
    if (!comb_op.is<ElemOpNode>()) continue;
    const auto& ep = comb_op.as<ElemOpNode>();
    if (ep.inputs.size() != 2 || (ep.op != ElemOp::Add && ep.op != ElemOp::Max)) continue;

    ValId red_out = kInvalidVal;
    if (ep.inputs[0] == iv) red_out = ep.inputs[1];
    else if (ep.inputs[1] == iv) red_out = ep.inputs[0];
    else continue;

    if (count_val_uses_in_region(ir, op.body, red_out) != 1) continue;
    const OpId red_oid = ir.values[red_out].def_op;
    if (red_oid == kInvalidOp || !in_body[red_oid]) continue;
    const Op& red_op = ir.ops[red_oid];
    if (!red_op.is<ReduceOpNode>()) continue;
    const auto& rp = red_op.as<ReduceOpNode>();
    if (!is_tile_val(ir, rp.input)) continue;
    if ((ep.op == ElemOp::Add && rp.op != ReduceOp::Sum) ||
        (ep.op == ElemOp::Max && rp.op != ReduceOp::Max)) {
      continue;
    }
    auto [tm, tn] = fuse_tile_dims(ir.values[rp.input].type.shape);
    if (rp.axis != -1 && !(rp.axis == 1 && tm == 1)) continue;

    VerticalRedPromo pr;
    pr.iter_idx = i;
    pr.iter_val = iv;
    pr.init_val = op.init_args[i];
    pr.reduce_oid = red_oid;
    pr.combine_oid = comb_oid;
    pr.rop = rp.op;
    pr.tn = tn;
    pr.has_scalar_tail = (tn % ctx.vl) != 0;
    promos.push_back(pr);
  }
  return promos;
}

std::pair<std::vector<ujit::Vec>, int32_t> fuse_hoist_for_tile_consts(
    EmitCtx& ctx, const ForOp& op, const RegionTilePlan& plan,
    const std::vector<ujit::Vec>& vregs) {
  const KernelIR& ir = ctx.ir;
  std::vector<ujit::Vec> hoisted(ir.values.size());
  std::vector<uint8_t> def_in_body(ir.values.size(), 0);
  for (ValId iv : op.iter_args) {
    if (iv < def_in_body.size()) def_in_body[iv] = 1;
  }
  for (OpId oid : ir.regions[op.body].ops) {
    if (ir.ops[oid].erased) continue;
    for_each_def(ir.ops[oid], [&](ValId v) {
      if (v < def_in_body.size()) def_in_body[v] = 1;
    });
  }

  std::vector<uint32_t> use_cnt(ir.values.size(), 0);
  for (const auto& cl : plan.clusters) {
    for (OpId oid : cl.tile_ops) {
      const Op& cop = ir.ops[oid];
      if (!cop.is<ElemOpNode>() && !cop.is<IntElemOpNode>()) continue;
      for_each_use(cop, [&](ValId v) {
        if (v >= ir.values.size() || is_tile_val(ir, v)) return;
        const OpId def = ir.values[v].def_op;
        bool is_const = (def != kInvalidOp &&
                         (ir.ops[def].is<ConstF32Op>() || ir.ops[def].is<ConstI32Op>()));
        if (is_const || !def_in_body[v]) ++use_cnt[v];
      });
    }
  }

  std::vector<ValId> cands;
  for (ValId v = 0; v < use_cnt.size(); ++v) {
    if (use_cnt[v] > 0) cands.push_back(v);
  }
  std::sort(cands.begin(), cands.end(), [&](ValId a, ValId b) {
    return use_cnt[a] > use_cnt[b];
  });

  const size_t budget = ctx.is_avx512 ? 12 : (ctx.is_avx2 ? 5 : 4);
  size_t count = 0;
  for (ValId v : cands) {
    if (count >= budget) break;
    const OpId def = ir.values[v].def_op;
    if (def != kInvalidOp && ir.ops[def].is<ConstF32Op>()) {
      const auto& p = ir.ops[def].as<ConstF32Op>();
      if (p.scalar_idx >= 0) {
        ujit::Vec r = ctx.simd.new_vec();
        ctx.simd.v_broadcast_f32(r, x86::ptr(ctx.scalars_ptr, p.scalar_idx * 4));
        hoisted[v] = r;
      } else {
        hoisted[v] = emit_const_pool_f32_vec(ctx, p.value, true);
      }
      ++count;
    } else if (def != kInvalidOp && ir.ops[def].is<ConstI32Op>()) {
      const auto& p = ir.ops[def].as<ConstI32Op>();
      if (p.scalar_idx >= 0) {
        ujit::Vec f = ctx.simd.new_vec128();
        ctx.simd.v_loadu32_f32(f, x86::ptr(ctx.scalars_ptr, p.scalar_idx * 4));
        x86::Gp g = ctx.simd.new_gp32();
        ctx.simd.s_cvt_trunc_f32_to_int(g, f);
        ujit::Vec r = ctx.simd.new_vec();
        ctx.simd.s_mov_u32(r.xmm(), g);
        ctx.simd.v_broadcast_u32(r, r.xmm());
        hoisted[v] = r;
      } else {
        hoisted[v] = emit_const_pool_i32_vec(ctx, p.value, true);
      }
      ++count;
    } else if (!def_in_body[v] && v < vregs.size() && vregs[v].is_valid()) {
      ujit::Vec r = ctx.simd.new_vec();
      ctx.simd.v_broadcast_f32(r, vregs[v].xmm());
      hoisted[v] = r;
      ++count;
    }
  }
  return {std::move(hoisted), static_cast<int32_t>(count)};
}

}  // namespace tileir::ujit_detail
