module;
#include <cstdint>
module tileir.graph.fusion_internal;

import std;

namespace tileir::fusion_detail {
namespace {

bool is_const_f32_matching(const KernelIR& ir, ValId v, auto&& pred) noexcept {
  if (v == kInvalidVal || v >= ir.values.size()) return false;
  const OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || ir.ops[def].erased || !ir.ops[def].is<ConstF32Op>()) return false;
  const auto& c = ir.ops[def].as<ConstF32Op>();
  return c.scalar_idx < 0 && pred(c.value);
}

// Generic single-reduction loop descriptor (independent of specific pre-expression shape).
struct ReduceLoopDesc {
  OpId foid = kInvalidOp;
  RegionId body = kInvalidRegion;
  ReduceOp rop = ReduceOp::Sum;
  ValId red_input = kInvalidVal;
  ValId init_val = kInvalidVal;
  ValId out_val = kInvalidVal;
  int32_t lb = 0, ub = 0, step = 1;
};

bool analyze_single_reduce_loop(const KernelIR& ir, OpId foid, ReduceLoopDesc& out) {
  if (!ir.ops[foid].is<ForOp>()) return false;
  const auto& f = ir.ops[foid].as<ForOp>();
  if (f.iter_args.size() != 1 || f.outputs.size() != 1 || f.ub_val != kInvalidVal ||
      f.step <= 0 || f.ub <= f.lb) {
    return false;
  }

  OpId red_oid = kInvalidOp, comb_oid = kInvalidOp, y_oid = kInvalidOp;
  for (OpId oid : ir.regions[f.body].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    if (op.is<ForOp>() || op.is<StoreOp>() || op.is<AtomicRmwOp>()) return false;
    if (op.is<ReduceOpNode>()) {
      if (red_oid != kInvalidOp) return false;
      red_oid = oid;
    } else if (op.is<YieldOp>()) {
      if (y_oid != kInvalidOp) return false;
      y_oid = oid;
    }
  }
  if (red_oid == kInvalidOp || y_oid == kInvalidOp) return false;
  const auto& y = ir.ops[y_oid].as<YieldOp>();
  if (y.values.size() != 1) return false;
  comb_oid = ir.values[y.values[0]].def_op;
  if (comb_oid == kInvalidOp || !ir.ops[comb_oid].is<ElemOpNode>()) return false;

  const auto& red = ir.ops[red_oid].as<ReduceOpNode>();
  const auto& comb = ir.ops[comb_oid].as<ElemOpNode>();
  const ElemOp expected_comb = (red.op == ReduceOp::Sum) ? ElemOp::Add : ElemOp::Max;
  if (comb.op != expected_comb || comb.inputs.size() != 2) return false;
  const bool matches = (comb.inputs[0] == f.iter_args[0] && comb.inputs[1] == red.output) ||
                       (comb.inputs[1] == f.iter_args[0] && comb.inputs[0] == red.output);
  if (!matches) return false;

  out = ReduceLoopDesc{foid, f.body, red.op, red.input, f.init_args[0], f.outputs[0], f.lb, f.ub, f.step};
  return true;
}

// Structural equivalence of two pure expression DAGs inside loop bodies (up to loop-local IndexOp).
bool exprs_structurally_equal(const KernelIR& ir, ValId a, RegionId reg_a,
                              ValId b, RegionId reg_b,
                              std::unordered_map<ValId, ValId>& memo) noexcept {
  if (a == b) return true;
  if (a == kInvalidVal || b == kInvalidVal) return false;
  if (auto it = memo.find(a); it != memo.end()) return it->second == b;

  const OpId da = ir.values[a].def_op, db = ir.values[b].def_op;
  if (da == kInvalidOp || db == kInvalidOp) return false;
  const Op& oa = ir.ops[da];
  const Op& ob = ir.ops[db];
  if (oa.parent_region != reg_a && ob.parent_region != reg_b) return false;
  if (oa.payload.index() != ob.payload.index()) return false;

  bool eq = false;
  if (oa.is<IndexOp>()) {
    eq = (oa.as<IndexOp>().dim_idx == ob.as<IndexOp>().dim_idx &&
          oa.as<IndexOp>().scale == ob.as<IndexOp>().scale);
  } else if (oa.is<ConstF32Op>()) {
    const auto& ca = oa.as<ConstF32Op>();
    const auto& cb = ob.as<ConstF32Op>();
    eq = (ca.scalar_idx == cb.scalar_idx && ca.value == cb.value);
  } else if (oa.is<LoadOp>()) {
    const auto& la = oa.as<LoadOp>();
    const auto& lb = ob.as<LoadOp>();
    eq = (la.param_idx == lb.param_idx && la.tile_shape == lb.tile_shape &&
          la.strides == lb.strides && la.offset_val == lb.offset_val &&
          la.mask_val == lb.mask_val &&
          same_coord_origin(ir, la.coord_r, lb.coord_r) &&
          same_coord_origin(ir, la.coord_c, lb.coord_c));
  } else if (oa.is<ElemOpNode>()) {
    const auto& ea = oa.as<ElemOpNode>();
    const auto& eb = ob.as<ElemOpNode>();
    if (ea.op == eb.op && ea.inputs.size() == eb.inputs.size()) {
      eq = true;
      for (size_t i = 0; i < ea.inputs.size(); ++i) {
        if (!exprs_structurally_equal(ir, ea.inputs[i], reg_a, eb.inputs[i], reg_b, memo)) {
          eq = false;
          break;
        }
      }
    }
  } else if (oa.is<CastOpNode>()) {
    const auto& ca = oa.as<CastOpNode>();
    const auto& cb = ob.as<CastOpNode>();
    eq = (ca.op == cb.op) && exprs_structurally_equal(ir, ca.input, reg_a, cb.input, reg_b, memo);
  }
  if (eq) memo[a] = b;
  return eq;
}

bool only_pure_non_mutating_between(const KernelIR& ir, const std::vector<OpId>& ops,
                                    size_t idx1, size_t idx2) noexcept {
  for (size_t i = idx1 + 1; i < idx2; ++i) {
    const Op& op = ir.ops[ops[i]];
    if (op.erased) continue;
    if (!(op.is<StoreOp>() || op.is<ConstF32Op>() || op.is<ConstI32Op>() ||
          op.is<IndexOp>() || op.is<LoadOp>())) {
      return false;
    }
  }
  return true;
}

// Collect pure DAG slice computing `root` inside `body` in topological order (cloned into `dst_body`).
ValId clone_body_expr(KernelIR& ir, ValId root, RegionId src_body, RegionId dst_body,
                      ValId k_idx, std::unordered_map<ValId, ValId>& cache,
                      std::vector<OpId>& bops) {
  if (root == kInvalidVal) return kInvalidVal;
  if (auto it = cache.find(root); it != cache.end()) return it->second;
  const OpId def = ir.values[root].def_op;
  if (def == kInvalidOp || ir.ops[def].parent_region != src_body) return root;

  const Op src = ir.ops[def];
  if (src.is<IndexOp>() && src.as<IndexOp>().dim_idx == 1 && src.as<IndexOp>().scale == 1) {
    cache[root] = k_idx;
    return k_idx;
  }

  Op cloned = src;
  // Recurse into inputs before pushing cloned op to preserve SSA topological order.
  if (cloned.is<LoadOp>()) {
    auto& ld = cloned.as<LoadOp>();
    ld.coord_c = clone_body_expr(ir, ld.coord_c, src_body, dst_body, k_idx, cache, bops);
    ld.pad_val = clone_body_expr(ir, ld.pad_val, src_body, dst_body, k_idx, cache, bops);
    ld.mask_val = clone_body_expr(ir, ld.mask_val, src_body, dst_body, k_idx, cache, bops);
  } else if (cloned.is<ElemOpNode>()) {
    for (ValId& iv : cloned.as<ElemOpNode>().inputs) {
      iv = clone_body_expr(ir, iv, src_body, dst_body, k_idx, cache, bops);
    }
  } else if (cloned.is<CastOpNode>()) {
    auto& c = cloned.as<CastOpNode>();
    c.input = clone_body_expr(ir, c.input, src_body, dst_body, k_idx, cache, bops);
  }

  const OpId noid = static_cast<OpId>(ir.ops.size());
  cloned.id = noid;
  cloned.parent_region = dst_body;
  ValId out_v = kInvalidVal;
  const TileType ty = ir.values[root].type;
  out_v = ir.create_value(ty, noid, dst_body);
  if (cloned.is<LoadOp>()) cloned.as<LoadOp>().output = out_v;
  else if (cloned.is<ConstF32Op>()) cloned.as<ConstF32Op>().output = out_v;
  else if (cloned.is<ConstI32Op>()) cloned.as<ConstI32Op>().output = out_v;
  else if (cloned.is<IndexOp>()) cloned.as<IndexOp>().output = out_v;
  else if (cloned.is<ElemOpNode>()) cloned.as<ElemOpNode>().output = out_v;
  else if (cloned.is<CastOpNode>()) cloned.as<CastOpNode>().output = out_v;
  ir.ops.push_back(std::move(cloned));
  bops.push_back(noid);
  cache[root] = out_v;
  return out_v;
}

}  // namespace

// Generic scale-invariant dependent (Max, Sum) online reduction fusion:
//   L1: m = max_i f(x_i)
//   L2: l = sum_i h(f(x_i) - m)   where h in {Exp, Exp2} satisfies h(a + b) = h(a) * h(b)
// Synthesizes a single-pass online (m, l) ForOp reading x exactly once per row, for ANY pure f(x)
// (plain Softmax, LogSoftmax, scaled/masked Attention Softmax, CausalSoftmax, ...).
bool try_merge_online_max_sum_in_kernel(KernelIR& ir) {
  const OpId map_oid = get_single_top_map(ir);
  if (map_oid == kInvalidOp) return false;
  const RegionId map_body = ir.ops[map_oid].as<MapOp>().body;
  const std::vector<OpId> ops = ir.regions[map_body].ops;

  for (size_t i = 0; i < ops.size(); ++i) {
    if (ir.ops[ops[i]].erased) continue;
    ReduceLoopDesc l1;
    if (!analyze_single_reduce_loop(ir, ops[i], l1) || l1.rop != ReduceOp::Max) continue;
    if (!is_const_f32_matching(ir, l1.init_val, [](float v) { return v <= -1e30f || (std::isinf(v) && v < 0.0f); })) {
      continue;
    }

    for (size_t j = i + 1; j < ops.size(); ++j) {
      if (ir.ops[ops[j]].erased || !ir.ops[ops[j]].is<ForOp>()) continue;
      if (!only_pure_non_mutating_between(ir, ops, i, j)) break;
      ReduceLoopDesc l2;
      if (!analyze_single_reduce_loop(ir, ops[j], l2) || l2.rop != ReduceOp::Sum) continue;
      if (!is_const_f32_matching(ir, l2.init_val, [](float v) { return v == 0.0f; })) continue;
      if (l1.lb != l2.lb || l1.ub != l2.ub || l1.step != l2.step) continue;

      // Check homomorphism: l2.red_input == h(f2(x) - m) with h in {Exp, Exp2}.
      const OpId h_oid = ir.values[l2.red_input].def_op;
      if (h_oid == kInvalidOp || !ir.ops[h_oid].is<ElemOpNode>()) continue;
      const ElemOp h_op = ir.ops[h_oid].as<ElemOpNode>().op;
      if ((h_op != ElemOp::Exp && h_op != ElemOp::Exp2) ||
          ir.ops[h_oid].as<ElemOpNode>().inputs.size() != 1) continue;
      const OpId sub_oid = ir.values[ir.ops[h_oid].as<ElemOpNode>().inputs[0]].def_op;
      if (sub_oid == kInvalidOp || !ir.ops[sub_oid].is<ElemOpNode>()) continue;
      const auto& sub_e = ir.ops[sub_oid].as<ElemOpNode>();
      if (sub_e.op != ElemOp::Sub || sub_e.inputs.size() != 2 || sub_e.inputs[1] != l1.out_val) continue;

      // Verify f1(x) in L1 is structurally identical to f2(x) in L2 (works for any pure DAG f!).
      std::unordered_map<ValId, ValId> eq_memo;
      if (!exprs_structurally_equal(ir, l1.red_input, l1.body, sub_e.inputs[0], l2.body, eq_memo)) {
        continue;
      }

      const TileType fx_ty = ir.values[l1.red_input].type;
      const RegionId new_body = ir.create_region(map_body);
      const OpId new_foid = static_cast<OpId>(ir.ops.size());
      ForOp nf;
      nf.lb = l1.lb; nf.ub = l1.ub; nf.step = l1.step; nf.body = new_body;
      nf.init_args = {l1.init_val, l2.init_val};
      const ValId m_ia = ir.create_value(TileType{{1}, DType::F32, DType::F32}, new_foid, new_body);
      const ValId l_ia = ir.create_value(TileType{{1}, DType::F32, DType::F32}, new_foid, new_body);
      const ValId m_out = ir.create_value(TileType{{1}, DType::F32, DType::F32}, new_foid, map_body);
      const ValId l_out = ir.create_value(TileType{{1}, DType::F32, DType::F32}, new_foid, map_body);
      nf.iter_args = {m_ia, l_ia};
      nf.outputs = {m_out, l_out};
      ir.ops.push_back(Op{new_foid, map_body, false, std::move(nf)});

      std::vector<OpId> bops;
      auto emit = [&](auto payload, TileType ty) -> ValId {
        const OpId oid = static_cast<OpId>(ir.ops.size());
        const ValId v = ir.create_value(std::move(ty), oid, new_body);
        payload.output = v;
        ir.ops.push_back(Op{oid, new_body, false, std::move(payload)});
        bops.push_back(oid);
        return v;
      };
      const TileType s_f32{{1}, DType::F32, DType::F32};
      const ValId k_idx = emit(IndexOp{1, kInvalidVal}, TileType{{1}, DType::Index, DType::Index});
      std::unordered_map<ValId, ValId> cache;
      const ValId fx_v = clone_body_expr(ir, l1.red_input, l1.body, new_body, k_idx, cache, bops);
      const ValId rx_v = emit(ReduceOpNode{ReduceOp::Max, fx_v, -1, kInvalidVal}, s_f32);
      const ValId m_new = emit(ElemOpNode{ElemOp::Max, {m_ia, rx_v}, kInvalidVal}, s_f32);
      // Safe anchor prevents (-inf) - (-inf) NaN on fully padded tail tiles.
      const ValId neg_thr = emit(ConstF32Op{-1e37f, -1, {}, kInvalidVal}, s_f32);
      const ValId zero_v = emit(ConstF32Op{0.0f, -1, {}, kInvalidVal}, s_f32);
      const ValId is_pad = emit(ElemOpNode{ElemOp::CmpLt, {m_new, neg_thr}, kInvalidVal}, s_f32);
      const ValId safe_m = emit(ElemOpNode{ElemOp::Select, {is_pad, zero_v, m_new}, kInvalidVal}, s_f32);
      const ValId sh_v = emit(ElemOpNode{ElemOp::Sub, {fx_v, safe_m}, kInvalidVal}, fx_ty);
      const ValId h_v = emit(ElemOpNode{h_op, {sh_v}, kInvalidVal}, fx_ty);
      const ValId rl_v = emit(ReduceOpNode{ReduceOp::Sum, h_v, -1, kInvalidVal}, s_f32);
      const ValId md_v = emit(ElemOpNode{ElemOp::Sub, {m_ia, safe_m}, kInvalidVal}, s_f32);
      const ValId sc_v = emit(ElemOpNode{h_op, {md_v}, kInvalidVal}, s_f32);
      const ValId l_sc = emit(ElemOpNode{ElemOp::Mul, {l_ia, sc_v}, kInvalidVal}, s_f32);
      const ValId l_new = emit(ElemOpNode{ElemOp::Add, {l_sc, rl_v}, kInvalidVal}, s_f32);
      const OpId yoid = static_cast<OpId>(ir.ops.size());
      ir.ops.push_back(Op{yoid, new_body, false, YieldOp{{m_new, l_new}}});
      bops.push_back(yoid);
      ir.regions[new_body].ops = std::move(bops);

      replace_val_uses_in_ir(ir, l1.out_val, m_out);
      replace_val_uses_in_ir(ir, l2.out_val, l_out);
      ir.ops[l1.foid].erased = true;
      ir.ops[l2.foid].erased = true;

      std::vector<OpId> pre_between, post_between;
      for (size_t k = i + 1; k < j; ++k) {
        if (ir.ops[ops[k]].erased) continue;
        if (ir.ops[ops[k]].is<StoreOp>()) post_between.push_back(ops[k]);
        else pre_between.push_back(ops[k]);
      }
      std::vector<OpId> new_map_ops;
      new_map_ops.reserve(ops.size());
      for (size_t k = 0; k < ops.size(); ++k) {
        if (k == i) {
          new_map_ops.insert(new_map_ops.end(), pre_between.begin(), pre_between.end());
          new_map_ops.push_back(new_foid);
          new_map_ops.insert(new_map_ops.end(), post_between.begin(), post_between.end());
        } else if (k > i && k <= j) {
          continue;
        } else if (!ir.ops[ops[k]].erased) {
          new_map_ops.push_back(ops[k]);
        }
      }
      ir.regions[map_body].ops = std::move(new_map_ops);
      return true;
    }
  }
  return false;
}

}  // namespace tileir::fusion_detail
