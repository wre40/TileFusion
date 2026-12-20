module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;
import :for_opt_internal;

namespace tileir::ujit_detail {

bool for_opt_eval_static_i32(const KernelIR& ir, ValId v, int32_t& out) {
  if (v == kInvalidVal || v >= ir.values.size()) return false;
  const OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return false;
  const Op& op = ir.ops[def];
  if (op.is<ConstI32Op>() && op.as<ConstI32Op>().scalar_idx < 0) {
    out = op.as<ConstI32Op>().value;
    return true;
  }
  return false;
}

bool for_opt_eval_static_f32(const KernelIR& ir, ValId v, float& out) {
  if (v == kInvalidVal || v >= ir.values.size()) return false;
  const OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return false;
  const Op& op = ir.ops[def];
  if (op.is<ConstF32Op>() && op.as<ConstF32Op>().scalar_idx < 0) {
    out = op.as<ConstF32Op>().value;
    return true;
  }
  return false;
}

bool for_opt_is_for_iv(const KernelIR& ir, ValId v, int32_t for_dim) {
  if (v == kInvalidVal || v >= ir.values.size()) return false;
  const OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return false;
  const Op& op = ir.ops[def];
  return op.is<IndexOp>() && op.as<IndexOp>().dim_idx == for_dim;
}

bool for_opt_bound_matches_ub(const KernelIR& ir, ValId bound_v, const ForOp& fop) {
  if (fop.ub_val != kInvalidVal) return bound_v == fop.ub_val;
  int32_t c = 0;
  return for_opt_eval_static_i32(ir, bound_v, c) && c == fop.ub;
}

bool for_opt_pad_is_identity(const KernelIR& ir, ValId pad_v, ReduceOp rop) {
  if (pad_v == kInvalidVal) return rop == ReduceOp::Sum;
  float pv = 0.0f;
  if (!for_opt_eval_static_f32(ir, pad_v, pv)) return false;
  return (rop == ReduceOp::Sum) ? (pv == 0.0f) : (pv <= -1e29f);
}

// Decompose `v = sum(const_terms) + stride * iv` where `iv = IndexOp(for_dim)`.
// Sets `has_unit_stride = true` if stride is statically 1, or `stride_val != kInvalidVal` if dynamic.
bool for_opt_decompose_linear_iv(const KernelIR& ir, ValId v, int32_t for_dim,
                                 const std::vector<uint8_t>& dep_iv,
                                 std::vector<ValId>& const_terms,
                                 ValId& stride_val, bool& has_unit_stride) {
  if (v == kInvalidVal || v >= ir.values.size()) return false;
  if (!dep_iv[v]) {
    const_terms.push_back(v);
    return true;
  }
  if (for_opt_is_for_iv(ir, v, for_dim)) {
    if (has_unit_stride || stride_val != kInvalidVal) return false;
    has_unit_stride = true;
    return true;
  }
  const OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return false;
  const Op& op = ir.ops[def];
  if (!op.is<IntElemOpNode>()) return false;
  const auto& p = op.as<IntElemOpNode>();
  if (p.inputs.size() != 2) return false;
  if (p.op == IntOp::Add) {
    return for_opt_decompose_linear_iv(ir, p.inputs[0], for_dim, dep_iv, const_terms, stride_val, has_unit_stride) &&
           for_opt_decompose_linear_iv(ir, p.inputs[1], for_dim, dep_iv, const_terms, stride_val, has_unit_stride);
  }
  if (p.op == IntOp::Mul) {
    if (has_unit_stride || stride_val != kInvalidVal) return false;
    if (for_opt_is_for_iv(ir, p.inputs[0], for_dim) && !dep_iv[p.inputs[1]]) {
      stride_val = p.inputs[1];
      return true;
    }
    if (for_opt_is_for_iv(ir, p.inputs[1], for_dim) && !dep_iv[p.inputs[0]]) {
      stride_val = p.inputs[0];
      return true;
    }
  }
  return false;
}

bool for_opt_val_ready_outside(const KernelIR& ir, ValId v, const std::vector<ujit::Vec>& vregs) {
  int32_t dummy = 0;
  if (for_opt_eval_static_i32(ir, v, dummy)) return true;
  return v != kInvalidVal && v < vregs.size() && vregs[v].is_valid();
}

x86::Gp for_opt_load_i64_outside(EmitCtx& ctx, ValId v, const std::vector<ujit::Vec>& vregs) {
  int32_t c = 0;
  x86::Gp g = ctx.simd.new_gp64();
  if (for_opt_eval_static_i32(ctx.ir, v, c)) {
    ctx.simd.mov(g, c);
    return g;
  }
  x86::Gp g32 = ctx.simd.new_gp32();
  ctx.simd.s_mov_u32(g32, vregs[v].xmm());
  ctx.cc.movsxd(g, g32);
  return g;
}

x86::Gp for_opt_emit_sum_terms_i64(EmitCtx& ctx, const std::vector<ValId>& terms,
                                   const std::vector<ujit::Vec>& vregs) {
  x86::Gp acc = ctx.simd.new_gp64("red_off");
  ctx.simd.mov(acc, 0);
  for (ValId t : terms) {
    x86::Gp g = for_opt_load_i64_outside(ctx, t, vregs);
    ctx.cc.add(acc, g);
  }
  return acc;
}

namespace {

// Pattern A: 1D contiguous tile reduction ForOp -> 4x-unrolled vl-wide vertical SIMD reduction.
bool try_emit_inner_tile_reduce_for(EmitCtx& ctx, const ForOp& op, int32_t for_dim,
                                    const std::vector<uint8_t>& dep_iv,
                                    std::vector<ujit::Vec>& vregs) {
  const KernelIR& ir = ctx.ir;
  const ValId iv = op.iter_args[0];
  if (is_tile_val(ir, iv) || op.lb != 0 || op.step <= 0) return false;

  const LoadOp* load_p = nullptr;
  const ReduceOpNode* red_p = nullptr;
  const ElemOpNode* elem_p = nullptr;
  const YieldOp* yield_p = nullptr;

  for (OpId oid : ir.regions[op.body].ops) {
    const Op& bop = ir.ops[oid];
    if (bop.erased) continue;
    if (bop.is<IndexOp>() || bop.is<ConstI32Op>() || bop.is<ConstF32Op>() ||
        bop.is<IntElemOpNode>()) {
      continue;
    }
    if (bop.is<LoadOp>()) {
      if (load_p) return false;
      load_p = &bop.as<LoadOp>();
    } else if (bop.is<ReduceOpNode>()) {
      if (red_p) return false;
      red_p = &bop.as<ReduceOpNode>();
    } else if (bop.is<ElemOpNode>()) {
      if (elem_p) return false;
      elem_p = &bop.as<ElemOpNode>();
    } else if (bop.is<YieldOp>()) {
      if (yield_p) return false;
      yield_p = &bop.as<YieldOp>();
    } else {
      return false;
    }
  }
  if (!load_p || !red_p || !elem_p || !yield_p) return false;
  if (!is_tile_val(ir, load_p->output)) return false;

  const Shape& tsh = ir.values[load_p->output].type.shape;
  const int32_t TM = (tsh.size() >= 2) ? tsh[0] : 1;
  const int32_t TN = (tsh.size() >= 2) ? tsh[1] : static_cast<int32_t>(shape_numel(tsh));
  const int32_t sc = load_p->strides.size() > 1 ? load_p->strides[1] : 1;
  if (TM != 1 || TN != op.step || sc != 1 || load_p->mask_val != kInvalidVal) return false;
  if (ir.params[load_p->param_idx].is_write ||
      ir.params[load_p->param_idx].storage_dtype != DType::F32) {
    return false;
  }

  if (red_p->input != load_p->output || (red_p->axis >= 0 && red_p->axis != 1)) return false;
  if (red_p->op != ReduceOp::Sum && red_p->op != ReduceOp::Max) return false;
  const ReduceOp rop = red_p->op;
  const ElemOp expected_elem = (rop == ReduceOp::Sum) ? ElemOp::Add : ElemOp::Max;
  if (elem_p->op != expected_elem || elem_p->inputs.size() != 2) return false;
  const bool match_comb = (elem_p->inputs[0] == iv && elem_p->inputs[1] == red_p->output) ||
                          (elem_p->inputs[1] == iv && elem_p->inputs[0] == red_p->output);
  if (!match_comb || yield_p->values.size() != 1 || yield_p->values[0] != elem_p->output) {
    return false;
  }

  std::vector<ValId> base_terms;
  ValId stride_v = kInvalidVal;
  bool unit_stride = false;
  if (load_p->offset_val == kInvalidVal ||
      !for_opt_decompose_linear_iv(ir, load_p->offset_val, for_dim, dep_iv, base_terms, stride_v, unit_stride) ||
      !unit_stride || stride_v != kInvalidVal) {
    return false;
  }
  for (ValId t : base_terms) {
    if (!for_opt_val_ready_outside(ir, t, vregs)) return false;
  }

  const bool has_bounds = (load_p->bound_r != kInvalidVal || load_p->bound_c != kInvalidVal);
  if (has_bounds) {
    if (load_p->bound_r == kInvalidVal || load_p->bound_c == kInvalidVal) return false;
    if (!for_opt_is_for_iv(ir, load_p->coord_c, for_dim)) return false;
    if (!for_opt_bound_matches_ub(ir, load_p->bound_c, op)) return false;
    if (dep_iv[load_p->coord_r] || dep_iv[load_p->bound_r]) return false;
    if (!for_opt_val_ready_outside(ir, load_p->coord_r, vregs) ||
        !for_opt_val_ready_outside(ir, load_p->bound_r, vregs)) {
      return false;
    }
    if (!for_opt_pad_is_identity(ir, load_p->pad_val, rop)) return false;
  }

  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const float id_val = (rop == ReduceOp::Sum) ? 0.0f : -1e30f;

  ujit::Vec out_s = simd.new_vec128("red_out");
  simd.v_mov(out_s, vregs[op.init_args[0]]);

  x86::Gp n_rem = simd.new_gp64("red_n");
  if (op.ub_val != kInvalidVal) {
    x86::Gp ub32 = simd.new_gp32();
    simd.s_mov_u32(ub32, vregs[op.ub_val].xmm());
    cc.movsxd(n_rem, ub32);
  } else {
    simd.mov(n_rem, op.ub);
  }

  asmjit::Label l_done = cc.new_label();
  cc.test(n_rem, n_rem);
  cc.jle(l_done);

  if (has_bounds) {
    x86::Gp cr = for_opt_load_i64_outside(ctx, load_p->coord_r, vregs);
    x86::Gp br = for_opt_load_i64_outside(ctx, load_p->bound_r, vregs);
    cc.test(cr, cr);
    cc.js(l_done);
    cc.cmp(cr, br);
    cc.jge(l_done);
  }

  x86::Gp base_off = for_opt_emit_sum_terms_i64(ctx, base_terms, vregs);
  x86::Gp p = simd.new_gp64("red_ptr");
  cc.lea(p, x86::ptr(ctx.ptrs[load_p->param_idx], base_off, 2));

  ujit::Vec v0 = emit_const_f32_vec(simd, id_val, true);
  ujit::Vec v1 = emit_const_f32_vec(simd, id_val, true);
  ujit::Vec v2 = emit_const_f32_vec(simd, id_val, true);
  ujit::Vec v3 = emit_const_f32_vec(simd, id_val, true);

  const int32_t step4 = ctx.vl * 4;
  const int32_t stride_b = ctx.vl * 4;

  asmjit::Label l_u4 = cc.new_label(), l_u4_end = cc.new_label();
  cc.cmp(n_rem, step4);
  cc.jl(l_u4_end);
  cc.bind(l_u4);
  {
    ujit::Vec t0 = simd.new_vec(), t1 = simd.new_vec(), t2 = simd.new_vec(), t3 = simd.new_vec();
    simd.v_loaduvec_f32(t0, x86::ptr(p, 0));
    simd.v_loaduvec_f32(t1, x86::ptr(p, stride_b));
    simd.v_loaduvec_f32(t2, x86::ptr(p, stride_b * 2));
    simd.v_loaduvec_f32(t3, x86::ptr(p, stride_b * 3));
    for_opt_comb_vec_f32(simd, rop, v0, v0, t0);
    for_opt_comb_vec_f32(simd, rop, v1, v1, t1);
    for_opt_comb_vec_f32(simd, rop, v2, v2, t2);
    for_opt_comb_vec_f32(simd, rop, v3, v3, t3);
  }
  cc.add(p, step4 * 4);
  cc.sub(n_rem, step4);
  cc.cmp(n_rem, step4);
  cc.jge(l_u4);
  cc.bind(l_u4_end);

  for_opt_comb_vec_f32(simd, rop, v0, v0, v1);
  for_opt_comb_vec_f32(simd, rop, v2, v2, v3);
  for_opt_comb_vec_f32(simd, rop, v0, v0, v2);

  asmjit::Label l_u1 = cc.new_label(), l_u1_end = cc.new_label();
  cc.cmp(n_rem, ctx.vl);
  cc.jl(l_u1_end);
  cc.bind(l_u1);
  {
    ujit::Vec t = simd.new_vec();
    simd.v_loaduvec_f32(t, x86::ptr(p, 0));
    for_opt_comb_vec_f32(simd, rop, v0, v0, t);
  }
  cc.add(p, ctx.vl * 4);
  cc.sub(n_rem, ctx.vl);
  cc.cmp(n_rem, ctx.vl);
  cc.jge(l_u1);
  cc.bind(l_u1_end);

  ujit::Vec hr = emit_hreduce_f32(ctx, rop, v0);
  for_opt_comb_scalar_f32(simd, rop, out_s, out_s, hr);

  asmjit::Label l_sc = cc.new_label();
  cc.test(n_rem, n_rem);
  cc.jle(l_done);
  cc.bind(l_sc);
  {
    ujit::Vec sv = simd.new_vec128();
    simd.v_loadu32_f32(sv, x86::ptr(p, 0));
    for_opt_comb_scalar_f32(simd, rop, out_s, out_s, sv);
  }
  cc.add(p, 4);
  cc.sub(n_rem, 1);
  cc.jnz(l_sc);

  cc.bind(l_done);
  vregs[op.outputs[0]] = out_s;
  return true;
}

}  // namespace

bool try_emit_fast_reduce_for(EmitCtx& ctx, const ForOp& op, const std::vector<x86::Gp>& indices,
                              std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs) {
  if (op.iter_args.size() != 1 || op.outputs.size() != 1) return false;
  const KernelIR& ir = ctx.ir;
  const int32_t for_dim = static_cast<int32_t>(indices.size());

  std::vector<uint8_t> dep_iv(ir.values.size(), 0);
  for (OpId oid : ir.regions[op.body].ops) {
    const Op& bop = ir.ops[oid];
    if (bop.erased) continue;
    uint8_t d = 0;
    if (bop.is<IndexOp>() && bop.as<IndexOp>().dim_idx == for_dim) {
      d = 1;
    } else {
      for_each_use(bop, [&](ValId u) { if (u < dep_iv.size()) d |= dep_iv[u]; });
    }
    for_each_def(bop, [&](ValId v) { if (v < dep_iv.size()) dep_iv[v] = d; });
  }

  if (try_emit_inner_tile_reduce_for(ctx, op, for_dim, dep_iv, vregs)) return true;
  if (try_emit_outer_tile_reduce_for(ctx, op, for_dim, dep_iv, vregs, tile_bufs)) return true;
  return false;
}

}  // namespace tileir::ujit_detail
