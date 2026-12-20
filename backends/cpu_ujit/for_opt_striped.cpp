module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;
import :for_opt_internal;

namespace tileir::ujit_detail {

namespace {

// Evaluate an i32 SSA expression tree depending only on static constants and d0_gp (dim 0),
// returning false if it depends on any other dim or unsupported op.
bool eval_d0_only_i64(EmitCtx& ctx, ValId v, x86::Gp d0_gp, x86::Gp& out) {
  const KernelIR& ir = ctx.ir;
  int32_t c = 0;
  if (for_opt_eval_static_i32(ir, v, c)) {
    out = ctx.simd.new_gp64();
    ctx.simd.mov(out, c);
    return true;
  }
  if (v == kInvalidVal || v >= ir.values.size()) return false;
  OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return false;
  const Op& op = ir.ops[def];
  if (op.is<IndexOp>()) {
    if (op.as<IndexOp>().dim_idx != 0) return false;
    out = ctx.simd.new_gp64();
    ctx.cc.mov(out, d0_gp);
    return true;
  }
  if (op.is<IntElemOpNode>()) {
    const auto& p = op.as<IntElemOpNode>();
    if (p.inputs.size() != 2) return false;
    x86::Gp a, b;
    if (!eval_d0_only_i64(ctx, p.inputs[0], d0_gp, a) ||
        !eval_d0_only_i64(ctx, p.inputs[1], d0_gp, b)) {
      return false;
    }
    if (p.op == IntOp::Add) {
      out = ctx.simd.new_gp64();
      ctx.cc.lea(out, x86::ptr(a, b));
      return true;
    }
    if (p.op == IntOp::Mul) {
      out = ctx.simd.new_gp64();
      ctx.cc.mov(out, a);
      ctx.cc.imul(out, b);
      return true;
    }
  }
  return false;
}

bool is_d1_scaled(const KernelIR& ir, ValId v, int32_t scale) {
  if (v == kInvalidVal || v >= ir.values.size()) return false;
  OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return false;
  const Op& op = ir.ops[def];
  if (scale == 1 && op.is<IndexOp>() && op.as<IndexOp>().dim_idx == 1) return true;
  if (!op.is<IntElemOpNode>()) return false;
  const auto& p = op.as<IntElemOpNode>();
  if (p.op != IntOp::Mul || p.inputs.size() != 2) return false;
  int32_t c = 0;
  if (for_opt_is_for_iv(ir, p.inputs[0], 1) && for_opt_eval_static_i32(ir, p.inputs[1], c) && c == scale) return true;
  if (for_opt_is_for_iv(ir, p.inputs[1], 1) && for_opt_eval_static_i32(ir, p.inputs[0], c) && c == scale) return true;
  return false;
}

bool decompose_d0_plus_d1_scaled(const KernelIR& ir, ValId v, int32_t scale,
                                 std::vector<ValId>& d0_terms, bool& seen_d1) {
  if (is_d1_scaled(ir, v, scale)) {
    if (seen_d1) return false;
    seen_d1 = true;
    return true;
  }
  if (v == kInvalidVal || v >= ir.values.size()) return false;
  OpId def = ir.values[v].def_op;
  if (def != kInvalidOp && def < ir.ops.size() && ir.ops[def].is<IntElemOpNode>()) {
    const auto& p = ir.ops[def].as<IntElemOpNode>();
    if (p.op == IntOp::Add && p.inputs.size() == 2) {
      return decompose_d0_plus_d1_scaled(ir, p.inputs[0], scale, d0_terms, seen_d1) &&
             decompose_d0_plus_d1_scaled(ir, p.inputs[1], scale, d0_terms, seen_d1);
    }
  }
  d0_terms.push_back(v);
  return true;
}

}  // namespace

void try_advance_striped_outer_reduce_2d(EmitCtx& ctx, const MapOp& op,
                                         x86::Gp d0_gp, x86::Gp d1_gp, x86::Gp d1_end) {
  const KernelIR& ir = ctx.ir;
  if (op.grid.size() != 2) return;

  const ForOp* fop = nullptr;
  const StoreOp* sop = nullptr;
  for (OpId oid : ir.regions[op.body].ops) {
    const Op& bop = ir.ops[oid];
    if (bop.erased) continue;
    if (bop.is<IndexOp>() || bop.is<ConstI32Op>() || bop.is<ConstF32Op>() ||
        bop.is<IntElemOpNode>()) {
      continue;
    }
    if (bop.is<ForOp>()) {
      if (fop) return;
      fop = &bop.as<ForOp>();
    } else if (bop.is<StoreOp>()) {
      if (sop) return;
      sop = &bop.as<StoreOp>();
    } else {
      return;
    }
  }
  if (!fop || !sop) return;
  if (fop->iter_args.size() != 1 || fop->outputs.size() != 1 ||
      fop->lb != 0 || fop->step != 1 || fop->ub_val != kInvalidVal || fop->ub <= 0) {
    return;
  }

  const ValId iv = fop->iter_args[0];
  if (!is_tile_val(ir, iv)) return;
  const Shape& sh = ir.values[iv].type.shape;
  const int32_t TM = (sh.size() >= 2) ? sh[0] : 1;
  const int32_t BI = (sh.size() >= 2) ? sh[1] : static_cast<int32_t>(shape_numel(sh));
  const int32_t strip_elems = ctx.vl * 4;
  if (TM != 1 || BI <= 0 || (strip_elems % BI) != 0) return;
  const int32_t S = strip_elems / BI;

  float init_val = 0.0f;
  if (!for_opt_eval_static_f32(ir, fop->init_args[0], init_val)) return;

  // Inspect ForOp body: LoadOp(1xBI) + ElemOp(Add/Max) + YieldOp.
  const LoadOp* lop = nullptr;
  const ElemOpNode* eop = nullptr;
  const YieldOp* yop = nullptr;
  std::vector<uint8_t> dep_r(ir.values.size(), 0);
  for (OpId oid : ir.regions[fop->body].ops) {
    const Op& bop = ir.ops[oid];
    if (bop.erased) continue;
    uint8_t d = 0;
    if (bop.is<IndexOp>() && bop.as<IndexOp>().dim_idx == 2) d = 1;
    else for_each_use(bop, [&](ValId u) { if (u < dep_r.size()) d |= dep_r[u]; });
    for_each_def(bop, [&](ValId v) { if (v < dep_r.size()) dep_r[v] = d; });

    if (bop.is<IndexOp>() || bop.is<ConstI32Op>() || bop.is<ConstF32Op>() ||
        bop.is<IntElemOpNode>()) {
      continue;
    }
    if (bop.is<LoadOp>()) {
      if (lop) return;
      lop = &bop.as<LoadOp>();
    } else if (bop.is<ElemOpNode>()) {
      if (eop) return;
      eop = &bop.as<ElemOpNode>();
    } else if (bop.is<YieldOp>()) {
      if (yop) return;
      yop = &bop.as<YieldOp>();
    } else {
      return;
    }
  }
  if (!lop || !eop || !yop) return;
  if (!is_tile_val(ir, lop->output) || ir.values[lop->output].type.shape != sh) return;
  const int32_t l_sc = lop->strides.size() > 1 ? lop->strides[1] : 1;
  if (l_sc != 1 || lop->mask_val != kInvalidVal || ir.params[lop->param_idx].is_write ||
      ir.params[lop->param_idx].storage_dtype != DType::F32) {
    return;
  }
  if (eop->op != ElemOp::Add && eop->op != ElemOp::Max) return;
  const ReduceOp rop = (eop->op == ElemOp::Add) ? ReduceOp::Sum : ReduceOp::Max;
  if (eop->inputs.size() != 2) return;
  const bool comb_ok = (eop->inputs[0] == iv && eop->inputs[1] == lop->output) ||
                       (eop->inputs[1] == iv && eop->inputs[0] == lop->output);
  if (!comb_ok || yop->values.size() != 1 || yop->values[0] != eop->output) return;

  // StoreOp checks.
  const int32_t s_sc = sop->strides.size() > 1 ? sop->strides[1] : 1;
  if (sop->value != fop->outputs[0] || sop->mask_val != kInvalidVal || s_sc != 1 ||
      ir.params[sop->param_idx].storage_dtype != DType::F32) {
    return;
  }

  // Decompose LoadOp offset = in_d0_terms + d1 * BI + r * stride_v.
  std::vector<ValId> load_non_r;
  ValId stride_v = kInvalidVal;
  bool unit_stride = false;
  if (lop->offset_val == kInvalidVal ||
      !for_opt_decompose_linear_iv(ir, lop->offset_val, 2, dep_r, load_non_r, stride_v, unit_stride) ||
      (!unit_stride && stride_v == kInvalidVal)) {
    return;
  }
  std::vector<ValId> in_d0_terms;
  bool in_seen_d1 = false;
  for (ValId t : load_non_r) {
    if (!decompose_d0_plus_d1_scaled(ir, t, BI, in_d0_terms, in_seen_d1)) return;
  }
  if (!in_seen_d1) return;

  // Decompose StoreOp offset = out_d0_terms + d1 * BI.
  std::vector<ValId> out_d0_terms;
  bool out_seen_d1 = false;
  if (sop->offset_val == kInvalidVal ||
      !decompose_d0_plus_d1_scaled(ir, sop->offset_val, BI, out_d0_terms, out_seen_d1) ||
      !out_seen_d1) {
    return;
  }

  // Bounds verification.
  int32_t inner_bound = -1;
  if (lop->bound_r != kInvalidVal || lop->bound_c != kInvalidVal) {
    if (lop->bound_r == kInvalidVal || lop->bound_c == kInvalidVal) return;
    if (!for_opt_is_for_iv(ir, lop->coord_r, 2) || !for_opt_bound_matches_ub(ir, lop->bound_r, *fop)) return;
    if (!is_d1_scaled(ir, lop->coord_c, BI)) return;
    if (!for_opt_eval_static_i32(ir, lop->bound_c, inner_bound) || inner_bound <= 0) return;
    if (!for_opt_pad_is_identity(ir, lop->pad_val, rop)) return;
  }
  if (sop->bound_r != kInvalidVal || sop->bound_c != kInvalidVal) {
    if (sop->bound_r == kInvalidVal || sop->bound_c == kInvalidVal) return;
    int32_t scr = 0, sbr = 0, sbc = 0;
    if (!for_opt_eval_static_i32(ir, sop->coord_r, scr) ||
        !for_opt_eval_static_i32(ir, sop->bound_r, sbr) || scr < 0 || scr >= sbr) {
      return;
    }
    if (!is_d1_scaled(ir, sop->coord_c, BI)) return;
    if (!for_opt_eval_static_i32(ir, sop->bound_c, sbc) || sbc <= 0) return;
    inner_bound = (inner_bound < 0) ? sbc : std::min(inner_bound, sbc);
  }

  // Emit striped loop advancing d1_gp by S blocks (= 4 * vl elements = 4 full SIMD vectors) per iter.
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;

  x86::Gp in_d0_off = simd.new_gp64("sred_in_d0");
  simd.mov(in_d0_off, 0);
  for (ValId t : in_d0_terms) {
    x86::Gp g;
    if (!eval_d0_only_i64(ctx, t, d0_gp, g)) return;
    cc.add(in_d0_off, g);
  }

  x86::Gp out_d0_off = simd.new_gp64("sred_out_d0");
  simd.mov(out_d0_off, 0);
  for (ValId t : out_d0_terms) {
    x86::Gp g;
    if (!eval_d0_only_i64(ctx, t, d0_gp, g)) return;
    cc.add(out_d0_off, g);
  }

  x86::Gp stride_b = simd.new_gp64("sred_sb");
  if (unit_stride) {
    simd.mov(stride_b, 4);
  } else {
    x86::Gp se;
    if (!eval_d0_only_i64(ctx, stride_v, d0_gp, se)) return;
    cc.lea(stride_b, x86::ptr(0, se, 2));
  }

  x86::Gp safe_end = simd.new_gp64("sred_end");
  cc.mov(safe_end, d1_end);
  if (inner_bound >= 0) {
    x86::Gp max_full = simd.new_gp64();
    simd.mov(max_full, inner_bound / BI);
    cc.cmp(safe_end, max_full);
    cc.cmovg(safe_end, max_full);
  }
  x86::Gp limit = simd.new_gp64("sred_lim");
  simd.sub(limit, safe_end, S);

  asmjit::Label l_strip = cc.new_label(), l_done = cc.new_label();
  cc.cmp(d1_gp, limit);
  cc.jg(l_done);

  ujit::Vec init_v = emit_const_f32_vec(simd, init_val, true);
  const int32_t vb = ctx.vl * 4;

  cc.bind(l_strip);
  {
    x86::Gp col_off = simd.new_gp64();
    cc.imul(col_off, d1_gp, BI);

    x86::Gp in_off = simd.new_gp64();
    cc.lea(in_off, x86::ptr(in_d0_off, col_off));
    x86::Gp p = simd.new_gp64("sred_p");
    cc.lea(p, x86::ptr(ctx.ptrs[lop->param_idx], in_off, 2));

    x86::Gp out_off = simd.new_gp64();
    cc.lea(out_off, x86::ptr(out_d0_off, col_off));
    x86::Gp out_p = simd.new_gp64("sred_op");
    cc.lea(out_p, x86::ptr(ctx.ptrs[sop->param_idx], out_off, 2));

    ujit::Vec a0 = simd.new_vec(), a1 = simd.new_vec(), a2 = simd.new_vec(), a3 = simd.new_vec();
    simd.v_mov(a0, init_v);
    simd.v_mov(a1, init_v);
    simd.v_mov(a2, init_v);
    simd.v_mov(a3, init_v);

    x86::Gp r_rem = simd.new_gp64();
    simd.mov(r_rem, fop->ub);
    asmjit::Label l_r = cc.new_label();
    cc.bind(l_r);
    {
      ujit::Vec t0 = simd.new_vec(), t1 = simd.new_vec(), t2 = simd.new_vec(), t3 = simd.new_vec();
      simd.v_loaduvec_f32(t0, x86::ptr(p, 0));
      simd.v_loaduvec_f32(t1, x86::ptr(p, vb));
      simd.v_loaduvec_f32(t2, x86::ptr(p, vb * 2));
      simd.v_loaduvec_f32(t3, x86::ptr(p, vb * 3));
      for_opt_comb_vec_f32(simd, rop, a0, a0, t0);
      for_opt_comb_vec_f32(simd, rop, a1, a1, t1);
      for_opt_comb_vec_f32(simd, rop, a2, a2, t2);
      for_opt_comb_vec_f32(simd, rop, a3, a3, t3);
    }
    cc.add(p, stride_b);
    cc.sub(r_rem, 1);
    cc.jnz(l_r);

    simd.v_storeuvec_f32(x86::ptr(out_p, 0), a0);
    simd.v_storeuvec_f32(x86::ptr(out_p, vb), a1);
    simd.v_storeuvec_f32(x86::ptr(out_p, vb * 2), a2);
    simd.v_storeuvec_f32(x86::ptr(out_p, vb * 3), a3);
  }
  cc.add(d1_gp, S);
  cc.cmp(d1_gp, limit);
  cc.jle(l_strip);
  cc.bind(l_done);
}

}  // namespace tileir::ujit_detail
