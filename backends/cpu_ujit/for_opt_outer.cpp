module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;
import :for_opt_internal;

namespace tileir::ujit_detail {

// Pattern B: Outer-axis 1xBI tile reduction ForOp -> 4x-unrolled register accumulation.
bool try_emit_outer_tile_reduce_for(EmitCtx& ctx, const ForOp& op, int32_t for_dim,
                                    const std::vector<uint8_t>& dep_iv,
                                    const std::vector<ujit::Vec>& vregs,
                                    std::vector<TileBuf>& tile_bufs) {
  const KernelIR& ir = ctx.ir;
  const ValId iv = op.iter_args[0];
  if (!is_tile_val(ir, iv) || op.lb != 0 || op.step != 1) return false;

  const Shape& sh = ir.values[iv].type.shape;
  const int32_t TM = (sh.size() >= 2) ? sh[0] : 1;
  const int32_t BI = (sh.size() >= 2) ? sh[1] : static_cast<int32_t>(shape_numel(sh));
  if (TM != 1 || BI <= 0 || BI > ctx.vl) return false;
  const bool exact_zmm = (BI == 16 && ctx.is_avx512);
  const bool exact_ymm = (BI == 8 && ctx.is_avx2);
  const bool exact_xmm = (BI == 4);
  if (!exact_zmm && !exact_ymm && !exact_xmm && !ctx.is_avx512) return false;

  const LoadOp* load_p = nullptr;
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
  if (!load_p || !elem_p || !yield_p) return false;
  if (!is_tile_val(ir, load_p->output)) return false;
  if (ir.values[load_p->output].type.shape != sh) return false;
  const int32_t sc = load_p->strides.size() > 1 ? load_p->strides[1] : 1;
  if (sc != 1 || load_p->mask_val != kInvalidVal) return false;
  if (ir.params[load_p->param_idx].is_write ||
      ir.params[load_p->param_idx].storage_dtype != DType::F32) {
    return false;
  }

  if (elem_p->op != ElemOp::Add && elem_p->op != ElemOp::Max) return false;
  const ReduceOp rop = (elem_p->op == ElemOp::Add) ? ReduceOp::Sum : ReduceOp::Max;
  if (elem_p->inputs.size() != 2) return false;
  const bool match_comb = (elem_p->inputs[0] == iv && elem_p->inputs[1] == load_p->output) ||
                          (elem_p->inputs[1] == iv && elem_p->inputs[0] == load_p->output);
  if (!match_comb || yield_p->values.size() != 1 || yield_p->values[0] != elem_p->output) {
    return false;
  }

  std::vector<ValId> base_terms;
  ValId stride_v = kInvalidVal;
  bool unit_stride = false;
  if (load_p->offset_val == kInvalidVal ||
      !for_opt_decompose_linear_iv(ir, load_p->offset_val, for_dim, dep_iv, base_terms, stride_v, unit_stride) ||
      (!unit_stride && stride_v == kInvalidVal)) {
    return false;
  }
  for (ValId t : base_terms) {
    if (!for_opt_val_ready_outside(ir, t, vregs)) return false;
  }
  if (stride_v != kInvalidVal && !for_opt_val_ready_outside(ir, stride_v, vregs)) return false;

  const bool has_bounds = (load_p->bound_r != kInvalidVal || load_p->bound_c != kInvalidVal);
  if (has_bounds) {
    if (load_p->bound_r == kInvalidVal || load_p->bound_c == kInvalidVal) return false;
    if (!for_opt_is_for_iv(ir, load_p->coord_r, for_dim)) return false;
    if (!for_opt_bound_matches_ub(ir, load_p->bound_r, op)) return false;
    if (dep_iv[load_p->coord_c] || dep_iv[load_p->bound_c]) return false;
    if (!for_opt_val_ready_outside(ir, load_p->coord_c, vregs) ||
        !for_opt_val_ready_outside(ir, load_p->bound_c, vregs)) {
      return false;
    }
    if (!for_opt_pad_is_identity(ir, load_p->pad_val, rop)) return false;
  }

  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const float id_val = (rop == ReduceOp::Sum) ? 0.0f : -1e30f;

  TileBuf dst = alloc_dense_tile(ctx, sh);
  const TileBuf& init_tb = tile_bufs[op.init_args[0]];

  // Copy init tile into dst first so any early exit or masked tail preserves init_val.
  for (int32_t c = 0; c < BI; ++c) {
    ujit::Vec s = simd.new_vec128();
    simd.v_loadu32_f32(s, x86::ptr(init_tb.ptr, c * 4));
    simd.v_storeu32_f32(x86::ptr(dst.ptr, c * 4), s);
  }

  x86::Gp r_rem = simd.new_gp64("ored_r");
  if (op.ub_val != kInvalidVal) {
    x86::Gp ub32 = simd.new_gp32();
    simd.s_mov_u32(ub32, vregs[op.ub_val].xmm());
    cc.movsxd(r_rem, ub32);
  } else {
    simd.mov(r_rem, op.ub);
  }

  asmjit::Label l_done = cc.new_label();
  cc.test(r_rem, r_rem);
  cc.jle(l_done);

  x86::Gp base_off = for_opt_emit_sum_terms_i64(ctx, base_terms, vregs);
  x86::Gp p = simd.new_gp64("ored_ptr");
  cc.lea(p, x86::ptr(ctx.ptrs[load_p->param_idx], base_off, 2));

  x86::Gp stride_b = simd.new_gp64("ored_sb");
  if (unit_stride) {
    simd.mov(stride_b, 4);
  } else {
    x86::Gp se = for_opt_load_i64_outside(ctx, stride_v, vregs);
    cc.lea(stride_b, x86::ptr(0, se, 2));
  }
  x86::Gp stride_b2 = simd.new_gp64("ored_sb2");
  x86::Gp stride_b3 = simd.new_gp64("ored_sb3");
  x86::Gp stride_b4 = simd.new_gp64("ored_sb4");
  cc.lea(stride_b2, x86::ptr(stride_b, stride_b));
  cc.lea(stride_b3, x86::ptr(stride_b2, stride_b));
  cc.lea(stride_b4, x86::ptr(stride_b2, stride_b2));

  x86::Gp valid_c = simd.new_gp64("ored_vc");
  simd.mov(valid_c, BI);
  asmjit::Label l_partial = cc.new_label();
  if (has_bounds) {
    x86::Gp cc_g = for_opt_load_i64_outside(ctx, load_p->coord_c, vregs);
    x86::Gp bc = for_opt_load_i64_outside(ctx, load_p->bound_c, vregs);
    cc.test(cc_g, cc_g);
    cc.js(l_done);
    cc.mov(valid_c, bc);
    cc.sub(valid_c, cc_g);
    cc.test(valid_c, valid_c);
    cc.jle(l_done);
    x86::Gp cap = simd.new_gp64();
    simd.mov(cap, BI);
    cc.cmp(valid_c, cap);
    cc.cmovg(valid_c, cap);
    cc.cmp(valid_c, cap);
    cc.jl(l_partial);
  }

  // Full-width fast path (valid_c == BI): 4x-unrolled register accumulation.
  if (exact_zmm || (!exact_ymm && !exact_xmm && ctx.is_avx512)) {
    x86::KReg k_full = cc.new_kw("ored_kfull");
    if (!exact_zmm) {
      x86::Gp mg = simd.new_gp32();
      simd.mov(mg, static_cast<uint32_t>((1u << static_cast<uint32_t>(BI)) - 1u));
      cc.kmovw(k_full, mg);
    }
    ujit::Vec idv = emit_const_f32_vec(simd, id_val, true);
    ujit::Vec a0 = simd.new_vec(), a1 = simd.new_vec(), a2 = simd.new_vec(), a3 = simd.new_vec();
    simd.v_mov(a0, idv);
    if (exact_zmm) cc.vmovups(a0.zmm(), x86::ptr(dst.ptr, 0));
    else cc.k(k_full).vmovups(a0.zmm(), x86::ptr(dst.ptr, 0));
    simd.v_mov(a1, idv);
    simd.v_mov(a2, idv);
    simd.v_mov(a3, idv);

    auto emit_step_zmm = [&](ujit::Vec& acc, const x86::Mem& mem) {
      if (exact_zmm) {
        if (rop == ReduceOp::Sum) cc.vaddps(acc.zmm(), acc.zmm(), mem);
        else cc.vmaxps(acc.zmm(), acc.zmm(), mem);
      } else {
        ujit::Vec tmp = simd.new_vec();
        simd.v_mov(tmp, idv);
        cc.k(k_full).vmovups(tmp.zmm(), mem);
        for_opt_comb_vec_f32(simd, rop, acc, acc, tmp);
      }
    };

    asmjit::Label l4 = cc.new_label(), l4e = cc.new_label();
    cc.cmp(r_rem, 4);
    cc.jl(l4e);
    cc.bind(l4);
    emit_step_zmm(a0, x86::ptr(p, 0));
    emit_step_zmm(a1, x86::ptr(p, stride_b));
    emit_step_zmm(a2, x86::ptr(p, stride_b2));
    emit_step_zmm(a3, x86::ptr(p, stride_b3));
    cc.add(p, stride_b4);
    cc.sub(r_rem, 4);
    cc.cmp(r_rem, 4);
    cc.jge(l4);
    cc.bind(l4e);

    for_opt_comb_vec_f32(simd, rop, a0, a0, a1);
    for_opt_comb_vec_f32(simd, rop, a2, a2, a3);
    for_opt_comb_vec_f32(simd, rop, a0, a0, a2);

    asmjit::Label l1 = cc.new_label(), l1e = cc.new_label();
    cc.test(r_rem, r_rem);
    cc.jle(l1e);
    cc.bind(l1);
    emit_step_zmm(a0, x86::ptr(p, 0));
    cc.add(p, stride_b);
    cc.sub(r_rem, 1);
    cc.jnz(l1);
    cc.bind(l1e);

    if (exact_zmm) cc.vmovups(x86::ptr(dst.ptr, 0), a0.zmm());
    else cc.k(k_full).vmovups(x86::ptr(dst.ptr, 0), a0.zmm());
  } else if (exact_ymm) {
    ujit::Vec s_id = emit_const_f32_vec(simd, id_val, false);
    ujit::Vec a0 = simd.new_vec256(), a1 = simd.new_vec256(),
              a2 = simd.new_vec256(), a3 = simd.new_vec256();
    cc.vmovups(a0.ymm(), x86::ptr(dst.ptr, 0));
    cc.vbroadcastss(a1.ymm(), s_id.xmm());
    cc.vmovaps(a2.ymm(), a1.ymm());
    cc.vmovaps(a3.ymm(), a1.ymm());

    auto comb_ymm_mem = [&](const x86::Vec& acc, const x86::Mem& mem) {
      if (rop == ReduceOp::Sum) cc.vaddps(acc, acc, mem);
      else cc.vmaxps(acc, acc, mem);
    };
    auto comb_ymm = [&](const x86::Vec& d, const x86::Vec& x, const x86::Vec& y) {
      if (rop == ReduceOp::Sum) cc.vaddps(d, x, y);
      else cc.vmaxps(d, x, y);
    };

    asmjit::Label l4 = cc.new_label(), l4e = cc.new_label();
    cc.cmp(r_rem, 4);
    cc.jl(l4e);
    cc.bind(l4);
    comb_ymm_mem(a0.ymm(), x86::ptr(p, 0));
    comb_ymm_mem(a1.ymm(), x86::ptr(p, stride_b));
    comb_ymm_mem(a2.ymm(), x86::ptr(p, stride_b2));
    comb_ymm_mem(a3.ymm(), x86::ptr(p, stride_b3));
    cc.add(p, stride_b4);
    cc.sub(r_rem, 4);
    cc.cmp(r_rem, 4);
    cc.jge(l4);
    cc.bind(l4e);

    comb_ymm(a0.ymm(), a0.ymm(), a1.ymm());
    comb_ymm(a2.ymm(), a2.ymm(), a3.ymm());
    comb_ymm(a0.ymm(), a0.ymm(), a2.ymm());

    asmjit::Label l1 = cc.new_label(), l1e = cc.new_label();
    cc.test(r_rem, r_rem);
    cc.jle(l1e);
    cc.bind(l1);
    comb_ymm_mem(a0.ymm(), x86::ptr(p, 0));
    cc.add(p, stride_b);
    cc.sub(r_rem, 1);
    cc.jnz(l1);
    cc.bind(l1e);
    cc.vmovups(x86::ptr(dst.ptr, 0), a0.ymm());
  } else {
    // exact_xmm (BI == 4)
    ujit::Vec a0 = simd.new_vec128(), a1 = simd.new_vec128(),
              a2 = simd.new_vec128(), a3 = simd.new_vec128();
    ujit::Vec s_id = emit_const_f32_vec(simd, id_val, false);
    if (ctx.is_avx2) {
      cc.vmovups(a0.xmm(), x86::ptr(dst.ptr, 0));
      cc.vbroadcastss(a1.xmm(), s_id.xmm());
    } else {
      cc.movups(a0.xmm(), x86::ptr(dst.ptr, 0));
      simd.v_swizzle_f32x4(a1, s_id, ujit::swizzle(0, 0, 0, 0));
    }
    simd.v_mov(a2, a1);
    simd.v_mov(a3, a1);

    auto comb_xmm = [&](ujit::Vec& acc, const x86::Mem& mem) {
      ujit::Vec t = simd.new_vec128();
      if (ctx.is_avx2) cc.vmovups(t.xmm(), mem);
      else cc.movups(t.xmm(), mem);
      if (rop == ReduceOp::Sum) {
        if (ctx.is_avx2) cc.vaddps(acc.xmm(), acc.xmm(), t.xmm());
        else cc.addps(acc.xmm(), t.xmm());
      } else {
        if (ctx.is_avx2) cc.vmaxps(acc.xmm(), acc.xmm(), t.xmm());
        else cc.maxps(acc.xmm(), t.xmm());
      }
    };
    auto comb_xmm_r = [&](ujit::Vec& d, const ujit::Vec& x) {
      if (rop == ReduceOp::Sum) {
        if (ctx.is_avx2) cc.vaddps(d.xmm(), d.xmm(), x.xmm());
        else cc.addps(d.xmm(), x.xmm());
      } else {
        if (ctx.is_avx2) cc.vmaxps(d.xmm(), d.xmm(), x.xmm());
        else cc.maxps(d.xmm(), x.xmm());
      }
    };

    asmjit::Label l4 = cc.new_label(), l4e = cc.new_label();
    cc.cmp(r_rem, 4);
    cc.jl(l4e);
    cc.bind(l4);
    comb_xmm(a0, x86::ptr(p, 0));
    comb_xmm(a1, x86::ptr(p, stride_b));
    comb_xmm(a2, x86::ptr(p, stride_b2));
    comb_xmm(a3, x86::ptr(p, stride_b3));
    cc.add(p, stride_b4);
    cc.sub(r_rem, 4);
    cc.cmp(r_rem, 4);
    cc.jge(l4);
    cc.bind(l4e);

    comb_xmm_r(a0, a1);
    comb_xmm_r(a2, a3);
    comb_xmm_r(a0, a2);

    asmjit::Label l1 = cc.new_label(), l1e = cc.new_label();
    cc.test(r_rem, r_rem);
    cc.jle(l1e);
    cc.bind(l1);
    comb_xmm(a0, x86::ptr(p, 0));
    cc.add(p, stride_b);
    cc.sub(r_rem, 1);
    cc.jnz(l1);
    cc.bind(l1e);
    if (ctx.is_avx2) cc.vmovups(x86::ptr(dst.ptr, 0), a0.xmm());
    else cc.movups(x86::ptr(dst.ptr, 0), a0.xmm());
  }

  if (has_bounds) {
    cc.jmp(l_done);
    cc.bind(l_partial);
    if (ctx.is_avx512) {
      alignas(32) static constexpr uint16_t kMasks[16] = {
          0x0000, 0x0001, 0x0003, 0x0007, 0x000F, 0x001F, 0x003F, 0x007F,
          0x00FF, 0x01FF, 0x03FF, 0x07FF, 0x0FFF, 0x1FFF, 0x3FFF, 0x7FFF};
      x86::Mem m_tbl = cc.new_const(asmjit::ConstPoolScope::kLocal, kMasks, sizeof(kMasks));
      x86::Gp tbl_p = simd.new_gp64();
      cc.lea(tbl_p, m_tbl);
      x86::KReg k_m = cc.new_kw("ored_km");
      cc.kmovw(k_m, x86::word_ptr(tbl_p, valid_c, 1));
      ujit::Vec idv = emit_const_f32_vec(simd, id_val, true);
      ujit::Vec acc = simd.new_vec();
      simd.v_mov(acc, idv);
      cc.k(k_m).vmovups(acc.zmm(), x86::ptr(dst.ptr, 0));
      asmjit::Label lp = cc.new_label();
      cc.bind(lp);
      ujit::Vec tmp = simd.new_vec();
      simd.v_mov(tmp, idv);
      cc.k(k_m).vmovups(tmp.zmm(), x86::ptr(p, 0));
      for_opt_comb_vec_f32(simd, rop, acc, acc, tmp);
      cc.add(p, stride_b);
      cc.sub(r_rem, 1);
      cc.jnz(lp);
      cc.k(k_m).vmovups(x86::ptr(dst.ptr, 0), acc.zmm());
    } else {
      asmjit::Label l_row = cc.new_label();
      cc.bind(l_row);
      x86::Gp ci = simd.new_gp64();
      simd.mov(ci, 0);
      asmjit::Label l_col = cc.new_label();
      cc.bind(l_col);
      ujit::Vec av = simd.new_vec128(), lv = simd.new_vec128();
      simd.v_loadu32_f32(av, x86::ptr(dst.ptr, ci, 2));
      simd.v_loadu32_f32(lv, x86::ptr(p, ci, 2));
      for_opt_comb_scalar_f32(simd, rop, av, av, lv);
      simd.v_storeu32_f32(x86::ptr(dst.ptr, ci, 2), av);
      cc.add(ci, 1);
      cc.cmp(ci, valid_c);
      cc.jl(l_col);
      cc.add(p, stride_b);
      cc.sub(r_rem, 1);
      cc.jnz(l_row);
    }
  }

  cc.bind(l_done);
  tile_bufs[op.outputs[0]] = dst;
  return true;
}

}  // namespace tileir::ujit_detail
