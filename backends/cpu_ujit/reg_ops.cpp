module;
#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;

namespace tileir::ujit_detail {

using namespace asmjit;

namespace {

enum class FmaKind : uint8_t { Add = 0, Sub, NAdd };

ujit::Vec emit_fma_reg(EmitCtx& ctx, FmaKind kind, const ujit::Vec& a,
                       const ujit::Vec& b, const ujit::Vec& c, bool is_vec) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  ujit::Vec d = is_vec ? simd.new_vec() : simd.new_vec128();
  if (!ctx.target.has_fma) {
    ujit::Vec prod = is_vec ? simd.new_vec() : simd.new_vec128();
    if (is_vec) {
      simd.v_mul_f32(prod, a, b);
      if (kind == FmaKind::Add) simd.v_add_f32(d, prod, c);
      else if (kind == FmaKind::Sub) simd.v_sub_f32(d, prod, c);
      else simd.v_sub_f32(d, c, prod);
    } else {
      simd.s_mul_f32(prod, a, b);
      if (kind == FmaKind::Add) simd.s_add_f32(d, prod, c);
      else if (kind == FmaKind::Sub) simd.s_sub_f32(d, prod, c);
      else simd.s_sub_f32(d, c, prod);
    }
    return d;
  }
  simd.v_mov(d, c);
  if (!is_vec) {
    if (kind == FmaKind::Add) cc.vfmadd231ss(d.xmm(), a.xmm(), b.xmm());
    else if (kind == FmaKind::Sub) cc.vfmsub231ss(d.xmm(), a.xmm(), b.xmm());
    else cc.vfnmadd231ss(d.xmm(), a.xmm(), b.xmm());
    return d;
  }
  if (ctx.is_avx512) {
    if (kind == FmaKind::Add) cc.vfmadd231ps(d.zmm(), a.zmm(), b.zmm());
    else if (kind == FmaKind::Sub) cc.vfmsub231ps(d.zmm(), a.zmm(), b.zmm());
    else cc.vfnmadd231ps(d.zmm(), a.zmm(), b.zmm());
  } else if (ctx.is_avx2) {
    if (kind == FmaKind::Add) cc.vfmadd231ps(d.ymm(), a.ymm(), b.ymm());
    else if (kind == FmaKind::Sub) cc.vfmsub231ps(d.ymm(), a.ymm(), b.ymm());
    else cc.vfnmadd231ps(d.ymm(), a.ymm(), b.ymm());
  } else {
    if (kind == FmaKind::Add) cc.vfmadd231ps(d.xmm(), a.xmm(), b.xmm());
    else if (kind == FmaKind::Sub) cc.vfmsub231ps(d.xmm(), a.xmm(), b.xmm());
    else cc.vfnmadd231ps(d.xmm(), a.xmm(), b.xmm());
  }
  return d;
}

}  // namespace

ujit::Vec emit_elem_reg(EmitCtx& ctx, ElemOp elem_op, const ujit::Vec& a,
                        const ujit::Vec& b, const ujit::Vec& c, bool is_vec) {
  auto& simd = ctx.simd;
  ujit::Vec d = is_vec ? simd.new_vec() : simd.new_vec128();
  switch (elem_op) {
    case ElemOp::Add: if (is_vec) simd.v_add_f32(d, a, b); else simd.s_add_f32(d, a, b); break;
    case ElemOp::Sub: if (is_vec) simd.v_sub_f32(d, a, b); else simd.s_sub_f32(d, a, b); break;
    case ElemOp::Mul: if (is_vec) simd.v_mul_f32(d, a, b); else simd.s_mul_f32(d, a, b); break;
    case ElemOp::Div: if (is_vec) simd.v_div_f32(d, a, b); else simd.s_div_f32(d, a, b); break;
    case ElemOp::Max: if (is_vec) simd.v_max_f32(d, a, b); else simd.s_max_f32(d, a, b); break;
    case ElemOp::Min: if (is_vec) simd.v_min_f32(d, a, b); else simd.s_min_f32(d, a, b); break;
    case ElemOp::Neg: simd.v_xor_f32(d, a, emit_const_f32_vec(simd, -0.0f, is_vec)); break;
    case ElemOp::Abs: simd.v_and_f32(d, a, emit_const_f32_vec(simd, std::bit_cast<float>(0x7FFFFFFFu), is_vec)); break;
    case ElemOp::Sqrt: if (is_vec) simd.v_sqrt_f32(d, a); else simd.s_sqrt_f32(d, a); break;
    case ElemOp::Floor: if (is_vec) simd.v_floor_f32(d, a); else simd.s_floor_f32(d, a); break;
    case ElemOp::CmpGt: if (is_vec) simd.v_cmp_gt_f32(d, a, b); else simd.s_cmp_gt_f32(d, a, b); break;
    case ElemOp::CmpLt: if (is_vec) simd.v_cmp_lt_f32(d, a, b); else simd.s_cmp_lt_f32(d, a, b); break;
    case ElemOp::CmpEq: if (is_vec) simd.v_cmp_eq_f32(d, a, b); else simd.s_cmp_eq_f32(d, a, b); break;
    case ElemOp::Select: {
      if (ctx.is_avx512) {
        simd.v_mov(d, a);
        if (is_vec) ctx.cc.vpternlogd(d.zmm(), b.zmm(), c.zmm(), 0xCA);
        else ctx.cc.vpternlogd(d.xmm(), b.xmm(), c.xmm(), 0xCA);
      } else if (ctx.is_avx2) {
        if (is_vec) ctx.cc.vblendvps(d.ymm(), c.ymm(), b.ymm(), a.ymm());
        else ctx.cc.vblendvps(d.xmm(), c.xmm(), b.xmm(), a.xmm());
      } else {
        ujit::Vec tp = is_vec ? simd.new_vec() : simd.new_vec128();
        ujit::Vec fp = is_vec ? simd.new_vec() : simd.new_vec128();
        simd.v_and_f32(tp, b, a);
        simd.v_andn_f32(fp, a, c);
        simd.v_or_f32(d, tp, fp);
      }
      break;
    }
    case ElemOp::Fma: return emit_fma_reg(ctx, FmaKind::Add, a, b, c, is_vec);
    case ElemOp::Fms: return emit_fma_reg(ctx, FmaKind::Sub, a, b, c, is_vec);
    case ElemOp::Fnma: return emit_fma_reg(ctx, FmaKind::NAdd, a, b, c, is_vec);
    default: break;  // Transcendentals are lowered by LowerMathPass before codegen.
  }
  return d;
}

ujit::Vec emit_int_reg(EmitCtx& ctx, const IntElemOpNode& op, const ujit::Vec& a,
                       const ujit::Vec& b, const ujit::Vec& c, bool is_vec) {
  auto& simd = ctx.simd;
  ujit::Vec d = is_vec ? simd.new_vec() : simd.new_vec128();
  if (op.op == IntOp::Div || op.op == IntOp::Mod) {
    x86::Gp ga = simd.new_gp32(), gb = simd.new_gp32(), rem = simd.new_gp32();
    simd.s_mov_u32(ga, a.xmm());
    simd.s_mov_u32(gb, b.xmm());
    ctx.cc.cdq(rem, ga);
    ctx.cc.idiv(rem, ga, gb);
    simd.s_mov_u32(d.xmm(), op.op == IntOp::Div ? ga : rem);
    return d;
  }
  if (op.op == IntOp::Shl || op.op == IntOp::Shr) {
    const Op& rhs_op = ctx.ir.ops[ctx.ir.values[op.inputs[1]].def_op];
    if (rhs_op.is<ConstI32Op>() && rhs_op.as<ConstI32Op>().scalar_idx < 0) {
      int32_t sh = rhs_op.as<ConstI32Op>().value;
      if (op.op == IntOp::Shl) simd.v_slli_i32(d, a, sh);
      else simd.v_srai_i32(d, a, sh);
      return d;
    }
    x86::Gp ga = simd.new_gp32(), gb = simd.new_gp32();
    simd.s_mov_u32(ga, a.xmm());
    simd.s_mov_u32(gb, b.xmm());
    if (op.op == IntOp::Shl) ctx.cc.shl(ga, gb.r8());
    else ctx.cc.sar(ga, gb.r8());
    simd.s_mov_u32(d.xmm(), ga);
    return d;
  }
  switch (op.op) {
    case IntOp::Add: simd.v_add_i32(d, a, b); break;
    case IntOp::Sub: simd.v_sub_i32(d, a, b); break;
    case IntOp::Mul: simd.v_mul_i32(d, a, b); break;
    case IntOp::And: simd.v_and_i32(d, a, b); break;
    case IntOp::Or:  simd.v_or_i32(d, a, b); break;
    case IntOp::Xor: simd.v_xor_i32(d, a, b); break;
    case IntOp::Min: simd.v_min_i32(d, a, b); break;
    case IntOp::Max: simd.v_max_i32(d, a, b); break;
    case IntOp::CmpLt: simd.v_cmp_lt_i32(d, a, b); break;
    case IntOp::CmpLe: simd.v_cmp_le_i32(d, a, b); break;
    case IntOp::CmpGt: simd.v_cmp_gt_i32(d, a, b); break;
    case IntOp::CmpGe: simd.v_cmp_ge_i32(d, a, b); break;
    case IntOp::CmpEq: simd.v_cmp_eq_i32(d, a, b); break;
    case IntOp::Select: {
      if (ctx.is_avx512) {
        simd.v_mov(d, a);
        if (is_vec) ctx.cc.vpternlogd(d.zmm(), b.zmm(), c.zmm(), 0xCA);
        else ctx.cc.vpternlogd(d.xmm(), b.xmm(), c.xmm(), 0xCA);
      } else {
        ujit::Vec tp = is_vec ? simd.new_vec() : simd.new_vec128();
        ujit::Vec fp = is_vec ? simd.new_vec() : simd.new_vec128();
        simd.v_and_i32(tp, b, a);
        simd.v_andn_i32(fp, a, c);
        simd.v_or_i32(d, tp, fp);
      }
      break;
    }
    default: break;
  }
  return d;
}

ujit::Vec emit_cast_reg(EmitCtx& ctx, CastOp cast_op, const ujit::Vec& a, bool is_vec) {
  auto& simd = ctx.simd;
  ujit::Vec d = is_vec ? simd.new_vec() : simd.new_vec128();
  switch (cast_op) {
    case CastOp::FpToSi:
      if (is_vec) simd.v_cvt_trunc_f32_to_i32(d, a);
      else {
        x86::Gp g = simd.new_gp32();
        simd.s_cvt_trunc_f32_to_int(g, a);
        simd.s_mov_u32(d.xmm(), g);
      }
      break;
    case CastOp::FpToSiRound:
      if (is_vec) simd.v_cvt_round_f32_to_i32(d, a);
      else {
        x86::Gp g = simd.new_gp32();
        simd.s_cvt_round_f32_to_int(g, a);
        simd.s_mov_u32(d.xmm(), g);
      }
      break;
    case CastOp::SiToFp:
      if (is_vec) simd.v_cvt_i32_to_f32(d, a);
      else {
        x86::Gp g = simd.new_gp32();
        simd.s_mov_u32(g, a.xmm());
        simd.s_cvt_int_to_f32(d, g);
      }
      break;
    case CastOp::BitCast:
      simd.v_mov(d, a);
      break;
  }
  return d;
}

}  // namespace tileir::ujit_detail
