module tileir.backend.cuda_ptx.ptx;

import std;

namespace tileir::cuda {

std::string ptx_float_lit(float v) {
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  return std::format("0f{:08X}", bits);
}

std::string emit_elem_op(PtxBuilder& b, ElemOp op,
                         const std::string& a, const std::string& br,
                         const std::string& cr, bool has_tanh_approx) {
  std::string d = b.new_f();
  switch (op) {
    case ElemOp::Add: b.emit("add.f32 {}, {}, {};", d, a, br); break;
    case ElemOp::Sub: b.emit("sub.f32 {}, {}, {};", d, a, br); break;
    case ElemOp::Mul: b.emit("mul.f32 {}, {}, {};", d, a, br); break;
    case ElemOp::Div: {
      b.emit("div.rn.f32 {}, {}, {};", d, a, br);
      break;
    }
    case ElemOp::Max: b.emit("max.f32 {}, {}, {};", d, a, br); break;
    case ElemOp::Min: b.emit("min.f32 {}, {}, {};", d, a, br); break;
    case ElemOp::Neg: b.emit("neg.f32 {}, {};", d, a); break;
    case ElemOp::Abs: b.emit("abs.f32 {}, {};", d, a); break;
    case ElemOp::Sqrt: b.emit("sqrt.rn.f32 {}, {};", d, a); break;
    case ElemOp::Floor: b.emit("cvt.rmi.f32.f32 {}, {};", d, a); break;
    case ElemOp::CmpGt: {
      std::string p = b.new_p();
      b.emit("setp.gt.f32 {}, {}, {};", p, a, br);
      b.emit("selp.f32 {}, {}, {}, {};", d, ptx_float_lit(1.0f), ptx_float_lit(0.0f), p);
      break;
    }
    case ElemOp::CmpLt: {
      std::string p = b.new_p();
      b.emit("setp.lt.f32 {}, {}, {};", p, a, br);
      b.emit("selp.f32 {}, {}, {}, {};", d, ptx_float_lit(1.0f), ptx_float_lit(0.0f), p);
      break;
    }
    case ElemOp::CmpEq: {
      std::string p = b.new_p();
      b.emit("setp.eq.f32 {}, {}, {};", p, a, br);
      b.emit("selp.f32 {}, {}, {}, {};", d, ptx_float_lit(1.0f), ptx_float_lit(0.0f), p);
      break;
    }
    case ElemOp::Select: {
      std::string p = b.new_p();
      b.emit("setp.ne.f32 {}, {}, {};", p, a, ptx_float_lit(0.0f));
      b.emit("selp.f32 {}, {}, {}, {};", d, br, cr, p);
      break;
    }
    case ElemOp::Fma: b.emit("fma.rn.f32 {}, {}, {}, {};", d, a, br, cr); break;
    case ElemOp::Fms: {
      std::string nc = b.new_f();
      b.emit("neg.f32 {}, {};", nc, cr);
      b.emit("fma.rn.f32 {}, {}, {}, {};", d, a, br, nc);
      break;
    }
    case ElemOp::Fnma: {
      std::string na = b.new_f();
      b.emit("neg.f32 {}, {};", na, a);
      b.emit("fma.rn.f32 {}, {}, {}, {};", d, na, br, cr);
      break;
    }
    case ElemOp::Rsqrt: b.emit("rsqrt.approx.f32 {}, {};", d, a); break;
    case ElemOp::Exp: {
      std::string t = b.new_f();
      b.emit("mul.f32 {}, {}, {};", t, a, ptx_float_lit(1.4426950408889634f));  // log2(e)
      b.emit("ex2.approx.ftz.f32 {}, {};", d, t);
      break;
    }
    case ElemOp::Exp2: b.emit("ex2.approx.ftz.f32 {}, {};", d, a); break;
    case ElemOp::Log: {
      std::string t = b.new_f();
      b.emit("lg2.approx.ftz.f32 {}, {};", t, a);
      b.emit("mul.f32 {}, {}, {};", d, t, ptx_float_lit(0.6931471805599453f));  // ln(2)
      break;
    }
    case ElemOp::Log2: b.emit("lg2.approx.ftz.f32 {}, {};", d, a); break;
    case ElemOp::Sin: b.emit("sin.approx.f32 {}, {};", d, a); break;
    case ElemOp::Cos: b.emit("cos.approx.f32 {}, {};", d, a); break;
    case ElemOp::Tanh: {
      if (has_tanh_approx) {
        b.emit("tanh.approx.f32 {}, {};", d, a);
      } else {
        std::string t = b.new_f();
        std::string e = b.new_f();
        std::string num = b.new_f();
        std::string den = b.new_f();
        b.emit("mul.f32 {}, {}, {};", t, a, ptx_float_lit(2.8853900817779268f));  // 2*log2(e)
        b.emit("ex2.approx.ftz.f32 {}, {};", e, t);
        b.emit("sub.f32 {}, {}, {};", num, e, ptx_float_lit(1.0f));
        b.emit("add.f32 {}, {}, {};", den, e, ptx_float_lit(1.0f));
        b.emit("div.rn.f32 {}, {}, {};", d, num, den);
      }
      break;
    }
    case ElemOp::Erf: {
      // Abramowitz & Stegun 7.1.26 (max error <= 1.5e-7)
      std::string ax = b.new_f(), t = b.new_f(), denom = b.new_f(), poly = b.new_f();
      std::string e = b.new_f(), negx2 = b.new_f(), mag = b.new_f(), sgn = b.new_f();
      std::string pneg = b.new_p(), x2 = b.new_f(), k = b.new_f();
      b.emit("abs.f32 {}, {};", ax, a);
      b.emit("fma.rn.f32 {}, {}, {}, {};", denom, ax, ptx_float_lit(0.3275911f), ptx_float_lit(1.0f));
      b.emit("rcp.approx.f32 {}, {};", t, denom);
      b.emit("fma.rn.f32 {}, {}, {}, {};", poly, t, ptx_float_lit(1.061405429f), ptx_float_lit(-1.453152027f));
      b.emit("fma.rn.f32 {}, {}, {}, {};", poly, poly, t, ptx_float_lit(1.421413741f));
      b.emit("fma.rn.f32 {}, {}, {}, {};", poly, poly, t, ptx_float_lit(-0.284496736f));
      b.emit("fma.rn.f32 {}, {}, {}, {};", poly, poly, t, ptx_float_lit(0.254829592f));
      b.emit("mul.f32 {}, {}, {};", poly, poly, t);
      b.emit("mul.f32 {}, {}, {};", x2, a, a);
      b.emit("neg.f32 {}, {};", negx2, x2);
      b.emit("mul.f32 {}, {}, {};", k, negx2, ptx_float_lit(1.4426950408889634f));
      b.emit("ex2.approx.ftz.f32 {}, {};", e, k);
      b.emit("mul.f32 {}, {}, {};", mag, poly, e);
      b.emit("sub.f32 {}, {}, {};", mag, ptx_float_lit(1.0f), mag);
      b.emit("setp.lt.f32 {}, {}, {};", pneg, a, ptx_float_lit(0.0f));
      b.emit("neg.f32 {}, {};", sgn, mag);
      b.emit("selp.f32 {}, {}, {}, {};", d, sgn, mag, pneg);
      break;
    }
  }
  return d;
}

std::string emit_int_op(PtxBuilder& b, IntOp op,
                        const std::string& a, const std::string& br,
                        const std::string& cr) {
  std::string d = b.new_r();
  switch (op) {
    case IntOp::Add: b.emit("add.s32 {}, {}, {};", d, a, br); break;
    case IntOp::Sub: b.emit("sub.s32 {}, {}, {};", d, a, br); break;
    case IntOp::Mul: b.emit("mul.lo.s32 {}, {}, {};", d, a, br); break;
    case IntOp::Div: b.emit("div.s32 {}, {}, {};", d, a, br); break;
    case IntOp::Mod: b.emit("rem.s32 {}, {}, {};", d, a, br); break;
    case IntOp::Shl: b.emit("shl.b32 {}, {}, {};", d, a, br); break;
    case IntOp::Shr: b.emit("shr.s32 {}, {}, {};", d, a, br); break;
    case IntOp::And: b.emit("and.b32 {}, {}, {};", d, a, br); break;
    case IntOp::Or:  b.emit("or.b32 {}, {}, {};", d, a, br); break;
    case IntOp::Xor: b.emit("xor.b32 {}, {}, {};", d, a, br); break;
    case IntOp::Min: b.emit("min.s32 {}, {}, {};", d, a, br); break;
    case IntOp::Max: b.emit("max.s32 {}, {}, {};", d, a, br); break;
    case IntOp::CmpLt: { std::string p = b.new_p(); b.emit("setp.lt.s32 {}, {}, {};", p, a, br); b.emit("selp.s32 {}, 1, 0, {};", d, p); break; }
    case IntOp::CmpLe: { std::string p = b.new_p(); b.emit("setp.le.s32 {}, {}, {};", p, a, br); b.emit("selp.s32 {}, 1, 0, {};", d, p); break; }
    case IntOp::CmpGt: { std::string p = b.new_p(); b.emit("setp.gt.s32 {}, {}, {};", p, a, br); b.emit("selp.s32 {}, 1, 0, {};", d, p); break; }
    case IntOp::CmpGe: { std::string p = b.new_p(); b.emit("setp.ge.s32 {}, {}, {};", p, a, br); b.emit("selp.s32 {}, 1, 0, {};", d, p); break; }
    case IntOp::CmpEq: { std::string p = b.new_p(); b.emit("setp.eq.s32 {}, {}, {};", p, a, br); b.emit("selp.s32 {}, 1, 0, {};", d, p); break; }
    case IntOp::Select: { std::string p = b.new_p(); b.emit("setp.ne.s32 {}, {}, 0;", p, a); b.emit("selp.s32 {}, {}, {}, {};", d, br, cr, p); break; }
  }
  return d;
}

std::string emit_cast_op(PtxBuilder& b, CastOp op, const std::string& src,
                         DType /*src_dt*/, DType dst_dt) {
  if (op == CastOp::FpToSi) {
    std::string d = b.new_r();
    b.emit("cvt.rzi.s32.f32 {}, {};", d, src);
    return d;
  }
  if (op == CastOp::FpToSiRound) {
    std::string d = b.new_r();
    b.emit("cvt.rni.s32.f32 {}, {};", d, src);
    return d;
  }
  if (op == CastOp::SiToFp) {
    std::string d = b.new_f();
    b.emit("cvt.rn.f32.s32 {}, {};", d, src);
    return d;
  }
  // BitCast
  if (dtype_is_int(dst_dt)) {
    std::string d = b.new_r();
    b.emit("mov.b32 {}, {};", d, src);
    return d;
  }
  std::string d = b.new_f();
  b.emit("mov.b32 {}, {};", d, src);
  return d;
}

std::string emit_warp_reduce(PtxBuilder& b, ReduceOp op, const std::string& val_f) {
  std::string acc = b.new_f();
  b.emit("mov.f32 {}, {};", acc, val_f);
  std::string sh = b.new_f();
  for (uint32_t offset : {16u, 8u, 4u, 2u, 1u}) {
    b.emit("shfl.sync.bfly.b32 {}, {}, {}, 0x1f, 0xffffffff;", sh, acc, offset);
    if (op == ReduceOp::Sum) {
      b.emit("add.f32 {}, {}, {};", acc, acc, sh);
    } else {
      b.emit("max.f32 {}, {}, {};", acc, acc, sh);
    }
  }
  return acc;
}

std::string emit_block_reduce(PtxBuilder& b, ReduceOp op, const std::string& val_f,
                              const std::string& smem_base_u32, uint32_t num_warps,
                              const std::string& tid_r) {
  std::string w_red = emit_warp_reduce(b, op, val_f);
  if (num_warps <= 1) return w_red;

  std::string lane = b.new_r();
  std::string wid = b.new_r();
  std::string w_off = b.new_r();
  std::string w_addr = b.new_r();
  std::string p_lane0 = b.new_p();
  std::string p_w0 = b.new_p();
  std::string p_valid = b.new_p();
  std::string l_skip_w = b.new_label("br_st");
  std::string l_skip_r = b.new_label("br_w0");

  b.emit("and.b32 {}, {}, 31;", lane, tid_r);
  b.emit("shr.u32 {}, {}, 5;", wid, tid_r);
  b.emit("setp.eq.u32 {}, {}, 0;", p_lane0, lane);
  b.emit("@!{} bra {};", p_lane0, l_skip_w);
  b.emit("shl.b32 {}, {}, 2;", w_off, wid);
  b.emit("add.u32 {}, {}, {};", w_addr, smem_base_u32, w_off);
  b.emit("st.shared.f32 [{}], {};", w_addr, w_red);
  b.emit("{}:", l_skip_w);
  emit_bar_sync(b, 0);

  // Warp 0 reduces across all warp partials and broadcasts via smem[0]
  b.emit("setp.eq.u32 {}, {}, 0;", p_w0, wid);
  b.emit("@!{} bra {};", p_w0, l_skip_r);
  std::string partial = b.new_f();
  b.emit("mov.f32 {}, {};", partial, ptx_float_lit(op == ReduceOp::Sum ? 0.0f : -1e30f));
  b.emit("setp.lt.u32 {}, {}, {};", p_valid, lane, num_warps);
  std::string r_off = b.new_r();
  std::string r_addr = b.new_r();
  b.emit("shl.b32 {}, {}, 2;", r_off, lane);
  b.emit("add.u32 {}, {}, {};", r_addr, smem_base_u32, r_off);
  b.emit("@{} ld.shared.f32 {}, [{}];", p_valid, partial, r_addr);
  std::string b_red = emit_warp_reduce(b, op, partial);
  b.emit("@{} st.shared.f32 [{}], {};", p_lane0, smem_base_u32, b_red);
  b.emit("{}:", l_skip_r);
  emit_bar_sync(b, 0);

  std::string out = b.new_f();
  b.emit("ld.shared.f32 {}, [{}];", out, smem_base_u32);
  // Extra barrier so subsequent block reductions in the same loop don't overwrite smem[0] early.
  emit_bar_sync(b, 0);
  return out;
}

}  // namespace tileir::cuda
