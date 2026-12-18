#pragma once

#include "native.hpp"

namespace tilefusion::host::detail::cpu {

// Standalone fallback helpers for hosts without F16C (called only on tail/SSE2).
inline float f16_bits_to_f32(std::uint32_t bits) {
  return std::bit_cast<_Float16>(static_cast<std::uint16_t>(bits));
}

inline std::uint32_t f32_to_f16_bits(float value) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
}

// Mask table for AVX2 vmaskmovps: kMaskTable[8 - rem .. 15 - rem] has `rem` active lanes.
alignas(32) inline constexpr std::int32_t kAvxMaskTable[16] = {
    -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};

// Single source of truth for AVX2 / SSE2 vector & scalar L2 math emission.
struct SimdOps {
  asmjit::x86::Compiler& c;
  Simd& simd;
  bool wide;  // true = AVX2 (8x f32), false = SSE2 (4x f32)

  SimdOps(asmjit::x86::Compiler& compiler, Simd& ujit)
      : c(compiler), simd(ujit), wide(ujit.use_256bit_simd()) {}

  int lanes() const { return wide ? 8 : 4; }
  int vec_bytes() const { return wide ? 32 : 16; }

  asmjit::x86::Vec fconst(float number) {
    auto v = simd.new_vec();
    simd.v_broadcast_f32(v, c.new_float_const(asmjit::ConstPoolScope::kLocal, number));
    return v;
  }

  asmjit::x86::Vec uconst(std::uint32_t number) {
    auto v = simd.new_vec();
    simd.v_broadcast_u32(v, c.new_uint32_const(asmjit::ConstPoolScope::kLocal, number));
    return v;
  }

  template <class R, class A>
  void invoke1(R (*fn)(A), const asmjit::Reg& in, const asmjit::Reg& out) {
    asmjit::InvokeNode* node = nullptr;
    check(c.invoke(asmjit::Out(node), std::uintptr_t(fn), asmjit::FuncSignature::build<R, A>()));
    node->set_arg(0, in);
    node->set_ret(0, out);
  }

  // Full-width vector load/store (f32 or f16 via F16C; SSE2 without F16C falls back per lane).
  asmjit::x86::Vec load_vec(asmjit::x86::Gp base, asmjit::x86::Gp col, bool half) {
    namespace x = asmjit::x86;
    auto v = simd.new_vec();
    if (!half) {
      simd.v_loaduvec_f32(v, x::ptr(base, col, 2));
      return v;
    }
    if (simd.has_f16c()) {
      if (wide) c.vcvtph2ps(v.ymm(), x::xmmword_ptr(base, col, 1));
      else c.vcvtph2ps(v.xmm(), x::qword_ptr(base, col, 1));
      return v;
    }
    // Software f16 fallback when F16C is unavailable (e.g. TILEFUSION_CPU_ISA=sse2).
    auto tmp = c.new_stack(32, 32);
    for (int i = 0; i < lanes(); ++i) {
      auto bits = c.new_gp32();
      auto s = c.new_xmm_ss();
      c.movzx(bits, x::word_ptr(base, col, 1, i * 2));
      invoke1(f16_bits_to_f32, bits, s);
      simd.v_storeu32_f32(tmp.clone_adjusted(i * 4), s);
    }
    simd.v_loaduvec_f32(v, tmp);
    return v;
  }

  void store_vec(asmjit::x86::Gp base, asmjit::x86::Gp col, asmjit::x86::Vec v, bool half) {
    namespace x = asmjit::x86;
    if (!half) {
      simd.v_storeuvec_f32(x::ptr(base, col, 2), v);
      return;
    }
    if (simd.has_f16c()) {
      if (wide) c.vcvtps2ph(x::xmmword_ptr(base, col, 1), v.ymm(), 0);
      else c.vcvtps2ph(x::qword_ptr(base, col, 1), v.xmm(), 0);
      return;
    }
    auto tmp = c.new_stack(32, 32);
    simd.v_storeuvec_f32(tmp, v);
    for (int i = 0; i < lanes(); ++i) {
      auto s = c.new_xmm_ss();
      auto bits = c.new_gp32();
      simd.v_loadu32_f32(s, tmp.clone_adjusted(i * 4));
      invoke1(f32_to_f16_bits, s, bits);
      c.mov(x::word_ptr(base, col, 1, i * 2), bits.r16());
    }
  }

  asmjit::x86::Vec load_scalar(asmjit::x86::Gp base, asmjit::x86::Gp col, bool half) {
    namespace x = asmjit::x86;
    auto out = c.new_xmm_ss();
    if (!half) {
      simd.v_loadu32_f32(out, x::dword_ptr(base, col, 2));
      return out;
    }
    auto bits = c.new_gp32();
    c.movzx(bits, x::word_ptr(base, col, 1));
    if (simd.has_f16c()) {
      c.vmovd(out, bits);
      c.vcvtph2ps(out, out);
    } else {
      invoke1(f16_bits_to_f32, bits, out);
    }
    return out;
  }

  void store_scalar(asmjit::x86::Gp base, asmjit::x86::Gp col, asmjit::x86::Vec val, bool half) {
    namespace x = asmjit::x86;
    if (!half) {
      simd.v_storeu32_f32(x::dword_ptr(base, col, 2), val);
      return;
    }
    auto bits = c.new_gp32();
    if (simd.has_f16c()) {
      auto tmp = c.new_xmm();
      c.vcvtps2ph(tmp, val.xmm(), 0);
      c.vmovd(bits, tmp);
    } else {
      invoke1(f32_to_f16_bits, val.xmm(), bits);
    }
    c.mov(x::word_ptr(base, col, 1), bits.r16());
  }

  // Vector mask from rem in [1..7] for AVX2 vmaskmovps.
  asmjit::x86::Vec avx_tail_mask(asmjit::x86::Gp rem) {
    namespace x = asmjit::x86;
    auto ptr = c.new_gp_ptr();
    auto off = c.new_gp64();
    c.mov(ptr, std::uintptr_t(kAvxMaskTable + 8));
    c.mov(off, rem);
    c.shl(off, 2);
    c.sub(ptr, off);
    auto mask = c.new_ymm();
    c.vmovdqu(mask, x::ymmword_ptr(ptr));
    return mask;
  }

  asmjit::x86::Vec v_sqrt(asmjit::x86::Vec a) {
    auto out = simd.new_vec();
    if (wide) c.vsqrtps(out.ymm(), a.ymm());
    else c.sqrtps(out.xmm(), a.xmm());
    return out;
  }

  asmjit::x86::Vec v_rsqrt(asmjit::x86::Vec a) {
    auto out = simd.new_vec();
    simd.v_div_f32(out, fconst(1.0f), v_sqrt(a));
    return out;
  }

  // Predicate 1 = LT, 2 = LE, 4 = NEQ (valid on both SSE2 and AVX2).
  asmjit::x86::Vec v_cmp_mask(asmjit::x86::Vec a, asmjit::x86::Vec b, int pred) {
    auto out = simd.new_vec();
    if (wide) {
      c.vcmpps(out.ymm(), a.ymm(), b.ymm(), pred);
    } else {
      c.movaps(out.xmm(), a.xmm());
      c.cmpps(out.xmm(), b.xmm(), pred);
    }
    return out;
  }

  asmjit::x86::Vec v_ge(asmjit::x86::Vec a, asmjit::x86::Vec b) {
    auto out = simd.new_vec();
    simd.v_and_f32(out, v_cmp_mask(b, a, 2), fconst(1.0f));  // b <= a
    return out;
  }

  asmjit::x86::Vec v_lt(asmjit::x86::Vec a, asmjit::x86::Vec b) {
    auto out = simd.new_vec();
    simd.v_and_f32(out, v_cmp_mask(a, b, 1), fconst(1.0f));  // a < b
    return out;
  }

  asmjit::x86::Vec v_select(asmjit::x86::Vec cond, asmjit::x86::Vec yes, asmjit::x86::Vec no) {
    auto zero = simd.new_vec();
    simd.v_zero_f(zero);
    auto mask = v_cmp_mask(cond, zero, 4);  // cond != 0
    auto out = simd.new_vec();
    simd.v_xor_f32(out, yes, no);
    simd.v_and_f32(out, out, mask);
    simd.v_xor_f32(out, out, no);
    return out;
  }

  // exp(x) = 2^n * exp(r), |r| <= log(2)/2 (degree-6 Taylor < 2e-7, exact 0 for x <= -88).
  asmjit::x86::Vec v_exp(asmjit::x86::Vec val) {
    auto y = simd.new_vec();
    simd.v_min_f32(y, val, fconst(88.0f));
    simd.v_max_f32(y, y, fconst(-88.0f));

    auto n_i = simd.new_vec(), n_f = simd.new_vec();
    simd.v_mul_f32(n_f, y, fconst(1.44269504f));
    simd.v_cvt_round_f32_to_i32(n_i, n_f);
    simd.v_cvt_i32_to_f32(n_f, n_i);

    auto r = simd.new_vec();
    simd.v_madd_f32(r, n_f, fconst(-0.69314718f), y);

    auto scale = simd.new_vec();
    simd.v_add_i32(scale, n_i, uconst(127));
    simd.v_slli_u32(scale, scale, 23);

    auto p = fconst(1.0f / 720.0f);
    for (float coeff : {1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f}) {
      simd.v_madd_f32(p, p, r, fconst(coeff));
    }
    auto out = simd.new_vec();
    simd.v_mul_f32(out, scale, p);
    // Flush underflow (including -inf) cleanly to 0.0f.
    auto valid = v_cmp_mask(fconst(-87.5f), val, 1);  // -87.5 < val
    simd.v_and_f32(out, out, valid);
    return out;
  }

  // log(x) via IEEE-754 mantissa/exponent split + odd polynomial in t=(m-1)/(m+1) (< 1e-7).
  asmjit::x86::Vec v_log(asmjit::x86::Vec x) {
    auto exp_i = simd.new_vec();
    auto mant = simd.new_vec();
    if (wide) {
      c.vpsrld(exp_i.ymm(), x.ymm(), 23);
      c.vpsubd(exp_i.ymm(), exp_i.ymm(), uconst(127).ymm());
      c.vpand(mant.ymm(), x.ymm(), uconst(0x007fffffu).ymm());
      c.vpor(mant.ymm(), mant.ymm(), uconst(0x3f800000u).ymm());
    } else {
      c.movdqa(exp_i.xmm(), x.xmm());
      c.psrld(exp_i.xmm(), 23);
      c.psubd(exp_i.xmm(), uconst(127).xmm());
      c.movdqa(mant.xmm(), x.xmm());
      c.pand(mant.xmm(), uconst(0x007fffffu).xmm());
      c.por(mant.xmm(), uconst(0x3f800000u).xmm());
    }
    auto exp_f = simd.new_vec();
    simd.v_cvt_i32_to_f32(exp_f, exp_i);

    // Fold m in [sqrt(2), 2) into [sqrt(2)/2, sqrt(2)) for rapid series convergence.
    auto hi = v_cmp_mask(fconst(1.41421356f), mant, 1);  // sqrt(2) < mant
    auto half_m = simd.new_vec(), exp_p1 = simd.new_vec();
    simd.v_mul_f32(half_m, mant, fconst(0.5f));
    simd.v_add_f32(exp_p1, exp_f, fconst(1.0f));
    auto m_adj = simd.new_vec(), e_adj = simd.new_vec();
    simd.v_xor_f32(m_adj, half_m, mant);
    simd.v_and_f32(m_adj, m_adj, hi);
    simd.v_xor_f32(m_adj, m_adj, mant);
    simd.v_xor_f32(e_adj, exp_p1, exp_f);
    simd.v_and_f32(e_adj, e_adj, hi);
    simd.v_xor_f32(e_adj, e_adj, exp_f);

    auto num = simd.new_vec(), den = simd.new_vec(), t = simd.new_vec(), t2 = simd.new_vec();
    simd.v_sub_f32(num, m_adj, fconst(1.0f));
    simd.v_add_f32(den, m_adj, fconst(1.0f));
    simd.v_div_f32(t, num, den);
    simd.v_mul_f32(t2, t, t);

    auto poly = fconst(1.0f / 9.0f);
    for (float coeff : {1.0f / 7.0f, 1.0f / 5.0f, 1.0f / 3.0f, 1.0f}) {
      simd.v_madd_f32(poly, poly, t2, fconst(coeff));
    }
    auto out = simd.new_vec();
    simd.v_mul_f32(poly, poly, t);
    simd.v_mul_f32(poly, poly, fconst(2.0f));
    simd.v_madd_f32(out, e_adj, fconst(0.69314718f), poly);
    return out;
  }

  asmjit::x86::Vec v_silu(asmjit::x86::Vec x) {
    auto neg = simd.new_vec(), denom = simd.new_vec(), out = simd.new_vec();
    simd.v_zero_f(neg);
    simd.v_sub_f32(neg, neg, x);
    simd.v_add_f32(denom, v_exp(neg), fconst(1.0f));
    simd.v_div_f32(out, x, denom);
    return out;
  }

  asmjit::x86::Vec v_cast_f16_roundtrip(asmjit::x86::Vec v) {
    if (simd.has_f16c()) {
      auto h = c.new_xmm();
      auto out = simd.new_vec();
      if (wide) {
        c.vcvtps2ph(h, v.ymm(), 0);
        c.vcvtph2ps(out.ymm(), h);
      } else {
        c.vcvtps2ph(h, v.xmm(), 0);
        c.vcvtph2ps(out.xmm(), h);
      }
      return out;
    }
    auto tmp = c.new_stack(32, 32);
    simd.v_storeuvec_f32(tmp, v);
    for (int i = 0; i < lanes(); ++i) {
      auto s = c.new_xmm_ss();
      auto bits = c.new_gp32();
      simd.v_loadu32_f32(s, tmp.clone_adjusted(i * 4));
      invoke1(f32_to_f16_bits, s, bits);
      invoke1(f16_bits_to_f32, bits, s);
      simd.v_storeu32_f32(tmp.clone_adjusted(i * 4), s);
    }
    auto out = simd.new_vec();
    simd.v_loaduvec_f32(out, tmp);
    return out;
  }

  // Horizontal sum/max of a vector register into lane 0 of an xmm.
  asmjit::x86::Vec v_hreduce(asmjit::x86::Vec v, bool is_max) {
    auto lo = c.new_xmm();
    if (wide) {
      auto hi = c.new_xmm();
      c.vextractf128(hi, v.ymm(), 1);
      if (is_max) c.vmaxps(lo, v.xmm(), hi);
      else c.vaddps(lo, v.xmm(), hi);
    } else {
      c.movaps(lo, v.xmm());
    }
    auto shuf = c.new_xmm();
    if (wide) {
      c.vmovhlps(shuf, lo, lo);
      if (is_max) c.vmaxps(lo, lo, shuf);
      else c.vaddps(lo, lo, shuf);
      c.vshufps(shuf, lo, lo, 0x55);
      if (is_max) c.vmaxss(lo, lo, shuf);
      else c.vaddss(lo, lo, shuf);
    } else {
      c.movhlps(shuf, lo);
      if (is_max) c.maxps(lo, shuf);
      else c.addps(lo, shuf);
      c.movaps(shuf, lo);
      c.shufps(shuf, shuf, 0x55);
      if (is_max) c.maxss(lo, shuf);
      else c.addss(lo, shuf);
    }
    return lo;
  }
};

}  // namespace tilefusion::host::detail::cpu
