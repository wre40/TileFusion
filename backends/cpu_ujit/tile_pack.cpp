module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;

namespace tileir::ujit_detail {

namespace {

// Copies `count` contiguous f32 elements using widest available SIMD instructions (zero branches).
void emit_copy_f32_static(EmitCtx& ctx, x86::Gp dst, x86::Gp src, int32_t count) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  int32_t c = 0;
  if (ctx.is_avx512) {
    for (; c + 16 <= count; c += 16) {
      ujit::Vec v = simd.new_vec();
      simd.v_loaduvec_f32(v, x86::ptr(src, c * 4));
      simd.v_storeuvec_f32(x86::ptr(dst, c * 4), v);
    }
  }
  if (ctx.is_avx2) {
    for (; c + 8 <= count; c += 8) {
      ujit::Vec v = simd.new_vec256();
      cc.vmovups(v.ymm(), x86::ptr(src, c * 4));
      cc.vmovups(x86::ptr(dst, c * 4), v.ymm());
    }
  }
  for (; c + 4 <= count; c += 4) {
    ujit::Vec v = simd.new_vec128();
    simd.v_loadu128(v, x86::ptr(src, c * 4));
    simd.v_storeu128(x86::ptr(dst, c * 4), v);
  }
  for (; c + 2 <= count; c += 2) {
    ujit::Vec v = simd.new_vec128();
    simd.v_loadu64(v, x86::ptr(src, c * 4));
    simd.v_storeu64(x86::ptr(dst, c * 4), v);
  }
  for (; c < count; ++c) {
    ujit::Vec v = simd.new_vec128();
    simd.v_loadu32_f32(v, x86::ptr(src, c * 4));
    simd.v_storeu32_f32(x86::ptr(dst, c * 4), v);
  }
}

void emit_zero_f32_static(EmitCtx& ctx, x86::Gp dst, int32_t count, const ujit::Vec& vz) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  int32_t c = 0;
  if (ctx.is_avx512) {
    for (; c + 16 <= count; c += 16) simd.v_storeuvec_f32(x86::ptr(dst, c * 4), vz);
  }
  if (ctx.is_avx2) {
    for (; c + 8 <= count; c += 8) cc.vmovups(x86::ptr(dst, c * 4), vz.ymm());
  }
  for (; c + 4 <= count; c += 4) simd.v_storeu128(x86::ptr(dst, c * 4), vz.xmm());
  for (; c + 2 <= count; c += 2) simd.v_storeu64(x86::ptr(dst, c * 4), vz.xmm());
  for (; c < count; ++c) simd.v_storeu32_f32(x86::ptr(dst, c * 4), vz.xmm());
}

void emit_zero_strip_rows(EmitCtx& ctx, x86::Gp dst, x86::Gp k_cnt, int32_t strip_w) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  ujit::Vec vz = simd.new_vec();
  simd.v_zero_f(vz);
  x86::Gp pd = simd.new_gp64();
  x86::Gp rem = simd.new_gp64();
  cc.mov(pd, dst);
  cc.mov(rem, k_cnt);
  asmjit::Label l_z = cc.new_label();
  cc.bind(l_z);
  emit_zero_f32_static(ctx, pd, strip_w, vz);
  cc.add(pd, strip_w * 4);
  cc.sub(rem, 1);
  cc.jnz(l_z);
}

// 8x8 YMM in-register transpose: src[0..7, 0..7] -> dst[0..7, 0..7] (peak 16 YMM regs, zero spills).
void emit_transpose_8x8_ymm(EmitCtx& ctx, x86::Gp ps, x86::Gp pd,
                            int32_t src_sb, x86::Gp s1, x86::Gp s3, x86::Gp s4,
                            bool dyn, int32_t dst_sb) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  ujit::Vec r[8];
  for (int i = 0; i < 8; ++i) r[i] = simd.new_vec256();

  if (dyn) {
    x86::Gp ps_hi = simd.new_gp64();
    cc.lea(ps_hi, x86::ptr(ps, s4, 0));
    cc.vmovups(r[0].ymm(), x86::ptr(ps, 0));
    cc.vmovups(r[1].ymm(), x86::ptr(ps, s1, 0));
    cc.vmovups(r[2].ymm(), x86::ptr(ps, s1, 1));
    cc.vmovups(r[3].ymm(), x86::ptr(ps, s3, 0));
    cc.vmovups(r[4].ymm(), x86::ptr(ps_hi, 0));
    cc.vmovups(r[5].ymm(), x86::ptr(ps_hi, s1, 0));
    cc.vmovups(r[6].ymm(), x86::ptr(ps_hi, s1, 1));
    cc.vmovups(r[7].ymm(), x86::ptr(ps_hi, s3, 0));
  } else {
    for (int i = 0; i < 8; ++i) {
      cc.vmovups(r[i].ymm(), x86::ptr(ps, i * src_sb));
    }
  }

  ujit::Vec t[8];
  for (int i = 0; i < 8; ++i) t[i] = simd.new_vec256();
  for (int g = 0; g < 4; ++g) {
    cc.vunpcklps(t[2 * g].ymm(), r[2 * g].ymm(), r[2 * g + 1].ymm());
    cc.vunpckhps(t[2 * g + 1].ymm(), r[2 * g].ymm(), r[2 * g + 1].ymm());
  }

  // Reuse r[0..7] for stage 2 (64-bit shuffle within 128-bit lanes)
  cc.vshufps(r[0].ymm(), t[0].ymm(), t[2].ymm(), 0x44);
  cc.vshufps(r[1].ymm(), t[0].ymm(), t[2].ymm(), 0xEE);
  cc.vshufps(r[2].ymm(), t[1].ymm(), t[3].ymm(), 0x44);
  cc.vshufps(r[3].ymm(), t[1].ymm(), t[3].ymm(), 0xEE);
  cc.vshufps(r[4].ymm(), t[4].ymm(), t[6].ymm(), 0x44);
  cc.vshufps(r[5].ymm(), t[4].ymm(), t[6].ymm(), 0xEE);
  cc.vshufps(r[6].ymm(), t[5].ymm(), t[7].ymm(), 0x44);
  cc.vshufps(r[7].ymm(), t[5].ymm(), t[7].ymm(), 0xEE);

  // Reuse t[0..7] for stage 3 (128-bit cross-lane permute) and store
  for (int i = 0; i < 4; ++i) {
    cc.vperm2f128(t[i].ymm(), r[i].ymm(), r[i + 4].ymm(), 0x20);
    cc.vperm2f128(t[i + 4].ymm(), r[i].ymm(), r[i + 4].ymm(), 0x31);
  }
  for (int i = 0; i < 8; ++i) {
    cc.vmovups(x86::ptr(pd, i * dst_sb), t[i].ymm());
  }
}

// 4x4 XMM in-register transpose: src[0..3, 0..3] -> dst[0..3, 0..3].
void emit_transpose_4x4_xmm(EmitCtx& ctx, x86::Gp ps, x86::Gp pd,
                            int32_t src_sb, x86::Gp s1, x86::Gp s3,
                            bool dyn, int32_t dst_sb) {
  auto& simd = ctx.simd;
  ujit::Vec r0 = simd.new_vec128(), r1 = simd.new_vec128();
  ujit::Vec r2 = simd.new_vec128(), r3 = simd.new_vec128();
  simd.v_loadu128(r0, x86::ptr(ps, 0));
  if (dyn) {
    simd.v_loadu128(r1, x86::ptr(ps, s1, 0));
    simd.v_loadu128(r2, x86::ptr(ps, s1, 1));
    simd.v_loadu128(r3, x86::ptr(ps, s3, 0));
  } else {
    simd.v_loadu128(r1, x86::ptr(ps, src_sb));
    simd.v_loadu128(r2, x86::ptr(ps, 2 * src_sb));
    simd.v_loadu128(r3, x86::ptr(ps, 3 * src_sb));
  }
  ujit::Vec t0 = simd.new_vec128(), t1 = simd.new_vec128();
  ujit::Vec t2 = simd.new_vec128(), t3 = simd.new_vec128();
  simd.v_interleave_lo_u32(t0, r0, r1);
  simd.v_interleave_hi_u32(t1, r0, r1);
  simd.v_interleave_lo_u32(t2, r2, r3);
  simd.v_interleave_hi_u32(t3, r2, r3);
  ujit::Vec c0 = simd.new_vec128(), c1 = simd.new_vec128();
  ujit::Vec c2 = simd.new_vec128(), c3 = simd.new_vec128();
  simd.v_interleave_lo_u64(c0, t0, t2);
  simd.v_interleave_hi_u64(c1, t0, t2);
  simd.v_interleave_lo_u64(c2, t1, t3);
  simd.v_interleave_hi_u64(c3, t1, t3);
  simd.v_storeu128(x86::ptr(pd, 0), c0);
  simd.v_storeu128(x86::ptr(pd, dst_sb), c1);
  simd.v_storeu128(x86::ptr(pd, 2 * dst_sb), c2);
  simd.v_storeu128(x86::ptr(pd, 3 * dst_sb), c3);
}

// Packs src[0..k_gp-1, 0..d_rem-1] -> dst[0..k_gp-1, 0..strip_w-1] (zero-filling [d_rem, strip_w)).
void emit_pack_contiguous_strip(EmitCtx& ctx, x86::Gp dst_strip, const TileBuf& src,
                                x86::Gp src_ptr, int32_t strip_w,
                                x86::Gp k_gp, x86::Gp d_rem_dyn) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const bool dyn = src.is_dynamic_stride();

  asmjit::Label l_full = cc.new_label();
  asmjit::Label l_done = cc.new_label();

  if (d_rem_dyn.is_valid()) {
    asmjit::Label l_partial = cc.new_label();
    cc.cmp(d_rem_dyn, strip_w);
    cc.jge(l_full);
    cc.test(d_rem_dyn, d_rem_dyn);
    cc.jg(l_partial);
    emit_zero_strip_rows(ctx, dst_strip, k_gp, strip_w);
    cc.jmp(l_done);

    // Partial-width boundary path: copy d_rem_dyn floats, zero-fill [d_rem_dyn, strip_w).
    cc.bind(l_partial);
    x86::Gp ps = simd.new_gp64();
    x86::Gp pd = simd.new_gp64();
    x86::Gp r_cnt = simd.new_gp64();
    x86::Gp d_lim = simd.new_gp64();
    cc.mov(ps, src_ptr);
    cc.mov(pd, dst_strip);
    cc.mov(r_cnt, k_gp);
    cc.movsxd(d_lim, d_rem_dyn);
    ujit::Vec vz128 = simd.new_vec128();
    simd.v_zero_f(vz128);

    asmjit::Label l_pr = cc.new_label();
    cc.bind(l_pr);
    x86::Gp c_idx = simd.new_gp64();
    cc.xor_(c_idx, c_idx);
    asmjit::Label l_cp_v = cc.new_label(), l_cp_s = cc.new_label(), l_pad_s = cc.new_label();
    asmjit::Label l_pr_next = cc.new_label();
    if (strip_w >= ctx.vl) {
      x86::Gp v_lim = simd.new_gp64();
      cc.mov(v_lim, d_lim);
      cc.sub(v_lim, ctx.vl);
      cc.bind(l_cp_v);
      cc.cmp(c_idx, v_lim);
      cc.jg(l_cp_s);
      ujit::Vec v = simd.new_vec();
      simd.v_loaduvec_f32(v, x86::ptr(ps, c_idx, 2));
      simd.v_storeuvec_f32(x86::ptr(pd, c_idx, 2), v);
      cc.add(c_idx, ctx.vl);
      cc.jmp(l_cp_v);
    }
    cc.bind(l_cp_s);
    cc.cmp(c_idx, d_lim);
    cc.jge(l_pad_s);
    {
      ujit::Vec s = simd.new_vec128();
      simd.v_loadu32_f32(s, x86::ptr(ps, c_idx, 2));
      simd.v_storeu32_f32(x86::ptr(pd, c_idx, 2), s);
    }
    cc.add(c_idx, 1);
    cc.jmp(l_cp_s);

    cc.bind(l_pad_s);
    cc.cmp(c_idx, strip_w);
    cc.jge(l_pr_next);
    simd.v_storeu32_f32(x86::ptr(pd, c_idx, 2), vz128);
    cc.add(c_idx, 1);
    cc.jmp(l_pad_s);

    cc.bind(l_pr_next);
    if (dyn) cc.add(ps, src.row_stride_bytes);
    else cc.add(ps, src.row_stride * 4);
    cc.add(pd, strip_w * 4);
    cc.sub(r_cnt, 1);
    cc.jnz(l_pr);
    cc.jmp(l_done);
  }

  // Fast interior path: full strip_w copy per k-row.
  cc.bind(l_full);
  x86::Gp ps = simd.new_gp64();
  x86::Gp pd = simd.new_gp64();
  x86::Gp r_cnt = simd.new_gp64();
  cc.mov(ps, src_ptr);
  cc.mov(pd, dst_strip);
  cc.mov(r_cnt, k_gp);
  asmjit::Label l_fr = cc.new_label();
  cc.bind(l_fr);
  emit_copy_f32_static(ctx, pd, ps, strip_w);
  if (dyn) cc.add(ps, src.row_stride_bytes);
  else cc.add(ps, src.row_stride * 4);
  cc.add(pd, strip_w * 4);
  cc.sub(r_cnt, 1);
  cc.jnz(l_fr);

  cc.bind(l_done);
}

// Transposes src[0..R_gp-1, 0..k_gp-1] -> dst[0..k_gp-1, 0..strip_w-1] (zero-filling [R_gp, strip_w)).
void emit_pack_transposed_strip(EmitCtx& ctx, x86::Gp dst_strip, const TileBuf& src,
                                x86::Gp src_ptr, int32_t strip_w,
                                x86::Gp k_gp, x86::Gp d_rem_dyn) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const bool dyn = src.is_dynamic_stride();
  const int32_t src_sb = src.row_stride * 4;
  const int32_t dst_sb = strip_w * 4;

  x86::Gp R_gp = simd.new_gp64();
  if (d_rem_dyn.is_valid()) cc.movsxd(R_gp, d_rem_dyn);
  else simd.mov(R_gp, strip_w);

  asmjit::Label l_done = cc.new_label();
  if (d_rem_dyn.is_valid()) {
    asmjit::Label l_nonempty = cc.new_label();
    cc.test(R_gp, R_gp);
    cc.jg(l_nonempty);
    emit_zero_strip_rows(ctx, dst_strip, k_gp, strip_w);
    cc.jmp(l_done);
    cc.bind(l_nonempty);
  }

  x86::Gp s1{}, s3{}, s4{}, s8{};
  if (dyn) {
    s1 = src.row_stride_bytes;
    s3 = simd.new_gp64();
    s4 = simd.new_gp64();
    cc.lea(s3, x86::ptr(s1, s1, 1));
    cc.lea(s4, x86::ptr(s3, s1, 0));
    if (ctx.is_avx2 && strip_w >= 8) {
      s8 = simd.new_gp64();
      cc.lea(s8, x86::ptr(s4, s4, 0));
    }
  }

  x86::Gp ps_row = simd.new_gp64();
  x86::Gp pd_col = simd.new_gp64();
  x86::Gp r_rem = simd.new_gp64();
  cc.mov(ps_row, src_ptr);
  cc.mov(pd_col, dst_strip);
  cc.mov(r_rem, R_gp);

  // Stage 1: 8-row AVX2/AVX-512 YMM transpose strips (64 floats per 8x8 block).
  if (ctx.is_avx2 && strip_w >= 8) {
    asmjit::Label l_r8_done = cc.new_label();
    asmjit::Label l_r8 = cc.new_label();
    cc.bind(l_r8);
    cc.cmp(r_rem, 8);
    cc.jl(l_r8_done);

    x86::Gp ps = simd.new_gp64();
    x86::Gp pd = simd.new_gp64();
    x86::Gp c_rem = simd.new_gp64();
    cc.mov(ps, ps_row);
    cc.mov(pd, pd_col);
    cc.mov(c_rem, k_gp);

    asmjit::Label l_c8 = cc.new_label(), l_c8_tail = cc.new_label(), l_c1 = cc.new_label();
    asmjit::Label l_r8_next = cc.new_label();
    cc.bind(l_c8);
    cc.cmp(c_rem, 8);
    cc.jl(l_c8_tail);
    emit_transpose_8x8_ymm(ctx, ps, pd, src_sb, s1, s3, s4, dyn, dst_sb);
    cc.add(ps, 32);
    cc.add(pd, 8 * dst_sb);
    cc.sub(c_rem, 8);
    cc.jmp(l_c8);

    cc.bind(l_c8_tail);
    cc.test(c_rem, c_rem);
    cc.jle(l_r8_next);
    cc.bind(l_c1);
    {
      x86::Gp ps_hi{};
      if (dyn) {
        ps_hi = simd.new_gp64();
        cc.lea(ps_hi, x86::ptr(ps, s4, 0));
      }
      for (int32_t rr = 0; rr < 8; ++rr) {
        ujit::Vec s = simd.new_vec128();
        x86::Mem m;
        if (!dyn) m = x86::ptr(ps, rr * src_sb);
        else {
          x86::Gp base = (rr < 4) ? ps : ps_hi;
          int32_t lo = rr & 3;
          if (lo == 0) m = x86::ptr(base, 0);
          else if (lo == 1) m = x86::ptr(base, s1, 0);
          else if (lo == 2) m = x86::ptr(base, s1, 1);
          else m = x86::ptr(base, s3, 0);
        }
        simd.v_loadu32_f32(s, m);
        simd.v_storeu32_f32(x86::ptr(pd, rr * 4), s);
      }
    }
    cc.add(ps, 4);
    cc.add(pd, dst_sb);
    cc.sub(c_rem, 1);
    cc.jnz(l_c1);

    cc.bind(l_r8_next);
    if (dyn) cc.add(ps_row, s8);
    else cc.add(ps_row, 8 * src_sb);
    cc.add(pd_col, 32);
    cc.sub(r_rem, 8);
    cc.jmp(l_r8);
    cc.bind(l_r8_done);
  }

  // Stage 2: 4-row XMM transpose strips (handles SSE2 and remaining 4..7 rows).
  if (strip_w >= 4) {
    asmjit::Label l_r4_done = cc.new_label();
    asmjit::Label l_r4 = cc.new_label();
    cc.bind(l_r4);
    cc.cmp(r_rem, 4);
    cc.jl(l_r4_done);

    x86::Gp ps = simd.new_gp64();
    x86::Gp pd = simd.new_gp64();
    x86::Gp c_rem = simd.new_gp64();
    cc.mov(ps, ps_row);
    cc.mov(pd, pd_col);
    cc.mov(c_rem, k_gp);

    asmjit::Label l_c4 = cc.new_label(), l_c4_tail = cc.new_label(), l_c1 = cc.new_label();
    asmjit::Label l_r4_next = cc.new_label();
    cc.bind(l_c4);
    cc.cmp(c_rem, 4);
    cc.jl(l_c4_tail);
    emit_transpose_4x4_xmm(ctx, ps, pd, src_sb, s1, s3, dyn, dst_sb);
    cc.add(ps, 16);
    cc.add(pd, 4 * dst_sb);
    cc.sub(c_rem, 4);
    cc.jmp(l_c4);

    cc.bind(l_c4_tail);
    cc.test(c_rem, c_rem);
    cc.jle(l_r4_next);
    cc.bind(l_c1);
    for (int32_t rr = 0; rr < 4; ++rr) {
      ujit::Vec s = simd.new_vec128();
      x86::Mem m;
      if (!dyn) m = x86::ptr(ps, rr * src_sb);
      else if (rr == 0) m = x86::ptr(ps, 0);
      else if (rr == 1) m = x86::ptr(ps, s1, 0);
      else if (rr == 2) m = x86::ptr(ps, s1, 1);
      else m = x86::ptr(ps, s3, 0);
      simd.v_loadu32_f32(s, m);
      simd.v_storeu32_f32(x86::ptr(pd, rr * 4), s);
    }
    cc.add(ps, 4);
    cc.add(pd, dst_sb);
    cc.sub(c_rem, 1);
    cc.jnz(l_c1);

    cc.bind(l_r4_next);
    if (dyn) cc.add(ps_row, s4);
    else cc.add(ps_row, 4 * src_sb);
    cc.add(pd_col, 16);
    cc.sub(r_rem, 4);
    cc.jmp(l_r4);
    cc.bind(l_r4_done);
  }

  // Stage 3: Remaining 1..3 rows scalar transpose.
  asmjit::Label l_r1_done = cc.new_label();
  asmjit::Label l_r1 = cc.new_label();
  cc.bind(l_r1);
  cc.test(r_rem, r_rem);
  cc.jle(l_r1_done);
  {
    x86::Gp ps1 = simd.new_gp64(), pd1 = simd.new_gp64(), c_cnt = simd.new_gp64();
    cc.mov(ps1, ps_row);
    cc.mov(pd1, pd_col);
    cc.mov(c_cnt, k_gp);
    asmjit::Label l_rtc = cc.new_label();
    cc.bind(l_rtc);
    ujit::Vec s = simd.new_vec128();
    simd.v_loadu32_f32(s, x86::ptr(ps1, 0));
    simd.v_storeu32_f32(x86::ptr(pd1, 0), s);
    cc.add(ps1, 4);
    cc.add(pd1, dst_sb);
    cc.sub(c_cnt, 1);
    cc.jnz(l_rtc);
  }
  if (dyn) cc.add(ps_row, s1);
  else cc.add(ps_row, src_sb);
  cc.add(pd_col, 4);
  cc.sub(r_rem, 1);
  cc.jmp(l_r1);
  cc.bind(l_r1_done);

  // Zero-pad columns [R_gp, strip_w) when boundary strip is narrower than strip_w.
  if (d_rem_dyn.is_valid()) {
    cc.cmp(R_gp, strip_w);
    cc.jge(l_done);
    ujit::Vec vz128 = simd.new_vec128();
    simd.v_zero_f(vz128);
    x86::Gp pd_r = simd.new_gp64();
    x86::Gp k_rem = simd.new_gp64();
    cc.mov(pd_r, dst_strip);
    cc.mov(k_rem, k_gp);
    asmjit::Label l_zk = cc.new_label();
    cc.bind(l_zk);
    x86::Gp c_idx = simd.new_gp64();
    cc.mov(c_idx, R_gp);
    asmjit::Label l_zc = cc.new_label();
    cc.bind(l_zc);
    simd.v_storeu32_f32(x86::ptr(pd_r, c_idx, 2), vz128);
    cc.add(c_idx, 1);
    cc.cmp(c_idx, strip_w);
    cc.jl(l_zc);
    cc.add(pd_r, dst_sb);
    cc.sub(k_rem, 1);
    cc.jnz(l_zk);
  }

  cc.bind(l_done);
}

}  // namespace

void emit_pack_k_major_strip(EmitCtx& ctx, x86::Gp dst_strip, const TileBuf& src,
                             x86::Gp src_ptr, int32_t strip_w,
                             int32_t K_static, x86::Gp K_dyn,
                             x86::Gp d_rem_dyn, bool src_is_k_inner) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  x86::Gp k_gp = simd.new_gp64();
  if (K_dyn.is_valid()) cc.movsxd(k_gp, K_dyn);
  else simd.mov(k_gp, K_static);

  asmjit::Label l_done = cc.new_label();
  cc.test(k_gp, k_gp);
  cc.jle(l_done);

  if (src_is_k_inner) {
    emit_pack_transposed_strip(ctx, dst_strip, src, src_ptr, strip_w, k_gp, d_rem_dyn);
  } else {
    emit_pack_contiguous_strip(ctx, dst_strip, src, src_ptr, strip_w, k_gp, d_rem_dyn);
  }
  cc.bind(l_done);
}

void emit_pack_all_strips(EmitCtx& ctx, x86::Gp dst_base, const TileBuf& src,
                          int32_t D_static, int32_t strip_w,
                          int32_t K_static, x86::Gp K_dyn,
                          x86::Gp D_dyn, bool src_is_k_inner) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const int32_t full = D_static / strip_w;
  const int32_t rem = D_static % strip_w;
  const int32_t strip_bytes = K_static * strip_w * 4;

  x86::Gp ps = simd.new_gp64();
  x86::Gp pd = simd.new_gp64();
  cc.mov(ps, src.ptr);
  cc.mov(pd, dst_base);

  x86::Gp src_step_dyn{};
  if (src_is_k_inner && src.is_dynamic_stride()) {
    src_step_dyn = simd.new_gp64();
    cc.imul(src_step_dyn, src.row_stride_bytes, strip_w);
  }

  x86::Gp d_rem_left{};
  if (D_dyn.is_valid()) {
    d_rem_left = simd.new_gp32();
    cc.mov(d_rem_left, D_dyn);
  }

  auto clamp_strip_rem = [&](int32_t w) -> x86::Gp {
    if (!d_rem_left.is_valid()) return {};
    x86::Gp r = simd.new_gp32();
    x86::Gp zero = simd.new_gp32();
    x86::Gp cap = simd.new_gp32();
    cc.mov(r, d_rem_left);
    cc.xor_(zero, zero);
    cc.cmp(r, zero);
    cc.cmovl(r, zero);
    simd.mov(cap, w);
    cc.cmp(r, cap);
    cc.cmovg(r, cap);
    return r;
  };

  if (full > 1) {
    x86::Gp s_cnt = simd.new_gp64();
    simd.mov(s_cnt, full);
    asmjit::Label l_s = cc.new_label();
    cc.bind(l_s);
    x86::Gp sr = clamp_strip_rem(strip_w);
    emit_pack_k_major_strip(ctx, pd, src, ps, strip_w, K_static, K_dyn, sr, src_is_k_inner);
    if (src_is_k_inner) {
      if (src.is_dynamic_stride()) cc.add(ps, src_step_dyn);
      else cc.add(ps, strip_w * src.row_stride * 4);
    } else {
      cc.add(ps, strip_w * 4);
    }
    cc.add(pd, strip_bytes);
    if (d_rem_left.is_valid()) cc.sub(d_rem_left, strip_w);
    cc.sub(s_cnt, 1);
    cc.jnz(l_s);
  } else if (full == 1) {
    x86::Gp sr = clamp_strip_rem(strip_w);
    emit_pack_k_major_strip(ctx, pd, src, ps, strip_w, K_static, K_dyn, sr, src_is_k_inner);
    if (rem > 0) {
      if (src_is_k_inner) {
        if (src.is_dynamic_stride()) cc.add(ps, src_step_dyn);
        else cc.add(ps, strip_w * src.row_stride * 4);
      } else {
        cc.add(ps, strip_w * 4);
      }
      cc.add(pd, strip_bytes);
      if (d_rem_left.is_valid()) cc.sub(d_rem_left, strip_w);
    }
  }

  if (rem > 0) {
    x86::Gp sr = clamp_strip_rem(rem);
    emit_pack_k_major_strip(ctx, pd, src, ps, rem, K_static, K_dyn, sr, src_is_k_inner);
  }
}

}  // namespace tileir::ujit_detail
