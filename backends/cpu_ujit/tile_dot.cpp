module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;

namespace tileir::ujit_detail {

namespace {

struct MicroGeom {
  int32_t mr = 4;
  int32_t nr_vecs = 2;
};

// 2D (M, N) register-blocking geometry driven by CostModel ScheduleConfig (with safe tail clamping).
MicroGeom choose_micro_geom(const EmitCtx& ctx, int32_t M, int32_t N) {
  const int32_t vl = std::max(1, ctx.vl);
  const int32_t max_regs = static_cast<int32_t>(std::max(1u, ctx.target.num_vec_regs));
  const int32_t max_nr = std::clamp(std::max(1, N / vl), 1, ctx.is_avx512 ? 4 : 2);
  if (ctx.ir.schedule.has_value() && ctx.ir.schedule->tile_m > 0 && ctx.ir.schedule->tile_n > 0) {
    int32_t nr = std::clamp(static_cast<int32_t>(ctx.ir.schedule->tile_n / static_cast<uint32_t>(vl)),
                            1, max_nr);
    int32_t mr = std::clamp(static_cast<int32_t>(ctx.ir.schedule->tile_m), 1, std::min(M, 16));
    const int32_t ab_regs = nr + (ctx.is_avx512 ? 2 : 1);
    while (mr > 1 && mr * nr + ab_regs > max_regs) --mr;
    return {mr, nr};
  }
  if (ctx.is_avx512 && max_regs >= 32) {
    if (N >= 3 * vl) return {std::min(M, 8), 3};
    if (N >= 2 * vl) return {std::min(M, 12), 2};
    return {std::min(M, 16), 1};
  }
  if (ctx.target.has_avx2) {
    if (N >= 2 * vl) return {std::min(M, 6), 2};
    return {std::min(M, 8), 1};
  }
  return {std::min(M, 4), max_nr};
}

x86::Gp combine_valid_extents(EmitCtx& ctx, x86::Gp a, x86::Gp b) {
  if (!a.is_valid()) return b;
  if (!b.is_valid()) return a;
  x86::Gp m = ctx.simd.new_gp32("vmin");
  ctx.cc.mov(m, a);
  ctx.cc.cmp(b, m);
  ctx.cc.cmovl(m, b);
  return m;
}

x86::Gp emit_clamp_strip_rem(EmitCtx& ctx, x86::Gp D_dyn, int32_t d0, int32_t strip_w) {
  if (!D_dyn.is_valid()) return {};
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  x86::Gp r = simd.new_gp32();
  x86::Gp zero = simd.new_gp32();
  x86::Gp cap = simd.new_gp32();
  cc.mov(r, D_dyn);
  if (d0 != 0) cc.sub(r, d0);
  cc.xor_(zero, zero);
  cc.cmp(r, zero);
  cc.cmovl(r, zero);
  simd.mov(cap, strip_w);
  cc.cmp(r, cap);
  cc.cmovg(r, cap);
  return r;
}

// Parameterized zero-branch contraction micro-kernel on k-major packed strips:
//   A: [K, mr] contiguous, B: [K, nr] contiguous.
// Zero-initializes registers per BK slice and merges into pAcc at epilogue (pairwise FP32 precision).
void emit_dot_micro(EmitCtx& ctx, x86::Gp pA_strip, x86::Gp pB_strip,
                    x86::Gp pAcc_base, x86::Gp pC_base,
                    int32_t sb_row, int32_t sacc_row, int32_t sc_row,
                    int32_t K_static, x86::Gp K_dyn,
                    bool has_acc, int32_t mr, int32_t nr_vecs) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const int32_t vl = ctx.vl;
  
  ujit::Vec c[16][4];
  for (int32_t r = 0; r < mr; ++r) {
    for (int32_t v = 0; v < nr_vecs; ++v) {
      c[r][v] = simd.new_vec();
      simd.v_zero_f(c[r][v]);
    }
  }

  ujit::Vec vb[4];
  for (int32_t v = 0; v < nr_vecs; ++v) vb[v] = simd.new_vec();
  ujit::Vec va0 = simd.new_vec();
  ujit::Vec va1 = ctx.is_avx512 ? simd.new_vec() : va0;

  x86::Gp pa = simd.new_gp64();
  x86::Gp pb = simd.new_gp64();
  cc.mov(pa, pA_strip);
  cc.mov(pb, pB_strip);

  auto emit_k_step = [&](int32_t ku) {
    for (int32_t v = 0; v < nr_vecs; ++v) {
      simd.v_loaduvec_f32(vb[v], x86::ptr(pb, (ku * sb_row + v * vl) * 4));
    }
    for (int32_t r = 0; r < mr; ++r) {
      ujit::Vec& va = (ctx.is_avx512 && (r & 1)) ? va1 : va0;
      x86::Mem a_mem = x86::dword_ptr(pa, (ku * mr + r) * 4);
      if (ctx.is_avx512) {
        cc.vbroadcastss(va.zmm(), a_mem);
        for (int32_t v = 0; v < nr_vecs; ++v) {
          cc.vfmadd231ps(c[r][v].zmm(), vb[v].zmm(), va.zmm());
        }
      } else {
        simd.v_broadcast_f32(va, a_mem);
        for (int32_t v = 0; v < nr_vecs; ++v) {
          simd.v_madd_f32(c[r][v], va, vb[v], c[r][v]);
        }
      }
    }
  };

  auto emit_k4_body = [&]() {
    emit_k_step(0);
    emit_k_step(1);
    emit_k_step(2);
    emit_k_step(3);
    cc.add(pa, 4 * mr * 4);
    cc.add(pb, 4 * sb_row * 4);
  };

  if (K_dyn.is_valid()) {
    x86::Gp k_gp = simd.new_gp64();
    cc.movsxd(k_gp, K_dyn);
    asmjit::Label l_k_tail = cc.new_label();
    asmjit::Label l_k_done = cc.new_label();
    cc.test(k_gp, k_gp);
    cc.jle(l_k_done);

    x86::Gp k4 = simd.new_gp64();
    cc.mov(k4, k_gp);
    cc.shr(k4, 2);
    cc.test(k4, k4);
    cc.jz(l_k_tail);

    asmjit::Label l_k4 = cc.new_label();
    cc.bind(l_k4);
    emit_k4_body();
    cc.sub(k4, 1);
    cc.jnz(l_k4);

    cc.bind(l_k_tail);
    x86::Gp k_rem = simd.new_gp64();
    cc.mov(k_rem, k_gp);
    cc.and_(k_rem, 3);
    cc.test(k_rem, k_rem);
    cc.jz(l_k_done);

    asmjit::Label l_k1 = cc.new_label();
    cc.bind(l_k1);
    emit_k_step(0);
    cc.add(pa, mr * 4);
    cc.add(pb, sb_row * 4);
    cc.sub(k_rem, 1);
    cc.jnz(l_k1);
    cc.bind(l_k_done);
  } else {
    const int32_t k4 = K_static / 4;
    if (k4 > 0) {
      x86::Gp k_cnt = simd.new_gp64();
      simd.mov(k_cnt, k4);
      asmjit::Label l_k4 = cc.new_label();
      cc.bind(l_k4);
      emit_k4_body();
      cc.sub(k_cnt, 1);
      cc.jnz(l_k4);
    }
    for (int32_t ku = 0; ku < (K_static % 4); ++ku) {
      emit_k_step(ku);
    }
  }

  for (int32_t r = 0; r < mr; ++r) {
    for (int32_t v = 0; v < nr_vecs; ++v) {
      if (has_acc) {
        ujit::Vec acc_old = simd.new_vec();
        simd.v_loaduvec_f32(acc_old, x86::ptr(pAcc_base, (r * sacc_row + v * vl) * 4));
        simd.v_add_f32(c[r][v], c[r][v], acc_old);
      }
      simd.v_storeuvec_f32(x86::ptr(pC_base, (r * sc_row + v * vl) * 4), c[r][v]);
    }
  }
}

// OOB-safe runtime scalar tail for N % vl columns (handles arbitrary prime/irregular tiles).
void emit_dot_scalar_col(EmitCtx& ctx, const TileBuf& pA, const TileBuf& pB,
                         const TileBuf& pAcc, const TileBuf& pC,
                         int32_t M, int32_t K_static, x86::Gp K_dyn,
                         x86::Gp valid_m, x86::Gp valid_n,
                         int32_t n, bool trans_a, bool trans_b,
                         bool has_acc, bool in_place_acc) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;

  asmjit::Label l_col_done = cc.new_label();
  if (valid_n.is_valid()) {
    asmjit::Label l_col_ok = cc.new_label();
    cc.cmp(valid_n, n);
    cc.jg(l_col_ok);
    if (!(has_acc && in_place_acc)) {
      x86::Gp pacc_z = simd.new_gp64(), pc_z = simd.new_gp64(), rz = simd.new_gp64();
      cc.lea(pacc_z, x86::ptr(pAcc.ptr, n * 4));
      cc.lea(pc_z, x86::ptr(pC.ptr, n * 4));
      simd.mov(rz, M);
      ujit::Vec vz = simd.new_vec128();
      simd.v_zero_f(vz);
      asmjit::Label l_z = cc.new_label();
      cc.bind(l_z);
      if (has_acc) {
        ujit::Vec t = simd.new_vec128();
        simd.v_loadu32_f32(t, x86::ptr(pacc_z, 0));
        simd.v_storeu32_f32(x86::ptr(pc_z, 0), t);
      } else {
        simd.v_storeu32_f32(x86::ptr(pc_z, 0), vz);
      }
      cc.add(pacc_z, pAcc.row_stride * 4);
      cc.add(pc_z, pC.row_stride * 4);
      cc.sub(rz, 1);
      cc.jnz(l_z);
    }
    cc.jmp(l_col_done);
    cc.bind(l_col_ok);
  }

  x86::Gp pa_row = simd.new_gp64();
  x86::Gp pb_col = simd.new_gp64();
  x86::Gp pacc_r = simd.new_gp64();
  x86::Gp pc_r = simd.new_gp64();
  cc.mov(pa_row, pA.ptr);
  if (trans_b) {
    if (pB.is_dynamic_stride()) {
      x86::Gp tmp = simd.new_gp64();
      cc.imul(tmp, pB.row_stride_bytes, n);
      cc.lea(pb_col, x86::ptr(pB.ptr, tmp, 0));
    } else {
      cc.lea(pb_col, x86::ptr(pB.ptr, n * pB.row_stride * 4));
    }
  } else {
    cc.lea(pb_col, x86::ptr(pB.ptr, n * 4));
  }
  cc.lea(pacc_r, x86::ptr(pAcc.ptr, n * 4));
  cc.lea(pc_r, x86::ptr(pC.ptr, n * 4));

  x86::Gp r_idx = simd.new_gp32();
  cc.xor_(r_idx, r_idx);
  asmjit::Label l_r = cc.new_label();
  cc.bind(l_r);
  asmjit::Label l_r_next = cc.new_label();
  if (valid_m.is_valid()) {
    asmjit::Label l_r_ok = cc.new_label();
    cc.cmp(r_idx, valid_m);
    cc.jl(l_r_ok);
    if (!(has_acc && in_place_acc)) {
      ujit::Vec t = simd.new_vec128();
      if (has_acc) simd.v_loadu32_f32(t, x86::ptr(pacc_r, 0));
      else simd.v_zero_f(t);
      simd.v_storeu32_f32(x86::ptr(pc_r, 0), t);
    }
    cc.jmp(l_r_next);
    cc.bind(l_r_ok);
  }

  ujit::Vec acc = simd.new_vec128();
  simd.v_zero_f(acc);

  x86::Gp pa_k = simd.new_gp64();
  x86::Gp pb_k = simd.new_gp64();
  x86::Gp k_cnt = simd.new_gp64();
  cc.mov(pa_k, pa_row);
  cc.mov(pb_k, pb_col);
  asmjit::Label l_k_done = cc.new_label();
  if (K_dyn.is_valid()) {
    cc.movsxd(k_cnt, K_dyn);
    cc.test(k_cnt, k_cnt);
    cc.jle(l_k_done);
  } else {
    simd.mov(k_cnt, K_static);
  }
  asmjit::Label l_k = cc.new_label();
  cc.bind(l_k);
  ujit::Vec va = simd.new_vec128(), vb = simd.new_vec128(), prod = simd.new_vec128();
  simd.v_loadu32_f32(va, x86::ptr(pa_k, 0));
  simd.v_loadu32_f32(vb, x86::ptr(pb_k, 0));
  simd.s_mul_f32(prod, va, vb);
  simd.s_add_f32(acc, acc, prod);
  if (trans_a) {
    if (pA.is_dynamic_stride()) cc.add(pa_k, pA.row_stride_bytes);
    else cc.add(pa_k, pA.row_stride * 4);
  } else {
    cc.add(pa_k, 4);
  }
  if (trans_b) {
    cc.add(pb_k, 4);
  } else {
    if (pB.is_dynamic_stride()) cc.add(pb_k, pB.row_stride_bytes);
    else cc.add(pb_k, pB.row_stride * 4);
  }
  cc.sub(k_cnt, 1);
  cc.jnz(l_k);
  cc.bind(l_k_done);

  if (has_acc) {
    ujit::Vec old = simd.new_vec128();
    simd.v_loadu32_f32(old, x86::ptr(pacc_r, 0));
    simd.s_add_f32(acc, acc, old);
  }
  simd.v_storeu32_f32(x86::ptr(pc_r, 0), acc);

  cc.bind(l_r_next);
  if (trans_a) {
    cc.add(pa_row, 4);
  } else {
    if (pA.is_dynamic_stride()) cc.add(pa_row, pA.row_stride_bytes);
    else cc.add(pa_row, pA.row_stride * 4);
  }
  cc.add(pacc_r, pAcc.row_stride * 4);
  cc.add(pc_r, pC.row_stride * 4);
  cc.add(r_idx, 1);
  cc.cmp(r_idx, M);
  cc.jl(l_r);
  cc.bind(l_col_done);
}

}  // namespace

uint32_t dot_operand_pack_bytes(const EmitCtx& ctx, const DotOpNode& op, bool is_lhs) {
  const Shape& sa = ctx.ir.values[op.lhs].type.shape;
  const Shape& sb = ctx.ir.values[op.rhs].type.shape;
  const int32_t M = op.trans_a ? sa[1] : sa[0];
  const int32_t K = op.trans_a ? sa[0] : sa[1];
  const int32_t N = op.trans_b ? sb[0] : sb[1];
  const int32_t vl = ctx.vl;
  if (N < vl) return 0;
  if (is_lhs) return static_cast<uint32_t>(M * K * 4);
  const int32_t n_vec = (N / vl) * vl;
  return static_cast<uint32_t>(n_vec * K * 4);
}

TileBuf emit_prepack_dot_operand(EmitCtx& ctx, const DotOpNode& op, bool is_lhs,
                                 const TileBuf& src, x86::Gp dst_buf) {
  const Shape& sa = ctx.ir.values[op.lhs].type.shape;
  const Shape& sb = ctx.ir.values[op.rhs].type.shape;
  const int32_t M = op.trans_a ? sa[1] : sa[0];
  const int32_t K = op.trans_a ? sa[0] : sa[1];
  const int32_t N = op.trans_b ? sb[0] : sb[1];
  const int32_t vl = ctx.vl;
  if (N < vl || !dst_buf.is_valid()) return src;

  const MicroGeom geom = choose_micro_geom(ctx, M, N);
  if (is_lhs) {
    x86::Gp valid_k = op.trans_a ? src.valid_r : src.valid_c;
    x86::Gp valid_m = op.trans_a ? src.valid_c : src.valid_r;
    emit_pack_all_strips(ctx, dst_buf, src, M, geom.mr, K, valid_k, valid_m, !op.trans_a);
    TileBuf out = src;
    out.ptr = dst_buf;
    out.is_packed_strips = true;
    out.strip_w = geom.mr;
    out.strip_k_cap = K;
    return out;
  }

  // Pre-pack B strips matching emit_tile_dot's N-loop (step_n strips + vl strips).
  // Only pre-pack when N is a multiple of vl (otherwise scalar tail still needs raw B).
  if (N % vl != 0) return src;
  x86::Gp valid_k = op.trans_b ? src.valid_c : src.valid_r;
  x86::Gp valid_n = op.trans_b ? src.valid_r : src.valid_c;
  const int32_t step_n = geom.nr_vecs * vl;
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;

  auto pack_one_n_strip = [&](int32_t n0, int32_t nr) {
    x86::Gp pb_src = simd.new_gp64();
    if (op.trans_b) {
      if (src.is_dynamic_stride()) {
        x86::Gp tmp = simd.new_gp64();
        cc.imul(tmp, src.row_stride_bytes, n0);
        cc.lea(pb_src, x86::ptr(src.ptr, tmp, 0));
      } else {
        cc.lea(pb_src, x86::ptr(src.ptr, n0 * src.row_stride * 4));
      }
    } else {
      cc.lea(pb_src, x86::ptr(src.ptr, n0 * 4));
    }
    x86::Gp pb_dst = simd.new_gp64();
    cc.lea(pb_dst, x86::ptr(dst_buf, n0 * K * 4));
    x86::Gp n_rem = emit_clamp_strip_rem(ctx, valid_n, n0, nr);
    emit_pack_k_major_strip(ctx, pb_dst, src, pb_src, nr, K, valid_k, n_rem, op.trans_b);
  };

  int32_t n = 0;
  for (; n + step_n <= N; n += step_n) pack_one_n_strip(n, step_n);
  for (; n + vl <= N; n += vl) pack_one_n_strip(n, vl);

  TileBuf out = src;
  out.ptr = dst_buf;
  out.is_packed_strips = true;
  out.strip_w = step_n;
  out.strip_k_cap = K;
  return out;
}

void emit_tile_dot(EmitCtx& ctx, const DotOpNode& op, std::vector<TileBuf>& tile_bufs,
                   bool in_place_acc) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const Shape& sa = ctx.ir.values[op.lhs].type.shape;
  const Shape& sb = ctx.ir.values[op.rhs].type.shape;
  const int32_t M = op.trans_a ? sa[1] : sa[0];
  const int32_t K = op.trans_a ? sa[0] : sa[1];
  const int32_t N = op.trans_b ? sb[0] : sb[1];

  const TileBuf& pA = tile_bufs[op.lhs];
  const TileBuf& pB = tile_bufs[op.rhs];
  const bool has_acc = (op.acc != kInvalidVal);
  TileBuf pC = (has_acc && in_place_acc) ? tile_bufs[op.acc] : alloc_dense_tile(ctx, Shape{M, N});
  const TileBuf& pAcc = has_acc ? tile_bufs[op.acc] : pC;

  x86::Gp valid_k = combine_valid_extents(ctx, op.trans_a ? pA.valid_r : pA.valid_c,
                                          op.trans_b ? pB.valid_c : pB.valid_r);
  x86::Gp valid_m = op.trans_a ? pA.valid_c : pA.valid_r;
  x86::Gp valid_n = op.trans_b ? pB.valid_r : pB.valid_c;
  const bool can_skip_mn = has_acc && in_place_acc;

  const MicroGeom geom = choose_micro_geom(ctx, M, N);
  const int32_t vl = ctx.vl;
  const int32_t step_n = geom.nr_vecs * vl;

  x86::Gp a_pack_ptr{};
  x86::Gp b_pack_ptr{};
  if (N >= vl) {
    if (pA.is_packed_strips && pA.strip_w == geom.mr && pA.strip_k_cap == K) {
      a_pack_ptr = pA.ptr;
    } else {
      a_pack_ptr = alloc_bytes_stack(ctx, static_cast<uint32_t>(M * K * 4));
      emit_pack_all_strips(ctx, a_pack_ptr, pA, M, geom.mr, K, valid_k, valid_m, !op.trans_a);
    }
    if (!pB.is_packed_strips || pB.strip_k_cap != K) {
      b_pack_ptr = alloc_bytes_stack(ctx, static_cast<uint32_t>(K * std::max(step_n, vl) * 4));
    }
  }

  auto emit_m_loop_for_n = [&](int32_t n0, int32_t nr_vecs) {
    asmjit::Label l_n_skip = cc.new_label();
    if (can_skip_mn && valid_n.is_valid() && n0 > 0) {
      cc.cmp(valid_n, n0);
      cc.jle(l_n_skip);
    }

    const int32_t nr = nr_vecs * vl;
    x86::Gp pb_use = simd.new_gp64();
    int32_t sb_use = nr;
    const bool stream_b = !pB.is_packed_strips && !op.trans_b && !pB.is_dynamic_stride() &&
                          !valid_n.is_valid() && (M <= geom.mr);
    if (pB.is_packed_strips && pB.strip_k_cap == K) {
      cc.lea(pb_use, x86::ptr(pB.ptr, n0 * K * 4));
    } else if (stream_b) {
      cc.lea(pb_use, x86::ptr(pB.ptr, n0 * 4));
      sb_use = pB.row_stride;
    } else {
      x86::Gp pb_src = simd.new_gp64();
      if (op.trans_b) {
        if (pB.is_dynamic_stride()) {
          x86::Gp tmp = simd.new_gp64();
          cc.imul(tmp, pB.row_stride_bytes, n0);
          cc.lea(pb_src, x86::ptr(pB.ptr, tmp, 0));
        } else {
          cc.lea(pb_src, x86::ptr(pB.ptr, n0 * pB.row_stride * 4));
        }
      } else {
        cc.lea(pb_src, x86::ptr(pB.ptr, n0 * 4));
      }
      x86::Gp n_rem = emit_clamp_strip_rem(ctx, valid_n, n0, nr);
      emit_pack_k_major_strip(ctx, b_pack_ptr, pB, pb_src, nr, K, valid_k, n_rem, op.trans_b);
      cc.mov(pb_use, b_pack_ptr);
    }

    const int32_t full_m_iters = M / geom.mr;
    const int32_t rem_m = M % geom.mr;
    x86::Gp pa_cur = simd.new_gp64();
    x86::Gp pacc_cur = simd.new_gp64();
    x86::Gp pc_cur = simd.new_gp64();
    cc.mov(pa_cur, a_pack_ptr);
    cc.lea(pacc_cur, x86::ptr(pAcc.ptr, n0 * 4));
    cc.lea(pc_cur, x86::ptr(pC.ptr, n0 * 4));

    auto emit_strip = [&](int32_t mr_cur) {
      emit_dot_micro(ctx, pa_cur, pb_use, pacc_cur, pc_cur,
                     sb_use, pAcc.row_stride, pC.row_stride,
                     K, valid_k, has_acc, mr_cur, nr_vecs);
    };

    auto advance_m = [&]() {
      cc.add(pa_cur, geom.mr * K * 4);
      cc.add(pacc_cur, geom.mr * pAcc.row_stride * 4);
      cc.add(pc_cur, geom.mr * pC.row_stride * 4);
    };

    asmjit::Label l_m_done = cc.new_label();
    if (full_m_iters > 1) {
      x86::Gp m_cnt = simd.new_gp64();
      x86::Gp m_row{};
      if (can_skip_mn && valid_m.is_valid()) {
        m_row = simd.new_gp32();
        cc.xor_(m_row, m_row);
      }
      simd.mov(m_cnt, full_m_iters);
      asmjit::Label l_m = cc.new_label();
      cc.bind(l_m);
      if (m_row.is_valid()) {
        cc.cmp(m_row, valid_m);
        cc.jge(l_m_done);
        cc.add(m_row, geom.mr);
      }
      emit_strip(geom.mr);
      advance_m();
      cc.sub(m_cnt, 1);
      cc.jnz(l_m);
    } else if (full_m_iters == 1) {
      emit_strip(geom.mr);
      if (rem_m > 0) advance_m();
    }
    if (rem_m > 0) {
      if (can_skip_mn && valid_m.is_valid()) {
        cc.cmp(valid_m, full_m_iters * geom.mr);
        cc.jle(l_m_done);
      }
      emit_strip(rem_m);
    }
    cc.bind(l_m_done);
    cc.bind(l_n_skip);
  };

  int32_t n = 0;
  for (; n + step_n <= N; n += step_n) {
    emit_m_loop_for_n(n, geom.nr_vecs);
  }
  for (; n + vl <= N; n += vl) {
    emit_m_loop_for_n(n, 1);
  }
  for (; n < N; ++n) {
    emit_dot_scalar_col(ctx, pA, pB, pAcc, pC, M, K, valid_k, valid_m, valid_n,
                        n, op.trans_a, op.trans_b, has_acc, in_place_acc);
  }

  tile_bufs[op.output] = pC;
}

}  // namespace tileir::ujit_detail
