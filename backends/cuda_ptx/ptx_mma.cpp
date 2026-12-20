module tileir.backend.cuda_ptx.ptx;

import std;

namespace tileir::cuda {
namespace {

uint32_t swz_mask_of(const SharedLayout& sl) noexcept {
  return (sl.swizzle_bits > 0) ? ((1u << sl.swizzle_bits) - 1u) : 0u;
}

}  // namespace

// Generic 1-to-1 GpuMmaOp emitter:
//   - Tensor Core path: table-driven mma.sync on MmaFrag register bundles
//   - FP32 FMA path:    outer-product fma.rn.f32 reading SMEM-backed tiles directly
Result<ValRepr> emit_mma_op(PtxBuilder& b, const GpuMmaOp& op, const GpuValue& out_val,
                            const ValRepr& lhs, const ValRepr& rhs, const ValRepr* acc,
                            const GpuArchDesc& arch, const std::string& tid_r,
                            uint32_t block_threads) {
  ValRepr out;
  out.dtype = out_val.dtype;
  out.shape = out_val.shape;
  out.layout = out_val.layout;

  if (op.use_tensor_core) {
    const MmaAtomDesc* atom = select_mma_atom(arch, op.operand_dtype, true);
    if (!atom) return make_error(ErrorCode::BackendError, "No MMA atom for GpuMmaOp");
    const auto& ml = std::get<MmaLayout>(out_val.layout);
    const uint32_t M_tile = static_cast<uint32_t>(out_val.shape[0]);
    const uint32_t N_tile = static_cast<uint32_t>(out_val.shape[1]);
    const uint32_t K_tile = static_cast<uint32_t>(op.trans_a ? lhs.shape[0] : lhs.shape[1]);
    const uint32_t warp_m = M_tile / std::max(1u, ml.warps_m);
    const uint32_t warp_n = N_tile / std::max(1u, ml.warps_n);
    const uint32_t m_atoms = warp_m / ml.mma_m;
    const uint32_t n_atoms = warp_n / ml.mma_n;
    const uint32_t k_atoms = std::max(1u, K_tile / ml.mma_k);

    out.kind = ValRepr::Kind::MmaFrag;
    out.regs.resize(m_atoms * n_atoms * 4u);
    for (size_t i = 0; i < out.regs.size(); ++i) {
      out.regs[i] = b.new_f();
      if (acc && i < acc->regs.size()) {
        b.emit("mov.f32 {}, {};", out.regs[i], acc->regs[i]);
      } else {
        b.emit("mov.f32 {}, 0f00000000;", out.regs[i]);
      }
    }

    const bool stream_lhs = lhs.smem_backed;
    const bool stream_rhs = rhs.smem_backed;
    std::string warp_r, warp_c, lane, wm0, wn0;
    std::string a_lr, a_lc, a_lk, a_lm, b_lr, b_ln, b_lk, tf_gid, tf_tid;
    if (stream_lhs || stream_rhs) {
      emit_warp_coords(b, tid_r, ml.warps_n, warp_r, warp_c, lane);
      wm0 = b.new_r(); wn0 = b.new_r();
      b.emit("mul.lo.u32 {}, {}, {};", wm0, warp_r, warp_m);
      b.emit("mul.lo.u32 {}, {}, {};", wn0, warp_c, warp_n);
      const bool is_tf32 = (op.operand_dtype == DType::F32);
      if (is_tf32) {
        tf_gid = b.new_r(); tf_tid = b.new_r();
        b.emit("shr.u32 {}, {}, 2;", tf_gid, lane);
        b.emit("and.b32 {}, {}, 3;", tf_tid, lane);
      } else {
        if (stream_lhs) {
          if (!lhs.is_transposed) {
            a_lr = b.new_r(); a_lc = b.new_r();
            std::string t = b.new_r();
            b.emit("and.b32 {}, {}, 15;", a_lr, lane);
            b.emit("shr.u32 {}, {}, 4;", t, lane);
            b.emit("shl.b32 {}, {}, 3;", a_lc, t);
          } else {
            a_lk = b.new_r(); a_lm = b.new_r();
            std::string q = b.new_r(), t1 = b.new_r(), t2 = b.new_r();
            b.emit("and.b32 {}, {}, 7;", a_lk, lane);
            b.emit("shr.u32 {}, {}, 3;", q, lane);
            b.emit("shr.u32 {}, {}, 1;", t1, q);
            b.emit("shl.b32 {}, {}, 3;", t1, t1);
            b.emit("add.u32 {}, {}, {};", a_lk, a_lk, t1);
            b.emit("and.b32 {}, {}, 1;", t2, q);
            b.emit("shl.b32 {}, {}, 3;", a_lm, t2);
          }
        }
        if (stream_rhs) {
          if (!rhs.is_transposed) {
            b_lr = b.new_r();
            b.emit("and.b32 {}, {}, 15;", b_lr, lane);
          } else {
            b_ln = b.new_r(); b_lk = b.new_r();
            std::string q = b.new_r();
            b.emit("and.b32 {}, {}, 7;", b_ln, lane);
            b.emit("shr.u32 {}, {}, 3;", q, lane);
            b.emit("and.b32 {}, {}, 1;", q, q);
            b.emit("shl.b32 {}, {}, 3;", b_lk, q);
          }
        }
      }
    }

    const uint32_t a_swz = swz_mask_of(lhs.smem_layout);
    const uint32_t b_swz = swz_mask_of(rhs.smem_layout);
    const bool is_tf32 = (op.operand_dtype == DType::F32);

    auto load_a_slice = [&](uint32_t ki, uint32_t mi, std::array<std::string, 4>& frag) {
      if (!stream_lhs) {
        const size_t a_off = (mi * k_atoms + ki) * 4u;
        for (int j = 0; j < 4; ++j) frag[j] = lhs.regs[a_off + j];
        return;
      }
      if (is_tf32) {
        // Exploits SharedLayout alignment (smem_base 128B-aligned, row_bytes multiple of 32/64/128B)
        // to compute only 1 XOR-swizzled base address per (ki, mi) instead of 4 full computations.
        const uint32_t stride = lhs.smem_layout.row_stride_elems;
        const uint32_t eb = lhs.smem_layout.elem_bytes;
        const uint32_t row_bytes = stride * eb;
        std::string m0 = b.new_r(), k0 = b.new_r();
        b.emit("add.u32 {}, {}, {};", m0, wm0, tf_gid);
        if (mi > 0) b.emit("add.u32 {}, {}, {};", m0, m0, mi * ml.mma_m);
        b.emit("add.u32 {}, {}, {};", k0, tf_tid, ki * ml.mma_k);

        std::array<std::string, 4> ftmp{b.new_f(), b.new_f(), b.new_f(), b.new_f()};
        for (int j = 0; j < 4; ++j) frag[j] = b.new_r();

        if (!lhs.is_transposed) {
          // (m0, k0), (m0+8, k0), (m0, k0+4), (m0+8, k0+4)
          // (m0+8) & swz_mask == m0 & swz_mask (since swz_mask <= 7) -> constant +8*row_bytes!
          std::string addr0 = emit_swizzled_smem_offset(b, lhs.smem_base, m0, k0, stride, eb, a_swz);
          const uint32_t off_8r = 8u * row_bytes;
          std::string addr2 = b.new_r();
          if (a_swz >= 1u && (row_bytes % 32u == 0)) {
            b.emit("xor.b32 {}, {}, 16;", addr2, addr0);
          } else {
            b.emit("add.u32 {}, {}, 16;", addr2, addr0);
          }
          b.emit("ld.shared.f32 {}, [{}];", ftmp[0], addr0);
          b.emit("ld.shared.f32 {}, [{}+{}];", ftmp[1], addr0, off_8r);
          b.emit("ld.shared.f32 {}, [{}];", ftmp[2], addr2);
          b.emit("ld.shared.f32 {}, [{}+{}];", ftmp[3], addr2, off_8r);
        } else {
          // Transposed SMEM [K, M]: (k0, m0), (k0, m0+8), (k0+4, m0), (k0+4, m0+8)
          std::string addr0 = emit_swizzled_smem_offset(b, lhs.smem_base, k0, m0, stride, eb, a_swz);
          const uint32_t off_4r = 4u * row_bytes;
          const bool m_xor_ok = (a_swz >= 2u && (row_bytes % 64u == 0));
          const bool k_xor_ok = (a_swz >= 4u && (row_bytes % 128u == 0));
          if ((a_swz < 4u || k_xor_ok) && (a_swz < 2u || m_xor_ok)) {
            std::string addr1 = b.new_r();
            if (m_xor_ok) b.emit("xor.b32 {}, {}, 32;", addr1, addr0);
            else b.emit("add.u32 {}, {}, 32;", addr1, addr0);
            std::string addr2 = addr0, addr3 = addr1;
            if (k_xor_ok) {
              addr2 = b.new_r(); addr3 = b.new_r();
              b.emit("xor.b32 {}, {}, 64;", addr2, addr0);
              b.emit("xor.b32 {}, {}, 64;", addr3, addr1);
            }
            b.emit("ld.shared.f32 {}, [{}];", ftmp[0], addr0);
            b.emit("ld.shared.f32 {}, [{}];", ftmp[1], addr1);
            b.emit("ld.shared.f32 {}, [{}+{}];", ftmp[2], addr2, off_4r);
            b.emit("ld.shared.f32 {}, [{}+{}];", ftmp[3], addr3, off_4r);
          } else {
            // Unaligned fallback (rare padded small tile)
            constexpr std::array<std::pair<uint32_t, uint32_t>, 4> kOff{{{0, 0}, {8, 0}, {0, 4}, {8, 4}}};
            for (int j = 0; j < 4; ++j) {
              std::string mm = b.new_r(), kk = b.new_r();
              b.emit("add.u32 {}, {}, {};", mm, m0, kOff[j].first);
              b.emit("add.u32 {}, {}, {};", kk, k0, kOff[j].second);
              std::string ad = emit_swizzled_smem_offset(b, lhs.smem_base, kk, mm, stride, eb, a_swz);
              b.emit("ld.shared.f32 {}, [{}];", ftmp[j], ad);
            }
          }
        }
        for (int j = 0; j < 4; ++j) b.emit("cvt.rna.tf32.f32 {}, {};", frag[j], ftmp[j]);
        return;
      }
      frag = {b.new_r(), b.new_r(), b.new_r(), b.new_r()};
      std::string rr = b.new_r(), cc = b.new_r();
      if (!lhs.is_transposed) {
        b.emit("add.u32 {}, {}, {};", rr, wm0, a_lr);
        if (mi > 0) b.emit("add.u32 {}, {}, {};", rr, rr, mi * ml.mma_m);
        b.emit("add.u32 {}, {}, {};", cc, a_lc, ki * ml.mma_k);
        std::string addr = emit_swizzled_smem_offset(b, lhs.smem_base, rr, cc, lhs.smem_layout.row_stride_elems, lhs.smem_layout.elem_bytes, a_swz);
        emit_ldmatrix_x4(b, frag, addr, false);
      } else {
        b.emit("add.u32 {}, {}, {};", rr, a_lk, ki * ml.mma_k);
        b.emit("add.u32 {}, {}, {};", cc, wm0, a_lm);
        if (mi > 0) b.emit("add.u32 {}, {}, {};", cc, cc, mi * ml.mma_m);
        std::string addr = emit_swizzled_smem_offset(b, lhs.smem_base, rr, cc, lhs.smem_layout.row_stride_elems, lhs.smem_layout.elem_bytes, a_swz);
        emit_ldmatrix_x4(b, frag, addr, true);
      }
    };

    auto load_b_slice = [&](uint32_t ki, uint32_t ni, std::array<std::string, 2>& frag) {
      if (!stream_rhs) {
        const size_t b_off = (ni * k_atoms + ki) * 2u;
        frag[0] = rhs.regs[b_off + 0];
        frag[1] = rhs.regs[b_off + 1];
        return;
      }
      if (is_tf32) {
        const uint32_t stride = rhs.smem_layout.row_stride_elems;
        const uint32_t eb = rhs.smem_layout.elem_bytes;
        const uint32_t row_bytes = stride * eb;
        std::string k0 = b.new_r(), n0 = b.new_r();
        b.emit("add.u32 {}, {}, {};", k0, tf_tid, ki * ml.mma_k);
        b.emit("add.u32 {}, {}, {};", n0, wn0, tf_gid);
        if (ni > 0) b.emit("add.u32 {}, {}, {};", n0, n0, ni * ml.mma_n);
        std::string f0 = b.new_f(), f1 = b.new_f();
        frag[0] = b.new_r(); frag[1] = b.new_r();

        if (!rhs.is_transposed) {
          // SMEM [K, N]: (k0, n0) and (k0+4, n0)
          std::string addr0 = emit_swizzled_smem_offset(b, rhs.smem_base, k0, n0, stride, eb, b_swz);
          const uint32_t off_4r = 4u * row_bytes;
          std::string addr1 = addr0;
          if (b_swz >= 4u && (row_bytes % 128u == 0)) {
            addr1 = b.new_r();
            b.emit("xor.b32 {}, {}, 64;", addr1, addr0);
          } else if (b_swz >= 4u) {
            std::string k1 = b.new_r();
            b.emit("add.u32 {}, {}, 4;", k1, k0);
            addr1 = emit_swizzled_smem_offset(b, rhs.smem_base, k1, n0, stride, eb, b_swz);
            b.emit("ld.shared.f32 {}, [{}];", f0, addr0);
            b.emit("ld.shared.f32 {}, [{}];", f1, addr1);
            b.emit("cvt.rna.tf32.f32 {}, {};", frag[0], f0);
            b.emit("cvt.rna.tf32.f32 {}, {};", frag[1], f1);
            return;
          }
          b.emit("ld.shared.f32 {}, [{}];", f0, addr0);
          b.emit("ld.shared.f32 {}, [{}+{}];", f1, addr1, off_4r);
        } else {
          // Transposed SMEM [N, K]: (n0, k0) and (n0, k0+4)
          std::string addr0 = emit_swizzled_smem_offset(b, rhs.smem_base, n0, k0, stride, eb, b_swz);
          std::string addr1 = b.new_r();
          if (b_swz >= 1u && (row_bytes % 32u == 0)) {
            b.emit("xor.b32 {}, {}, 16;", addr1, addr0);
          } else {
            b.emit("add.u32 {}, {}, 16;", addr1, addr0);
          }
          b.emit("ld.shared.f32 {}, [{}];", f0, addr0);
          b.emit("ld.shared.f32 {}, [{}];", f1, addr1);
        }
        b.emit("cvt.rna.tf32.f32 {}, {};", frag[0], f0);
        b.emit("cvt.rna.tf32.f32 {}, {};", frag[1], f1);
        return;
      }
      frag = {b.new_r(), b.new_r()};
      std::string rr = b.new_r(), cc = b.new_r();
      if (!rhs.is_transposed) {
        b.emit("add.u32 {}, {}, {};", rr, b_lr, ki * ml.mma_k);
        b.emit("add.u32 {}, {}, {};", cc, wn0, ni * ml.mma_n);
        std::string addr = emit_swizzled_smem_offset(b, rhs.smem_base, rr, cc, rhs.smem_layout.row_stride_elems, rhs.smem_layout.elem_bytes, b_swz);
        emit_ldmatrix_x2(b, frag, addr, true);
      } else {
        b.emit("add.u32 {}, {}, {};", rr, wn0, b_ln);
        if (ni > 0) b.emit("add.u32 {}, {}, {};", rr, rr, ni * ml.mma_n);
        b.emit("add.u32 {}, {}, {};", cc, b_lk, ki * ml.mma_k);
        std::string addr = emit_swizzled_smem_offset(b, rhs.smem_base, rr, cc, rhs.smem_layout.row_stride_elems, rhs.smem_layout.elem_bytes, b_swz);
        emit_ldmatrix_x2(b, frag, addr, false);
      }
    };

    // Ping-pong register double-buffering across k_atoms when streaming from SMEM:
    // issue ld.shared + cvt for ki+1 before mma.sync consuming ki so SMEM latency overlaps Tensor Core.
    if ((stream_lhs || stream_rhs) && k_atoms >= 2) {
      std::array<std::vector<std::array<std::string, 4>>, 2> a_buf{
          std::vector<std::array<std::string, 4>>(m_atoms),
          std::vector<std::array<std::string, 4>>(m_atoms)};
      std::array<std::vector<std::array<std::string, 2>>, 2> b_buf{
          std::vector<std::array<std::string, 2>>(n_atoms),
          std::vector<std::array<std::string, 2>>(n_atoms)};
      for (uint32_t mi = 0; mi < m_atoms; ++mi) load_a_slice(0, mi, a_buf[0][mi]);
      for (uint32_t ni = 0; ni < n_atoms; ++ni) load_b_slice(0, ni, b_buf[0][ni]);
      for (uint32_t ki = 0; ki < k_atoms; ++ki) {
        const uint32_t cur = ki & 1u;
        const uint32_t nxt = (ki + 1u) & 1u;
        if (ki + 1u < k_atoms) {
          for (uint32_t mi = 0; mi < m_atoms; ++mi) load_a_slice(ki + 1u, mi, a_buf[nxt][mi]);
          for (uint32_t ni = 0; ni < n_atoms; ++ni) load_b_slice(ki + 1u, ni, b_buf[nxt][ni]);
        }
        for (uint32_t mi = 0; mi < m_atoms; ++mi) {
          for (uint32_t ni = 0; ni < n_atoms; ++ni) {
            const size_t d_off = (mi * n_atoms + ni) * 4u;
            b.emit("{} {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
                   atom->ptx_op,
                   out.regs[d_off + 0], out.regs[d_off + 1], out.regs[d_off + 2], out.regs[d_off + 3],
                   a_buf[cur][mi][0], a_buf[cur][mi][1], a_buf[cur][mi][2], a_buf[cur][mi][3],
                   b_buf[cur][ni][0], b_buf[cur][ni][1],
                   out.regs[d_off + 0], out.regs[d_off + 1], out.regs[d_off + 2], out.regs[d_off + 3]);
          }
        }
      }
      return out;
    }

    std::vector<std::array<std::string, 4>> a_frags(m_atoms);
    std::vector<std::array<std::string, 2>> b_frags(n_atoms);
    for (uint32_t ki = 0; ki < k_atoms; ++ki) {
      for (uint32_t mi = 0; mi < m_atoms; ++mi) load_a_slice(ki, mi, a_frags[mi]);
      for (uint32_t ni = 0; ni < n_atoms; ++ni) load_b_slice(ki, ni, b_frags[ni]);
      for (uint32_t mi = 0; mi < m_atoms; ++mi) {
        for (uint32_t ni = 0; ni < n_atoms; ++ni) {
          const size_t d_off = (mi * n_atoms + ni) * 4u;
          b.emit("{} {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
                 atom->ptx_op,
                 out.regs[d_off + 0], out.regs[d_off + 1], out.regs[d_off + 2], out.regs[d_off + 3],
                 a_frags[mi][0], a_frags[mi][1], a_frags[mi][2], a_frags[mi][3],
                 b_frags[ni][0], b_frags[ni][1],
                 out.regs[d_off + 0], out.regs[d_off + 1], out.regs[d_off + 2], out.regs[d_off + 3]);
        }
      }
    }
    return out;
  }

  // Generic FP32 FMA path (reads SMEM-backed tiles directly; handles all transposes & sizes!)
  const auto& bl = std::get<BlockedLayout>(out_val.layout);
  const uint32_t spt_m = bl.size_per_thread_m;
  const uint32_t spt_n = bl.size_per_thread_n;
  const uint32_t M_tile = static_cast<uint32_t>(out_val.shape[0]);
  const uint32_t N_tile = static_cast<uint32_t>(out_val.shape[1]);
  const uint32_t K_tile = static_cast<uint32_t>(op.trans_a ? lhs.shape[0] : lhs.shape[1]);

  out.kind = ValRepr::Kind::RegTile;
  out.regs.resize(spt_m * spt_n);
  for (size_t i = 0; i < out.regs.size(); ++i) {
    out.regs[i] = b.new_f();
    if (acc && i < acc->regs.size()) {
      b.emit("mov.f32 {}, {};", out.regs[i], acc->regs[i]);
    } else {
      b.emit("mov.f32 {}, 0f00000000;", out.regs[i]);
    }
  }

  // Thread mapping in BlockedLayout
  std::string ty = b.new_r(), tx = b.new_r();
  b.emit("div.u32 {}, {}, {};", ty, tid_r, bl.threads_n);
  b.emit("rem.u32 {}, {}, {};", tx, tid_r, bl.threads_n);

  const uint32_t active_thr = bl.threads_m * bl.threads_n;
  std::string p_act;
  if (active_thr < block_threads) {
    p_act = b.new_p();
    b.emit("setp.lt.u32 {}, {}, {};", p_act, tid_r, active_thr);
  }
  const std::string pfx = p_act.empty() ? "" : std::format("@{} ", p_act);

  // Generic FP32 FMA path: use a compact PTX K-loop so ptxas stays well under register limits.
  std::vector<std::string> a_r(spt_m), b_r(spt_n);
  for (uint32_t mi = 0; mi < spt_m; ++mi) a_r[mi] = b.new_f();
  for (uint32_t ni = 0; ni < spt_n; ++ni) b_r[ni] = b.new_f();

  std::string k_reg = b.new_r(), r_tmp = b.new_r(), c_tmp = b.new_r();
  b.emit("mov.u32 {}, 0;", k_reg);
  std::string l_k = b.new_label("mma_k"), l_ke = b.new_label("mma_ke");
  b.emit("{}:", l_k);
  std::string p_kd = b.new_p();
  b.emit("setp.ge.u32 {}, {}, {};", p_kd, k_reg, K_tile);
  b.emit("@{} bra {};", p_kd, l_ke);
  {
    if (lhs.smem_backed && op.trans_a && lhs.smem_layout.elem_bytes == 4) {
      b.emit("mul.lo.u32 {}, {}, {};", r_tmp, ty, spt_m);
      emit_coalesced_smem_load_f32(b, lhs.smem_base, lhs.smem_layout, k_reg, r_tmp,
                                   a_r, spt_m, M_tile, spt_m * bl.threads_m, p_act);
    } else {
      for (uint32_t mi = 0; mi < spt_m; ++mi) {
        b.emit("mad.lo.u32 {}, {}, {}, {};", r_tmp, ty, spt_m, mi);
        std::string p_in = p_act;
        if (spt_m * bl.threads_m > M_tile) {
          std::string pr = b.new_p();
          b.emit("setp.lt.u32 {}, {}, {};", pr, r_tmp, M_tile);
          if (!p_in.empty()) b.emit("and.pred {}, {}, {};", pr, pr, p_in);
          p_in = pr;
        }
        if (lhs.smem_backed) {
          std::string sa = op.trans_a
              ? emit_swizzled_smem_offset(b, lhs.smem_base, k_reg, r_tmp, lhs.smem_layout)
              : emit_swizzled_smem_offset(b, lhs.smem_base, r_tmp, k_reg, lhs.smem_layout);
          b.emit("mov.f32 {}, 0f00000000;", a_r[mi]);
          if (lhs.smem_layout.elem_bytes == 4) {
            b.emit("{}ld.shared.f32 {}, [{}];", p_in.empty() ? "" : std::format("@{} ", p_in), a_r[mi], sa);
          } else {
            std::string h = b.new_rs();
            b.emit("mov.b16 {}, 0;", h);
            b.emit("{}ld.shared.b16 {}, [{}];", p_in.empty() ? "" : std::format("@{} ", p_in), h, sa);
            std::string cv = (lhs.dtype == DType::BF16) ? emit_bf16_bits_to_f32(b, h) : emit_f16_bits_to_f32(b, h);
            b.emit("mov.f32 {}, {};", a_r[mi], cv);
          }
        }
      }
    }
    if (rhs.smem_backed && !op.trans_b && rhs.smem_layout.elem_bytes == 4) {
      b.emit("mul.lo.u32 {}, {}, {};", c_tmp, tx, spt_n);
      emit_coalesced_smem_load_f32(b, rhs.smem_base, rhs.smem_layout, k_reg, c_tmp,
                                   b_r, spt_n, N_tile, spt_n * bl.threads_n, p_act);
    } else {
      for (uint32_t ni = 0; ni < spt_n; ++ni) {
        b.emit("mad.lo.u32 {}, {}, {}, {};", c_tmp, tx, spt_n, ni);
        std::string p_in = p_act;
        if (spt_n * bl.threads_n > N_tile) {
          std::string pc = b.new_p();
          b.emit("setp.lt.u32 {}, {}, {};", pc, c_tmp, N_tile);
          if (!p_in.empty()) b.emit("and.pred {}, {}, {};", pc, pc, p_in);
          p_in = pc;
        }
        if (rhs.smem_backed) {
          std::string sb = op.trans_b
              ? emit_swizzled_smem_offset(b, rhs.smem_base, c_tmp, k_reg, rhs.smem_layout)
              : emit_swizzled_smem_offset(b, rhs.smem_base, k_reg, c_tmp, rhs.smem_layout);
          b.emit("mov.f32 {}, 0f00000000;", b_r[ni]);
          if (rhs.smem_layout.elem_bytes == 4) {
            b.emit("{}ld.shared.f32 {}, [{}];", p_in.empty() ? "" : std::format("@{} ", p_in), b_r[ni], sb);
          } else {
            std::string h = b.new_rs();
            b.emit("mov.b16 {}, 0;", h);
            b.emit("{}ld.shared.b16 {}, [{}];", p_in.empty() ? "" : std::format("@{} ", p_in), h, sb);
            std::string cv = (rhs.dtype == DType::BF16) ? emit_bf16_bits_to_f32(b, h) : emit_f16_bits_to_f32(b, h);
            b.emit("mov.f32 {}, {};", b_r[ni], cv);
          }
        }
      }
    }
    for (uint32_t mi = 0; mi < spt_m; ++mi) {
      for (uint32_t ni = 0; ni < spt_n; ++ni) {
        b.emit("{}fma.rn.f32 {}, {}, {}, {};", pfx,
               out.regs[mi * spt_n + ni], a_r[mi], b_r[ni], out.regs[mi * spt_n + ni]);
      }
    }
  }
  b.emit("add.u32 {}, {}, 1;", k_reg, k_reg);
  b.emit("bra {};", l_k);
  b.emit("{}:", l_ke);
  return out;
}

}  // namespace tileir::cuda
