module tileir.backend.cuda_ptx.ptx;

import std;

namespace tileir::cuda {
namespace {

uint32_t swz_mask_of(const SharedLayout& sl) noexcept {
  return (sl.swizzle_bits > 0) ? ((1u << sl.swizzle_bits) - 1u) : 0u;
}

}  // namespace

void emit_warp_coords(PtxBuilder& b, const std::string& tid_r,
                      uint32_t warps_n,
                      std::string& warp_r, std::string& warp_c, std::string& lane) {
  std::string wid = b.new_r();
  warp_r = b.new_r();
  warp_c = b.new_r();
  lane = b.new_r();
  b.emit("shr.u32 {}, {}, 5;", wid, tid_r);
  b.emit("and.b32 {}, {}, 31;", lane, tid_r);
  if (warps_n <= 1) {
    b.emit("mov.u32 {}, {};", warp_r, wid);
    b.emit("mov.u32 {}, 0;", warp_c);
  } else {
    b.emit("div.u32 {}, {}, {};", warp_r, wid, warps_n);
    b.emit("rem.u32 {}, {}, {};", warp_c, wid, warps_n);
  }
}

void emit_coalesced_smem_load_f32(PtxBuilder& b, const std::string& smem_base,
                                  const SharedLayout& sl, const std::string& row_r,
                                  const std::string& col_r, std::span<std::string> dst_regs,
                                  uint32_t spt, uint32_t tile_extent, uint32_t layout_extent,
                                  const std::string& p_act) {
  const bool exact = (layout_extent <= tile_extent);
  const bool can_v4 = exact && (spt % 4u == 0) && (sl.row_stride_elems % 4u == 0);
  const bool can_v2 = exact && !can_v4 && (spt % 2u == 0) && (sl.row_stride_elems % 2u == 0);
  const uint32_t vec = can_v4 ? 4u : (can_v2 ? 2u : 1u);
  const std::string pfx_act = p_act.empty() ? "" : std::format("@{} ", p_act);
  std::string c_cur = b.new_r();
  for (uint32_t i = 0; i < spt; i += vec) {
    if (i == 0) b.emit("mov.u32 {}, {};", c_cur, col_r);
    else b.emit("add.u32 {}, {}, {};", c_cur, col_r, i);
    std::string p_in = p_act;
    if (!exact) {
      std::string pe = b.new_p();
      b.emit("setp.lt.u32 {}, {}, {};", pe, c_cur, tile_extent);
      if (!p_in.empty()) b.emit("and.pred {}, {}, {};", pe, pe, p_in);
      p_in = pe;
    }
    std::string addr = emit_swizzled_smem_offset(b, smem_base, row_r, c_cur, sl);
    if (vec == 4u) {
      if (!p_act.empty()) {
        for (uint32_t k = 0; k < 4u; ++k) b.emit("mov.f32 {}, 0f00000000;", dst_regs[i + k]);
      }
      b.emit("{}ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{}];",
             pfx_act, dst_regs[i], dst_regs[i + 1], dst_regs[i + 2], dst_regs[i + 3], addr);
    } else if (vec == 2u) {
      if (!p_act.empty()) {
        b.emit("mov.f32 {}, 0f00000000;", dst_regs[i]);
        b.emit("mov.f32 {}, 0f00000000;", dst_regs[i + 1]);
      }
      b.emit("{}ld.shared.v2.f32 {{{}, {}}}, [{}];",
             pfx_act, dst_regs[i], dst_regs[i + 1], addr);
    } else {
      b.emit("mov.f32 {}, 0f00000000;", dst_regs[i]);
      b.emit("{}ld.shared.f32 {}, [{}];", p_in.empty() ? "" : std::format("@{} ", p_in), dst_regs[i], addr);
    }
  }
}

Result<ValRepr> emit_smem_load_mma(PtxBuilder& b, const GpuSmemLoadOp& op,
                                   const GpuValue& out_val, const ValRepr& view_repr,
                                   const GpuArchDesc& arch, const std::string& tid_r,
                                   bool is_transposed) {
  if (!std::holds_alternative<MmaLayout>(out_val.layout)) {
    return make_error(ErrorCode::BackendError, "emit_smem_load_mma requires MmaLayout output");
  }
  const auto& ml = std::get<MmaLayout>(out_val.layout);
  const auto& sl = view_repr.smem_layout;
  const uint32_t swz = swz_mask_of(sl);

  std::string warp_r, warp_c, lane;
  emit_warp_coords(b, tid_r, ml.warps_n, warp_r, warp_c, lane);

  ValRepr out{ValRepr::Kind::MmaFrag, out_val.dtype, out_val.shape, out_val.layout, {}, {}, {}, false};
  const uint32_t dim0 = static_cast<uint32_t>(out_val.shape[0]);
  const uint32_t dim1 = static_cast<uint32_t>(out_val.shape[1]);
  const uint32_t M_tile = (ml.role == MmaRole::OperandA) ? (is_transposed ? dim1 : dim0) : 0;
  const uint32_t K_tile = (ml.role == MmaRole::OperandA) ? (is_transposed ? dim0 : dim1)
                                                         : (is_transposed ? dim1 : dim0);
  const uint32_t N_tile = (ml.role == MmaRole::OperandB) ? (is_transposed ? dim0 : dim1) : 0;

  if (ml.role == MmaRole::OperandA) {
    const uint32_t warp_m = std::max(ml.mma_m, M_tile / std::max(1u, ml.warps_m));
    const uint32_t m_atoms = warp_m / ml.mma_m;
    const uint32_t k_atoms = std::max(1u, K_tile / ml.mma_k);
    std::string wm0 = b.new_r();
    b.emit("mul.lo.u32 {}, {}, {};", wm0, warp_r, warp_m);
    out.regs.reserve(m_atoms * k_atoms * 4u);

    if (ml.dtype == DType::F32 && sl.elem_bytes == 4) {
      std::string gid = b.new_r(), tid_l = b.new_r();
      b.emit("shr.u32 {}, {}, 2;", gid, lane);
      b.emit("and.b32 {}, {}, 3;", tid_l, lane);
      constexpr std::array<std::pair<uint32_t, uint32_t>, 4> kOff{{{0, 0}, {8, 0}, {0, 4}, {8, 4}}};
      for (uint32_t mi = 0; mi < m_atoms; ++mi) {
        for (uint32_t ki = 0; ki < k_atoms; ++ki) {
          for (auto [dm, dk] : kOff) {
            std::string m_idx = b.new_r(), k_idx = b.new_r();
            b.emit("add.u32 {}, {}, {};", m_idx, wm0, gid);
            if (mi * ml.mma_m + dm > 0) b.emit("add.u32 {}, {}, {};", m_idx, m_idx, mi * ml.mma_m + dm);
            b.emit("add.u32 {}, {}, {};", k_idx, tid_l, ki * ml.mma_k + dk);
            std::string addr = is_transposed
                ? emit_swizzled_smem_offset(b, view_repr.scalar(), k_idx, m_idx, sl.row_stride_elems, sl.elem_bytes, swz)
                : emit_swizzled_smem_offset(b, view_repr.scalar(), m_idx, k_idx, sl.row_stride_elems, sl.elem_bytes, swz);
            std::string f = b.new_f(), tf = b.new_r();
            b.emit("ld.shared.f32 {}, [{}];", f, addr);
            b.emit("cvt.rna.tf32.f32 {}, {};", tf, f);
            out.regs.push_back(std::move(tf));
          }
        }
      }
      return out;
    }

    if (!is_transposed) {
      std::string lr = b.new_r(), lc = b.new_r(), t = b.new_r();
      b.emit("and.b32 {}, {}, 15;", lr, lane);
      b.emit("shr.u32 {}, {}, 4;", t, lane);
      b.emit("shl.b32 {}, {}, 3;", lc, t);
      for (uint32_t mi = 0; mi < m_atoms; ++mi) {
        for (uint32_t ki = 0; ki < k_atoms; ++ki) {
          std::string rr = b.new_r(), cc = b.new_r();
          b.emit("add.u32 {}, {}, {};", rr, wm0, lr);
          if (mi > 0) b.emit("add.u32 {}, {}, {};", rr, rr, mi * ml.mma_m);
          b.emit("add.u32 {}, {}, {};", cc, lc, ki * ml.mma_k);
          std::string addr = emit_swizzled_smem_offset(b, view_repr.scalar(), rr, cc, sl.row_stride_elems, sl.elem_bytes, swz);
          std::array<std::string, 4> frag{b.new_r(), b.new_r(), b.new_r(), b.new_r()};
          if (op.use_ldmatrix && arch.has_ldmatrix) emit_ldmatrix_x4(b, frag, addr, false);
          else return make_error(ErrorCode::BackendError, "Non-ldmatrix MMA A load unsupported");
          for (auto& f : frag) out.regs.push_back(std::move(f));
        }
      }
    } else {
      std::string l_k = b.new_r(), l_m = b.new_r(), q = b.new_r(), t1 = b.new_r(), t2 = b.new_r();
      b.emit("and.b32 {}, {}, 7;", l_k, lane);
      b.emit("shr.u32 {}, {}, 3;", q, lane);
      b.emit("shr.u32 {}, {}, 1;", t1, q);
      b.emit("shl.b32 {}, {}, 3;", t1, t1);
      b.emit("add.u32 {}, {}, {};", l_k, l_k, t1);
      b.emit("and.b32 {}, {}, 1;", t2, q);
      b.emit("shl.b32 {}, {}, 3;", l_m, t2);
      for (uint32_t mi = 0; mi < m_atoms; ++mi) {
        for (uint32_t ki = 0; ki < k_atoms; ++ki) {
          std::string rr = b.new_r(), cc = b.new_r();
          b.emit("add.u32 {}, {}, {};", rr, l_k, ki * ml.mma_k);
          b.emit("add.u32 {}, {}, {};", cc, wm0, l_m);
          if (mi > 0) b.emit("add.u32 {}, {}, {};", cc, cc, mi * ml.mma_m);
          std::string addr = emit_swizzled_smem_offset(b, view_repr.scalar(), rr, cc, sl.row_stride_elems, sl.elem_bytes, swz);
          std::array<std::string, 4> frag{b.new_r(), b.new_r(), b.new_r(), b.new_r()};
          emit_ldmatrix_x4(b, frag, addr, true);
          for (auto& f : frag) out.regs.push_back(std::move(f));
        }
      }
    }
    return out;
  }

  const uint32_t warp_n = std::max(ml.mma_n, N_tile / std::max(1u, ml.warps_n));
  const uint32_t n_atoms = warp_n / ml.mma_n;
  const uint32_t k_atoms = std::max(1u, K_tile / ml.mma_k);
  std::string wn0 = b.new_r();
  b.emit("mul.lo.u32 {}, {}, {};", wn0, warp_c, warp_n);
  out.regs.reserve(n_atoms * k_atoms * 2u);

  if (ml.dtype == DType::F32 && sl.elem_bytes == 4) {
    std::string gid = b.new_r(), tid_l = b.new_r();
    b.emit("shr.u32 {}, {}, 2;", gid, lane);
    b.emit("and.b32 {}, {}, 3;", tid_l, lane);
    constexpr std::array<uint32_t, 2> kKOff{{0, 4}};
    for (uint32_t ni = 0; ni < n_atoms; ++ni) {
      for (uint32_t ki = 0; ki < k_atoms; ++ki) {
        for (uint32_t dk : kKOff) {
          std::string k_idx = b.new_r(), n_idx = b.new_r();
          b.emit("add.u32 {}, {}, {};", k_idx, tid_l, ki * ml.mma_k + dk);
          b.emit("add.u32 {}, {}, {};", n_idx, wn0, gid);
          if (ni * ml.mma_n > 0) b.emit("add.u32 {}, {}, {};", n_idx, n_idx, ni * ml.mma_n);
          std::string addr = is_transposed
              ? emit_swizzled_smem_offset(b, view_repr.scalar(), n_idx, k_idx, sl.row_stride_elems, sl.elem_bytes, swz)
              : emit_swizzled_smem_offset(b, view_repr.scalar(), k_idx, n_idx, sl.row_stride_elems, sl.elem_bytes, swz);
          std::string f = b.new_f(), tf = b.new_r();
          b.emit("ld.shared.f32 {}, [{}];", f, addr);
          b.emit("cvt.rna.tf32.f32 {}, {};", tf, f);
          out.regs.push_back(std::move(tf));
        }
      }
    }
    return out;
  }

  if (!is_transposed) {
    std::string lr = b.new_r();
    b.emit("and.b32 {}, {}, 15;", lr, lane);
    for (uint32_t ni = 0; ni < n_atoms; ++ni) {
      for (uint32_t ki = 0; ki < k_atoms; ++ki) {
        std::string rr = b.new_r(), cc = b.new_r();
        b.emit("add.u32 {}, {}, {};", rr, lr, ki * ml.mma_k);
        b.emit("add.u32 {}, {}, {};", cc, wn0, ni * ml.mma_n);
        std::string addr = emit_swizzled_smem_offset(b, view_repr.scalar(), rr, cc, sl.row_stride_elems, sl.elem_bytes, swz);
        std::array<std::string, 2> frag{b.new_r(), b.new_r()};
        emit_ldmatrix_x2(b, frag, addr, true);
        out.regs.push_back(std::move(frag[0]));
        out.regs.push_back(std::move(frag[1]));
      }
    }
  } else {
    std::string l_n = b.new_r(), l_k = b.new_r(), q = b.new_r();
    b.emit("and.b32 {}, {}, 7;", l_n, lane);
    b.emit("shr.u32 {}, {}, 3;", q, lane);
    b.emit("and.b32 {}, {}, 1;", q, q);
    b.emit("shl.b32 {}, {}, 3;", l_k, q);
    for (uint32_t ni = 0; ni < n_atoms; ++ni) {
      for (uint32_t ki = 0; ki < k_atoms; ++ki) {
        std::string rr = b.new_r(), cc = b.new_r();
        b.emit("add.u32 {}, {}, {};", rr, wn0, l_n);
        if (ni > 0) b.emit("add.u32 {}, {}, {};", rr, rr, ni * ml.mma_n);
        b.emit("add.u32 {}, {}, {};", cc, l_k, ki * ml.mma_k);
        std::string addr = emit_swizzled_smem_offset(b, view_repr.scalar(), rr, cc, sl.row_stride_elems, sl.elem_bytes, swz);
        std::array<std::string, 2> frag{b.new_r(), b.new_r()};
        emit_ldmatrix_x2(b, frag, addr, false);
        out.regs.push_back(std::move(frag[0]));
        out.regs.push_back(std::move(frag[1]));
      }
    }
  }
  return out;
}

}  // namespace tileir::cuda
