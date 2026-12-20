module tileir.backend.cuda_ptx.ptx;

import std;

namespace tileir::cuda {
namespace {

uint32_t ceil_div_u(uint32_t a, uint32_t b) noexcept {
  return (b == 0) ? 1u : ((a + b - 1u) / b);
}

std::string offset_base_ptr(PtxBuilder& b, const std::string& base, GpuValId offset_val,
                            const std::vector<ValRepr>& vals, DType sdt) {
  if (offset_val == kInvalidGpuVal) return base;
  std::string boff = b.new_rd(), nptr = b.new_rd();
  b.emit("mul.wide.s32 {}, {}, {};", boff, vals[offset_val].scalar(), dtype_bytes(sdt));
  b.emit("add.u64 {}, {}, {};", nptr, base, boff);
  return nptr;
}

}  // namespace

void PtxEmitCtx::emit_async_copy(const GpuAsyncCopyOp& ac) {
  const ValRepr& view = vals[ac.smem_view];
  const SharedLayout& sl = view.smem_layout;
  const DType sdt = ir.params[ac.param_idx].storage_dtype;
  const uint32_t eb = static_cast<uint32_t>(dtype_bytes(sdt));
  const uint32_t rows = static_cast<uint32_t>(std::max(1, ac.tile_shape[0]));
  const uint32_t cols = static_cast<uint32_t>(std::max(1, ac.tile_shape[1]));
  const int32_t sr = ac.strides.size() > 0 ? ac.strides[0] : static_cast<int32_t>(cols);
  const int32_t sc = ac.strides.size() > 1 ? ac.strides[1] : 1;

  int32_t br = -1, bc = -1;
  if (!ac.pred_free) {
    resolve_gpu_global_bounds(ir, ac.param_idx, ac.strides, ac.static_bound_r, ac.static_bound_c, br, bc);
  }

  std::string base_ptr = offset_base_ptr(b, buf_ptrs[ac.param_idx], ac.offset_val, vals, sdt);
  std::string cr0 = (ac.coord_r != kInvalidGpuVal) ? vals[ac.coord_r].scalar() : "0";
  std::string cc0 = (ac.coord_c != kInvalidGpuVal) ? vals[ac.coord_c].scalar() : "0";

  const uint32_t chunk_elems = std::max(1u, 16u / eb);
  const bool can_16b = arch.has_cp_async && (sc == 1) && (cols % chunk_elems == 0) &&
                       (sr > 0) && ((static_cast<uint32_t>(sr) % chunk_elems) == 0);
  const uint32_t swz = (sl.swizzle_bits > 0) ? ((1u << sl.swizzle_bits) - 1u) : 0u;

  if (can_16b) {
    const uint32_t chunks_per_row = cols / chunk_elems;
    const uint32_t total_chunks = rows * chunks_per_row;
    const uint32_t iters = ceil_div_u(total_chunks, block_threads);
    for (uint32_t it = 0; it < iters; ++it) {
      std::string idx = b.new_r(), r_loc = b.new_r(), c_ch = b.new_r(), c_loc = b.new_r();
      if (it == 0) b.emit("mov.u32 {}, {};", idx, tid_r);
      else b.emit("add.u32 {}, {}, {};", idx, tid_r, it * block_threads);
      std::string p_t;
      if (total_chunks % block_threads != 0) {
        p_t = b.new_p();
        b.emit("setp.lt.u32 {}, {}, {};", p_t, idx, total_chunks);
      }
      if (std::has_single_bit(chunks_per_row)) {
        b.emit("shr.u32 {}, {}, {};", r_loc, idx, std::countr_zero(chunks_per_row));
        b.emit("and.b32 {}, {}, {};", c_ch, idx, chunks_per_row - 1u);
      } else {
        b.emit("div.u32 {}, {}, {};", r_loc, idx, chunks_per_row);
        b.emit("rem.u32 {}, {}, {};", c_ch, idx, chunks_per_row);
      }
      b.emit("shl.b32 {}, {}, {};", c_loc, c_ch, std::countr_zero(chunk_elems));
      std::string s_addr = emit_swizzled_smem_offset(
          b, view.scalar(), r_loc, c_loc, sl.row_stride_elems, sl.elem_bytes, swz);
      std::string g_r = b.new_r(), g_c = b.new_r(), g_idx = b.new_r();
      b.emit("add.s32 {}, {}, {};", g_r, cr0, r_loc);
      b.emit("add.s32 {}, {}, {};", g_c, cc0, c_loc);
      b.emit("mad.lo.s32 {}, {}, {}, {};", g_idx, g_r, sr, g_c);
      std::string g_addr = emit_load_global_addr(b, base_ptr, g_idx, sdt);

      std::string src_sz;
      if (br > 0 || bc > 0) {
        std::string p_in;
        if (br > 0) {
          p_in = b.new_p();
          b.emit("setp.lt.u32 {}, {}, {};", p_in, g_r, br);
        }
        if (bc > 0) {
          std::string pc = b.new_p();
          b.emit("setp.lt.u32 {}, {}, {};", pc, g_c, bc);
          if (p_in.empty()) p_in = std::move(pc);
          else b.emit("and.pred {}, {}, {};", p_in, p_in, pc);
        }
        src_sz = b.new_r();
        b.emit("selp.u32 {}, 16, 0, {};", src_sz, p_in);
      }
      if (!p_t.empty()) {
        std::string lskip = b.new_label("cp_sk");
        b.emit("@!{} bra {};", p_t, lskip);
        emit_cp_async_16b(b, s_addr, g_addr, src_sz, arch.has_l2_128b_prefetch);
        b.emit("{}:", lskip);
      } else {
        emit_cp_async_16b(b, s_addr, g_addr, src_sz, arch.has_l2_128b_prefetch);
      }
    }
    return;
  }

  // Scalar predicated fallback for unaligned shapes & transposed strides.
  const uint32_t total = rows * cols;
  const uint32_t iters = ceil_div_u(total, block_threads);
  for (uint32_t it = 0; it < iters; ++it) {
    std::string idx = b.new_r(), r_loc = b.new_r(), c_loc = b.new_r();
    if (it == 0) b.emit("mov.u32 {}, {};", idx, tid_r);
    else b.emit("add.u32 {}, {}, {};", idx, tid_r, it * block_threads);
    std::string p_t;
    if (total % block_threads != 0) {
      p_t = b.new_p();
      b.emit("setp.lt.u32 {}, {}, {};", p_t, idx, total);
    }
    b.emit("div.u32 {}, {}, {};", r_loc, idx, cols);
    b.emit("rem.u32 {}, {}, {};", c_loc, idx, cols);
    std::string g_r = b.new_r(), g_c = b.new_r(), g_idx = b.new_r(), tmp = b.new_r();
    b.emit("add.s32 {}, {}, {};", g_r, cr0, r_loc);
    b.emit("add.s32 {}, {}, {};", g_c, cc0, c_loc);
    b.emit("mul.lo.s32 {}, {}, {};", tmp, g_r, sr);
    b.emit("mad.lo.s32 {}, {}, {}, {};", g_idx, g_c, sc, tmp);

    std::string p_in = b.new_p();
    b.emit("setp.ge.s32 {}, {}, 0;", p_in, g_r);
    if (br > 0) { std::string p2 = b.new_p(); b.emit("setp.lt.s32 {}, {}, {};", p2, g_r, br); b.emit("and.pred {}, {}, {};", p_in, p_in, p2); }
    if (bc > 0) { std::string p2 = b.new_p(); b.emit("setp.lt.s32 {}, {}, {};", p2, g_c, bc); b.emit("and.pred {}, {}, {};", p_in, p_in, p2); }
    if (!p_t.empty()) b.emit("and.pred {}, {}, {};", p_in, p_in, p_t);

    std::string s_addr = emit_swizzled_smem_offset(b, view.scalar(), r_loc, c_loc, sl.row_stride_elems, sl.elem_bytes, swz);
    std::string g_addr = emit_load_global_addr(b, base_ptr, g_idx, sdt);
    std::string pfx_s = p_t.empty() ? "" : std::format("@{} ", p_t);
    if (eb == 2) {
      std::string h = b.new_rs();
      b.emit("mov.b16 {}, 0;", h);
      b.emit("@{} ld.global.b16 {}, [{}];", p_in, h, g_addr);
      b.emit("{}st.shared.b16 [{}], {};", pfx_s, s_addr, h);
    } else {
      std::string f = b.new_f();
      b.emit("mov.f32 {}, 0f00000000;", f);
      b.emit("@{} ld.global.f32 {}, [{}];", p_in, f, g_addr);
      b.emit("{}st.shared.f32 [{}], {};", pfx_s, s_addr, f);
    }
  }
}

void PtxEmitCtx::emit_store_mma_accum(const GpuGlobalStoreOp& gs, const ValRepr& val) {
  const auto& ml = std::get<MmaLayout>(val.layout);
  const DType sdt = ir.params[gs.param_idx].storage_dtype;
  const uint32_t M_tile = static_cast<uint32_t>(val.shape[0]);
  const uint32_t N_tile = static_cast<uint32_t>(val.shape[1]);
  const uint32_t warp_m = M_tile / std::max(1u, ml.warps_m);
  const uint32_t warp_n = N_tile / std::max(1u, ml.warps_n);
  const uint32_t m_atoms = warp_m / ml.mma_m;
  const uint32_t n_atoms = warp_n / ml.mma_n;
  const int32_t sr = gs.strides.size() > 0 ? gs.strides[0] : static_cast<int32_t>(N_tile);
  const int32_t sc = gs.strides.size() > 1 ? gs.strides[1] : 1;

  std::string base_ptr = offset_base_ptr(b, buf_ptrs[gs.param_idx], gs.offset_val, vals, sdt);
  std::string cr0 = (gs.coord_r != kInvalidGpuVal) ? vals[gs.coord_r].scalar() : "0";
  std::string cc0 = (gs.coord_c != kInvalidGpuVal) ? vals[gs.coord_c].scalar() : "0";

  std::string wr, wc, lane;
  emit_warp_coords(b, tid_r, ml.warps_n, wr, wc, lane);
  std::string wm0 = b.new_r(), wn0 = b.new_r();
  b.emit("mul.lo.u32 {}, {}, {};", wm0, wr, warp_m);
  b.emit("mul.lo.u32 {}, {}, {};", wn0, wc, warp_n);

  std::string c_gid = b.new_r(), c_tid = b.new_r(), c_t2 = b.new_r();
  b.emit("shr.u32 {}, {}, 2;", c_gid, lane);
  b.emit("and.b32 {}, {}, 3;", c_tid, lane);
  b.emit("shl.b32 {}, {}, 1;", c_t2, c_tid);

  const bool exact = (gs.static_bound_r < 0 && gs.static_bound_c < 0);
  for (uint32_t mi = 0; mi < m_atoms; ++mi) {
    for (uint32_t ni = 0; ni < n_atoms; ++ni) {
      const size_t d_off = (mi * n_atoms + ni) * 4u;
      for (uint32_t pair = 0; pair < 2; ++pair) {
        const uint32_t r_off = mi * ml.mma_m + pair * 8u;
        const uint32_t c_off = ni * ml.mma_n;
        std::string r = b.new_r(), c = b.new_r();
        b.emit("add.s32 {}, {}, {};", r, cr0, wm0);
        b.emit("add.s32 {}, {}, {};", r, r, c_gid);
        if (r_off > 0) b.emit("add.s32 {}, {}, {};", r, r, r_off);
        b.emit("add.s32 {}, {}, {};", c, cc0, wn0);
        b.emit("add.s32 {}, {}, {};", c, c, c_t2);
        if (c_off > 0) b.emit("add.s32 {}, {}, {};", c, c, c_off);

        const std::string& d0 = val.regs[d_off + pair * 2 + 0];
        const std::string& d1 = val.regs[d_off + pair * 2 + 1];
        if (exact && sc == 1) {
          std::string g_idx = b.new_r();
          b.emit("mad.lo.s32 {}, {}, {}, {};", g_idx, r, sr, c);
          std::string addr = emit_load_global_addr(b, base_ptr, g_idx, sdt);
          if (sdt == DType::F32) {
            b.emit("st.global.v2.f32 [{}], {{{}, {}}};", addr, d0, d1);
          } else {
            std::string h0 = (sdt == DType::BF16) ? emit_f32_to_bf16_bits(b, d0) : emit_f32_to_f16_bits(b, d0);
            std::string h1 = (sdt == DType::BF16) ? emit_f32_to_bf16_bits(b, d1) : emit_f32_to_f16_bits(b, d1);
            std::string pk = b.new_r();
            b.emit("mov.b32 {}, {{{}, {}}};", pk, h0, h1);
            b.emit("st.global.b32 [{}], {};", addr, pk);
          }
        } else {
          std::string pr = b.new_p(), pc0 = b.new_p(), pc1 = b.new_p(), p0 = b.new_p(), p1 = b.new_p();
          std::string c1 = b.new_r(), g0 = b.new_r(), g1 = b.new_r(), t = b.new_r();
          b.emit("add.s32 {}, {}, 1;", c1, c);
          b.emit("setp.lt.s32 {}, {}, {};", pr, r, gs.static_bound_r > 0 ? gs.static_bound_r : 0x7fffffff);
          b.emit("setp.lt.s32 {}, {}, {};", pc0, c, gs.static_bound_c > 0 ? gs.static_bound_c : 0x7fffffff);
          b.emit("setp.lt.s32 {}, {}, {};", pc1, c1, gs.static_bound_c > 0 ? gs.static_bound_c : 0x7fffffff);
          b.emit("and.pred {}, {}, {};", p0, pr, pc0);
          b.emit("and.pred {}, {}, {};", p1, pr, pc1);
          b.emit("mul.lo.s32 {}, {}, {};", t, r, sr);
          b.emit("mad.lo.s32 {}, {}, {}, {};", g0, c, sc, t);
          b.emit("mad.lo.s32 {}, {}, {}, {};", g1, c1, sc, t);
          emit_global_store_elem(b, base_ptr, g0, d0, sdt, DType::F32, p0);
          emit_global_store_elem(b, base_ptr, g1, d1, sdt, DType::F32, p1);
        }
      }
    }
  }
}

ValRepr PtxEmitCtx::emit_load_mma_accum(const GpuGlobalLoadOp& gl, const GpuValue& ov) {
  const auto& ml = std::get<MmaLayout>(ov.layout);
  const DType sdt = ir.params[gl.param_idx].storage_dtype;
  const uint32_t M_tile = static_cast<uint32_t>(gl.tile_shape[0]);
  const uint32_t N_tile = static_cast<uint32_t>(gl.tile_shape[1]);
  const uint32_t warp_m = M_tile / std::max(1u, ml.warps_m);
  const uint32_t warp_n = N_tile / std::max(1u, ml.warps_n);
  const uint32_t m_atoms = warp_m / ml.mma_m;
  const uint32_t n_atoms = warp_n / ml.mma_n;
  const int32_t sr = gl.strides.size() > 0 ? gl.strides[0] : static_cast<int32_t>(N_tile);
  const int32_t sc = gl.strides.size() > 1 ? gl.strides[1] : 1;

  std::string base_ptr = offset_base_ptr(b, buf_ptrs[gl.param_idx], gl.offset_val, vals, sdt);
  std::string cr0 = (gl.coord_r != kInvalidGpuVal) ? vals[gl.coord_r].scalar() : "0";
  std::string cc0 = (gl.coord_c != kInvalidGpuVal) ? vals[gl.coord_c].scalar() : "0";
  std::string pad_r = (gl.pad_val != kInvalidGpuVal) ? vals[gl.pad_val].scalar() : "";

  std::string wr, wc, lane;
  emit_warp_coords(b, tid_r, ml.warps_n, wr, wc, lane);
  std::string wm0 = b.new_r(), wn0 = b.new_r();
  b.emit("mul.lo.u32 {}, {}, {};", wm0, wr, warp_m);
  b.emit("mul.lo.u32 {}, {}, {};", wn0, wc, warp_n);

  std::string c_gid = b.new_r(), c_tid = b.new_r(), c_t2 = b.new_r();
  b.emit("shr.u32 {}, {}, 2;", c_gid, lane);
  b.emit("and.b32 {}, {}, 3;", c_tid, lane);
  b.emit("shl.b32 {}, {}, 1;", c_t2, c_tid);

  const bool exact = (gl.static_bound_r < 0 && gl.static_bound_c < 0);
  ValRepr out{ValRepr::Kind::MmaFrag, ov.dtype, gl.tile_shape, ov.layout, {}, {}, {}, false};
  out.regs.resize(static_cast<size_t>(m_atoms) * n_atoms * 4u);
  for (uint32_t mi = 0; mi < m_atoms; ++mi) {
    for (uint32_t ni = 0; ni < n_atoms; ++ni) {
      const size_t d_off = (mi * n_atoms + ni) * 4u;
      for (uint32_t pair = 0; pair < 2; ++pair) {
        const uint32_t r_off = mi * ml.mma_m + pair * 8u;
        const uint32_t c_off = ni * ml.mma_n;
        std::string r = b.new_r(), c = b.new_r(), c1 = b.new_r();
        b.emit("add.s32 {}, {}, {};", r, cr0, wm0);
        b.emit("add.s32 {}, {}, {};", r, r, c_gid);
        if (r_off > 0) b.emit("add.s32 {}, {}, {};", r, r, r_off);
        b.emit("add.s32 {}, {}, {};", c, cc0, wn0);
        b.emit("add.s32 {}, {}, {};", c, c, c_t2);
        if (c_off > 0) b.emit("add.s32 {}, {}, {};", c, c, c_off);
        b.emit("add.s32 {}, {}, 1;", c1, c);

        std::string t = b.new_r(), g0 = b.new_r(), g1 = b.new_r();
        b.emit("mul.lo.s32 {}, {}, {};", t, r, sr);
        b.emit("mad.lo.s32 {}, {}, {}, {};", g0, c, sc, t);
        b.emit("mad.lo.s32 {}, {}, {}, {};", g1, c1, sc, t);
        std::string p0, p1;
        if (!exact) {
          std::string pr = b.new_p(), pc0 = b.new_p(), pc1 = b.new_p();
          p0 = b.new_p(); p1 = b.new_p();
          b.emit("setp.lt.s32 {}, {}, {};", pr, r, gl.static_bound_r > 0 ? gl.static_bound_r : 0x7fffffff);
          b.emit("setp.lt.s32 {}, {}, {};", pc0, c, gl.static_bound_c > 0 ? gl.static_bound_c : 0x7fffffff);
          b.emit("setp.lt.s32 {}, {}, {};", pc1, c1, gl.static_bound_c > 0 ? gl.static_bound_c : 0x7fffffff);
          b.emit("and.pred {}, {}, {};", p0, pr, pc0);
          b.emit("and.pred {}, {}, {};", p1, pr, pc1);
        }
        out.regs[d_off + pair * 2 + 0] = emit_global_load_elem(b, base_ptr, g0, sdt, ov.dtype, p0, pad_r);
        out.regs[d_off + pair * 2 + 1] = emit_global_load_elem(b, base_ptr, g1, sdt, ov.dtype, p1, pad_r);
      }
    }
  }
  return out;
}

ValRepr PtxEmitCtx::emit_load_reg_tile(const GpuGlobalLoadOp& gl, const GpuValue& ov) {
  const auto& bl = std::get<BlockedLayout>(ov.layout);
  const DType sdt = ir.params[gl.param_idx].storage_dtype;
  const uint32_t M_tile = static_cast<uint32_t>(gl.tile_shape[0]);
  const uint32_t N_tile = static_cast<uint32_t>(gl.tile_shape[1]);
  const int32_t sr = gl.strides.size() > 0 ? gl.strides[0] : static_cast<int32_t>(N_tile);
  const int32_t sc = gl.strides.size() > 1 ? gl.strides[1] : 1;

  std::string base_ptr = offset_base_ptr(b, buf_ptrs[gl.param_idx], gl.offset_val, vals, sdt);
  std::string cr0 = (gl.coord_r != kInvalidGpuVal) ? vals[gl.coord_r].scalar() : "0";
  std::string cc0 = (gl.coord_c != kInvalidGpuVal) ? vals[gl.coord_c].scalar() : "0";
  std::string pad_r = (gl.pad_val != kInvalidGpuVal) ? vals[gl.pad_val].scalar() : "";

  std::string ty = b.new_r(), tx = b.new_r();
  b.emit("div.u32 {}, {}, {};", ty, tid_r, bl.threads_n);
  b.emit("rem.u32 {}, {}, {};", tx, tid_r, bl.threads_n);
  const uint32_t active_thr = bl.threads_m * bl.threads_n;

  ValRepr out{ValRepr::Kind::RegTile, ov.dtype, gl.tile_shape, ov.layout, {}, {}, {}, false};
  out.regs.reserve(static_cast<size_t>(bl.size_per_thread_m) * bl.size_per_thread_n);
  for (uint32_t mi = 0; mi < bl.size_per_thread_m; ++mi) {
    std::string r_l = b.new_r(), g_r = b.new_r();
    b.emit("mad.lo.u32 {}, {}, {}, {};", r_l, ty, bl.size_per_thread_m, mi);
    b.emit("add.s32 {}, {}, {};", g_r, cr0, r_l);
    for (uint32_t ni = 0; ni < bl.size_per_thread_n; ++ni) {
      std::string c_l = b.new_r(), g_c = b.new_r(), g_idx = b.new_r(), t = b.new_r();
      b.emit("mad.lo.u32 {}, {}, {}, {};", c_l, tx, bl.size_per_thread_n, ni);
      b.emit("add.s32 {}, {}, {};", g_c, cc0, c_l);
      b.emit("mul.lo.s32 {}, {}, {};", t, g_r, sr);
      b.emit("mad.lo.s32 {}, {}, {}, {};", g_idx, g_c, sc, t);
      std::string p_in = b.new_p();
      b.emit("setp.lt.u32 {}, {}, {};", p_in, tid_r, active_thr);
      if (bl.size_per_thread_m * bl.threads_m > M_tile) { std::string p2 = b.new_p(); b.emit("setp.lt.u32 {}, {}, {};", p2, r_l, M_tile); b.emit("and.pred {}, {}, {};", p_in, p_in, p2); }
      if (bl.size_per_thread_n * bl.threads_n > N_tile) { std::string p2 = b.new_p(); b.emit("setp.lt.u32 {}, {}, {};", p2, c_l, N_tile); b.emit("and.pred {}, {}, {};", p_in, p_in, p2); }
      if (gl.static_bound_r > 0) { std::string p2 = b.new_p(); b.emit("setp.lt.s32 {}, {}, {};", p2, g_r, gl.static_bound_r); b.emit("and.pred {}, {}, {};", p_in, p_in, p2); }
      if (gl.static_bound_c > 0) { std::string p2 = b.new_p(); b.emit("setp.lt.s32 {}, {}, {};", p2, g_c, gl.static_bound_c); b.emit("and.pred {}, {}, {};", p_in, p_in, p2); }
      out.regs.push_back(emit_global_load_elem(b, base_ptr, g_idx, sdt, ov.dtype, p_in, pad_r));
    }
  }
  return out;
}

void PtxEmitCtx::emit_store_reg_tile(const GpuGlobalStoreOp& gs, const ValRepr& val) {
  const auto& bl = std::get<BlockedLayout>(val.layout);
  const DType sdt = ir.params[gs.param_idx].storage_dtype;
  const uint32_t M_tile = static_cast<uint32_t>(val.shape[0]);
  const uint32_t N_tile = static_cast<uint32_t>(val.shape[1]);
  const int32_t sr = gs.strides.size() > 0 ? gs.strides[0] : static_cast<int32_t>(N_tile);
  const int32_t sc = gs.strides.size() > 1 ? gs.strides[1] : 1;

  std::string base_ptr = offset_base_ptr(b, buf_ptrs[gs.param_idx], gs.offset_val, vals, sdt);
  std::string cr0 = (gs.coord_r != kInvalidGpuVal) ? vals[gs.coord_r].scalar() : "0";
  std::string cc0 = (gs.coord_c != kInvalidGpuVal) ? vals[gs.coord_c].scalar() : "0";

  std::string ty = b.new_r(), tx = b.new_r();
  b.emit("div.u32 {}, {}, {};", ty, tid_r, bl.threads_n);
  b.emit("rem.u32 {}, {}, {};", tx, tid_r, bl.threads_n);
  const uint32_t active_thr = bl.threads_m * bl.threads_n;

  for (uint32_t mi = 0; mi < bl.size_per_thread_m; ++mi) {
    std::string r_l = b.new_r(), g_r = b.new_r();
    b.emit("mad.lo.u32 {}, {}, {}, {};", r_l, ty, bl.size_per_thread_m, mi);
    b.emit("add.s32 {}, {}, {};", g_r, cr0, r_l);
    for (uint32_t ni = 0; ni < bl.size_per_thread_n; ++ni) {
      std::string c_l = b.new_r(), g_c = b.new_r(), g_idx = b.new_r(), t = b.new_r();
      b.emit("mad.lo.u32 {}, {}, {}, {};", c_l, tx, bl.size_per_thread_n, ni);
      b.emit("add.s32 {}, {}, {};", g_c, cc0, c_l);
      b.emit("mul.lo.s32 {}, {}, {};", t, g_r, sr);
      b.emit("mad.lo.s32 {}, {}, {}, {};", g_idx, g_c, sc, t);
      std::string p_in = b.new_p();
      b.emit("setp.lt.u32 {}, {}, {};", p_in, tid_r, active_thr);
      if (bl.size_per_thread_m * bl.threads_m > M_tile) { std::string p2 = b.new_p(); b.emit("setp.lt.u32 {}, {}, {};", p2, r_l, M_tile); b.emit("and.pred {}, {}, {};", p_in, p_in, p2); }
      if (bl.size_per_thread_n * bl.threads_n > N_tile) { std::string p2 = b.new_p(); b.emit("setp.lt.u32 {}, {}, {};", p2, c_l, N_tile); b.emit("and.pred {}, {}, {};", p_in, p_in, p2); }
      if (gs.static_bound_r > 0) { std::string p2 = b.new_p(); b.emit("setp.lt.s32 {}, {}, {};", p2, g_r, gs.static_bound_r); b.emit("and.pred {}, {}, {};", p_in, p_in, p2); }
      if (gs.static_bound_c > 0) { std::string p2 = b.new_p(); b.emit("setp.lt.s32 {}, {}, {};", p2, g_c, gs.static_bound_c); b.emit("and.pred {}, {}, {};", p_in, p_in, p2); }
      emit_global_store_elem(b, base_ptr, g_idx, val.regs[mi * bl.size_per_thread_n + ni], sdt, val.dtype, p_in);
    }
  }
}

void PtxEmitCtx::emit_smem_store_reg_tile(const GpuSmemStoreOp& st) {
  const ValRepr& src = vals[st.value];
  const ValRepr& vw = vals[st.view];
  if (src.kind != ValRepr::Kind::RegTile || !is_blocked_layout(src.layout)) return;
  const auto& bl = std::get<BlockedLayout>(src.layout);
  const auto& sl = vw.smem_layout;
  const uint32_t swz = (sl.swizzle_bits > 0) ? ((1u << sl.swizzle_bits) - 1u) : 0u;
  const uint32_t rows = (vw.shape.size() >= 1) ? static_cast<uint32_t>(std::max(1, vw.shape[0])) : 1u;
  const uint32_t cols = (vw.shape.size() >= 2) ? static_cast<uint32_t>(std::max(1, vw.shape[1])) : 1u;
  const uint32_t active_thr = bl.threads_m * bl.threads_n;

  std::string ty = b.new_r(), tx = b.new_r();
  b.emit("div.u32 {}, {}, {};", ty, tid_r, bl.threads_n);
  b.emit("rem.u32 {}, {}, {};", tx, tid_r, bl.threads_n);
  std::string p_act;
  if (active_thr < block_threads) {
    p_act = b.new_p();
    b.emit("setp.lt.u32 {}, {}, {};", p_act, tid_r, active_thr);
  }
  for (uint32_t mi = 0; mi < bl.size_per_thread_m; ++mi) {
    std::string r_l = b.new_r();
    b.emit("mad.lo.u32 {}, {}, {}, {};", r_l, ty, bl.size_per_thread_m, mi);
    for (uint32_t ni = 0; ni < bl.size_per_thread_n; ++ni) {
      std::string c_l = b.new_r();
      b.emit("mad.lo.u32 {}, {}, {}, {};", c_l, tx, bl.size_per_thread_n, ni);
      std::string p_in = p_act;
      if (bl.size_per_thread_m * bl.threads_m > rows) { std::string pr = b.new_p(); b.emit("setp.lt.u32 {}, {}, {};", pr, r_l, rows); if (!p_in.empty()) b.emit("and.pred {}, {}, {};", pr, pr, p_in); p_in = pr; }
      if (bl.size_per_thread_n * bl.threads_n > cols) { std::string pc = b.new_p(); b.emit("setp.lt.u32 {}, {}, {};", pc, c_l, cols); if (!p_in.empty()) b.emit("and.pred {}, {}, {};", pc, pc, p_in); p_in = pc; }
      std::string pfx = p_in.empty() ? "" : std::format("@{} ", p_in);
      std::string addr = emit_swizzled_smem_offset(b, vw.scalar(), r_l, c_l, sl.row_stride_elems, sl.elem_bytes, swz);
      if (sl.elem_bytes == 2) {
        std::string h = (vw.dtype == DType::BF16)
            ? emit_f32_to_bf16_bits(b, src.regs[mi * bl.size_per_thread_n + ni])
            : emit_f32_to_f16_bits(b, src.regs[mi * bl.size_per_thread_n + ni]);
        b.emit("{}st.shared.b16 [{}], {};", pfx, addr, h);
      } else {
        b.emit("{}st.shared.f32 [{}], {};", pfx, addr, src.regs[mi * bl.size_per_thread_n + ni]);
      }
    }
  }
}

}  // namespace tileir::cuda
