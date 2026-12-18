#include "ptx_emitter.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace tilefusion::host::detail::cuda::ptx {

int emit_ptr_add(PtxEmitter& e, int base_rd, int elem_off_r, std::size_t elem_bytes);

// Convert mma_accum (4 f32 per 16x8 tile) to mma_packed_a for chained dot (e.g. FlashAttn P@V).
gpu::TileReg convert_mma_to_packed_a(PtxEmitter& e, const gpu::TileReg& p_tile, DType ab_dtype) {
  if (p_tile.layout != gpu::RegLayoutKind::mma_accum)
    throw std::runtime_error("convert_mma_to_packed_a: expected mma_accum");
  const bool is_tf32 = (ab_dtype == DType::f32);
  const int wn = p_tile.wn_tiles;
  const int k_steps = std::max(1, is_tf32 ? wn : (wn / 2));
  gpu::TileReg out{gpu::RegLayoutKind::mma_packed_a, {p_tile.type.shape, ab_dtype}, {}, p_tile.wm_tiles, k_steps};
  out.regs.reserve(static_cast<std::size_t>(p_tile.wm_tiles * k_steps * 4));
  const std::string cvt2 = (ab_dtype == DType::bf16) ? "cvt.rn.bf16x2.f32 " : "cvt.rn.f16x2.f32 ";

  for (int im = 0; im < p_tile.wm_tiles; ++im) {
    if (is_tf32) {
      for (int ks = 0; ks < k_steps; ++ks) {
        const std::size_t base = static_cast<std::size_t>((im * wn + ks) * 4);
        for (int q = 0; q < 4; ++q) {
          int dst = e.alloc_r();
          e.line("cvt.rna.tf32.f32 " + e.r(dst) + ", " + e.f(p_tile.regs[base + q]) + ";");
          out.regs.push_back(dst);
        }
      }
    } else {
      for (int ks = 0; ks < k_steps; ++ks) {
        const int in0 = ks * 2, in1 = std::min(wn - 1, ks * 2 + 1);
        const std::size_t b0 = static_cast<std::size_t>((im * wn + in0) * 4);
        const std::size_t b1 = static_cast<std::size_t>((im * wn + in1) * 4);
        int a0 = e.alloc_r(), a1 = e.alloc_r(), a2 = e.alloc_r(), a3 = e.alloc_r();
        e.line(cvt2 + e.r(a0) + ", " + e.f(p_tile.regs[b0 + 1]) + ", " + e.f(p_tile.regs[b0 + 0]) + ";");
        e.line(cvt2 + e.r(a1) + ", " + e.f(p_tile.regs[b0 + 3]) + ", " + e.f(p_tile.regs[b0 + 2]) + ";");
        e.line(cvt2 + e.r(a2) + ", " + e.f(p_tile.regs[b1 + 1]) + ", " + e.f(p_tile.regs[b1 + 0]) + ";");
        e.line(cvt2 + e.r(a3) + ", " + e.f(p_tile.regs[b1 + 3]) + ", " + e.f(p_tile.regs[b1 + 2]) + ";");
        out.regs.insert(out.regs.end(), {a0, a1, a2, a3});
      }
    }
  }
  return out;
}

// Compute per-lane MMA row/col coordinate vectors (mma_row_vec or mma_col_vec).
gpu::TileReg emit_coord_for_mma(PtxEmitter& e, const gpu::WarpTiling& wt, int axis, int base_r,
                                const pce::Tile& tile, int warp_m_base_r, int warp_n_base_r, int lane_r) {
  if (axis == 0) {
    gpu::TileReg out{gpu::RegLayoutKind::mma_row_vec, tile, {}, wt.wm_tiles, 1};
    int ldiv4 = e.alloc_r();
    e.line("shr.u32 " + e.r(ldiv4) + ", " + e.r(lane_r) + ", 2;");
    for (int im = 0; im < wt.wm_tiles; ++im) {
      for (int off : {im * 16, im * 16 + 8}) {
        int r_i = e.alloc_r(), f_v = e.alloc_f();
        e.line("add.u32 " + e.r(r_i) + ", " + e.r(base_r) + ", " + e.r(warp_m_base_r) + ";");
        e.line("add.u32 " + e.r(r_i) + ", " + e.r(r_i) + ", " + e.r(ldiv4) + ";");
        if (off > 0) e.line("add.u32 " + e.r(r_i) + ", " + e.r(r_i) + ", " + std::to_string(off) + ";");
        e.line("cvt.rn.f32.u32 " + e.f(f_v) + ", " + e.r(r_i) + ";");
        out.regs.push_back(f_v);
      }
    }
    return out;
  }
  gpu::TileReg out{gpu::RegLayoutKind::mma_col_vec, tile, {}, 1, wt.wn_tiles};
  int lmod4 = e.alloc_r(), c0_lane = e.alloc_r();
  e.line("and.b32 " + e.r(lmod4) + ", " + e.r(lane_r) + ", 3;");
  e.line("shl.b32 " + e.r(c0_lane) + ", " + e.r(lmod4) + ", 1;");
  for (int in = 0; in < wt.wn_tiles; ++in) {
    for (int dc = 0; dc < 2; ++dc) {
      int c_i = e.alloc_r(), f_v = e.alloc_f();
      e.line("add.u32 " + e.r(c_i) + ", " + e.r(base_r) + ", " + e.r(warp_n_base_r) + ";");
      e.line("add.u32 " + e.r(c_i) + ", " + e.r(c_i) + ", " + e.r(c0_lane) + ";");
      if (in * 8 + dc > 0) e.line("add.u32 " + e.r(c_i) + ", " + e.r(c_i) + ", " + std::to_string(in * 8 + dc) + ";");
      e.line("cvt.rn.f32.u32 " + e.f(f_v) + ", " + e.r(c_i) + ";");
      out.regs.push_back(f_v);
    }
  }
  return out;
}

// Load a 1D broadcast slice (1xN or Mx1) directly into mma_col_vec / mma_row_vec registers.
gpu::TileReg emit_1d_slice_for_mma(PtxEmitter& e, const gpu::WarpTiling& wt, int gmem_base_rd,
                                   int batch_r, int row_base_r, int col_base_r,
                                   std::size_t global_rows, std::size_t global_cols,
                                   const pce::Slice& sl, int warp_m_base_r, int warp_n_base_r, int lane_r) {
  const std::size_t eb = PtxEmitter::elem_bytes(sl.type.dtype);
  const bool is_col_vec = (sl.type.shape[0] == 1 && sl.type.shape[1] > 1);
  auto load_elem = [&](int gr, int gc) {
    int p_r = e.alloc_p(), p_c = e.alloc_p(), p_ok = e.alloc_p(), off = e.alloc_r();
    e.line("setp.lt.u32 " + e.p(p_r) + ", " + e.r(gr) + ", " + std::to_string(global_rows) + ";");
    e.line("setp.lt.u32 " + e.p(p_c) + ", " + e.r(gc) + ", " + std::to_string(global_cols) + ";");
    e.line("and.pred " + e.p(p_ok) + ", " + e.p(p_r) + ", " + e.p(p_c) + ";");
    e.line("mad.lo.u32 " + e.r(off) + ", " + e.r(gr) + ", " + std::to_string(global_cols) + ", " + e.r(gc) + ";");
    if (batch_r >= 0) e.line("mad.lo.u32 " + e.r(off) + ", " + e.r(batch_r) + ", " + std::to_string(global_rows * global_cols) + ", " + e.r(off) + ";");
    int ptr = emit_ptr_add(e, gmem_base_rd, off, eb);
    int fv = e.alloc_f();
    e.mov_f32(fv, sl.pad);
    if (sl.type.dtype == DType::f32) {
      e.line("@" + e.p(p_ok) + " ld.global.f32 " + e.f(fv) + ", [" + e.rd(ptr) + "];");
    } else {
      int v16 = e.alloc_r(); e.mov_u32(v16, 0);
      e.line("@" + e.p(p_ok) + " ld.global.u16 " + e.r(v16) + ", [" + e.rd(ptr) + "];");
      e.line("cvt.f32." + std::string(PtxEmitter::ptx_ty(sl.type.dtype)) + " " + e.f(fv) + ", " + e.r(v16) + ";");
    }
    return fv;
  };

  if (is_col_vec) {
    gpu::TileReg out{gpu::RegLayoutKind::mma_col_vec, sl.type, {}, 1, wt.wn_tiles};
    int lmod4 = e.alloc_r(), c0_lane = e.alloc_r();
    e.line("and.b32 " + e.r(lmod4) + ", " + e.r(lane_r) + ", 3;");
    e.line("shl.b32 " + e.r(c0_lane) + ", " + e.r(lmod4) + ", 1;");
    for (int in = 0; in < wt.wn_tiles; ++in) {
      for (int dc = 0; dc < 2; ++dc) {
        int gc = e.alloc_r();
        e.line("add.u32 " + e.r(gc) + ", " + e.r(col_base_r) + ", " + e.r(warp_n_base_r) + ";");
        e.line("add.u32 " + e.r(gc) + ", " + e.r(gc) + ", " + e.r(c0_lane) + ";");
        if (in * 8 + dc > 0) e.line("add.u32 " + e.r(gc) + ", " + e.r(gc) + ", " + std::to_string(in * 8 + dc) + ";");
        out.regs.push_back(load_elem(row_base_r, gc));
      }
    }
    return out;
  }

  gpu::TileReg out{gpu::RegLayoutKind::mma_row_vec, sl.type, {}, wt.wm_tiles, 1};
  int ldiv4 = e.alloc_r();
  e.line("shr.u32 " + e.r(ldiv4) + ", " + e.r(lane_r) + ", 2;");
  for (int im = 0; im < wt.wm_tiles; ++im) {
    for (int off : {im * 16, im * 16 + 8}) {
      int gr = e.alloc_r();
      e.line("add.u32 " + e.r(gr) + ", " + e.r(row_base_r) + ", " + e.r(warp_m_base_r) + ";");
      e.line("add.u32 " + e.r(gr) + ", " + e.r(gr) + ", " + e.r(ldiv4) + ";");
      if (off > 0) e.line("add.u32 " + e.r(gr) + ", " + e.r(gr) + ", " + std::to_string(off) + ";");
      out.regs.push_back(load_elem(gr, col_base_r));
    }
  }
  return out;
}

}  // namespace tilefusion::host::detail::cuda::ptx
