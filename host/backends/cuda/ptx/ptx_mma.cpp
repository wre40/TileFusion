#include "ptx_emitter.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace tilefusion::host::detail::cuda::ptx {

int emit_swizzled_smem_off(PtxEmitter& e, const gpu::SwizzleLayout& smem, int row_r, int col_chunk_r);
int emit_ptr_add(PtxEmitter& e, int base_rd, int elem_off_r, std::size_t elem_bytes);
gpu::TileReg convert_mma_to_packed_a(PtxEmitter& e, const gpu::TileReg& p_tile, DType ab_dtype);

gpu::TileReg emit_mma_accum_init(PtxEmitter& e, const gpu::WarpTiling& wt,
                                 std::size_t bm, std::size_t bn, float val) {
  gpu::TileReg acc{gpu::RegLayoutKind::mma_accum, pce::Tile{{bm, bn}, DType::f32}, {}, wt.wm_tiles, wt.wn_tiles};
  acc.regs.reserve(static_cast<std::size_t>(wt.wm_tiles * wt.wn_tiles * 4));
  for (int i = 0; i < wt.wm_tiles * wt.wn_tiles * 4; ++i) {
    int r = e.alloc_f(); e.mov_f32(r, val); acc.regs.push_back(r);
  }
  return acc;
}

static int emit_ldmatrix_a_addr(PtxEmitter& e, const gpu::SwizzleLayout& smem_a,
                                int smem_stage_r, int warp_m_base_r, int lane_r,
                                int im, int k_step, int chunks_per_k) {
  int lane16 = e.alloc_r(), lane_hi = e.alloc_r(), row = e.alloc_r(), col_chunk = e.alloc_r();
  e.line("and.b32 " + e.r(lane16) + ", " + e.r(lane_r) + ", 15;");
  e.line("shr.u32 " + e.r(lane_hi) + ", " + e.r(lane_r) + ", 4;");
  e.line("add.u32 " + e.r(row) + ", " + e.r(warp_m_base_r) + ", " + e.r(lane16) + ";");
  if (im > 0) e.line("add.u32 " + e.r(row) + ", " + e.r(row) + ", " + std::to_string(im * 16) + ";");
  if (k_step > 0) e.line("add.u32 " + e.r(col_chunk) + ", " + e.r(lane_hi) + ", " + std::to_string(k_step * chunks_per_k) + ";");
  else e.line("mov.u32 " + e.r(col_chunk) + ", " + e.r(lane_hi) + ";");
  int off = emit_swizzled_smem_off(e, smem_a, row, col_chunk);
  int addr = e.alloc_r();
  e.line("add.u32 " + e.r(addr) + ", " + e.r(smem_stage_r) + ", " + e.r(off) + ";");
  return addr;
}

static int emit_ldmatrix_b_addr(PtxEmitter& e, const gpu::SwizzleLayout& smem_b,
                                int smem_stage_r, int warp_n_base_r, int lane_r,
                                int in, int k_step, bool b_trans, bool pair_x4) {
  int row = e.alloc_r(), col_chunk = e.alloc_r();
  const int elem_shift = (smem_b.elem_bytes == 4) ? 2 : 3;
  const int k_rows = (smem_b.elem_bytes == 4) ? 8 : 16;
  if (!b_trans) {
    int lane16 = e.alloc_r(), col_elem = e.alloc_r();
    e.line("and.b32 " + e.r(lane16) + ", " + e.r(lane_r) + ", " + std::to_string(k_rows - 1) + ";");
    if (k_step > 0) e.line("add.u32 " + e.r(row) + ", " + e.r(lane16) + ", " + std::to_string(k_step * k_rows) + ";");
    else e.line("mov.u32 " + e.r(row) + ", " + e.r(lane16) + ";");
    if (pair_x4) {
      // Lanes 0..15 load col in*8; lanes 16..31 load col (in+1)*8 -> single ldmatrix.x4!
      int lane_hi = e.alloc_r(), n_off = e.alloc_r();
      e.line("shr.u32 " + e.r(lane_hi) + ", " + e.r(lane_r) + ", 4;");
      e.line("shl.b32 " + e.r(n_off) + ", " + e.r(lane_hi) + ", 3;");
      e.line("add.u32 " + e.r(col_elem) + ", " + e.r(warp_n_base_r) + ", " + e.r(n_off) + ";");
      if (in > 0) e.line("add.u32 " + e.r(col_elem) + ", " + e.r(col_elem) + ", " + std::to_string(in * 8) + ";");
    } else {
      e.line("add.u32 " + e.r(col_elem) + ", " + e.r(warp_n_base_r) + ", " + std::to_string(in * 8) + ";");
    }
    e.line("shr.u32 " + e.r(col_chunk) + ", " + e.r(col_elem) + ", " + std::to_string(elem_shift) + ";");
  } else {
    int l8 = e.alloc_r(), lhi = e.alloc_r();
    e.line("and.b32 " + e.r(l8) + ", " + e.r(lane_r) + ", 7;");
    e.line("shr.u32 " + e.r(lhi) + ", " + e.r(lane_r) + ", 3;");
    int k_hi = e.alloc_r();
    e.line("and.b32 " + e.r(k_hi) + ", " + e.r(lhi) + ", 1;");
    if (pair_x4) {
      int n_hi = e.alloc_r(), n_off = e.alloc_r();
      e.line("shr.u32 " + e.r(n_hi) + ", " + e.r(lane_r) + ", 4;");
      e.line("shl.b32 " + e.r(n_off) + ", " + e.r(n_hi) + ", 3;");
      e.line("add.u32 " + e.r(row) + ", " + e.r(warp_n_base_r) + ", " + e.r(l8) + ";");
      e.line("add.u32 " + e.r(row) + ", " + e.r(row) + ", " + e.r(n_off) + ";");
    } else {
      e.line("add.u32 " + e.r(row) + ", " + e.r(warp_n_base_r) + ", " + e.r(l8) + ";");
    }
    if (in > 0) e.line("add.u32 " + e.r(row) + ", " + e.r(row) + ", " + std::to_string(in * 8) + ";");
    if (k_step > 0) e.line("add.u32 " + e.r(col_chunk) + ", " + e.r(k_hi) + ", " + std::to_string(k_step * 2) + ";");
    else e.line("mov.u32 " + e.r(col_chunk) + ", " + e.r(k_hi) + ";");
  }
  int off = emit_swizzled_smem_off(e, smem_b, row, col_chunk);
  int addr = e.alloc_r();
  e.line("add.u32 " + e.r(addr) + ", " + e.r(smem_stage_r) + ", " + e.r(off) + ";");
  return addr;
}

// Preload small Prologue SMEM tile (e.g. FlashAttn Q[D=64]) into MmaPackedA registers (0 LDSM in K loop!).
gpu::TileReg emit_preload_smem_to_packed_a(PtxEmitter& e, const gpu::WarpTiling& wt,
                                           const gpu::TileReg& src, int warp_m_base_r, int lane_r,
                                           std::size_t mma_k) {
  const int k_steps = std::max(1, static_cast<int>(src.type.shape[1] / mma_k));
  gpu::TileReg out{gpu::RegLayoutKind::mma_packed_a, src.type, {}, wt.wm_tiles, k_steps};
  out.regs.reserve(static_cast<std::size_t>(wt.wm_tiles * k_steps * 4));
  for (int im = 0; im < wt.wm_tiles; ++im) {
    for (int ks = 0; ks < k_steps; ++ks) {
      int a0 = e.alloc_r(), a1 = e.alloc_r(), a2 = e.alloc_r(), a3 = e.alloc_r();
      int addr = emit_ldmatrix_a_addr(e, src.smem, src.smem_ptr_r, warp_m_base_r, lane_r, im, ks, 2);
      e.ldmatrix_x4(a0, a1, a2, a3, addr, false);
      out.regs.insert(out.regs.end(), {a0, a1, a2, a3});
    }
  }
  return out;
}

// Unified Op::dot lowering: strictly f32 accumulate for f16/bf16 and tf32 (when allowed).
gpu::TileReg emit_dot(PtxEmitter& e, const gpu::WarpTiling& wt, const gpu::TileReg& a, const gpu::TileReg& b,
                      gpu::TileReg* acc_inout, int warp_m_base_r, int warp_n_base_r, int lane_r,
                      DType storage, bool allow_tf32) {
  if (b.layout != gpu::RegLayoutKind::swizzled_smem)
    throw std::runtime_error("TileFusion PTX emit_dot: RHS operand must reside in SwizzledSmem");
  if (storage == DType::f32 && !allow_tf32)
    throw std::runtime_error("TileFusion PTX emit_dot: IEEE f32 dot without TF32 is unsupported");

  const bool is_tf32 = (storage == DType::f32);
  const std::size_t out_m = a.type.shape[0];
  const std::size_t out_n = b.transposed ? b.type.shape[0] : b.type.shape[1];
  const std::size_t bk = b.transposed ? b.type.shape[1] : b.type.shape[0];
  const int k_atom = is_tf32 ? 8 : 16;
  const int k_steps = std::max(1, static_cast<int>(bk / k_atom));

  gpu::WarpTiling eff_wt = wt;
  eff_wt.wn_tiles = std::max(1, static_cast<int>(out_n / (wt.warps_n * 8)));
  gpu::TileReg acc = acc_inout ? *acc_inout : emit_mma_accum_init(e, eff_wt, out_m, out_n, 0.0f);

  auto issue_mma = [&](std::size_t base, int a0, int a1, int a2, int a3, int b0, int b1) {
    if (is_tf32) e.mma_m16n8k8_tf32(acc.regs[base], acc.regs[base + 1], acc.regs[base + 2], acc.regs[base + 3],
                                    a0, a1, a2, a3, b0, b1,
                                    acc.regs[base], acc.regs[base + 1], acc.regs[base + 2], acc.regs[base + 3]);
    else e.mma_m16n8k16(acc.regs[base], acc.regs[base + 1], acc.regs[base + 2], acc.regs[base + 3],
                        a0, a1, a2, a3, b0, b1,
                        acc.regs[base], acc.regs[base + 1], acc.regs[base + 2], acc.regs[base + 3], storage);
  };

  auto load_b_slice = [&](std::vector<std::array<int, 2>>& fb, int ks) {
    const bool use_x4 = !is_tf32 && (eff_wt.wn_tiles % 2 == 0);
    for (int in = 0; in < eff_wt.wn_tiles; in += (use_x4 ? 2 : 1)) {
      int addr = emit_ldmatrix_b_addr(e, b.smem, b.smem_ptr_r, warp_n_base_r, lane_r, in, ks, b.transposed, use_x4);
      if (use_x4) e.ldmatrix_x4(fb[in][0], fb[in][1], fb[in + 1][0], fb[in + 1][1], addr, !b.transposed);
      else e.ldmatrix_x2(fb[in][0], fb[in][1], addr, !b.transposed);
    }
  };

  if (a.layout == gpu::RegLayoutKind::swizzled_smem) {
    std::vector<std::array<int, 4>> fa[2];
    std::vector<std::array<int, 2>> fb[2];
    for (int bk_i = 0; bk_i < 2; ++bk_i) {
      fa[bk_i].resize(eff_wt.wm_tiles);
      fb[bk_i].resize(eff_wt.wn_tiles);
      for (int im = 0; im < eff_wt.wm_tiles; ++im) for (int q = 0; q < 4; ++q) fa[bk_i][im][q] = e.alloc_r();
      for (int in = 0; in < eff_wt.wn_tiles; ++in) for (int q = 0; q < 2; ++q) fb[bk_i][in][q] = e.alloc_r();
    }
    auto load_k = [&](int bank, int ks) {
      for (int im = 0; im < eff_wt.wm_tiles; ++im) {
        int addr = emit_ldmatrix_a_addr(e, a.smem, a.smem_ptr_r, warp_m_base_r, lane_r, im, ks, 2);
        e.ldmatrix_x4(fa[bank][im][0], fa[bank][im][1], fa[bank][im][2], fa[bank][im][3], addr, false);
      }
      load_b_slice(fb[bank], ks);
    };
    load_k(0, 0);
    for (int ks = 0; ks < k_steps; ++ks) {
      if (ks + 1 < k_steps) load_k((ks + 1) & 1, ks + 1);
      int cur = ks & 1;
      for (int im = 0; im < eff_wt.wm_tiles; ++im)
        for (int in = 0; in < eff_wt.wn_tiles; ++in)
          issue_mma(static_cast<std::size_t>((im * eff_wt.wn_tiles + in) * 4),
                    fa[cur][im][0], fa[cur][im][1], fa[cur][im][2], fa[cur][im][3], fb[cur][in][0], fb[cur][in][1]);
    }
    return acc;
  }

  gpu::TileReg packed = (a.layout == gpu::RegLayoutKind::mma_packed_a) ? a : convert_mma_to_packed_a(e, a, storage);
  const int p_k_steps = packed.wn_tiles;
  std::vector<std::array<int, 2>> fb(eff_wt.wn_tiles);
  for (int in = 0; in < eff_wt.wn_tiles; ++in) { fb[in][0] = e.alloc_r(); fb[in][1] = e.alloc_r(); }
  for (int ks = 0; ks < p_k_steps; ++ks) {
    load_b_slice(fb, ks);
    for (int im = 0; im < eff_wt.wm_tiles; ++im) {
      const std::size_t abase = static_cast<std::size_t>((im * p_k_steps + ks) * 4);
      for (int in = 0; in < eff_wt.wn_tiles; ++in)
        issue_mma(static_cast<std::size_t>((im * eff_wt.wn_tiles + in) * 4),
                  packed.regs[abase], packed.regs[abase + 1], packed.regs[abase + 2], packed.regs[abase + 3],
                  fb[in][0], fb[in][1]);
    }
  }
  return acc;
}

}  // namespace tilefusion::host::detail::cuda::ptx
