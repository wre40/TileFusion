#include "ptx_emitter.hpp"

#include <string>

namespace tilefusion::host::detail::cuda::ptx {

void emit_div_rem_const(PtxEmitter& e, int val_r, std::size_t c, int& out_q, int& out_r);
int emit_ptr_add(PtxEmitter& e, int base_rd, int elem_off_r, std::size_t elem_bytes);

// Direct MMA accumulator store (used when chunked SMEM epilogue is unavailable or split-k f32).
void emit_mma_direct_store(PtxEmitter& e, const gpu::WarpTiling& wt, int gmem_base_rd, int batch_r,
                           int row_base_r, int col_base_r, std::size_t global_rows, std::size_t global_cols,
                           const gpu::TileReg& val, DType dst_dtype,
                           int warp_m_base_r, int warp_n_base_r, int lane_r) {
  const std::size_t eb = PtxEmitter::elem_bytes(dst_dtype);
  const bool pack2 = (eb == 2) && (global_cols % 2 == 0);
  const std::string cvt2 = (dst_dtype == DType::bf16) ? "cvt.rn.bf16x2.f32 " : "cvt.rn.f16x2.f32 ";
  int ldiv4 = e.alloc_r(), lmod4 = e.alloc_r(), c0_lane = e.alloc_r();
  e.line("shr.u32 " + e.r(ldiv4) + ", " + e.r(lane_r) + ", 2;");
  e.line("and.b32 " + e.r(lmod4) + ", " + e.r(lane_r) + ", 3;");
  e.line("shl.b32 " + e.r(c0_lane) + ", " + e.r(lmod4) + ", 1;");

  for (int im = 0; im < wt.wm_tiles; ++im) {
    for (int in = 0; in < wt.wn_tiles; ++in) {
      const std::size_t base = static_cast<std::size_t>((im * wt.wn_tiles + in) * 4);
      int gc = e.alloc_r();
      e.line("add.u32 " + e.r(gc) + ", " + e.r(col_base_r) + ", " + e.r(warp_n_base_r) + ";");
      e.line("add.u32 " + e.r(gc) + ", " + e.r(gc) + ", " + e.r(c0_lane) + ";");
      if (in > 0) e.line("add.u32 " + e.r(gc) + ", " + e.r(gc) + ", " + std::to_string(in * 8) + ";");
      int p_c = e.alloc_p();
      e.line("setp.lt.u32 " + e.p(p_c) + ", " + e.r(gc) + ", " + std::to_string(global_cols) + ";");

      for (int half = 0; half < 2; ++half) {
        int gr = e.alloc_r(), p_r = e.alloc_p(), p_ok = e.alloc_p(), g_off = e.alloc_r();
        e.line("add.u32 " + e.r(gr) + ", " + e.r(row_base_r) + ", " + e.r(warp_m_base_r) + ";");
        e.line("add.u32 " + e.r(gr) + ", " + e.r(gr) + ", " + e.r(ldiv4) + ";");
        const int roff = im * 16 + half * 8;
        if (roff > 0) e.line("add.u32 " + e.r(gr) + ", " + e.r(gr) + ", " + std::to_string(roff) + ";");
        e.line("setp.lt.u32 " + e.p(p_r) + ", " + e.r(gr) + ", " + std::to_string(global_rows) + ";");
        e.line("and.pred " + e.p(p_ok) + ", " + e.p(p_r) + ", " + e.p(p_c) + ";");
        e.line("mad.lo.u32 " + e.r(g_off) + ", " + e.r(gr) + ", " + std::to_string(global_cols) + ", " + e.r(gc) + ";");
        if (batch_r >= 0) e.line("mad.lo.u32 " + e.r(g_off) + ", " + e.r(batch_r) + ", " + std::to_string(global_rows * global_cols) + ", " + e.r(g_off) + ";");
        int ptr = emit_ptr_add(e, gmem_base_rd, g_off, eb);
        const int f0 = val.regs[base + half * 2], f1 = val.regs[base + half * 2 + 1];
        if (dst_dtype == DType::f32) {
          e.line("@" + e.p(p_ok) + " st.global.v2.f32 [" + e.rd(ptr) + "], {" + e.f(f0) + ", " + e.f(f1) + "};");
        } else if (pack2) {
          int pk = e.alloc_r();
          e.line(cvt2 + e.r(pk) + ", " + e.f(f1) + ", " + e.f(f0) + ";");
          e.line("@" + e.p(p_ok) + " st.global.b32 [" + e.rd(ptr) + "], " + e.r(pk) + ";");
        } else {
          int b0 = e.alloc_r();
          e.line(std::string(dst_dtype == DType::bf16 ? "cvt.rn.bf16.f32 " : "cvt.rn.f16.f32 ") + e.r(b0) + ", " + e.f(f0) + ";");
          e.line("@" + e.p(p_ok) + " st.global.u16 [" + e.rd(ptr) + "], " + e.r(b0) + ";");
        }
      }
    }
  }
}

// Row-chunked 128-bit coalesced epilogue via released SMEM ring-buffer (STG.E.128, zero extra SMEM).
void emit_mma_chunked_smem_store(PtxEmitter& e, const gpu::LowerPlan& plan, int smem_base_r,
                                 int gmem_base_rd, int batch_r, int row_base_r, int col_base_r,
                                 std::size_t global_rows, std::size_t global_cols,
                                 const gpu::TileReg& val, DType dst_dtype,
                                 int warp_m_base_r, int warp_n_base_r, int lane_r, int tid_r) {
  const std::size_t eb = PtxEmitter::elem_bytes(dst_dtype);
  const std::size_t epc = plan.vec_bytes / eb;  // 8 for f16/bf16, 4 for f32
  if (global_cols % epc != 0 || plan.bn % epc != 0) {
    emit_mma_direct_store(e, plan.wt, gmem_base_rd, batch_r, row_base_r, col_base_r, global_rows,
                          global_cols, val, dst_dtype, warp_m_base_r, warp_n_base_r, lane_r);
    return;
  }
  const int num_threads = plan.num_warps * plan.warp_size;
  const std::size_t chunk_rows = plan.epilogue_chunk_rows;
  const std::size_t row_bytes = plan.bn * eb;
  const std::size_t cpr = plan.bn / epc;
  const std::size_t total_chunks = chunk_rows * cpr;
  const std::size_t iters = (total_chunks + num_threads - 1) / num_threads;
  const std::string cvt2 = (dst_dtype == DType::bf16) ? "cvt.rn.bf16x2.f32 " : "cvt.rn.f16x2.f32 ";

  int ep_base = e.alloc_r();
  e.line("add.u32 " + e.r(ep_base) + ", " + e.r(smem_base_r) + ", " + std::to_string(plan.scratch_smem_offset) + ";");
  int ldiv4 = e.alloc_r(), lmod4 = e.alloc_r(), c0_lane = e.alloc_r();
  e.line("shr.u32 " + e.r(ldiv4) + ", " + e.r(lane_r) + ", 2;");
  e.line("and.b32 " + e.r(lmod4) + ", " + e.r(lane_r) + ", 3;");
  e.line("shl.b32 " + e.r(c0_lane) + ", " + e.r(lmod4) + ", 1;");

  for (int wm_grp = 0; wm_grp < plan.wt.warps_m; ++wm_grp) {
    for (int im = 0; im < plan.wt.wm_tiles; ++im) {
      const std::size_t chunk_row_off = static_cast<std::size_t>(wm_grp * plan.wt.warp_m + im * 16);
      e.bar_sync();
      int p_my_grp = e.alloc_p();
      e.line("setp.eq.u32 " + e.p(p_my_grp) + ", " + e.r(warp_m_base_r) + ", " + std::to_string(wm_grp * plan.wt.warp_m) + ";");
      int lbl_after_sts = e.alloc_label();
      e.br_if(p_my_grp, lbl_after_sts, true);
      for (int in = 0; in < plan.wt.wn_tiles; ++in) {
        const std::size_t base = static_cast<std::size_t>((im * plan.wt.wn_tiles + in) * 4);
        int lc = e.alloc_r();
        e.line("add.u32 " + e.r(lc) + ", " + e.r(warp_n_base_r) + ", " + e.r(c0_lane) + ";");
        if (in > 0) e.line("add.u32 " + e.r(lc) + ", " + e.r(lc) + ", " + std::to_string(in * 8) + ";");
        for (int half = 0; half < 2; ++half) {
          int lr = ldiv4;
          if (half == 1) { lr = e.alloc_r(); e.line("add.u32 " + e.r(lr) + ", " + e.r(ldiv4) + ", 8;"); }
          int soff = e.alloc_r(), sptr = e.alloc_r(), cbytes = e.alloc_r();
          e.line("mul.lo.u32 " + e.r(cbytes) + ", " + e.r(lc) + ", " + std::to_string(eb) + ";");
          e.line("mad.lo.u32 " + e.r(soff) + ", " + e.r(lr) + ", " + std::to_string(row_bytes) + ", " + e.r(cbytes) + ";");
          e.line("add.u32 " + e.r(sptr) + ", " + e.r(ep_base) + ", " + e.r(soff) + ";");
          const int f0 = val.regs[base + half * 2], f1 = val.regs[base + half * 2 + 1];
          if (dst_dtype == DType::f32) {
            e.line("st.shared.v2.f32 [" + e.r(sptr) + "], {" + e.f(f0) + ", " + e.f(f1) + "};");
          } else {
            int pk = e.alloc_r();
            e.line(cvt2 + e.r(pk) + ", " + e.f(f1) + ", " + e.f(f0) + ";");
            e.line("st.shared.b32 [" + e.r(sptr) + "], " + e.r(pk) + ";");
          }
        }
      }
      e.label(lbl_after_sts);
      e.bar_sync();

      for (std::size_t it = 0; it < iters; ++it) {
        int idx = e.alloc_r();
        if (it == 0) e.line("mov.u32 " + e.r(idx) + ", " + e.r(tid_r) + ";");
        else e.line("add.u32 " + e.r(idx) + ", " + e.r(tid_r) + ", " + std::to_string(it * num_threads) + ";");
        int lbl_skip = e.alloc_label();
        if (total_chunks % num_threads != 0 && it + 1 == iters) {
          int p_a = e.alloc_p();
          e.line("setp.lt.u32 " + e.p(p_a) + ", " + e.r(idx) + ", " + std::to_string(total_chunks) + ";");
          e.br_if(p_a, lbl_skip, true);
        }
        int lr = -1, lc_chk = -1;
        emit_div_rem_const(e, idx, cpr, lr, lc_chk);
        int soff = e.alloc_r(), sptr = e.alloc_r(), cbytes = e.alloc_r();
        e.line("shl.b32 " + e.r(cbytes) + ", " + e.r(lc_chk) + ", 4;");
        e.line("mad.lo.u32 " + e.r(soff) + ", " + e.r(lr) + ", " + std::to_string(row_bytes) + ", " + e.r(cbytes) + ";");
        e.line("add.u32 " + e.r(sptr) + ", " + e.r(ep_base) + ", " + e.r(soff) + ";");
        int v0 = e.alloc_r(), v1 = e.alloc_r(), v2 = e.alloc_r(), v3 = e.alloc_r();
        e.line("ld.shared.v4.b32 {" + e.r(v0) + ", " + e.r(v1) + ", " + e.r(v2) + ", " + e.r(v3) + "}, [" + e.r(sptr) + "];");

        int gr = e.alloc_r(), gc = e.alloc_r(), p_r = e.alloc_p(), p_c = e.alloc_p(), p_ok = e.alloc_p(), g_off = e.alloc_r();
        e.line("add.u32 " + e.r(gr) + ", " + e.r(row_base_r) + ", " + e.r(lr) + ";");
        if (chunk_row_off > 0) e.line("add.u32 " + e.r(gr) + ", " + e.r(gr) + ", " + std::to_string(chunk_row_off) + ";");
        e.line("mad.lo.u32 " + e.r(gc) + ", " + e.r(lc_chk) + ", " + std::to_string(epc) + ", " + e.r(col_base_r) + ";");
        e.line("setp.lt.u32 " + e.p(p_r) + ", " + e.r(gr) + ", " + std::to_string(global_rows) + ";");
        e.line("setp.lt.u32 " + e.p(p_c) + ", " + e.r(gc) + ", " + std::to_string(global_cols) + ";");
        e.line("and.pred " + e.p(p_ok) + ", " + e.p(p_r) + ", " + e.p(p_c) + ";");
        e.line("mad.lo.u32 " + e.r(g_off) + ", " + e.r(gr) + ", " + std::to_string(global_cols) + ", " + e.r(gc) + ";");
        if (batch_r >= 0) e.line("mad.lo.u32 " + e.r(g_off) + ", " + e.r(batch_r) + ", " + std::to_string(global_rows * global_cols) + ", " + e.r(g_off) + ";");
        int gptr = emit_ptr_add(e, gmem_base_rd, g_off, eb);
        e.line("@" + e.p(p_ok) + " st.global.v4.b32 [" + e.rd(gptr) + "], {" + e.r(v0) + ", " + e.r(v1) + ", " + e.r(v2) + ", " + e.r(v3) + "};");
        if (total_chunks % num_threads != 0 && it + 1 == iters) e.label(lbl_skip);
      }
    }
  }
}

}  // namespace tilefusion::host::detail::cuda::ptx
