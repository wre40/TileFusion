#include "ptx_emitter.hpp"

#include <algorithm>
#include <bit>
#include <string>

namespace tilefusion::host::detail::cuda::ptx {

void emit_div_rem_const(PtxEmitter& e, int val_r, std::size_t c, int& out_q, int& out_r);
int emit_view_elem_offset(PtxEmitter& e, const pce::StridedView& v, int batch_r, int row_r, int col_r,
                          std::size_t virt_rows, std::size_t virt_cols);
int emit_ptr_add(PtxEmitter& e, int base_rd, int elem_off_r, std::size_t elem_bytes);

int emit_swizzled_smem_off(PtxEmitter& e, const gpu::SwizzleLayout& smem, int row_r, int col_chunk_r) {
  const int mask = static_cast<int>(smem.swizzle_mask());
  int swiz = col_chunk_r;
  if (mask > 0) {
    int rb = e.alloc_r(); swiz = e.alloc_r();
    e.line("and.b32 " + e.r(rb) + ", " + e.r(row_r) + ", " + std::to_string(mask) + ";");
    e.line("xor.b32 " + e.r(swiz) + ", " + e.r(col_chunk_r) + ", " + e.r(rb) + ";");
  }
  int cb = e.alloc_r(), off = e.alloc_r();
  e.line("shl.b32 " + e.r(cb) + ", " + e.r(swiz) + ", 4;");
  e.line("mad.lo.u32 " + e.r(off) + ", " + e.r(row_r) + ", " + std::to_string(smem.row_bytes()) + ", " + e.r(cb) + ";");
  return off;
}

static const pce::StridedView* get_strided_view(const pce::Slice& sl) {
  return sl.viewed ? std::get_if<pce::StridedView>(&sl.view) : nullptr;
}

static bool has_unit_inner_col_stride(const pce::Slice& sl, std::size_t epc) {
  const auto* sv = get_strided_view(sl);
  if (!sv || sv->contiguous_plane) return true;
  if (sv->coupled_rc || sv->n_col == 0) return false;
  const auto& in = sv->col_modes().back();
  return in.stride == 1 && (static_cast<std::size_t>(in.size) % epc == 0);
}

static int emit_slice_off(PtxEmitter& e, const pce::Slice& sl, int batch_r, int gr, int gc,
                          std::size_t rows, std::size_t cols) {
  if (const auto* sv = get_strided_view(sl))
    return emit_view_elem_offset(e, *sv, batch_r, gr, gc, rows, cols);
  int off = e.alloc_r();
  e.line("mad.lo.u32 " + e.r(off) + ", " + e.r(gr) + ", " + std::to_string(cols) + ", " + e.r(gc) + ";");
  if (batch_r >= 0)
    e.line("mad.lo.u32 " + e.r(off) + ", " + e.r(batch_r) + ", " + std::to_string(rows * cols) + ", " + e.r(off) + ";");
  return off;
}

// Emit 16B cp.async.cg (or StridedView gather) from global Slice into swizzled SMEM stage.
void emit_cp_async_slice(PtxEmitter& e, const gpu::SwizzleLayout& smem, int smem_stage_r,
                         int gmem_base_rd, const pce::Slice& sl, int batch_r, int row_base_r, int col_base_r,
                         std::size_t global_rows, std::size_t global_cols, int tid_r, int num_threads) {
  const std::size_t cpr = std::max<std::size_t>(1, smem.chunks_per_row());
  const std::size_t total = smem.rows * cpr, epc = smem.vec_bytes / smem.elem_bytes;
  const std::size_t iters = (total + num_threads - 1) / num_threads;
  const bool fast_16b = has_unit_inner_col_stride(sl, epc);
  const auto* sv = get_strided_view(sl);

  for (std::size_t it = 0; it < iters; ++it) {
    int idx = e.alloc_r();
    if (it == 0) e.line("mov.u32 " + e.r(idx) + ", " + e.r(tid_r) + ";");
    else e.line("add.u32 " + e.r(idx) + ", " + e.r(tid_r) + ", " + std::to_string(it * num_threads) + ";");

    int lbl_skip = e.alloc_label();
    if (total % num_threads != 0 && it + 1 == iters) {
      int p_act = e.alloc_p();
      e.line("setp.lt.u32 " + e.p(p_act) + ", " + e.r(idx) + ", " + std::to_string(total) + ";");
      e.br_if(p_act, lbl_skip, true);
    }

    int lr = -1, lc_chk = -1;
    emit_div_rem_const(e, idx, cpr, lr, lc_chk);
    int soff = emit_swizzled_smem_off(e, smem, lr, lc_chk);
    int smem_dst = e.alloc_r();
    e.line("add.u32 " + e.r(smem_dst) + ", " + e.r(smem_stage_r) + ", " + e.r(soff) + ";");

    int gr = e.alloc_r(), gc = e.alloc_r(), p_r = e.alloc_p(), p_c = e.alloc_p(), p_ok = e.alloc_p();
    e.line("add.u32 " + e.r(gr) + ", " + e.r(row_base_r) + ", " + e.r(lr) + ";");
    e.line("mad.lo.u32 " + e.r(gc) + ", " + e.r(lc_chk) + ", " + std::to_string(epc) + ", " + e.r(col_base_r) + ";");
    e.line("setp.lt.u32 " + e.p(p_r) + ", " + e.r(gr) + ", " + std::to_string(global_rows) + ";");
    e.line("setp.lt.u32 " + e.p(p_c) + ", " + e.r(gc) + ", " + std::to_string(global_cols) + ";");
    e.line("and.pred " + e.p(p_ok) + ", " + e.p(p_r) + ", " + e.p(p_c) + ";");

    if (fast_16b) {
      int src_sz = e.alloc_r();
      e.line("selp.u32 " + e.r(src_sz) + ", 16, 0, " + e.p(p_ok) + ";");
      int g_ptr = emit_ptr_add(e, gmem_base_rd, emit_slice_off(e, sl, batch_r, gr, gc, global_rows, global_cols), smem.elem_bytes);
      e.cp_async_cg_16b(smem_dst, g_ptr, src_sz);
    } else {
      int words[4] = {e.alloc_r(), e.alloc_r(), e.alloc_r(), e.alloc_r()};
      for (int w = 0; w < 4; ++w) e.mov_u32(words[w], 0);
      for (std::size_t k = 0; k < epc; ++k) {
        int gck = (k == 0) ? gc : e.alloc_r();
        if (k > 0) e.line("add.u32 " + e.r(gck) + ", " + e.r(gc) + ", " + std::to_string(k) + ";");
        int g_off = sv ? emit_view_elem_offset(e, *sv, batch_r, gr, gck, global_rows, global_cols)
                       : emit_slice_off(e, sl, batch_r, gr, gck, global_rows, global_cols);
        int g_ptr = emit_ptr_add(e, gmem_base_rd, g_off, smem.elem_bytes);
        if (smem.elem_bytes == 4) {
          e.line("@" + e.p(p_ok) + " ld.global.b32 " + e.r(words[k]) + ", [" + e.rd(g_ptr) + "];");
        } else {
          int v16 = e.alloc_r(), wi = static_cast<int>(k / 2);
          e.mov_u32(v16, 0);
          e.line("@" + e.p(p_ok) + " ld.global.u16 " + e.r(v16) + ", [" + e.rd(g_ptr) + "];");
          if (k & 1) { int sh = e.alloc_r(); e.line("shl.b32 " + e.r(sh) + ", " + e.r(v16) + ", 16;"); v16 = sh; }
          e.line("or.b32 " + e.r(words[wi]) + ", " + e.r(words[wi]) + ", " + e.r(v16) + ";");
        }
      }
      e.line("st.shared.v4.b32 [" + e.r(smem_dst) + "], {" + e.r(words[0]) + ", " + e.r(words[1]) + ", " + e.r(words[2]) + ", " + e.r(words[3]) + "};");
    }
    if (total % num_threads != 0 && it + 1 == iters) e.label(lbl_skip);
  }
}

// Full 128-bit coalesced load (v4.f32 = 4xf32, v4.b32 = 8xf16/bf16) into LinearVecLayout registers.
gpu::TileReg emit_linear_vec_load(PtxEmitter& e, int gmem_base_rd, const pce::Slice& sl, int batch_r,
                                  int row_base_r, int col_base_r, std::size_t global_rows, std::size_t global_cols,
                                  int tid_r, int num_threads, std::size_t vec_bytes) {
  const auto& tile = sl.type;
  const std::size_t eb = PtxEmitter::elem_bytes(tile.dtype);
  const auto* sv = get_strided_view(sl);
  const bool contig = (!sv || sv->contiguous_plane);
  const std::size_t max_w = vec_bytes / eb;  // 8 for f16/bf16, 4 for f32
  std::size_t vec_w = 1;
  if (contig && tile.shape[1] % max_w == 0 && (tile.shape[0] * tile.shape[1]) / max_w >= static_cast<std::size_t>(num_threads))
    vec_w = max_w;
  else if (contig && tile.shape[1] % 4 == 0)
    vec_w = 4;

  const std::size_t vpt = std::max<std::size_t>(1, ((tile.shape[0] * tile.shape[1]) / vec_w + num_threads - 1) / num_threads);
  gpu::TileReg out{gpu::RegLayoutKind::linear_vec, tile};

  for (std::size_t v = 0; v < vpt; ++v) {
    int idx = e.alloc_r(), elem = e.alloc_r();
    if (v == 0) e.line("mov.u32 " + e.r(idx) + ", " + e.r(tid_r) + ";");
    else e.line("add.u32 " + e.r(idx) + ", " + e.r(tid_r) + ", " + std::to_string(v * num_threads) + ";");
    e.line("mul.lo.u32 " + e.r(elem) + ", " + e.r(idx) + ", " + std::to_string(vec_w) + ";");
    int lr = -1, lc = -1;
    emit_div_rem_const(e, elem, tile.shape[1], lr, lc);
    int gr = e.alloc_r(), gc = e.alloc_r(), p_r = e.alloc_p(), p_c = e.alloc_p(), p_ok = e.alloc_p();
    e.line("add.u32 " + e.r(gr) + ", " + e.r(row_base_r) + ", " + e.r(lr) + ";");
    e.line("add.u32 " + e.r(gc) + ", " + e.r(col_base_r) + ", " + e.r(lc) + ";");
    e.line("setp.lt.u32 " + e.p(p_r) + ", " + e.r(gr) + ", " + std::to_string(global_rows) + ";");
    e.line("setp.lt.u32 " + e.p(p_c) + ", " + e.r(gc) + ", " + std::to_string(global_cols) + ";");
    e.line("and.pred " + e.p(p_ok) + ", " + e.p(p_r) + ", " + e.p(p_c) + ";");
    int ptr = emit_ptr_add(e, gmem_base_rd, emit_slice_off(e, sl, batch_r, gr, gc, global_rows, global_cols), eb);

    if (vec_w == 4 && tile.dtype == DType::f32) {
      int f0 = e.alloc_f(), f1 = e.alloc_f(), f2 = e.alloc_f(), f3 = e.alloc_f();
      e.mov_f32(f0, sl.pad); e.mov_f32(f1, sl.pad); e.mov_f32(f2, sl.pad); e.mov_f32(f3, sl.pad);
      e.line("@" + e.p(p_ok) + " ld.global.v4.f32 {" + e.f(f0) + ", " + e.f(f1) + ", " + e.f(f2) + ", " + e.f(f3) + "}, [" + e.rd(ptr) + "];");
      out.regs.insert(out.regs.end(), {f0, f1, f2, f3});
    } else if (vec_w == 8 && eb == 2) {
      int b[4] = {e.alloc_r(), e.alloc_r(), e.alloc_r(), e.alloc_r()};
      for (int q : b) e.mov_u32(q, 0);
      e.line("@" + e.p(p_ok) + " ld.global.v4.b32 {" + e.r(b[0]) + ", " + e.r(b[1]) + ", " + e.r(b[2]) + ", " + e.r(b[3]) + "}, [" + e.rd(ptr) + "];");
      for (int q : b) {
        int lo = e.alloc_r(), hi = e.alloc_r(), fl = e.alloc_f(), fh = e.alloc_f();
        e.line("and.b32 " + e.r(lo) + ", " + e.r(q) + ", 0xffff;");
        e.line("shr.u32 " + e.r(hi) + ", " + e.r(q) + ", 16;");
        e.line("cvt.f32." + std::string(PtxEmitter::ptx_ty(tile.dtype)) + " " + e.f(fl) + ", " + e.r(lo) + ";");
        e.line("cvt.f32." + std::string(PtxEmitter::ptx_ty(tile.dtype)) + " " + e.f(fh) + ", " + e.r(hi) + ";");
        out.regs.insert(out.regs.end(), {fl, fh});
      }
    } else if (vec_w == 4 && eb == 2) {
      int b0 = e.alloc_r(), b1 = e.alloc_r(); e.mov_u32(b0, 0); e.mov_u32(b1, 0);
      e.line("@" + e.p(p_ok) + " ld.global.v2.b32 {" + e.r(b0) + ", " + e.r(b1) + "}, [" + e.rd(ptr) + "];");
      for (int q : {b0, b1}) {
        int lo = e.alloc_r(), hi = e.alloc_r(), fl = e.alloc_f(), fh = e.alloc_f();
        e.line("and.b32 " + e.r(lo) + ", " + e.r(q) + ", 0xffff;");
        e.line("shr.u32 " + e.r(hi) + ", " + e.r(q) + ", 16;");
        e.line("cvt.f32." + std::string(PtxEmitter::ptx_ty(tile.dtype)) + " " + e.f(fl) + ", " + e.r(lo) + ";");
        e.line("cvt.f32." + std::string(PtxEmitter::ptx_ty(tile.dtype)) + " " + e.f(fh) + ", " + e.r(hi) + ";");
        out.regs.insert(out.regs.end(), {fl, fh});
      }
    } else {
      int fv = e.alloc_f(); e.mov_f32(fv, sl.pad);
      if (tile.dtype == DType::f32) e.line("@" + e.p(p_ok) + " ld.global.f32 " + e.f(fv) + ", [" + e.rd(ptr) + "];");
      else {
        int v16 = e.alloc_r(); e.mov_u32(v16, 0);
        e.line("@" + e.p(p_ok) + " ld.global.u16 " + e.r(v16) + ", [" + e.rd(ptr) + "];");
        e.line("cvt.f32." + std::string(PtxEmitter::ptx_ty(tile.dtype)) + " " + e.f(fv) + ", " + e.r(v16) + ";");
      }
      out.regs.push_back(fv);
    }
  }
  return out;
}

// Full 128-bit coalesced store (v4.f32 = 4xf32, v4.b32 = 8xf16/bf16).
void emit_linear_vec_store(PtxEmitter& e, int gmem_base_rd, int batch_r, int row_base_r, int col_base_r,
                           std::size_t global_rows, std::size_t global_cols, const gpu::TileReg& val,
                           DType dst_dtype, int tid_r, int num_threads, std::size_t vec_bytes) {
  const std::size_t eb = PtxEmitter::elem_bytes(dst_dtype);
  const std::size_t max_w = vec_bytes / eb;
  std::size_t vec_w = 1;
  if (val.type.shape[1] % max_w == 0 && val.regs.size() % max_w == 0) vec_w = max_w;
  else if (val.type.shape[1] % 4 == 0 && val.regs.size() % 4 == 0) vec_w = 4;

  const std::size_t vpt = val.regs.size() / vec_w;
  std::string cvt2 = (dst_dtype == DType::bf16) ? "cvt.rn.bf16x2.f32 " : "cvt.rn.f16x2.f32 ";
  for (std::size_t v = 0; v < vpt; ++v) {
    int idx = e.alloc_r(), elem = e.alloc_r();
    if (v == 0) e.line("mov.u32 " + e.r(idx) + ", " + e.r(tid_r) + ";");
    else e.line("add.u32 " + e.r(idx) + ", " + e.r(tid_r) + ", " + std::to_string(v * num_threads) + ";");
    e.line("mul.lo.u32 " + e.r(elem) + ", " + e.r(idx) + ", " + std::to_string(vec_w) + ";");
    int lr = -1, lc = -1;
    emit_div_rem_const(e, elem, val.type.shape[1], lr, lc);
    int gr = e.alloc_r(), gc = e.alloc_r(), p_r = e.alloc_p(), p_c = e.alloc_p(), p_ok = e.alloc_p(), g_off = e.alloc_r();
    e.line("add.u32 " + e.r(gr) + ", " + e.r(row_base_r) + ", " + e.r(lr) + ";");
    e.line("add.u32 " + e.r(gc) + ", " + e.r(col_base_r) + ", " + e.r(lc) + ";");
    e.line("setp.lt.u32 " + e.p(p_r) + ", " + e.r(gr) + ", " + std::to_string(global_rows) + ";");
    e.line("setp.lt.u32 " + e.p(p_c) + ", " + e.r(gc) + ", " + std::to_string(global_cols) + ";");
    e.line("and.pred " + e.p(p_ok) + ", " + e.p(p_r) + ", " + e.p(p_c) + ";");
    e.line("mad.lo.u32 " + e.r(g_off) + ", " + e.r(gr) + ", " + std::to_string(global_cols) + ", " + e.r(gc) + ";");
    if (batch_r >= 0) e.line("mad.lo.u32 " + e.r(g_off) + ", " + e.r(batch_r) + ", " + std::to_string(global_rows * global_cols) + ", " + e.r(g_off) + ";");
    int ptr = emit_ptr_add(e, gmem_base_rd, g_off, eb);

    if (vec_w == 4 && dst_dtype == DType::f32) {
      e.line("@" + e.p(p_ok) + " st.global.v4.f32 [" + e.rd(ptr) + "], {" + e.f(val.regs[v * 4]) + ", " +
             e.f(val.regs[v * 4 + 1]) + ", " + e.f(val.regs[v * 4 + 2]) + ", " + e.f(val.regs[v * 4 + 3]) + "};");
    } else if (vec_w == 8 && eb == 2) {
      int b[4];
      for (int q = 0; q < 4; ++q) { b[q] = e.alloc_r(); e.line(cvt2 + e.r(b[q]) + ", " + e.f(val.regs[v * 8 + q * 2 + 1]) + ", " + e.f(val.regs[v * 8 + q * 2]) + ";"); }
      e.line("@" + e.p(p_ok) + " st.global.v4.b32 [" + e.rd(ptr) + "], {" + e.r(b[0]) + ", " + e.r(b[1]) + ", " + e.r(b[2]) + ", " + e.r(b[3]) + "};");
    } else if (vec_w == 4 && eb == 2) {
      int b0 = e.alloc_r(), b1 = e.alloc_r();
      e.line(cvt2 + e.r(b0) + ", " + e.f(val.regs[v * 4 + 1]) + ", " + e.f(val.regs[v * 4]) + ";");
      e.line(cvt2 + e.r(b1) + ", " + e.f(val.regs[v * 4 + 3]) + ", " + e.f(val.regs[v * 4 + 2]) + ";");
      e.line("@" + e.p(p_ok) + " st.global.v2.b32 [" + e.rd(ptr) + "], {" + e.r(b0) + ", " + e.r(b1) + "};");
    } else if (dst_dtype == DType::f32) {
      e.line("@" + e.p(p_ok) + " st.global.f32 [" + e.rd(ptr) + "], " + e.f(val.regs[v]) + ";");
    } else {
      int b0 = e.alloc_r();
      e.line(std::string(dst_dtype == DType::bf16 ? "cvt.rn.bf16.f32 " : "cvt.rn.f16.f32 ") + e.r(b0) + ", " + e.f(val.regs[v]) + ";");
      e.line("@" + e.p(p_ok) + " st.global.u16 [" + e.rd(ptr) + "], " + e.r(b0) + ";");
    }
  }
}

}  // namespace tilefusion::host::detail::cuda::ptx
