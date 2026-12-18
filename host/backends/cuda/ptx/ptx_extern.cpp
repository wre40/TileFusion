#include "ptx_emitter.hpp"

#ifndef TILEFUSION_PTX_STANDALONE
#include <algorithm>
#include <stdexcept>
#include <string>

namespace tilefusion::host::detail::cuda::ptx {

int emit_ptr_add(PtxEmitter& e, int base_rd, int elem_off_r, std::size_t elem_bytes);

namespace {

int pick_warps(const common::HardwareProfile& hw, int desired) {
  return std::clamp(desired, 1, static_cast<int>(std::max<std::uint32_t>(1, hw.max_warps_per_block)));
}

PtxKernel emit_argmax_rows_ptx(std::size_t m, std::size_t k, const common::HardwareProfile& hw) {
  const int warp_sz = static_cast<int>(std::max<std::uint32_t>(1, hw.simd_vl));
  const int warps = pick_warps(hw, 4), threads = warps * warp_sz;
  const int smem_bytes = warps * 8;  // f32 max + s32 idx per warp
  PtxEmitter e;
  e.emit_header("tf_argmax_rows", *hw.cuda, threads, 0, 2, smem_bytes);
  int p_in = e.load_param_u64(0), p_out = e.load_param_u64(1);
  int row = e.mov_sreg("ctaid.x"), tid = e.mov_sreg("tid.x"), smem = e.smem_base_u32();
  int best_v = e.alloc_f(), best_i = e.alloc_r(), c = e.alloc_r();
  e.mov_f32(best_v, -3.402823466e+38f);
  e.mov_u32(best_i, 0x7fffffffu);
  e.line("mov.u32 " + e.r(c) + ", " + e.r(tid) + ";");

  int lbl_loop = e.alloc_label(), lbl_done = e.alloc_label();
  e.label(lbl_loop);
  int p_in_c = e.alloc_p();
  e.line("setp.lt.u32 " + e.p(p_in_c) + ", " + e.r(c) + ", " + std::to_string(k) + ";");
  e.br_if(p_in_c, lbl_done, true);
  int off = e.alloc_r(), v = e.alloc_f(), p_gt = e.alloc_p(), p_eq = e.alloc_p(), p_lt = e.alloc_p(), p_tie = e.alloc_p(), p_take = e.alloc_p();
  e.line("mad.lo.u32 " + e.r(off) + ", " + e.r(row) + ", " + std::to_string(k) + ", " + e.r(c) + ";");
  e.line("ld.global.f32 " + e.f(v) + ", [" + e.rd(emit_ptr_add(e, p_in, off, 4)) + "];");
  e.line("setp.gt.f32 " + e.p(p_gt) + ", " + e.f(v) + ", " + e.f(best_v) + ";");
  e.line("setp.eq.f32 " + e.p(p_eq) + ", " + e.f(v) + ", " + e.f(best_v) + ";");
  e.line("setp.lt.s32 " + e.p(p_lt) + ", " + e.r(c) + ", " + e.r(best_i) + ";");
  e.line("and.pred " + e.p(p_tie) + ", " + e.p(p_eq) + ", " + e.p(p_lt) + ";");
  e.line("or.pred " + e.p(p_take) + ", " + e.p(p_gt) + ", " + e.p(p_tie) + ";");
  e.line("selp.f32 " + e.f(best_v) + ", " + e.f(v) + ", " + e.f(best_v) + ", " + e.p(p_take) + ";");
  e.line("selp.s32 " + e.r(best_i) + ", " + e.r(c) + ", " + e.r(best_i) + ", " + e.p(p_take) + ";");
  e.line("add.u32 " + e.r(c) + ", " + e.r(c) + ", " + std::to_string(threads) + ";");
  e.br(lbl_loop);
  e.label(lbl_done);

  for (int sh = warp_sz / 2; sh >= 1; sh /= 2) {
    int pv = e.alloc_f(), pi = e.alloc_r(), pg = e.alloc_p(), pe = e.alloc_p(), pl = e.alloc_p(), pt = e.alloc_p(), pk = e.alloc_p();
    e.line("shfl.sync.bfly.b32 " + e.f(pv) + ", " + e.f(best_v) + ", " + std::to_string(sh) + ", 0x1f, 0xffffffff;");
    e.line("shfl.sync.bfly.b32 " + e.r(pi) + ", " + e.r(best_i) + ", " + std::to_string(sh) + ", 0x1f, 0xffffffff;");
    e.line("setp.gt.f32 " + e.p(pg) + ", " + e.f(pv) + ", " + e.f(best_v) + ";");
    e.line("setp.eq.f32 " + e.p(pe) + ", " + e.f(pv) + ", " + e.f(best_v) + ";");
    e.line("setp.lt.s32 " + e.p(pl) + ", " + e.r(pi) + ", " + e.r(best_i) + ";");
    e.line("and.pred " + e.p(pt) + ", " + e.p(pe) + ", " + e.p(pl) + ";");
    e.line("or.pred " + e.p(pk) + ", " + e.p(pg) + ", " + e.p(pt) + ";");
    e.line("selp.f32 " + e.f(best_v) + ", " + e.f(pv) + ", " + e.f(best_v) + ", " + e.p(pk) + ";");
    e.line("selp.s32 " + e.r(best_i) + ", " + e.r(pi) + ", " + e.r(best_i) + ", " + e.p(pk) + ";");
  }
  int lane = e.alloc_r(), wid = e.alloc_r(), p_l0 = e.alloc_p(), woff = e.alloc_r(), wptr = e.alloc_r();
  e.line("and.b32 " + e.r(lane) + ", " + e.r(tid) + ", " + std::to_string(warp_sz - 1) + ";");
  e.line("shr.u32 " + e.r(wid) + ", " + e.r(tid) + ", 5;");
  e.line("setp.eq.u32 " + e.p(p_l0) + ", " + e.r(lane) + ", 0;");
  e.line("shl.b32 " + e.r(woff) + ", " + e.r(wid) + ", 3;");
  e.line("add.u32 " + e.r(wptr) + ", " + e.r(smem) + ", " + e.r(woff) + ";");
  e.line("@" + e.p(p_l0) + " st.shared.f32 [" + e.r(wptr) + "], " + e.f(best_v) + ";");
  e.line("@" + e.p(p_l0) + " st.shared.s32 [" + e.r(wptr) + "+4], " + e.r(best_i) + ";");
  e.bar_sync();

  int p_t0 = e.alloc_p(), lbl_exit = e.alloc_label();
  e.line("setp.eq.u32 " + e.p(p_t0) + ", " + e.r(tid) + ", 0;");
  e.br_if(p_t0, lbl_exit, true);
  for (int w = 1; w < warps; ++w) {
    int pv = e.alloc_f(), pi = e.alloc_r(), pg = e.alloc_p(), pe = e.alloc_p(), pl = e.alloc_p(), pt = e.alloc_p(), pk = e.alloc_p();
    e.line("ld.shared.f32 " + e.f(pv) + ", [" + e.r(smem) + "+" + std::to_string(w * 8) + "];");
    e.line("ld.shared.s32 " + e.r(pi) + ", [" + e.r(smem) + "+" + std::to_string(w * 8 + 4) + "];");
    e.line("setp.gt.f32 " + e.p(pg) + ", " + e.f(pv) + ", " + e.f(best_v) + ";");
    e.line("setp.eq.f32 " + e.p(pe) + ", " + e.f(pv) + ", " + e.f(best_v) + ";");
    e.line("setp.lt.s32 " + e.p(pl) + ", " + e.r(pi) + ", " + e.r(best_i) + ";");
    e.line("and.pred " + e.p(pt) + ", " + e.p(pe) + ", " + e.p(pl) + ";");
    e.line("or.pred " + e.p(pk) + ", " + e.p(pg) + ", " + e.p(pt) + ";");
    e.line("selp.f32 " + e.f(best_v) + ", " + e.f(pv) + ", " + e.f(best_v) + ", " + e.p(pk) + ";");
    e.line("selp.s32 " + e.r(best_i) + ", " + e.r(pi) + ", " + e.r(best_i) + ", " + e.p(pk) + ";");
  }
  e.line("st.global.s32 [" + e.rd(emit_ptr_add(e, p_out, row, 4)) + "], " + e.r(best_i) + ";");
  e.label(lbl_exit);
  return {"tf_argmax_rows", e.finalize(), {static_cast<unsigned>(m), 1u, 1u}, warps, smem_bytes};
}

PtxKernel emit_row_indexed_ptx(bool scatter, std::size_t vocab, std::size_t rows, std::size_t dim,
                               const common::HardwareProfile& hw) {
  const int warp_sz = static_cast<int>(std::max<std::uint32_t>(1, hw.simd_vl));
  const int warps = pick_warps(hw, 4), threads = warps * warp_sz;
  const unsigned gy = static_cast<unsigned>((dim + threads - 1) / threads);
  PtxEmitter e;
  const std::string name = scatter ? "tf_scatter_add_rows" : "tf_gather_rows";
  e.emit_header(name, *hw.cuda, threads, 0, 3, 0);
  int p0 = e.load_param_u64(0), p1 = e.load_param_u64(1), p2 = e.load_param_u64(2);
  int r = e.mov_sreg("ctaid.x"), by = e.mov_sreg("ctaid.y"), tid = e.mov_sreg("tid.x"), c = e.alloc_r();
  e.line("mad.lo.u32 " + e.r(c) + ", " + e.r(by) + ", " + std::to_string(threads) + ", " + e.r(tid) + ";");
  int p_c = e.alloc_p(), lbl_end = e.alloc_label();
  e.line("setp.lt.u32 " + e.p(p_c) + ", " + e.r(c) + ", " + std::to_string(dim) + ";");
  e.br_if(p_c, lbl_end, true);
  int idx = e.alloc_r(), p_ge = e.alloc_p(), p_lt = e.alloc_p(), p_v = e.alloc_p();
  e.line("ld.global.s32 " + e.r(idx) + ", [" + e.rd(emit_ptr_add(e, p1, r, 4)) + "];");
  e.line("setp.ge.s32 " + e.p(p_ge) + ", " + e.r(idx) + ", 0;");
  e.line("setp.lt.s32 " + e.p(p_lt) + ", " + e.r(idx) + ", " + std::to_string(vocab) + ";");
  e.line("and.pred " + e.p(p_v) + ", " + e.p(p_ge) + ", " + e.p(p_lt) + ";");
  int roff = e.alloc_r(), ioff = e.alloc_r();
  e.line("mad.lo.u32 " + e.r(roff) + ", " + e.r(r) + ", " + std::to_string(dim) + ", " + e.r(c) + ";");
  e.line("mad.lo.s32 " + e.r(ioff) + ", " + e.r(idx) + ", " + std::to_string(dim) + ", " + e.r(c) + ";");
  if (!scatter) {
    int val = e.alloc_f(); e.mov_f32(val, 0.0f);
    e.line("@" + e.p(p_v) + " ld.global.f32 " + e.f(val) + ", [" + e.rd(emit_ptr_add(e, p0, ioff, 4)) + "];");
    e.line("st.global.f32 [" + e.rd(emit_ptr_add(e, p2, roff, 4)) + "], " + e.f(val) + ";");
  } else {
    int val = e.alloc_f(), old = e.alloc_f();
    e.line("ld.global.f32 " + e.f(val) + ", [" + e.rd(emit_ptr_add(e, p0, roff, 4)) + "];");
    e.line("@" + e.p(p_v) + " atom.global.add.f32 " + e.f(old) + ", [" + e.rd(emit_ptr_add(e, p2, ioff, 4)) + "], " + e.f(val) + ";");
  }
  e.label(lbl_end);
  return {name, e.finalize(), {static_cast<unsigned>(rows), gy, 1u}, warps, 0};
}

PtxKernel emit_gather_cols_ptx(std::size_t rows, std::size_t cols, const common::HardwareProfile& hw) {
  const int warp_sz = static_cast<int>(std::max<std::uint32_t>(1, hw.simd_vl));
  const int warps = pick_warps(hw, 2), threads = warps * warp_sz;
  const unsigned gx = static_cast<unsigned>((rows + threads - 1) / threads);
  PtxEmitter e;
  e.emit_header("tf_gather_cols", *hw.cuda, threads, 0, 3, 0);
  int p0 = e.load_param_u64(0), p1 = e.load_param_u64(1), p2 = e.load_param_u64(2);
  int r = e.alloc_r(), bx = e.mov_sreg("ctaid.x"), tid = e.mov_sreg("tid.x");
  e.line("mad.lo.u32 " + e.r(r) + ", " + e.r(bx) + ", " + std::to_string(threads) + ", " + e.r(tid) + ";");
  int p_r = e.alloc_p(), lbl_end = e.alloc_label();
  e.line("setp.lt.u32 " + e.p(p_r) + ", " + e.r(r) + ", " + std::to_string(rows) + ";");
  e.br_if(p_r, lbl_end, true);
  int idx = e.alloc_r(), p_ge = e.alloc_p(), p_lt = e.alloc_p(), p_v = e.alloc_p(), off = e.alloc_r(), val = e.alloc_f();
  e.line("ld.global.s32 " + e.r(idx) + ", [" + e.rd(emit_ptr_add(e, p1, r, 4)) + "];");
  e.line("setp.ge.s32 " + e.p(p_ge) + ", " + e.r(idx) + ", 0;");
  e.line("setp.lt.s32 " + e.p(p_lt) + ", " + e.r(idx) + ", " + std::to_string(cols) + ";");
  e.line("and.pred " + e.p(p_v) + ", " + e.p(p_ge) + ", " + e.p(p_lt) + ";");
  e.line("mad.lo.s32 " + e.r(off) + ", " + e.r(r) + ", " + std::to_string(cols) + ", " + e.r(idx) + ";");
  e.mov_f32(val, 0.0f);
  e.line("@" + e.p(p_v) + " ld.global.f32 " + e.f(val) + ", [" + e.rd(emit_ptr_add(e, p0, off, 4)) + "];");
  e.line("st.global.f32 [" + e.rd(emit_ptr_add(e, p2, r, 4)) + "], " + e.f(val) + ";");
  e.label(lbl_end);
  return {"tf_gather_cols", e.finalize(), {gx, 1u, 1u}, warps, 0};
}

PtxKernel emit_scatter_cols_ptx(std::size_t rows, std::size_t cols, const common::HardwareProfile& hw) {
  const int warp_sz = static_cast<int>(std::max<std::uint32_t>(1, hw.simd_vl));
  const int warps = pick_warps(hw, 4), threads = warps * warp_sz;
  const unsigned gy = static_cast<unsigned>((cols + threads - 1) / threads);
  PtxEmitter e;
  e.emit_header("tf_scatter_cols", *hw.cuda, threads, 0, 3, 0);
  int p0 = e.load_param_u64(0), p1 = e.load_param_u64(1), p2 = e.load_param_u64(2);
  int r = e.mov_sreg("ctaid.x"), by = e.mov_sreg("ctaid.y"), tid = e.mov_sreg("tid.x"), c = e.alloc_r();
  e.line("mad.lo.u32 " + e.r(c) + ", " + e.r(by) + ", " + std::to_string(threads) + ", " + e.r(tid) + ";");
  int p_c = e.alloc_p(), lbl_end = e.alloc_label();
  e.line("setp.lt.u32 " + e.p(p_c) + ", " + e.r(c) + ", " + std::to_string(cols) + ";");
  e.br_if(p_c, lbl_end, true);
  int sval = e.alloc_f(), idx = e.alloc_r(), p_eq = e.alloc_p(), out = e.alloc_f(), off = e.alloc_r();
  e.line("ld.global.f32 " + e.f(sval) + ", [" + e.rd(emit_ptr_add(e, p0, r, 4)) + "];");
  e.line("ld.global.s32 " + e.r(idx) + ", [" + e.rd(emit_ptr_add(e, p1, r, 4)) + "];");
  e.line("setp.eq.s32 " + e.p(p_eq) + ", " + e.r(c) + ", " + e.r(idx) + ";");
  e.line("selp.f32 " + e.f(out) + ", " + e.f(sval) + ", " + PtxEmitter::f32_hex(0.0f) + ", " + e.p(p_eq) + ";");
  e.line("mad.lo.u32 " + e.r(off) + ", " + e.r(r) + ", " + std::to_string(cols) + ", " + e.r(c) + ";");
  e.line("st.global.f32 [" + e.rd(emit_ptr_add(e, p2, off, 4)) + "], " + e.f(out) + ";");
  e.label(lbl_end);
  return {"tf_scatter_cols", e.finalize(), {static_cast<unsigned>(rows), gy, 1u}, warps, 0};
}

}  // namespace

PtxKernel lower_external_ptx(const ExternalOp& op, const common::HardwareProfile& hw) {
  if (!hw.cuda) throw std::runtime_error("lower_external_ptx: HardwareProfile missing CudaInfo");
  if (op.op != Op::argmax_rows && op.dtype != DType::f32)
    throw std::invalid_argument("CUDA external op requires f32 storage");
  switch (op.op) {
    case Op::argmax_rows: return emit_argmax_rows_ptx(op.input_shapes.at(0).first, op.input_shapes.at(0).second, hw);
    case Op::gather_rows: return emit_row_indexed_ptx(false, op.input_shapes.at(0).first,
                                                      op.input_shapes.at(1).first * op.input_shapes.at(1).second,
                                                      op.input_shapes.at(0).second, hw);
    case Op::scatter_add_rows: return emit_row_indexed_ptx(true, op.output_shape.first,
                                                           op.input_shapes.at(0).first, op.input_shapes.at(0).second, hw);
    case Op::gather_cols: return emit_gather_cols_ptx(op.input_shapes.at(0).first, op.input_shapes.at(0).second, hw);
    case Op::scatter_cols: return emit_scatter_cols_ptx(op.output_shape.first, op.output_shape.second, hw);
    default: throw std::invalid_argument("CUDA PTX: unsupported external op");
  }
}

}  // namespace tilefusion::host::detail::cuda::ptx
#endif
