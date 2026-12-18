#include "ptx_emitter.hpp"

#include <bit>
#include <string>

namespace tilefusion::host::detail::cuda::ptx {

// Strength-reduced constant unsigned div/rem: uses shr/and for powers of two.
void emit_div_rem_const(PtxEmitter& e, int val_r, std::size_t c, int& out_q, int& out_r) {
  out_q = e.alloc_r();
  out_r = e.alloc_r();
  if (c <= 1) {
    e.line("mov.u32 " + e.r(out_q) + ", " + e.r(val_r) + ";");
    e.mov_u32(out_r, 0);
    return;
  }
  if (std::has_single_bit(c)) {
    const unsigned sh = static_cast<unsigned>(std::countr_zero(c));
    e.line("shr.u32 " + e.r(out_q) + ", " + e.r(val_r) + ", " + std::to_string(sh) + ";");
    e.line("and.b32 " + e.r(out_r) + ", " + e.r(val_r) + ", " + std::to_string(c - 1) + ";");
  } else {
    e.line("div.u32 " + e.r(out_q) + ", " + e.r(val_r) + ", " + std::to_string(c) + ";");
    e.line("rem.u32 " + e.r(out_r) + ", " + e.r(val_r) + ", " + std::to_string(c) + ";");
  }
}

static void emit_mode_list(PtxEmitter& e, std::span<const pce::AxisMode> modes,
                           int coord_r, int off_r) {
  int rem = coord_r;
  for (std::size_t k = modes.size(); k-- > 0;) {
    const auto& m = modes[k];
    if (m.size <= 1) continue;
    int dig = -1;
    if (k == 0) {
      dig = rem;
    } else {
      int next = -1;
      emit_div_rem_const(e, rem, static_cast<std::size_t>(m.size), next, dig);
      rem = next;
    }
    if (m.stride == 1) {
      e.line("add.s32 " + e.r(off_r) + ", " + e.r(off_r) + ", " + e.r(dig) + ";");
    } else if (m.stride != 0) {
      e.line("mad.lo.s32 " + e.r(off_r) + ", " + e.r(dig) + ", " +
             std::to_string(m.stride) + ", " + e.r(off_r) + ";");
    }
  }
}

// Compute linear physical element offset for a native pce::StridedView.
int emit_view_elem_offset(PtxEmitter& e, const pce::StridedView& v,
                          int batch_r, int row_r, int col_r,
                          std::size_t virt_rows, std::size_t virt_cols) {
  int off = e.alloc_r();
  if (v.contiguous_plane) {
    e.line("mad.lo.s32 " + e.r(off) + ", " + e.r(row_r) + ", " +
           std::to_string(virt_cols) + ", " + e.r(col_r) + ";");
  } else {
    e.mov_u32(off, 0);
    if (v.coupled_rc) {
      int flat = e.alloc_r();
      e.line("mad.lo.s32 " + e.r(flat) + ", " + e.r(row_r) + ", " +
             std::to_string(virt_cols) + ", " + e.r(col_r) + ";");
      emit_mode_list(e, v.row_modes(), flat, off);
    } else {
      emit_mode_list(e, v.row_modes(), row_r, off);
      emit_mode_list(e, v.col_modes(), col_r, off);
    }
  }
  if (batch_r >= 0) {
    if (v.dense_batch && v.n_batch == 0) {
      e.line("mad.lo.s32 " + e.r(off) + ", " + e.r(batch_r) + ", " +
             std::to_string(virt_rows * virt_cols) + ", " + e.r(off) + ";");
    } else if (v.n_batch > 0) {
      emit_mode_list(e, v.batch_modes(), batch_r, off);
    }
  }
  return off;
}

int emit_ptr_add(PtxEmitter& e, int base_rd, int elem_off_r, std::size_t elem_bytes) {
  int bytes_rd = e.alloc_rd(), dst_rd = e.alloc_rd();
  e.line("mul.wide.u32 " + e.rd(bytes_rd) + ", " + e.r(elem_off_r) + ", " + std::to_string(elem_bytes) + ";");
  e.line("add.u64 " + e.rd(dst_rd) + ", " + e.rd(base_rd) + ", " + e.rd(bytes_rd) + ";");
  return dst_rd;
}

void emit_l2_cta_swizzle(PtxEmitter& e, int grid_m, int grid_n, int group_m,
                         int& out_bm, int& out_bn) {
  int bx = e.mov_sreg("ctaid.x"), by = e.mov_sreg("ctaid.y"), pid = e.alloc_r();
  e.line("mad.lo.s32 " + e.r(pid) + ", " + e.r(by) + ", " + std::to_string(grid_m) + ", " + e.r(bx) + ";");
  int grp_id = -1, pid_in_grp = -1;
  emit_div_rem_const(e, pid, static_cast<std::size_t>(group_m * grid_n), grp_id, pid_in_grp);
  int first_m = e.alloc_r(), rem_m = e.alloc_r(), grp_sz = e.alloc_r(), bm_off = e.alloc_r();
  out_bm = e.alloc_r();
  out_bn = e.alloc_r();
  e.line("mul.lo.u32 " + e.r(first_m) + ", " + e.r(grp_id) + ", " + std::to_string(group_m) + ";");
  e.line("sub.s32 " + e.r(rem_m) + ", " + std::to_string(grid_m) + ", " + e.r(first_m) + ";");
  e.line("min.s32 " + e.r(grp_sz) + ", " + e.r(rem_m) + ", " + std::to_string(group_m) + ";");
  e.line("rem.u32 " + e.r(bm_off) + ", " + e.r(pid_in_grp) + ", " + e.r(grp_sz) + ";");
  e.line("add.s32 " + e.r(out_bm) + ", " + e.r(first_m) + ", " + e.r(bm_off) + ";");
  e.line("div.u32 " + e.r(out_bn) + ", " + e.r(pid_in_grp) + ", " + e.r(grp_sz) + ";");
}

}  // namespace tilefusion::host::detail::cuda::ptx
