#include "ptx_emitter.hpp"

#include <functional>
#include <string>
#include <vector>

namespace tilefusion::host::detail::cuda::ptx {

void emit_cp_async_slice(PtxEmitter& e, const gpu::SwizzleLayout& smem, int smem_stage_r,
                         int gmem_base_rd, const pce::Slice& sl, int batch_r, int row_base_r, int col_base_r,
                         std::size_t global_rows, std::size_t global_cols, int tid_r, int num_threads);

struct StepContext {
  int k_coord_r = -1;
  int read_stage_r = -1;
  std::vector<int> prefetched_ptrs;
};

static int resolve_offset_r(PtxEmitter& e, const std::optional<std::size_t>& opt_idx,
                            const std::vector<int>& grid_coords, int k_coord_r) {
  if (!opt_idx.has_value()) {
    int z = e.alloc_r();
    e.mov_u32(z, 0);
    return z;
  }
  const std::size_t idx = *opt_idx;
  if (idx < grid_coords.size()) return grid_coords[idx];
  return k_coord_r;
}

static std::size_t resolve_dim(const pce::Program& prog, const ProblemShape& shape, const std::string& dim) {
  if (auto it = prog.full_axes.find(dim); it != prog.full_axes.end()) return it->second;
  if (dim == "M") return shape.m;
  if (dim == "N") return shape.n;
  if (dim == "K") return shape.k;
  return 1;
}

// Generic S-stage cp.async ring-buffer pipeline + split-K / dynamic causal bounds (via ReduceLoopSpec).
void emit_reduce_pipeline(PtxEmitter& e, const gpu::LowerPlan& plan, const pce::Program& prog,
                          const ProblemShape& shape, const std::vector<int>& base_ptrs,
                          const std::vector<int>& grid_coords, int batch_r, int tid_r, int smem_base_r,
                          const std::function<void(const StepContext&)>& emit_step) {
  const auto& spec = plan.reduce_spec;
  const int num_threads = plan.num_warps * plan.warp_size;
  const int stages = plan.stages;
  const bool use_ring = !plan.prefetch_slices.empty();

  // Compute [k_start_r, k_end_r) from ReduceLoopSpec (supports split_k on ctaid.z and causal upper bound).
  int k_start_r = e.alloc_r(), k_end_r = e.alloc_r();
  if (spec.split_k > 1) {
    const std::size_t k_per_split = gpu::split_k_chunk(spec.k_total, spec.bk, spec.split_k);
    int split_id = e.mov_sreg("ctaid.z");
    e.line("mul.lo.u32 " + e.r(k_start_r) + ", " + e.r(split_id) + ", " + std::to_string(k_per_split) + ";");
    int raw_end = e.alloc_r();
    e.line("add.u32 " + e.r(raw_end) + ", " + e.r(k_start_r) + ", " + std::to_string(k_per_split) + ";");
    e.line("min.u32 " + e.r(k_end_r) + ", " + e.r(raw_end) + ", " + std::to_string(spec.k_total) + ";");
  } else {
    if (spec.has_lower && spec.lower_coord < grid_coords.size()) {
      if (spec.lower_offset > 0)
        e.line("add.u32 " + e.r(k_start_r) + ", " + e.r(grid_coords[spec.lower_coord]) + ", " + std::to_string(spec.lower_offset) + ";");
      else
        e.line("mov.u32 " + e.r(k_start_r) + ", " + e.r(grid_coords[spec.lower_coord]) + ";");
    } else {
      e.mov_u32(k_start_r, 0);
    }
    if (spec.has_upper && spec.upper_coord < grid_coords.size()) {
      int u_raw = e.alloc_r();
      e.line("add.u32 " + e.r(u_raw) + ", " + e.r(grid_coords[spec.upper_coord]) + ", " + std::to_string(spec.upper_offset) + ";");
      e.line("min.u32 " + e.r(k_end_r) + ", " + e.r(u_raw) + ", " + std::to_string(spec.k_total) + ";");
    } else {
      e.mov_u32(k_end_r, static_cast<std::uint32_t>(spec.k_total));
    }
  }

  auto emit_stage_load = [&](int k_r, int stage_idx_r) {
    for (const auto& ps : plan.prefetch_slices) {
      const auto& sl = *ps.slice;
      const auto& tens = prog.tensors[sl.tensor];
      const std::size_t gr = resolve_dim(prog, shape, tens.shape[0]);
      const std::size_t gc = resolve_dim(prog, shape, tens.shape[1]);
      int row_r = resolve_offset_r(e, sl.offsets[0], grid_coords, k_r);
      int col_r = resolve_offset_r(e, sl.offsets[1], grid_coords, k_r);
      int smem_ptr = e.alloc_r();
      e.line("mad.lo.u32 " + e.r(smem_ptr) + ", " + e.r(stage_idx_r) + ", " +
             std::to_string(ps.layout.stage_bytes()) + ", " + e.r(smem_base_r) + ";");
      if (ps.layout.base_offset > 0)
        e.line("add.u32 " + e.r(smem_ptr) + ", " + e.r(smem_ptr) + ", " + std::to_string(ps.layout.base_offset) + ";");
      emit_cp_async_slice(e, ps.layout, smem_ptr, base_ptrs[sl.tensor], sl, batch_r, row_r, col_r,
                          gr, gc, tid_r, num_threads);
    }
    e.cp_async_commit();
  };

  int k_cur = e.alloc_r(), k_fetch = e.alloc_r(), read_st = e.alloc_r(), write_st = e.alloc_r();
  e.line("mov.u32 " + e.r(k_cur) + ", " + e.r(k_start_r) + ";");
  e.line("mov.u32 " + e.r(k_fetch) + ", " + e.r(k_start_r) + ";");
  e.mov_u32(read_st, 0);
  e.mov_u32(write_st, 0);

  if (use_ring) {
    const int prefill = std::max(1, stages - 1);
    for (int s = 0; s < prefill; ++s) {
      int p_in = e.alloc_p(), lbl_skip = e.alloc_label();
      e.line("setp.lt.u32 " + e.p(p_in) + ", " + e.r(k_fetch) + ", " + e.r(k_end_r) + ";");
      e.br_if(p_in, lbl_skip, true);
      emit_stage_load(k_fetch, write_st);
      e.line("add.u32 " + e.r(k_fetch) + ", " + e.r(k_fetch) + ", " + std::to_string(spec.bk) + ";");
      if (stages > 1) {
        e.line("add.u32 " + e.r(write_st) + ", " + e.r(write_st) + ", 1;");
        int p_wrap = e.alloc_p();
        e.line("setp.eq.u32 " + e.p(p_wrap) + ", " + e.r(write_st) + ", " + std::to_string(stages) + ";");
        e.line("selp.u32 " + e.r(write_st) + ", 0, " + e.r(write_st) + ", " + e.p(p_wrap) + ";");
      }
      e.label(lbl_skip);
    }
  }

  int lbl_loop = e.alloc_label(), lbl_done = e.alloc_label();
  e.label(lbl_loop);
  int p_more = e.alloc_p();
  e.line("setp.lt.u32 " + e.p(p_more) + ", " + e.r(k_cur) + ", " + e.r(k_end_r) + ";");
  e.br_if(p_more, lbl_done, true);

  if (use_ring) {
    const int wait_n = (stages > 1) ? (stages - 2) : 0;
    e.cp_async_wait(wait_n);
    e.bar_sync();

    if (stages > 1) {
      int p_pf = e.alloc_p(), lbl_no_pf = e.alloc_label();
      e.line("setp.lt.u32 " + e.p(p_pf) + ", " + e.r(k_fetch) + ", " + e.r(k_end_r) + ";");
      e.br_if(p_pf, lbl_no_pf, true);
      emit_stage_load(k_fetch, write_st);
      e.line("add.u32 " + e.r(k_fetch) + ", " + e.r(k_fetch) + ", " + std::to_string(spec.bk) + ";");
      e.line("add.u32 " + e.r(write_st) + ", " + e.r(write_st) + ", 1;");
      int p_w = e.alloc_p();
      e.line("setp.eq.u32 " + e.p(p_w) + ", " + e.r(write_st) + ", " + std::to_string(stages) + ";");
      e.line("selp.u32 " + e.r(write_st) + ", 0, " + e.r(write_st) + ", " + e.p(p_w) + ";");
      e.label(lbl_no_pf);
    }
  }

  StepContext ctx{k_cur, read_st, {}};
  ctx.prefetched_ptrs.reserve(plan.prefetch_slices.size());
  for (const auto& ps : plan.prefetch_slices) {
    int sp = e.alloc_r();
    e.line("mad.lo.u32 " + e.r(sp) + ", " + e.r(read_st) + ", " +
           std::to_string(ps.layout.stage_bytes()) + ", " + e.r(smem_base_r) + ";");
    if (ps.layout.base_offset > 0)
      e.line("add.u32 " + e.r(sp) + ", " + e.r(sp) + ", " + std::to_string(ps.layout.base_offset) + ";");
    ctx.prefetched_ptrs.push_back(sp);
  }
  emit_step(ctx);

  if (use_ring && stages == 1) {
    e.bar_sync();
    int p_pf = e.alloc_p(), lbl_no_pf = e.alloc_label();
    e.line("setp.lt.u32 " + e.p(p_pf) + ", " + e.r(k_fetch) + ", " + e.r(k_end_r) + ";");
    e.br_if(p_pf, lbl_no_pf, true);
    emit_stage_load(k_fetch, write_st);
    e.line("add.u32 " + e.r(k_fetch) + ", " + e.r(k_fetch) + ", " + std::to_string(spec.bk) + ";");
    e.label(lbl_no_pf);
  } else if (use_ring && stages > 1) {
    e.line("add.u32 " + e.r(read_st) + ", " + e.r(read_st) + ", 1;");
    int p_rw = e.alloc_p();
    e.line("setp.eq.u32 " + e.p(p_rw) + ", " + e.r(read_st) + ", " + std::to_string(stages) + ";");
    e.line("selp.u32 " + e.r(read_st) + ", 0, " + e.r(read_st) + ", " + e.p(p_rw) + ";");
  }

  e.line("add.u32 " + e.r(k_cur) + ", " + e.r(k_cur) + ", " + std::to_string(spec.bk) + ";");
  e.br(lbl_loop);
  e.label(lbl_done);
  if (use_ring) {
    e.cp_async_wait(0);
    e.bar_sync();
  }
}

}  // namespace tilefusion::host::detail::cuda::ptx
