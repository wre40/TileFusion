#include "ptx_emitter.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tilefusion::host::detail::cuda::ptx {

void emit_l2_cta_swizzle(PtxEmitter& e, int grid_m, int grid_n, int group_m, int& out_bm, int& out_bn);
void emit_div_rem_const(PtxEmitter& e, int val_r, std::size_t c, int& out_q, int& out_r);
int emit_ptr_add(PtxEmitter& e, int base_rd, int elem_off_r, std::size_t elem_bytes);
void emit_cp_async_slice(PtxEmitter& e, const gpu::SwizzleLayout& smem, int smem_stage_r,
                         int gmem_base_rd, const pce::Slice& sl, int batch_r, int row_base_r, int col_base_r,
                         std::size_t global_rows, std::size_t global_cols, int tid_r, int num_threads);
gpu::TileReg emit_linear_vec_load(PtxEmitter& e, int gmem_base_rd, const pce::Slice& sl, int batch_r,
                                  int row_base_r, int col_base_r, std::size_t global_rows, std::size_t global_cols,
                                  int tid_r, int num_threads, std::size_t vec_bytes);
void emit_linear_vec_store(PtxEmitter& e, int gmem_base_rd, int batch_r, int row_base_r, int col_base_r,
                           std::size_t global_rows, std::size_t global_cols, const gpu::TileReg& val,
                           DType dst_dtype, int tid_r, int num_threads, std::size_t vec_bytes);
gpu::TileReg emit_mma_accum_init(PtxEmitter& e, const gpu::WarpTiling& wt, std::size_t bm, std::size_t bn, float val);
gpu::TileReg emit_preload_smem_to_packed_a(PtxEmitter& e, const gpu::WarpTiling& wt,
                                           const gpu::TileReg& src, int warp_m_base_r, int lane_r, std::size_t mma_k);
gpu::TileReg emit_coord_for_mma(PtxEmitter& e, const gpu::WarpTiling& wt, int axis, int base_r,
                                const pce::Tile& tile, int warp_m_base_r, int warp_n_base_r, int lane_r);
gpu::TileReg emit_1d_slice_for_mma(PtxEmitter& e, const gpu::WarpTiling& wt, int gmem_base_rd,
                                   int batch_r, int row_base_r, int col_base_r,
                                   std::size_t global_rows, std::size_t global_cols,
                                   const pce::Slice& sl, int warp_m_base_r, int warp_n_base_r, int lane_r);
void emit_mma_direct_store(PtxEmitter& e, const gpu::WarpTiling& wt, int gmem_base_rd, int batch_r,
                           int row_base_r, int col_base_r, std::size_t global_rows, std::size_t global_cols,
                           const gpu::TileReg& val, DType dst_dtype, int warp_m_base_r, int warp_n_base_r, int lane_r);
void emit_mma_chunked_smem_store(PtxEmitter& e, const gpu::LowerPlan& plan, int smem_base_r,
                                 int gmem_base_rd, int batch_r, int row_base_r, int col_base_r,
                                 std::size_t global_rows, std::size_t global_cols, const gpu::TileReg& val,
                                 DType dst_dtype, int warp_m_base_r, int warp_n_base_r, int lane_r, int tid_r);
std::vector<gpu::TileReg> emit_payload(PtxEmitter& e, const gpu::LowerPlan& plan, const pce::Payload& payload,
                                       const std::vector<gpu::TileReg>& args,
                                       const std::map<std::string, std::size_t>& full_axes,
                                       const ProblemShape& shape, int lane_r, int warp_id_r, int smem_base_r,
                                       int warp_m_base_r, int warp_n_base_r, DType storage, bool allow_tf32);
struct StepContext { int k_coord_r = -1; int read_stage_r = -1; std::vector<int> prefetched_ptrs; };
void emit_reduce_pipeline(PtxEmitter& e, const gpu::LowerPlan& plan, const pce::Program& prog,
                          const ProblemShape& shape, const std::vector<int>& base_ptrs,
                          const std::vector<int>& grid_coords, int batch_r, int tid_r, int smem_base_r,
                          const std::function<void(const StepContext&)>& emit_step);

static std::size_t resolve_dim(const pce::Program& prog, const ProblemShape& shape, const std::string& dim) {
  if (auto it = prog.full_axes.find(dim); it != prog.full_axes.end()) return it->second;
  if (dim == "M") return shape.m;
  if (dim == "N") return shape.n;
  if (dim == "K") return shape.k;
  return 1;
}

static int resolve_off(PtxEmitter& e, const std::optional<std::size_t>& opt,
                       const std::vector<int>& grid_coords, int k_coord_r) {
  if (!opt.has_value()) { int z = e.alloc_r(); e.mov_u32(z, 0); return z; }
  return (*opt < grid_coords.size()) ? grid_coords[*opt] : k_coord_r;
}

PtxKernel lower_ptx(const ScheduledKernel& scheduled, const common::HardwareProfile& hw, DType storage) {
  if (!hw.cuda) throw std::runtime_error("lower_ptx: HardwareProfile missing CudaInfo");
  const auto& prog = scheduled.kernel.program();
  const auto& shape = scheduled.shape;
  const gpu::LowerPlan plan = gpu::build_plan(scheduled, hw, storage);
  const bool allow_tf32 = hw.cuda->tf32;
  const int num_threads = plan.num_warps * plan.warp_size;

  std::array<unsigned, 3> grid{1u, 1u, 1u};
  for (std::size_t i = 0; i < std::min<std::size_t>(2, prog.grid.size()); ++i) {
    const std::size_t ext = resolve_dim(prog, shape, prog.grid[i].dim);
    const std::size_t st = std::max<std::size_t>(1, prog.grid[i].step);
    grid[i] = static_cast<unsigned>((ext + st - 1) / st);
  }
  const bool is_split_k = (plan.reduce_spec.split_k > 1);
  grid[2] = is_split_k ? static_cast<unsigned>(plan.reduce_spec.split_k)
                       : static_cast<unsigned>(std::max<std::size_t>(1, shape.batch));
  if (!grid[0] || !grid[1] || !grid[2]) return {};

  PtxEmitter e;
  const std::string entry = prog.name.empty() ? "tf_kernel" : ("tf_" + prog.name);
  e.emit_header(entry, *hw.cuda, num_threads, 0, prog.tensors.size(), static_cast<int>(plan.total_smem_bytes));

  std::vector<int> base_ptrs(prog.tensors.size(), -1);
  for (std::size_t i = 0; i < prog.tensors.size(); ++i) base_ptrs[i] = e.load_param_u64(i);

  int tid_r = e.mov_sreg("tid.x");
  int lane_r = -1, warp_id_r = -1;
  emit_div_rem_const(e, tid_r, static_cast<std::size_t>(plan.warp_size), warp_id_r, lane_r);
  int smem_base_r = (plan.total_smem_bytes > 0) ? e.smem_base_u32() : -1;

  int wm_id = -1, wn_id = -1, warp_m_base_r = e.alloc_r(), warp_n_base_r = e.alloc_r();
  emit_div_rem_const(e, warp_id_r, static_cast<std::size_t>(plan.wt.warps_n), wm_id, wn_id);
  e.line("mul.lo.u32 " + e.r(warp_m_base_r) + ", " + e.r(wm_id) + ", " + std::to_string(plan.wt.warp_m) + ";");
  e.line("mul.lo.u32 " + e.r(warp_n_base_r) + ", " + e.r(wn_id) + ", " + std::to_string(plan.wt.warp_n) + ";");

  std::vector<int> grid_coords(prog.grid.size(), -1);
  if (plan.use_cta_swizzle && prog.grid.size() >= 2) {
    int bm_id = -1, bn_id = -1;
    emit_l2_cta_swizzle(e, static_cast<int>(grid[0]), static_cast<int>(grid[1]), plan.l2_group_m, bm_id, bn_id);
    grid_coords[0] = e.alloc_r(); grid_coords[1] = e.alloc_r();
    e.line("mul.lo.u32 " + e.r(grid_coords[0]) + ", " + e.r(bm_id) + ", " + std::to_string(prog.grid[0].step) + ";");
    e.line("mul.lo.u32 " + e.r(grid_coords[1]) + ", " + e.r(bn_id) + ", " + std::to_string(prog.grid[1].step) + ";");
  } else {
    for (std::size_t i = 0; i < prog.grid.size(); ++i) {
      int bid = e.mov_sreg(i == 0 ? "ctaid.x" : (i == 1 ? "ctaid.y" : "ctaid.z"));
      grid_coords[i] = e.alloc_r();
      e.line("mul.lo.u32 " + e.r(grid_coords[i]) + ", " + e.r(bid) + ", " + std::to_string(prog.grid[i].step) + ";");
    }
  }
  const int batch_r = (!is_split_k && shape.batch > 1) ? e.mov_sreg("ctaid.z") : -1;

  std::unordered_map<std::size_t, std::size_t> pro_smem_map;
  for (std::size_t i = 0; i < plan.prologue_smem.size(); ++i) pro_smem_map[plan.prologue_smem[i].binding_idx] = i;

  auto eval_block = [&](const pce::Block& blk, std::vector<gpu::TileReg>& env, int k_coord_r,
                        const std::unordered_map<std::size_t, std::pair<gpu::SwizzleLayout, int>>& pref_map) {
    for (std::size_t bi = 0; bi < blk.bindings.size(); ++bi) {
      const auto& b = blk.bindings[bi];
      if (const auto* sl = std::get_if<pce::Slice>(&b)) {
        if (auto it = pref_map.find(bi); it != pref_map.end()) {
          gpu::TileReg tr{gpu::RegLayoutKind::swizzled_smem, sl->type};
          tr.smem = it->second.first; tr.smem_ptr_r = it->second.second;
          env.push_back(std::move(tr));
        } else {
          const auto& tens = prog.tensors[sl->tensor];
          const std::size_t gr = resolve_dim(prog, shape, tens.shape[0]);
          const std::size_t gc = resolve_dim(prog, shape, tens.shape[1]);
          int r_r = resolve_off(e, sl->offsets[0], grid_coords, k_coord_r);
          int c_r = resolve_off(e, sl->offsets[1], grid_coords, k_coord_r);
          if (plan.has_dot && (sl->type.shape[0] == 1 || sl->type.shape[1] == 1))
            env.push_back(emit_1d_slice_for_mma(e, plan.wt, base_ptrs[sl->tensor], batch_r, r_r, c_r, gr, gc,
                                                *sl, warp_m_base_r, warp_n_base_r, lane_r));
          else
            env.push_back(emit_linear_vec_load(e, base_ptrs[sl->tensor], *sl, batch_r, r_r, c_r, gr, gc,
                                               tid_r, num_threads, plan.vec_bytes));
        }
      } else if (const auto* crd = std::get_if<pce::Coord>(&b)) {
        int base_r = resolve_off(e, crd->coord, grid_coords, k_coord_r);
        int axis = (crd->type.shape[0] > 1) ? 0 : 1;
        env.push_back(emit_coord_for_mma(e, plan.wt, axis, base_r, crd->type, warp_m_base_r, warp_n_base_r, lane_r));
      } else if (const auto* call = std::get_if<pce::Call>(&b)) {
        std::vector<gpu::TileReg> cargs;
        cargs.reserve(call->args.size());
        for (std::size_t a : call->args) cargs.push_back(env[a]);
        auto outs = emit_payload(e, plan, prog.payloads[call->payload], cargs, prog.full_axes, shape,
                                 lane_r, warp_id_r, smem_base_r, warp_m_base_r, warp_n_base_r, storage, allow_tf32);
        for (auto& o : outs) env.push_back(std::move(o));
      }
    }
  };

  // 1. Prologue (prefetch persistent dot tiles into SMEM, optionally preload into regs).
  std::unordered_map<std::size_t, std::pair<gpu::SwizzleLayout, int>> pro_pref;
  for (const auto& ps : plan.prologue_smem) {
    const auto& sl = *ps.slice;
    const auto& tens = prog.tensors[sl.tensor];
    int sp = e.alloc_r();
    e.line("add.u32 " + e.r(sp) + ", " + e.r(smem_base_r) + ", " + std::to_string(ps.layout.base_offset) + ";");
    emit_cp_async_slice(e, ps.layout, sp, base_ptrs[sl.tensor], sl, batch_r,
                        resolve_off(e, sl.offsets[0], grid_coords, -1),
                        resolve_off(e, sl.offsets[1], grid_coords, -1),
                        resolve_dim(prog, shape, tens.shape[0]), resolve_dim(prog, shape, tens.shape[1]),
                        tid_r, num_threads);
    pro_pref[ps.binding_idx] = {ps.layout, sp};
  }
  if (!plan.prologue_smem.empty()) { e.cp_async_commit(); e.cp_async_wait(0); e.bar_sync(); }

  std::vector<gpu::TileReg> env;
  eval_block(prog.prologue, env, -1, pro_pref);
  for (const auto& ps : plan.prologue_smem) {
    if (ps.keep_in_regs && ps.binding_idx < env.size())
      env[ps.binding_idx] = emit_preload_smem_to_packed_a(e, plan.wt, env[ps.binding_idx], warp_m_base_r, lane_r, plan.mma_k);
  }

  // 2. Reduction loop (if present).
  if (prog.reduce) {
    const std::size_t state_off = env.size();
    for (const auto& init : prog.reduce->inits) {
      if (plan.has_dot && init.tile.shape[0] > 1 && init.tile.shape[1] > 1) {
        env.push_back(emit_mma_accum_init(e, plan.wt, init.tile.shape[0], init.tile.shape[1], init.value));
      } else if (plan.has_dot && init.tile.shape[0] > 1 && init.tile.shape[1] == 1) {
        gpu::TileReg rv{gpu::RegLayoutKind::mma_row_vec, init.tile, {}, plan.wt.wm_tiles, 1};
        for (int i = 0; i < plan.wt.wm_tiles * 2; ++i) { int r = e.alloc_f(); e.mov_f32(r, init.value); rv.regs.push_back(r); }
        env.push_back(std::move(rv));
      } else {
        int r = e.alloc_f(); e.mov_f32(r, init.value);
        env.push_back({gpu::RegLayoutKind::scalar, init.tile, {r}});
      }
    }
    emit_reduce_pipeline(e, plan, prog, shape, base_ptrs, grid_coords, batch_r, tid_r, smem_base_r,
                         [&](const StepContext& ctx) {
      std::unordered_map<std::size_t, std::pair<gpu::SwizzleLayout, int>> sp_map;
      for (std::size_t i = 0; i < plan.prefetch_slices.size(); ++i)
        sp_map[plan.prefetch_slices[i].binding_idx] = {plan.prefetch_slices[i].layout, ctx.prefetched_ptrs[i]};
      std::vector<gpu::TileReg> step_env = env;
      eval_block(prog.reduce->step, step_env, ctx.k_coord_r, sp_map);
      for (std::size_t si = 0; si < prog.reduce->inits.size(); ++si) {
        const auto& src = step_env[prog.reduce->step.results[si]];
        auto& dst = env[state_off + si];
        for (std::size_t r = 0; r < dst.regs.size(); ++r)
          if (dst.regs[r] != src.regs[r]) e.line("mov.f32 " + e.f(dst.regs[r]) + ", " + e.f(src.regs[r]) + ";");
      }
    });
  }

  // 3. Body + Epilogue Stores (outputs are the last prog.stores.size() tensors in prog.tensors).
  eval_block(prog.body, env, -1, {});
  const std::size_t out_base = prog.tensors.size() - prog.stores.size();
  const int split_z_r = is_split_k ? e.mov_sreg("ctaid.z") : batch_r;
  for (std::size_t si = 0; si < prog.stores.size(); ++si) {
    const auto& st = prog.stores[si];
    const auto& tens = prog.tensors[out_base + si];
    const DType dst_dt = is_split_k ? DType::f32 : tens.dtype;
    const std::size_t gr = resolve_dim(prog, shape, tens.shape[0]);
    const std::size_t gc = resolve_dim(prog, shape, tens.shape[1]);
    int r_r = resolve_off(e, st.offsets[0], grid_coords, -1);
    int c_r = resolve_off(e, st.offsets[1], grid_coords, -1);
    const auto& val = env[st.value];
    if (val.layout == gpu::RegLayoutKind::mma_accum) {
      if (plan.use_chunked_epilogue && dst_dt == storage)
        emit_mma_chunked_smem_store(e, plan, smem_base_r, base_ptrs[out_base + si], split_z_r, r_r, c_r,
                                    gr, gc, val, dst_dt, warp_m_base_r, warp_n_base_r, lane_r, tid_r);
      else
        emit_mma_direct_store(e, plan.wt, base_ptrs[out_base + si], split_z_r, r_r, c_r,
                              gr, gc, val, dst_dt, warp_m_base_r, warp_n_base_r, lane_r);
    } else {
      emit_linear_vec_store(e, base_ptrs[out_base + si], split_z_r, r_r, c_r,
                            gr, gc, val, dst_dt, tid_r, num_threads, plan.vec_bytes);
    }
  }
  return {entry, e.finalize(), grid, plan.num_warps, static_cast<int>(plan.total_smem_bytes)};
}

PtxKernel lower_split_k_reduce_ptx(std::size_t split_k, std::size_t elems,
                                   const common::HardwareProfile& hw, DType storage) {
  if (!hw.cuda || elems == 0 || split_k <= 1) return {};
  const int warp_sz = static_cast<int>(std::max<std::uint32_t>(1, hw.simd_vl));
  const int warps = std::min<int>(4, static_cast<int>(std::max<std::uint32_t>(1, hw.max_warps_per_block)));
  const int threads = warps * warp_sz;
  const unsigned blocks = static_cast<unsigned>((elems + threads - 1) / threads);
  PtxEmitter e;
  e.emit_header("tf_split_k_reduce", *hw.cuda, threads, 0, 2, 0);
  int p_in = e.load_param_u64(0), p_out = e.load_param_u64(1);
  int idx = e.alloc_r(), bid = e.mov_sreg("ctaid.x"), tid = e.mov_sreg("tid.x");
  e.line("mad.lo.u32 " + e.r(idx) + ", " + e.r(bid) + ", " + std::to_string(threads) + ", " + e.r(tid) + ";");
  int p_ok = e.alloc_p(), lbl_end = e.alloc_label();
  e.line("setp.lt.u32 " + e.p(p_ok) + ", " + e.r(idx) + ", " + std::to_string(elems) + ";");
  e.br_if(p_ok, lbl_end, true);
  int acc = e.alloc_f(); e.mov_f32(acc, 0.0f);
  for (std::size_t s = 0; s < split_k; ++s) {
    int off = e.alloc_r();
    if (s == 0) e.line("mov.u32 " + e.r(off) + ", " + e.r(idx) + ";");
    else e.line("add.u32 " + e.r(off) + ", " + e.r(idx) + ", " + std::to_string(s * elems) + ";");
    int ptr = emit_ptr_add(e, p_in, off, 4), v = e.alloc_f();
    e.line("ld.global.f32 " + e.f(v) + ", [" + e.rd(ptr) + "];");
    e.line("add.f32 " + e.f(acc) + ", " + e.f(acc) + ", " + e.f(v) + ";");
  }
  int out_ptr = emit_ptr_add(e, p_out, idx, PtxEmitter::elem_bytes(storage));
  if (storage == DType::f32) e.line("st.global.f32 [" + e.rd(out_ptr) + "], " + e.f(acc) + ";");
  else {
    int b16 = e.alloc_r();
    e.line(std::string(storage == DType::bf16 ? "cvt.rn.bf16.f32 " : "cvt.rn.f16.f32 ") + e.r(b16) + ", " + e.f(acc) + ";");
    e.line("st.global.u16 [" + e.rd(out_ptr) + "], " + e.r(b16) + ";");
  }
  e.label(lbl_end);
  return {"tf_split_k_reduce", e.finalize(), {blocks, 1u, 1u}, warps, 0};
}

}  // namespace tilefusion::host::detail::cuda::ptx
