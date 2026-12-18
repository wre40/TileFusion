#include "tile_plan.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace tilefusion::host::detail::gpu {

namespace {

bool payload_has_op(const pce::Payload& pl, pce::Op target) {
  for (const auto& inst : pl.ops)
    if (inst.op == target) return true;
  return false;
}

std::vector<bool> find_dot_inputs(const pce::Payload& pl) {
  std::vector<bool> mask(pl.params.size(), false);
  for (const auto& inst : pl.ops) {
    if (inst.op != pce::Op::dot) continue;
    for (std::size_t k = 0; k < 2 && k < inst.args.size(); ++k) {
      std::size_t src = inst.args[k];
      if (src < pl.params.size()) {
        mask[src] = true;
      } else {
        const auto& prev = pl.ops[src - pl.params.size()];
        if ((prev.op == pce::Op::transpose || prev.op == pce::Op::cast) &&
            !prev.args.empty() && prev.args[0] < pl.params.size()) {
          mask[prev.args[0]] = true;
        }
      }
    }
  }
  return mask;
}

std::size_t dim_extent(const ProblemShape& s, const pce::Program& prog, const std::string& dim) {
  if (dim == "B") return s.batch;
  if (dim == "M") return s.m;
  if (dim == "N") return s.n;
  if (dim == "K") return s.k;
  if (auto it = prog.full_axes.find(dim); it != prog.full_axes.end()) return it->second;
  return 1;
}

std::size_t dtype_bytes_u(DType dt) noexcept {
  return std::max<std::size_t>(1, dtype_bit_width(dt) / 8);
}

int choose_num_warps(const ScheduledKernel& sk, const common::HardwareProfile& hw,
                     std::size_t bm, std::size_t bn, bool has_dot, bool has_heavy_epilogue) {
  const int max_warps = static_cast<int>(
      hw.max_warps_per_block > 0 ? hw.max_warps_per_block : hw.max_warps_per_unit);
  const int warp_sz = static_cast<int>(std::max<std::uint32_t>(1, hw.simd_vl));
  int w = static_cast<int>(std::max<std::size_t>(1, sk.schedule.num_warps));
  w = static_cast<int>(std::bit_floor(static_cast<unsigned>(std::clamp(w, 1, std::max(1, max_warps)))));

  if (!has_dot) return w;

  // Query live hardware register ceilings: never hardcode 4 or 8 warps!
  const std::size_t max_r_thread = hw.reg_per_thread_bytes > 0 ? (hw.reg_per_thread_bytes / 4) : 255;
  const std::size_t max_r_block = hw.reg_per_block_bytes > 0 ? (hw.reg_per_block_bytes / 4)
                                                             : (max_r_thread * static_cast<std::size_t>(max_warps * warp_sz));
  const std::size_t overhead_regs = has_heavy_epilogue ? 96 : 64;
  while (w * 2 <= max_warps) {
    const std::size_t acc_regs = (bm * bn) / static_cast<std::size_t>(w * warp_sz);
    const std::size_t est_regs = acc_regs + overhead_regs;
    const bool fits_next_block = (est_regs / 2 + overhead_regs) * static_cast<std::size_t>(w * 2 * warp_sz) <= max_r_block;
    if (est_regs > (max_r_thread * 3) / 4 && fits_next_block) {
      w *= 2;
    } else {
      break;
    }
  }
  return w;
}

WarpTiling compute_warp_tiling(std::size_t bm, std::size_t bn, int warp_size, int num_warps,
                               std::size_t mma_m, std::size_t mma_n, bool split_m) {
  WarpTiling wt;
  wt.warp_size = warp_size;
  wt.num_warps = num_warps;
  const int max_wm = std::max<int>(1, static_cast<int>(bm / std::max<std::size_t>(1, mma_m)));
  const int max_wn = std::max<int>(1, static_cast<int>(bn / std::max<std::size_t>(1, mma_n)));

  if (split_m) {
    wt.warps_m = std::min(num_warps, max_wm);
    wt.warps_n = std::max(1, num_warps / wt.warps_m);
  } else {
    // Factor num_warps into balanced 2D (warps_m, warps_n) fitting (bm/mma_m, bn/mma_n).
    int best_m = 1;
    for (int wm = 1; wm <= num_warps; wm *= 2) {
      int wn = num_warps / wm;
      if (wm <= max_wm && wn <= max_wn && (bm / wm) >= mma_m && (bn / wn) >= mma_n) {
        if (wm * 2 <= num_warps && (bm / wm) >= (bn / wn)) best_m = wm;
        else if (best_m == 1) best_m = wm;
      }
    }
    wt.warps_m = best_m;
    wt.warps_n = std::max(1, num_warps / wt.warps_m);
  }
  wt.warp_m = std::max<int>(static_cast<int>(mma_m), static_cast<int>(bm) / wt.warps_m);
  wt.warp_n = std::max<int>(static_cast<int>(mma_n), static_cast<int>(bn) / wt.warps_n);
  wt.wm_tiles = std::max<int>(1, wt.warp_m / static_cast<int>(mma_m));
  wt.wn_tiles = std::max<int>(1, wt.warp_n / static_cast<int>(mma_n));
  return wt;
}

}  // namespace

LowerPlan build_plan(const ScheduledKernel& scheduled,
                     const common::HardwareProfile& hw,
                     DType storage) {
  const auto& prog = scheduled.kernel.program();
  const auto& shape = scheduled.shape;
  LowerPlan plan;

  plan.warp_size = static_cast<int>(std::max<std::uint32_t>(1, hw.simd_vl));
  plan.vec_bytes = (hw.sector_bytes >= 32) ? 16 : std::max<std::size_t>(4, hw.sector_bytes);
  plan.mma_m = std::max<std::size_t>(1, hw.dot_min_m);
  plan.mma_n = std::max<std::size_t>(1, hw.dot_min_n >= 16 ? hw.dot_min_n / 2 : hw.dot_min_n);
  plan.mma_k = (storage == DType::f32) ? std::max<std::size_t>(8, hw.dot_min_k / 2)
                                       : std::max<std::size_t>(1, hw.dot_min_k);
  plan.l2_group_m = static_cast<int>(std::max<std::size_t>(1, scheduled.schedule.l2_swizzle_group_m));

  bool has_row_reduce = false;
  bool has_heavy_epilogue = false;
  for (const auto& pl : prog.payloads) {
    if (payload_has_op(pl, pce::Op::dot)) plan.has_dot = true;
    if (payload_has_op(pl, pce::Op::row_max) || payload_has_op(pl, pce::Op::row_sum)) has_row_reduce = true;
    if (payload_has_op(pl, pce::Op::silu) || payload_has_op(pl, pce::Op::exp)) has_heavy_epilogue = true;
  }
  plan.use_split_m = plan.has_dot && has_row_reduce;

  if (prog.grid.size() >= 2 && prog.grid[0].dim != "B") {
    plan.bm = prog.grid[0].step;
    plan.bn = prog.grid[1].step;
    plan.use_cta_swizzle = plan.has_dot && plan.l2_group_m > 1;
  } else if (!prog.grid.empty()) {
    plan.bm = prog.grid.back().step;
    plan.bn = shape.n;
  }
  if (prog.reduce.has_value()) {
    const auto& red = *prog.reduce;
    plan.bk = red.axis.step;
    plan.reduce_spec.k_total = dim_extent(shape, prog, red.axis.dim);
    plan.reduce_spec.bk = red.axis.step;
    plan.reduce_spec.split_k = std::max<std::size_t>(1, scheduled.schedule.split_k);
    if (red.lower) {
      plan.reduce_spec.has_lower = true;
      plan.reduce_spec.lower_coord = red.lower->coord;
      plan.reduce_spec.lower_offset = red.lower->step_offset;
    }
    if (red.upper) {
      plan.reduce_spec.has_upper = true;
      plan.reduce_spec.upper_coord = red.upper->coord;
      plan.reduce_spec.upper_offset = red.upper->step_offset;
      plan.reduce_spec.can_split_interior = !red.lower.has_value() && plan.reduce_spec.split_k == 1;
    }
  }

  plan.num_warps = choose_num_warps(scheduled, hw, plan.bm, plan.bn, plan.has_dot, has_heavy_epilogue);
  if (plan.has_dot) {
    plan.wt = compute_warp_tiling(plan.bm, plan.bn, plan.warp_size, plan.num_warps,
                                  plan.mma_m, plan.mma_n, plan.use_split_m);
  }

  // Mark prologue & reduce->step slices feeding Op::dot.
  const std::size_t n_pro = prog.prologue.bindings.size();
  const std::size_t n_inits = prog.reduce ? prog.reduce->inits.size() : 0;
  std::vector<bool> pro_dot(n_pro, false);
  std::vector<bool> step_dot(prog.reduce ? prog.reduce->step.bindings.size() : 0, false);

  auto scan = [&](const pce::Block& blk, bool is_step) {
    for (const auto& b : blk.bindings) {
      const auto* call = std::get_if<pce::Call>(&b);
      if (!call) continue;
      auto mask = find_dot_inputs(prog.payloads[call->payload]);
      for (std::size_t i = 0; i < call->args.size() && i < mask.size(); ++i) {
        if (!mask[i]) continue;
        const std::size_t slot = call->args[i];
        if (slot < n_pro) pro_dot[slot] = true;
        else if (is_step && slot >= n_pro + n_inits && slot - n_pro - n_inits < step_dot.size())
          step_dot[slot - n_pro - n_inits] = true;
      }
    }
  };
  scan(prog.prologue, false);
  if (prog.reduce) scan(prog.reduce->step, true);

  const std::size_t eb = dtype_bytes_u(storage);
  const std::size_t max_smem = static_cast<std::size_t>(hw.onchip_budget_bytes);
  std::size_t smem_off = 0;

  for (std::size_t i = 0; i < n_pro; ++i) {
    if (!pro_dot[i]) continue;
    const auto* sl = std::get_if<pce::Slice>(&prog.prologue.bindings[i]);
    if (!sl) continue;
    SwizzleLayout lay{sl->type.shape[0], sl->type.shape[1], eb, plan.vec_bytes, 1, smem_off};
    smem_off += (lay.total_bytes() + 127) & ~std::size_t(127);
    const std::size_t regs_per_warp_a = (static_cast<std::size_t>(plan.wt.wm_tiles) * (sl->type.shape[1] / plan.mma_k)) * 4;
    plan.prologue_smem.push_back({i, sl, lay, true, regs_per_warp_a <= 16});
  }
  plan.persistent_smem_bytes = smem_off;

  std::size_t single_stage_bytes = 0;
  if (prog.reduce) {
    for (std::size_t i = 0; i < prog.reduce->step.bindings.size(); ++i) {
      if (!step_dot[i]) continue;
      const auto* sl = std::get_if<pce::Slice>(&prog.reduce->step.bindings[i]);
      if (!sl) continue;
      SwizzleLayout lay{sl->type.shape[0], sl->type.shape[1], eb, plan.vec_bytes, 1, 0};
      single_stage_bytes += (lay.stage_bytes() + 127) & ~std::size_t(127);
      plan.prefetch_slices.push_back({i, sl, lay, false, false});
    }
  }

  const int hw_max_stages = static_cast<int>(std::max<std::uint32_t>(1, hw.max_pipeline_stages));
  int desired = plan.prefetch_slices.empty()
                    ? 1
                    : std::clamp(static_cast<int>(scheduled.schedule.num_stages), 1, hw_max_stages);
  while (desired > 1 &&
         plan.persistent_smem_bytes + single_stage_bytes * static_cast<std::size_t>(desired) > max_smem) {
    --desired;
  }
  plan.stages = desired;

  for (auto& ps : plan.prefetch_slices) {
    ps.layout.stages = plan.stages;
    ps.layout.base_offset = smem_off;
    smem_off += (ps.layout.total_bytes() + 127) & ~std::size_t(127);
  }
  plan.ring_smem_bytes = smem_off - plan.persistent_smem_bytes;

  // Row-chunked epilogue buffer (mma_m rows * bn * eb) overlaps the released ring-buffer!
  plan.scratch_smem_offset = plan.persistent_smem_bytes;
  plan.epilogue_chunk_rows = plan.mma_m;
  const std::size_t cross_warp_bytes = static_cast<std::size_t>(plan.num_warps) * 16;
  const std::size_t ep_chunk_bytes = plan.has_dot ? (plan.epilogue_chunk_rows * plan.bn * eb) : 0;
  std::size_t scratch_need = std::max(cross_warp_bytes, ep_chunk_bytes);
  plan.use_chunked_epilogue = plan.has_dot && (plan.persistent_smem_bytes + ep_chunk_bytes <= max_smem);
  if (!plan.use_chunked_epilogue) scratch_need = cross_warp_bytes;
  plan.total_smem_bytes = std::max(smem_off, plan.persistent_smem_bytes + scratch_need);
  if (plan.total_smem_bytes > max_smem)
    throw std::runtime_error("TileFusion GPU planner: required on-chip memory exceeds HardwareProfile budget");
  return plan;
}

}  // namespace tilefusion::host::detail::gpu
