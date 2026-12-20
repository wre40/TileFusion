module tileir.pass.cost_model;

import std;
import tileir.pass.cost_model_internal;

namespace tileir {

CostEstimate evaluate_cost(const FlowTrace& flow, const HardwareSpec& hw,
                           const ScheduleConfig& cfg) {
  return hw.is_gpu() ? cost_detail::evaluate_gpu_cost(flow, hw, cfg)
                     : cost_detail::evaluate_cpu_cost(flow, hw, cfg);
}

ScheduleResult solve_schedule(const FlowTrace& flow, const HardwareSpec& hw) {
  ScheduleResult best;
  best.cost.feasible = false;
  best.cost.est_us = 1e18;

  auto try_cfg = [&](const ScheduleConfig& cfg) {
    CostEstimate c = evaluate_cost(flow, hw, cfg);
    if (c.feasible && c.est_us < best.cost.est_us) {
      best.config = cfg;
      best.cost = c;
    }
  };

  const ScheduleSpace& sp = hw.schedule_space;
  const auto& vec_widths = sp.vec_widths.empty()
                               ? std::vector<uint32_t>{std::max(1u, hw.simd_width)}
                               : sp.vec_widths;
  const auto& warps_list = sp.num_warps.empty() ? std::vector<uint32_t>{1u} : sp.num_warps;
  const auto& stages_list = sp.num_stages.empty() ? std::vector<uint32_t>{1u} : sp.num_stages;
  const auto& group_m_list = sp.group_m_values.empty() ? std::vector<uint32_t>{1u} : sp.group_m_values;
  const auto& split_k_list = sp.split_k_values.empty() ? std::vector<uint32_t>{1u} : sp.split_k_values;

  if (flow.has_dot) {
    const uint64_t M = std::max<uint64_t>(1, flow.problem_m);
    const uint64_t N = std::max<uint64_t>(1, flow.problem_n);
    const uint64_t K = std::max<uint64_t>(1, flow.problem_k);
    const uint32_t dot_vw = vec_widths.back();

    for (const DotTileShape& dt : sp.dot_tiles) {
      const uint64_t mn_blocks = cost_detail::ceil_div(M, dt.m) * cost_detail::ceil_div(N, dt.n);
      const bool allow_split_k = (hw.is_gpu() && mn_blocks < hw.num_cus * 2ull && K >= 512);
      for (uint32_t w : warps_list) {
        if (hw.is_gpu() && w < 4 && warps_list.back() >= 4) continue;
        for (uint32_t st : stages_list) {
          for (uint32_t gm : group_m_list) {
            for (uint32_t sk : split_k_list) {
              if (sk > 1 && !allow_split_k) continue;
              ScheduleConfig cfg;
              cfg.tile_m = dt.m; cfg.tile_n = dt.n; cfg.tile_k = dt.k;
              cfg.vec_width = dot_vw; cfg.num_warps = w;
              cfg.num_stages = st; cfg.group_m = gm; cfg.split_k = sk;
              try_cfg(cfg);
            }
          }
        }
      }
    }
  } else {
    for (uint32_t w : warps_list) {
      for (uint32_t vw : vec_widths) {
        ScheduleConfig cfg;
        cfg.vec_width = vw; cfg.num_warps = w; cfg.num_stages = 1;
        try_cfg(cfg);
      }
    }
  }

  if (!best.cost.feasible) {
    ScheduleConfig fallback;
    if (!sp.dot_tiles.empty()) {
      fallback.tile_m = sp.dot_tiles.front().m;
      fallback.tile_n = sp.dot_tiles.front().n;
      fallback.tile_k = sp.dot_tiles.front().k;
    } else {
      fallback.tile_m = std::max(1u, flow.work_tile_m);
      fallback.tile_n = std::max(1u, flow.work_tile_n);
      fallback.tile_k = 1;
    }
    fallback.vec_width = vec_widths.front();
    fallback.num_warps = warps_list.front();
    fallback.num_stages = stages_list.front();
    best.config = fallback;
    best.cost = evaluate_cost(flow, hw, fallback);
  }

  // Derive outer logical work-block dimensions (block_m/n/k) directly from hardware capacities.
  if (flow.has_dot) {
    const uint32_t prob_m = static_cast<uint32_t>(std::max<uint64_t>(1, flow.problem_m));
    const uint32_t prob_n = static_cast<uint32_t>(std::max<uint64_t>(1, flow.problem_n));
    const uint32_t prob_k = static_cast<uint32_t>(std::max<uint64_t>(1, flow.problem_k));
    if (hw.is_gpu()) {
      best.config.block_m = std::min(prob_m, std::max(1u, best.config.tile_m));
      best.config.block_n = std::min(prob_n, std::max(1u, best.config.tile_n));
      best.config.block_k = std::min(prob_k, std::max(1u, best.config.tile_k));
    } else {
      const uint32_t mr = std::max(1u, best.config.tile_m);
      const uint32_t nr = std::max(1u, best.config.tile_n);
      const uint32_t bk = std::max(16u, best.config.tile_k);
      const uint64_t elem_bytes = std::max<uint64_t>(1, dtype_bytes(flow.dot_operand_dtype));
      // Fit (BM + BN) * BK * elem_bytes within L1d cache capacity.
      const uint32_t l1_side = std::clamp<uint32_t>(
          static_cast<uint32_t>(hw.fast_mem_bytes_per_cu / (2ull * bk * elem_bytes)), 32u, 128u);
      const uint32_t bm = std::min(128u, std::max(1u, l1_side / mr) * mr);
      const uint32_t bn = std::min(128u, std::max(1u, l1_side / nr) * nr);
      best.config.block_m = std::min(prob_m, bm);
      best.config.block_n = std::min(prob_n, bn);
      best.config.block_k = std::min(prob_k, bk);
    }
  } else if (flow.has_2d_tiles && flow.has_reduce && flow.problem_k > 0) {
    const uint32_t prob_k = static_cast<uint32_t>(flow.problem_k);
    if (hw.is_gpu()) {
      const uint32_t cta_tile =
          std::max(32u, std::min(256u, best.config.num_warps * hw.simd_width * best.config.vec_width));
      best.config.block_k = std::min(prob_k, cta_tile);
    } else {
      const uint32_t simd_tile = std::max(8u, std::min(32u, hw.simd_width * 2u));
      best.config.block_k = std::min(prob_k, simd_tile);
    }
  }
  return best;
}

ScheduleResult solve_schedule(const KernelIR& ir, const HardwareSpec& hw) {
  return solve_schedule(trace_compute_flow(ir), hw);
}

bool should_fuse_by_cost(const KernelIR& producer, const KernelIR& consumer,
                         const KernelIR& fused, const HardwareSpec& hw) {
  const ScheduleResult p_res = solve_schedule(producer, hw);
  const ScheduleResult c_res = solve_schedule(consumer, hw);
  const ScheduleResult f_res = solve_schedule(fused, hw);
  if (!f_res.cost.feasible) return false;
  return f_res.cost.est_us < (p_res.cost.est_us + c_res.cost.est_us);
}

}  // namespace tileir
