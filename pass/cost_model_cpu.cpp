module tileir.pass.cost_model_internal;

import std;

namespace tileir::cost_detail {
namespace {

// Pure first-principles CPU microkernel K-step throughput (cycles/K-step):
//   - Port balance: max(FMA issue cycles, AGU/load cycles)
//   - Little's Law dependency bound: FMA pipeline latency / independent accumulator chains
//   - Zero fitted magic coefficients (only ISA port count, latency, cache-line width, reg count).
double cpu_strip_cycles_per_k(const HardwareSpec& hw, uint32_t mr, uint32_t nr_vecs,
                              uint64_t elem_bytes) noexcept {
  const double fma_ports = static_cast<double>(std::max(1u, hw.schedulers_per_cu));
  const double load_ports = fma_ports;  // Symmetric 2-load / 2-FMA AGU throughput on modern OoO cores
  const double fma_lat = static_cast<double>(std::max(1u, hw.fma_latency_cycles));
  const double fmas = static_cast<double>(mr) * static_cast<double>(nr_vecs);
  const double fma_cyc = fmas / fma_ports;
  // Little's Law: need fma_lat * fma_ports independent accumulators to saturate FMA pipe.
  const double dep_cyc = (fmas > 0.0) ? (fma_lat / fmas) * fma_cyc : fma_lat;
  // Load slots per K-step: nr_vecs full vector loads of B + ceil(mr * elem_bytes / line) A fetches.
  const double a_line_loads = static_cast<double>(
      ceil_div(static_cast<uint64_t>(mr) * elem_bytes, std::max(1u, hw.cache_line_bytes)));
  const double load_cyc = (static_cast<double>(nr_vecs) + a_line_loads) / load_ports;
  return std::max({fma_cyc, dep_cyc, load_cyc});
}

CostEstimate evaluate_cpu_dot(const FlowTrace& flow, const HardwareSpec& hw,
                              const ScheduleConfig& cfg) {
  CostEstimate est;
  const uint64_t M = std::max<uint64_t>(1, flow.problem_m);
  const uint64_t N = std::max<uint64_t>(1, flow.problem_n);
  const uint64_t K = std::max<uint64_t>(1, flow.problem_k);
  const uint32_t vl = std::max(1u, hw.simd_width);
  const uint32_t max_regs = std::max(1u, hw.max_regs_per_thread);
  const uint64_t elem_bytes = dtype_bytes(flow.dot_operand_dtype);

  const uint32_t tm = std::max(1u, cfg.tile_m), tn = std::max(1u, cfg.tile_n);
  const uint32_t tk = std::max(1u, cfg.tile_k);
  const uint32_t cpu_nr_vecs = static_cast<uint32_t>(ceil_div(tn, vl));

  const uint64_t wm = (flow.work_tile_m > 0) ? std::min<uint64_t>(M, flow.work_tile_m) : M;
  const uint64_t wn = (flow.work_tile_n > 0) ? std::min<uint64_t>(N, flow.work_tile_n) : N;
  const uint32_t eff_nr_vecs = std::clamp(cpu_nr_vecs, 1u, static_cast<uint32_t>(std::max<uint64_t>(1, wn / vl)));
  const uint32_t eff_mr = static_cast<uint32_t>(std::clamp<uint64_t>(tm, 1, wm));
  const uint32_t step_n = eff_nr_vecs * vl;

  const uint32_t a_scratch_regs = (max_regs >= 32) ? 2u : 1u;
  est.regs_per_thread = eff_mr * eff_nr_vecs + eff_nr_vecs + a_scratch_regs;
  est.total_blocks = ceil_div(M, tm) * ceil_div(N, tn);
  est.active_blocks_per_cu = 1;
  est.occupancy = 1.0;

  const double cyc_per_us = hw.clock_ghz * 1e3;
  const double l1_bw_bp_us = hw.fast_mem_bw_gbps_per_cu * 1e3;
  const double l2_bw_bp_us = hw.l2_bw_gbps * 1e3;
  const double out_bytes = static_cast<double>(M) * N * 4.0;

  double total_comp_us = 0.0, total_l1_bytes = 0.0, total_pack_bytes = 0.0;
  auto accum_outer_tile = [&](uint64_t count, uint64_t valid_m, uint64_t valid_n) {
    if (count == 0 || valid_m == 0 || valid_n == 0) return;
    const uint64_t n_full = std::min<uint64_t>(wn / step_n, ceil_div(valid_n, step_n));
    const uint64_t rem_valid_n = (valid_n > n_full * step_n) ? (valid_n - n_full * step_n) : 0;
    const uint64_t n_rem1 = ceil_div(rem_valid_n, vl);

    const uint64_t m_full_cap = wm / eff_mr;
    const uint64_t m_full = std::min<uint64_t>(m_full_cap, ceil_div(valid_m, eff_mr));
    const uint64_t covered_m = m_full * eff_mr;
    const uint32_t rem_m = (valid_m > covered_m) ? static_cast<uint32_t>(wm - m_full_cap * eff_mr) : 0u;
    const uint32_t rem_m_eff = (rem_m > 0) ? rem_m : static_cast<uint32_t>(valid_m - covered_m);
    const uint64_t has_rem_m = (valid_m > covered_m && rem_m_eff > 0) ? 1ull : 0ull;

    auto add_strip_group = [&](uint64_t n_cnt, uint32_t nr_cur) {
      if (n_cnt == 0) return;
      const uint32_t nr_elems = nr_cur * vl;
      total_pack_bytes += static_cast<double>(count * n_cnt) * 2.0 * static_cast<double>(K) * nr_elems * elem_bytes;

      auto add_mr = [&](uint64_t m_cnt, uint32_t mr_cur) {
        if (m_cnt == 0) return;
        const double cyc_k = cpu_strip_cycles_per_k(hw, mr_cur, nr_cur, elem_bytes);
        total_comp_us += static_cast<double>(count * n_cnt * m_cnt) * (static_cast<double>(K) * cyc_k) / cyc_per_us;
        const uint32_t regs_used = mr_cur * nr_cur + nr_cur + a_scratch_regs;
        const uint64_t spill_regs = (regs_used > max_regs) ? (regs_used - max_regs) : 0u;
        // Exact register spill traffic: 1 L1 load + 1 L1 store per spilled vec reg per K-step.
        const double spill_bytes = static_cast<double>(spill_regs) * 2.0 * static_cast<double>(vl * 4u) * static_cast<double>(K);
        total_l1_bytes += static_cast<double>(count * n_cnt * m_cnt) *
                          (static_cast<double>(mr_cur + nr_elems) * static_cast<double>(K) * elem_bytes + spill_bytes);
      };
      add_mr(m_full, eff_mr);
      add_mr(has_rem_m, rem_m_eff);
    };
    add_strip_group(n_full, eff_nr_vecs);
    add_strip_group(n_rem1, 1u);
    total_pack_bytes += static_cast<double>(count) * 2.0 * static_cast<double>(valid_m) * static_cast<double>(K) * elem_bytes;
  };

  const uint64_t full_om = M / wm, rem_om = M % wm;
  const uint64_t full_on = N / wn, rem_on = N % wn;
  accum_outer_tile(full_om * full_on, wm, wn);
  if (rem_on > 0) accum_outer_tile(full_om, wm, rem_on);
  if (rem_om > 0) accum_outer_tile(full_on, rem_om, wn);
  if (rem_om > 0 && rem_on > 0) accum_outer_tile(1, rem_om, rem_on);

  const uint64_t outer_tiles = ceil_div(M, wm) * ceil_div(N, wn);
  const uint64_t active_cus = std::min<uint64_t>(std::max<uint64_t>(1, outer_tiles), hw.num_cus);
  est.waves = static_cast<uint32_t>(ceil_div(outer_tiles, active_cus));
  const double par_scale = 1.0 / static_cast<double>(active_cus);

  const double total_epi_us =
      (static_cast<double>(flow.total_vec_flops_per_pt) * outer_tiles) / (hw.vec_flops_per_cycle_per_cu * cyc_per_us) +
      (static_cast<double>(flow.total_sfu_ops_per_pt) * outer_tiles) / (hw.sfu_ops_per_cycle_per_cu * cyc_per_us);
  est.compute_us = (total_comp_us + total_epi_us) * par_scale;

  // Strict 3-level cache inclusion model (L1d -> L2 -> DRAM, zero fitted hit constants).
  const double cold_ab = (static_cast<double>(M) * K + static_cast<double>(K) * N) * elem_bytes;
  const double footprint = cold_ab + out_bytes;
  const double l2_cap = static_cast<double>(hw.l2_bytes);
  const double l1_ws = static_cast<double>(static_cast<uint64_t>(eff_mr) + step_n) * tk * elem_bytes;
  const double t_l1_us = (total_l1_bytes * par_scale) / l1_bw_bp_us;
  const double l1_overflow_us = (l1_ws > static_cast<double>(hw.fast_mem_bytes_per_cu))
      ? ((l1_ws - static_cast<double>(hw.fast_mem_bytes_per_cu)) * static_cast<double>(outer_tiles) * par_scale) / l2_bw_bp_us
      : 0.0;
  const double t_l2_us = ((total_pack_bytes + out_bytes) * par_scale) / l2_bw_bp_us + l1_overflow_us;
  double t_dram_us = 0.0;
  if (footprint <= l2_cap) {
    est.l2_hit_rate = 1.0;
  } else {
    const double dram_bytes = cold_ab + (footprint - l2_cap) + out_bytes;
    est.l2_hit_rate = std::clamp(1.0 - (dram_bytes / std::max(1.0, total_l1_bytes)), 0.0, 1.0);
    t_dram_us = dram_bytes / (active_dram_bw_gbps(hw, active_cus) * 1e3);
  }
  est.memory_us = std::max({t_l1_us, t_l2_us, t_dram_us});

  // Pure Roofline overlap on OoO CPU with hardware stream prefetcher.
  const double core_us = std::max(est.compute_us, est.memory_us);
  est.est_us = core_us + hw.launch_overhead_us;
  if (hw.launch_overhead_us > core_us) est.bottleneck = BottleneckKind::Latency;
  else if (est.compute_us >= est.memory_us) est.bottleneck = BottleneckKind::Compute;
  else est.bottleneck = BottleneckKind::MemoryBw;
  return est;
}

CostEstimate evaluate_cpu_generic(const FlowTrace& flow, const HardwareSpec& hw,
                                  const ScheduleConfig& /*cfg*/) {
  CostEstimate est;
  const uint64_t grid_pts = std::max<uint64_t>(1, flow.grid_points);
  const uint64_t active_cus = std::min<uint64_t>(grid_pts, hw.num_cus);
  est.total_blocks = active_cus;
  est.active_blocks_per_cu = 1;
  est.occupancy = 1.0;
  est.waves = static_cast<uint32_t>(ceil_div(grid_pts, active_cus));
  est.regs_per_thread = 12u + flow.peak_live_scalar_vals +
                        static_cast<uint32_t>(ceil_div(flow.peak_live_tile_elems, std::max(1u, hw.simd_width)));

  const double cyc_per_us = hw.clock_ghz * 1e3;
  const double total_vec_flops = static_cast<double>(flow.total_vec_flops_per_pt + flow.total_reduce_elems_per_pt) * grid_pts;
  const double total_sfu_ops = static_cast<double>(flow.total_sfu_ops_per_pt) * grid_pts;
  est.compute_us = total_vec_flops / (active_cus * hw.vec_flops_per_cycle_per_cu * cyc_per_us) +
                   total_sfu_ops / (active_cus * hw.sfu_ops_per_cycle_per_cu * cyc_per_us);

  // Exact spill L1 traffic when live vector regs exceed architectural registers.
  if (est.regs_per_thread > hw.max_regs_per_thread) {
    const double spill_bytes = static_cast<double>(est.regs_per_thread - hw.max_regs_per_thread) *
                               2.0 * static_cast<double>(hw.simd_width * 4u) * grid_pts;
    est.compute_us += spill_bytes / (hw.fast_mem_bw_gbps_per_cu * 1e3 * active_cus);
  }

  const double raw_bytes = static_cast<double>(flow.total_mem_read_bytes_per_pt + flow.total_mem_write_bytes_per_pt) * grid_pts;
  const double uncoal_bytes = static_cast<double>(flow.uncoalesced_mem_bytes_per_pt) * grid_pts;
  const double amp = uncoalesced_cache_line_amp(flow, hw);
  const double eff_bytes = (raw_bytes - uncoal_bytes) + uncoal_bytes * amp;
  const double footprint = static_cast<double>(std::max<uint64_t>(1, flow.total_global_footprint_bytes));

  if (footprint <= static_cast<double>(hw.fast_mem_bytes_per_cu)) {
    est.l2_hit_rate = 1.0;
    est.memory_us = eff_bytes / (hw.fast_mem_bw_gbps_per_cu * 1e3 * active_cus);
  } else if (footprint <= static_cast<double>(hw.l2_bytes)) {
    est.l2_hit_rate = 1.0;
    est.memory_us = eff_bytes / (hw.l2_bw_gbps * 1e3);
  } else {
    est.l2_hit_rate = (eff_bytes > footprint) ? std::clamp(1.0 - footprint / eff_bytes, 0.0, 1.0) : 0.0;
    const double dram_bytes = eff_bytes * (1.0 - est.l2_hit_rate);
    est.memory_us = std::max(dram_bytes / (active_dram_bw_gbps(hw, active_cus) * 1e3),
                             eff_bytes / (hw.l2_bw_gbps * 1e3));
  }

  const double core_us = std::max(est.compute_us, est.memory_us);
  est.est_us = core_us + hw.launch_overhead_us;
  if (hw.launch_overhead_us > core_us) est.bottleneck = BottleneckKind::Latency;
  else if (est.compute_us >= est.memory_us) est.bottleneck = BottleneckKind::Compute;
  else est.bottleneck = BottleneckKind::MemoryBw;
  return est;
}

}  // namespace

CostEstimate evaluate_cpu_cost(const FlowTrace& flow, const HardwareSpec& hw,
                               const ScheduleConfig& cfg) {
  return flow.has_dot ? evaluate_cpu_dot(flow, hw, cfg) : evaluate_cpu_generic(flow, hw, cfg);
}

}  // namespace tileir::cost_detail
