module tileir.pass.cost_model_internal;

import std;

namespace tileir::cost_detail {
namespace {

// Exact discrete SM occupancy matching hardware warp-register and CTA-SMEM allocation granularities.
bool compute_gpu_occupancy(const HardwareSpec& hw, uint32_t warps,
                           uint32_t regs_per_thread, uint64_t smem_bytes,
                           CostEstimate& est) noexcept {
  const uint32_t warp_sz = std::max(1u, hw.simd_width);
  const uint32_t threads_per_block = warps * warp_sz;
  if (threads_per_block > hw.max_threads_per_block) {
    est.feasible = false;
    est.est_us = 1e18;
    est.bottleneck = BottleneckKind::Occupancy;
    return false;
  }
  const uint64_t smem_alloc = align_up_u64(smem_bytes, std::max(1u, hw.smem_alloc_granularity));
  if (smem_alloc > hw.fast_mem_bytes_per_cu) {
    est.feasible = false;
    est.est_us = 1e18;
    est.bottleneck = BottleneckKind::SmemLimit;
    return false;
  }
  if (regs_per_thread > hw.max_regs_per_thread) {
    est.feasible = false;
    est.est_us = 1e18;
    est.bottleneck = BottleneckKind::Spill;
    return false;
  }

  const uint32_t by_thr = hw.max_threads_per_cu / std::max(1u, threads_per_block);
  const uint32_t by_smem = (smem_alloc > 0)
                               ? static_cast<uint32_t>(hw.fast_mem_bytes_per_cu / smem_alloc)
                               : hw.max_blocks_per_cu;
  // Hardware allocates registers in warp-granularity chunks (e.g., 256 regs/warp on sm_80+).
  const uint32_t regs_per_warp_raw = regs_per_thread * warp_sz;
  const uint32_t regs_per_warp_alloc = static_cast<uint32_t>(
      align_up_u64(regs_per_warp_raw, std::max(1u, hw.reg_alloc_granularity)));
  const uint32_t regs_per_cu = hw.reg_file_bytes_per_cu / 4u;
  const uint32_t regs_per_blk = regs_per_warp_alloc * warps;
  const uint32_t by_regs = (regs_per_blk > 0) ? (regs_per_cu / regs_per_blk) : hw.max_blocks_per_cu;

  est.active_blocks_per_cu = std::min({hw.max_blocks_per_cu, by_thr, by_smem, by_regs});
  if (est.active_blocks_per_cu == 0) {
    est.feasible = false;
    est.est_us = 1e18;
    est.bottleneck = BottleneckKind::Occupancy;
    return false;
  }
  est.occupancy = std::min(1.0, static_cast<double>(est.active_blocks_per_cu * threads_per_block) /
                                    static_cast<double>(hw.max_threads_per_cu));
  return true;
}

struct MmaWarpGeom {
  uint32_t wm = 1, wn = 1;
  uint32_t m_atoms = 1, n_atoms = 1, k_atoms = 1;
  uint32_t mma_m = 16, mma_n = 8, mma_k = 16;
  bool is_lowp = false;
};

// Partition CTA tile across warps (preferring up to 4 warps along M, matching layout_assign).
MmaWarpGeom compute_mma_warp_geom(DType operand_dtype, uint32_t tm, uint32_t tn, uint32_t tk,
                                  uint32_t warps) noexcept {
  MmaWarpGeom g;
  g.is_lowp = (operand_dtype == DType::BF16 || operand_dtype == DType::F16);
  g.mma_m = 16u;
  g.mma_n = 8u;
  g.mma_k = g.is_lowp ? 16u : 8u;
  g.wm = 1u;
  g.wn = warps;
  for (uint32_t c : {4u, 2u, 1u}) {
    if (warps % c == 0 && tm % (c * g.mma_m) == 0 && tn % ((warps / c) * g.mma_n) == 0) {
      g.wm = c;
      g.wn = warps / c;
      break;
    }
  }
  g.m_atoms = std::max(1u, (tm / g.wm) / g.mma_m);
  g.n_atoms = std::max(1u, (tn / g.wn) / g.mma_n);
  g.k_atoms = std::max(1u, tk / g.mma_k);
  return g;
}

// Deterministic MMA fragment register lower bound (zero fitted constants).
uint32_t estimate_mma_regs_per_thread(const FlowTrace& flow, const HardwareSpec& hw,
                                      uint32_t tm, uint32_t tn, uint32_t tk,
                                      uint32_t warps, uint32_t stages) noexcept {
  const uint32_t warp_sz = std::max(1u, hw.simd_width);
  const uint32_t threads_per_block = warps * warp_sz;
  const uint32_t acc_regs = static_cast<uint32_t>(
      ceil_div(static_cast<uint64_t>(tm) * tn, threads_per_block));
  const MmaWarpGeom g = compute_mma_warp_geom(flow.dot_operand_dtype, tm, tn, tk, warps);

  // Exact live operand fragment counts from PTX ISA:
  //   - TF32 streams single k-slice with ki/ki+1 ping-pong double buffering (2 * (4*m + 2*n)).
  //   - BF16/F16 preloads k_atoms via ldmatrix (4*m*k + 2*n*k).
  const uint32_t ab_frag_regs = g.is_lowp
      ? ((g.m_atoms * 4u + g.n_atoms * 2u) * g.k_atoms)
      : (2u * (g.m_atoms * 4u + g.n_atoms * 2u));

  // Address/predicate/loop-control live state per thread (exact register slots for base ptrs,
  // smem views, and pipelined stage indices).
  const uint32_t addr_regs = 16u + (stages >= 2 ? 8u : 0u);
  return acc_regs + ab_frag_regs + addr_regs + flow.peak_live_scalar_vals;
}

CostEstimate evaluate_gpu_dot(const FlowTrace& flow, const HardwareSpec& hw,
                              const ScheduleConfig& cfg) {
  CostEstimate est;
  const uint64_t M = std::max<uint64_t>(1, flow.problem_m);
  const uint64_t N = std::max<uint64_t>(1, flow.problem_n);
  const uint64_t K = std::max<uint64_t>(1, flow.problem_k);
  const uint32_t tm = std::max(1u, cfg.tile_m), tn = std::max(1u, cfg.tile_n), tk = std::max(1u, cfg.tile_k);
  const uint32_t stages = std::max(1u, cfg.num_stages);
  const uint32_t warps = std::max(1u, cfg.num_warps);
  const uint32_t split_k = std::max(1u, cfg.split_k);
  const uint32_t group_m = std::max(1u, cfg.group_m);

  const uint64_t blocks_m = ceil_div(M, tm), blocks_n = ceil_div(N, tn);
  est.total_blocks = blocks_m * blocks_n * split_k;

  const uint64_t elem_bytes = dtype_bytes(flow.dot_operand_dtype);
  const uint64_t stage_bytes = (static_cast<uint64_t>(tm) * tk + static_cast<uint64_t>(tk) * tn) * elem_bytes;
  const uint64_t smem_bytes = stage_bytes * stages + flow.static_local_bytes;
  est.smem_bytes_per_block = static_cast<uint32_t>(
      std::min<uint64_t>(smem_bytes, std::numeric_limits<uint32_t>::max()));

  const uint32_t warp_sz = std::max(1u, hw.simd_width);
  const uint32_t acc_regs = static_cast<uint32_t>(
      ceil_div(static_cast<uint64_t>(tm) * tn, warps * warp_sz));
  est.regs_per_thread = estimate_mma_regs_per_thread(flow, hw, tm, tn, tk, warps, stages);
  if (!compute_gpu_occupancy(hw, warps, est.regs_per_thread, smem_bytes, est)) {
    return est;
  }
  if (acc_regs > 64u) {
    est.feasible = false;
    est.est_us = 1e18;
    est.bottleneck = BottleneckKind::Spill;
    return est;
  }

  const uint64_t blocks_on_busiest_cu = ceil_div(est.total_blocks, hw.num_cus);
  est.waves = static_cast<uint32_t>(ceil_div(blocks_on_busiest_cu, est.active_blocks_per_cu));
  const uint64_t active_blocks_chip = std::min<uint64_t>(
      est.total_blocks, static_cast<uint64_t>(hw.num_cus) * est.active_blocks_per_cu);

  // Per-SM hardware throughput (cycles -> microseconds: 1 GHz = 1000 cycles/us).
  const double cyc_per_us = hw.clock_ghz * 1e3;
  const uint32_t scheds = std::max(1u, hw.schedulers_per_cu);
  const MmaWarpGeom geom = compute_mma_warp_geom(flow.dot_operand_dtype, tm, tn, tk, warps);
  const double tc_flops_per_cyc = hw.has_tensor_core
      ? (geom.is_lowp ? hw.tensor_f16_flops_per_cycle_per_cu : hw.tensor_tf32_flops_per_cycle_per_cu)
      : hw.vec_flops_per_cycle_per_cu;

  // Effective CTAs resident on the busiest SM during a wave (avoids overcharging partial waves).
  const uint32_t B = est.active_blocks_per_cu;
  const uint32_t eff_B = static_cast<uint32_t>(std::min<uint64_t>(B, blocks_on_busiest_cu));
  const double b_f = static_cast<double>(eff_B);
  const double total_warps_sm = static_cast<double>(eff_B * warps);
  const double min_warps_hide = static_cast<double>(scheds * 2u);
  const double sched_fill = std::min(1.0, total_warps_sm / min_warps_hide);
  const double post_bar_runnable = (eff_B > 1)
      ? std::min(1.0, static_cast<double>((eff_B - 1) * warps) / static_cast<double>(scheds))
      : 0.0;
  // A single CTA per SM (eff_B=1) serializes sync; eff_B>=2 hides barrier stall with peer CTAs.
  const double bar_hide = (eff_B > 1) ? post_bar_runnable : (1.0 / static_cast<double>(std::max(1u, warps)));

  // Per-K-tile step times on the SM (3-phase pipeline: Prologue + Steady-State + Epilogue).
  const double k_per_blk = static_cast<double>(K) / static_cast<double>(split_k);
  const double n_k = static_cast<double>(ceil_div(static_cast<uint64_t>(k_per_blk), tk));
  const double flops_per_k_tile = 2.0 * static_cast<double>(tm) * tn * tk;
  // CTA global->SMEM write bytes vs warp-level SMEM->reg operand read bytes:
  // each warp independently loads its (tm/wm) rows of A and (tn/wn) cols of B.
  const double cta_ab_bytes_k = static_cast<double>(tm + tn) * tk * static_cast<double>(elem_bytes);
  const double warp_smem_bytes_k =
      (static_cast<double>(geom.wn) * tm + static_cast<double>(geom.wm) * tn) *
      tk * static_cast<double>(elem_bytes);
  const double smem_total_bytes_k = cta_ab_bytes_k + warp_smem_bytes_k;

  // Exact warp-instruction issue counts per CTA per K-tile (1 instr/cycle/scheduler bound).
  const double cp_warp_instrs = static_cast<double>(ceil_div(
      static_cast<uint64_t>(cta_ab_bytes_k), 16ull * warp_sz));
  const uint64_t ld_bytes_per_warp_instr = (geom.is_lowp ? 16ull : 4ull) * warp_sz;
  const double ld_warp_instrs = static_cast<double>(ceil_div(
      static_cast<uint64_t>(warp_smem_bytes_k), ld_bytes_per_warp_instr));
  const double cvt_warp_instrs = geom.is_lowp ? 0.0 : ld_warp_instrs;
  const double mma_warp_instrs = static_cast<double>(warps) * geom.m_atoms * geom.n_atoms * geom.k_atoms;
  const double sync_warp_instrs = static_cast<double>(warps) * 3.0;  // commit_group, wait_group, bar.sync

  const double t_mma_k = (b_f * flops_per_k_tile) / (tc_flops_per_cyc * cyc_per_us * sched_fill);
  const double t_smem_k = (b_f * smem_total_bytes_k) / (hw.fast_mem_bw_gbps_per_cu * 1e3);
  const double t_issue_k =
      (b_f * (cp_warp_instrs + ld_warp_instrs + cvt_warp_instrs + mma_warp_instrs + sync_warp_instrs)) /
      (static_cast<double>(scheds) * cyc_per_us);
  const double t_cp_issue_k = (b_f * cp_warp_instrs) / (static_cast<double>(scheds) * cyc_per_us);
  // Arrival waves across warp schedulers (integer ceiling of warps / schedulers per CTA barrier).
  const double bar_cycles = static_cast<double>(ceil_div(warps, scheds)) * static_cast<double>(hw.fma_latency_cycles);
  const double t_bar_k = (bar_cycles / cyc_per_us) * (1.0 - bar_hide);

  // Full-matrix combinatorial L2 reuse geometry under group_m swizzling (zero fitted hit-rate caps).
  const uint64_t gm = std::min<uint64_t>(group_m, blocks_m);
  const uint64_t wave_n_tiles = std::min<uint64_t>(
      blocks_n, ceil_div(active_blocks_chip, std::max<uint64_t>(1, gm)));
  const uint64_t n_strips = ceil_div(blocks_m, std::max<uint64_t>(1, gm));
  const uint64_t n_n_waves = ceil_div(blocks_n, std::max<uint64_t>(1, wave_n_tiles));
  const double a_total = static_cast<double>(M) * K * static_cast<double>(elem_bytes);
  const double b_total = static_cast<double>(K) * N * static_cast<double>(elem_bytes);
  const double a_panel = static_cast<double>(std::min<uint64_t>(M, gm * tm)) * K * static_cast<double>(elem_bytes);
  const double l2_cap = static_cast<double>(hw.l2_bytes);
  double total_dram_ab = 0.0;
  if (a_total + b_total <= l2_cap) {
    total_dram_ab = a_total + b_total;
  } else {
    const double dram_a = (a_panel <= l2_cap) ? a_total : (a_total * static_cast<double>(n_n_waves));
    double dram_b = b_total;
    if (b_total > l2_cap) {
      dram_b = b_total * static_cast<double>(n_strips);
    } else if (a_panel + b_total > l2_cap && n_strips > 1) {
      const double evicted_b = std::min(b_total, (a_panel + b_total) - l2_cap);
      dram_b = b_total + static_cast<double>(n_strips - 1) * evicted_b;
    }
    total_dram_ab = dram_a + dram_b;
  }
  const double total_raw_ab = static_cast<double>(est.total_blocks) * n_k * cta_ab_bytes_k;
  est.l2_hit_rate = (total_raw_ab > 0.0) ? std::clamp(1.0 - total_dram_ab / total_raw_ab, 0.0, 1.0) : 0.0;

  const double out_bytes = static_cast<double>(M) * N * 4.0 * static_cast<double>(split_k);
  const double active_cus_chip = std::min<double>(static_cast<double>(hw.num_cus),
                                                  static_cast<double>(est.total_blocks));
  const double eff_dram_bw = active_dram_bw_gbps(hw, static_cast<uint64_t>(active_cus_chip));
  const double n_waves = static_cast<double>(est.waves);
  const double chip_dram_ab_k = total_dram_ab / std::max(1.0, n_waves * n_k);
  const double t_dram_k = chip_dram_ab_k / (eff_dram_bw * 1e3);
  const double t_l2_k = (b_f * cta_ab_bytes_k) / ((hw.l2_bw_gbps / static_cast<double>(hw.num_cus)) * 1e3);
  const double t_cp_k = std::max({t_dram_k, t_l2_k, t_cp_issue_k});
  // L2->SMEM (cp.async) and SMEM->Reg (ldmatrix/ld.shared) traverse the same SM MIO/L1-SMEM data path.
  const double t_mem_pipe_k = t_cp_k + t_smem_k;

  // Exact 3-phase pipeline latency per CTA wave.
  const double t_out_us = out_bytes / (eff_dram_bw * 1e3);
  const double epi_scale = static_cast<double>(tm * tn) /
                           static_cast<double>(std::max<uint32_t>(1, flow.work_tile_m * flow.work_tile_n));
  const double t_epi_us =
      b_f * (static_cast<double>(flow.total_vec_flops_per_pt) * epi_scale) / (hw.vec_flops_per_cycle_per_cu * cyc_per_us * sched_fill) +
      b_f * (static_cast<double>(flow.total_sfu_ops_per_pt) * epi_scale) / (hw.sfu_ops_per_cycle_per_cu * cyc_per_us * sched_fill);

  const double t_comp_steady = std::max({t_mma_k, t_mem_pipe_k, t_issue_k, t_bar_k});
  if (stages >= 2 && hw.has_async_copy && n_k >= static_cast<double>(stages)) {
    // First MMA wave waits for stage-0 cp.async; thereafter all n_k K-tiles execute in full
    // (prologue NEVER eliminates MMA tiles!).
    est.compute_us = n_waves * (n_k * std::max({t_mma_k, t_smem_k, t_issue_k}) + t_epi_us / static_cast<double>(split_k));
    est.memory_us = n_waves * (n_k * t_mem_pipe_k) + t_out_us;
    est.sync_us = n_waves * n_k * t_bar_k;
    const double wave_us = std::max(n_k * t_cp_k, t_cp_k + n_k * t_comp_steady) +
                           t_epi_us / static_cast<double>(split_k);
    est.est_us = n_waves * wave_us + t_out_us;
  } else {
    est.compute_us = n_waves * (n_k * std::max({t_mma_k, t_smem_k, t_issue_k}) + t_epi_us / static_cast<double>(split_k));
    est.memory_us = n_waves * (n_k * t_mem_pipe_k) + t_out_us;
    est.sync_us = n_waves * n_k * t_bar_k;
    est.est_us = est.compute_us + est.memory_us + est.sync_us;
  }

  if (split_k > 1) {
    est.est_us += out_bytes / (hw.dram_bw_gbps * 1e3) + hw.launch_overhead_us;
  }
  est.est_us += hw.launch_overhead_us;

  if (hw.launch_overhead_us > (est.est_us - hw.launch_overhead_us)) est.bottleneck = BottleneckKind::Latency;
  else if (est.compute_us >= est.memory_us) est.bottleneck = BottleneckKind::Compute;
  else est.bottleneck = BottleneckKind::MemoryBw;
  return est;
}

CostEstimate evaluate_gpu_generic(const FlowTrace& flow, const HardwareSpec& hw,
                                  const ScheduleConfig& cfg) {
  CostEstimate est;
  const uint64_t grid_pts = std::max<uint64_t>(1, flow.grid_points);
  const uint32_t warps = std::max(1u, cfg.num_warps);
  const uint32_t vec_w = std::max(1u, cfg.vec_width);
  const uint32_t warp_sz = std::max(1u, hw.simd_width);
  const uint32_t threads_per_block = warps * warp_sz;
  const bool is_block_per_pt = (!flow.body.sub_loops.empty() || flow.has_reduce || flow.has_2d_tiles);
  est.total_blocks = is_block_per_pt
                         ? grid_pts
                         : ceil_div(grid_pts, static_cast<uint64_t>(threads_per_block) * vec_w);

  const uint32_t tile_regs = static_cast<uint32_t>(
      ceil_div(flow.peak_live_tile_elems, std::max(1u, threads_per_block)));
  est.regs_per_thread = 12u + flow.peak_live_scalar_vals + tile_regs;
  const uint64_t reduce_smem = (flow.has_reduce || !flow.body.sub_loops.empty())
                                   ? static_cast<uint64_t>(warps) * 16ull
                                   : 0ull;
  const uint64_t smem_bytes = flow.static_local_bytes + reduce_smem;
  est.smem_bytes_per_block = static_cast<uint32_t>(
      std::min<uint64_t>(smem_bytes, std::numeric_limits<uint32_t>::max()));
  if (!compute_gpu_occupancy(hw, warps, est.regs_per_thread, smem_bytes, est)) return est;

  const uint64_t blocks_on_busiest_cu = ceil_div(est.total_blocks, hw.num_cus);
  est.waves = static_cast<uint32_t>(ceil_div(blocks_on_busiest_cu, est.active_blocks_per_cu));
  const uint64_t active_cus = std::min<uint64_t>(est.total_blocks, hw.num_cus);
  const uint32_t eff_B = static_cast<uint32_t>(std::min<uint64_t>(est.active_blocks_per_cu, blocks_on_busiest_cu));
  const uint32_t scheds = std::max(1u, hw.schedulers_per_cu);
  const double active_warps_sm = static_cast<double>(eff_B * warps);
  const double max_warps_sm = static_cast<double>(std::max(1u, hw.max_threads_per_cu / warp_sz));
  const double occ_fill = std::min(1.0, active_warps_sm / max_warps_sm);
  const double sched_fill = std::min(1.0, active_warps_sm / static_cast<double>(scheds));

  const double cyc_per_us = hw.clock_ghz * 1e3;
  const double total_vec_flops = static_cast<double>(flow.total_vec_flops_per_pt + flow.total_reduce_elems_per_pt) * grid_pts;
  const double total_sfu_ops = static_cast<double>(flow.total_sfu_ops_per_pt) * grid_pts;
  est.compute_us = total_vec_flops / (active_cus * hw.vec_flops_per_cycle_per_cu * cyc_per_us * sched_fill) +
                   total_sfu_ops / (active_cus * hw.sfu_ops_per_cycle_per_cu * cyc_per_us * sched_fill);

  const double raw_bytes = static_cast<double>(flow.total_mem_read_bytes_per_pt + flow.total_mem_write_bytes_per_pt) * grid_pts;
  const double uncoal_bytes = static_cast<double>(flow.uncoalesced_mem_bytes_per_pt) * grid_pts;
  const double amp = uncoalesced_cache_line_amp(flow, hw);
  const double eff_bytes = (raw_bytes - uncoal_bytes) + uncoal_bytes * amp;
  const double footprint = static_cast<double>(std::max<uint64_t>(1, flow.total_global_footprint_bytes));
  // For block-per-row/point kernels, intra-CTA reuse distance is the active wave's per-CTA footprint.
  const double active_blocks_chip = static_cast<double>(active_cus * eff_B);
  const double per_pt_footprint = footprint / static_cast<double>(grid_pts);
  const double working_set = is_block_per_pt ? (active_blocks_chip * per_pt_footprint) : footprint;
  est.l2_hit_rate = (eff_bytes > footprint && working_set <= static_cast<double>(hw.l2_bytes))
                        ? std::clamp(1.0 - footprint / eff_bytes, 0.0, 1.0)
                        : 0.0;
  const double dram_bytes = eff_bytes * (1.0 - est.l2_hit_rate);
  const double eff_bw = active_dram_bw_gbps(hw, active_cus) * occ_fill;
  // Exact warp-instruction LSU issue bound: 1 LDG/STG per warp issues (vec_w * 4B * warp_sz) bytes.
  // LSU instruction dispatch precedes the L2/DRAM transfer along the memory path.
  const double lsu_warp_instrs = raw_bytes / static_cast<double>(std::max(1u, vec_w) * 4u * warp_sz);
  const double t_lsu_us = lsu_warp_instrs / (static_cast<double>(active_cus) * static_cast<double>(scheds) *
                                             cyc_per_us * sched_fill);
  est.memory_us = std::max(dram_bytes / (eff_bw * 1e3), eff_bytes / (hw.l2_bw_gbps * 1e3)) + t_lsu_us;

  const uint32_t syncs = flow.body.sync_count + (flow.has_reduce ? 1u : 0u);
  const double bar_cyc = static_cast<double>(ceil_div(warps, scheds)) * static_cast<double>(hw.fma_latency_cycles);
  est.sync_us = (static_cast<double>(blocks_on_busiest_cu * syncs) * bar_cyc) / cyc_per_us;

  // Pure roofline overlap for streaming generic kernels.
  const double core_us = std::max(est.compute_us, est.memory_us);
  est.est_us = core_us + est.sync_us + hw.launch_overhead_us;
  if (hw.launch_overhead_us > core_us) est.bottleneck = BottleneckKind::Latency;
  else if (est.compute_us >= est.memory_us) est.bottleneck = BottleneckKind::Compute;
  else est.bottleneck = BottleneckKind::MemoryBw;
  return est;
}

}  // namespace

CostEstimate evaluate_gpu_cost(const FlowTrace& flow, const HardwareSpec& hw,
                               const ScheduleConfig& cfg) {
  return flow.has_dot ? evaluate_gpu_dot(flow, hw, cfg) : evaluate_gpu_generic(flow, hw, cfg);
}

}  // namespace tileir::cost_detail
