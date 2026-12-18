module tilefusion.cost;
import std;

namespace tilefusion {
namespace {

using common::HardwareProfile;
using common::HardwareTarget;
using std::size_t;

double io_elem_bytes(DType storage) {
  return std::max<double>(1.0, static_cast<double>(dtype_bit_width(storage)) / 8.0);
}

double acc_elem_bytes(DType storage) {
  return storage == DType::f64 ? sizeof(double) : sizeof(float);
}

void validate(const CostProfile& prof, ProblemShape shape, const HardwareProfile& h,
              DType storage) {
  auto limits = h.effective_limits();
  auto positive = [](double rate) { return std::isfinite(rate) && rate > 0; };
  if (!h.num_units || !h.onchip_budget_bytes || !h.max_blocks_per_unit || !h.max_warps_per_unit ||
      !h.dot_min_m || !h.dot_min_n || !h.dot_min_k || !h.simd_vl || !h.cube_align ||
      !positive(limits.mem_bw_bytes_s) || !positive(h.effective_dot_flops(storage)) ||
      !positive(h.effective_vec_flops(storage)) ||
      !std::isfinite(limits.launch_overhead_s) || limits.launch_overhead_s < 0)
    throw std::invalid_argument("invalid effective limits or resource geometry");
  if (prof.n_singleton && shape.n != 1) throw std::invalid_argument("singleton width expected");
  if (!prof.has_reduce && shape.k != 1) throw std::invalid_argument("unexpected reduction axis");
  if (!shape.batch) throw std::invalid_argument("batch must be positive");
  if (prof.n_full_axis && !shape.n) throw std::invalid_argument("empty full-axis binding");
  if (prof.has_reduce && prof.n_full_axis && !shape.k) throw std::invalid_argument("empty reduction axis");
  if (prof.has_bh && shape.n % 2) throw std::invalid_argument("half-width axis requires even width");
}

double tiles(size_t n, size_t b) { return static_cast<double>(n / b + (n % b != 0)); }

// Minimize the input perimeter bm*g + bn*active/g of the concurrent window.
size_t group_m(double active, double rows, double cols, double bm, double bn) {
  if (active <= 1 || rows <= 1) return 1;
  const auto target = std::round(std::sqrt(active * bn / bm));
  return static_cast<size_t>(std::max(std::ceil(active / cols), std::min({rows, active, target})));
}

double sum_tiles(const std::vector<SymTile>& list, double bm, double bn, double bk) {
  double total = 0;
  for (const auto& t : list) total += t.count(bm, bn, bk);
  return total;
}

// Estimate per-block register footprint on GPU and enforce the per-thread hardware ceiling.
// Returns nullopt if live state + MMA/epilogue overhead would spill to local memory.
std::optional<double> gpu_block_reg_bytes(const CostProfile& prof, double accum, size_t warps,
                                          const HardwareProfile& h) {
  const double threads = static_cast<double>(warps) * h.simd_vl;
  const double max_thread_b =
      h.reg_per_thread_bytes ? static_cast<double>(h.reg_per_thread_bytes)
                             : 255.0 * sizeof(std::uint32_t);
  const bool has_epilogue =
      prof.has_reduce && (!prof.outer_vec.empty() || !prof.outer_reads.empty());
  const double dot_regs =
      prof.has_dot ? (8.0 + 16.0 * static_cast<double>(prof.dots.size())) : 0.0;
  const double overhead_regs = 24.0 + dot_regs + (has_epilogue ? 24.0 : 0.0);
  const double per_thread_b = accum / threads + overhead_regs * sizeof(std::uint32_t);
  if (per_thread_b > 0.85 * max_thread_b) return std::nullopt;
  const double aligned_b = std::ceil(per_thread_b / 32.0) * 32.0;
  const double block_bytes = aligned_b * threads;
  if (h.reg_per_block_bytes && block_bytes > static_cast<double>(h.reg_per_block_bytes))
    return std::nullopt;
  return block_bytes;
}

std::optional<Decision> score(const CostProfile& prof, ProblemShape d, const HardwareProfile& h,
                              ScheduleConfig s, DType storage) {
  const bool gpu = h.target == HardwareTarget::cuda;
  const bool tiled_k = prof.has_reduce && !prof.reduce_unit_step;
  const bool contraction = prof.allow_l2_swizzle;
  const auto limits = h.effective_limits();
  if (!s.bm || !s.bn || !s.bk || !s.num_stages || !s.num_warps || !s.split_k ||
      s.num_warps > h.max_warps_per_unit || (!gpu && (s.num_warps != 1 || s.num_stages != 1)) ||
      (gpu && (!std::has_single_bit(s.num_warps) ||
               (h.max_warps_per_block && s.num_warps > h.max_warps_per_block) ||
               (h.max_pipeline_stages && s.num_stages > h.max_pipeline_stages))) ||
      (!tiled_k && s.bk != 1) ||
      (!prof.allow_split_k && s.split_k != 1) ||
      (prof.n_full_axis && s.bn != d.n) || (prof.n_singleton && s.bn != 1))
    return {};
  for (auto b : {s.bm, s.bn, s.bk}) {
    if ((h.require_pow2 && !std::has_single_bit(b)) || (contraction && b % h.cube_align)) return {};
  }
  if (prof.has_dot && (s.bm < h.dot_min_m || s.bk < h.dot_min_k)) return {};
  if (contraction && s.bn < h.dot_min_n) return {};

  const double rows = tiles(d.m, s.bm), cols = tiles(d.n, s.bn);
  const double blocks = double(d.batch) * rows * cols, steps = tiles(d.k, s.bk);
  if (s.split_k > 1 && (s.split_k > steps || !blocks)) return {};
  const double iters = std::ceil(steps / s.split_k);
  const double eff_iters = prof.triangular_reduce ? std::max(1.0, 0.5 * iters) : iters;
  const double bm = s.bm, bn = s.bn, bk = s.bk;
  const double io_b = io_elem_bytes(storage);
  const double acc_b = acc_elem_bytes(storage);

  const double outer_in = sum_tiles(prof.outer_reads, bm, bn, bk);
  const double step_in = sum_tiles(prof.step_reads, bm, bn, bk);
  const double results = sum_tiles(prof.writes, bm, bn, bk);
  const double state = sum_tiles(prof.state_tiles, bm, bn, bk);
  const double scratch = sum_tiles(prof.scratch_tiles, bm, bn, bk);
  const double staged = io_b * (outer_in + step_in * s.num_stages);
  const double accum = acc_b * ((prof.has_reduce ? state : results) + scratch);
  // On GPU tiled reductions, staged step tiles live in SMEM while accumulators live in registers.
  const double smem = (gpu && tiled_k) ? (io_b * step_in * s.num_stages) : (staged + accum);
  if (smem > h.onchip_budget_bytes) return {};

  double resident = 1;
  if (gpu) {
    const double step_reg = prof.dots.size() > 1 ? io_b * step_in : 0.0;
    const double reg_live = tiled_k ? (accum + io_b * outer_in + step_reg) : accum;
    const auto block_reg = gpu_block_reg_bytes(prof, reg_live, s.num_warps, h);
    if (!block_reg) return {};
    resident = std::min(h.max_blocks_per_unit, static_cast<unsigned>(h.max_warps_per_unit / s.num_warps));
    const double smem_occ = tiled_k ? smem : staged;
    if (h.onchip_per_unit_bytes && smem_occ > 0)
      resident = std::min(resident, std::floor(h.onchip_per_unit_bytes / smem_occ));
    if (h.reg_per_unit_bytes && *block_reg > 0)
      resident = std::min(resident, std::floor(h.reg_per_unit_bytes / *block_reg));
    if (!resident) return {};
  }

  const double slots = resident * h.num_units;
  const double total = blocks * s.split_k;
  s.l2_swizzle_group_m =
      contraction ? group_m(std::min(blocks, std::ceil(slots / s.split_k)), rows, cols, bm, bn) : 1;
  PerfEstimate p;
  p.onchip_bytes = staged + accum;
  if (!total) return Decision{s, p};
  p.launch_s = p.total_s = limits.launch_overhead_s;
  p.waves = std::ceil(total / slots);

  const auto padded = [](double x, size_t a) { return std::ceil(x / a) * a; };
  double flops = 0;
  for (const auto& dot : prof.dots) {
    const double dm = padded(dot.m.eval(bm, bn, bk), h.dot_min_m);
    const double dk = padded(dot.k.eval(bm, bn, bk), h.dot_min_k);
    const double dn = padded(dot.n.eval(bm, bn, bk), h.dot_min_n);
    flops += 2.0 * dm * dk * dn * (dot.in_reduce ? eff_iters : 1.0);
  }
  double vec = sum_tiles(prof.outer_vec, bm, bn, bk) +
               sum_tiles(prof.step_vec, bm, bn, bk) * eff_iters;
  // Crossing non-contiguous inner view segments disables scalar hoisting and adds per-lane div/rem.
  if (d.view_inner_align > 0 && prof.has_n_grid && !prof.n_full_axis && s.bn > d.view_inner_align) {
    vec += 6.0 * bm * bn;
  }

  const double dot_rate = h.effective_dot_flops(storage);
  const double vec_rate = h.effective_vec_flops(storage);
  const double cache = 0.75 * h.llc_bytes;
  const double local_bw = h.target == HardwareTarget::cpu && staged > h.onchip_per_unit_bytes &&
                          h.l2_bw_per_unit_bytes_s ? h.l2_bw_per_unit_bytes_s : h.onchip_bw_per_unit_bytes_s;

  const double sector = h.sector_bytes ? static_cast<double>(h.sector_bytes) : (gpu ? 32.0 : 64.0);
  const double min_line = gpu ? std::max(sector, static_cast<double>(h.simd_vl) * io_b) : sector;
  const double eff_bn_run =
      (d.view_inner_align > 0 && prof.has_n_grid && !prof.n_full_axis)
          ? std::min<double>(bn, static_cast<double>(d.view_inner_align))
          : bn;
  const double coal =
      (prof.has_n_grid && !prof.n_full_axis && eff_bn_run * io_b < min_line)
          ? (min_line / (eff_bn_run * io_b))
          : 1.0;
  const double target_warps =
      gpu ? std::min<double>(h.max_warps_per_unit,
                             2.0 * (h.warp_schedulers_per_unit ? h.warp_schedulers_per_unit : 4u))
          : 1.0;
  const double cycle_s = h.clock_hz > 0 ? (1.0 / h.clock_hz) : (gpu ? 1.0 / 1.5e9 : 1.0 / 3.0e9);
  const double warp_sync_ops =
      (gpu && s.num_warps > 1)
          ? (prof.outer_row_reduces + prof.step_row_reduces * eff_iters)
          : 0.0;
  const double sync_per_block =
      warp_sync_ops * 40.0 * static_cast<double>(std::bit_width(s.num_warps - 1)) * cycle_s;
  const double k_step_cycles =
      gpu ? (24.0 + (s.num_warps > target_warps ? 8.0 * (s.num_warps / target_warps) : 0.0)) : 12.0;
  const double k_loop_per_block =
      (tiled_k && eff_iters > 1.0) ? eff_iters * k_step_cycles * cycle_s : 0.0;

  const double eff_bm = rows > 0 ? std::min(bm, double(d.m) / rows) : bm;
  const double eff_bn = cols > 0 ? std::min(bn, double(d.n) / cols) : bn;
  const double eff_bk = (tiled_k && steps > 0) ? std::min(bk, double(d.k) / steps) : bk;
  const double mem_outer_in = sum_tiles(prof.outer_reads, eff_bm, eff_bn, eff_bk);
  const double mem_step_in = sum_tiles(prof.step_reads, eff_bm, eff_bn, eff_bk);
  const double mem_results = sum_tiles(prof.writes, eff_bm, eff_bn, eff_bk);

  // All full waves have identical cost. Evaluate the underfilled tail separately.
  auto wave = [&](double active, double count) {
    if (!active || !count) return;
    const double units = std::min<double>(h.num_units, active);
    const double blocks_per_unit = active / units;
    const double saturation = std::min(1.0, 3 * units / h.num_units);
    const double warp_eff =
        gpu ? std::min(1.0, (blocks_per_unit * s.num_warps + 0.25 * target_warps) /
                                (1.25 * target_warps))
            : 1.0;
    const double outer_bytes = active * io_b * mem_outer_in;
    const double step_total = active * io_b * mem_step_in * eff_iters;
    const double reads = outer_bytes + step_total;
    const double writes = active * io_b * mem_results;
    double dram = reads;
    if (contraction && cache && step_total > 0) {
      const double panels = std::ceil(active / s.split_k);
      const double g = std::min<double>(panels, s.l2_swizzle_group_m);
      const double m = std::min<double>(d.m, bm * g);
      const double n = std::min<double>(d.n, bn * std::ceil(panels / g));
      const double step_bytes = io_b * (m + n) * eff_bk * std::min<double>(active, s.split_k);
      const double unique = std::min(step_total, step_bytes * eff_iters);
      double step_dram = step_total - std::min(1.0, cache / step_bytes) * (step_total - unique);
      const double full = double(d.batch) * io_b * (double(d.m) + d.n) * d.k;
      if (full <= cache) step_dram = std::min(step_dram, full * active / total);
      dram = outer_bytes + step_dram;
    }
    // On CPU, reduction state lives in L1/L2 scratch across tile_reduce steps.
    const double state_io = (!gpu && prof.has_reduce && eff_iters > 1.0)
                                ? active * 2.0 * acc_b * state * (eff_iters - 1.0)
                                : 0.0;
    const double dot_time = blocks_per_unit * h.num_units * flops / (dot_rate * warp_eff);
    const double vec_time = blocks_per_unit * h.num_units * vec / (vec_rate * warp_eff);
    const double mem = (dram + writes) * coal / (limits.mem_bw_bytes_s * saturation * warp_eff);
    const double llc =
        h.llc_bw_bytes_s ? (reads + writes) * coal / (h.llc_bw_bytes_s * saturation * warp_eff) : 0;
    const double local = local_bw ? (reads + writes + state_io) / (units * local_bw) : 0;
    const double io = std::max({mem, llc, local}), compute = dot_time + vec_time;
    const double dispatch = blocks_per_unit * (gpu ? 75.0 : 150.0) * cycle_s;
    const double sync_time = blocks_per_unit * sync_per_block;
    const double k_loop = blocks_per_unit * k_loop_per_block;
    const double eff_s = std::min<double>(s.num_stages, eff_iters);
    const double hide =
        (eff_iters >= 2.0)
            ? (gpu ? (eff_s >= 2.0 ? 1.0 - 1.0 / (2.0 * eff_s - 1.0) : 0.0)
                   : (!prof.step_has_index_view ? 1.0 : 0.0))
            : 0.0;
    const double body =
        hide > 0.0 ? (compute + io - hide * std::min(compute, io) + io / eff_iters) : (compute + io);
    p.total_s += count * (dispatch + sync_time + k_loop + body);
    p.dot_s += count * dot_time;
    p.vec_s += count * vec_time;
    p.mem_s += count * mem;
    p.llc_s += count * llc;
    p.onchip_s += count * local;
    p.dram_bytes += count * (dram + writes);
  };
  wave(slots, std::floor(total / slots));
  wave(std::fmod(total, slots), 1);

  // Split-K needs a second launch, reload of all partials and a final reduction.
  if (s.split_k > 1) {
    const double elements = double(d.m) * d.n;
    const double traffic = elements * (acc_b * s.split_k + io_b);
    const double sum = elements * (s.split_k - 1) / vec_rate;
    const double io = traffic / limits.mem_bw_bytes_s;
    p.launch_s += limits.launch_overhead_s;
    p.vec_s += sum;
    p.mem_s += io;
    p.dram_bytes += traffic;
    p.total_s += limits.launch_overhead_s + sum + io;
  }
  return Decision{s, p};
}

// Hardware-derived legal tile candidates: power-of-two multiples of the physical microtile
// bounded by the target's on-chip/register capacity and precision size.
std::vector<size_t> pool(size_t dim, size_t minimum, size_t alignment, bool pow2, size_t max_tile) {
  std::vector<size_t> result;
  auto b = (minimum + alignment - 1) / alignment * alignment;
  if (pow2) b = std::bit_ceil(b);
  const size_t limit = std::max(b, max_tile);
  do {
    result.push_back(b);
    if (b >= dim) break;
    b *= 2;
  } while (b <= limit);
  return result;
}

}  // namespace

Decision evaluate(const CostProfile& prof, ProblemShape shape, const HardwareProfile& hw,
                  ScheduleConfig candidate, DType storage) {
  validate(prof, shape, hw, storage);
  auto result = score(prof, shape, hw, candidate, storage);
  if (!result) throw std::invalid_argument("infeasible tile or split");
  return *result;
}

std::optional<Decision> try_select_schedule(const CostProfile& prof, ProblemShape d,
                                            const HardwareProfile& h, DType storage) {
  validate(prof, d, h, storage);
  const bool gpu = h.target == HardwareTarget::cuda;
  const bool contraction = prof.allow_l2_swizzle;
  const bool tiled_k = prof.has_reduce && !prof.reduce_unit_step;
  const size_t align = contraction ? h.cube_align : 1;
  const double io_b = io_elem_bytes(storage);
  const double acc_b = acc_elem_bytes(storage);

  const size_t m_min = prof.has_dot ? h.dot_min_m : 1;
  const size_t n_min = prof.n_full_axis ? d.n
                     : prof.n_singleton ? 1
                                        : (contraction ? h.dot_min_n : h.simd_vl);
  const size_t k_min = !tiled_k ? 1 : (prof.has_dot ? h.dot_min_k : h.simd_vl);

  const double budget = static_cast<double>(h.onchip_budget_bytes);
  double acc_budget = budget;
  if (gpu) {
    if (tiled_k) {
      double reg_b = 0;
      if (h.reg_per_unit_bytes) reg_b = static_cast<double>(h.reg_per_unit_bytes);
      if (h.reg_per_block_bytes)
        reg_b = reg_b > 0 ? std::min(reg_b, static_cast<double>(h.reg_per_block_bytes))
                          : static_cast<double>(h.reg_per_block_bytes);
      if (reg_b > 0) acc_budget = reg_b;
    } else {
      if (h.reg_per_unit_bytes) acc_budget = std::min(acc_budget, static_cast<double>(h.reg_per_unit_bytes));
      if (h.reg_per_block_bytes) acc_budget = std::min(acc_budget, static_cast<double>(h.reg_per_block_bytes));
    }
  }
  auto cap = [](double bytes, double elem_b, size_t other_min) -> size_t {
    return static_cast<size_t>(bytes / (elem_b * std::max<size_t>(1, other_min)));
  };
  size_t m_max = cap(acc_budget, acc_b, n_min);
  size_t n_max = cap(acc_budget, acc_b, m_min);
  if (tiled_k) {
    m_max = std::min(m_max, cap(budget, io_b, k_min));
    n_max = std::min(n_max, cap(budget, io_b, k_min));
  }
  const size_t k_max = cap(budget, io_b, std::min(m_min, n_min));

  const auto ms = pool(d.m, m_min, align, h.require_pow2, m_max);
  const auto ns = prof.n_full_axis ? std::vector{d.n}
                : prof.n_singleton ? std::vector<size_t>{1}
                                   : pool(d.n, n_min, align, h.require_pow2, n_max);
  const auto ks = !tiled_k ? std::vector<size_t>{1}
                           : pool(d.k, k_min, align, h.require_pow2, k_max);

  const auto warp_limit = h.max_warps_per_block ? std::min(h.max_warps_per_block, h.max_warps_per_unit)
                                                : h.max_warps_per_unit;
  const size_t stage_cap = h.max_pipeline_stages ? h.max_pipeline_stages : 2u;

  std::optional<Decision> best;
  for (auto m : ms) for (auto n : ns) for (auto k : ks) {
    const double grid_blocks = double(d.batch) * tiles(d.m, m) * tiles(d.n, n);
    const size_t k_steps = static_cast<size_t>(tiles(d.k, k));
    const size_t max_parts =
        (h.supports_split_k && prof.allow_split_k && grid_blocks > 0 &&
         grid_blocks < 0.75 * h.num_units && k_steps > 1)
            ? std::min<size_t>(
                  k_steps,
                  std::bit_floor(std::max<size_t>(
                      1, static_cast<size_t>(std::ceil(2.0 * h.num_units / grid_blocks)))))
            : 1;
    const size_t view_stage_cap = prof.step_has_index_view ? std::min<size_t>(stage_cap, 2u) : stage_cap;
    const auto lanes = prof.n_singleton ? m * k : m * n;
    const auto useful = std::max<size_t>(1, lanes / h.simd_vl);
    const size_t max_w = gpu ? std::bit_floor(std::min<size_t>(warp_limit, useful)) : 1;
    const size_t min_w = gpu ? std::min<size_t>(max_w, prof.has_dot ? 2 : 1) : 1;
    for (size_t warps = min_w; warps <= max_w; warps *= 2) {
      for (size_t parts = 1; parts <= max_parts; parts *= 2) {
        const size_t part_iters = (k_steps + parts - 1) / parts;
        const size_t max_stages =
            (gpu && tiled_k && part_iters > 1) ? std::min<size_t>(view_stage_cap, part_iters) : 1;
        for (size_t stage = 1; stage <= max_stages; ++stage) {
          auto candidate = score(prof, d, h, {m, n, k, warps, stage, parts}, storage);
          if (candidate && (!best || candidate->estimate.total_s < best->estimate.total_s)) best = candidate;
        }
      }
    }
  }
  return best;
}

Decision select_schedule(const CostProfile& prof, ProblemShape d, const HardwareProfile& h,
                         DType storage) {
  auto best = try_select_schedule(prof, d, h, storage);
  if (!best) throw std::invalid_argument("no feasible tiles for the supplied hardware profile");
  return *best;
}

}  // namespace tilefusion
