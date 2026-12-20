export module tileir.pass.cost_model_internal;

import std;
export import tileir.pass.cost_model;

export namespace tileir::cost_detail {

inline uint64_t ceil_div(uint64_t a, uint64_t b) noexcept {
  return (b == 0) ? 1 : ((a + b - 1) / b);
}

inline uint64_t align_up_u64(uint64_t x, uint64_t align) noexcept {
  return (align <= 1) ? x : (((x + align - 1) / align) * align);
}

// Physical partial-chip bandwidth scaling: only the fraction of CUs executing CTAs
// issues memory traffic to the shared memory subsystem (zero fitted knee constant).
inline double active_dram_bw_gbps(const HardwareSpec& hw, uint64_t active_cus) noexcept {
  if (hw.num_cus <= 1) return hw.dram_bw_gbps;
  const double frac = std::min(1.0, static_cast<double>(active_cus) / static_cast<double>(hw.num_cus));
  return hw.dram_bw_gbps * frac;
}

// Exact cache-line amplification ratio for uncoalesced/strided element accesses.
inline double uncoalesced_cache_line_amp(const FlowTrace& flow, const HardwareSpec& hw) noexcept {
  const uint64_t line = std::max<uint64_t>(1, hw.cache_line_bytes);
  uint64_t min_elem_bytes = 4;
  for (const auto& ma : flow.body.mem_accesses) {
    if (ma.pattern == AccessPattern::Strided || ma.pattern == AccessPattern::Irregular) {
      min_elem_bytes = std::min<uint64_t>(min_elem_bytes, std::max<uint64_t>(1, dtype_bytes(ma.storage_dtype)));
    }
  }
  return static_cast<double>(line) / static_cast<double>(min_elem_bytes);
}

CostEstimate evaluate_gpu_cost(const FlowTrace& flow, const HardwareSpec& hw,
                               const ScheduleConfig& cfg);

CostEstimate evaluate_cpu_cost(const FlowTrace& flow, const HardwareSpec& hw,
                               const ScheduleConfig& cfg);

}  // namespace tileir::cost_detail
