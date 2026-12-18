#pragma once

#include "tilefusion/common/types.hpp"

#include <cstdint>
#include <optional>

namespace tilefusion::common {

enum class HardwareTarget : std::uint8_t { cpu, cuda, npu };

// Dense matrix (dot) throughput per storage precision in FLOP/s (FP32 accumulate for <=32-bit).
// Zero entries fall back to peak_dot_flops_s / calibrated scaling so minimal profiles remain valid.
struct PrecisionFlops {
  double f64 = 0;
  double f32 = 0;  // Effective f32 dot rate (TF32 on CUDA sm>=80 when enabled, else IEEE f32).
  double f16 = 0;  // FP16 / BF16 dot rate (FP32 accumulate).
  double fp8 = 0;  // FP8 dot rate (FP32 accumulate; 0 when unsupported).

  [[nodiscard]] constexpr double for_dtype(DType dt) const noexcept {
    switch (dt) {
      case DType::f64: return f64;
      case DType::f32: return f32;
      case DType::f16:
      case DType::bf16: return f16;
      case DType::f8e4m3fn:
      case DType::f8e5m2: return fp8;
      default: return f32;
    }
  }
};

// Rates are device totals unless marked per-unit. All times are in seconds.
struct HardwareProfile {
  HardwareTarget target;
  std::uint32_t num_units;  // Physical cores, SMs or AI cores.
  double peak_dot_flops_s = 0;
  double peak_vec_flops_s = 0;
  PrecisionFlops dot_flops{};
  double fp64_vec_ratio = 0.5;  // FP64 / FP32 vector throughput ratio.
  double clock_hz = 0;          // Nominal core / SM frequency (0 = unspecified).
  double mem_bw_bytes_s = 0;
  double launch_overhead_s = 0;

  std::uint64_t llc_bytes = 0;
  double llc_bw_bytes_s = 0;
  std::uint64_t onchip_per_unit_bytes = 0;
  std::uint64_t onchip_budget_bytes = 0;  // Usable by one block.
  double onchip_bw_per_unit_bytes_s = 0;
  std::uint64_t l2_per_unit_bytes = 0;  // Zero when there is no private L2.
  double l2_bw_per_unit_bytes_s = 0;
  std::uint64_t reg_per_unit_bytes = 0;
  std::uint64_t reg_per_block_bytes = 0;   // Hard per-block register file ceiling (0 = per-unit).
  std::uint32_t reg_per_thread_bytes = 0;  // Hard per-thread register ceiling (0 = architectural default).
  std::uint32_t sector_bytes = 0;
  std::uint32_t max_blocks_per_unit = 1;
  std::uint32_t max_warps_per_unit = 1;
  std::uint32_t max_warps_per_block = 0;       // Zero: only the per-unit bound is known.
  std::uint32_t warp_schedulers_per_unit = 0;  // Zero: architectural default.
  std::uint32_t max_pipeline_stages = 0;       // Zero: architectural default.
  std::uint32_t simd_vl = 1;
  std::uint32_t dot_min_m = 1;
  std::uint32_t dot_min_n = 1;
  std::uint32_t dot_min_k = 1;
  std::uint32_t cube_align = 1;
  bool require_pow2 = false;
  bool supports_split_k = true;

  double sustained_compute_eff = 0.78;
  double sustained_mem_eff = 0.75;

  // Level 1 replaces the three estimates together, without modifying the spec.
  struct EffectiveLimits {
    double launch_overhead_s;
    double dot_flops_s;
    double mem_bw_bytes_s;
    PrecisionFlops dot_flops{};  // Optional per-precision calibrated dot rates.
  };
  std::optional<EffectiveLimits> level1 = std::nullopt;

  struct CudaInfo {
    int ordinal, compute_capability, driver_version, ptx_version;
    bool tf32 = false;
  };
  std::optional<CudaInfo> cuda = std::nullopt;

  [[nodiscard]] constexpr EffectiveLimits effective_limits() const noexcept {
    if (level1) return *level1;
    return {launch_overhead_s, peak_dot_flops_s * sustained_compute_eff,
            mem_bw_bytes_s * sustained_mem_eff,
            {dot_flops.f64 * sustained_compute_eff, dot_flops.f32 * sustained_compute_eff,
             dot_flops.f16 * sustained_compute_eff, dot_flops.fp8 * sustained_compute_eff}};
  }

  [[nodiscard]] constexpr double effective_dot_flops(DType dt) const noexcept {
    if (level1) {
      if (const double measured = level1->dot_flops.for_dtype(dt); measured > 0) return measured;
      if (const double spec = dot_flops.for_dtype(dt); spec > 0 && peak_dot_flops_s > 0)
        return level1->dot_flops_s * (spec / peak_dot_flops_s);
      return level1->dot_flops_s;
    }
    const double spec = dot_flops.for_dtype(dt);
    const double peak = spec > 0 ? spec : peak_dot_flops_s;
    return peak * sustained_compute_eff;
  }

  [[nodiscard]] constexpr double effective_vec_flops(DType dt) const noexcept {
    const double base = peak_vec_flops_s * sustained_compute_eff;
    if (dt == DType::f64 && fp64_vec_ratio > 0) return base * fp64_vec_ratio;
    return base;
  }
};

}  // namespace tilefusion::common
