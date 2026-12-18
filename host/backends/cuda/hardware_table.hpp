#pragma once

import std;

namespace tilefusion::host::detail::cuda {

enum class ArchFamily : std::uint8_t { turing, ampere, ada, hopper, blackwell };

// Architecture-intrinsic specs not exposed by cuDeviceGetAttribute.
// All SKU-level resources (SM count, clocks, bus width, L2/SMEM/regs, grid limits, FP64 ratio)
// are queried dynamically from the driver; Level-1 calibrate() overrides estimates.
// Ratios are dense FP32-accumulate Tensor Core throughput relative to FP32 FMA on full-rate
// silicon; consumer GeForce SKUs with consumer_half_fp32_acc halve FP32-acc Tensor Core rates.
struct ArchSpec {
  int sm;
  ArchFamily family;
  int min_ptx;
  int fp32_lanes_per_sm;
  double tf32_to_vec;   // Dense TF32->FP32 Tensor Core / FP32 FMA (1.0 when unsupported).
  double fp16_to_vec;   // Dense FP16/BF16->FP32 Tensor Core / FP32 FMA.
  double fp8_to_vec;    // Dense FP8->FP32 Tensor Core / FP32 FMA (0.0 when unsupported).
  double llc_bw_ratio;
  double launch_overhead_s;
  std::uint32_t sector_bytes;
  std::uint32_t warp_schedulers_per_sm;
  std::uint32_t max_pipeline_stages;
  std::uint32_t dot_min_m;
  std::uint32_t dot_min_n;
  std::uint32_t dot_min_k;
  bool has_tf32;
  bool has_cp_async;
  bool has_tma;
  bool consumer_half_fp32_acc;
};

// TTN emits architecture-specific targets (sm_90a and newer), not portable PTX
// for the nearest lower SM. Adding a supported SKU/arch is a single row here.
inline constexpr std::array<ArchSpec, 12> kArchTable{{
    // sm   family                 ptx fp32  tf32  fp16   fp8   llc  launch sec sch stg  m   n   k  tf32  async  tma   geforce_half
    {75,  ArchFamily::turing,      65,  64,  1.0,  8.0,  0.0, 4.0, 5e-6, 32, 4, 1, 16, 16, 16, false, false, false, true},
    {80,  ArchFamily::ampere,      70,  64,  8.0, 16.0,  0.0, 4.0, 5e-6, 32, 4, 3, 16, 16, 16, true,  true,  false, false},
    {86,  ArchFamily::ampere,      71, 128,  2.0,  4.0,  0.0, 4.0, 5e-6, 32, 4, 3, 16, 16, 16, true,  true,  false, true},
    {87,  ArchFamily::ampere,      74, 128,  2.0,  4.0,  0.0, 4.0, 5e-6, 32, 4, 3, 16, 16, 16, true,  true,  false, false},
    {89,  ArchFamily::ada,         78, 128,  2.0,  4.0,  8.0, 4.0, 5e-6, 32, 4, 3, 16, 16, 16, true,  true,  false, true},
    {90,  ArchFamily::hopper,      80, 128,  8.0, 16.0, 32.0, 4.0, 5e-6, 32, 4, 4, 16, 16, 16, true,  true,  true,  false},
    {100, ArchFamily::blackwell,   87, 128, 16.0, 32.0, 64.0, 4.0, 5e-6, 32, 4, 4, 16, 16, 16, true,  true,  true,  false},
    {101, ArchFamily::blackwell,   87, 128, 16.0, 32.0, 64.0, 4.0, 5e-6, 32, 4, 4, 16, 16, 16, true,  true,  true,  false},
    {103, ArchFamily::blackwell,   88, 128, 16.0, 32.0, 64.0, 4.0, 5e-6, 32, 4, 4, 16, 16, 16, true,  true,  true,  false},
    {110, ArchFamily::blackwell,   90, 128, 16.0, 32.0, 64.0, 4.0, 5e-6, 32, 4, 4, 16, 16, 16, true,  true,  true,  false},
    {120, ArchFamily::blackwell,   87, 128,  2.0,  4.0,  8.0, 4.0, 5e-6, 32, 4, 4, 16, 16, 16, true,  true,  true,  true},
    {121, ArchFamily::blackwell,   88, 128,  2.0,  4.0,  8.0, 4.0, 5e-6, 32, 4, 4, 16, 16, 16, true,  true,  true,  false},
}};

[[nodiscard]] constexpr const ArchSpec* find_arch(int sm) noexcept {
  for (const auto& entry : kArchTable) {
    if (entry.sm == sm) return &entry;
  }
  return nullptr;
}

[[nodiscard]] inline const ArchSpec& require_arch(int sm) {
  if (const auto* arch = find_arch(sm)) return *arch;
  throw std::runtime_error(std::format("unsupported TTN CUDA target sm_{}", sm));
}

}  // namespace tilefusion::host::detail::cuda
