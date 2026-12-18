#include "cuda_driver.hpp"

namespace tilefusion::host::detail::cuda {
namespace {

// cuDriverGetVersion reports the CUDA API version, not a PTX ISA version.
// CUDA 12.6 skipped a PTX increment; TTN caps its LLVM features at +ptx90.
int driver_ptx(int version) {
  if (version < 11040) throw std::runtime_error("CUDA driver 11.4+ required for graphs and device UUIDs");
  if (version < 12000) return std::min(78, 70 + (version - 11000) / 10);
  if (version < 12060) return 80 + (version - 12000) / 10;
  if (version < 13000) return std::min(88, 85 + (version - 12060) / 10);
  return 90;
}

}  // namespace

int parse_ordinal(std::string_view text) {
  unsigned ordinal;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), ordinal);
  if (error != std::errc{} || end != text.data() + text.size() || !std::in_range<int>(ordinal))
    throw std::invalid_argument("TILEFUSION_CUDA_DEVICE must be a nonnegative decimal ordinal");
  return static_cast<int>(ordinal);
}

int select_ordinal(std::optional<int> request, int visible_count) {
  const int ordinal = request.value_or(0);
  if (ordinal < 0 || ordinal >= visible_count)
    throw std::invalid_argument(std::format("TILEFUSION_CUDA_DEVICE={} but {} CUDA devices visible",
                                            ordinal, visible_count));
  return ordinal;
}

Target probe(int ordinal, int driver_version, CUuuid uuid, const std::function<int(int)>& attribute,
             std::string_view device_name, bool allow_tf32) {
  auto positive = [&](int key) {
    int value = attribute(key);
    if (value <= 0) throw std::runtime_error(std::format("invalid CUDA attribute {}: {}", key, value));
    return value;
  };
  const int major = positive(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
  const int minor = attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
  if (major > 99 || minor < 0 || minor > 9) throw std::runtime_error("invalid CUDA compute capability");
  const int sm = 10 * major + minor;
  const ArchSpec& arch = require_arch(sm);
  const int ptx = driver_ptx(driver_version);
  if (ptx < arch.min_ptx)
    throw std::runtime_error(std::format("sm_{} requires PTX {} but CUDA driver {} supports PTX {}",
                                         sm, arch.min_ptx, driver_version, ptx));
  const int warp = positive(CU_DEVICE_ATTRIBUTE_WARP_SIZE);
  if (warp != 32) throw std::runtime_error("TTN requires a CUDA warp of 32 threads");

  Target target{};
  target.arch = &arch;
  target.uuid = uuid;
  target.max_grid = {
      static_cast<unsigned>(positive(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)),
      static_cast<unsigned>(positive(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)),
      static_cast<unsigned>(positive(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z)),
  };
  target.default_shared = positive(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK);
  const bool tf32 = arch.has_tf32 && allow_tf32;
  auto& h = target.spec;
  h.target = common::HardwareTarget::cuda;
  h.cuda = Profile::CudaInfo{ordinal, sm, driver_version, ptx, tf32};
  h.num_units = positive(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
  h.simd_vl = warp;
  h.max_blocks_per_unit = positive(CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR);
  h.max_warps_per_unit = positive(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR) / warp;
  const int block = std::min(positive(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
                             positive(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X));
  h.max_warps_per_block = block / warp;
  h.warp_schedulers_per_unit = arch.warp_schedulers_per_sm;
  h.max_pipeline_stages = arch.max_pipeline_stages;
  h.reg_per_unit_bytes = 4ull * positive(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR);
  h.reg_per_block_bytes = 4ull * positive(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK);
  h.reg_per_thread_bytes = 255u * sizeof(std::uint32_t);
  h.onchip_per_unit_bytes = positive(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
  h.onchip_budget_bytes = positive(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN);
  if (!h.max_warps_per_block || h.max_warps_per_block > h.max_warps_per_unit ||
      h.reg_per_block_bytes > h.reg_per_unit_bytes ||
      std::cmp_greater(target.default_shared, h.onchip_budget_bytes) ||
      h.onchip_budget_bytes > h.onchip_per_unit_bytes)
    throw std::runtime_error("inconsistent CUDA per-block and per-SM resource limits");
  h.llc_bytes = positive(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE);

  // Level-0 roofline combines live driver clocks/bus width with arch-table precision ratios.
  const double clock = positive(CU_DEVICE_ATTRIBUTE_CLOCK_RATE) * 1e3;
  const double memory = positive(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE) * 1e3;
  const double width = positive(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH) / 8.0;
  const double fp64_ratio =
      1.0 / static_cast<double>(positive(CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO));
  const double tc_scale =
      (arch.consumer_half_fp32_acc && device_name.contains("GeForce")) ? 0.5 : 1.0;
  const double vec = h.num_units * clock * arch.fp32_lanes_per_sm * 2;
  const double fp16_dot = vec * arch.fp16_to_vec * tc_scale;
  const double tf32_dot = tf32 ? std::max(vec, vec * arch.tf32_to_vec * tc_scale) : vec;
  const double fp8_dot = arch.fp8_to_vec > 0 ? vec * arch.fp8_to_vec * tc_scale : 0.0;
  h.clock_hz = clock;
  h.fp64_vec_ratio = fp64_ratio;
  h.peak_vec_flops_s = vec;
  h.peak_dot_flops_s = fp16_dot;
  h.dot_flops = {vec * fp64_ratio, tf32_dot, fp16_dot, fp8_dot};
  h.mem_bw_bytes_s = memory * 2 * width;
  h.launch_overhead_s = arch.launch_overhead_s;
  h.llc_bw_bytes_s = h.mem_bw_bytes_s * arch.llc_bw_ratio;
  h.onchip_bw_per_unit_bytes_s = warp * sizeof(float) * clock;
  h.sector_bytes = arch.sector_bytes;
  h.dot_min_m = arch.dot_min_m;
  h.dot_min_n = arch.dot_min_n;
  h.dot_min_k = arch.dot_min_k;
  h.supports_split_k = true;
  return target;
}

unsigned Target::block_threads(int warps) const {
  if (warps <= 0 || std::cmp_greater(warps, spec.max_warps_per_block))
    throw std::runtime_error(std::format("invalid CUDA block: {} warps (limit {})",
                                         warps, spec.max_warps_per_block));
  return warps * spec.simd_vl;
}

bool Target::needs_optin(int static_bytes, int dynamic_bytes) const {
  const auto total = static_cast<std::int64_t>(static_bytes) + dynamic_bytes;
  if (static_bytes < 0 || dynamic_bytes < 0 || std::cmp_greater(total, spec.onchip_budget_bytes))
    throw std::runtime_error(std::format("invalid CUDA shared memory: {} static + {} dynamic bytes (limit {})",
                                         static_bytes, dynamic_bytes, spec.onchip_budget_bytes));
  return total > default_shared;
}

}  // namespace tilefusion::host::detail::cuda
