export module tileir.core.target;

import std;
import tileir.core.types;

export namespace tileir {

enum class BackendKind : uint8_t {
  CpuUjit = 0,
  RefInterp,
  GpuPtx
};

struct TargetProfile {
  BackendKind backend = BackendKind::CpuUjit;
  std::string arch = "x86_64";
  bool has_avx2 = false;
  bool has_avx512 = false;
  bool has_fma = false;
  bool has_f16c = false;
  bool has_gather = false;
  bool has_native_bf16 = false;
  bool force_sse2 = false;
  uint32_t vector_lanes_f32 = 4;
  uint32_t num_vec_regs = 16;
  uint32_t l1d_bytes = 32768;
  uint32_t unroll_factor = 2;
  uint32_t num_threads = 1;
};

struct DotTileShape {
  uint32_t m = 1;
  uint32_t n = 1;
  uint32_t k = 1;

  constexpr bool operator==(const DotTileShape&) const noexcept = default;
};

struct ScheduleConfig {
  // Microkernel / inner tile dimensions (CPU register tile or GPU warp/MMA tile)
  uint32_t tile_m = 1;
  uint32_t tile_n = 1;
  uint32_t tile_k = 1;
  // Outer logical work-block dimensions (MapOp grid block & ForOp step; 0 = keep IR tile)
  uint32_t block_m = 0;
  uint32_t block_n = 0;
  uint32_t block_k = 0;
  uint32_t vec_width = 1;
  uint32_t num_warps = 1;
  uint32_t num_stages = 1;
  uint32_t group_m = 1;
  uint32_t split_k = 1;

  constexpr bool operator==(const ScheduleConfig&) const noexcept = default;
};

// Legal schedule search space declared dynamically by each Backend upon startup
// (based on probed ISA, register file, SMEM/L1d, and codegen microkernel support).
struct ScheduleSpace {
  std::vector<DotTileShape> dot_tiles;   // Legal (tile_m, tile_n, tile_k) for contractions
  std::vector<uint32_t> vec_widths;      // Legal vector widths for elementwise/memory ops
  std::vector<uint32_t> num_warps;       // Legal warp counts per block (CPU: {1})
  std::vector<uint32_t> num_stages;      // Legal software pipeline stages (CPU: {1})
  std::vector<uint32_t> group_m_values;  // Legal 2D L2 swizzle group sizes
  std::vector<uint32_t> split_k_values;  // Legal Split-K factors
};

// Unified physical hardware specification for both CPU and GPU backends.
// Populated dynamically by each backend at startup; decouples CostModel & ScheduleSolver from codegen.
struct HardwareSpec {
  BackendKind backend = BackendKind::CpuUjit;
  std::string name = "generic_cpu";
  uint32_t sm_arch = 0;  // 0 for CPU; 86 (Ampere), 89 (Ada), 120 (Blackwell) for GPU

  // Compute hierarchy
  uint32_t num_cus = 1;                  // CPU cores or GPU SMs
  uint32_t simd_width = 8;               // CPU F32 SIMD lanes or GPU warp size (32)
  uint32_t max_threads_per_cu = 1;       // CPU: 1, GPU: 1536..2048
  uint32_t max_blocks_per_cu = 1;        // CPU: 1, GPU: 16..24
  uint32_t max_threads_per_block = 1;    // CPU: 1, GPU: 1024
  double clock_ghz = 3.2;                // Boost / sustained core clock (GHz)

  // Peak throughput per CU (ops or FLOPs per cycle; 1 FMA = 2 FLOPs)
  double vec_flops_per_cycle_per_cu = 32.0;
  double tensor_f16_flops_per_cycle_per_cu = 32.0;
  double tensor_tf32_flops_per_cycle_per_cu = 32.0;
  double sfu_ops_per_cycle_per_cu = 2.0;

  // Register file & memory hierarchy
  uint32_t reg_file_bytes_per_cu = 512;      // CPU vec regs or GPU 256 KB RF/SM
  uint32_t max_regs_per_thread = 16;         // CPU vec regs or GPU 255 regs/thread
  uint32_t reg_alloc_granularity = 1;        // GPU: 256 regs per warp-group allocation; CPU: 1
  uint32_t smem_alloc_granularity = 64;      // GPU: 256 B CTA SMEM granularity; CPU: 64 B line
  uint32_t schedulers_per_cu = 1;            // CPU: FMA issue ports (2); GPU: warp schedulers (4)
  uint32_t fma_latency_cycles = 4;           // CPU SIMD FMA latency (cycles) for Little's Law
  uint32_t fast_mem_bytes_per_cu = 32768;    // CPU L1d or GPU SMEM/SM
  double fast_mem_bw_gbps_per_cu = 200.0;    // L1d / SMEM bandwidth per CU (GB/s)
  uint64_t l2_bytes = 1024ull * 1024ull;     // Shared L2 cache capacity
  double l2_bw_gbps = 120.0;                 // Aggregate L2 bandwidth (GB/s)
  double dram_bw_gbps = 50.0;                // Aggregate HBM / DDR bandwidth (GB/s)
  uint32_t cache_line_bytes = 64;            // 64 B (CPU) or 128 B (GPU sector/line)

  // Launch & hardware capability flags
  double launch_overhead_us = 0.25;
  bool has_tensor_core = false;
  bool has_async_copy = false;
  bool has_tma = false;

  // Backend-declared legal tile & schedule space
  ScheduleSpace schedule_space;

  constexpr bool is_gpu() const noexcept { return backend == BackendKind::GpuPtx; }

  // Populate legal CPU microkernel tile & vector space from probed SIMD width & register count.
  static void populate_cpu_schedule_space(HardwareSpec& hw) {
    ScheduleSpace& sp = hw.schedule_space;
    sp = {};
    const uint32_t vl = std::max(1u, hw.simd_width);
    sp.vec_widths = {vl};
    sp.num_warps = {1};
    sp.num_stages = {1};
    sp.group_m_values = {1};
    sp.split_k_values = {1};

    if (hw.backend == BackendKind::RefInterp || vl <= 1) {
      sp.dot_tiles = {{1, 1, 1}};
      return;
    }

    // Legal register-blocked microkernel tiles matching tile_dot codegen:
    // N is 1x..4x SIMD width (bounded by available vector registers: acc + nr B + 2 A <= regs).
    std::vector<uint32_t> n_mults = (hw.max_regs_per_thread >= 32)
                                        ? std::vector<uint32_t>{1, 2, 3, 4}
                                        : std::vector<uint32_t>{1, 2};
    std::vector<uint32_t> m_vals = (hw.max_regs_per_thread >= 32)
                                       ? std::vector<uint32_t>{4, 6, 8, 12, 16}
                                       : std::vector<uint32_t>{4, 6, 8};
    for (uint32_t tm : m_vals) {
      for (uint32_t nm : n_mults) {
        const uint32_t tn = vl * nm;
        const uint32_t ab_regs = nm + (hw.max_regs_per_thread >= 32 ? 2u : 1u);
        if (tm * nm + ab_regs > hw.max_regs_per_thread) continue;
        for (uint32_t tk : {32u, 64u, 128u}) {
          sp.dot_tiles.push_back(DotTileShape{tm, tn, tk});
        }
      }
    }
    if (sp.dot_tiles.empty()) sp.dot_tiles.push_back(DotTileShape{4, vl, 32});
  }

  // Populate legal GPU CTA tile / warp / pipeline / swizzle / Split-K space from probed SM specs.
  static void populate_gpu_schedule_space(HardwareSpec& hw) {
    ScheduleSpace& sp = hw.schedule_space;
    sp = {};
    sp.vec_widths = {1, 2, 4};
    sp.num_warps = {1, 2, 4, 8};
    sp.num_stages = hw.has_async_copy ? std::vector<uint32_t>{2, 3, 4} : std::vector<uint32_t>{1};
    sp.group_m_values = {1, 4, 8};
    sp.split_k_values = {1, 2, 4, 8};

    // Legal MMA-aligned CTA tile shapes (multiples of 16x8x16 warp MMA atoms).
    const std::array<std::pair<uint32_t, uint32_t>, 6> kBaseMN = {{
        {64, 64}, {64, 128}, {128, 64}, {128, 128}, {128, 256}, {256, 128}
    }};
    for (auto [tm, tn] : kBaseMN) {
      for (uint32_t tk : {16u, 32u, 64u}) {
        // Prune shapes that cannot even fit 1 stage of FP16 in probed SMEM.
        const uint64_t min_stage_bytes = (static_cast<uint64_t>(tm) * tk +
                                          static_cast<uint64_t>(tk) * tn) * 2ull;
        if (min_stage_bytes <= hw.fast_mem_bytes_per_cu) {
          sp.dot_tiles.push_back(DotTileShape{tm, tn, tk});
        }
      }
    }
  }

  static HardwareSpec from_target(const TargetProfile& tp) {
    HardwareSpec hw;
    hw.backend = tp.backend;
    hw.name = tp.arch + (tp.has_avx512 ? "_avx512" : (tp.has_avx2 ? "_avx2" : "_sse2"));
    hw.sm_arch = 0;
    hw.num_cus = std::max(1u, tp.num_threads);
    hw.simd_width = std::max(1u, tp.vector_lanes_f32);
    hw.max_threads_per_cu = 1;
    hw.max_blocks_per_cu = 1;
    hw.max_threads_per_block = 1;
    hw.clock_ghz = 3.2;
    const double fma_factor = tp.has_fma ? 4.0 : 2.0;  // 2 FMA ports * 2 FLOPs
    hw.vec_flops_per_cycle_per_cu = static_cast<double>(hw.simd_width) * fma_factor;
    hw.tensor_f16_flops_per_cycle_per_cu = hw.vec_flops_per_cycle_per_cu;
    hw.tensor_tf32_flops_per_cycle_per_cu = hw.vec_flops_per_cycle_per_cu;
    hw.sfu_ops_per_cycle_per_cu = std::max(1.0, static_cast<double>(hw.simd_width) * 0.25);
    hw.reg_file_bytes_per_cu = tp.num_vec_regs * hw.simd_width * 4u;
    hw.max_regs_per_thread = std::max(1u, tp.num_vec_regs);
    hw.reg_alloc_granularity = 1;
    hw.smem_alloc_granularity = 64;
    hw.schedulers_per_cu = tp.has_fma ? 2u : 1u;  // FMA / load execution ports per core
    hw.fma_latency_cycles = 4;
    hw.fast_mem_bytes_per_cu = std::max(16384u, tp.l1d_bytes);
    hw.fast_mem_bw_gbps_per_cu = static_cast<double>(hw.simd_width) * 8.0 * hw.clock_ghz;
    hw.l2_bytes = 1024ull * 1024ull * static_cast<uint64_t>(hw.num_cus);
    hw.l2_bw_gbps = 48.0 * static_cast<double>(hw.num_cus);
    hw.dram_bw_gbps = std::min(64.0, 16.0 * static_cast<double>(hw.num_cus));
    hw.cache_line_bytes = 64;
    hw.launch_overhead_us = 0.05;
    hw.has_tensor_core = false;
    hw.has_async_copy = false;
    hw.has_tma = false;
    populate_cpu_schedule_space(hw);
    return hw;
  }

  static HardwareSpec default_cpu() {
    TargetProfile tp;
    tp.has_avx2 = true;
    tp.has_fma = true;
    tp.vector_lanes_f32 = 8;
    tp.num_vec_regs = 16;
    tp.l1d_bytes = 32768;
    tp.num_threads = 1;
    return from_target(tp);
  }

  // Construct GPU HardwareSpec from dynamically probed CUDA Driver attributes.
  static HardwareSpec from_gpu_probe(std::string dev_name, uint32_t sm_arch, uint32_t sm_count,
                                     double clock_ghz, uint32_t smem_per_sm_bytes,
                                     uint32_t reg_file_per_sm_bytes, uint64_t l2_bytes,
                                     double dram_bw_gbps, uint32_t max_threads_per_sm = 1536,
                                     uint32_t max_blocks_per_sm = 24) {
    HardwareSpec hw;
    hw.backend = BackendKind::GpuPtx;
    hw.name = std::move(dev_name);
    hw.sm_arch = sm_arch;
    hw.num_cus = std::max(1u, sm_count);
    hw.simd_width = 32;
    hw.max_threads_per_cu = max_threads_per_sm;
    hw.max_blocks_per_cu = max_blocks_per_sm;
    hw.max_threads_per_block = 1024;
    hw.clock_ghz = clock_ghz;
    hw.vec_flops_per_cycle_per_cu = 256.0;
    // Dense SM Tensor Core throughput (FLOPs/cycle/SM) from PTX/CUDA architecture manuals:
    //   sm_80 (GA100): 1024 BF16 / 512 TF32; sm_86/89 (GA10x/Ada): 512 BF16 / 256 TF32.
    hw.tensor_f16_flops_per_cycle_per_cu = (sm_arch == 80) ? 1024.0 : ((sm_arch >= 86) ? 512.0 : 256.0);
    hw.tensor_tf32_flops_per_cycle_per_cu = (sm_arch == 80) ? 512.0 : 256.0;
    hw.sfu_ops_per_cycle_per_cu = 16.0;
    hw.reg_file_bytes_per_cu = reg_file_per_sm_bytes;
    hw.max_regs_per_thread = 255;
    hw.reg_alloc_granularity = 256;   // 256 regs per warp allocation on Ampere/Ada/Hopper
    hw.smem_alloc_granularity = 256;  // 256 B SMEM allocation granularity per CTA
    hw.schedulers_per_cu = 4;         // 4 warp schedulers (sub-partitions) per SM
    hw.fma_latency_cycles = 4;
    hw.fast_mem_bytes_per_cu = smem_per_sm_bytes;
    hw.fast_mem_bw_gbps_per_cu = 128.0 * clock_ghz;
    hw.l2_bytes = l2_bytes;
    hw.l2_bw_gbps = dram_bw_gbps * 4.5;
    hw.dram_bw_gbps = dram_bw_gbps;
    hw.cache_line_bytes = 128;
    hw.launch_overhead_us = (sm_arch >= 100) ? 2.8 : ((sm_arch >= 89) ? 3.0 : 3.5);
    hw.has_tensor_core = (sm_arch >= 70);
    hw.has_async_copy = (sm_arch >= 80);
    hw.has_tma = (sm_arch >= 90);
    populate_gpu_schedule_space(hw);
    return hw;
  }

  // Offline / cross-compilation GPU profiles (used when targeting a GPU without local CUDA device)
  static HardwareSpec rtx_3090() {
    auto hw = from_gpu_probe("rtx_3090_sm86", 86, 82, 1.695, 102400, 262144,
                             6ull * 1024ull * 1024ull, 936.0, 1536, 16);
    hw.l2_bw_gbps = 2600.0;
    return hw;
  }

  static HardwareSpec rtx_4090() {
    auto hw = from_gpu_probe("rtx_4090_sm89", 89, 128, 2.52, 102400, 262144,
                             72ull * 1024ull * 1024ull, 1008.0, 1536, 24);
    hw.l2_bw_gbps = 5500.0;
    return hw;
  }

  static HardwareSpec rtx_5090() {
    auto hw = from_gpu_probe("rtx_5090_sm120", 120, 170, 2.41, 102400, 262144,
                             96ull * 1024ull * 1024ull, 1792.0, 1536, 24);
    hw.l2_bw_gbps = 7500.0;
    return hw;
  }
};

}  // namespace tileir
