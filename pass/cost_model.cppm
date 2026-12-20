export module tileir.pass.cost_model;

import std;
export import tileir.core;
export import tileir.ir;

export namespace tileir {

// Memory access pattern inferred statically from SSA affine strides / tile strides.
enum class AccessPattern : uint8_t {
  Coalesced = 0,
  Broadcast,
  Strided,
  Irregular
};

struct MemAccessFlow {
  uint32_t param_idx = 0;
  bool is_write = false;
  bool is_atomic = false;
  bool is_2d_tile = false;
  bool has_bounds_mask = false;
  DType storage_dtype = DType::F32;
  uint32_t tile_r = 1;
  uint32_t tile_c = 1;
  int32_t inner_stride = 1;
  uint64_t bytes_per_exec = 0;
  AccessPattern pattern = AccessPattern::Coalesced;
};

struct DotFlow {
  uint32_t tile_m = 0;
  uint32_t tile_n = 0;
  uint32_t tile_k = 0;
  DType lhs_storage = DType::F32;
  DType rhs_storage = DType::F32;
  uint64_t flops = 0;
};

// Hierarchical compute/memory flow summary for a region (root MapOp body or nested ForOp).
struct LoopFlow {
  int32_t lb = 0;
  int32_t ub = 1;
  int32_t step = 1;
  uint64_t trip_count = 1;

  uint64_t vec_flops = 0;
  uint64_t sfu_ops = 0;
  uint64_t tensor_flops = 0;
  uint64_t reduce_elems = 0;
  uint32_t sync_count = 0;

  std::vector<DotFlow> dots;
  std::vector<MemAccessFlow> mem_accesses;
  std::vector<LoopFlow> sub_loops;
};

// Pure IR static compute-flow trace (hardware-agnostic, zero op-name assumptions).
struct FlowTrace {
  std::vector<int32_t> grid_dims;
  uint64_t grid_points = 1;

  // Inferred tile & problem geometry (purely from IR shapes & loop bounds)
  uint32_t work_tile_m = 1;
  uint32_t work_tile_n = 1;
  uint64_t problem_m = 0;
  uint64_t problem_n = 0;
  uint64_t problem_k = 0;

  bool has_dot = false;
  bool has_reduce = false;
  bool has_atomic = false;
  bool has_2d_tiles = false;
  DType dot_operand_dtype = DType::F32;

  // O(N) last-use liveness peak pressure
  uint64_t peak_live_tile_elems = 0;
  uint32_t peak_live_scalar_vals = 0;
  uint64_t static_local_bytes = 0;

  // Hierarchical body flow
  LoopFlow body;

  // Aggregated per-grid-point totals (weighted by loop trip counts)
  uint64_t total_vec_flops_per_pt = 0;
  uint64_t total_sfu_ops_per_pt = 0;
  uint64_t total_tensor_flops_per_pt = 0;
  uint64_t total_reduce_elems_per_pt = 0;
  uint64_t total_mem_read_bytes_per_pt = 0;
  uint64_t total_mem_write_bytes_per_pt = 0;
  uint64_t uncoalesced_mem_bytes_per_pt = 0;

  // Unique global memory footprint across all global buffer params (for L2 modeling)
  uint64_t total_global_footprint_bytes = 0;
  uint32_t num_global_params = 0;
};

enum class BottleneckKind : uint8_t {
  Compute = 0,
  MemoryBw,
  Latency,
  Occupancy,
  SmemLimit,
  Spill
};

struct CostEstimate {
  bool feasible = true;
  double est_us = 0.0;
  double compute_us = 0.0;
  double memory_us = 0.0;
  double sync_us = 0.0;
  double occupancy = 1.0;
  uint32_t active_blocks_per_cu = 1;
  uint64_t total_blocks = 1;
  uint32_t waves = 1;
  uint32_t smem_bytes_per_block = 0;
  uint32_t regs_per_thread = 0;
  double l2_hit_rate = 0.0;
  BottleneckKind bottleneck = BottleneckKind::MemoryBw;
};

struct ScheduleResult {
  ScheduleConfig config;
  CostEstimate cost;
};

// O(N) pure IR static compute-flow tracing.
FlowTrace trace_compute_flow(const KernelIR& ir);

// Analytical hardware cost model (< 1 us per candidate).
CostEstimate evaluate_cost(const FlowTrace& flow, const HardwareSpec& hw,
                           const ScheduleConfig& cfg);

// Pruned analytical schedule search over feasible tile/warp/stage/swizzle/split-K configs.
ScheduleResult solve_schedule(const FlowTrace& flow, const HardwareSpec& hw);
ScheduleResult solve_schedule(const KernelIR& ir, const HardwareSpec& hw);

// Cost-driven fusion oracle: compares fused kernel vs sum of unfused producer + consumer.
bool should_fuse_by_cost(const KernelIR& producer, const KernelIR& consumer,
                         const KernelIR& fused, const HardwareSpec& hw);

}  // namespace tileir
