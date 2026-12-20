export module tileir.backend.cuda_ptx.ir;

import std;
export import tileir.core;
export import tileir.ir.op;
export import tileir.ir.kernel;
export import tileir.backend.cuda_ptx.layout;
export import tileir.backend.cuda_ptx.arch;

export namespace tileir::cuda {

using GpuValId = uint32_t;
using GpuOpId = uint32_t;
using GpuRegId = uint32_t;
using GpuSmemId = uint32_t;

inline constexpr GpuValId kInvalidGpuVal = std::numeric_limits<uint32_t>::max();
inline constexpr GpuOpId kInvalidGpuOp = std::numeric_limits<uint32_t>::max();
inline constexpr GpuRegId kInvalidGpuReg = std::numeric_limits<uint32_t>::max();
inline constexpr GpuSmemId kInvalidSmem = std::numeric_limits<uint32_t>::max();

struct GpuValue {
  GpuValId id = kInvalidGpuVal;
  DType dtype = DType::F32;
  DType storage_dtype = DType::F32;
  Shape shape;
  GpuLayout layout = ScalarLayout{};
  GpuOpId def_op = kInvalidGpuOp;
  GpuRegId parent_region = kInvalidGpuReg;

  bool is_tile() const noexcept { return shape.size() == 2; }
};

struct GpuRegion {
  GpuRegId id = 0;
  GpuRegId parent = kInvalidGpuReg;
  std::vector<GpuOpId> ops;
};

struct GpuBlockIdOp {
  uint32_t dim = 0;
  int32_t scale = 1;
  int32_t logical_dim = -1;  // original MapOp dim index for N-D per-thread grids
  GpuValId output = kInvalidGpuVal;
};

struct GpuThreadIdOp {
  uint32_t dim = 0;
  GpuValId output = kInvalidGpuVal;
};

struct GpuSwizzledBlockIdOp {
  uint32_t group_m = 1;
  uint32_t grid_m = 1;
  uint32_t grid_n = 1;
  GpuValId out_pid_m = kInvalidGpuVal;
  GpuValId out_pid_n = kInvalidGpuVal;
};

struct GpuForOp {
  int32_t lb = 0;
  int32_t ub = 0;
  int32_t step = 1;
  GpuValId ub_val = kInvalidGpuVal;
  uint32_t num_stages = 1;
  bool coop_stride = false;  // true if CTA threads cooperatively stride across [lb, ub)
  uint32_t vec_width = 1;    // decided by GpuVectorizePass (e.g., 4 for 128-bit v4.f32)
  SmallVec<GpuValId, 4> init_args;
  SmallVec<GpuValId, 4> iter_args;
  SmallVec<GpuValId, 4> outputs;
  GpuValId iv = kInvalidGpuVal;
  GpuRegId body = kInvalidGpuReg;
};

struct GpuIfOp {
  GpuValId cond = kInvalidGpuVal;
  GpuRegId then_body = kInvalidGpuReg;
  GpuRegId else_body = kInvalidGpuReg;
};

struct GpuYieldOp {
  SmallVec<GpuValId, 4> values;
};

struct GpuConstF32Op {
  float value = 0.0f;
  int32_t scalar_idx = -1;
  Shape tile_shape;
  GpuValId output = kInvalidGpuVal;
};

struct GpuConstI32Op {
  int32_t value = 0;
  int32_t scalar_idx = -1;
  Shape tile_shape;
  int32_t step_r = 0;
  int32_t step_c = 0;
  GpuValId output = kInvalidGpuVal;
};

struct GpuGlobalLoadOp {
  uint32_t param_idx = 0;
  Shape tile_shape;
  Strides strides;
  GpuValId offset_val = kInvalidGpuVal;
  GpuValId coord_r = kInvalidGpuVal;
  GpuValId coord_c = kInvalidGpuVal;
  GpuValId bound_r = kInvalidGpuVal;
  GpuValId bound_c = kInvalidGpuVal;
  GpuValId mask_val = kInvalidGpuVal;
  GpuValId pad_val = kInvalidGpuVal;
  int32_t static_bound_r = -1;
  int32_t static_bound_c = -1;
  uint32_t vec_width = 1;
  bool coord_addr = false;
  GpuValId output = kInvalidGpuVal;
};

struct GpuGlobalStoreOp {
  uint32_t param_idx = 0;
  GpuValId value = kInvalidGpuVal;
  Shape tile_shape;
  Strides strides;
  GpuValId offset_val = kInvalidGpuVal;
  GpuValId coord_r = kInvalidGpuVal;
  GpuValId coord_c = kInvalidGpuVal;
  GpuValId bound_r = kInvalidGpuVal;
  GpuValId bound_c = kInvalidGpuVal;
  GpuValId mask_val = kInvalidGpuVal;
  int32_t static_bound_r = -1;
  int32_t static_bound_c = -1;
  uint32_t vec_width = 1;
  bool coord_addr = false;
};

struct GpuAtomicRmwOp {
  AtomicOp op = AtomicOp::Add;
  uint32_t param_idx = 0;
  GpuValId offset_val = kInvalidGpuVal;
  GpuValId value = kInvalidGpuVal;
  GpuValId mask_val = kInvalidGpuVal;
};

struct GpuSmemAllocOp {
  GpuSmemId smem_id = kInvalidSmem;
  DType elem_dtype = DType::F32;
  Shape tile_shape;
  uint32_t stage_count = 1;
  uint32_t alignment = 128;
  uint64_t offset_bytes = 0;
  uint64_t bytes_per_stage = 0;
  SharedLayout layout;
  GpuValId output = kInvalidGpuVal;
};

struct GpuSmemViewOp {
  GpuValId alloc = kInvalidGpuVal;
  GpuValId stage_val = kInvalidGpuVal;
  uint32_t row_off = 0;
  uint32_t col_off = 0;
  Shape shape;
  GpuValId output = kInvalidGpuVal;
};

struct GpuSmemLoadOp {
  GpuValId view = kInvalidGpuVal;
  bool use_ldmatrix = false;
  bool is_transposed = false;
  GpuValId output = kInvalidGpuVal;
};

struct GpuSmemStoreOp {
  GpuValId view = kInvalidGpuVal;
  GpuValId value = kInvalidGpuVal;
};

struct GpuAsyncCopyOp {
  uint32_t param_idx = 0;
  GpuValId smem_view = kInvalidGpuVal;
  Shape tile_shape;
  Strides strides;
  GpuValId offset_val = kInvalidGpuVal;
  GpuValId coord_r = kInvalidGpuVal;
  GpuValId coord_c = kInvalidGpuVal;
  GpuValId bound_r = kInvalidGpuVal;
  GpuValId bound_c = kInvalidGpuVal;
  GpuValId mask_val = kInvalidGpuVal;
  GpuValId pad_val = kInvalidGpuVal;
  int32_t static_bound_r = -1;
  int32_t static_bound_c = -1;
  uint32_t vec_bytes = 16;
  bool coord_addr = false;
  bool pred_free = false;  // proven always in-bounds by interval loop peeling
};

struct GpuAsyncCommitOp {};

struct GpuAsyncWaitOp {
  uint32_t pending_groups = 0;
};

struct GpuBarrierOp {
  Scope scope = Scope::Block;
};

struct GpuConvertLayoutOp {
  GpuValId input = kInvalidGpuVal;
  GpuLayout target_layout = ScalarLayout{};
  GpuValId output = kInvalidGpuVal;
};

struct GpuMmaOp {
  GpuValId lhs = kInvalidGpuVal;
  GpuValId rhs = kInvalidGpuVal;
  GpuValId acc = kInvalidGpuVal;
  bool trans_a = false;
  bool trans_b = false;
  uint32_t atom_m = 16;
  uint32_t atom_n = 8;
  uint32_t atom_k = 16;
  bool use_tensor_core = false;
  DType operand_dtype = DType::F32;
  GpuValId output = kInvalidGpuVal;
};

struct GpuWarpReduceOp {
  ReduceOp op = ReduceOp::Sum;
  GpuValId input = kInvalidGpuVal;
  int32_t axis = -1;
  GpuValId output = kInvalidGpuVal;
};

struct GpuBlockReduceOp {
  ReduceOp op = ReduceOp::Sum;
  GpuValId input = kInvalidGpuVal;
  int32_t axis = -1;
  GpuValId output = kInvalidGpuVal;
};

struct GpuElemOp {
  ElemOp op = ElemOp::Add;
  SmallVec<GpuValId, 3> inputs;
  GpuValId output = kInvalidGpuVal;
};

struct GpuIntElemOp {
  IntOp op = IntOp::Add;
  SmallVec<GpuValId, 3> inputs;
  GpuValId output = kInvalidGpuVal;
};

struct GpuCastOp {
  CastOp op = CastOp::FpToSi;
  GpuValId input = kInvalidGpuVal;
  GpuValId output = kInvalidGpuVal;
};

using GpuOpPayload = std::variant<
    GpuBlockIdOp, GpuThreadIdOp, GpuSwizzledBlockIdOp,
    GpuForOp, GpuIfOp, GpuYieldOp, GpuConstF32Op, GpuConstI32Op,
    GpuGlobalLoadOp, GpuGlobalStoreOp, GpuAtomicRmwOp,
    GpuSmemAllocOp, GpuSmemViewOp, GpuSmemLoadOp, GpuSmemStoreOp,
    GpuAsyncCopyOp, GpuAsyncCommitOp, GpuAsyncWaitOp, GpuBarrierOp,
    GpuConvertLayoutOp, GpuMmaOp, GpuWarpReduceOp, GpuBlockReduceOp,
    GpuElemOp, GpuIntElemOp, GpuCastOp>;

struct GpuOp {
  GpuOpId id = kInvalidGpuOp;
  GpuRegId parent_region = kInvalidGpuReg;
  bool erased = false;
  GpuOpPayload payload = GpuBarrierOp{};

  template <typename T>
  bool is() const noexcept { return std::holds_alternative<T>(payload); }
  template <typename T>
  T& as() { return std::get<T>(payload); }
  template <typename T>
  const T& as() const { return std::get<T>(payload); }
};

enum class GpuExecMode : uint8_t { PerThreadGrid = 0, CoopBlock = 1, TileMma = 2 };

struct GpuIR {
  std::string name;
  std::vector<BufferParam> params;
  std::vector<std::string> scalar_names;
  ShapeSpec launch_grid;
  uint32_t num_warps = 4;
  uint32_t num_stages = 1;
  uint32_t group_m = 1;
  uint32_t block_m = 0;
  uint32_t block_n = 0;
  uint32_t block_k = 0;
  uint32_t vec_width = 1;
  uint32_t flat_vec_width = 1;  // decided by GpuVectorizePass for contiguous PerThreadGrid
  GpuExecMode exec_mode = GpuExecMode::PerThreadGrid;
  uint32_t grid_x = 1, grid_y = 1, grid_z = 1;
  uint32_t block_x = 128, block_y = 1, block_z = 1;
  uint32_t dynamic_smem_bytes = 0;
  bool needs_extended_smem = false;
  bool has_dot = false;
  bool has_reduce = false;
  bool uses_tensor_core = false;
  std::optional<ScheduleConfig> schedule;

  std::vector<GpuValue> values;
  std::vector<GpuOp> ops;
  std::vector<GpuRegion> regions;
  GpuRegId root_region = 0;

  GpuIR() { regions.push_back(GpuRegion{0, kInvalidGpuReg, {}}); }

  GpuValId create_value(DType dt, DType storage_dt, Shape sh, GpuLayout layout,
                        GpuOpId def_op, GpuRegId parent_reg) {
    GpuValId id = static_cast<GpuValId>(values.size());
    values.push_back(GpuValue{id, dt, storage_dt, std::move(sh), std::move(layout),
                              def_op, parent_reg});
    return id;
  }

  GpuRegId create_region(GpuRegId parent) {
    GpuRegId rid = static_cast<GpuRegId>(regions.size());
    regions.push_back(GpuRegion{rid, parent, {}});
    return rid;
  }

  GpuOpId append_op(GpuRegId reg, GpuOpPayload payload) {
    GpuOpId oid = static_cast<GpuOpId>(ops.size());
    ops.push_back(GpuOp{oid, reg, false, std::move(payload)});
    regions[reg].ops.push_back(oid);
    return oid;
  }

  Result<void> verify() const;
  std::string dump() const;
};

template <typename Fn>
void for_each_gpu_use_mut(GpuOp& op, Fn&& fn) {
  auto v = [&](GpuValId& x) { if (x != kInvalidGpuVal) fn(x); };
  std::visit([&](auto& p) {
    using T = std::decay_t<decltype(p)>;
    if constexpr (std::is_same_v<T, GpuForOp>) {
      v(p.ub_val);
      for (GpuValId& a : p.init_args) v(a);
    } else if constexpr (std::is_same_v<T, GpuIfOp>) {
      v(p.cond);
    } else if constexpr (std::is_same_v<T, GpuYieldOp>) {
      for (GpuValId& a : p.values) v(a);
    } else if constexpr (std::is_same_v<T, GpuGlobalLoadOp>) {
      v(p.offset_val); v(p.coord_r); v(p.coord_c);
      v(p.bound_r); v(p.bound_c); v(p.mask_val); v(p.pad_val);
    } else if constexpr (std::is_same_v<T, GpuGlobalStoreOp>) {
      v(p.value); v(p.offset_val); v(p.coord_r); v(p.coord_c);
      v(p.bound_r); v(p.bound_c); v(p.mask_val);
    } else if constexpr (std::is_same_v<T, GpuAtomicRmwOp>) {
      v(p.offset_val); v(p.value); v(p.mask_val);
    } else if constexpr (std::is_same_v<T, GpuSmemViewOp>) {
      v(p.alloc); v(p.stage_val);
    } else if constexpr (std::is_same_v<T, GpuSmemLoadOp>) {
      v(p.view);
    } else if constexpr (std::is_same_v<T, GpuSmemStoreOp>) {
      v(p.view); v(p.value);
    } else if constexpr (std::is_same_v<T, GpuAsyncCopyOp>) {
      v(p.smem_view); v(p.offset_val); v(p.coord_r); v(p.coord_c);
      v(p.bound_r); v(p.bound_c); v(p.mask_val); v(p.pad_val);
    } else if constexpr (std::is_same_v<T, GpuConvertLayoutOp>) {
      v(p.input);
    } else if constexpr (std::is_same_v<T, GpuMmaOp>) {
      v(p.lhs); v(p.rhs); v(p.acc);
    } else if constexpr (std::is_same_v<T, GpuWarpReduceOp> ||
                         std::is_same_v<T, GpuBlockReduceOp>) {
      v(p.input);
    } else if constexpr (std::is_same_v<T, GpuElemOp> || std::is_same_v<T, GpuIntElemOp>) {
      for (GpuValId& a : p.inputs) v(a);
    } else if constexpr (std::is_same_v<T, GpuCastOp>) {
      v(p.input);
    }
  }, op.payload);
}

template <typename Fn>
void for_each_gpu_use(const GpuOp& op, Fn&& fn) {
  for_each_gpu_use_mut(const_cast<GpuOp&>(op), [&](GpuValId& x) { fn(static_cast<GpuValId>(x)); });
}

template <typename Fn>
void for_each_gpu_def_mut(GpuOp& op, Fn&& fn) {
  auto v = [&](GpuValId& x) { if (x != kInvalidGpuVal) fn(x); };
  std::visit([&](auto& p) {
    using T = std::decay_t<decltype(p)>;
    if constexpr (std::is_same_v<T, GpuSwizzledBlockIdOp>) {
      v(p.out_pid_m); v(p.out_pid_n);
    } else if constexpr (std::is_same_v<T, GpuForOp>) {
      v(p.iv);
      for (GpuValId& a : p.iter_args) v(a);
      for (GpuValId& a : p.outputs) v(a);
    } else if constexpr (std::is_same_v<T, GpuBlockIdOp> || std::is_same_v<T, GpuThreadIdOp> ||
                         std::is_same_v<T, GpuConstF32Op> || std::is_same_v<T, GpuConstI32Op> ||
                         std::is_same_v<T, GpuGlobalLoadOp> || std::is_same_v<T, GpuSmemAllocOp> ||
                         std::is_same_v<T, GpuSmemViewOp> || std::is_same_v<T, GpuSmemLoadOp> ||
                         std::is_same_v<T, GpuConvertLayoutOp> || std::is_same_v<T, GpuMmaOp> ||
                         std::is_same_v<T, GpuWarpReduceOp> || std::is_same_v<T, GpuBlockReduceOp> ||
                         std::is_same_v<T, GpuElemOp> || std::is_same_v<T, GpuIntElemOp> ||
                         std::is_same_v<T, GpuCastOp>) {
      v(p.output);
    }
  }, op.payload);
}

template <typename Fn>
void for_each_gpu_def(const GpuOp& op, Fn&& fn) {
  for_each_gpu_def_mut(const_cast<GpuOp&>(op), [&](GpuValId& x) { fn(static_cast<GpuValId>(x)); });
}

// Shared GpuIR analysis & cloning utilities (backends/cuda_ptx/gpu_clone.cpp)
std::optional<int32_t> gpu_const_i32_of(const GpuIR& ir, GpuValId vid) noexcept;
std::optional<int32_t> gpu_affine_iv_offset(const GpuIR& ir, GpuValId vid, GpuValId iv) noexcept;
void resolve_gpu_global_bounds(const GpuIR& ir, uint32_t param_idx, const Strides& strides,
                               int32_t sbr, int32_t sbc, int32_t& out_br, int32_t& out_bc) noexcept;
GpuValId emit_gpu_const_i32(GpuIR& ir, GpuRegId reg, int32_t value, std::vector<GpuOpId>& sink);
GpuOpId clone_gpu_op_fresh(GpuIR& ir, const GpuOp& src, GpuRegId dst_reg,
                           std::unordered_map<GpuValId, GpuValId>& vmap);

struct GpuPassOptions {
  bool verify_each = true;
  bool dump_after_each = false;
  std::string* dump_sink = nullptr;
  bool allow_tf32 = true;
};

class IGpuPass {
 public:
  virtual ~IGpuPass() = default;
  virtual std::string_view name() const noexcept = 0;
  virtual Result<bool> run(GpuIR& ir, const HardwareSpec& hw, const GpuArchDesc& arch) = 0;
};

class GpuPassManager {
 public:
  explicit GpuPassManager(GpuPassOptions opts = {}) : opts_(opts) {}
  void add_pass(std::unique_ptr<IGpuPass> pass) { passes_.push_back(std::move(pass)); }
  Result<void> run(GpuIR& ir, const HardwareSpec& hw, const GpuArchDesc& arch) const;

  static GpuPassManager default_pipeline(GpuPassOptions opts = {});

 private:
  GpuPassOptions opts_;
  std::vector<std::unique_ptr<IGpuPass>> passes_;
};

// Lowering entry point + modular GPU pass factories
Result<GpuIR> lower_kernel_to_gpu_ir(const KernelIR& ir, const HardwareSpec& hw);
std::unique_ptr<IGpuPass> make_gpu_layout_assign_pass(bool allow_tf32 = false);
std::unique_ptr<IGpuPass> make_gpu_software_pipeline_pass();
std::unique_ptr<IGpuPass> make_gpu_loop_peel_pass();
std::unique_ptr<IGpuPass> make_gpu_loop_unroll_pass();
std::unique_ptr<IGpuPass> make_gpu_smem_alloc_pass();
std::unique_ptr<IGpuPass> make_gpu_simplify_pass();
std::unique_ptr<IGpuPass> make_gpu_vectorize_pass();

}  // namespace tileir::cuda
