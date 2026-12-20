export module tileir.graph.core;

import std;
export import tileir.core;
export import tileir.ir;

export namespace tileir {

using TensorId = uint32_t;
using NodeId = uint32_t;
inline constexpr TensorId kInvalidTensor = std::numeric_limits<uint32_t>::max();

struct TensorDesc {
  TensorId id = 0;
  std::string name;
  TensorKind kind = TensorKind::Temp;
  Shape shape;          // Compile-time static upper-bound shape (for zero-alloc MemoryPlan)
  ShapeSpec shape_spec; // Full DimSpec per dimension (static or symbolic uniform)
  DType dtype = DType::F32;
  std::vector<TransformStep> transforms;
  TensorId alias_of = kInvalidTensor;  // Non-invalid for zero-copy Reshape/Slice views
  uint64_t alias_offset_bytes = 0;     // Byte offset into parent buffer (0 for Reshape)
  Strides strides;                     // Optional logical strides (empty = row-major contiguous)

  uint64_t max_numel() const noexcept { return shape_numel(shape); }
  DType offset_dtype() const noexcept { return select_offset_dtype(max_numel()); }
  bool is_contiguous() const noexcept { return strides.empty(); }
  Strides effective_strides() const noexcept {
    if (!strides.empty()) return strides;
    Strides st;
    st.len = shape.size();
    int32_t acc = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
      st[i] = acc;
      acc *= shape[i];
    }
    return st;
  }
};

// Unified GraphNode: every compute node in the Graph IS a TileIR KernelIR bound to Tensors.
struct GraphNode {
  NodeId id = 0;
  std::string name;
  std::vector<TensorId> inputs;
  std::vector<TensorId> outputs;
  std::vector<TensorId> mutates;
  std::vector<int32_t> uniform_ids;
  KernelIR ir;
};

struct Graph {
  std::vector<std::string> uniform_names;
  std::vector<TensorDesc> tensors;
  std::vector<GraphNode> nodes;
};

// Resolve zero-copy alias chain to (root_tensor_id, accumulated_byte_offset).
inline std::pair<TensorId, uint64_t> resolve_alias_root_and_offset(const Graph& g, TensorId tid) {
  uint64_t off = 0;
  while (tid < g.tensors.size() && g.tensors[tid].alias_of != kInvalidTensor) {
    off += g.tensors[tid].alias_offset_bytes;
    tid = g.tensors[tid].alias_of;
  }
  return {tid, off};
}

inline TensorId resolve_alias_root(const Graph& g, TensorId tid) {
  return resolve_alias_root_and_offset(g, tid).first;
}

class GraphBuilder {
 public:
  int32_t add_uniform(const std::string& name);
  int32_t find_or_add_uniform(const std::string& name);

  TensorId add_input(const std::string& name, Shape shape, DType dt = DType::F32);
  TensorId add_input(const std::string& name, ShapeSpec spec, DType dt = DType::F32);
  TensorId add_output(const std::string& name, Shape shape, DType dt = DType::F32);
  TensorId add_output(const std::string& name, ShapeSpec spec, DType dt = DType::F32);
  TensorId add_state(const std::string& name, Shape shape, DType dt = DType::F32,
                     std::vector<TransformStep> transforms = {});
  TensorId add_temp(const std::string& name, Shape shape, DType dt = DType::F32);
  TensorId add_temp(const std::string& name, ShapeSpec spec, DType dt = DType::F32);

  // Zero-copy metadata views (share physical buffer & merge liveness with root tensor).
  TensorId reshape(const std::string& name, TensorId src, Shape new_shape);
  TensorId reshape(const std::string& name, TensorId src, ShapeSpec new_spec);
  TensorId slice(const std::string& name, TensorId src, int32_t dim, int32_t start,
                 int32_t len, int32_t len_sym_id = -1);

  // Universal TileIR op node registration (all ops compile through this single representation).
  NodeId add_op(const std::string& name, KernelIR ir,
                std::vector<TensorId> inputs,
                std::vector<TensorId> outputs,
                std::vector<TensorId> mutates = {},
                std::vector<int32_t> uniform_ids = {});

  // Alias kept for source compatibility with existing C++ callers.
  NodeId add_custom(const std::string& name, KernelIR ir,
                    std::vector<TensorId> inputs,
                    std::vector<TensorId> outputs,
                    std::vector<TensorId> mutates,
                    std::vector<int32_t> uniform_ids = {}) {
    return add_op(name, std::move(ir), std::move(inputs), std::move(outputs),
                  std::move(mutates), std::move(uniform_ids));
  }

  // Convenience front-end op helpers: each emits a canonical TileIR KernelIR via tileir::ops.
  TensorId matmul(const std::string& name, TensorId a, TensorId b,
                  bool trans_a = false, bool trans_b = false,
                  std::optional<DType> out_dtype = std::nullopt);
  TensorId elem(const std::string& name, ElemOp op, std::vector<TensorId> inputs,
                std::optional<DType> out_dtype = std::nullopt);
  TensorId reduce(const std::string& name, ReduceOp op, TensorId in, int32_t axis,
                  TensorId explicit_out = kInvalidTensor,
                  std::optional<DType> out_dtype = std::nullopt);
  TensorId cast(const std::string& name, TensorId in, DType target_dtype,
                TensorId explicit_out = kInvalidTensor);
  TensorId transpose(const std::string& name, TensorId in, Strides perm);

  const Graph& graph() const noexcept { return g_; }
  Graph& graph() noexcept { return g_; }

 private:
  Graph g_;
};

}  // namespace tileir
