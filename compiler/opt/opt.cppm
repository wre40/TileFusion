export module tilefusion.opt;
export import tilefusion.graph;
export import tilefusion.memory;
export import tilefusion.builtins;
import std;

export namespace tilefusion {

struct PassFlags {
  bool graph_simplify = true;  // G1-G2: Graph DCE, CSE, involution cancellation
  bool algo_select = true;     // A0: Cost & hard-constraint algorithm selection (online / conv2d)
  bool view_fold = true;       // G3: Transpose absorption into consumer SymbolicProgram
  bool payload_inline = true;  // A1: Fold single-consumer L1 Call chains into one L2 SymPayload
  bool l2_simplify = true;     // C1-C3: L2 constant/algebraic folding, CSE, DCE
  bool l1_simplify = true;     // C4-C5: L1 slice/coord dedup, dead pruning, LICM
  bool fusion = true;          // F1-F3: Vertical, epilogue, sibling, light multi-consumer fusion
  bool shrink_arena = true;    // Recompute ArenaPlan offsets after eliminating intermediates

  static constexpr PassFlags none() {
    return {false, false, false, false, false, false, false, false};
  }
  static constexpr PassFlags all() { return {}; }
};

struct OptStats {
  std::size_t graph_nodes_before = 0;
  std::size_t graph_nodes_after = 0;
  std::size_t online_decompositions = 0;
  std::size_t conv_winograd_selected = 0;
  std::size_t conv_im2col_selected = 0;
  std::size_t transposes_absorbed = 0;
  std::size_t payloads_inlined = 0;
  std::size_t l2_ops_eliminated = 0;
  std::size_t l1_hoisted = 0;
  std::size_t l1_deduped = 0;
  std::size_t fusions_vertical = 0;
  std::size_t fusions_epilogue = 0;
  std::size_t fusions_sibling = 0;
  std::size_t fusions_multi_consumer = 0;
  std::size_t steps_before = 0;
  std::size_t steps_after = 0;
  std::size_t arena_bytes_before = 0;
  std::size_t arena_bytes_after = 0;
};

enum class ConvAlgo : std::uint8_t { im2col, winograd_3x3, winograd_f4x4 };

[[nodiscard]] constexpr bool is_winograd(ConvAlgo algo) noexcept {
  return algo == ConvAlgo::winograd_3x3 || algo == ConvAlgo::winograd_f4x4;
}

struct KernelNode {
  std::size_t output = 0;          // Representative Graph value index (must refer to a Node)
  std::size_t output_count = 1;
  Op origin_op = Op::add;
  DType storage = DType::f32;
  ProblemShape shape{};
  std::vector<std::size_t> inputs;   // Buffer indices in ArenaPlan
  std::vector<std::size_t> outputs;  // Buffer indices in ArenaPlan
  std::uint32_t stage = 0;
  bool is_external = false;
  bool is_multi_stage = false;
  bool alive = true;
  pce::SymbolicProgram program;
  pce::Options options;
  std::optional<ScheduledKernel> pre_lowered;
};

struct KernelDAG {
  std::vector<KernelNode> nodes;
  std::vector<std::size_t> graph_outputs;
  std::vector<DType> value_dtypes;
};

// Cost & hard-constraint algorithm selection (compiler/opt/tile/algo_select.cpp)
[[nodiscard]] bool is_winograd_eligible(const ConvGeometry& geom);

[[nodiscard]] ConvAlgo select_conv_algo(const ConvGeometry& geom,
                                        const common::HardwareProfile& hw,
                                        DType storage = DType::f32);

[[nodiscard]] std::optional<OnlineDecomposition> select_online_decomposition(
    Op op, ProblemShape shape, const OpParams& params, const common::HardwareProfile& hw,
    DType storage = DType::f32);

// Graph-level passes (compiler/opt/graph/)
[[nodiscard]] Graph simplify_graph(const Graph& graph, OptStats* stats = nullptr);
bool fold_transposes(KernelDAG& dag, OptStats* stats = nullptr);

// TileIR-level compute passes (compiler/opt/tile/)
bool inline_payloads(pce::SymbolicProgram& program, OptStats* stats = nullptr);
bool simplify_l2(pce::SymbolicProgram& program, OptStats* stats = nullptr);
bool simplify_l1(pce::SymbolicProgram& program, OptStats* stats = nullptr);

// TileIR-level fusion primitives and cost-gated pass (compiler/opt/tile/)
[[nodiscard]] std::optional<pce::SymbolicProgram> try_merge_vertical(
    const KernelNode& prod, const KernelNode& cons, std::size_t prod_buf,
    std::vector<std::size_t>& merged_inputs, pce::Options& merged_options);

[[nodiscard]] std::optional<pce::SymbolicProgram> try_merge_epilogue(
    const KernelNode& prod, const KernelNode& cons, std::size_t prod_buf,
    std::vector<std::size_t>& merged_inputs, pce::Options& merged_options);

[[nodiscard]] std::optional<pce::SymbolicProgram> try_merge_sibling(
    const KernelNode& a, const KernelNode& b,
    std::vector<std::size_t>& merged_inputs, std::vector<std::size_t>& merged_outputs,
    pce::Options& merged_options);

bool run_fusion(KernelDAG& dag, const common::HardwareProfile& hw, OptStats* stats = nullptr);

// End-to-end mid-end pipeline on KernelDAG + arena compaction (compiler/opt/pipeline.cpp)
// Returns true iff DAG topology/lifetimes were rewritten (requiring ArenaPlan recomputation).
bool optimize_dag(KernelDAG& dag, const common::HardwareProfile& hw, PassFlags flags = {},
                  OptStats* stats = nullptr);

void shrink_arena(ArenaPlan& arena, const Graph& graph, const std::vector<KernelNode>& ordered_nodes,
                  const std::vector<std::size_t>& constant_buffers, std::size_t alignment = 256);

[[nodiscard]] std::vector<std::size_t> topo_order_alive(const KernelDAG& dag);

}  // namespace tilefusion
