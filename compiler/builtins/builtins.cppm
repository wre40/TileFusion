export module tilefusion.builtins;
export import tilefusion.ops;
export import tilefusion.pce;
export import tilefusion.cost;
import std;

export namespace tilefusion {

struct ScheduledKernel {
  pce::Kernel kernel;
  ScheduleConfig schedule;
  PerfEstimate estimate;
  ProblemShape shape;
};

struct BuiltinLowering {
  pce::SymbolicProgram program;
  pce::Options options;  // Pre-bound scalars and views; tile_sizes/params/split_k bound at schedule time.
};

struct ConvGeometry {
  std::int64_t batch = 1, height = 0, width = 0, kh = 0, kw = 0;
  std::int64_t stride = 1, padding = 0, groups = 1;
  std::size_t cin = 0, cout = 0;

  [[nodiscard]] std::pair<std::int64_t, std::int64_t> output_hw() const {
    return spatial_output_hw(height, width, kh, kw, stride, padding);
  }
};

enum class WinogradTile : std::uint8_t { f2x2 = 2, f4x4 = 4 };

struct Winograd3x3Symbolic {
  std::size_t tile_out;          // 2 for F(2x2, 3x3), 4 for F(4x4, 3x3)
  std::size_t planes;            // (tile_out + 2)^2: 16 or 36
  std::size_t tiles;
  std::vector<float> g_matrix;   // [planes, 9] = G (x) G
  std::vector<float> bt_matrix;  // [planes, planes] = B^T (x) B^T
  std::vector<float> at_matrix;  // [tile_out^2, planes] = A^T (x) A^T
  BuiltinLowering filter;        // gemm: G[planes, 9] @ W[9, C*O] -> U[planes, C*O]
  ProblemShape filter_shape;
  BuiltinLowering input;         // rhs-view gemm: B^T[planes, planes] @ X[planes, P*C] -> V[planes, P*C]
  ProblemShape input_shape;
  BuiltinLowering bmm;           // batched gemm: V[planes*P, C] @ U[planes*C, O] -> M[planes*P, O]
  ProblemShape bmm_shape;
  BuiltinLowering inverse;       // gemm: A^T[m^2, planes] @ M[planes, P*O] -> T[m^2, P*O]
  ProblemShape inverse_shape;
  BuiltinLowering untile;        // untile_2d(T[m^2, P*O]) -> Y[B*OH*OW, O]
  ProblemShape untile_shape;
};

// Two-stage streaming online decomposition for full-axis row ops:
//   Stage 0 (reduce): streaming tile_reduce over K -> `stat_count` [M, 1] stats
//   Stage 1 (apply):  tiled 2D [M, N] kernel consuming original inputs + stats
struct OnlineDecomposition {
  BuiltinLowering reduce;
  CostProfile reduce_profile;
  ProblemShape reduce_shape;
  std::size_t reduce_input_count = 1;
  std::size_t stat_count = 1;
  BuiltinLowering apply;
  CostProfile apply_profile;
  ProblemShape apply_shape;
};

struct Winograd3x3Plan {
  std::size_t tile_out;
  std::size_t planes;
  std::size_t tiles;
  std::vector<float> g_matrix;
  std::vector<float> bt_matrix;
  std::vector<float> at_matrix;
  ScheduledKernel filter;
  ScheduledKernel input;
  ScheduledKernel bmm;
  ScheduledKernel inverse;
  ScheduledKernel untile;
};

[[nodiscard]] const CostProfile& builtin_profile(Op op, bool batched_gemm = false);

[[nodiscard]] BuiltinLowering builtin_symbolic(Op op, ProblemShape shape,
                                               const OpParams& params = {});

[[nodiscard]] std::optional<OnlineDecomposition> online_symbolic(Op op, ProblemShape shape,
                                                                 const OpParams& params = {});

[[nodiscard]] ScheduledKernel schedule_and_specialize(const pce::SymbolicProgram& program,
                                                      const pce::Options& base_options,
                                                      ProblemShape shape,
                                                      const common::HardwareProfile& hw,
                                                      DType storage = DType::f32);

[[nodiscard]] ScheduledKernel lower_builtin(Op op, ProblemShape shape,
                                            const common::HardwareProfile& hw,
                                            const OpParams& params = {},
                                            DType storage = DType::f32);

[[nodiscard]] Winograd3x3Symbolic winograd_symbolic(const ConvGeometry& geom,
                                                    WinogradTile tile = WinogradTile::f2x2);

[[nodiscard]] Winograd3x3Plan lower_conv2d_winograd(const ConvGeometry& geom,
                                                    const common::HardwareProfile& hw,
                                                    DType storage = DType::f32,
                                                    WinogradTile tile = WinogradTile::f2x2);

}  // namespace tilefusion
