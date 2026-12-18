module;
#include <tilefusion/host/execution.hpp>

export module tilefusion.frontend;
import std;
export import tilefusion.graph;

export namespace tilefusion::frontend {

struct TensorDesc {
  TensorShape shape;
  DType dtype = DType::f32;
  bool operator==(const TensorDesc&) const = default;
};

// Contiguous N-D f32 or i32 tensor (rank 0..8). The Storage owns the readiness fence.
class Tensor {
 public:
  Tensor(TensorShape shape, host::Storage storage, DType dtype = DType::f32);
  static Tensor from(TensorShape shape, std::span<const float> values, Device device = Device::cpu());
  static Tensor from_1d(std::span<const float> values, Device device = Device::cpu());
  static Tensor scalar(float value, Device device = Device::cpu());
  static Tensor from_i32(TensorShape shape, std::span<const std::int32_t> values,
                         Device device = Device::cpu());
  static Tensor from_i32_1d(std::span<const std::int32_t> values, Device device = Device::cpu());

  [[nodiscard]] DType dtype() const { return dtype_; }
  [[nodiscard]] std::size_t rank() const { return shape_.rank(); }
  [[nodiscard]] std::size_t numel() const { return shape_.numel(); }
  [[nodiscard]] const TensorShape& shape() const { return shape_; }
  [[nodiscard]] Tensor flatten() const;
  [[nodiscard]] const host::Storage& storage() const { return storage_; }
  [[nodiscard]] Tensor view(TensorShape shape, std::size_t offset = 0) const;
  [[nodiscard]] Tensor copy(Device dst, host::Stream stream = {}) const;
  [[nodiscard]] float item() const;
  [[nodiscard]] std::vector<float> values() const;
  [[nodiscard]] std::vector<std::int32_t> int_values() const;

 private:
  TensorShape shape_;
  host::Storage storage_;
  DType dtype_ = DType::f32;
};

struct IRDump { std::string graph; };

class CompiledEntry {
 public:
  [[nodiscard]] std::vector<Tensor> run(std::span<const Tensor> inputs);
  [[nodiscard]] Tensor parameter(std::size_t index) const;
  [[nodiscard]] const IRDump& last_ir_dump() const { return dump_; }
  [[nodiscard]] std::size_t compile_count() const { return compilations_; }
  [[nodiscard]] host::RunStats stats() const { return executable_.stats(); }
  void reserve_results(std::size_t count) { executable_.reserve_results(count); }
  void start_timing(std::size_t steps) { executable_.start_timing(steps); }
  auto timeline() const { return executable_.timeline(); }

 private:
  friend class Tape;
  CompiledEntry(Graph graph, Device device, ExecutionMode mode,
                std::span<const host::FixedInput> fixed, std::vector<TensorDesc> inputs,
                std::vector<TensorDesc> outputs,
                std::vector<std::pair<std::size_t, TensorDesc>> params);
  IRDump dump_;
  std::size_t compilations_ = 0;
  host::Executable executable_;
  std::vector<TensorDesc> inputs_, outputs_;
  std::vector<std::pair<std::size_t, TensorDesc>> params_;
};

// Reuse single-op executables between eager invocations, never tensor values.
class Eager {
 public:
  explicit Eager(Device device) : device_(device) {}

 private:
  friend class Tape;
  Device device_;
  using Signature = std::tuple<Op, OpParams, std::vector<std::pair<DType, TensorShape>>>;
  std::map<Signature, host::Executable> cache_;
  std::vector<host::Storage> apply(Op op, const OpParams& params, std::span<const Tensor> args);
};

using Conv2d = Conv2dParams;
using Pool2d = Pool2dParams;
struct AdamWClock { ValueId step, c1, c2; };
struct AdamWMoments { ValueId m, v; };

// SSA is also the reverse-mode tape. Eager materializes each emission; a trace
// has no input data to inspect and can only specialize on shapes and options.
class Tape {
 public:
  explicit Tape(Device device) : device_(device) {}
  Tape(Eager& eager, std::span<const Tensor> args);
  ValueId input(std::string name, TensorShape shape, DType dtype = DType::f32);
  ValueId parameter(std::string name, const Tensor& initial);
  ValueId constant(TensorShape shape, std::span<const float> values, std::string name = "const");
  ValueId full(TensorShape shape, float value);
  [[nodiscard]] TensorShape shape(ValueId x) const;
  [[nodiscard]] DType dtype(ValueId x) const;
  [[nodiscard]] Tensor read(ValueId x) const;
  [[nodiscard]] std::size_t position() const { return ids_.size(); }
  void checkpoint(std::size_t begin, ValueId output);
  std::vector<bool> dependencies(ValueId output, std::span<const ValueId> leaves) const;
  void writeback(ValueId parameter, ValueId next);
  ValueId advance_correction(ValueId prior, double beta);
  AdamWClock advance_adamw_clock(AdamWClock prior, const AdamWOptions& options);
  std::array<ValueId, 3> adamw_update(ValueId p, ValueId g, ValueId m, ValueId v,
                                      ValueId lr, ValueId c1, ValueId c2, AdamWOptions options);
  CompiledEntry finish(std::vector<ValueId> outputs,
                       ExecutionMode mode = ExecutionMode::direct_launch) &&;

  ValueId emit(Op op, std::vector<ValueId> args, OpParams params = {});
  std::array<ValueId, 3> adamw_step(ValueId p, ValueId grad, ValueId m, ValueId v,
                                    AdamWParams params = {});
  ValueId add(ValueId x, ValueId y) { return emit(Op::add, {x, y}); }
  ValueId sub(ValueId x, ValueId y) { return emit(Op::sub, {x, y}); }
  ValueId mul(ValueId x, ValueId y) { return emit(Op::mul, {x, y}); }
  ValueId reshape(ValueId x, TensorShape target);
  ValueId permute(ValueId x, PermuteParams spec);
  ValueId transpose(ValueId x);
  ValueId transpose(ValueId x, std::int64_t dim0, std::int64_t dim1);
  ValueId scale(ValueId x, float value);
  ValueId sum(ValueId x);
  ValueId sum_cols(ValueId x);
  ValueId mul_col(ValueId x, ValueId column);
  ValueId sub_col(ValueId x, ValueId column);
  ValueId matmul(ValueId a, ValueId b) { return emit(Op::gemm, {a, b}); }
  ValueId linear(ValueId x, ValueId w, std::optional<ValueId> b = {});
  // Vision ops accept PyTorch-standard NCHW [B, C, H, W] inputs and OIHW [Cout, Cin/g, Kh, Kw] weights.
  ValueId conv2d(ValueId x, ValueId w, Conv2d spec = {}, std::optional<ValueId> bias = {});
  ValueId avg_pool2d(ValueId x, Pool2d spec);
  ValueId max_pool2d(ValueId x, Pool2d spec);
  ValueId global_avg_pool2d(ValueId x);
  ValueId rope(ValueId x, ValueId cos, ValueId sin);
  ValueId attention(ValueId q, ValueId k, ValueId v, bool causal = false,
                    std::optional<ValueId> mask = {}, std::optional<AttentionParams> params = {});
  ValueId multi_head_attention(ValueId q, ValueId k, ValueId v, Extent num_heads,
                               bool causal = false, std::optional<ValueId> cos = {},
                               std::optional<ValueId> sin = {}, std::optional<double> scale = {});
  ValueId norm(ValueId x, bool center, std::optional<ValueId> weight = {},
               std::optional<ValueId> bias = {}, NormParams params = {});
  ValueId group_norm(ValueId x, Extent groups, std::optional<ValueId> weight = {},
                     std::optional<ValueId> bias = {}, NormParams params = {});
  ValueId embedding(ValueId weight, ValueId indices);
  ValueId cross_entropy(ValueId logits, ValueId targets);
  ValueId log_softmax(ValueId x);
  ValueId argmax_rows(ValueId x);
  ValueId relu(ValueId x);
  ValueId silu(ValueId x);
  ValueId gelu(ValueId x);
  ValueId softmax(ValueId x);
  ValueId swiglu(ValueId x, ValueId y);
  ValueId mse(ValueId prediction, ValueId target);

  std::vector<ValueId> gradients(ValueId scalar, std::span<const ValueId> wrt);
  std::vector<ValueId> clip_grad_norm(std::vector<ValueId> gradients, float max_norm);
  ValueId sgd(ValueId parameter, ValueId gradient, ValueId learning_rate);

 private:
  friend class AdamW;
  struct Parameter { ValueId id; std::size_t binding; std::optional<ValueId> next; };
  Device device_;
  Eager* eager_ = nullptr;
  std::vector<Tensor> args_;
  mutable std::vector<std::optional<Tensor>> values_;
  std::set<std::size_t> recompute_;
  GraphBuilder graph_;
  std::vector<ValueId> ids_;
  std::vector<TensorDesc> inputs_;
  std::vector<host::FixedInput> fixed_;
  std::vector<Parameter> parameters_;
  std::map<float, ValueId> scalars_;

  ValueId capture(std::string name, const Tensor& value);
  std::vector<ValueId> emit_all(Op op, std::vector<ValueId> args, const OpParams& params);
  ValueId swap_last2(ValueId x);
  ValueId reduce_to_shape(ValueId grad, const TensorShape& target);
  ValueId probabilities(ValueId q, ValueId k, bool causal, float scale,
                        std::optional<ValueId> mask = {});
  std::vector<ValueId> vjp(const Node& node, ValueId y, ValueId dy);
  std::vector<ValueId> vjp_nn(const Node& node, ValueId y, ValueId dy);
};

struct ParameterGradient { ValueId parameter, gradient; };

// One optimizer owns one compiled state machine, including its current rate.
class AdamW {
 public:
  AdamW(Tape&& tape, std::vector<ParameterGradient> parameters, Tensor lr,
        AdamWOptions options = {}, std::vector<ValueId> outputs = {},
        ExecutionMode mode = ExecutionMode::captured_graph);
  AdamW(const AdamW&) = delete;
  AdamW& operator=(const AdamW&) = delete;
  AdamW(AdamW&&) = default;
  AdamW& operator=(AdamW&&) = default;

  std::vector<Tensor> step(std::span<const Tensor> inputs = {}, std::optional<Tensor> lr = {});
  std::vector<Tensor> step(Tensor lr) { return step({}, std::move(lr)); }
  [[nodiscard]] const Tensor& lr() const { return lr_; }
  [[nodiscard]] Tensor weight(std::size_t i) const { return entry_.parameter(slots_.at(i).weight); }
  [[nodiscard]] Tensor first_moment(std::size_t i) const { return entry_.parameter(slots_.at(i).m); }
  [[nodiscard]] Tensor second_moment(std::size_t i) const { return entry_.parameter(slots_.at(i).v); }
  [[nodiscard]] Tensor step_count() const { return entry_.parameter(counter_); }
  [[nodiscard]] std::size_t compile_count() const { return entry_.compile_count(); }
  [[nodiscard]] host::RunStats stats() const { return entry_.stats(); }

 private:
  struct Slots { std::size_t weight, m, v; };
  Tensor lr_;
  std::vector<Slots> slots_;
  std::size_t counter_ = 0;
  CompiledEntry entry_;

  CompiledEntry build(Tape&& tape, std::span<const ParameterGradient> parameters,
                      AdamWOptions options, std::vector<ValueId> outputs, ExecutionMode mode);
};

}  // namespace tilefusion::frontend
