export module tileir.autograd;

import std;
export import tileir.ops.nn;

export namespace tileir::autograd {

using VarId = uint32_t;
inline constexpr VarId kInvalidVar = std::numeric_limits<VarId>::max();
inline constexpr int32_t kReduceAll = std::numeric_limits<int32_t>::min();

struct VarInfo {
  TensorId tensor = kInvalidTensor;
  TensorId grad = kInvalidTensor;
  bool requires_grad = false;
};

using BwdFn = std::function<std::vector<TensorId>(const std::vector<TensorId>&)>;

struct TapeNode {
  std::vector<VarId> outputs;
  std::vector<VarId> inputs;
  BwdFn backward;
};

class Tape {
 public:
  explicit Tape(GraphBuilder& gb) : gb_(gb) {}

  GraphBuilder& graph() noexcept { return gb_; }
  const GraphBuilder& graph() const noexcept { return gb_; }

  VarId make_var(TensorId tensor, bool requires_grad = false);
  TensorId tensor(VarId v) const { return vars_[v].tensor; }
  TensorId grad(VarId v) const { return vars_[v].grad; }
  bool requires_grad(VarId v) const { return vars_[v].requires_grad; }
  const Shape& shape(VarId v) const { return gb_.graph().tensors[vars_[v].tensor].shape; }
  DType dtype(VarId v) const { return gb_.graph().tensors[vars_[v].tensor].dtype; }

  void set_amp_dtype(std::optional<DType> dt) noexcept { amp_dtype_ = dt; }
  std::optional<DType> amp_dtype() const noexcept { return amp_dtype_; }

  void record(std::vector<VarId> outputs, std::vector<VarId> inputs, BwdFn bwd);
  void backward(VarId root, TensorId root_grad = kInvalidTensor);

  // Shape & tensor manipulation
  VarId cast(VarId x, DType target_dtype, const std::string& name = "");
  VarId reshape(VarId x, Shape new_shape, const std::string& name = "");
  VarId transpose(VarId x, Strides perm, const std::string& name = "");
  VarId slice(VarId x, int32_t axis, int32_t start, int32_t length, const std::string& name = "");
  VarId concat(std::span<const VarId> inputs, int32_t axis = 0, const std::string& name = "");

  // Linear algebra & elementwise math
  VarId matmul(VarId a, VarId b, bool trans_a = false, bool trans_b = false,
               const std::string& name = "");
  VarId bias_add(VarId x, VarId bias, const std::string& name = "");
  VarId add(VarId a, VarId b, const std::string& name = "");
  VarId sub(VarId a, VarId b, const std::string& name = "");
  VarId mul(VarId a, VarId b, const std::string& name = "");
  VarId div(VarId a, VarId b, const std::string& name = "");
  VarId neg(VarId x, const std::string& name = "");
  VarId abs(VarId x, const std::string& name = "");
  VarId scale(VarId x, float factor, const std::string& name = "");
  VarId exp(VarId x, const std::string& name = "");
  VarId log(VarId x, const std::string& name = "");
  VarId sqrt(VarId x, const std::string& name = "");
  VarId pow(VarId x, float exponent, const std::string& name = "");
  VarId clamp(VarId x, float min_val, float max_val, const std::string& name = "");

  // Activations
  VarId relu(VarId x, const std::string& name = "");
  VarId leaky_relu(VarId x, float negative_slope = 0.01f, const std::string& name = "");
  VarId sigmoid(VarId x, const std::string& name = "");
  VarId tanh(VarId x, const std::string& name = "");
  VarId silu(VarId x, const std::string& name = "");
  VarId gelu(VarId x, const std::string& name = "");

  // Reductions (axis == kReduceAll reduces all dims; negative axis indexes from end)
  VarId sum(VarId x, int32_t axis = kReduceAll, bool keepdim = false, const std::string& name = "");
  VarId mean(VarId x, int32_t axis = kReduceAll, bool keepdim = false, const std::string& name = "");
  VarId max(VarId x, int32_t axis = kReduceAll, bool keepdim = false, const std::string& name = "");

  // NN, normalization, softmax, Transformer & losses
  VarId embedding(VarId table, VarId indices, const std::string& name = "");
  VarId gather(VarId x, int32_t axis, VarId index, const std::string& name = "");
  VarId scatter_reduce(VarId src, int32_t axis, VarId index, VarId values, AtomicOp op,
                       const std::string& name = "");
  VarId scatter_add(VarId src, int32_t axis, VarId index, VarId values, const std::string& name = "");
  VarId maxpool2d(VarId x, int32_t kh, int32_t kw, int32_t stride_h = -1, int32_t stride_w = -1,
                  int32_t pad_h = 0, int32_t pad_w = 0, const std::string& name = "");
  VarId avgpool2d(VarId x, int32_t kh, int32_t kw, int32_t stride_h = -1, int32_t stride_w = -1,
                  int32_t pad_h = 0, int32_t pad_w = 0, bool count_include_pad = true,
                  const std::string& name = "");
  VarId rmsnorm(VarId x, VarId weight, float eps = 1e-5f, const std::string& name = "");
  VarId layernorm(VarId x, VarId weight = kInvalidVar, VarId bias = kInvalidVar,
                  float eps = 1e-5f, const std::string& name = "");
  VarId softmax(VarId x, int32_t axis = -1, const std::string& name = "");
  VarId log_softmax(VarId x, int32_t axis = -1, const std::string& name = "");
  VarId causal_softmax(VarId scores, float scale_factor = 1.0f, const std::string& name = "");
  VarId cross_entropy_loss(VarId logits, VarId targets, TensorId loss_out,
                           const std::string& name = "ce_loss");
  VarId mse_loss(VarId pred, VarId target, TensorId loss_out,
                 const std::string& name = "mse_loss");
  VarId bce_with_logits_loss(VarId logits, VarId targets, TensorId loss_out,
                             const std::string& name = "bce_loss");
  VarId rope(VarId x, TensorId cos_table, TensorId sin_table,
             int32_t pos_offset_uid = -1, int32_t t_sym_uid = -1,
             const std::string& name = "");

  std::string auto_name(std::string_view prefix);
  DType low_prec_dtype(DType fallback) const noexcept;
  TensorId cast_tensor(TensorId t, DType target_dtype);
  TensorId reduce_broadcast_grad(TensorId dy, const Shape& target_shape);

 private:
  GraphBuilder& gb_;
  std::vector<VarInfo> vars_;
  std::vector<TapeNode> nodes_;
  std::optional<DType> amp_dtype_;
  uint64_t next_id_ = 0;
};

}  // namespace tileir::autograd
