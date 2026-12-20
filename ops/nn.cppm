export module tileir.ops.nn;

import std;
export import tileir.graph.core;

export namespace tileir::nn {

struct AdamWUniforms {
  int32_t lr = -1;
  int32_t beta1 = -1;
  int32_t one_minus_b1 = -1;
  int32_t beta2 = -1;
  int32_t one_minus_b2 = -1;
  int32_t eps = -1;
  int32_t wd_factor = -1;
  int32_t bc1_inv = -1;
  int32_t bc2_inv = -1;
};

struct AdamWConfig {
  float lr = 1e-2f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-8f;
  float weight_decay = 0.0f;
};

struct RmsNormOut {
  TensorId y = kInvalidTensor;
  TensorId inv_rms = kInvalidTensor;
};

struct RmsNormGradOut {
  TensorId dx = kInvalidTensor;
  TensorId dweight = kInvalidTensor;
};

struct LayerNormOut {
  TensorId y = kInvalidTensor;
  TensorId x_hat = kInvalidTensor;
  TensorId inv_std = kInvalidTensor;
};

struct LayerNormGradOut {
  TensorId dx = kInvalidTensor;
  TensorId dweight = kInvalidTensor;
  TensorId dbias = kInvalidTensor;
};

struct CrossEntropyOut {
  TensorId loss = kInvalidTensor;
  TensorId probs = kInvalidTensor;
};

struct RopeTables {
  TensorId cos = kInvalidTensor;
  TensorId sin = kInvalidTensor;
};

AdamWUniforms register_adamw_uniforms(GraphBuilder& gb);
void fill_adamw_uniforms(const AdamWUniforms& u, const AdamWConfig& cfg,
                         uint64_t step_1based, std::span<float> uniforms);

// Elementwise math, activations, losses & optimizer
TensorId zero_fill(GraphBuilder& gb, const std::string& name, Shape shape, DType dt = DType::F32);
TensorId scale(GraphBuilder& gb, const std::string& name, TensorId x, float factor);
TensorId exp_tensor(GraphBuilder& gb, const std::string& name, TensorId x);
TensorId log_tensor(GraphBuilder& gb, const std::string& name, TensorId x);
TensorId sqrt_tensor(GraphBuilder& gb, const std::string& name, TensorId x);
TensorId pow_scalar(GraphBuilder& gb, const std::string& name, TensorId x, float exponent);
TensorId pow_scalar_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy,
                         float exponent);
TensorId clamp(GraphBuilder& gb, const std::string& name, TensorId x, float min_val, float max_val);
TensorId clamp_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy,
                    float min_val, float max_val);
TensorId abs_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy);
TensorId bias_add(GraphBuilder& gb, const std::string& name, TensorId x, TensorId bias);

TensorId relu(GraphBuilder& gb, const std::string& name, TensorId x);
TensorId relu_grad(GraphBuilder& gb, const std::string& name, TensorId z, TensorId dy);
TensorId leaky_relu(GraphBuilder& gb, const std::string& name, TensorId x,
                    float negative_slope = 0.01f);
TensorId leaky_relu_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy,
                         float negative_slope = 0.01f);
TensorId sigmoid(GraphBuilder& gb, const std::string& name, TensorId x);
TensorId sigmoid_grad(GraphBuilder& gb, const std::string& name, TensorId y, TensorId dy);
TensorId tanh_tensor(GraphBuilder& gb, const std::string& name, TensorId x);
TensorId tanh_grad(GraphBuilder& gb, const std::string& name, TensorId y, TensorId dy);
TensorId silu(GraphBuilder& gb, const std::string& name, TensorId x);
TensorId silu_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy);
TensorId gelu(GraphBuilder& gb, const std::string& name, TensorId x);
TensorId gelu_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy);

TensorId mse_loss(GraphBuilder& gb, const std::string& name, TensorId pred, TensorId target,
                  TensorId loss_out);
TensorId mse_grad(GraphBuilder& gb, const std::string& name, TensorId pred, TensorId target);
TensorId bce_with_logits_loss(GraphBuilder& gb, const std::string& name, TensorId logits,
                              TensorId targets, TensorId loss_out);
TensorId bce_with_logits_grad(GraphBuilder& gb, const std::string& name, TensorId logits,
                              TensorId targets);
NodeId adamw_update(GraphBuilder& gb, const std::string& name,
                    TensorId param, TensorId grad, TensorId m, TensorId v,
                    const AdamWUniforms& u);

// Normalization, Softmax & Cross-Entropy
RmsNormOut rmsnorm(GraphBuilder& gb, const std::string& name, TensorId x, TensorId weight,
                   float eps = 1e-5f);
RmsNormGradOut rmsnorm_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId weight,
                            TensorId inv_rms_2d, TensorId dy);
LayerNormOut layernorm(GraphBuilder& gb, const std::string& name, TensorId x,
                       TensorId weight = kInvalidTensor, TensorId bias = kInvalidTensor,
                       float eps = 1e-5f);
LayerNormGradOut layernorm_grad(GraphBuilder& gb, const std::string& name, TensorId x_hat,
                                TensorId inv_std_2d, TensorId dy, Shape orig_shape,
                                TensorId weight = kInvalidTensor, bool need_dbias = false);
TensorId softmax(GraphBuilder& gb, const std::string& name, TensorId x, int32_t axis = -1);
TensorId softmax_grad(GraphBuilder& gb, const std::string& name, TensorId probs, TensorId dy,
                      int32_t axis = -1);
TensorId log_softmax(GraphBuilder& gb, const std::string& name, TensorId x, int32_t axis = -1);
TensorId log_softmax_grad(GraphBuilder& gb, const std::string& name, TensorId log_probs,
                          TensorId dy, int32_t axis = -1);
TensorId causal_softmax(GraphBuilder& gb, const std::string& name, TensorId scores,
                        float scale_factor = 1.0f);
TensorId causal_softmax_grad(GraphBuilder& gb, const std::string& name, TensorId probs, TensorId dy,
                             float scale_factor = 1.0f);
CrossEntropyOut cross_entropy_loss(GraphBuilder& gb, const std::string& name, TensorId logits,
                                   TensorId targets, TensorId loss_out);
TensorId cross_entropy_grad(GraphBuilder& gb, const std::string& name, TensorId probs,
                            TensorId targets, Shape orig_shape);

struct MaxPool2dOut {
  TensorId out = kInvalidTensor;
  TensorId argmax = kInvalidTensor;
};

// Indexing, Pooling, Tensor manipulation & RoPE (type-agnostic signatures)
TensorId embedding(GraphBuilder& gb, const std::string& name, TensorId table, TensorId indices);
TensorId embedding_grad(GraphBuilder& gb, const std::string& name, TensorId dy, TensorId indices,
                        int32_t vocab_size);
TensorId gather(GraphBuilder& gb, const std::string& name, TensorId x,
                int32_t axis, TensorId index);
TensorId gather_grad(GraphBuilder& gb, const std::string& name, TensorId dy,
                     Shape x_shape, int32_t axis, TensorId index);
TensorId scatter_reduce(GraphBuilder& gb, const std::string& name, TensorId src,
                        int32_t axis, TensorId index, TensorId values,
                        AtomicOp op,
                        std::optional<Shape> out_shape_override = std::nullopt);
TensorId scatter_add(GraphBuilder& gb, const std::string& name, TensorId src,
                     int32_t axis, TensorId index, TensorId values,
                     std::optional<Shape> out_shape_override = std::nullopt);
MaxPool2dOut maxpool2d(GraphBuilder& gb, const std::string& name, TensorId x,
                       int32_t kh, int32_t kw, int32_t stride_h, int32_t stride_w,
                       int32_t pad_h = 0, int32_t pad_w = 0);
TensorId maxpool2d_grad(GraphBuilder& gb, const std::string& name, TensorId dy,
                        TensorId argmax, Shape in_shape,
                        int32_t kh, int32_t kw, int32_t stride_h, int32_t stride_w,
                        int32_t pad_h = 0, int32_t pad_w = 0);
TensorId avgpool2d(GraphBuilder& gb, const std::string& name, TensorId x,
                   int32_t kh, int32_t kw, int32_t stride_h, int32_t stride_w,
                   int32_t pad_h = 0, int32_t pad_w = 0, bool count_include_pad = true);
TensorId avgpool2d_grad(GraphBuilder& gb, const std::string& name, TensorId dy,
                        Shape in_shape, int32_t kh, int32_t kw,
                        int32_t stride_h, int32_t stride_w,
                        int32_t pad_h = 0, int32_t pad_w = 0, bool count_include_pad = true);
TensorId max_reduce_grad(GraphBuilder& gb, const std::string& name, TensorId x,
                         TensorId max_keep, TensorId dy_keep, int32_t axis);
TensorId slice_tensor(GraphBuilder& gb, const std::string& name, TensorId x,
                      int32_t axis, int32_t start, int32_t length);
TensorId slice_grad(GraphBuilder& gb, const std::string& name, TensorId dy, Shape src_shape,
                    int32_t axis, int32_t start);
TensorId concat(GraphBuilder& gb, const std::string& name, std::span<const TensorId> inputs,
                int32_t axis = 0);
RopeTables rope_sincos_table(GraphBuilder& gb, const std::string& name, int32_t max_seq,
                             int32_t head_dim, float theta = 10000.0f);
TensorId rope(GraphBuilder& gb, const std::string& name, TensorId x, TensorId cos_table,
              TensorId sin_table, int32_t pos_offset_uid = -1, int32_t t_sym_uid = -1,
              bool inverse = false);

}  // namespace tileir::nn
