export module tileir.graph.nn;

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
  float weight_decay = 1e-2f;
};

AdamWUniforms register_adamw_uniforms(GraphBuilder& gb);

// Populates the generic uniform buffer for a given optimizer step (1-based).
void fill_adamw_uniforms(const AdamWUniforms& u, const AdamWConfig& cfg,
                         uint64_t step_1based, std::span<float> uniforms);

TensorId bias_add(GraphBuilder& gb, const std::string& name, TensorId x, TensorId bias);
TensorId relu(GraphBuilder& gb, const std::string& name, TensorId x);
TensorId relu_grad(GraphBuilder& gb, const std::string& name, TensorId z, TensorId dy);
TensorId mse_loss(GraphBuilder& gb, const std::string& name, TensorId pred, TensorId target,
                  TensorId loss_out);
TensorId mse_grad(GraphBuilder& gb, const std::string& name, TensorId pred, TensorId target);
NodeId adamw_update(GraphBuilder& gb, const std::string& name,
                    TensorId param, TensorId grad, TensorId m, TensorId v,
                    const AdamWUniforms& u);

}  // namespace tileir::nn
