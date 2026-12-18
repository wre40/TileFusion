#pragma once

#include <tilefusion/nn/linear.hpp>

namespace tilefusion::nn {

struct RotaryEmbedding {
  RotaryEmbedding(Extent seq_len, Extent head_dim, Device device = Device::cpu(),
                  double base = 10000.0)
      : cos(make_table(seq_len, head_dim, base, false, device)),
        sin(make_table(seq_len, head_dim, base, true, device)) {}

  Tensor cos;
  Tensor sin;

 private:
  static Tensor make_table(Extent seq_len, Extent head_dim, double base, bool is_sin, Device device) {
    if (seq_len <= 0 || head_dim <= 0 || head_dim % 2)
      throw std::invalid_argument("RotaryEmbedding requires positive seq_len and even head_dim");
    const Extent half = head_dim / 2;
    std::vector<float> vals(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(half));
    for (Extent pos = 0; pos < seq_len; ++pos) {
      for (Extent i = 0; i < half; ++i) {
        const double inv_freq =
            std::pow(base, -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
        const double angle = static_cast<double>(pos) * inv_freq;
        vals[static_cast<std::size_t>(pos) * half + i] =
            static_cast<float>(is_sin ? std::sin(angle) : std::cos(angle));
      }
    }
    return tensor({seq_len, half}, vals, device, false);
  }
};

struct MultiHeadAttention final : Module {
  MultiHeadAttention(Extent d_model, Extent num_heads, bool causal = true,
                     bool bias = false, Device device = Device::cpu())
      : q_proj(d_model, d_model, device, bias),
        k_proj(d_model, d_model, device, bias),
        v_proj(d_model, d_model, device, bias),
        o_proj(d_model, d_model, device, bias),
        num_heads_(num_heads),
        causal_(causal) {
    if (num_heads <= 0 || d_model % num_heads)
      throw std::invalid_argument("MultiHeadAttention requires num_heads dividing d_model");
  }

  Tensor operator()(const Tensor& x) const override { return forward(x, nullptr); }

  Tensor forward(const Tensor& x, const RotaryEmbedding* rotary) const {
    auto q = q_proj(x), k = k_proj(x), v = v_proj(x);
    std::optional<Tensor> cos, sin;
    if (rotary) {
      cos = rotary->cos;
      sin = rotary->sin;
    }
    return o_proj(multi_head_attention(q, k, v, num_heads_, causal_, cos, sin));
  }

  std::vector<Tensor> parameters() const override {
    std::vector<Tensor> all;
    for (const auto* proj : {&q_proj, &k_proj, &v_proj, &o_proj}) {
      auto p = proj->parameters();
      all.insert(all.end(), p.begin(), p.end());
    }
    return deduplicate_parameters(all);
  }

  Linear q_proj, k_proj, v_proj, o_proj;

 private:
  Extent num_heads_;
  bool causal_;
};

}  // namespace tilefusion::nn
