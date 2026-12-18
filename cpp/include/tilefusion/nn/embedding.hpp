#pragma once

#include <tilefusion/nn/module.hpp>

namespace tilefusion::nn {

struct Embedding final : Module {
  Embedding(Extent num_embeddings, Extent embedding_dim, Device device = Device::cpu())
      : weight(detail::weight(TensorShape::from({num_embeddings, embedding_dim}),
                              embedding_dim, device)) {}

  Tensor operator()(const Tensor& indices) const override { return embedding(weight, indices); }
  std::vector<Tensor> parameters() const override { return {weight}; }

  Tensor weight;
};

}  // namespace tilefusion::nn
