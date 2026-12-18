module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {

ValueId Tape::mse(ValueId prediction, ValueId target) {
  auto r = sub(prediction, target);
  return scale(sum(mul(r, r)), 1.0f / static_cast<float>(shape(r).numel()));
}

std::vector<ValueId> Tape::clip_grad_norm(std::vector<ValueId> grads, float limit) {
  if (grads.empty() || !std::isfinite(limit) || limit < 0)
    throw std::invalid_argument("expected gradients and a finite, nonnegative norm limit");
  if (!limit) {
    for (auto& g : grads) g = scale(g, 0);
    return grads;
  }
  auto squared = [&](ValueId g) { return sum(mul(g, g)); };
  std::vector<ValueId> partials;
  partials.reserve(grads.size());
  for (auto g : grads) partials.push_back(squared(g));
  // Binary-tree reduction reduces the {1,1} scalar dependency depth from O(P) to O(log P).
  while (partials.size() > 1) {
    std::vector<ValueId> next;
    next.reserve((partials.size() + 1) / 2);
    for (std::size_t i = 0; i < partials.size(); i += 2) {
      next.push_back(i + 1 < partials.size() ? add(partials[i], partials[i + 1]) : partials[i]);
    }
    partials = std::move(next);
  }
  auto norm2 = partials.front();
  auto bounded = emit(Op::maximum, {norm2, full(TensorShape::scalar(), limit * limit)});
  auto factor = scale(emit(Op::rsqrt, {bounded}), limit);
  for (auto& g : grads) g = emit(Op::scale, {g, factor});
  return grads;
}

void Tape::writeback(ValueId param, ValueId next) {
  auto p = std::ranges::find(parameters_, param, &Parameter::id);
  if (p == parameters_.end() || p->next) throw std::invalid_argument("expected an unbound parameter");
  if (shape(param) != shape(next)) throw std::invalid_argument("writeback shape mismatch");
  p->next = next;
}

ValueId Tape::sgd(ValueId param, ValueId grad, ValueId lr) {
  auto next = emit(Op::sgd_step, {param, grad, lr});
  writeback(param, next);
  return next;
}

}  // namespace tilefusion::frontend
