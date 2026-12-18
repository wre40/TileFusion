module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {

std::vector<bool> Tape::dependencies(ValueId output, std::span<const ValueId> leaves) const {
  (void)graph_.type(output);
  std::vector<bool> live(output.index() + 1);
  live.back() = true;
  for (auto i = live.size(); i-- > 0;) {
    if (!live[i]) continue;
    if (auto* node = std::get_if<Node>(&graph_.value(ids_[i]).definition))
      for (auto x : node->operands) live[x.index()] = true;
  }
  std::vector<bool> result;
  for (auto id : leaves) {
    (void)graph_.type(id);
    result.push_back(id.index() < live.size() && live[id.index()]);
  }
  return result;
}

std::vector<ValueId> Tape::gradients(ValueId scalar, std::span<const ValueId> wrt) {
  if (shape(scalar).numel() != 1) throw std::invalid_argument("expected a scalar loss");
  // Compute reachability from the requested leaves, not from every differentiable input.
  const auto n = scalar.index() + 1;
  std::vector<bool> needed(n);
  for (auto id : wrt) {
    if (!is_floating(graph_.type(id).dtype))
      throw std::invalid_argument("cannot differentiate with respect to non-floating tensor");
    if (id.index() < n) needed[id.index()] = true;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (auto* node = std::get_if<Node>(&graph_.value(ids_[i]).definition))
      for (auto x : node->operands) if (needed[x.index()]) needed[i] = true;
  }

  std::vector<std::optional<ValueId>> adjoints(n);
  // Recreate checkpointed activations on the backward side of the graph.
  // The adjoint keys still refer to the original forward SSA values.
  std::map<std::size_t, ValueId> replay;
  auto remat = [&](this auto&& self, ValueId x) -> ValueId {
    if (!recompute_.contains(x.index())) return x;
    if (auto it = replay.find(x.index()); it != replay.end()) return it->second;
    auto owner = x;
    if (const auto* add = std::get_if<AdditionalResult>(&graph_.value(x).definition))
      owner = add->first;
    auto node = std::get<Node>(graph_.value(owner).definition);
    for (auto& a : node.operands) a = self(a);
    auto outs = emit_all(node.op, std::move(node.operands), node.params);
    for (std::size_t k = 0; k < outs.size(); ++k) replay.emplace(owner.index() + k, outs[k]);
    return replay.at(x.index());
  };
  adjoints.back() = full(shape(scalar), 1.0f);
  for (std::size_t i = n; i-- > 0;) {
    if (!adjoints[i] || !needed[i]) continue;
    auto y = ids_[i];
    const auto* node = std::get_if<Node>(&graph_.value(y).definition);
    if (!node) continue;
    // Emitting the VJP can relocate the SSA value table.
    auto saved = *node;
    auto args = saved.operands;
    if (!recompute_.empty()) {
      for (auto& a : saved.operands) a = remat(a);
      y = remat(y);
    }
    auto contributions = vjp(saved, y, *adjoints[i]);
    for (std::size_t j = 0; j < args.size(); ++j) {
      auto k = args[j].index();
      if (!needed[k]) continue;
      auto& grad = adjoints[k];
      grad = grad ? add(*grad, contributions[j]) : contributions[j];
    }
  }
  std::vector<ValueId> result;
  for (auto id : wrt) {
    if (id.index() >= n || !adjoints[id.index()]) throw std::invalid_argument("disconnected input");
    result.push_back(*adjoints[id.index()]);
  }
  return result;
}

}  // namespace tilefusion::frontend
