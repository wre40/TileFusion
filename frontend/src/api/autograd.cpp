module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;

namespace tilefusion::api {

Tensor checkpoint(const std::function<Tensor(const Tensor&)>& fn, const Tensor& x) {
  auto r = Record::for_ops({Access::cell(x).get()});
  const auto begin = r->tape.position();
  auto y = fn(x);
  r->tape.checkpoint(begin, r->bind(Access::cell(y)));
  return y;
}

std::vector<Tensor> gradients(const Tensor& scalar, const std::vector<Tensor>& inputs) {
  std::vector<CellPtr> ops{Access::cell(scalar)};
  for (const auto& x : inputs) ops.push_back(Access::cell(x));
  auto r = Record::for_ops(ops);
  std::vector<ValueId> wrt;
  wrt.reserve(inputs.size());
  for (const auto& x : inputs) wrt.push_back(r->bind(Access::cell(x)));
  auto ids = r->tape.gradients(r->bind(Access::cell(scalar)), wrt);
  std::vector<Tensor> result;
  result.reserve(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i)
    result.push_back(Access::wrap(r->make_result(ids[i], false)));
  return result;
}

void Tensor::backward() const {
  if (!requires_grad()) throw std::invalid_argument("loss does not require gradients");
  if (std::holds_alternative<Snapshot>(cell_->source))
    throw std::logic_error("backward already consumed this eager tensor");
  auto r = Record::for_ops({cell_.get()});
  const auto loss = r->bind(cell_);
  std::vector<ValueId> candidates;
  candidates.reserve(r->leaves.size());
  for (const auto& [leaf, id] : r->leaves) candidates.push_back(id);
  const auto connected = r->tape.dependencies(loss, candidates);
  std::vector<ValueId> wrt;
  std::vector<CellPtr> leaves;
  for (std::size_t i = 0; i < connected.size(); ++i) {
    if (!connected[i]) continue;
    wrt.push_back(r->leaves[i].second);
    leaves.push_back(r->leaves[i].first);
  }
  const auto ids = r->tape.gradients(loss, wrt);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    auto g = ids[i];
    if (auto prior = Access::wrap(leaves[i]).grad())
      g = r->tape.add(r->bind(Access::cell(*prior)), g);
    r->set_grad(leaves[i], g);
  }
  if (!r->trace) {
    // Release the eager recording session even if the caller retains this loss handle.
    if (std::holds_alternative<EagerNode>(cell_->source))
      cell_->source = Snapshot{Record::snapshot(*cell_)};
    Record::end_eager_session(r->device, r.get());
  }
}

void clip_grad_norm_(const std::vector<Tensor>& parameters, float max_norm) {
  if (parameters.empty()) throw std::invalid_argument("expected parameters to clip");
  std::vector<CellPtr> ops;
  ops.reserve(parameters.size());
  for (const auto& p : parameters) ops.push_back(Access::cell(p));
  auto r = Record::for_ops(ops);
  std::vector<ValueId> grads;
  grads.reserve(parameters.size());
  for (const auto& p : ops) grads.push_back(r->require_grad(p));
  const auto clipped = r->tape.clip_grad_norm(std::move(grads), max_norm);
  for (std::size_t i = 0; i < ops.size(); ++i) r->set_grad(ops[i], clipped[i]);
}

}  // namespace tilefusion::api
