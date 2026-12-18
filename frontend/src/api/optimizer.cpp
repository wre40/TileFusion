module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;
import :optim;

namespace tilefusion::api {

struct Optimizer::State {
  std::shared_ptr<RateHolder> rates;
  OptimizerAlgorithm algorithm;
};

Optimizer::Optimizer(std::vector<Group> groups, std::optional<AdamWOptions> options) {
  auto holder = std::make_shared<RateHolder>();
  holder->groups.reserve(groups.size());
  for (auto& g : groups) {
    ParamGroup pg;
    pg.params.reserve(g.params.size());
    for (const auto& p : g.params) pg.params.push_back(Access::cell(p));
    pg.lr = Access::cell(g.lr);
    holder->groups.push_back(std::move(pg));
  }
  holder->device = validate_groups(holder->groups);
  OptimizerAlgorithm algo = options ? OptimizerAlgorithm(init_adamw_state(*options, holder->groups,
                                                                          holder->device))
                                    : OptimizerAlgorithm(SgdState{});
  init_rates(*holder);
  state_ = std::make_shared<State>(std::move(holder), std::move(algo));
}

std::vector<Group> Optimizer::groups() const {
  std::vector<Group> result;
  result.reserve(state_->rates->groups.size());
  for (const auto& g : state_->rates->groups) {
    std::vector<Tensor> params;
    params.reserve(g.params.size());
    for (const auto& p : g.params) params.push_back(Access::wrap(p));
    result.push_back({std::move(params), Access::wrap(g.lr)});
  }
  return result;
}

Tensor Optimizer::lr() const { return Access::wrap(state_->rates->packed); }

void Optimizer::zero_grad() const {
  for (const auto& group : state_->rates->groups)
    for (const auto& p : group.params) Access::wrap(p).zero_grad();
}

void Optimizer::step(std::optional<Tensor> lr) {
  const auto& holder = state_->rates;
  auto* tracing = Record::current_trace();
  auto r = tracing ? tracing->shared_from_this()
                   : std::make_shared<Record>(holder->device, eager_executor(holder->device));
  if (holder->device != r->device)
    throw std::invalid_argument("parameter and execution device mismatch");

  const CellPtr new_lr = lr ? Access::cell(*lr) : nullptr;
  const auto rates = bind_group_rates(*r, holder, new_lr);
  UpdateSink sink(*r);
  std::visit(
      [&](auto& algo) {
        using T = std::decay_t<decltype(algo)>;
        if constexpr (std::is_same_v<T, SgdState>) {
          emit_sgd_updates(*r, holder->groups, rates, sink);
        } else {
          emit_adamw_updates(*r, algo, holder->groups, rates, sink);
        }
      },
      state_->algorithm);

  if (!tracing) {
    sink.publish_eager();
    if (new_lr) holder->replace(new_lr);
    Record::end_eager_session(holder->device);
  }
}

}  // namespace tilefusion::api
