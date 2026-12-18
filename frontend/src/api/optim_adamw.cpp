module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;
import :optim;

namespace tilefusion::api {

AdamWState init_adamw_state(AdamWOptions options, std::span<const ParamGroup> groups,
                            Device device) {
  validate_params(Op::adamw_update, options);
  AdamWClockState clock{
      .step = zero_leaf(TensorShape::scalar(), device),
      .c1 = zero_leaf(TensorShape::scalar(), device),
      .c2 = zero_leaf(TensorShape::scalar(), device),
  };
  std::vector<AdamWMomentState> moments;
  for (const auto& group : groups) {
    for (const auto& cell : group.params) {
      moments.push_back({zero_leaf(cell->spec.shape, device),
                         zero_leaf(cell->spec.shape, device)});
    }
  }
  return {options, std::move(clock), std::move(moments)};
}

void emit_adamw_updates(Record& record, AdamWState& state, std::span<const ParamGroup> groups,
                        std::span<const ValueId> rates, UpdateSink& sink) {
  auto& t = record.tape;
  const frontend::AdamWClock prior{
      record.bind(state.clock.step),
      record.bind(state.clock.c1),
      record.bind(state.clock.c2),
  };
  const auto next_clock = t.advance_adamw_clock(prior, state.options);
  sink.record_update(state.clock.step, next_clock.step);
  sink.record_update(state.clock.c1, next_clock.c1);
  sink.record_update(state.clock.c2, next_clock.c2);

  std::size_t slot = 0;
  for (std::size_t i = 0; i < groups.size(); ++i) {
    for (const auto& cell : groups[i].params) {
      auto& moment = state.moments[slot++];
      const auto weight = record.bind(cell);
      const auto grad = record.require_grad(cell);
      const auto [pn, mn, vn] = t.adamw_update(weight, grad, record.bind(moment.m),
                                               record.bind(moment.v), rates[i],
                                               next_clock.c1, next_clock.c2, state.options);
      sink.record_update(cell, pn);
      sink.record_update(moment.m, mn);
      sink.record_update(moment.v, vn);
    }
  }
}

}  // namespace tilefusion::api
