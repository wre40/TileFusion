module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;
import :optim;

namespace tilefusion::api {

void emit_sgd_updates(Record& record, std::span<const ParamGroup> groups,
                      std::span<const ValueId> rates, UpdateSink& sink) {
  for (std::size_t i = 0; i < groups.size(); ++i) {
    for (const auto& cell : groups[i].params) {
      const auto weight = record.bind(cell);
      const auto grad = record.require_grad(cell);
      sink.record_update(cell, record.tape.sgd(weight, grad, rates[i]));
    }
  }
}

}  // namespace tilefusion::api
