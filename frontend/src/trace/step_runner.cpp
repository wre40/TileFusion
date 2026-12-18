module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {

CompiledEntry Tape::finish(std::vector<ValueId> outputs, ExecutionMode mode) && {
  if (eager_) throw std::logic_error("only traces can be compiled");
  std::vector<TensorDesc> results;
  for (auto id : outputs) results.push_back({shape(id), dtype(id)});
  std::vector<std::pair<std::size_t, TensorDesc>> params;
  for (const auto& p : parameters_) {
    auto& fixed = fixed_[p.binding];
    params.emplace_back(fixed.index, TensorDesc{shape(p.id), dtype(p.id)});
    if (p.next) {
      fixed.writeback = outputs.size();
      outputs.push_back(*p.next);
    }
  }
  auto graph = std::move(graph_).finish(std::move(outputs));
  return {std::move(graph), device_, mode, fixed_, std::move(inputs_),
          std::move(results), std::move(params)};
}

CompiledEntry::CompiledEntry(Graph graph, Device device, ExecutionMode mode,
                             std::span<const host::FixedInput> fixed, std::vector<TensorDesc> inputs,
                             std::vector<TensorDesc> outputs,
                             std::vector<std::pair<std::size_t, TensorDesc>> params)
    : dump_{graph.dump()}, executable_(device, [&] {
        auto plan = compile(std::move(graph), host::HostRuntime::instance().profile(device));
        ++compilations_;
        return plan;
      }(), mode, fixed),
      inputs_(std::move(inputs)), outputs_(std::move(outputs)), params_(std::move(params)) {}

std::vector<Tensor> CompiledEntry::run(std::span<const Tensor> inputs) {
  if (inputs.size() != inputs_.size()) throw std::invalid_argument("wrong argument count");
  std::vector<host::Storage> sources;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (TensorDesc{inputs[i].shape(), inputs[i].dtype()} != inputs_[i])
      throw std::invalid_argument("wrong argument shape or dtype");
    sources.push_back(inputs[i].storage());
  }
  auto values = executable_.run(sources);
  std::vector<Tensor> result;
  for (std::size_t i = 0; i < outputs_.size(); ++i)
    result.emplace_back(outputs_[i].shape, std::move(values[i]), outputs_[i].dtype);
  return result;
}

Tensor CompiledEntry::parameter(std::size_t index) const {
  const auto& [input, desc] = params_.at(index);
  return {desc.shape, executable_.parameter(input), desc.dtype};
}

}  // namespace tilefusion::frontend
