module tilefusion.graph;
import std;

namespace tilefusion {

namespace {
std::atomic<std::uint64_t> next_graph{1};
}  // namespace

GraphBuilder::GraphBuilder() : owner_(next_graph.fetch_add(1, std::memory_order_relaxed)) {}

ValueId GraphBuilder::append(Value value) {
  const ValueId id(owner_, graph_.values_.size());
  graph_.values_.push_back(std::move(value));
  return id;
}

ValueId GraphBuilder::input(std::string name, TensorType type) {
  if (name.empty()) throw std::invalid_argument("input needs a name");
  for (const Value& value : graph_.values_) {
    const auto* input = std::get_if<Input>(&value.definition);
    if (input && input->name == name) throw std::invalid_argument("duplicate input: " + name);
  }
  if (!is_valid_dtype(type.dtype)) throw std::invalid_argument(name + ": invalid dtype");
  for (const Dim& dim : type.shape) {
    if (auto n = dim.fixed(); n && *n < 0) throw std::invalid_argument(name + ": negative extent");
  }
  return append({std::move(type), Input{std::move(name)}});
}

const Value& GraphBuilder::value(ValueId id) const {
  check_ownership({&id, 1});
  return graph_.values_[id.index()];
}

void GraphBuilder::check_ownership(std::span<const ValueId> ids) const {
  for (auto id : ids) {
    if (id.owner_ != owner_) throw std::invalid_argument("value belongs to another graph");
  }
}

ValueId GraphBuilder::emit(Op op, std::vector<ValueId> operands, OpParams params) {
  if (op_table.at(std::to_underlying(op)).outputs != 1) {
    throw std::invalid_argument("use emit_all for a multi-output operation");
  }
  return emit_all(op, std::move(operands), params).front();
}

std::vector<ValueId> GraphBuilder::emit_all(Op op, std::vector<ValueId> operands, OpParams params) {
  check_ownership(operands);
  validate_params(op, params);
  auto types = infer_all(op, operands, params);
  const auto first = append({std::move(types[0]), Node{op, std::move(operands), params}});
  std::vector<ValueId> ids{first};
  for (std::size_t i = 1; i < types.size(); ++i)
    ids.push_back(append({std::move(types[i]), AdditionalResult{first}}));
  return ids;
}

Graph GraphBuilder::finish(std::vector<ValueId> outputs) && {
  if (outputs.empty()) throw std::invalid_argument("graph needs an output");
  check_ownership(outputs);
  graph_.outputs_ = std::move(outputs);
  owner_ = next_graph.fetch_add(1, std::memory_order_relaxed);
  return std::exchange(graph_, Graph{});
}

}  // namespace tilefusion
