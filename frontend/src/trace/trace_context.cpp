module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {
namespace {

TensorType to_ir_type(const TensorShape& shape, DType dtype = DType::f32) {
  Shape dims;
  dims.reserve(shape.rank());
  for (auto d : shape.dims()) {
    if (d <= 0) throw std::invalid_argument("expected positive tensor extents");
    dims.emplace_back(d);
  }
  return {dtype, std::move(dims)};
}

}  // namespace

std::vector<host::Storage> Eager::apply(Op op, const OpParams& params, std::span<const Tensor> args) {
  if (op == Op::reshape) return {args[0].storage()};
  std::vector<host::Storage> sources;
  Signature key{op, params, {}};
  for (const auto& x : args) {
    std::get<2>(key).emplace_back(x.dtype(), x.shape());
    sources.push_back(x.storage());
  }
  auto it = cache_.find(key);
  if (it == cache_.end()) {
    GraphBuilder graph;
    std::vector<ValueId> operands;
    for (const auto& x : args)
      operands.push_back(graph.input(std::to_string(operands.size()), to_ir_type(x.shape(), x.dtype())));
    auto results = graph.emit_all(op, std::move(operands), params);
    auto plan = compile(std::move(graph).finish(std::move(results)),
                        host::HostRuntime::instance().profile(device_));
    it = cache_.try_emplace(key, device_, plan).first;
  }
  return it->second.run(sources);
}

Tape::Tape(Eager& eager, std::span<const Tensor> args)
    : device_(eager.device_), eager_(&eager), args_(args.begin(), args.end()) {}

ValueId Tape::input(std::string name, TensorShape shape, DType dtype) {
  const auto i = inputs_.size();
  if (eager_ && (i >= args_.size() || args_[i].shape() != shape || args_[i].dtype() != dtype))
    throw std::invalid_argument("eager argument does not match input");
  auto id = graph_.input(std::move(name), to_ir_type(shape, dtype));
  inputs_.push_back({shape, dtype});
  ids_.push_back(id);
  if (eager_) values_.push_back(args_[i]);
  return id;
}

ValueId Tape::capture(std::string name, const Tensor& value) {
  auto id = graph_.input(std::move(name), to_ir_type(value.shape(), value.dtype()));
  ids_.push_back(id);
  fixed_.push_back({inputs_.size() + fixed_.size(), value.storage()});
  if (eager_) values_.push_back(value);
  return id;
}

ValueId Tape::parameter(std::string name, const Tensor& initial) {
  auto id = capture(std::move(name), initial);
  parameters_.push_back({id, fixed_.size() - 1, {}});
  return id;
}

ValueId Tape::constant(TensorShape shape, std::span<const float> data, std::string name) {
  return capture(std::format("${}_{}", name, ids_.size()), Tensor::from(shape, data));
}

ValueId Tape::full(TensorShape shape, float value) {
  if (shape.rank() == 0 && std::isfinite(value)) {
    if (auto it = scalars_.find(value); it != scalars_.end()) return it->second;
    return scalars_.emplace(value, constant(shape, {&value, 1})).first->second;
  }
  return constant(shape, std::vector<float>(shape.numel(), value));
}

TensorShape Tape::shape(ValueId id) const {
  const auto& dims = graph_.type(id).shape;
  std::array<Extent, TensorShape::kMaxRank> out{};
  for (std::size_t i = 0; i < dims.size(); ++i) out[i] = *dims[i].fixed();
  return TensorShape::from(std::span<const Extent>(out.data(), dims.size()));
}

DType Tape::dtype(ValueId id) const { return graph_.type(id).dtype; }

Tensor Tape::read(ValueId id) const {
  if (!eager_) throw std::logic_error("cannot read tensor values during trace");
  (void)graph_.type(id);
  auto& value = values_.at(id.index());
  if (!value) {
    auto owner = id;
    if (const auto* add = std::get_if<AdditionalResult>(&graph_.value(id).definition))
      owner = add->first;
    const auto& node = std::get<Node>(graph_.value(owner).definition);
    std::vector<Tensor> args;
    for (auto x : node.operands) args.push_back(read(x));
    auto buffers = eager_->apply(node.op, node.params, args);
    for (std::size_t k = 0; k < buffers.size(); ++k) {
      const auto slot = owner.index() + k;
      values_[slot].emplace(shape(ids_[slot]), std::move(buffers[k]), dtype(ids_[slot]));
    }
  }
  return *value;
}

void Tape::checkpoint(std::size_t begin, ValueId output) {
  (void)graph_.type(output);
  for (auto i = begin; i < ids_.size(); ++i) {
    auto* node = std::get_if<Node>(&graph_.value(ids_[i]).definition);
    if (!node || ids_[i] == output) continue;
    const auto out_count = op_table.at(std::to_underlying(node->op)).outputs;
    if (eager_) {
      for (std::size_t k = 0; k < out_count; ++k) values_[i + k].reset();
    } else {
      for (std::size_t k = 0; k < out_count; ++k) recompute_.insert(i + k);
    }
  }
}

std::vector<ValueId> Tape::emit_all(Op op, std::vector<ValueId> args, const OpParams& params) {
  auto results = graph_.emit_all(op, args, params);
  ids_.append_range(results);
  if (eager_) {
    std::vector<Tensor> inputs;
    for (auto id : args) inputs.push_back(read(id));
    auto buffers = eager_->apply(op, params, inputs);
    for (std::size_t i = 0; i < results.size(); ++i)
      values_.emplace_back(std::in_place, shape(results[i]), std::move(buffers[i]), dtype(results[i]));
  }
  return results;
}

ValueId Tape::emit(Op op, std::vector<ValueId> args, OpParams params) {
  if (op_table.at(std::to_underlying(op)).outputs != 1)
    throw std::invalid_argument("expected a single-output op");
  return emit_all(op, std::move(args), params).front();
}

std::array<ValueId, 3> Tape::adamw_step(ValueId p, ValueId grad, ValueId m, ValueId v,
                                        AdamWParams params) {
  auto ids = emit_all(Op::adamw_step, {p, grad, m, v}, params);
  return {ids[0], ids[1], ids[2]};
}

}  // namespace tilefusion::frontend
