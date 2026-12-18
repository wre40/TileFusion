module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;

namespace tilefusion::frontend {
namespace {

Tensor checked_rate(Tensor lr) {
  if (lr.dtype() != DType::f32 || lr.rank() > 1 || lr.numel() != 1)
    throw std::invalid_argument("AdamW learning rate must be a scalar or rank-one f32 Tensor of shape [1]");
  return lr;
}

}  // namespace

// c(0)=0; c(t+1)=beta*c(t)+(1-beta). Avoid subtracting nearly equal powers.
ValueId Tape::advance_correction(ValueId prior, double beta) {
  auto next = add(scale(prior, float(beta)), full(shape(prior), float(1 - beta)));
  writeback(prior, next);
  return next;
}

AdamWClock Tape::advance_adamw_clock(AdamWClock prior, const AdamWOptions& options) {
  auto step = add(prior.step, full(shape(prior.step), 1.0f));
  writeback(prior.step, step);
  return {step, advance_correction(prior.c1, options.beta1),
          advance_correction(prior.c2, options.beta2)};
}

std::array<ValueId, 3> Tape::adamw_update(ValueId p, ValueId g, ValueId m, ValueId v,
                                          ValueId lr, ValueId c1, ValueId c2, AdamWOptions options) {
  auto result = emit_all(Op::adamw_update, {p, g, m, v, lr, c1, c2}, options);
  writeback(p, result[0]);
  writeback(m, result[1]);
  writeback(v, result[2]);
  return {result[0], result[1], result[2]};
}

AdamW::AdamW(Tape&& tape, std::vector<ParameterGradient> parameters, Tensor lr,
             AdamWOptions options, std::vector<ValueId> outputs, ExecutionMode mode)
    : lr_(checked_rate(std::move(lr))),
      entry_(build(std::move(tape), parameters, options, std::move(outputs), mode)) {}

CompiledEntry AdamW::build(Tape&& t, std::span<const ParameterGradient> parameters,
                           AdamWOptions options, std::vector<ValueId> outputs, ExecutionMode mode) {
  if (t.eager_ || parameters.empty()) throw std::invalid_argument("AdamW requires a trace and parameters");
  validate_params(Op::adamw_update, options);
  std::set<std::size_t> seen;
  for (auto [p, g] : parameters) {
    auto it = std::ranges::find(t.parameters_, p, &Tape::Parameter::id);
    if (it == t.parameters_.end() || it->next || !seen.insert(p.index()).second)
      throw std::invalid_argument("AdamW requires distinct, unbound parameters");
    if (t.shape(p) != t.shape(g)) throw std::invalid_argument("AdamW gradient shape mismatch");
    slots_.push_back({std::size_t(it - t.parameters_.begin()), 0, 0});
  }

  const auto scalar = TensorShape::scalar();
  auto lr = t.input("$adamw_lr", scalar);
  auto state = [&](std::string name, TensorShape shape) {
    return t.parameter(std::move(name), Tensor::from(shape, std::vector<float>(shape.numel())));
  };
  counter_ = t.parameters_.size();
  // Step and both corrections advance once per step, regardless of parameter count.
  const auto clock = t.advance_adamw_clock(
      {state("$adamw_step", scalar), state("$adamw_c1", scalar), state("$adamw_c2", scalar)},
      options);
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    auto [p, g] = parameters[i];
    auto& slot = slots_[i];
    slot.m = t.parameters_.size();
    auto m = state(std::format("$adamw_m{}", i), t.shape(p));
    slot.v = t.parameters_.size();
    auto v = state(std::format("$adamw_v{}", i), t.shape(p));
    t.adamw_update(p, g, m, v, lr, clock.c1, clock.c2, options);
  }
  return std::move(t).finish(std::move(outputs), mode);
}

std::vector<Tensor> AdamW::step(std::span<const Tensor> inputs, std::optional<Tensor> lr) {
  Tensor rate = lr ? checked_rate(std::move(*lr)) : lr_;
  std::vector<Tensor> args(inputs.begin(), inputs.end());
  args.push_back(rate.view(TensorShape::scalar()));
  auto outputs = entry_.run(args);
  // Publish only after a successful submission. No value readback, including on CUDA.
  if (lr) lr_ = std::move(rate);
  return outputs;
}

}  // namespace tilefusion::frontend
