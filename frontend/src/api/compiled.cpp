module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;

namespace tilefusion::api {

// Persistent compiled state. Never holds example inputs, callbacks or the trace tape.
struct Compiled::Plan {
  std::shared_ptr<Entry> entry;
  std::vector<Spec> signature;
  std::size_t output_count = 0;
  // Unconsumed leaf gradients follow user outputs. Updated parameters consume
  // their gradients inside the graph and need no gradient snapshot.
  std::vector<std::size_t> grad_inputs;
  std::vector<CellPtr> grad_parameters;
  std::vector<Capture> captures;
  std::vector<ImplicitInput> implicit;
  std::vector<Effect> effects;
};

void Compiled::trace(const std::vector<Tensor>& inputs, const Function& fn) {
  if (plan_ || Record::current_trace())
    throw std::logic_error("repeat or nested tracing is not supported");
  if (inputs.empty()) throw std::invalid_argument("expected at least one tensor argument");
  auto plan = std::make_shared<Plan>();
  TraceScope scope(std::make_shared<Record>(inputs.front().device()));
  auto& r = scope.session();

  std::vector<Tensor> args;
  args.reserve(inputs.size());
  for (const auto& x : inputs) {
    const auto spec = Access::cell(x)->spec;
    if (spec.device != r.device && !spec.device.is_cpu())
      throw std::invalid_argument("mixed devices");
    plan->signature.push_back(spec);
    const auto id = r.tape.input(std::format("x{}", args.size()), spec.shape, spec.dtype);
    r.args.push_back(id);
    auto cell = std::make_shared<Cell>(spec, TraceNode{scope.shared(), id});
    if (spec.grad) r.leaves.emplace_back(cell, id);
    args.push_back(Access::wrap(std::move(cell)));
  }

  std::vector<ValueId> outputs;
  for (const auto& y : fn(args)) outputs.push_back(r.bind(Access::cell(y)));
  plan->output_count = outputs.size();
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (auto g = args[i].grad()) {
      outputs.push_back(r.bind(Access::cell(*g)));
      plan->grad_inputs.push_back(i);
    }
  }
  for (const auto& c : r.captures) {
    if (c.updated) continue;
    if (auto g = Access::wrap(c.cell).grad()) {
      outputs.push_back(r.bind(Access::cell(*g)));
      plan->grad_parameters.push_back(c.cell);
    }
  }

  const auto mode = capture_ ? ExecutionMode::captured_graph : ExecutionMode::direct_launch;
  plan->entry = std::make_shared<Entry>(std::move(r.tape).finish(std::move(outputs), mode));
  if (reserve_) plan->entry->reserve_results(reserve_);
  plan->captures = std::move(r.captures);
  plan->implicit = std::move(r.implicit);
  plan->effects = std::move(r.effects);
  plan_ = std::move(plan);
}

std::vector<Tensor> Compiled::run(const std::vector<Tensor>& inputs) {
  if (!plan_ || Record::current_trace()) throw std::logic_error("expected a completed trace");
  auto& plan = *plan_;
  if (inputs.size() != plan.signature.size()) throw std::invalid_argument("wrong argument count");

  // 1. Validate arguments, implicit captures and external leaf versions before submission.
  std::vector<Value> args;
  args.reserve(inputs.size() + plan.implicit.size());
  std::vector<CellPtr> input_cells;
  input_cells.reserve(inputs.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto& cell = Access::cell(inputs[i]);
    if (cell->spec != plan.signature[i])
      throw std::invalid_argument(std::format("argument {} does not match static signature", i));
    args.push_back(inputs[i].data());
    input_cells.push_back(cell);
  }
  for (const auto& get : plan.implicit) args.push_back(Record::snapshot(*get()));
  for (const auto& c : plan.captures) {
    if (c.version != c.cell->version)
      throw std::logic_error("captured parameter changed outside this compiled function");
  }

  // 2. Submit to host::Executable; every returned Storage is an independent snapshot.
  auto results = plan.entry->run(args);

  // 3. Publish versions, slots, optimizer effects and exported gradients only after success.
  for (auto& c : plan.captures) {
    if (!c.updated) continue;
    c.cell->source = Slot{plan.entry, c.param_slot};
    c.version = ++c.cell->version;
    c.cell->gradient.reset();
  }
  for (const auto& effect : plan.effects) effect(input_cells);

  std::vector<Tensor> outputs;
  outputs.reserve(plan.output_count);
  for (std::size_t i = 0; i < plan.output_count; ++i)
    outputs.emplace_back(std::move(results[i]));
  auto offset = plan.output_count;
  for (auto i : plan.grad_inputs) input_cells[i]->gradient = std::move(results[offset++]);
  for (const auto& p : plan.grad_parameters) p->gradient = std::move(results[offset++]);
  return outputs;
}

std::size_t Compiled::compile_count() const { return plan_ ? plan_->entry->compile_count() : 0; }
host::RunStats Compiled::stats() const { return plan_ ? plan_->entry->stats() : host::RunStats{}; }

const frontend::IRDump& Compiled::last_ir_dump() const {
  if (!plan_) throw std::logic_error("no completed trace");
  return plan_->entry->last_ir_dump();
}

void Compiled::reserve_results(std::size_t n) {
  if (plan_) plan_->entry->reserve_results(n);
  else reserve_ = n;
}

}  // namespace tilefusion::api
