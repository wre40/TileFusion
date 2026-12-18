module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;

namespace tilefusion::api {
namespace {

thread_local Record* active_trace = nullptr;

std::weak_ptr<Record>& active_eager_slot(Device d) {
  thread_local std::weak_ptr<Record> cpu, cuda;
  return d.is_cpu() ? cpu : cuda;
}

}  // namespace

frontend::Eager& eager_executor(Device d) {
  thread_local frontend::Eager cpu(Device::cpu()), cuda(Device::cuda());
  return d.is_cpu() ? cpu : cuda;
}

Record::Record(Device d) : device(d), trace(true), tape(d) {}
Record::Record(Device d, frontend::Eager& eager) : device(d), trace(false), tape(eager, {}) {}

Record* Record::current_trace() { return active_trace; }

TraceScope::TraceScope(std::shared_ptr<Record> session) : session_(std::move(session)) {
  if (active_trace) throw std::logic_error("repeat or nested tracing is not supported");
  active_trace = session_.get();
}

TraceScope::~TraceScope() { active_trace = nullptr; }

std::shared_ptr<Record> Record::eager_session(Device d) {
  auto& slot = active_eager_slot(d);
  if (auto shared = slot.lock()) return shared;
  auto record = std::make_shared<Record>(d, eager_executor(d));
  slot = record;
  return record;
}

void Record::end_eager_session(Device d, const Record* expected) {
  auto& slot = active_eager_slot(d);
  if (!expected || slot.lock().get() == expected) slot.reset();
}

std::shared_ptr<Record> Record::for_ops(std::initializer_list<const Cell*> operands) {
  if (active_trace) return active_trace->shared_from_this();
  std::shared_ptr<Record> shared;
  const Cell* first = nullptr;
  for (const Cell* cell : operands) {
    if (!cell) continue;
    if (!first) first = cell;
    if (std::holds_alternative<TraceNode>(cell->source))
      throw std::logic_error("symbol escaped its trace");
    if (auto* node = std::get_if<EagerNode>(&cell->source)) {
      if (shared && shared.get() != node->record.get())
        throw std::invalid_argument("tensor belongs to another tape");
      shared = node->record;
    }
  }
  if (!first) throw std::invalid_argument("expected at least one operand");
  return shared ? shared : eager_session(first->spec.device);
}

std::shared_ptr<Record> Record::for_ops(std::span<const CellPtr> operands) {
  if (active_trace) return active_trace->shared_from_this();
  std::shared_ptr<Record> shared;
  const Cell* first = nullptr;
  for (const auto& cell : operands) {
    if (!cell) continue;
    if (!first) first = cell.get();
    if (std::holds_alternative<TraceNode>(cell->source))
      throw std::logic_error("symbol escaped its trace");
    if (auto* node = std::get_if<EagerNode>(&cell->source)) {
      if (shared && shared.get() != node->record.get())
        throw std::invalid_argument("tensor belongs to another tape");
      shared = node->record;
    }
  }
  if (!first) throw std::invalid_argument("expected at least one operand");
  return shared ? shared : eager_session(first->spec.device);
}

Value Record::snapshot(const Cell& cell) {
  if (auto* v = std::get_if<Value>(&cell.source)) return *v;
  if (auto* s = std::get_if<Slot>(&cell.source)) return s->owner->parameter(s->index);
  if (auto* snap = std::get_if<Snapshot>(&cell.source)) return snap->data;
  if (auto* node = std::get_if<EagerNode>(&cell.source))
    return node->record->tape.read(node->id);
  throw std::logic_error("symbol escaped its trace");
}

ValueId Record::bind(const CellPtr& cell) {
  if (auto* node = std::get_if<TraceNode>(&cell->source)) {
    auto owner = node->record.lock();
    if (!owner || owner.get() != this) throw std::logic_error("symbol escaped its trace");
    return node->id;
  }
  if (auto* node = std::get_if<EagerNode>(&cell->source)) {
    if (node->record.get() != this) throw std::invalid_argument("tensor belongs to another tape");
    return node->id;
  }
  if (cell->spec.device != device && !(device.is_cuda() && cell->spec.device.is_cpu()))
    throw std::invalid_argument("input device does not match execution device");
  if (auto it = slots.find(cell.get()); it != slots.end()) {
    auto& slot = captures[it->second];
    if (slot.version == cell->version) return slot.id;
  }
  const auto index = captures.size();
  const auto param_slot = param_count++;
  auto id = tape.parameter(std::format("p{}", index), snapshot(*cell));
  captures.push_back({cell, id, param_slot, cell->version});
  slots[cell.get()] = index;
  if (cell->spec.grad && is_leaf(*cell)) leaves.emplace_back(cell, id);
  return id;
}

std::optional<ValueId> Record::maybe(const CellPtr& cell) {
  if (cell) return bind(cell);
  return {};
}

CellPtr Record::make_result(ValueId id, bool grad) {
  const auto dt = tape.dtype(id);
  if (!trace && !grad) {
    auto data = tape.read(id);
    Spec spec{data.shape(), data.storage().device(), dt, false};
    return std::make_shared<Cell>(spec, std::move(data));
  }
  Spec spec{tape.shape(id), device, dt, grad};
  if (trace) return std::make_shared<Cell>(spec, TraceNode{weak_from_this(), id});
  return std::make_shared<Cell>(spec, EagerNode{shared_from_this(), id});
}

void Record::set_grad(const CellPtr& cell, ValueId g) {
  if (trace) grads.insert_or_assign(cell.get(), g);
  else cell->gradient = tape.read(g);
}

ValueId Record::require_grad(const CellPtr& cell) {
  if (trace) {
    auto it = grads.find(cell.get());
    if (it == grads.end())
      throw std::invalid_argument("missing gradient; call backward before step or clip_grad_norm_");
    return it->second;
  }
  if (!cell->gradient)
    throw std::invalid_argument("missing gradient; call backward before step or clip_grad_norm_");
  Spec spec{cell->gradient->shape(), cell->gradient->storage().device(),
            cell->gradient->dtype(), false};
  return bind(std::make_shared<Cell>(spec, *cell->gradient));
}

}  // namespace tilefusion::api
