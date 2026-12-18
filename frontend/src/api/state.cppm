module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api:state;
import std;
import tilefusion.frontend;

namespace tilefusion::api {

using Value = frontend::Tensor;
using Shape = TensorShape;
using Entry = frontend::CompiledEntry;

struct Cell;
struct Record;
using CellPtr = std::shared_ptr<Cell>;
using Effect = std::function<void(std::span<const CellPtr>)>;
using ImplicitInput = std::function<CellPtr()>;

// Fixed parameter slot inside a compiled graph. Historical reads take independent
// snapshots from host::Executable and cannot be overwritten by later steps.
struct Slot {
  std::shared_ptr<Entry> owner;
  std::size_t index;
};

// Materialized eager output whose backward tape has already been released.
struct Snapshot {
  Value data;
};

// Live eager intermediate: owns its recording session until consumed or dropped.
struct EagerNode {
  std::shared_ptr<Record> record;
  ValueId id;
};

// Trace-only symbol: non-owning reference that expires when TraceScope exits.
struct TraceNode {
  std::weak_ptr<Record> record;
  ValueId id;
};

struct Spec {
  Shape shape;
  Device device;
  DType dtype = DType::f32;
  bool grad = false;
  bool operator==(const Spec&) const = default;
};

// Ownership model:
// - Leaves hold Value or Slot (never a recording session).
// - Live eager intermediates hold EagerNode (strong ref to Record).
// - Trace symbols hold TraceNode (weak ref to Record, zero cycles).
// - Backward-consumed eager outputs hold Snapshot (data only, tape released).
struct Cell {
  Spec spec;
  std::variant<Value, Slot, Snapshot, EagerNode, TraceNode> source;
  std::optional<Value> gradient;
  std::size_t version = 0;
};

inline bool is_leaf(const Cell& cell) {
  return std::holds_alternative<Value>(cell.source) || std::holds_alternative<Slot>(cell.source);
}

struct Capture {
  CellPtr cell;
  ValueId id;
  std::size_t param_slot;
  std::size_t version;
  bool updated = false;
};

struct Record : std::enable_shared_from_this<Record> {
  Device device;
  bool trace;
  frontend::Tape tape;
  std::size_t param_count = 0;
  std::vector<Capture> captures;
  std::map<Cell*, std::size_t> slots;
  std::map<Cell*, ValueId> grads;
  std::vector<std::pair<CellPtr, ValueId>> leaves;
  std::vector<ValueId> args;
  std::vector<ImplicitInput> implicit;
  std::vector<Effect> effects;

  explicit Record(Device d);
  Record(Device d, frontend::Eager& eager);

  static Record* current_trace();
  static std::shared_ptr<Record> eager_session(Device d);
  static void end_eager_session(Device d, const Record* expected = nullptr);
  static std::shared_ptr<Record> for_ops(std::initializer_list<const Cell*> operands);
  static std::shared_ptr<Record> for_ops(std::span<const CellPtr> operands);
  static Value snapshot(const Cell& cell);

  ValueId bind(const CellPtr& cell);
  std::optional<ValueId> maybe(const CellPtr& cell);
  CellPtr make_result(ValueId id, bool grad);
  void set_grad(const CellPtr& cell, ValueId g);
  ValueId require_grad(const CellPtr& cell);
};

// Manages entry, failure rollback and exit for a single Compiled::trace().
class TraceScope {
 public:
  explicit TraceScope(std::shared_ptr<Record> session);
  ~TraceScope();
  TraceScope(const TraceScope&) = delete;
  TraceScope& operator=(const TraceScope&) = delete;
  Record& session() const { return *session_; }
  std::shared_ptr<Record> shared() const { return session_; }

 private:
  std::shared_ptr<Record> session_;
};

frontend::Eager& eager_executor(Device d);

}  // namespace tilefusion::api
