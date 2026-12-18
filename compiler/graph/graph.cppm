export module tilefusion.graph;
import std;
export import tilefusion.core;
export import tilefusion.ops;

export namespace tilefusion {

class ValueId {
 public:
  [[nodiscard]] std::size_t index() const { return index_; }
  bool operator==(const ValueId&) const = default;

 private:
  friend class GraphBuilder;
  ValueId(std::uint64_t owner, std::size_t index) : owner_(owner), index_(index) {}
  std::uint64_t owner_;
  std::size_t index_;
};

struct Input {
  std::string name;
};

struct Node {
  Op op;
  std::vector<ValueId> operands;
  OpParams params;
};

// A node defines a contiguous group of values in one step. The first carries
// the operation; further results reference it without duplicating the operation.
struct AdditionalResult {
  ValueId first;
};

struct Value {
  TensorType type;
  std::variant<Input, Node, AdditionalResult> definition;
};

class Graph {
 public:
  [[nodiscard]] std::span<const Value> values() const { return values_; }
  [[nodiscard]] std::span<const ValueId> outputs() const { return outputs_; }
  [[nodiscard]] std::string dump() const;

 private:
  friend class GraphBuilder;
  Graph() = default;
  std::vector<Value> values_;
  std::vector<ValueId> outputs_;
};

class GraphBuilder {
 public:
  GraphBuilder();
  GraphBuilder(const GraphBuilder&) = delete;
  GraphBuilder& operator=(const GraphBuilder&) = delete;

  ValueId input(std::string name, TensorType type);
  // References may be invalidated when the builder appends a value.
  [[nodiscard]] const Value& value(ValueId id) const;
  [[nodiscard]] const TensorType& type(ValueId id) const { return value(id).type; }
  ValueId emit(Op op, std::vector<ValueId> operands, OpParams params = {});
  std::vector<ValueId> emit_all(Op op, std::vector<ValueId> operands, OpParams params = {});
  [[nodiscard]] Graph finish(std::vector<ValueId> outputs) &&;

 private:
  std::uint64_t owner_;
  Graph graph_;

  ValueId append(Value value);
  void check_ownership(std::span<const ValueId> ids) const;
  TensorType infer(Op op, std::span<const ValueId> operands, const OpParams& params) const;
  std::vector<TensorType> infer_all(Op op, std::span<const ValueId> operands, const OpParams& params) const;
};

}  // namespace tilefusion
