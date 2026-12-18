module;
#include "tilefusion/common/types.hpp"

module tilefusion.memory;
import std;

namespace tilefusion {
namespace {

using std::size_t;

size_t checked_add(size_t a, size_t b) {
  if (b > std::numeric_limits<size_t>::max() - a) throw std::overflow_error("arena size overflow");
  return a + b;
}

Buffer resolve(const TensorType& type, const Bindings& bindings) {
  Buffer buffer;
  for (const auto& dim : type.shape) {
    const auto extent = dim.eval(bindings);
    if (!extent) throw std::invalid_argument(extent.error());
    if (!std::in_range<size_t>(*extent)) throw std::overflow_error("extent overflow");
    buffer.shape.push_back(static_cast<size_t>(*extent));
  }
  if (std::ranges::contains(buffer.shape, 0)) return buffer;
  buffer.bytes = dtype_byte_width(type.dtype);
  for (auto n : buffer.shape) {
    if (buffer.bytes > std::numeric_limits<size_t>::max() / n) {
      throw std::overflow_error("tensor size overflow");
    }
    buffer.bytes *= n;
  }
  return buffer;
}

}  // namespace

MemoryPlan::MemoryPlan(const Graph& graph) {
  values_.reserve(graph.values().size());
  auto root_of = [&](size_t id) {
    while (values_[id].alias_of) id = *values_[id].alias_of;
    return id;
  };
  for (const auto& value : graph.values()) {
    const auto* node = std::get_if<Node>(&value.definition);
    const auto i = values_.size();
    auto end = i;
    std::optional<size_t> alias;
    if (node) {
      const auto& meta = op_table[std::to_underlying(node->op)];
      end += meta.outputs - 1;
      if (meta.tier == Tier::alias) alias = root_of(node->operands[0].index());
    }
    if (const auto* sibling = std::get_if<AdditionalResult>(&value.definition)) {
      end = values_[sibling->first.index()].last_use;
    }
    values_.push_back({value.type, end, std::holds_alternative<Input>(value.definition), alias});
    // All inputs and sibling outputs must coexist through the final result of the step.
    if (node) {
      for (auto operand : node->operands) {
        const auto r = root_of(operand.index());
        values_[r].last_use = std::max(values_[r].last_use, end);
      }
    }
  }
  for (auto id : graph.outputs()) {
    const auto r = root_of(id.index());
    values_[r].last_use = values_.size();
  }
}

ArenaPlan MemoryPlan::bind(const Bindings& bindings, size_t alignment) const {
  if (!alignment) throw std::invalid_argument("alignment must be positive");
  struct Live { size_t end, last_use; };
  std::map<size_t, Live> live;  // Ordered by aligned start address.
  ArenaPlan arena;
  arena.buffers.reserve(values_.size());
  for (const auto& value : values_) {
    const auto i = arena.buffers.size();
    auto& buffer = arena.buffers.emplace_back(resolve(value.type, bindings));
    buffer.alias_of = value.alias_of;
    if (value.input || value.alias_of || !buffer.bytes) continue;

    // A last read and a write in the same step still interfere.
    std::erase_if(live, [&](const auto& entry) { return entry.second.last_use < i; });
    const auto remainder = buffer.bytes % alignment;
    const auto bytes = checked_add(buffer.bytes, remainder ? alignment - remainder : 0);
    size_t cursor = 0;
    size_t best_gap = std::numeric_limits<size_t>::max();
    for (const auto& [start, block] : live) {
      const auto gap = start - cursor;
      if (gap >= bytes && gap < best_gap) {
        buffer.offset = cursor;
        best_gap = gap;
      }
      cursor = block.end;
    }
    if (!buffer.offset) buffer.offset = cursor;
    const auto end = checked_add(*buffer.offset, bytes);
    live.emplace(*buffer.offset, Live{end, value.last_use});
    arena.total_bytes = std::max(arena.total_bytes, end);
  }
  return arena;
}

}  // namespace tilefusion
