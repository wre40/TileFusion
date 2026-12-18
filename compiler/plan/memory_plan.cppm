export module tilefusion.memory;
import std;
export import tilefusion.graph;

export namespace tilefusion {

struct Buffer {
  std::vector<std::size_t> shape;
  std::size_t bytes = 0;
  std::optional<std::size_t> offset;    // Inputs, aliases, and empty tensors need no arena storage.
  std::optional<std::size_t> alias_of;  // Root SSA value index for zero-copy alias ops (e.g. reshape).
  bool operator==(const Buffer&) const = default;
};

struct ArenaPlan {
  std::vector<Buffer> buffers;  // Indexed by SSA value, including graph inputs.
  std::size_t total_bytes = 0;
  bool operator==(const ArenaPlan&) const = default;
};

// Only the sizes change when rebinding symbols. Lifetimes use SSA order, not byte offsets.
class MemoryPlan {
 public:
  explicit MemoryPlan(const Graph& graph);
  [[nodiscard]] ArenaPlan bind(const Bindings& bindings = {}, std::size_t alignment = 256) const;

 private:
  struct Lifetime {
    TensorType type;
    std::size_t last_use;
    bool input;
    std::optional<std::size_t> alias_of;
  };
  std::vector<Lifetime> values_;
};

}  // namespace tilefusion
