module;
#include <tilefusion/host/execution.hpp>

export module tilefusion.api;
import std;
export import tilefusion.frontend;

namespace tilefusion::api {
struct Cell;
struct Access;
}  // namespace tilefusion::api

export namespace tilefusion::api {

// Copies share the identity of a leaf. detach() and data() take value snapshots.
class Tensor {
 public:
  explicit Tensor(frontend::Tensor data, bool requires_grad = false);
  frontend::Tensor data() const;
  std::vector<Extent> shape() const;
  DType dtype() const;
  Device device() const;
  bool requires_grad() const;
  [[nodiscard]] std::uintptr_t id() const noexcept;
  Tensor detach() const;
  Tensor view(std::vector<Extent> shape) const;
  Tensor reshape(std::vector<Extent> shape) const { return view(std::move(shape)); }
  Tensor permute(std::vector<std::size_t> order) const;
  Tensor transpose(std::int64_t dim0, std::int64_t dim1) const;
  Tensor copy(Device device, host::Stream stream = {}) const;
  std::optional<Tensor> grad() const;
  void backward() const;
  void zero_grad() const;

 private:
  friend struct Access;
  explicit Tensor(std::shared_ptr<Cell> cell) : cell_(std::move(cell)) {}
  std::shared_ptr<Cell> cell_;
};

Tensor matmul(const Tensor& a, const Tensor& b);
Tensor linear(const Tensor& x, const Tensor& w, std::optional<Tensor> bias = {});
Tensor conv2d(const Tensor& x, const Tensor& w, frontend::Conv2d spec = {},
              std::optional<Tensor> bias = {});
Tensor avg_pool2d(const Tensor& x, frontend::Pool2d spec);
Tensor max_pool2d(const Tensor& x, frontend::Pool2d spec);
Tensor global_avg_pool2d(const Tensor& x);
Tensor norm(const Tensor& x, bool center, std::optional<Tensor> w = {},
            std::optional<Tensor> b = {}, double eps = 1e-5);
Tensor group_norm(const Tensor& x, Extent groups, std::optional<Tensor> w = {},
                  std::optional<Tensor> b = {}, double eps = 1e-5);
Tensor rope(const Tensor& x, const Tensor& cos, const Tensor& sin);
Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal = false,
                 std::optional<Tensor> mask = {}, std::optional<double> scale = {});
Tensor multi_head_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                            Extent num_heads, bool causal = false,
                            std::optional<Tensor> cos = {}, std::optional<Tensor> sin = {},
                            std::optional<double> scale = {});
Tensor embedding(const Tensor& weight, const Tensor& indices);
Tensor cross_entropy_loss(const Tensor& logits, const Tensor& targets);
Tensor log_softmax(const Tensor& x);
Tensor argmax_rows(const Tensor& x);
Tensor mse_loss(const Tensor& x, const Tensor& y);
Tensor add(const Tensor& x, const Tensor& y);
Tensor sub(const Tensor& x, const Tensor& y);
Tensor mul(const Tensor& x, const Tensor& y);
Tensor scale(const Tensor& x, float factor);
Tensor sum(const Tensor& x);
Tensor transpose(const Tensor& x);
Tensor transpose(const Tensor& x, std::int64_t dim0, std::int64_t dim1);
Tensor permute(const Tensor& x, std::vector<std::size_t> order);
Tensor relu(const Tensor& x);
Tensor silu(const Tensor& x);
Tensor gelu(const Tensor& x);
Tensor softmax(const Tensor& x);
Tensor swiglu(const Tensor& x, const Tensor& y);
Tensor checkpoint(const std::function<Tensor(const Tensor&)>& fn, const Tensor& x);
std::vector<Tensor> gradients(const Tensor& scalar, const std::vector<Tensor>& inputs);
void clip_grad_norm_(const std::vector<Tensor>& parameters, float max_norm);

struct Group {
  std::vector<Tensor> params;
  Tensor lr;
};

class Optimizer {
 public:
  explicit Optimizer(std::vector<Group> groups, std::optional<AdamWOptions> options = {});
  std::vector<Group> groups() const;
  Tensor lr() const;
  void zero_grad() const;
  void step(std::optional<Tensor> lr = {});

 private:
  struct State;
  std::shared_ptr<State> state_;
};

// One static signature. No callback, language object or example input survives tracing.
class Compiled {
 public:
  explicit Compiled(bool cuda_graph = true) : capture_(cuda_graph) {}
  using Function = std::function<std::vector<Tensor>(std::vector<Tensor>)>;
  void trace(const std::vector<Tensor>& inputs, const Function& fn);
  std::vector<Tensor> run(const std::vector<Tensor>& inputs);
  std::size_t compile_count() const;
  host::RunStats stats() const;
  const frontend::IRDump& last_ir_dump() const;
  void reserve_results(std::size_t n);

 private:
  struct Plan;
  std::shared_ptr<Plan> plan_;
  bool capture_;
  std::size_t reserve_ = 0;
};

}  // namespace tilefusion::api

namespace tilefusion::api {

// Module-private bridge between public Tensor handles and internal Cell state.
struct Access {
  static const std::shared_ptr<Cell>& cell(const Tensor& t) { return t.cell_; }
  static Tensor wrap(std::shared_ptr<Cell> c) { return Tensor(std::move(c)); }
};

}  // namespace tilefusion::api
