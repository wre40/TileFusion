#include "pce_oracle.hpp"

namespace tilefusion::pce::detail {
std::size_t view_input_size(const View& v, Shape virtual_shape, std::size_t grid_batch);
void load_view_tile(const View& v, Input in, Shape virtual_shape, Shape tile_shape,
                    std::size_t row0, std::size_t col0, std::size_t batch, std::size_t k_coord,
                    float pad, std::span<float> dst);
}  // namespace tilefusion::pce::detail

namespace tilefusion::pce {
namespace {

using std::size_t;

size_t elements(Shape shape) {
  if (shape[0] && shape[1] > std::vector<float>().max_size() / shape[0]) {
    throw std::length_error("oracle: shape too large");
  }
  return shape[0] * shape[1];
}

struct Value {
  Shape shape;
  std::vector<float> data;

  float operator()(size_t i, size_t j) const { return data[i * shape[1] + j]; }

  explicit Value(Shape s, float fill = 0) : shape(s), data(elements(s), fill) {}
};

Value evaluate(const Instruction& op, const std::vector<Value>& slots,
               const std::function<size_t(const std::string&)>& extent) {
  if (op.op == Op::literal) return Value(op.type.shape, op.literal);
  if (op.op == Op::dim_extent) return Value(op.type.shape, static_cast<float>(extent(op.dim)));
  auto arg = [&](size_t n) -> const Value& { return slots[op.args[n]]; };
  const auto& x = arg(0);
  const auto [rows, cols] = op.type.shape;
  Value out(op.type.shape);
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      auto at = [&](size_t n) {
        const auto& t = arg(n);
        return t(t.shape[0] == 1 ? 0 : i, t.shape[1] == 1 ? 0 : j);
      };
      auto& result = out.data[i * cols + j];
      switch (op.op) {
        case Op::literal:
        case Op::dim_extent:
        case Op::scalar_param: std::unreachable();
        case Op::cast:
          if (op.type.dtype == DType::f16) result = static_cast<float>(static_cast<_Float16>(at(0)));
          else result = static_cast<float>(at(0));
          break;
        case Op::add: result = at(0) + at(1); break;
        case Op::sub: result = at(0) - at(1); break;
        case Op::mul: result = at(0) * at(1); break;
        case Op::div: result = at(0) / at(1); break;
        case Op::ge: result = at(0) >= at(1); break;
        case Op::lt: result = at(0) < at(1); break;
        case Op::select: result = at(0) ? at(1) : at(2); break;
        case Op::exp: result = std::exp(at(0)); break;
        case Op::log: result = std::log(at(0)); break;
        case Op::sqrt: result = std::sqrt(at(0)); break;
        case Op::rsqrt: result = 1 / std::sqrt(at(0)); break;
        case Op::silu: result = at(0) / (1 + std::exp(-at(0))); break;
        case Op::transpose: result = x(j, i); break;
        case Op::left_half: result = x(i, j); break;
        case Op::right_half: result = x(i, j + cols); break;
        case Op::concat:
          result = j < x.shape[1] ? x(i, j) : arg(1)(i, j - x.shape[1]);
          break;
        case Op::row_sum:
          for (size_t k = 0; k < x.shape[1]; ++k) result += x(i, k);
          break;
        case Op::row_max:
          result = -std::numeric_limits<float>::infinity();
          for (size_t k = 0; k < x.shape[1]; ++k) result = std::max(result, x(i, k));
          break;
        case Op::dot:
          if (op.args.size() == 3) result = arg(2)(i, j);
          for (size_t k = 0; k < x.shape[1]; ++k) result += x(i, k) * arg(1)(k, j);
          break;
      }
    }
  }
  return out;
}

std::vector<Value> invoke(const Payload& payload, const Call& call,
                          const std::vector<Value>& block,
                          const std::function<size_t(const std::string&)>& extent) {
  std::vector<Value> slots;
  for (auto id : call.args) slots.push_back(block[id]);
  for (const auto& op : payload.ops) slots.push_back(evaluate(op, slots, extent));
  std::vector<Value> out;
  out.reserve(payload.results.size());
  for (auto id : payload.results) out.push_back(slots[id]);
  return out;
}

}  // namespace

Outputs run_oracle(const Kernel& kernel, const Dimensions& dims, std::span<const Input> inputs) {
  const auto& ir = kernel.program();
  if (inputs.size() + ir.stores.size() != ir.tensors.size()) throw std::invalid_argument("oracle: input count");
  for (const auto& [name, expected] : ir.full_axes) {
    auto it = dims.find(name);
    if (it != dims.end() && it->second != expected) {
      throw std::invalid_argument("oracle: full-axis mismatch for " + name);
    }
  }
  auto extent = [&](const std::string& dim) -> size_t {
    if (dim == "1") return 1;
    if (const auto it = dims.find(dim); it != dims.end()) return it->second;
    if (const auto it = ir.full_axes.find(dim); it != ir.full_axes.end()) return it->second;
    throw std::invalid_argument("oracle: missing dimension " + dim);
  };
  std::vector<Shape> shapes;
  for (const auto& tensor : ir.tensors) {
    shapes.push_back({extent(tensor.shape[0]), extent(tensor.shape[1])});
  }
  const size_t batches =
      (!ir.grid.empty() && ir.grid[0].dim == "B") ? extent(ir.grid[0].dim) : 1;
  std::vector<View> input_views(inputs.size());
  auto scan_views = [&](const Block& b) {
    for (const auto& binding : b.bindings) {
      if (const auto* s = std::get_if<Slice>(&binding))
        if (has_view(s->view)) input_views[s->tensor] = s->view;
    }
  };
  scan_views(ir.prologue);
  if (ir.reduce) scan_views(ir.reduce->step);
  scan_views(ir.body);
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].size() != detail::view_input_size(input_views[i], shapes[i], batches)) {
      throw std::invalid_argument("oracle: wrong input size for " + ir.tensors[i].name);
    }
  }

  Outputs outputs;
  std::vector<std::vector<bool>> written;
  for (size_t id = inputs.size(); id < shapes.size(); ++id) {
    const size_t mult = ir.stores[id - inputs.size()].batched ? batches : 1;
    const auto n = mult * elements(shapes[id]);
    outputs.emplace_back(n);
    written.emplace_back(n);
  }
  std::vector<size_t> coords(ir.grid.size() + 1);  // Last slot is the reduction coordinate.

  // Only visit the intersection: loads retain pad outside it, stores discard it.
  auto overlap = [&](const Offsets& offsets, Shape tile, Shape tensor, auto visit) {
    const size_t row = offsets[0] ? coords[*offsets[0]] : 0;
    const size_t col = offsets[1] ? coords[*offsets[1]] : 0;
    if (row >= tensor[0] || col >= tensor[1]) return;
    const auto rows = std::min(tile[0], tensor[0] - row);
    const auto cols = std::min(tile[1], tensor[1] - col);
    for (size_t i = 0; i < rows; ++i) {
      for (size_t j = 0; j < cols; ++j) {
        visit(i * tile[1] + j, (row + i) * tensor[1] + col + j);
      }
    }
  };

  auto execute = [&](const Block& block, std::vector<Value> slots) {
    for (const auto& binding : block.bindings) {
      if (const auto* slice = std::get_if<Slice>(&binding)) {
        auto& tile = slots.emplace_back(slice->type.shape, slice->pad);
        const auto id = slice->tensor;
        const size_t r0 = slice->offsets[0] ? coords[*slice->offsets[0]] : 0;
        const size_t c0 = slice->offsets[1] ? coords[*slice->offsets[1]] : 0;
        const size_t batch = is_batched_view(slice->view) ? coords[0] : 0;
        detail::load_view_tile(slice->view, inputs[id], shapes[id], tile.shape,
                               r0, c0, batch, coords.back(), slice->pad, tile.data);
      } else if (const auto* coord = std::get_if<Coord>(&binding)) {
        auto& tile = slots.emplace_back(coord->type.shape);
        const size_t base = coord->coord ? coords[*coord->coord] : 0;
        std::iota(tile.data.begin(), tile.data.end(), base);
      } else {
        const auto& call = std::get<Call>(binding);
        auto produced = invoke(ir.payloads[call.payload], call, slots, extent);
        for (auto& v : produced) slots.push_back(std::move(v));
      }
    }
    return slots;
  };

  auto map = [&](auto& self, size_t depth) -> void {
    if (depth < ir.grid.size()) {
      const auto& axis = ir.grid[depth];
      const auto end = extent(axis.dim);
      for (auto& i = coords[depth]; i < end; i += axis.step) self(self, depth + 1);
      coords[depth] = 0;
      return;
    }
    auto pro = execute(ir.prologue, {});
    std::vector<Value> states;
    if (const auto& reduce = ir.reduce) {
      for (const auto& init : reduce->inits) states.emplace_back(init.tile.shape, init.value);
      const size_t lo = reduce->lower ? coords[reduce->lower->coord] + reduce->lower->step_offset : 0;
      size_t end = extent(reduce->axis.dim);
      if (reduce->upper)
        end = std::min(end, coords[reduce->upper->coord] + reduce->upper->step_offset);
      for (coords.back() = lo; coords.back() < end; coords.back() += reduce->axis.step) {
        auto step_in = pro;
        for (auto& s : states) step_in.push_back(std::move(s));
        auto slots = execute(reduce->step, std::move(step_in));
        states.clear();
        for (auto id : reduce->step.results) states.push_back(std::move(slots[id]));
      }
    }
    for (auto& s : states) pro.push_back(std::move(s));
    const auto slots = execute(ir.body, std::move(pro));
    for (size_t n = 0; n < ir.stores.size(); ++n) {
      const auto& store = ir.stores[n];
      const auto& tile = slots[store.value];
      const size_t base = store.batched ? coords[0] * elements(shapes[inputs.size() + n]) : 0;
      overlap(store.offsets, tile.shape, shapes[inputs.size() + n], [&](size_t t, size_t i) {
        if (written[n][base + i]) throw std::logic_error("oracle: overlapping stores");
        written[n][base + i] = true;
        outputs[n][base + i] = tile.data[t];
      });
    }
  };
  map(map, 0);
  for (const auto& mask : written) {
    if (std::ranges::contains(mask, false)) throw std::logic_error("oracle: missing store");
  }
  return outputs;
}

}  // namespace tilefusion::pce
