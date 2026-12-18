module tilefusion.opt;
import std;

namespace tilefusion {
namespace {

bool is_commutative(Op op) {
  return op == Op::add || op == Op::mul || op == Op::maximum;
}

bool is_layout_agnostic_unary(Op op) {
  return op == Op::relu || op == Op::relu_grad || op == Op::gelu ||
         op == Op::sigmoid || op == Op::rsqrt;
}

bool is_layout_agnostic_same_shape_binary(Op op) {
  return op == Op::add || op == Op::sub || op == Op::mul ||
         op == Op::maximum || op == Op::gelu_grad;
}

struct NodeKey {
  Op op;
  std::vector<std::size_t> operands;
  OpParams params;
  auto operator<=>(const NodeKey&) const = default;
};

struct RewriteNode {
  Op op;
  std::vector<std::size_t> operands;  // Indices into rewritten node/input space.
  OpParams params;
  TensorType type;
  std::size_t outputs = 1;
};

}  // namespace

Graph simplify_graph(const Graph& graph, OptStats* stats) {
  const auto values = graph.values();
  const std::size_t n = values.size();

  std::size_t nodes_before = 0;
  for (const auto& v : values) {
    if (std::holds_alternative<Node>(v.definition)) ++nodes_before;
  }
  if (stats) stats->graph_nodes_before += nodes_before;

  // Forward rewrite into a flat IR table so permute/reshape composition and
  // layout-agnostic elementwise pull-through can create synthetic simplified nodes.
  struct Entry {
    bool is_input = false;
    std::string input_name;
    bool is_additional = false;
    std::size_t primary = 0;
    RewriteNode node{};
    TensorType type{};
  };
  std::vector<Entry> entries;
  entries.reserve(n + 16);
  std::vector<std::size_t> canon(n, 0);
  std::map<NodeKey, std::size_t> cse;

  auto emit_or_cse = [&](Op op, std::vector<std::size_t> ops, OpParams params,
                         TensorType type) -> std::size_t {
    std::vector<std::size_t> key_ops = ops;
    if (is_commutative(op) && key_ops.size() == 2 && key_ops[0] > key_ops[1]) {
      std::swap(key_ops[0], key_ops[1]);
    }
    NodeKey key{op, std::move(key_ops), params};
    if (auto it = cse.find(key); it != cse.end()) return it->second;

    const auto& meta = op_table[std::to_underlying(op)];
    const std::size_t idx = entries.size();
    entries.push_back({false, {}, false, idx,
                       RewriteNode{op, std::move(ops), std::move(params), type, meta.outputs},
                       type});
    for (std::size_t j = 1; j < meta.outputs; ++j) {
      TensorType extra_ty = type;
      if (op == Op::flash_attn_causal || op == Op::flash_attn_full) {
        extra_ty.shape.back() = Dim(1);
      }
      entries.push_back({false, {}, true, idx, {}, std::move(extra_ty)});
    }
    cse.emplace(std::move(key), idx);
    return idx;
  };

  for (std::size_t i = 0; i < n; ++i) {
    if (const auto* inp = std::get_if<Input>(&values[i].definition)) {
      canon[i] = entries.size();
      entries.push_back({true, inp->name, false, entries.size(), {}, values[i].type});
      continue;
    }
    if (std::holds_alternative<AdditionalResult>(values[i].definition)) continue;

    const auto& node = std::get<Node>(values[i].definition);
    const auto& meta = op_table[std::to_underlying(node.op)];
    std::vector<std::size_t> ops;
    ops.reserve(node.operands.size());
    for (auto id : node.operands) ops.push_back(canon[id.index()]);

    // 1. Identity & chained reshape elimination.
    if (node.op == Op::reshape) {
      std::size_t src_id = ops[0];
      while (!entries[src_id].is_input && !entries[src_id].is_additional &&
             entries[src_id].node.op == Op::reshape) {
        src_id = entries[src_id].node.operands[0];
      }
      if (entries[src_id].type == values[i].type) {
        canon[i] = src_id;
        continue;
      }
      canon[i] = emit_or_cse(Op::reshape, {src_id}, node.params, values[i].type);
      continue;
    }

    // 2. Involution cancellation: transpose(transpose(x)) -> x.
    if (node.op == Op::transpose) {
      const auto& src = entries[ops[0]];
      if (!src.is_input && !src.is_additional && src.node.op == Op::transpose) {
        canon[i] = src.node.operands[0];
        continue;
      }
    }

    // 3. Permute simplification: identity, composition/cancellation, and
    //    pull-through across layout-agnostic elementwise ops (eliminates NHWC<->NCHW pairs).
    if (node.op == Op::permute) {
      const auto p2 = std::get<PermuteParams>(node.params);
      if (p2.is_identity()) {
        canon[i] = ops[0];
        continue;
      }
      const auto& src = entries[ops[0]];
      if (!src.is_input && !src.is_additional && src.node.op == Op::permute) {
        const auto p1 = std::get<PermuteParams>(src.node.params);
        if (p1.rank == p2.rank) {
          const auto comp = PermuteParams::compose(p1, p2);
          if (comp.is_identity()) {
            canon[i] = src.node.operands[0];
            continue;
          }
          canon[i] = emit_or_cse(Op::permute, {src.node.operands[0]}, comp, values[i].type);
          continue;
        }
      }
      // Pull inverse permute upward across chains of layout-agnostic elementwise ops:
      // e.g. perm(NHWC, relu(add(perm(NCHW, c1), perm(NCHW, c2)))) -> relu(add(c1, c2)).
      auto permute_type = [&](const TensorType& t) -> TensorType {
        Shape s;
        s.reserve(p2.rank);
        for (std::uint8_t d = 0; d < p2.rank; ++d) s.push_back(t.shape[p2.order[d]]);
        return {t.dtype, std::move(s)};
      };
      auto single_axis_concrete_shape = [&](const TensorType& t) -> std::optional<TensorShape> {
        if (t.shape.size() != p2.rank) return std::nullopt;
        std::size_t non_unit = 0;
        std::array<Extent, TensorShape::kMaxRank> dims{};
        for (std::uint8_t d = 0; d < p2.rank; ++d) {
          const auto f = t.shape[p2.order[d]].fixed();
          if (!f || *f <= 0) return std::nullopt;
          if (*f > 1) ++non_unit;
          dims[d] = *f;
        }
        if (non_unit > 1) return std::nullopt;
        return TensorShape::from(std::span<const Extent>(dims.data(), p2.rank));
      };

      // First check if permuting the source itself is a zero-copy reshape (<=1 non-unit dim).
      if (const auto rshape = single_axis_concrete_shape(src.type)) {
        canon[i] = emit_or_cse(Op::reshape, {ops[0]}, ReshapeParams{*rshape}, values[i].type);
        continue;
      }

      std::unordered_map<std::size_t, std::optional<std::size_t>> memo;
      auto try_unpermute = [&](auto&& self, std::size_t id) -> std::optional<std::size_t> {
        if (auto it = memo.find(id); it != memo.end()) return it->second;
        if (entries[id].type.shape.size() != p2.rank) return memo[id] = std::nullopt;
        if (!entries[id].is_input && !entries[id].is_additional &&
            entries[id].node.op == Op::permute) {
          const auto p1 = std::get<PermuteParams>(entries[id].node.params);
          if (p1.rank == p2.rank && PermuteParams::compose(p1, p2).is_identity()) {
            return memo[id] = entries[id].node.operands[0];
          }
          return memo[id] = std::nullopt;
        }
        if (const auto rshape = single_axis_concrete_shape(entries[id].type)) {
          const auto ty = permute_type(entries[id].type);
          return memo[id] = emit_or_cse(Op::reshape, {id}, ReshapeParams{*rshape}, ty);
        }
        if (entries[id].is_input || entries[id].is_additional || entries[id].node.outputs != 1) {
          return memo[id] = std::nullopt;
        }
        const Op ew = entries[id].node.op;
        const auto params = entries[id].node.params;
        const auto ty = permute_type(entries[id].type);
        if (is_layout_agnostic_unary(ew)) {
          const auto u0 = self(self, entries[id].node.operands[0]);
          if (!u0) return memo[id] = std::nullopt;
          return memo[id] = emit_or_cse(ew, {*u0}, params, ty);
        }
        if (ew == Op::scale && entries[id].node.operands.size() == 2) {
          const auto s_id = entries[id].node.operands[1];
          const auto u0 = self(self, entries[id].node.operands[0]);
          if (!u0) return memo[id] = std::nullopt;
          return memo[id] = emit_or_cse(Op::scale, {*u0, s_id}, params, ty);
        }
        if (is_layout_agnostic_same_shape_binary(ew) && entries[id].node.operands.size() == 2) {
          const auto op0 = entries[id].node.operands[0];
          const auto op1 = entries[id].node.operands[1];
          const auto u0 = self(self, op0);
          if (!u0) return memo[id] = std::nullopt;
          const auto u1 = self(self, op1);
          if (!u1) return memo[id] = std::nullopt;
          return memo[id] = emit_or_cse(ew, {*u0, *u1}, params, ty);
        }
        return memo[id] = std::nullopt;
      };
      if (const auto pulled = try_unpermute(try_unpermute, ops[0])) {
        canon[i] = *pulled;
        continue;
      }
    }

    const std::size_t out_id = emit_or_cse(node.op, std::move(ops), node.params, values[i].type);
    for (std::size_t j = 0; j < meta.outputs; ++j) canon[i + j] = out_id + j;
  }

  // Backward DCE from canonicalized graph outputs.
  const std::size_t m = entries.size();
  std::vector<bool> live(m, false);
  std::vector<std::size_t> worklist;
  for (auto out : graph.outputs()) {
    const auto id = canon[out.index()];
    if (!live[id]) {
      live[id] = true;
      worklist.push_back(id);
    }
  }
  while (!worklist.empty()) {
    const auto id = worklist.back();
    worklist.pop_back();
    const auto& e = entries[id];
    if (e.is_input) continue;
    if (e.is_additional) {
      if (!live[e.primary]) {
        live[e.primary] = true;
        worklist.push_back(e.primary);
      }
      continue;
    }
    for (auto op_id : e.node.operands) {
      if (!live[op_id]) {
        live[op_id] = true;
        worklist.push_back(op_id);
      }
    }
  }

  // Rebuild clean Graph preserving ALL Inputs in exact original order.
  GraphBuilder builder;
  std::vector<std::optional<ValueId>> rebuilt(m);
  std::size_t nodes_after = 0;
  for (std::size_t i = 0; i < m; ++i) {
    if (entries[i].is_input) rebuilt[i] = builder.input(entries[i].input_name, entries[i].type);
  }
  for (std::size_t i = 0; i < m; ++i) {
    const auto& e = entries[i];
    if (e.is_input || e.is_additional) continue;
    bool any_live = false;
    for (std::size_t j = 0; j < e.node.outputs; ++j) any_live = any_live || live[i + j];
    if (!any_live) continue;

    std::vector<ValueId> new_ops;
    new_ops.reserve(e.node.operands.size());
    for (auto op_id : e.node.operands) new_ops.push_back(*rebuilt[op_id]);
    auto out_ids = builder.emit_all(e.node.op, std::move(new_ops), e.node.params);
    for (std::size_t j = 0; j < out_ids.size(); ++j) rebuilt[i + j] = out_ids[j];
    ++nodes_after;
  }

  std::vector<ValueId> new_outputs;
  new_outputs.reserve(graph.outputs().size());
  for (auto out : graph.outputs()) new_outputs.push_back(*rebuilt[canon[out.index()]]);
  if (stats) stats->graph_nodes_after += nodes_after;
  return std::move(builder).finish(std::move(new_outputs));
}

}  // namespace tilefusion
