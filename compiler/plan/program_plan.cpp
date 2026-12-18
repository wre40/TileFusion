module tilefusion.plan;
import std;

namespace tilefusion {
namespace detail {

struct CanonicalPce {
  Op lowered_op;
  ProblemShape shape;
  BuiltinLowering lowering;
};

ConvGeometry extract_conv_geometry(Op op, std::span<const std::size_t> a,
                                   std::span<const std::size_t> b, const Conv2dParams& p);
ExternOpStep canonicalize_external(const Node& node, const ArenaPlan& arena, std::size_t out_idx);
CanonicalPce canonicalize_pce(const Node& node, const ArenaPlan& arena, std::size_t out_idx);

bool batch_horizontal_steps(std::vector<PlanStep>& steps, const Graph& graph,
                            const common::HardwareProfile& hw);
void shrink_arena_for_steps(ArenaPlan& arena, const Graph& graph,
                            const std::vector<PlanStep>& steps,
                            const std::vector<std::size_t>& constant_buffers,
                            std::size_t alignment = 256);
}  // namespace detail
namespace {

std::size_t resolve_alias(const ArenaPlan& arena, std::size_t id) {
  while (id < arena.buffers.size() && arena.buffers[id].alias_of) id = *arena.buffers[id].alias_of;
  return id;
}

std::size_t append_scratch(ArenaPlan& arena, std::size_t rows, std::size_t cols, DType dtype) {
  constexpr std::size_t align = 256;
  const std::size_t bytes = rows * cols * (dtype_bit_width(dtype) / 8);
  const std::size_t offset = (arena.total_bytes + align - 1) / align * align;
  const std::size_t id = arena.buffers.size();
  arena.buffers.push_back({{rows, cols}, bytes, offset});
  arena.total_bytes = offset + bytes;
  return id;
}

std::size_t append_constant(ArenaPlan& arena, std::vector<ConstantBuffer>& constants,
                            std::size_t rows, std::size_t cols, std::vector<float> values,
                            DType dtype) {
  const std::size_t id = arena.buffers.size();
  arena.buffers.push_back({{rows, cols}, values.size() * (dtype_bit_width(dtype) / 8), std::nullopt});
  constants.push_back({id, std::move(values)});
  return id;
}

std::vector<std::size_t> operand_indices(const Node& node, const ArenaPlan& arena) {
  std::vector<std::size_t> ids;
  ids.reserve(node.operands.size());
  for (auto id : node.operands) ids.push_back(resolve_alias(arena, id.index()));
  return ids;
}

std::vector<std::size_t> output_indices(std::size_t first, std::size_t count) {
  std::vector<std::size_t> ids;
  ids.reserve(count);
  for (std::size_t j = 0; j < count; ++j) ids.push_back(first + j);
  return ids;
}

void emit_winograd(KernelDAG& dag, ArenaPlan& arena, std::vector<ConstantBuffer>& constants,
                   std::vector<std::size_t>& constant_ids, std::size_t out_val, Op origin_op,
                   DType dtype, const ConvGeometry& geom, const std::vector<std::size_t>& ins,
                   std::size_t out_buf, WinogradTile tile) {
  auto wino = winograd_symbolic(geom, tile);
  const std::size_t planes = wino.planes;
  const std::size_t out_sq = wino.tile_out * wino.tile_out;
  const auto g_buf = append_constant(arena, constants, planes, 9, std::move(wino.g_matrix), dtype);
  const auto bt_buf = append_constant(arena, constants, planes, planes, std::move(wino.bt_matrix), dtype);
  const auto at_buf = append_constant(arena, constants, out_sq, planes, std::move(wino.at_matrix), dtype);
  constant_ids.push_back(g_buf);
  constant_ids.push_back(bt_buf);
  constant_ids.push_back(at_buf);
  const auto u_buf = append_scratch(arena, planes, geom.cin * geom.cout, dtype);
  const auto v_buf = append_scratch(arena, planes, wino.tiles * geom.cin, dtype);
  const auto m_buf = append_scratch(arena, planes * wino.tiles, geom.cout, dtype);
  const auto t_buf = append_scratch(arena, out_sq, wino.tiles * geom.cout, dtype);
  dag.value_dtypes.resize(arena.buffers.size(), dtype);

  auto push_stage = [&](BuiltinLowering lowered, ProblemShape shape,
                        std::vector<std::size_t> s_in, std::vector<std::size_t> s_out,
                        std::uint32_t stg) {
    KernelNode kn;
    kn.output = out_val;
    kn.output_count = 1;
    kn.origin_op = origin_op;
    kn.storage = dtype;
    kn.shape = shape;
    kn.inputs = std::move(s_in);
    kn.outputs = std::move(s_out);
    kn.stage = stg;
    kn.program = std::move(lowered.program);
    kn.options = std::move(lowered.options);
    dag.nodes.push_back(std::move(kn));
  };
  push_stage(std::move(wino.filter), wino.filter_shape, {g_buf, ins[1]}, {u_buf}, 0);
  push_stage(std::move(wino.input), wino.input_shape, {bt_buf, ins[0]}, {v_buf}, 1);
  push_stage(std::move(wino.bmm), wino.bmm_shape, {v_buf, u_buf}, {m_buf}, 2);
  push_stage(std::move(wino.inverse), wino.inverse_shape, {at_buf, m_buf}, {t_buf}, 3);
  push_stage(std::move(wino.untile), wino.untile_shape, {t_buf}, {out_buf}, 4);
}

void emit_online(KernelDAG& dag, ArenaPlan& arena, std::size_t out_val, Op origin_op, DType dtype,
                 OnlineDecomposition decomp, const std::vector<std::size_t>& ins,
                 std::size_t out_buf) {
  std::vector<std::size_t> stats;
  stats.reserve(decomp.stat_count);
  for (std::size_t s = 0; s < decomp.stat_count; ++s) {
    stats.push_back(append_scratch(arena, decomp.reduce_shape.m, 1, dtype));
  }
  dag.value_dtypes.resize(arena.buffers.size(), dtype);

  std::vector<std::size_t> red_in(ins.begin(), ins.begin() + decomp.reduce_input_count);
  std::vector<std::size_t> app_in = ins;
  app_in.insert(app_in.end(), stats.begin(), stats.end());

  auto push_stage = [&](BuiltinLowering lowered, ProblemShape shape,
                        std::vector<std::size_t> s_in, std::vector<std::size_t> s_out,
                        std::uint32_t stg) {
    KernelNode kn;
    kn.output = out_val;
    kn.output_count = 1;
    kn.origin_op = origin_op;
    kn.storage = dtype;
    kn.shape = shape;
    kn.inputs = std::move(s_in);
    kn.outputs = std::move(s_out);
    kn.stage = stg;
    kn.program = std::move(lowered.program);
    kn.options = std::move(lowered.options);
    dag.nodes.push_back(std::move(kn));
  };
  push_stage(std::move(decomp.reduce), decomp.reduce_shape, std::move(red_in), std::move(stats), 0);
  push_stage(std::move(decomp.apply), decomp.apply_shape, std::move(app_in), {out_buf}, 1);
}

}  // namespace

CompiledPlan compile(Graph graph, const common::HardwareProfile& hardware, const Bindings& bindings,
                     PassFlags flags, OptStats* stats) {
  if (flags.graph_simplify) graph = simplify_graph(graph, stats);

  auto arena = MemoryPlan(graph).bind(bindings);
  if (stats) stats->arena_bytes_before = arena.total_bytes;

  KernelDAG dag;
  for (auto out : graph.outputs()) dag.graph_outputs.push_back(resolve_alias(arena, out.index()));
  dag.value_dtypes.reserve(graph.values().size());
  for (const auto& v : graph.values()) dag.value_dtypes.push_back(v.type.dtype);

  std::vector<ConstantBuffer> constants;
  std::vector<std::size_t> constant_ids;
  std::map<std::size_t, ExternOpStep> extern_steps;

  for (std::size_t i = 0; i < graph.values().size(); ++i) {
    const auto& value = graph.values()[i];
    const auto* node = std::get_if<Node>(&value.definition);
    if (!node) continue;
    const auto& meta = op_table[std::to_underlying(node->op)];
    if (meta.tier == Tier::alias) continue;  // Zero-copy metadata alias (e.g. reshape).

    auto ins = operand_indices(*node, arena);
    auto outs = output_indices(i, meta.outputs);

    if (meta.tier == Tier::external) {
      extern_steps.emplace(i, detail::canonicalize_external(*node, arena, i));
      KernelNode kn;
      kn.output = i;
      kn.output_count = meta.outputs;
      kn.origin_op = node->op;
      kn.storage = value.type.dtype;
      kn.inputs = std::move(ins);
      kn.outputs = std::move(outs);
      kn.is_external = true;
      dag.nodes.push_back(std::move(kn));
      continue;
    }

    if (value.type.dtype != DType::f32 && value.type.dtype != DType::f16)
      throw std::invalid_argument("unsupported storage dtype for PCE lowering");

    const auto dtype = value.type.dtype;

    if (node->op == Op::conv2d_winograd_3x3 || node->op == Op::conv2d_im2col) {
      const auto& p = std::get<Conv2dParams>(node->params);
      const auto geom = detail::extract_conv_geometry(
          node->op, arena.buffers[node->operands[0].index()].shape,
          arena.buffers[node->operands[1].index()].shape, p);
      const ConvAlgo algo = (flags.algo_select && is_winograd_eligible(geom))
                                ? select_conv_algo(geom, hardware, dtype)
                                : (node->op == Op::conv2d_winograd_3x3 ? ConvAlgo::winograd_3x3
                                                                       : ConvAlgo::im2col);
      if (is_winograd(algo)) {
        if (stats) ++stats->conv_winograd_selected;
        const auto tile = algo == ConvAlgo::winograd_f4x4 ? WinogradTile::f4x4 : WinogradTile::f2x2;
        emit_winograd(dag, arena, constants, constant_ids, i, node->op, dtype, geom, ins, outs[0], tile);
        continue;
      }
      if (stats && is_winograd_eligible(geom)) ++stats->conv_im2col_selected;
      Node im2col_node{Op::conv2d_im2col, node->operands, node->params};
      auto canon = detail::canonicalize_pce(im2col_node, arena, i);
      KernelNode kn;
      kn.output = i;
      kn.output_count = meta.outputs;
      kn.origin_op = Op::conv2d_im2col;
      kn.storage = dtype;
      kn.shape = canon.shape;
      kn.inputs = std::move(ins);
      kn.outputs = std::move(outs);
      kn.program = std::move(canon.lowering.program);
      kn.options = std::move(canon.lowering.options);
      dag.nodes.push_back(std::move(kn));
      continue;
    }

    auto canon = detail::canonicalize_pce(*node, arena, i);
    if (flags.algo_select && canon.lowered_op == node->op) {
      if (auto decomp = select_online_decomposition(node->op, canon.shape, node->params, hardware, dtype)) {
        if (stats) ++stats->online_decompositions;
        emit_online(dag, arena, i, node->op, dtype, std::move(*decomp), ins, outs[0]);
        continue;
      }
    }

    KernelNode kn;
    kn.output = i;
    kn.output_count = meta.outputs;
    kn.origin_op = canon.lowered_op;
    kn.storage = dtype;
    kn.shape = canon.shape;
    kn.inputs = std::move(ins);
    kn.outputs = std::move(outs);
    kn.program = std::move(canon.lowering.program);
    kn.options = std::move(canon.lowering.options);
    dag.nodes.push_back(std::move(kn));
  }

  const bool dag_rewritten = optimize_dag(dag, hardware, flags, stats);

  const auto order = topo_order_alive(dag);
  std::vector<KernelNode> ordered_nodes;
  ordered_nodes.reserve(order.size());
  for (auto idx : order) ordered_nodes.push_back(std::move(dag.nodes[idx]));

  std::vector<PlanStep> steps;
  steps.reserve(ordered_nodes.size());
  for (auto& kn : ordered_nodes) {
    if (kn.is_external) {
      steps.push_back({kn.output, kn.output_count, extern_steps.at(kn.output),
                       std::move(kn.inputs), std::move(kn.outputs), kn.stage});
    } else if (kn.pre_lowered) {
      steps.push_back({kn.output, kn.output_count, std::move(*kn.pre_lowered),
                       std::move(kn.inputs), std::move(kn.outputs), kn.stage});
    } else {
      auto sk = schedule_and_specialize(kn.program, kn.options, kn.shape, hardware, kn.storage);
      steps.push_back({kn.output, kn.output_count, std::move(sk),
                       std::move(kn.inputs), std::move(kn.outputs), kn.stage});
    }
  }

  const bool batched = flags.fusion && detail::batch_horizontal_steps(steps, graph, hardware);
  if (flags.shrink_arena || dag_rewritten || batched) {
    detail::shrink_arena_for_steps(arena, graph, steps, constant_ids);
  }
  if (stats) stats->arena_bytes_after = arena.total_bytes;
  return {std::move(graph), std::move(arena), std::move(steps), std::move(constants)};
}

}  // namespace tilefusion
