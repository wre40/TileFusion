module tilefusion.opt;
import std;

namespace tilefusion {
namespace {

std::size_t get_or_add_transpose_payload(pce::SymbolicProgram& prog, const pce::SymTile& in_type) {
  const pce::SymTile out_type{{in_type.shape[1], in_type.shape[0]}, in_type.dtype};
  for (std::size_t i = 0; i < prog.payloads.size(); ++i) {
    const auto& fn = prog.payloads[i];
    if (fn.params.size() == 1 && fn.params[0] == in_type &&
        fn.ops.size() == 1 && fn.ops[0].op == pce::Op::transpose &&
        fn.ops[0].args.size() == 1 && fn.ops[0].args[0] == 0 &&
        fn.results.size() == 1 && fn.results[0] == 1 &&
        fn.result_types.size() == 1 && fn.result_types[0] == out_type) {
      return i;
    }
  }
  pce::SymPayload fn;
  fn.name = "_tf_abs_t" + std::to_string(prog.payloads.size());
  fn.params = {in_type};
  fn.ops.push_back({pce::Op::transpose, {0}, out_type});
  fn.results = {1};
  fn.result_types = {out_type};
  prog.payloads.push_back(std::move(fn));
  return prog.payloads.size() - 1;
}

std::size_t binding_result_count(const pce::SymbolicProgram& prog,
                                 const std::variant<pce::SymSlice, pce::Call, pce::SymCoord>& b) {
  if (const auto* call = std::get_if<pce::Call>(&b)) {
    return prog.payloads[call->payload].result_types.size();
  }
  return 1;
}

// Rewrite all SymSlices in `blk` that read `tensor_idx`: swap offsets & shape,
// and insert a transpose Call right after each rewritten slice.
// Returns slot map for indices `[0 .. prefix_size + old_blk_slots - 1]`.
std::vector<std::size_t> rewrite_block_transpose(pce::SymbolicProgram& prog, pce::SymBlock& blk,
                                                 const std::vector<std::size_t>& prefix_map,
                                                 std::size_t new_prefix_size,
                                                 std::size_t tensor_idx) {
  std::vector<std::size_t> slot_map = prefix_map;
  std::vector<std::variant<pce::SymSlice, pce::Call, pce::SymCoord>> out_bindings;
  out_bindings.reserve(blk.bindings.size());
  std::size_t next_slot = new_prefix_size;

  for (auto& b : blk.bindings) {
    if (auto* sl = std::get_if<pce::SymSlice>(&b)) {
      if (sl->tensor == tensor_idx) {
        std::swap(sl->offsets[0], sl->offsets[1]);
        std::swap(sl->type.shape[0], sl->type.shape[1]);
        const auto payload_idx = get_or_add_transpose_payload(prog, sl->type);
        const std::size_t slice_slot = next_slot++;
        out_bindings.emplace_back(*sl);
        const std::size_t call_slot = next_slot++;
        out_bindings.emplace_back(pce::Call{payload_idx, {slice_slot}});
        slot_map.push_back(call_slot);
      } else {
        slot_map.push_back(next_slot++);
        out_bindings.emplace_back(*sl);
      }
    } else if (auto* c = std::get_if<pce::SymCoord>(&b)) {
      slot_map.push_back(next_slot++);
      out_bindings.emplace_back(*c);
    } else {
      auto call = std::get<pce::Call>(b);
      for (auto& arg : call.args) arg = slot_map[arg];
      const auto nres = binding_result_count(prog, b);
      for (std::size_t r = 0; r < nres; ++r) slot_map.push_back(next_slot++);
      out_bindings.emplace_back(std::move(call));
    }
  }
  for (auto& res : blk.results) res = slot_map[res];
  blk.bindings = std::move(out_bindings);
  return slot_map;
}

std::size_t eval_sym_dim(std::string_view d, ProblemShape s) {
  if (d == "M") return s.m;
  if (d == "N") return s.n;
  if (d == "K") return s.k;
  if (d == "1") return 1;
  return 0;
}

bool absorb_into_program(pce::SymbolicProgram& prog, ProblemShape cons_shape,
                         ProblemShape prod_shape, std::size_t tensor_idx) {
  // Transpose absorption is only valid when the consumer interprets the buffer with the
  // exact same 2D (rows, cols) shape as the transpose output. Note that Op::transpose's
  // ProblemShape records its INPUT shape (M, N), so its output shape is (N, M).
  if (prod_shape.batch != 1) return false;
  const auto& tshape = prog.tensors[tensor_idx].shape;
  if (eval_sym_dim(tshape[0], cons_shape) != prod_shape.n ||
      eval_sym_dim(tshape[1], cons_shape) != prod_shape.m) {
    return false;
  }
  // Verify no viewed slices on this tensor.
  auto has_viewed = [&](const pce::SymBlock& blk) {
    for (const auto& b : blk.bindings) {
      if (const auto* sl = std::get_if<pce::SymSlice>(&b)) {
        if (sl->tensor == tensor_idx && sl->viewed) return true;
      }
    }
    return false;
  };
  if (has_viewed(prog.prologue) || has_viewed(prog.body) ||
      (prog.reduce && has_viewed(prog.reduce->step))) {
    return false;
  }

  std::swap(prog.tensors[tensor_idx].shape[0], prog.tensors[tensor_idx].shape[1]);

  // 1. Prologue
  const auto pro_map = rewrite_block_transpose(prog, prog.prologue, {}, 0, tensor_idx);
  std::size_t new_pro_slots = 0;
  for (const auto& b : prog.prologue.bindings) new_pro_slots += binding_result_count(prog, b);

  const std::size_t state_count = prog.reduce ? prog.reduce->inits.size() : 0;
  std::vector<std::size_t> post_pro_map = pro_map;
  for (std::size_t s = 0; s < state_count; ++s) post_pro_map.push_back(new_pro_slots + s);
  const std::size_t post_pro_size = new_pro_slots + state_count;

  // 2. Reduce step
  if (prog.reduce) {
    (void)rewrite_block_transpose(prog, prog.reduce->step, post_pro_map, post_pro_size, tensor_idx);
  }

  // 3. Body & stores
  const auto body_map = rewrite_block_transpose(prog, prog.body, post_pro_map, post_pro_size, tensor_idx);
  for (auto& st : prog.stores) st.value = body_map[st.value];

  try {
    pce::verify_symbolic(prog);
  } catch (...) {
    return false;
  }
  return true;
}

}  // namespace

bool fold_transposes(KernelDAG& dag, OptStats* stats) {
  bool any_changed = false;
  std::set<std::size_t> graph_outs(dag.graph_outputs.begin(), dag.graph_outputs.end());

  for (std::size_t pi = 0; pi < dag.nodes.size(); ++pi) {
    auto& prod = dag.nodes[pi];
    if (!prod.alive || prod.is_external || prod.is_multi_stage) continue;
    if (prod.origin_op != Op::transpose || prod.inputs.size() != 1 || prod.outputs.size() != 1) continue;

    const std::size_t x_buf = prod.inputs[0];
    const std::size_t t_buf = prod.outputs[0];
    if (graph_outs.contains(t_buf)) continue;
    if (dag.value_dtypes[x_buf] != dag.value_dtypes[t_buf]) continue;

    // Collect all alive consumers of t_buf.
    std::vector<std::size_t> consumers;
    bool all_ok = true;
    for (std::size_t ci = 0; ci < dag.nodes.size(); ++ci) {
      const auto& cons = dag.nodes[ci];
      if (!cons.alive || ci == pi) continue;
      if (!std::ranges::contains(cons.inputs, t_buf)) continue;
      if (cons.is_external || cons.is_multi_stage || cons.storage != dag.value_dtypes[x_buf]) {
        all_ok = false;
        break;
      }
      consumers.push_back(ci);
    }
    if (!all_ok || consumers.empty()) continue;

    // Try absorbing into every consumer atomically.
    std::vector<pce::SymbolicProgram> trials;
    trials.reserve(consumers.size());
    for (auto ci : consumers) {
      auto trial = dag.nodes[ci].program;
      bool ok = true;
      for (std::size_t idx = 0; idx < dag.nodes[ci].inputs.size(); ++idx) {
        if (dag.nodes[ci].inputs[idx] == t_buf) {
          if (!absorb_into_program(trial, dag.nodes[ci].shape, prod.shape, idx)) {
            ok = false;
            break;
          }
        }
      }
      if (!ok) {
        all_ok = false;
        break;
      }
      trials.push_back(std::move(trial));
    }
    if (!all_ok) continue;

    for (std::size_t k = 0; k < consumers.size(); ++k) {
      auto& cons = dag.nodes[consumers[k]];
      cons.program = std::move(trials[k]);
      for (auto& in_buf : cons.inputs) {
        if (in_buf == t_buf) in_buf = x_buf;
      }
    }
    prod.alive = false;
    any_changed = true;
    if (stats) ++stats->transposes_absorbed;
  }
  return any_changed;
}

}  // namespace tilefusion
