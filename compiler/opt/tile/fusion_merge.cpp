module tilefusion.opt;
import std;

namespace tilefusion {
namespace {

using Binding = std::variant<pce::SymSlice, pce::Call, pce::SymCoord>;

std::size_t result_count(const pce::SymbolicProgram& prog, const Binding& b) {
  if (const auto* call = std::get_if<pce::Call>(&b)) {
    return prog.payloads[call->payload].result_types.size();
  }
  return 1;
}

std::size_t block_slots(const pce::SymbolicProgram& prog, const pce::SymBlock& blk) {
  std::size_t total = 0;
  for (const auto& b : blk.bindings) total += result_count(prog, b);
  return total;
}

bool same_grid(const std::vector<pce::SymAxis>& a, const std::vector<pce::SymAxis>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].dim != b[i].dim || a[i].step != b[i].step) return false;
  }
  return true;
}

std::vector<pce::SymTile> block_types(const pce::SymbolicProgram& prog, const pce::SymBlock& blk,
                                      std::vector<pce::SymTile> types) {
  for (const auto& b : blk.bindings) {
    if (const auto* sl = std::get_if<pce::SymSlice>(&b)) types.push_back(sl->type);
    else if (const auto* c = std::get_if<pce::SymCoord>(&b)) types.push_back(c->type);
    else {
      const auto& fn = prog.payloads[std::get<pce::Call>(b).payload];
      for (const auto& rt : fn.result_types) types.push_back(rt);
    }
  }
  return types;
}

pce::SymTile store_value_type(const pce::SymbolicProgram& prog, std::size_t store_idx) {
  auto types = block_types(prog, prog.prologue, {});
  if (prog.reduce) {
    for (const auto& in : prog.reduce->inits) types.push_back(in.tile);
  }
  types = block_types(prog, prog.body, std::move(types));
  return types.at(prog.stores[store_idx].value);
}

bool merge_tile_params(std::vector<pce::TileParam>& dst, const std::vector<pce::TileParam>& src) {
  for (const auto& tp : src) {
    auto by_name = std::ranges::find(dst, tp.name, &pce::TileParam::name);
    if (by_name != dst.end()) {
      if (by_name->axis != tp.axis || by_name->role != tp.role) return false;
      continue;
    }
    auto by_axis = std::ranges::find(dst, tp.axis, &pce::TileParam::axis);
    if (by_axis != dst.end()) return false;
    dst.push_back(tp);
  }
  return true;
}

// Rename colliding scalar params in `b_prog` and merge into `dst` + `merged_options`.
void merge_scalars(pce::SymbolicProgram& dst, pce::SymbolicProgram& b_prog,
                   pce::Options& merged_options, const pce::Options& b_options) {
  std::set<std::string> existing(dst.scalar_params.begin(), dst.scalar_params.end());
  for (auto& sc : b_prog.scalar_params) {
    const double val = b_options.scalars.at(sc);
    if (existing.contains(sc)) {
      if (merged_options.scalars.at(sc) == val) continue;
      std::string renamed = sc + "_f";
      while (existing.contains(renamed)) renamed += "x";
      for (auto& fn : b_prog.payloads) {
        for (auto& op : fn.ops) {
          if (op.op == pce::Op::scalar_param && op.dim == sc) op.dim = renamed;
        }
      }
      sc = renamed;
    }
    existing.insert(sc);
    dst.scalar_params.push_back(sc);
    merged_options.scalars.emplace(sc, val);
  }
}

// Append `b_in_tensors` into `merged_in_tensors` + `merged_inputs`, deduplicating shared buffers
// when shape/dtype/view status match. Returns map from `b` input tensor index -> merged tensor index.
std::vector<std::size_t> append_input_tensors(
    std::vector<pce::Tensor>& merged_in_tensors, std::vector<std::size_t>& merged_inputs,
    std::vector<std::string>& merged_view_tensors, pce::Options& merged_options,
    const pce::SymbolicProgram& b_prog, const std::vector<std::size_t>& b_inputs,
    const pce::Options& b_options, std::optional<std::size_t> skip_buf) {
  std::set<std::string> used_names;
  for (const auto& t : merged_in_tensors) used_names.insert(t.name);
  std::set<std::string> b_views(b_prog.view_tensors.begin(), b_prog.view_tensors.end());

  auto unique_name = [&](const std::string& base) {
    std::string name = base;
    while (used_names.contains(name)) name = "f_" + name;
    used_names.insert(name);
    return name;
  };

  std::vector<std::size_t> tmap(b_inputs.size(), std::numeric_limits<std::size_t>::max());
  for (std::size_t i = 0; i < b_inputs.size(); ++i) {
    const auto buf = b_inputs[i];
    if (skip_buf && buf == *skip_buf) continue;
    const auto& bt = b_prog.tensors[i];
    const bool is_view = b_views.contains(bt.name);

    // Try deduplicating with an existing non-viewed input tensor bound to the same buffer.
    bool reused = false;
    if (!is_view) {
      for (std::size_t j = 0; j < merged_inputs.size(); ++j) {
        if (merged_inputs[j] == buf && merged_in_tensors[j].shape == bt.shape &&
            merged_in_tensors[j].dtype == bt.dtype &&
            !std::ranges::contains(merged_view_tensors, merged_in_tensors[j].name)) {
          tmap[i] = j;
          reused = true;
          break;
        }
      }
    }
    if (reused) continue;

    pce::Tensor nt = bt;
    nt.name = unique_name(bt.name);
    if (is_view) {
      merged_view_tensors.push_back(nt.name);
      merged_options.views.emplace(nt.name, b_options.views.at(bt.name));
    }
    tmap[i] = merged_in_tensors.size();
    merged_in_tensors.push_back(std::move(nt));
    merged_inputs.push_back(buf);
  }
  return tmap;
}

// Unified producer -> consumer merge (handles both vertical and epilogue fusion).
std::optional<pce::SymbolicProgram> merge_producer_consumer(
    const KernelNode& prod, const KernelNode& cons, std::size_t prod_buf,
    std::vector<std::size_t>& merged_inputs, pce::Options& merged_options) {
  if (prod.storage != cons.storage) return std::nullopt;
  if (prod.shape.m != cons.shape.m || prod.shape.n != cons.shape.n ||
      prod.shape.batch != cons.shape.batch)
    return std::nullopt;
  if (prod.program.stores.size() != 1 || prod.program.stores[0].batched) return std::nullopt;
  if (cons.program.reduce.has_value()) return std::nullopt;
  if (!same_grid(prod.program.grid, cons.program.grid)) return std::nullopt;
  for (const auto& st : cons.program.stores) {
    if (st.batched) return std::nullopt;
  }

  const auto prod_tile = store_value_type(prod.program, 0);
  const auto prod_offsets = prod.program.stores[0].offsets;
  const auto& prod_out_shape = prod.program.tensors[prod.inputs.size()].shape;

  // Check every SymSlice in consumer reading `prod_buf` matches producer's tile, offsets & shape.
  auto check_cons_slices = [&](const pce::SymBlock& blk) {
    for (const auto& b : blk.bindings) {
      if (const auto* sl = std::get_if<pce::SymSlice>(&b)) {
        if (cons.inputs[sl->tensor] == prod_buf) {
          if (sl->viewed || sl->offsets != prod_offsets || sl->type != prod_tile ||
              cons.program.tensors[sl->tensor].shape != prod_out_shape) {
            return false;
          }
        }
      }
    }
    return true;
  };
  if (!check_cons_slices(cons.program.prologue) || !check_cons_slices(cons.program.body)) {
    return std::nullopt;
  }

  pce::SymbolicProgram merged = prod.program;
  pce::SymbolicProgram b_copy = cons.program;
  merged.name = prod.program.name + "__" + cons.program.name;
  merged_options = prod.options;

  if (!merge_tile_params(merged.tile_params, b_copy.tile_params)) return std::nullopt;
  merge_scalars(merged, b_copy, merged_options, cons.options);

  // Rebuild tensor list: prod inputs + cons inputs (minus prod_buf) + cons outputs.
  const std::size_t prod_in_cnt = prod.inputs.size();
  std::vector<pce::Tensor> in_tensors(merged.tensors.begin(), merged.tensors.begin() + prod_in_cnt);
  merged_inputs = prod.inputs;
  auto b_tmap = append_input_tensors(in_tensors, merged_inputs, merged.view_tensors, merged_options,
                                     b_copy, cons.inputs, cons.options, prod_buf);

  std::set<std::string> used_names;
  for (const auto& t : in_tensors) used_names.insert(t.name);
  merged.tensors = std::move(in_tensors);
  for (std::size_t oi = cons.inputs.size(); oi < b_copy.tensors.size(); ++oi) {
    auto out_t = b_copy.tensors[oi];
    while (used_names.contains(out_t.name)) out_t.name = "out_" + out_t.name;
    used_names.insert(out_t.name);
    merged.tensors.push_back(std::move(out_t));
  }

  // Append consumer payloads.
  const std::size_t payload_offset = merged.payloads.size();
  for (auto& fn : b_copy.payloads) {
    fn.name = "c" + std::to_string(payload_offset) + "_" + fn.name;
    merged.payloads.push_back(std::move(fn));
  }

  // Inline consumer's prologue and body at the end of merged.body, substituting prod_buf slices.
  const std::size_t prod_pro = block_slots(merged, merged.prologue);
  const std::size_t prod_state = merged.reduce ? merged.reduce->inits.size() : 0;
  std::size_t next_slot = prod_pro + prod_state + block_slots(merged, merged.body);
  const std::size_t prod_val_slot = merged.stores[0].value;

  std::vector<std::size_t> c_slot_map;
  auto inline_block = [&](const pce::SymBlock& src_blk) {
    for (const auto& b : src_blk.bindings) {
      if (const auto* sl = std::get_if<pce::SymSlice>(&b)) {
        if (cons.inputs[sl->tensor] == prod_buf) {
          c_slot_map.push_back(prod_val_slot);
        } else {
          auto nsl = *sl;
          nsl.tensor = b_tmap[sl->tensor];
          c_slot_map.push_back(next_slot++);
          merged.body.bindings.emplace_back(std::move(nsl));
        }
      } else if (const auto* c = std::get_if<pce::SymCoord>(&b)) {
        c_slot_map.push_back(next_slot++);
        merged.body.bindings.emplace_back(*c);
      } else {
        auto call = std::get<pce::Call>(b);
        call.payload += payload_offset;
        for (auto& a : call.args) a = c_slot_map[a];
        const auto nres = merged.payloads[call.payload].result_types.size();
        for (std::size_t r = 0; r < nres; ++r) c_slot_map.push_back(next_slot++);
        merged.body.bindings.emplace_back(std::move(call));
      }
    }
  };
  inline_block(b_copy.prologue);
  inline_block(b_copy.body);

  merged.stores = b_copy.stores;
  for (auto& st : merged.stores) st.value = c_slot_map[st.value];

  try {
    pce::verify_symbolic(merged);
  } catch (...) {
    return std::nullopt;
  }
  return merged;
}

}  // namespace

std::optional<pce::SymbolicProgram> try_merge_vertical(
    const KernelNode& prod, const KernelNode& cons, std::size_t prod_buf,
    std::vector<std::size_t>& merged_inputs, pce::Options& merged_options) {
  if (prod.program.reduce.has_value() || cons.program.reduce.has_value()) return std::nullopt;
  return merge_producer_consumer(prod, cons, prod_buf, merged_inputs, merged_options);
}

std::optional<pce::SymbolicProgram> try_merge_epilogue(
    const KernelNode& prod, const KernelNode& cons, std::size_t prod_buf,
    std::vector<std::size_t>& merged_inputs, pce::Options& merged_options) {
  if (!prod.program.reduce.has_value() || cons.program.reduce.has_value()) return std::nullopt;
  return merge_producer_consumer(prod, cons, prod_buf, merged_inputs, merged_options);
}

std::optional<pce::SymbolicProgram> try_merge_sibling(
    const KernelNode& a, const KernelNode& b,
    std::vector<std::size_t>& merged_inputs, std::vector<std::size_t>& merged_outputs,
    pce::Options& merged_options) {
  if (a.storage != b.storage) return std::nullopt;
  if (a.shape.m != b.shape.m || a.shape.n != b.shape.n || a.shape.batch != b.shape.batch)
    return std::nullopt;
  if (a.outputs.size() + b.outputs.size() > 4) return std::nullopt;
  if (!same_grid(a.program.grid, b.program.grid)) return std::nullopt;
  if (a.program.reduce.has_value() != b.program.reduce.has_value()) return std::nullopt;
  for (const auto& st : a.program.stores) if (st.batched) return std::nullopt;
  for (const auto& st : b.program.stores) if (st.batched) return std::nullopt;

  // Require at least one shared input buffer for sibling fusion to save memory traffic.
  bool shares_input = false;
  for (auto ib : b.inputs) {
    if (std::ranges::contains(a.inputs, ib)) {
      shares_input = true;
      break;
    }
  }
  if (!shares_input) return std::nullopt;

  if (a.program.reduce) {
    const auto& ra = *a.program.reduce;
    const auto& rb = *b.program.reduce;
    if (a.shape.k != b.shape.k) return std::nullopt;
    if (ra.axis.dim != rb.axis.dim || ra.axis.step != rb.axis.step) return std::nullopt;
    if (ra.lower || ra.upper || rb.lower || rb.upper || ra.combine || rb.combine) return std::nullopt;
    if (ra.associative != rb.associative || ra.commutative != rb.commutative) return std::nullopt;
  }

  pce::SymbolicProgram merged = a.program;
  pce::SymbolicProgram b_copy = b.program;
  merged.name = a.program.name + "_sib_" + b.program.name;
  merged_options = a.options;

  if (!merge_tile_params(merged.tile_params, b_copy.tile_params)) return std::nullopt;
  merge_scalars(merged, b_copy, merged_options, b.options);

  // Merge input tensors + output tensors.
  std::vector<pce::Tensor> in_tensors(merged.tensors.begin(),
                                      merged.tensors.begin() + a.inputs.size());
  merged_inputs = a.inputs;
  auto b_tmap = append_input_tensors(in_tensors, merged_inputs, merged.view_tensors, merged_options,
                                     b_copy, b.inputs, b.options, std::nullopt);

  std::set<std::string> used_names;
  for (const auto& t : in_tensors) used_names.insert(t.name);
  std::vector<pce::Tensor> out_tensors;
  for (std::size_t i = a.inputs.size(); i < a.program.tensors.size(); ++i) {
    auto ot = a.program.tensors[i];
    while (used_names.contains(ot.name)) ot.name = "oa_" + ot.name;
    used_names.insert(ot.name);
    out_tensors.push_back(std::move(ot));
  }
  for (std::size_t i = b.inputs.size(); i < b_copy.tensors.size(); ++i) {
    auto ot = b_copy.tensors[i];
    while (used_names.contains(ot.name)) ot.name = "ob_" + ot.name;
    used_names.insert(ot.name);
    out_tensors.push_back(std::move(ot));
  }
  merged.tensors = std::move(in_tensors);
  for (auto& ot : out_tensors) merged.tensors.push_back(std::move(ot));

  merged_outputs = a.outputs;
  merged_outputs.insert(merged_outputs.end(), b.outputs.begin(), b.outputs.end());

  const std::size_t payload_offset = merged.payloads.size();
  for (auto& fn : b_copy.payloads) {
    fn.name = "s" + std::to_string(payload_offset) + "_" + fn.name;
    merged.payloads.push_back(std::move(fn));
  }

  // Merge prologue.
  const std::size_t a_pro = block_slots(merged, merged.prologue);
  const std::size_t b_pro = block_slots(b_copy, b_copy.prologue);
  std::vector<std::size_t> b_pro_map(b_pro, 0);
  std::size_t next_pro = a_pro;
  std::size_t cur = 0;
  for (const auto& binding : b_copy.prologue.bindings) {
    if (const auto* sl = std::get_if<pce::SymSlice>(&binding)) {
      auto nsl = *sl;
      nsl.tensor = b_tmap[sl->tensor];
      b_pro_map[cur++] = next_pro++;
      merged.prologue.bindings.emplace_back(std::move(nsl));
    } else if (const auto* c = std::get_if<pce::SymCoord>(&binding)) {
      b_pro_map[cur++] = next_pro++;
      merged.prologue.bindings.emplace_back(*c);
    } else {
      auto call = std::get<pce::Call>(binding);
      call.payload += payload_offset;
      for (auto& arg : call.args) arg = b_pro_map[arg];
      const auto nres = merged.payloads[call.payload].result_types.size();
      for (std::size_t r = 0; r < nres; ++r) b_pro_map[cur++] = next_pro++;
      merged.prologue.bindings.emplace_back(std::move(call));
    }
  }
  const std::size_t m_pro = next_pro;

  const std::size_t a_state = a.program.reduce ? a.program.reduce->inits.size() : 0;
  const std::size_t b_state = b_copy.reduce ? b_copy.reduce->inits.size() : 0;
  const std::size_t m_state = a_state + b_state;

  // Remap A's post-prologue slots (shift by b_pro for state, and by b_pro + b_state for bindings).
  auto remap_a_post = [&](std::size_t s) {
    if (s < a_pro) return s;
    if (s < a_pro + a_state) return m_pro + (s - a_pro);
    return m_pro + m_state + (s - a_pro - a_state);
  };

  // Merge reduce if present.
  if (merged.reduce) {
    auto& mr = *merged.reduce;
    const auto& br = *b_copy.reduce;
    for (const auto& in : br.inits) mr.inits.push_back(in);
    for (auto& binding : mr.step.bindings) {
      if (auto* call = std::get_if<pce::Call>(&binding)) {
        for (auto& arg : call->args) arg = remap_a_post(arg);
      }
    }
    for (auto& r : mr.step.results) r = remap_a_post(r);

    std::size_t next_step = m_pro + m_state + block_slots(merged, mr.step);
    std::vector<std::size_t> b_step_map(b_pro + b_state);
    for (std::size_t i = 0; i < b_pro; ++i) b_step_map[i] = b_pro_map[i];
    for (std::size_t s = 0; s < b_state; ++s) b_step_map[b_pro + s] = m_pro + a_state + s;

    for (const auto& binding : br.step.bindings) {
      if (const auto* sl = std::get_if<pce::SymSlice>(&binding)) {
        auto nsl = *sl;
        nsl.tensor = b_tmap[sl->tensor];
        b_step_map.push_back(next_step++);
        mr.step.bindings.emplace_back(std::move(nsl));
      } else if (const auto* c = std::get_if<pce::SymCoord>(&binding)) {
        b_step_map.push_back(next_step++);
        mr.step.bindings.emplace_back(*c);
      } else {
        auto call = std::get<pce::Call>(binding);
        call.payload += payload_offset;
        for (auto& arg : call.args) arg = b_step_map[arg];
        const auto nres = merged.payloads[call.payload].result_types.size();
        for (std::size_t r = 0; r < nres; ++r) b_step_map.push_back(next_step++);
        mr.step.bindings.emplace_back(std::move(call));
      }
    }
    for (auto r : br.step.results) mr.step.results.push_back(b_step_map[r]);
  }

  // Remap A's body & stores, then append B's body & stores.
  for (auto& binding : merged.body.bindings) {
    if (auto* call = std::get_if<pce::Call>(&binding)) {
      for (auto& arg : call->args) arg = remap_a_post(arg);
    }
  }
  for (auto& r : merged.body.results) r = remap_a_post(r);
  for (auto& st : merged.stores) st.value = remap_a_post(st.value);

  std::size_t next_body = m_pro + m_state + block_slots(merged, merged.body);
  std::vector<std::size_t> b_body_map(b_pro + b_state);
  for (std::size_t i = 0; i < b_pro; ++i) b_body_map[i] = b_pro_map[i];
  for (std::size_t s = 0; s < b_state; ++s) b_body_map[b_pro + s] = m_pro + a_state + s;

  for (const auto& binding : b_copy.body.bindings) {
    if (const auto* sl = std::get_if<pce::SymSlice>(&binding)) {
      auto nsl = *sl;
      nsl.tensor = b_tmap[sl->tensor];
      b_body_map.push_back(next_body++);
      merged.body.bindings.emplace_back(std::move(nsl));
    } else if (const auto* c = std::get_if<pce::SymCoord>(&binding)) {
      b_body_map.push_back(next_body++);
      merged.body.bindings.emplace_back(*c);
    } else {
      auto call = std::get<pce::Call>(binding);
      call.payload += payload_offset;
      for (auto& arg : call.args) arg = b_body_map[arg];
      const auto nres = merged.payloads[call.payload].result_types.size();
      for (std::size_t r = 0; r < nres; ++r) b_body_map.push_back(next_body++);
      merged.body.bindings.emplace_back(std::move(call));
    }
  }
  for (auto st : b_copy.stores) {
    st.value = b_body_map[st.value];
    merged.stores.push_back(st);
  }

  try {
    pce::verify_symbolic(merged);
  } catch (...) {
    return std::nullopt;
  }
  return merged;
}

}  // namespace tilefusion
