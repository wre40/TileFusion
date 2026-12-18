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

// C5: Hoist k-invariant SymSlices, SymCoords, and Calls from reduce->step to prologue.
std::size_t hoist_licm(pce::SymbolicProgram& prog) {
  if (!prog.reduce) return 0;
  auto& red = *prog.reduce;
  const std::size_t k_coord = prog.grid.size();
  const std::size_t old_pro = block_slots(prog, prog.prologue);
  const std::size_t n_state = red.inits.size();
  const std::size_t step_base = old_pro + n_state;
  const std::size_t step_slots = block_slots(prog, red.step);

  std::vector<bool> invariant(step_base + step_slots, false);
  for (std::size_t i = 0; i < old_pro; ++i) invariant[i] = true;

  std::vector<bool> hoist_binding(red.step.bindings.size(), false);
  std::size_t cur = step_base;
  std::size_t hoisted_count = 0;

  for (std::size_t bi = 0; bi < red.step.bindings.size(); ++bi) {
    const auto& b = red.step.bindings[bi];
    const auto nres = result_count(prog, b);
    bool inv = false;
    if (const auto* sl = std::get_if<pce::SymSlice>(&b)) {
      inv = !sl->viewed && sl->offsets[0] != k_coord && sl->offsets[1] != k_coord;
    } else if (const auto* c = std::get_if<pce::SymCoord>(&b)) {
      inv = c->coord != k_coord;
    } else if (const auto* call = std::get_if<pce::Call>(&b)) {
      inv = true;
      for (auto a : call->args) {
        if (!invariant[a]) {
          inv = false;
          break;
        }
      }
    }
    hoist_binding[bi] = inv;
    if (inv) {
      ++hoisted_count;
      for (std::size_t r = 0; r < nres; ++r) invariant[cur + r] = true;
    }
    cur += nres;
  }
  if (hoisted_count == 0) return 0;

  std::size_t hoisted_slots = 0;
  for (std::size_t bi = 0; bi < red.step.bindings.size(); ++bi) {
    if (hoist_binding[bi]) hoisted_slots += result_count(prog, red.step.bindings[bi]);
  }

  std::vector<std::size_t> step_map(step_base + step_slots, 0);
  for (std::size_t i = 0; i < old_pro; ++i) step_map[i] = i;
  for (std::size_t s = 0; s < n_state; ++s) step_map[old_pro + s] = old_pro + hoisted_slots + s;

  std::size_t next_pro = old_pro;
  std::size_t next_step = old_pro + hoisted_slots + n_state;
  std::vector<Binding> kept_step;
  kept_step.reserve(red.step.bindings.size() - hoisted_count);

  cur = step_base;
  for (std::size_t bi = 0; bi < red.step.bindings.size(); ++bi) {
    auto b = red.step.bindings[bi];
    const auto nres = result_count(prog, b);
    if (auto* call = std::get_if<pce::Call>(&b)) {
      for (auto& a : call->args) a = step_map[a];
    }
    if (hoist_binding[bi]) {
      for (std::size_t r = 0; r < nres; ++r) step_map[cur + r] = next_pro++;
      prog.prologue.bindings.push_back(std::move(b));
    } else {
      for (std::size_t r = 0; r < nres; ++r) step_map[cur + r] = next_step++;
      kept_step.push_back(std::move(b));
    }
    cur += nres;
  }
  for (auto& res : red.step.results) res = step_map[res];
  red.step.bindings = std::move(kept_step);

  // Shift body slots >= old_pro by +hoisted_slots.
  auto shift_body = [&](std::size_t s) { return s < old_pro ? s : s + hoisted_slots; };
  for (auto& b : prog.body.bindings) {
    if (auto* call = std::get_if<pce::Call>(&b)) {
      for (auto& a : call->args) a = shift_body(a);
    }
  }
  for (auto& res : prog.body.results) res = shift_body(res);
  for (auto& st : prog.stores) st.value = shift_body(st.value);
  return hoisted_count;
}

struct ExtKey {
  std::string param;
  std::size_t num, den;
  auto operator<=>(const ExtKey&) const = default;
};

ExtKey to_key(const pce::SymExtent& e) { return {e.param, e.num, e.den}; }

struct SliceKey {
  std::size_t tensor;
  std::optional<std::size_t> o0, o1;
  ExtKey r, c;
  DType dtype;
  std::uint32_t pad_bits;
  pce::View view;
  bool viewed;
  auto operator<=>(const SliceKey&) const = default;
};

struct CoordKey {
  std::optional<std::size_t> coord;
  ExtKey r, c;
  DType dtype;
  auto operator<=>(const CoordKey&) const = default;
};

struct CallKey {
  std::size_t payload;
  std::vector<std::size_t> args;
  auto operator<=>(const CallKey&) const = default;
};

struct DedupTables {
  std::map<SliceKey, std::size_t> slices;
  std::map<CoordKey, std::size_t> coords;
  std::map<CallKey, std::vector<std::size_t>> calls;
};

// C4a: Deduplicate identical SymSlices, SymCoords, and Calls within and across prologue->step/body.
std::size_t dedup_block(const pce::SymbolicProgram& prog, pce::SymBlock& blk,
                        std::size_t base_slot, DedupTables tables,
                        std::vector<std::size_t>& alias) {
  std::size_t deduped = 0;
  std::size_t cur = base_slot;

  auto resolve = [&](std::size_t s) {
    while (alias[s] != s) s = alias[s];
    return s;
  };

  for (auto& b : blk.bindings) {
    const auto nres = result_count(prog, b);
    if (const auto* sl = std::get_if<pce::SymSlice>(&b)) {
      SliceKey key{sl->tensor, sl->offsets[0], sl->offsets[1],
                   to_key(sl->type.shape[0]), to_key(sl->type.shape[1]),
                   sl->type.dtype, std::bit_cast<std::uint32_t>(sl->pad),
                   sl->view, sl->viewed};
      if (auto it = tables.slices.find(key); it != tables.slices.end()) {
        alias[cur] = it->second;
        ++deduped;
      } else {
        tables.slices.emplace(std::move(key), cur);
      }
    } else if (const auto* c = std::get_if<pce::SymCoord>(&b)) {
      CoordKey key{c->coord, to_key(c->type.shape[0]), to_key(c->type.shape[1]), c->type.dtype};
      if (auto it = tables.coords.find(key); it != tables.coords.end()) {
        alias[cur] = it->second;
        ++deduped;
      } else {
        tables.coords.emplace(std::move(key), cur);
      }
    } else if (auto* call = std::get_if<pce::Call>(&b)) {
      for (auto& a : call->args) a = resolve(a);
      CallKey key{call->payload, call->args};
      if (auto it = tables.calls.find(key); it != tables.calls.end()) {
        for (std::size_t r = 0; r < nres; ++r) alias[cur + r] = it->second[r];
        ++deduped;
      } else {
        std::vector<std::size_t> outs;
        outs.reserve(nres);
        for (std::size_t r = 0; r < nres; ++r) outs.push_back(cur + r);
        tables.calls.emplace(std::move(key), std::move(outs));
      }
    }
    cur += nres;
  }
  for (auto& r : blk.results) r = resolve(r);
  return deduped;
}

std::size_t run_dedup(pce::SymbolicProgram& prog) {
  const std::size_t n_pro = block_slots(prog, prog.prologue);
  const std::size_t n_state = prog.reduce ? prog.reduce->inits.size() : 0;
  const std::size_t n_step = prog.reduce ? block_slots(prog, prog.reduce->step) : 0;
  const std::size_t n_body = block_slots(prog, prog.body);

  std::size_t total_deduped = 0;
  DedupTables pro_tables;
  std::vector<std::size_t> pro_alias(n_pro);
  std::iota(pro_alias.begin(), pro_alias.end(), 0);
  {
    std::size_t cur = 0;
    auto resolve = [&](std::size_t s) {
      while (pro_alias[s] != s) s = pro_alias[s];
      return s;
    };
    for (auto& b : prog.prologue.bindings) {
      const auto nres = result_count(prog, b);
      if (const auto* sl = std::get_if<pce::SymSlice>(&b)) {
        SliceKey key{sl->tensor, sl->offsets[0], sl->offsets[1],
                     to_key(sl->type.shape[0]), to_key(sl->type.shape[1]),
                     sl->type.dtype, std::bit_cast<std::uint32_t>(sl->pad),
                     sl->view, sl->viewed};
        if (auto it = pro_tables.slices.find(key); it != pro_tables.slices.end()) {
          pro_alias[cur] = it->second;
          ++total_deduped;
        } else {
          pro_tables.slices.emplace(std::move(key), cur);
        }
      } else if (const auto* c = std::get_if<pce::SymCoord>(&b)) {
        CoordKey key{c->coord, to_key(c->type.shape[0]), to_key(c->type.shape[1]), c->type.dtype};
        if (auto it = pro_tables.coords.find(key); it != pro_tables.coords.end()) {
          pro_alias[cur] = it->second;
          ++total_deduped;
        } else {
          pro_tables.coords.emplace(std::move(key), cur);
        }
      } else if (auto* call = std::get_if<pce::Call>(&b)) {
        for (auto& a : call->args) a = resolve(a);
        CallKey key{call->payload, call->args};
        if (auto it = pro_tables.calls.find(key); it != pro_tables.calls.end()) {
          for (std::size_t r = 0; r < nres; ++r) pro_alias[cur + r] = it->second[r];
          ++total_deduped;
        } else {
          std::vector<std::size_t> outs;
          outs.reserve(nres);
          for (std::size_t r = 0; r < nres; ++r) outs.push_back(cur + r);
          pro_tables.calls.emplace(std::move(key), std::move(outs));
        }
      }
      cur += nres;
    }
    for (auto& r : prog.prologue.results) r = resolve(r);
  }

  if (prog.reduce) {
    std::vector<std::size_t> step_alias(n_pro + n_state + n_step);
    std::iota(step_alias.begin(), step_alias.end(), 0);
    for (std::size_t i = 0; i < n_pro; ++i) step_alias[i] = pro_alias[i];
    total_deduped += dedup_block(prog, prog.reduce->step, n_pro + n_state, pro_tables, step_alias);
  }

  std::vector<std::size_t> body_alias(n_pro + n_state + n_body);
  std::iota(body_alias.begin(), body_alias.end(), 0);
  for (std::size_t i = 0; i < n_pro; ++i) body_alias[i] = pro_alias[i];
  total_deduped += dedup_block(prog, prog.body, n_pro + n_state, pro_tables, body_alias);
  auto resolve_body = [&](std::size_t s) {
    while (body_alias[s] != s) s = body_alias[s];
    return s;
  };
  for (auto& st : prog.stores) st.value = resolve_body(st.value);
  return total_deduped;
}

// C4b: Prune dead L1 bindings across body, reduce->step, and prologue, plus unused payloads.
bool prune_dead_l1(pce::SymbolicProgram& prog) {
  const std::size_t n_pro = block_slots(prog, prog.prologue);
  const std::size_t n_state = prog.reduce ? prog.reduce->inits.size() : 0;
  const std::size_t n_step = prog.reduce ? block_slots(prog, prog.reduce->step) : 0;
  const std::size_t n_body = block_slots(prog, prog.body);

  std::vector<bool> pro_live(n_pro, false);
  std::vector<bool> step_live(n_step, false);
  std::vector<bool> body_live(n_body, false);

  auto mark_body_slot = [&](std::size_t s) {
    if (s < n_pro) pro_live[s] = true;
    else if (s >= n_pro + n_state) body_live[s - (n_pro + n_state)] = true;
  };
  auto mark_step_slot = [&](std::size_t s) {
    if (s < n_pro) pro_live[s] = true;
    else if (s >= n_pro + n_state) step_live[s - (n_pro + n_state)] = true;
  };

  for (const auto& st : prog.stores) mark_body_slot(st.value);
  for (auto r : prog.body.results) mark_body_slot(r);

  auto walk_backward = [&](const pce::SymBlock& blk, std::vector<bool>& blk_live,
                           auto&& mark_fn) {
    std::vector<std::size_t> starts(blk.bindings.size());
    std::size_t cur = 0;
    for (std::size_t i = 0; i < blk.bindings.size(); ++i) {
      starts[i] = cur;
      cur += result_count(prog, blk.bindings[i]);
    }
    for (std::size_t i = blk.bindings.size(); i-- > 0;) {
      const auto nres = result_count(prog, blk.bindings[i]);
      bool live = false;
      for (std::size_t r = 0; r < nres; ++r) live = live || blk_live[starts[i] + r];
      if (!live) continue;
      if (const auto* call = std::get_if<pce::Call>(&blk.bindings[i])) {
        for (auto a : call->args) mark_fn(a);
      }
    }
  };

  walk_backward(prog.body, body_live, mark_body_slot);
  if (prog.reduce) {
    for (auto r : prog.reduce->step.results) mark_step_slot(r);
    walk_backward(prog.reduce->step, step_live, mark_step_slot);
  }
  for (auto r : prog.prologue.results) {
    if (r < n_pro) pro_live[r] = true;
  }
  walk_backward(prog.prologue, pro_live, [&](std::size_t s) {
    if (s < n_pro) pro_live[s] = true;
  });

  // Compact prologue.
  std::vector<std::size_t> pro_map(n_pro, 0);
  std::vector<Binding> new_pro_bindings;
  std::size_t cur = 0, new_pro = 0;
  for (auto& b : prog.prologue.bindings) {
    const auto nres = result_count(prog, b);
    bool live = false;
    for (std::size_t r = 0; r < nres; ++r) live = live || pro_live[cur + r];
    if (live) {
      if (auto* call = std::get_if<pce::Call>(&b)) {
        for (auto& a : call->args) a = pro_map[a];
      }
      for (std::size_t r = 0; r < nres; ++r) pro_map[cur + r] = new_pro++;
      new_pro_bindings.push_back(std::move(b));
    }
    cur += nres;
  }
  bool changed = new_pro_bindings.size() != prog.prologue.bindings.size();
  for (auto& r : prog.prologue.results) r = pro_map[r];
  prog.prologue.bindings = std::move(new_pro_bindings);

  auto compact_post = [&](pce::SymBlock& blk, const std::vector<bool>& blk_live) {
    std::vector<std::size_t> map(n_pro + n_state + blk_live.size(), 0);
    for (std::size_t i = 0; i < n_pro; ++i) map[i] = pro_map[i];
    for (std::size_t s = 0; s < n_state; ++s) map[n_pro + s] = new_pro + s;
    std::vector<Binding> out;
    std::size_t local = 0, next = new_pro + n_state;
    for (auto& b : blk.bindings) {
      const auto nres = result_count(prog, b);
      bool live = false;
      for (std::size_t r = 0; r < nres; ++r) live = live || blk_live[local + r];
      if (live) {
        if (auto* call = std::get_if<pce::Call>(&b)) {
          for (auto& a : call->args) a = map[a];
        }
        for (std::size_t r = 0; r < nres; ++r) map[n_pro + n_state + local + r] = next++;
        out.push_back(std::move(b));
      }
      local += nres;
    }
    if (out.size() != blk.bindings.size()) changed = true;
    for (auto& r : blk.results) r = map[r];
    blk.bindings = std::move(out);
    return map;
  };

  if (prog.reduce) (void)compact_post(prog.reduce->step, step_live);
  const auto body_map = compact_post(prog.body, body_live);
  for (auto& st : prog.stores) st.value = body_map[st.value];

  // Prune unused payloads.
  std::vector<bool> used_payload(prog.payloads.size(), false);
  auto mark_calls = [&](const pce::SymBlock& blk) {
    for (const auto& b : blk.bindings) {
      if (const auto* call = std::get_if<pce::Call>(&b)) used_payload[call->payload] = true;
    }
  };
  mark_calls(prog.prologue);
  if (prog.reduce) {
    mark_calls(prog.reduce->step);
    if (prog.reduce->combine) used_payload[*prog.reduce->combine] = true;
  }
  mark_calls(prog.body);

  if (std::ranges::contains(used_payload, false)) {
    std::vector<std::size_t> pmap(prog.payloads.size(), 0);
    std::vector<pce::SymPayload> compact_payloads;
    for (std::size_t i = 0; i < prog.payloads.size(); ++i) {
      if (!used_payload[i]) continue;
      pmap[i] = compact_payloads.size();
      compact_payloads.push_back(std::move(prog.payloads[i]));
    }
    auto remap_calls = [&](pce::SymBlock& blk) {
      for (auto& b : blk.bindings) {
        if (auto* call = std::get_if<pce::Call>(&b)) call->payload = pmap[call->payload];
      }
    };
    remap_calls(prog.prologue);
    if (prog.reduce) {
      remap_calls(prog.reduce->step);
      if (prog.reduce->combine) prog.reduce->combine = pmap[*prog.reduce->combine];
    }
    remap_calls(prog.body);
    prog.payloads = std::move(compact_payloads);
    changed = true;
  }
  return changed;
}

}  // namespace

bool simplify_l1(pce::SymbolicProgram& program, OptStats* stats) {
  bool any_changed = false;
  for (int iter = 0; iter < 4; ++iter) {
    const auto hoisted = hoist_licm(program);
    const auto deduped = run_dedup(program);
    const bool pruned = prune_dead_l1(program);
    if (stats) {
      stats->l1_hoisted += hoisted;
      stats->l1_deduped += deduped;
    }
    if (!hoisted && !deduped && !pruned) break;
    any_changed = true;
  }
  if (any_changed) pce::verify_symbolic(program);
  return any_changed;
}

}  // namespace tilefusion
