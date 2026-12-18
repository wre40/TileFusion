module tilefusion.opt;
import std;

namespace tilefusion {
namespace {

using Binding = std::variant<pce::SymSlice, pce::Call, pce::SymCoord>;

constexpr std::size_t kMaxInlinedOps = 128;

std::size_t binding_results(const pce::SymbolicProgram& prog, const Binding& b) {
  if (const auto* call = std::get_if<pce::Call>(&b)) {
    return prog.payloads[call->payload].result_types.size();
  }
  return 1;
}

std::size_t block_slots(const pce::SymbolicProgram& prog, const pce::SymBlock& blk) {
  std::size_t n = 0;
  for (const auto& b : blk.bindings) n += binding_results(prog, b);
  return n;
}

bool payload_has_dot(const pce::SymPayload& fn) {
  for (const auto& op : fn.ops) {
    if (op.op == pce::Op::dot) return true;
  }
  return false;
}

pce::SymPayload merge_payloads(const pce::SymPayload& prod, const pce::Call& prod_call,
                               const pce::SymPayload& cons, const pce::Call& cons_call,
                               std::size_t prod_slot_base, std::size_t prod_nres,
                               std::vector<std::size_t>& merged_args) {
  pce::SymPayload out;
  out.name = cons.name;
  merged_args.clear();

  auto add_arg = [&](std::size_t slot, const auto& ty) -> std::size_t {
    for (std::size_t i = 0; i < merged_args.size(); ++i) {
      if (merged_args[i] == slot) return i;
    }
    const std::size_t idx = merged_args.size();
    merged_args.push_back(slot);
    out.params.push_back(ty);
    return idx;
  };

  std::vector<std::size_t> prod_arg_map(prod.params.size(), 0);
  for (std::size_t i = 0; i < prod.params.size(); ++i) {
    prod_arg_map[i] = add_arg(prod_call.args[i], prod.params[i]);
  }

  std::vector<std::size_t> cons_arg_map(cons.params.size(), 0);
  for (std::size_t i = 0; i < cons.params.size(); ++i) {
    const std::size_t slot = cons_call.args[i];
    if (slot < prod_slot_base || slot >= prod_slot_base + prod_nres) {
      cons_arg_map[i] = add_arg(slot, cons.params[i]);
    }
  }

  const std::size_t p_base = out.params.size();
  auto map_prod = [&](std::size_t a) {
    return a < prod.params.size() ? prod_arg_map[a] : p_base + (a - prod.params.size());
  };

  out.ops.reserve(prod.ops.size() + cons.ops.size());
  for (auto op : prod.ops) {
    for (auto& a : op.args) a = map_prod(a);
    out.ops.push_back(std::move(op));
  }

  std::vector<std::size_t> prod_res_ssa(prod_nres, 0);
  for (std::size_t r = 0; r < prod_nres; ++r) {
    prod_res_ssa[r] = map_prod(prod.results[r]);
  }

  const std::size_t c_base = p_base + prod.ops.size();
  auto map_cons = [&](std::size_t a) {
    if (a < cons.params.size()) {
      const std::size_t slot = cons_call.args[a];
      if (slot >= prod_slot_base && slot < prod_slot_base + prod_nres) {
        return prod_res_ssa[slot - prod_slot_base];
      }
      return cons_arg_map[a];
    }
    return c_base + (a - cons.params.size());
  };

  for (auto op : cons.ops) {
    for (auto& a : op.args) a = map_cons(a);
    out.ops.push_back(std::move(op));
  }

  out.results.reserve(cons.results.size());
  for (auto r : cons.results) out.results.push_back(map_cons(r));
  out.result_types = cons.result_types;
  return out;
}

void shift_block_slots(pce::SymBlock& blk, std::size_t threshold, std::size_t delta) {
  for (auto& b : blk.bindings) {
    if (auto* call = std::get_if<pce::Call>(&b)) {
      for (auto& a : call->args) {
        if (a >= threshold) a -= delta;
      }
    }
  }
  for (auto& r : blk.results) {
    if (r >= threshold) r -= delta;
  }
}

enum class BlockKind { prologue, step, body };

bool inline_one_in_block(pce::SymbolicProgram& prog, BlockKind kind) {
  const std::size_t pro_slots = block_slots(prog, prog.prologue);
  const std::size_t n_state = prog.reduce ? prog.reduce->inits.size() : 0;

  pce::SymBlock* blk = nullptr;
  std::size_t block_base = 0;
  switch (kind) {
    case BlockKind::prologue:
      blk = &prog.prologue;
      block_base = 0;
      break;
    case BlockKind::step:
      if (!prog.reduce) return false;
      blk = &prog.reduce->step;
      block_base = pro_slots + n_state;
      break;
    case BlockKind::body:
      blk = &prog.body;
      block_base = pro_slots + n_state;
      break;
  }

  const std::size_t nb = blk->bindings.size();
  if (nb < 2) return false;

  std::vector<std::size_t> slot_base(nb, 0);
  std::vector<std::size_t> nres(nb, 0);
  std::size_t cur = block_base;
  for (std::size_t i = 0; i < nb; ++i) {
    slot_base[i] = cur;
    nres[i] = binding_results(prog, blk->bindings[i]);
    cur += nres[i];
  }

  auto slot_used_externally = [&](std::size_t s) -> bool {
    auto in_block = [&](const pce::SymBlock& b) {
      for (const auto& bind : b.bindings) {
        if (const auto* call = std::get_if<pce::Call>(&bind)) {
          if (std::ranges::contains(call->args, s)) return true;
        }
      }
      return std::ranges::contains(b.results, s);
    };
    if (std::ranges::contains(blk->results, s)) return true;
    if (kind == BlockKind::prologue) {
      if (prog.reduce && in_block(prog.reduce->step)) return true;
      if (in_block(prog.body)) return true;
      for (const auto& st : prog.stores) {
        if (st.value == s) return true;
      }
    } else if (kind == BlockKind::body) {
      for (const auto& st : prog.stores) {
        if (st.value == s) return true;
      }
    }
    return false;
  };

  for (std::size_t bi = 0; bi < nb; ++bi) {
    const auto* prod_call = std::get_if<pce::Call>(&blk->bindings[bi]);
    if (!prod_call) continue;
    const std::size_t s0 = slot_base[bi];
    const std::size_t nr = nres[bi];
    if (nr == 0) continue;

    bool ext_used = false;
    for (std::size_t s = s0; s < s0 + nr; ++s) {
      if (slot_used_externally(s)) {
        ext_used = true;
        break;
      }
    }
    if (ext_used) continue;

    // Find the sole consumer Call inside this block.
    std::optional<std::size_t> consumer;
    bool multi = false;
    for (std::size_t bj = bi + 1; bj < nb; ++bj) {
      const auto* cons_call = std::get_if<pce::Call>(&blk->bindings[bj]);
      if (!cons_call) continue;
      bool uses_bi = false;
      for (auto a : cons_call->args) {
        if (a >= s0 && a < s0 + nr) {
          uses_bi = true;
          break;
        }
      }
      if (!uses_bi) continue;
      if (consumer) {
        multi = true;
        break;
      }
      consumer = bj;
    }
    if (multi || !consumer) continue;

    const std::size_t bj = *consumer;
    const auto& prod_fn = prog.payloads[prod_call->payload];
    const auto& cons_call = std::get<pce::Call>(blk->bindings[bj]);
    const auto& cons_fn = prog.payloads[cons_call.payload];

    if (prod_fn.ops.size() + cons_fn.ops.size() > kMaxInlinedOps) continue;
    if (payload_has_dot(prod_fn) && payload_has_dot(cons_fn)) continue;

    std::vector<std::size_t> merged_args;
    auto merged = merge_payloads(prod_fn, *prod_call, cons_fn, cons_call, s0, nr, merged_args);
    const std::size_t new_pid = prog.payloads.size();
    prog.payloads.push_back(std::move(merged));

    auto& dst_call = std::get<pce::Call>(blk->bindings[bj]);
    dst_call.payload = new_pid;
    dst_call.args = std::move(merged_args);

    blk->bindings.erase(blk->bindings.begin() + static_cast<std::ptrdiff_t>(bi));

    const std::size_t threshold = s0 + nr;
    shift_block_slots(*blk, threshold, nr);
    if (kind == BlockKind::prologue) {
      if (prog.reduce) shift_block_slots(prog.reduce->step, threshold, nr);
      shift_block_slots(prog.body, threshold, nr);
      for (auto& st : prog.stores) {
        if (st.value >= threshold) st.value -= nr;
      }
    } else if (kind == BlockKind::body) {
      for (auto& st : prog.stores) {
        if (st.value >= threshold) st.value -= nr;
      }
    }
    return true;
  }
  return false;
}

}  // namespace

bool inline_payloads(pce::SymbolicProgram& program, OptStats* stats) {
  std::size_t inlined = 0;
  while (inline_one_in_block(program, BlockKind::prologue)) ++inlined;
  while (inline_one_in_block(program, BlockKind::step)) ++inlined;
  while (inline_one_in_block(program, BlockKind::body)) ++inlined;
  if (stats) stats->payloads_inlined += inlined;
  return inlined > 0;
}

}  // namespace tilefusion
