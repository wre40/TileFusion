module tilefusion.opt;
import std;

namespace tilefusion {
namespace {

bool is_commutative_l2(pce::Op op) {
  return op == pce::Op::add || op == pce::Op::mul;
}

struct L2Key {
  pce::Op op;
  std::vector<std::size_t> args;
  std::uint32_t literal_bits;
  std::string dim;
  DType dtype;
  auto operator<=>(const L2Key&) const = default;
};

bool fold_unary_literal(pce::Op op, float x, float& out) {
  double r = 0.0;
  switch (op) {
    case pce::Op::exp: r = std::exp(static_cast<double>(x)); break;
    case pce::Op::log:
      if (x <= 0.0f) return false;
      r = std::log(static_cast<double>(x));
      break;
    case pce::Op::sqrt:
      if (x < 0.0f) return false;
      r = std::sqrt(static_cast<double>(x));
      break;
    case pce::Op::rsqrt:
      if (x <= 0.0f) return false;
      r = 1.0 / std::sqrt(static_cast<double>(x));
      break;
    case pce::Op::silu:
      r = static_cast<double>(x) / (1.0 + std::exp(-static_cast<double>(x)));
      break;
    default: return false;
  }
  if (!std::isfinite(r) || std::abs(r) > std::numeric_limits<float>::max()) return false;
  out = static_cast<float>(r);
  return true;
}

bool fold_binary_literal(pce::Op op, float a, float b, float& out) {
  double r = 0.0;
  switch (op) {
    case pce::Op::add: r = static_cast<double>(a) + static_cast<double>(b); break;
    case pce::Op::sub: r = static_cast<double>(a) - static_cast<double>(b); break;
    case pce::Op::mul: r = static_cast<double>(a) * static_cast<double>(b); break;
    case pce::Op::div:
      if (b == 0.0f) return false;
      r = static_cast<double>(a) / static_cast<double>(b);
      break;
    case pce::Op::ge: r = a >= b ? 1.0 : 0.0; break;
    case pce::Op::lt: r = a < b ? 1.0 : 0.0; break;
    default: return false;
  }
  if (!std::isfinite(r) || std::abs(r) > std::numeric_limits<float>::max()) return false;
  out = static_cast<float>(r);
  return true;
}

std::size_t simplify_payload_once(pce::SymPayload& fn, bool& changed) {
  const std::size_t nparams = fn.params.size();
  const std::size_t nops = fn.ops.size();
  const std::size_t total = nparams + nops;

  std::vector<std::size_t> alias(total);
  std::iota(alias.begin(), alias.end(), 0);

  auto resolve = [&](std::size_t s) {
    while (alias[s] != s) s = alias[s];
    return s;
  };

  auto type_of = [&](std::size_t s) -> const pce::SymTile& {
    return s < nparams ? fn.params[s] : fn.ops[s - nparams].type;
  };

  auto literal_of = [&](std::size_t s) -> std::optional<float> {
    if (s < nparams) return std::nullopt;
    const auto& inst = fn.ops[s - nparams];
    if (inst.op == pce::Op::literal) return inst.literal;
    return std::nullopt;
  };

  auto inst_of = [&](std::size_t s) -> const pce::SymInstruction* {
    return s < nparams ? nullptr : &fn.ops[s - nparams];
  };

  std::map<L2Key, std::size_t> cse;

  for (std::size_t i = 0; i < nops; ++i) {
    const std::size_t slot = nparams + i;
    auto& inst = fn.ops[i];
    for (auto& a : inst.args) {
      const auto r = resolve(a);
      if (r != a) {
        a = r;
        changed = true;
      }
    }

    // Commutative canonicalization.
    if (is_commutative_l2(inst.op) && inst.args.size() == 2 && inst.args[0] > inst.args[1]) {
      std::swap(inst.args[0], inst.args[1]);
      changed = true;
    }

    // 1. Constant folding on Op::literal.
    if (inst.args.size() == 1) {
      if (auto lx = literal_of(inst.args[0])) {
        float folded = 0.0f;
        if (fold_unary_literal(inst.op, *lx, folded)) {
          inst.op = pce::Op::literal;
          inst.args.clear();
          inst.literal = folded;
          inst.dim.clear();
          changed = true;
        }
      }
    } else if (inst.args.size() == 2) {
      auto la = literal_of(inst.args[0]);
      auto lb = literal_of(inst.args[1]);
      if (la && lb) {
        float folded = 0.0f;
        if (fold_binary_literal(inst.op, *la, *lb, folded)) {
          inst.op = pce::Op::literal;
          inst.args.clear();
          inst.literal = folded;
          inst.dim.clear();
          changed = true;
        }
      }
    }

    // 2. Algebraic identities (strictly shape-preserving).
    std::optional<std::size_t> replacement;
    if (inst.op == pce::Op::add && inst.args.size() == 2) {
      auto la = literal_of(inst.args[0]);
      auto lb = literal_of(inst.args[1]);
      if (la && *la == 0.0f && type_of(inst.args[1]) == inst.type) replacement = inst.args[1];
      else if (lb && *lb == 0.0f && type_of(inst.args[0]) == inst.type) replacement = inst.args[0];
    } else if (inst.op == pce::Op::sub && inst.args.size() == 2) {
      auto lb = literal_of(inst.args[1]);
      if (lb && *lb == 0.0f && type_of(inst.args[0]) == inst.type) replacement = inst.args[0];
    } else if (inst.op == pce::Op::mul && inst.args.size() == 2) {
      auto la = literal_of(inst.args[0]);
      auto lb = literal_of(inst.args[1]);
      if (la && *la == 1.0f && type_of(inst.args[1]) == inst.type) replacement = inst.args[1];
      else if (lb && *lb == 1.0f && type_of(inst.args[0]) == inst.type) replacement = inst.args[0];
    } else if (inst.op == pce::Op::div && inst.args.size() == 2) {
      auto lb = literal_of(inst.args[1]);
      if (lb && *lb == 1.0f && type_of(inst.args[0]) == inst.type) replacement = inst.args[0];
    } else if (inst.op == pce::Op::cast && inst.args.size() == 1) {
      if (type_of(inst.args[0]).dtype == inst.type.dtype) replacement = inst.args[0];
    } else if (inst.op == pce::Op::select && inst.args.size() == 3) {
      if (inst.args[1] == inst.args[2] && type_of(inst.args[1]) == inst.type) {
        replacement = inst.args[1];
      } else if (auto lc = literal_of(inst.args[0])) {
        const auto pick = *lc != 0.0f ? inst.args[1] : inst.args[2];
        if (type_of(pick) == inst.type) replacement = pick;
      }
    } else if (inst.op == pce::Op::transpose && inst.args.size() == 1) {
      if (const auto* inner = inst_of(inst.args[0]); inner && inner->op == pce::Op::transpose) {
        replacement = inner->args[0];
      }
    } else if (inst.op == pce::Op::concat && inst.args.size() == 2) {
      const auto* l = inst_of(inst.args[0]);
      const auto* r = inst_of(inst.args[1]);
      if (l && r && l->op == pce::Op::left_half && r->op == pce::Op::right_half &&
          l->args[0] == r->args[0] && type_of(l->args[0]) == inst.type) {
        replacement = l->args[0];
      }
    } else if ((inst.op == pce::Op::left_half || inst.op == pce::Op::right_half) &&
               inst.args.size() == 1) {
      if (const auto* c = inst_of(inst.args[0]); c && c->op == pce::Op::concat) {
        const auto pick = inst.op == pce::Op::left_half ? c->args[0] : c->args[1];
        if (type_of(pick) == inst.type) replacement = pick;
      }
    }

    if (replacement) {
      alias[slot] = resolve(*replacement);
      changed = true;
      continue;
    }

    // 3. L2 SSA CSE.
    const std::uint32_t lit_bits =
        inst.op == pce::Op::literal ? std::bit_cast<std::uint32_t>(inst.literal) : 0u;
    L2Key key{inst.op, inst.args, lit_bits, inst.dim, inst.type.dtype};
    if (auto it = cse.find(key); it != cse.end()) {
      alias[slot] = it->second;
      changed = true;
      continue;
    }
    cse.emplace(std::move(key), slot);
  }

  for (auto& r : fn.results) {
    const auto rr = resolve(r);
    if (rr != r) {
      r = rr;
      changed = true;
    }
  }

  // 4. L2 DCE.
  std::vector<bool> live(total, false);
  std::vector<std::size_t> work;
  for (auto r : fn.results) {
    if (!live[r]) {
      live[r] = true;
      work.push_back(r);
    }
  }
  while (!work.empty()) {
    const auto s = work.back();
    work.pop_back();
    if (s < nparams) continue;
    for (auto a : fn.ops[s - nparams].args) {
      if (!live[a]) {
        live[a] = true;
        work.push_back(a);
      }
    }
  }

  std::vector<std::size_t> new_slot(total, 0);
  for (std::size_t p = 0; p < nparams; ++p) new_slot[p] = p;
  std::vector<pce::SymInstruction> compact;
  compact.reserve(nops);
  for (std::size_t i = 0; i < nops; ++i) {
    if (!live[nparams + i]) continue;
    new_slot[nparams + i] = nparams + compact.size();
    auto inst = fn.ops[i];
    for (auto& a : inst.args) a = new_slot[a];
    compact.push_back(std::move(inst));
  }
  const std::size_t eliminated = nops - compact.size();
  if (eliminated > 0) {
    for (auto& r : fn.results) r = new_slot[r];
    fn.ops = std::move(compact);
    changed = true;
  }
  return eliminated;
}

}  // namespace

bool simplify_l2(pce::SymbolicProgram& program, OptStats* stats) {
  bool any_changed = false;
  for (auto& fn : program.payloads) {
    for (int iter = 0; iter < 8; ++iter) {
      bool iter_changed = false;
      const auto elim = simplify_payload_once(fn, iter_changed);
      if (stats) stats->l2_ops_eliminated += elim;
      if (!iter_changed) break;
      any_changed = true;
    }
  }
  if (any_changed) pce::verify_symbolic(program);
  return any_changed;
}

}  // namespace tilefusion
