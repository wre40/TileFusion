module tilefusion.pce.ir;
import std;

namespace tilefusion::pce {
namespace {

bool is_full_axis_param(const SymbolicProgram& p, std::string_view name) {
  if (name.empty()) return false;
  const auto it = std::ranges::find(p.tile_params, name, &TileParam::name);
  return it != p.tile_params.end() && it->role == Role::full_axis;
}

SymExtent normalize_extent(SymExtent e, const std::vector<SymEq>& eqs) {
  for (const auto& eq : eqs) {
    if (!e.param.empty() && eq.lhs.param == e.param && eq.lhs.num == 1 && eq.lhs.den == 1) {
      const auto num = e.num * eq.rhs.num;
      const auto den = e.den * eq.rhs.den;
      const auto g = std::gcd(num, den);
      e = {eq.rhs.param, num / g, den / g};
    }
  }
  return e;
}

// Match two symbolic extents, recording full-axis relations (e.g. BH == BN / 2) for specialize.
bool match_extent(SymbolicProgram& p, SymExtent a, SymExtent b, SymExtent& resolved) {
  const auto na = normalize_extent(a, p.constraints);
  const auto nb = normalize_extent(b, p.constraints);
  if (na == nb) {
    resolved = a.den <= b.den ? a : b;
    return true;
  }
  if (is_full_axis_param(p, na.param) && is_full_axis_param(p, nb.param) && na.param != nb.param) {
    if (na.num == 1 && na.den == 1) {
      p.constraints.push_back({na, nb});
      resolved = a;
      return true;
    }
    if (nb.num == 1 && nb.den == 1) {
      p.constraints.push_back({nb, na});
      resolved = b;
      return true;
    }
  }
  return false;
}

void match_sym_tile(SymbolicProgram& p, SymTile actual, SymTile expected, bool state = false) {
  if (actual.dtype != expected.dtype) {
    if (state) throw Diagnostic("E204", "tile_reduce must preserve state shape and dtype");
    throw Diagnostic("E202", "implicit dtype conversion");
  }
  SymExtent r{}, c{};
  if (match_extent(p, actual.shape[0], expected.shape[0], r) &&
      match_extent(p, actual.shape[1], expected.shape[1], c))
    return;
  if (state) throw Diagnostic("E204", "tile_reduce must preserve state shape and dtype");
  throw Diagnostic("E207", "incompatible tile shapes");
}

SymTile infer_symbolic(SymbolicProgram& p, const SymInstruction& op,
                       const std::vector<SymTile>& values) {
  const auto& args = op.args;
  if (op.op == Op::literal || op.op == Op::dim_extent || op.op == Op::scalar_param)
    return {{SymExtent::literal(1), SymExtent::literal(1)}, DType::f32};
  if (op.op == Op::cast) {
    if (args.size() != 1) throw Diagnostic("E207", "cast requires one operand");
    return {values[args[0]].shape, op.type.dtype};
  }
  if (op.op == Op::dot) {
    if (args.size() != 2 && args.size() != 3) throw Diagnostic("E205", "tile_dot arity");
    const auto& a = values[args[0]];
    const auto& b = values[args[1]];
    SymExtent k{};
    if (!match_extent(p, a.shape[1], b.shape[0], k) || a.dtype != b.dtype)
      throw Diagnostic("E205", "tile_dot requires compatible [M,K] [K,N] and f32 accumulator");
    const SymTile out{{a.shape[0], b.shape[1]}, DType::f32};
    if (args.size() == 3) {
      const auto& acc = values[args[2]];
      SymExtent rm{}, rn{};
      if (acc.dtype != DType::f32 || !match_extent(p, acc.shape[0], out.shape[0], rm) ||
          !match_extent(p, acc.shape[1], out.shape[1], rn))
        throw Diagnostic("E205", "tile_dot requires compatible [M,K] [K,N] and f32 accumulator");
    }
    return out;
  }
  const bool binary = op.op == Op::add || op.op == Op::sub || op.op == Op::mul ||
                      op.op == Op::div || op.op == Op::ge || op.op == Op::lt ||
                      op.op == Op::concat;
  if (args.size() != (op.op == Op::select ? 3u : binary ? 2u : 1u))
    throw Diagnostic("E207", "invalid L2 primitive arity");
  auto x = values[args[0]];
  auto& [rows, cols] = x.shape;
  if (op.op == Op::row_sum || op.op == Op::row_max) cols = SymExtent::literal(1);
  if (op.op == Op::transpose) std::swap(rows, cols);
  if (op.op == Op::left_half || op.op == Op::right_half) {
    if (cols.is_const() && cols.num % 2) throw Diagnostic("E207", "halves require an even width");
    cols = cols.half();
  }
  if (op.op == Op::concat) {
    const auto& y = values[args[1]];
    if (x.dtype != y.dtype) throw Diagnostic("E202", "concat dtype mismatch");
    SymExtent rm{};
    if (!match_extent(p, rows, y.shape[0], rm))
      throw Diagnostic("E207", "invalid concatenation along columns");
    const auto nx = normalize_extent(cols, p.constraints);
    const auto ny = normalize_extent(y.shape[1], p.constraints);
    const auto total = nx.sum(ny);
    if (!total) throw Diagnostic("E207", "invalid concatenation along columns");
    rows = rm;
    cols = *total;
    return x;
  }
  for (std::size_t i = 1; i < args.size(); ++i) {
    const auto& y = values[args[i]];
    if (x.dtype != y.dtype) throw Diagnostic("E202", "implicit dtype conversion");
    for (std::size_t j = 0; j < 2; ++j) {
      if (x.shape[j].is_one()) {
        x.shape[j] = y.shape[j];
      } else if (!y.shape[j].is_one()) {
        SymExtent merged{};
        if (!match_extent(p, x.shape[j], y.shape[j], merged))
          throw Diagnostic("E207", "broadcast mismatch");
        x.shape[j] = merged;
      }
    }
  }
  return x;
}

const SymAxis& sym_axis(const SymbolicProgram& p, std::size_t index) {
  return index < p.grid.size() ? p.grid[index] : p.reduce->axis;
}

bool has_tensor_dim(const SymbolicProgram& p, std::string_view dim) {
  for (const auto& t : p.tensors) {
    if (t.shape[0] == dim || t.shape[1] == dim) return true;
  }
  return false;
}

void sym_access(SymbolicProgram& p, const Tensor& t, const Offsets& offsets, SymTile type,
                bool store, bool batched) {
  if (t.dtype != type.dtype) throw Diagnostic("E202", "dtype mismatch at " + t.name);
  const std::size_t start = batched ? 1 : 0;
  if (batched && (p.grid.size() < 2 || p.grid[0].dim != "B" || !p.grid[0].step.is_one()))
    throw Diagnostic("E207", "batched access requires a unit batch grid axis");
  if (store) {
    for (std::size_t i = start; i < p.grid.size(); ++i) {
      if (offsets[0] != i && offsets[1] != i) throw Diagnostic("E306", "unbound map axis at store");
    }
  }
  for (std::size_t i = 0; i < 2; ++i) {
    if (!offsets[i]) {
      if (t.shape[i] == "1") {
        if (!type.shape[i].is_one()) throw Diagnostic("E207", "incomplete fixed axis at " + t.name);
        continue;
      }
      const auto norm = normalize_extent(type.shape[i], p.constraints);
      const auto tp = std::ranges::find_if(p.tile_params, [&](const TileParam& param) {
        return param.role == Role::full_axis && param.axis == t.shape[i];
      });
      if (tp == p.tile_params.end()) throw Diagnostic("E207", "incomplete fixed axis at " + t.name);
      SymExtent resolved{};
      if (!match_extent(p, norm, SymExtent::symbol(tp->name), resolved))
        throw Diagnostic("E207", "incomplete fixed axis at " + t.name);
      continue;
    }
    const auto& a = sym_axis(p, *offsets[i]);
    if (a.dim != t.shape[i]) throw Diagnostic("E207", "axis or extent mismatch at " + t.name);
    SymExtent resolved{};
    if (!match_extent(p, a.step, type.shape[i], resolved))
      throw Diagnostic("E207", "axis or extent mismatch at " + t.name);
  }
}

std::vector<SymTile> verify_sym_block(SymbolicProgram& p, const SymBlock& block,
                                      const std::vector<SymTile>& prefix, std::size_t state_start,
                                      std::size_t state_end) {
  std::vector<SymTile> values = prefix;
  for (const auto& binding : block.bindings) {
    if (const auto* slice = std::get_if<SymSlice>(&binding)) {
      if (slice->tensor >= p.tensors.size() - p.stores.size())
        throw Diagnostic("E305", "read of output");
      const bool batched = slice->viewed && !p.grid.empty() && p.grid[0].dim == "B";
      sym_access(p, p.tensors[slice->tensor], slice->offsets, slice->type, false, batched);
      values.push_back(slice->type);
    } else if (const auto* coord = std::get_if<SymCoord>(&binding)) {
      const auto& [m, n] = coord->type.shape;
      if (!m.is_one() && !n.is_one())
        throw Diagnostic("E206", "coordinate must be a vector matching its axis");
      if (coord->coord) {
        const auto& len = m.is_one() ? n : m;
        SymExtent resolved{};
        if (!match_extent(p, sym_axis(p, *coord->coord).step, len, resolved))
          throw Diagnostic("E206", "coordinate must be a vector matching its axis");
      }
      values.push_back(coord->type);
    } else {
      const auto& call = std::get<Call>(binding);
      const auto& fn = p.payloads[call.payload];
      if (fn.params.size() != call.args.size())
        throw Diagnostic("E204", "wrong arity for " + fn.name);
      for (std::size_t i = 0; i < fn.params.size(); ++i) {
        const auto arg = call.args[i];
        match_sym_tile(p, values[arg], fn.params[i], arg >= state_start && arg < state_end);
      }
      for (const auto& rt : fn.result_types) values.push_back(rt);
    }
  }
  return values;
}

}  // namespace

void verify_symbolic(SymbolicProgram& p) {
  p.constraints.clear();
  for (auto& fn : p.payloads) {
    auto types = fn.params;
    for (auto& op : fn.ops) {
      if (op.op == Op::dim_extent && !has_tensor_dim(p, op.dim))
        throw Diagnostic("E201", "unknown dimension " + op.dim);
      op.type = infer_symbolic(p, op, types);
      types.push_back(op.type);
    }
    if (fn.results.size() != fn.result_types.size())
      throw Diagnostic("E204", "payload return arity mismatch");
    for (std::size_t i = 0; i < fn.results.size(); ++i)
      match_sym_tile(p, types[fn.results[i]], fn.result_types[i]);
  }

  const auto pro_values = verify_sym_block(p, p.prologue, {}, 0, 0);
  auto body_prefix = pro_values;
  if (p.reduce) {
    const auto& r = *p.reduce;
    bool bound = has_tensor_dim(p, r.axis.dim);
    for (const auto& binding : r.step.bindings) {
      if (const auto* s = std::get_if<SymSlice>(&binding); s && s->viewed) bound = true;
    }
    if (!bound) throw Diagnostic("E207", "unknown reduction dimension " + r.axis.dim);
    if (r.lower && (r.lower->coord >= p.grid.size() || !r.lower->step_offset.is_const() ||
                    r.lower->step_offset.num != 0))
      throw Diagnostic("E206", "invalid reduction lower bound");
    if (r.upper) {
      SymExtent resolved{};
      if (r.upper->coord >= p.grid.size() ||
          !match_extent(p, r.upper->step_offset, p.grid[r.upper->coord].step, resolved))
        throw Diagnostic("E206", "invalid reduction upper bound");
    }
    if (r.inits.empty()) throw Diagnostic("E204", "reduction requires at least one state");
    auto step_prefix = pro_values;
    const auto state_start = step_prefix.size();
    std::vector<SymTile> state_tiles;
    for (const auto& init : r.inits) {
      step_prefix.push_back(init.tile);
      body_prefix.push_back(init.tile);
      state_tiles.push_back(init.tile);
    }
    const auto step_values =
        verify_sym_block(p, r.step, step_prefix, state_start, step_prefix.size());
    if (r.step.results.size() != r.inits.size())
      throw Diagnostic("E204", "tile_reduce step return count must match init_val count");
    for (std::size_t i = 0; i < r.inits.size(); ++i)
      match_sym_tile(p, step_values[r.step.results[i]], r.inits[i].tile, true);
    if (r.combine) {
      const auto& combine = p.payloads[*r.combine];
      std::vector<SymTile> expected = state_tiles;
      expected.insert(expected.end(), state_tiles.begin(), state_tiles.end());
      if (combine.params.size() != expected.size() ||
          combine.result_types.size() != state_tiles.size())
        throw Diagnostic("E402", "combine_fn must have signature (state..., state...) -> state...");
      for (std::size_t i = 0; i < expected.size(); ++i) {
        try {
          match_sym_tile(p, combine.params[i], expected[i]);
        } catch (const Diagnostic&) {
          throw Diagnostic("E402", "combine_fn must have signature (state..., state...) -> state...");
        }
      }
      for (std::size_t i = 0; i < state_tiles.size(); ++i) {
        try {
          match_sym_tile(p, combine.result_types[i], state_tiles[i]);
        } catch (const Diagnostic&) {
          throw Diagnostic("E402", "combine_fn must have signature (state..., state...) -> state...");
        }
      }
    }
  }
  const auto values = verify_sym_block(p, p.body, body_prefix, 0, 0);
  auto output = p.tensors.size() - p.stores.size();
  for (const auto& store : p.stores)
    sym_access(p, p.tensors[output++], store.offsets, values[store.value], true, store.batched);
}

}  // namespace tilefusion::pce
