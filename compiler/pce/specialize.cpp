module tilefusion.pce.ir;
import std;

namespace tilefusion::pce {
namespace {

bool has_tensor_dim(const Program& p, std::string_view dim) {
  for (const auto& t : p.tensors) {
    if (t.shape[0] == dim || t.shape[1] == dim) return true;
  }
  return false;
}

std::size_t eval_concrete(const SymExtent& e, const std::map<std::string, std::int64_t>& sizes) {
  const std::size_t base = e.param.empty() ? 1 : static_cast<std::size_t>(sizes.at(e.param));
  const std::size_t prod = base * e.num;
  if (prod % e.den != 0) throw Diagnostic("E207", "extent not divisible by " + std::to_string(e.den));
  return prod / e.den;
}

std::size_t tile_bytes(Tile tile, std::size_t limit) {
  const std::size_t elem = tile.dtype == DType::f32 ? sizeof(float) : sizeof(std::uint16_t);
  const auto rows = tile.shape[0], cols = tile.shape[1];
  if (limit / elem / rows < cols) throw Diagnostic("E501", "tile exceeds on-chip capacity");
  return rows * cols * elem;
}

}  // namespace

Kernel specialize(const SymbolicProgram& sym, const Options& options) {
  // 1. Validate tile params, tile_sizes, full_axes, scalars, views, and symbolic relations.
  std::set<std::string> declared;
  std::map<std::string, std::size_t> full_axes;
  for (const auto& param : options.params) {
    if (!declared.insert(param.name).second || !options.tile_sizes.contains(param.name))
      throw Diagnostic("E602", "duplicate or unbound TileParam " + param.name);
    const auto extent = options.tile_sizes.at(param.name);
    if (extent <= 0) throw Diagnostic("E201", "non-positive tile size " + param.name);
    const auto sym_tp = std::ranges::find(sym.tile_params, param.name, &TileParam::name);
    if (sym_tp == sym.tile_params.end() || sym_tp->axis != param.axis || sym_tp->role != param.role)
      throw Diagnostic("E602", "conflicting axis or role for " + param.name);
    if (param.role == Role::full_axis) {
      auto dim = options.full_axes.find(param.axis);
      if (dim == options.full_axes.end() || dim->second != static_cast<std::size_t>(extent) ||
          !full_axes.emplace(*dim).second)
        throw Diagnostic("E602", "inconsistent full-axis binding for " + param.name);
    }
  }
  if (full_axes != options.full_axes) throw Diagnostic("E602", "undeclared full-axis binding");
  if (declared.size() != sym.tile_params.size() || declared.size() != options.tile_sizes.size())
    throw Diagnostic("E602", "TileParams and chosen sizes must cover exactly the tile constexpr parameters");

  if (options.scalars.size() != sym.scalar_params.size())
    throw Diagnostic("E603", "scalar bindings must match constexpr[f32] declarations");
  for (const auto& sc : sym.scalar_params) {
    auto it = options.scalars.find(sc);
    if (it == options.scalars.end()) throw Diagnostic("E603", "unbound scalar " + sc);
    const double v = it->second;
    if (!std::isfinite(v) || std::abs(v) > std::numeric_limits<float>::max() ||
        (v != 0 && static_cast<float>(v) == 0))
      throw Diagnostic("E603", "scalar outside finite f32 range: " + sc);
  }
  for (const auto& vt : sym.view_tensors) {
    if (!options.views.contains(vt)) throw Diagnostic("E602", "unbound tensor view for " + vt);
  }
  for (const auto& eq : sym.constraints) {
    if (eval_concrete(eq.lhs, options.tile_sizes) != eval_concrete(eq.rhs, options.tile_sizes))
      throw Diagnostic("E207", "tile sizes violate symbolic shape constraint");
  }
  if (!options.split_k || (options.split_k > 1 && (!sym.reduce || !sym.reduce->associative)))
    throw Diagnostic("E401", "split_k requires an associative reduction and positive factor");

  // 2. Materialize concrete Program.
  const auto limit = options.max_onchip_bytes.value_or(std::numeric_limits<std::size_t>::max());
  auto to_tile = [&](const SymTile& t) -> Tile {
    return {{eval_concrete(t.shape[0], options.tile_sizes),
             eval_concrete(t.shape[1], options.tile_sizes)},
            t.dtype};
  };
  auto check_dtype = [&](DType dt, const char* what) {
    if (!options.allow_mixed_precision && dt != DType::f32)
      throw Diagnostic("E502", std::string("only f32 ") + what + " supported");
  };

  Program p{};
  p.name = sym.name;
  p.tensors = sym.tensors;
  p.full_axes = std::move(full_axes);
  for (const auto& t : p.tensors) check_dtype(t.dtype, "tensors");

  for (const auto& ax : sym.grid)
    p.grid.push_back({ax.dim, eval_concrete(ax.step, options.tile_sizes)});

  for (const auto& sfn : sym.payloads) {
    Payload fn{};
    fn.name = sfn.name;
    for (const auto& pt : sfn.params) {
      check_dtype(pt.dtype, "payloads");
      const auto ct = to_tile(pt);
      tile_bytes(ct, limit);
      fn.params.push_back(ct);
    }
    for (const auto& sop : sfn.ops) {
      if (sop.op == Op::dot && !options.supports_dot)
        throw Diagnostic("E502", "tile_dot unsupported");
      Instruction op{sop.op, sop.args, to_tile(sop.type), sop.literal, sop.dim};
      if (op.op == Op::scalar_param) {
        op.op = Op::literal;
        op.literal = static_cast<float>(options.scalars.at(sop.dim));
        op.dim.clear();
      } else if (op.op == Op::dim_extent && p.full_axes.contains(op.dim)) {
        op.op = Op::literal;
        op.literal = static_cast<float>(p.full_axes.at(op.dim));
        op.dim.clear();
      }
      tile_bytes(op.type, limit);
      fn.ops.push_back(std::move(op));
    }
    fn.results = sfn.results;
    for (const auto& rt : sfn.result_types) fn.result_types.push_back(to_tile(rt));
    p.payloads.push_back(std::move(fn));
  }

  auto to_block = [&](const SymBlock& sb) -> Block {
    Block blk{};
    auto remaining = limit;
    for (const auto& b : sb.bindings) {
      if (const auto* sl = std::get_if<SymSlice>(&b)) {
        const auto ct = to_tile(sl->type);
        remaining -= tile_bytes(ct, remaining);
        View v = sl->viewed ? options.views.at(p.tensors[sl->tensor].name) : sl->view;
        blk.bindings.emplace_back(Slice{sl->tensor, sl->offsets, ct, sl->pad, v, sl->viewed});
      } else if (const auto* c = std::get_if<SymCoord>(&b)) {
        const auto ct = to_tile(c->type);
        tile_bytes(ct, limit);
        blk.bindings.emplace_back(Coord{c->coord, ct});
      } else {
        blk.bindings.emplace_back(std::get<Call>(b));
      }
    }
    blk.results = sb.results;
    return blk;
  };

  p.prologue = to_block(sym.prologue);
  if (sym.reduce) {
    const auto& sr = *sym.reduce;
    Reduce r{};
    r.axis = {sr.axis.dim, eval_concrete(sr.axis.step, options.tile_sizes)};
    for (const auto& in : sr.inits) {
      check_dtype(in.tile.dtype, "state");
      const auto ct = to_tile(in.tile);
      tile_bytes(ct, limit);
      r.inits.push_back({ct, in.value});
    }
    r.step = to_block(sr.step);
    r.associative = sr.associative;
    r.commutative = sr.commutative;
    r.combine = sr.combine;
    if (sr.lower) r.lower = Bound{sr.lower->coord, eval_concrete(sr.lower->step_offset, options.tile_sizes)};
    if (sr.upper) r.upper = Bound{sr.upper->coord, eval_concrete(sr.upper->step_offset, options.tile_sizes)};
    bool bound = has_tensor_dim(p, r.axis.dim);
    for (const auto& b : r.step.bindings) {
      if (const auto* s = std::get_if<Slice>(&b)) {
        if (view_binds_reduce_k(s->view)) bound = true;
      }
    }
    if (!bound) throw Diagnostic("E207", "unknown reduction dimension " + r.axis.dim);
    p.reduce = std::move(r);
  }
  p.body = to_block(sym.body);
  p.stores = sym.stores;
  return Kernel(std::move(p));
}

}  // namespace tilefusion::pce
