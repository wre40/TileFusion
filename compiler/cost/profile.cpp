module tilefusion.cost;
import std;

namespace tilefusion {
namespace {

pce::SymExtent resolve_extent(pce::SymExtent e, const std::vector<pce::SymEq>& eqs) {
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

SymDim decode_dim(const pce::SymExtent& raw, const pce::SymbolicProgram& p) {
  const auto e = resolve_extent(raw, p.constraints);
  const double scale = static_cast<double>(e.num) / static_cast<double>(e.den);
  if (e.param.empty()) return {DimTag::one, scale};
  const auto tp = std::ranges::find(p.tile_params, e.param, &pce::TileParam::name);
  if (tp != p.tile_params.end()) {
    if (tp->role == pce::Role::reduction) return {DimTag::bk, scale};
    if (tp->role == pce::Role::full_axis) {
      if (tp->axis == "N") return {DimTag::bn, scale};
      if (tp->axis == "H") return {DimTag::bn, 0.5 * scale};
      return {DimTag::bn, scale};
    }
    if (tp->axis == "M") return {DimTag::bm, scale};
    if (tp->axis == "N") return {DimTag::bn, scale};
  }
  return {DimTag::one, scale};
}

SymTile decode_tile(const pce::SymShape& sh, const pce::SymbolicProgram& p, double weight = 1.0) {
  return {decode_dim(sh[0], p), decode_dim(sh[1], p), weight};
}

double op_weight(pce::Op op) {
  using enum pce::Op;
  switch (op) {
    case literal:
    case dim_extent:
    case scalar_param:
    case transpose:
    case left_half:
    case right_half:
    case concat:
      return 0.0;
    case exp:
    case log:
    case sqrt:
    case rsqrt:
    case silu:
      return 4.0;
    default:
      return 1.0;
  }
}

}  // namespace

CostProfile analyze_pce(const pce::SymbolicProgram& p) {
  CostProfile prof;
  prof.params = p.tile_params;
  for (const auto& ax : p.grid) {
    if (ax.dim == "N") prof.has_n_grid = true;
  }
  for (const auto& tp : p.tile_params) {
    if (tp.role == pce::Role::full_axis && tp.axis == "N") prof.n_full_axis = true;
    if (tp.role == pce::Role::full_axis && tp.axis == "H") prof.has_bh = true;
  }
  prof.n_singleton = !prof.has_n_grid && !prof.n_full_axis;
  prof.has_reduce = p.reduce.has_value();
  if (p.reduce) {
    prof.reduce_unit_step = p.reduce->axis.step.is_one();
    prof.associative = p.reduce->associative;
    prof.triangular_reduce = p.reduce->lower.has_value() || p.reduce->upper.has_value();
    for (const auto& init : p.reduce->inits)
      prof.state_tiles.push_back(decode_tile(init.tile.shape, p));
  }

  auto scan_payload = [&](const pce::SymPayload& fn, bool in_reduce) {
    std::vector<pce::SymShape> shapes;
    shapes.reserve(fn.params.size() + fn.ops.size());
    for (const auto& param : fn.params) shapes.push_back(param.shape);
    for (const auto& op : fn.ops) {
      shapes.push_back(op.type.shape);
      if (op.op == pce::Op::dot) {
        prof.has_dot = true;
        const auto& a = shapes[op.args[0]];
        const auto& b = shapes[op.args[1]];
        prof.dots.push_back({decode_dim(a[0], p), decode_dim(a[1], p), decode_dim(b[1], p), in_reduce});
        // Non-state dot intermediates (e.g. Q@K^T scores) require on-chip scratch.
        if (op.args.size() == 2) prof.scratch_tiles.push_back(decode_tile(op.type.shape, p));
        continue;
      }
      const double w = op_weight(op.op);
      if (w == 0.0) continue;
      const bool is_row_red = op.op == pce::Op::row_sum || op.op == pce::Op::row_max;
      if (is_row_red) ++(in_reduce ? prof.step_row_reduces : prof.outer_row_reduces);
      const auto& work_shape = is_row_red ? shapes[op.args[0]] : op.type.shape;
      auto& vec_dst = in_reduce ? prof.step_vec : prof.outer_vec;
      vec_dst.push_back(decode_tile(work_shape, p, w));
    }
  };

  // Non-batched viewed slices compute 1D coordinate unpacking & bounds checks
  // and have higher addressing overhead than plain affine slices.
  constexpr double kIndexViewOps = 6.0;
  const bool batched = !p.grid.empty() && p.grid[0].dim == "B";
  auto scan_block = [&](const pce::SymBlock& blk, bool in_reduce,
                        std::vector<pce::SymShape>& slots) {
    for (const auto& b : blk.bindings) {
      if (const auto* s = std::get_if<pce::SymSlice>(&b)) {
        auto& dst = in_reduce ? prof.step_reads : prof.outer_reads;
        dst.push_back(decode_tile(s->type.shape, p));
        if (s->viewed && !batched) {
          auto& vec_dst = in_reduce ? prof.step_vec : prof.outer_vec;
          vec_dst.push_back(decode_tile(s->type.shape, p, kIndexViewOps));
          if (in_reduce) prof.step_has_index_view = true;
        }
        slots.push_back(s->type.shape);
      } else if (const auto* c = std::get_if<pce::SymCoord>(&b)) {
        slots.push_back(c->type.shape);
      } else {
        const auto& fn = p.payloads[std::get<pce::Call>(b).payload];
        scan_payload(fn, in_reduce);
        for (const auto& rt : fn.result_types) slots.push_back(rt.shape);
      }
    }
  };

  std::vector<pce::SymShape> pro_slots;
  scan_block(p.prologue, false, pro_slots);
  if (p.reduce) {
    auto step_slots = pro_slots;
    for (const auto& init : p.reduce->inits) step_slots.push_back(init.tile.shape);
    scan_block(p.reduce->step, true, step_slots);
  }
  auto body_slots = pro_slots;
  if (p.reduce) {
    for (const auto& init : p.reduce->inits) body_slots.push_back(init.tile.shape);
  }
  scan_block(p.body, false, body_slots);
  for (const auto& st : p.stores) prof.writes.push_back(decode_tile(body_slots[st.value], p));

  prof.allow_l2_swizzle = prof.has_dot && prof.has_n_grid;
  // Any single-state zero-initialized associative reduction with an identity body can split K.
  prof.allow_split_k =
      p.reduce && p.reduce->associative && !p.reduce->lower && !p.reduce->upper &&
      p.reduce->inits.size() == 1 && p.reduce->inits[0].value == 0.0f &&
      p.body.bindings.empty() && p.stores.size() == 1 && !batched;
  return prof;
}

CostProfile profile_template(std::string_view source) {
  return analyze_pce(pce::parse_template(source));
}

}  // namespace tilefusion
