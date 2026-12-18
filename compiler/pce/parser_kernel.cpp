module tilefusion.pce;
import std;

namespace tilefusion::pce::detail {
namespace {

bool is_digit(char c) { return c >= '0' && c <= '9'; }

std::array<OffsetAtom, 2> parse_offsets(ParseCursor& c) {
  auto res = c.parse_pair<OffsetAtom>([&]() -> OffsetAtom {
    const auto loc = c.span();
    if (c.take("0")) return {std::nullopt, loc};
    if (!c.at_end() && is_digit(c.peek().front())) c.fail("E302", "nonzero literal offset");
    auto id = c.parse_ident();
    if (c.peek() == "+" || c.peek() == "-") c.fail("E301", "coupled offset");
    if (c.peek() != "," && c.peek() != ")") c.fail("E302", "nonlinear offset");
    return {std::move(id), loc};
  });
  if (res[0].coord && res[1].coord && res[0].coord->text == res[1].coord->text)
    c.fail("E301", "repeated coordinate");
  return res;
}

InitTileNode parse_init_tile(ParseCursor& c) {
  const auto loc = c.span();
  if (c.take("tile_zeros")) {
    c.expect("(");
    auto sh = c.parse_pair<SizeAtom>([&] { return c.parse_size(); });
    c.expect(",");
    auto dt = c.parse_dtype();
    c.expect(")");
    return {std::move(sh), 0.0f, dt, loc};
  }
  c.expect("tile_full");
  c.expect("(");
  auto sh = c.parse_pair<SizeAtom>([&] { return c.parse_size(); });
  c.expect(",");
  const float fill = c.parse_float();
  c.expect(",");
  auto dt = c.parse_dtype();
  c.expect(")");
  return {std::move(sh), fill, dt, loc};
}

std::unique_ptr<L1Expr> parse_l1_expr(ParseCursor& c, bool in_step = false, int depth = 0) {
  if (depth > 64) c.fail("E000", "call nesting limit");
  if (c.is_control()) c.fail("E102", "control flow in kernel");
  auto node = std::make_unique<L1Expr>();
  node->span = c.span();
  auto key = c.parse_ident();
  if (c.peek() == "[" || key.text == "atomic_add" || key.text == "alloc_shared")
    c.fail("E103", "raw memory operation");
  node->name = key;
  if (key.text == "tile_coord") {
    node->kind = L1Expr::Kind::coord;
    c.expect("(");
    if (!c.take("0")) node->coord_ref = c.parse_ident();
    c.expect(",");
    node->sizes = c.parse_pair<SizeAtom>([&] { return c.parse_size(); });
    c.expect(")");
  } else if (c.take(".")) {
    if (c.peek() == "store" && in_step) c.fail("E106", "store in reduction step");
    node->kind = L1Expr::Kind::slice;
    if (c.take("group_slice")) node->slice_kind = L1Expr::SliceKind::grouped;
    else if (c.take("view_slice")) node->slice_kind = L1Expr::SliceKind::viewed;
    else c.expect("slice");
    c.expect("(");
    if (c.peek() == "offsets") c.keyword("offsets");
    node->offsets = parse_offsets(c);
    c.expect(",");
    if (c.peek() == "sizes") c.keyword("sizes");
    node->sizes = c.parse_pair<SizeAtom>([&] { return c.parse_size(); });
    if (node->slice_kind == L1Expr::SliceKind::grouped) {
      c.expect(",");
      c.keyword("group_sizes");
      const auto groups = c.parse_pair<std::size_t>([&] { return c.parse_positive("E303"); });
      for (std::size_t i = 0; i < 2; ++i) {
        if (!std::has_single_bit(groups[i])) c.fail("E303", "group size must be a power of two");
      }
      if (groups != Shape{1, 1}) c.fail("E502", "non-unit groups not supported");
    }
    if (c.take(",") && c.peek() != ")") {
      if (c.peek() == "strides") {
        c.keyword("strides");
        const auto strides = c.parse_pair<std::size_t>([&] { return c.parse_positive("E302"); });
        if (strides[1] != 1) c.fail("E304", "innermost stride must be one");
        if (strides[0] != 1) c.fail("E502", "non-unit outer stride not supported");
        if (c.peek() != ")") c.expect(",");
      }
      if (c.peek() != ")") {
        c.keyword("pad");
        node->pad = c.parse_float();
        c.take(",");
      }
    }
    c.expect(")");
  } else if (c.peek() == "(") {
    node->kind = L1Expr::Kind::call;
    c.parse_list([&] { node->args.push_back(parse_l1_expr(c, in_step, depth + 1)); });
  } else {
    node->kind = L1Expr::Kind::ident;
  }
  if (c.peek() == "+" || c.peek() == "-" || c.peek() == "*" || c.peek() == "/" ||
      c.peek() == "." || c.peek() == "<" || c.peek() == ">")
    c.fail("E101", "arithmetic outside payload");
  return node;
}

ReduceNode parse_reduce(ParseCursor& c) {
  ReduceNode r{};
  r.span = c.span();
  c.expect("(");
  c.keyword("reduce_dim");
  r.axis = c.parse_ident();
  c.expect(",");
  c.keyword("step");
  r.step = c.parse_size();
  c.expect(",");
  if (c.peek() == "lower") {
    const auto loc = c.span();
    c.keyword("lower");
    r.lower = BoundNode{c.parse_ident(), std::nullopt, loc};
    c.expect(",");
  }
  if (c.peek() == "upper") {
    const auto loc = c.span();
    c.keyword("upper");
    c.expect("min");
    c.expect("(");
    if (c.parse_ident().text != r.axis.text) c.fail("E207", "upper bound dim must match reduce_dim");
    c.expect(",");
    auto coord = c.parse_ident();
    c.expect("+");
    auto off = c.parse_size();
    c.expect(")");
    r.upper = BoundNode{std::move(coord), std::move(off), loc};
    c.expect(",");
  }
  c.keyword("init_val");
  if (c.peek() == "(") {
    c.parse_list([&] { r.inits.push_back(parse_init_tile(c)); });
    if (r.inits.empty()) c.fail("E204", "empty reduction init tuple");
  } else {
    r.inits.push_back(parse_init_tile(c));
  }
  c.expect(",");
  c.keyword("step_fn");
  c.expect("lambda");
  std::vector<Ident> params;
  do {
    params.push_back(c.parse_ident());
  } while (c.take(","));
  if (params.size() < 2) c.fail("E204", "step_fn requires state and reduction coordinate");
  r.coord_param = std::move(params.back());
  params.pop_back();
  r.state_params = std::move(params);
  c.expect(":");
  r.step_expr = parse_l1_expr(c, true);
  if (c.peek() != ")") c.expect(",");
  if (c.peek() == "associative") {
    c.keyword("associative");
    r.associative = c.parse_bool();
    if (c.peek() != ")") c.expect(",");
  }
  if (c.peek() == "commutative") {
    c.keyword("commutative");
    r.commutative = c.parse_bool();
    if (c.peek() != ")") c.expect(",");
  }
  if (c.peek() == "combine_fn") {
    c.keyword("combine_fn");
    r.combine_fn = c.parse_ident();
    c.take(",");
  }
  c.expect(")");
  return r;
}

}  // namespace

KernelDecl parse_kernel(ParseCursor& c, Span start) {
  KernelDecl k{};
  k.span = start;
  try {
    c.expect("def");
    k.name = c.parse_ident();
    c.parse_list([&] {
      auto pname = c.parse_ident();
      c.expect(":");
      if (c.take("constexpr")) {
        if (c.take("[")) {
          if (!c.take("f32")) c.fail("E603", "expected constexpr[f32] for " + pname.text);
          c.expect("]");
          k.const_params.push_back({std::move(pname), true, pname.span});
        } else {
          k.const_params.push_back({std::move(pname), false, pname.span});
        }
        return;
      }
      c.expect("Tensor");
      c.expect("[");
      auto dim = [&]() -> Ident {
        const auto loc = c.span();
        if (c.take("1")) return {"1", loc};
        return c.parse_ident();
      };
      auto rows = dim();
      c.expect(",");
      auto cols = dim();
      c.expect(",");
      auto dt = c.parse_dtype();
      c.expect("]");
      k.tensors.push_back({std::move(pname), {std::move(rows), std::move(cols)}, dt, pname.span});
    });
    c.expect(":");
    c.expect("def");
    k.block_name = c.parse_ident();
    c.parse_list([&] {
      auto cname = c.parse_ident();
      c.expect(":");
      c.expect("Coord");
      k.block_coords.push_back(std::move(cname));
    });
    c.expect(":");

    while (!c.at_end() && c.peek() != "tile_map") {
      const auto line = c.cur().span.line;
      try {
        if (c.is_control()) c.fail("E102", "control flow in kernel");
        auto key = c.parse_ident();
        if (c.peek() == "[" || key.text == "atomic_add" || key.text == "alloc_shared")
          c.fail("E103", "raw memory operation");
        if (c.take(".")) {
          const bool batched = c.take("batch_store");
          if (!batched) c.expect("store");
          c.expect("(");
          if (c.peek() == "offsets") c.keyword("offsets");
          auto pos = parse_offsets(c);
          c.expect(",");
          if (c.peek() == "value") c.keyword("value");
          auto val = parse_l1_expr(c);
          if (c.take(",") && c.peek() != ")") {
            c.keyword("reduce_mode");
            c.expect("\"");
            if (!c.take("overwrite")) c.fail("E403", "only overwrite stores are supported");
            c.expect("\"");
            c.take(",");
          }
          c.expect(")");
          k.stores.push_back({std::move(key), batched, std::move(pos), std::move(val), key.span});
          continue;
        }
        if (!k.stores.empty()) c.fail("E305", "stores must end the block");
        std::vector<Ident> targets{std::move(key)};
        while (c.take(",")) targets.push_back(c.parse_ident());
        c.expect("=");
        AssignStmt stmt{};
        stmt.span = targets.front().span;
        stmt.targets = std::move(targets);
        if (c.take("tile_reduce")) stmt.reduce = parse_reduce(c);
        else stmt.expr = parse_l1_expr(c);
        k.assigns.push_back(std::move(stmt));
      } catch (const ParseAbort&) {
        c.sync_line(line);
      }
    }

    if (c.take("tile_map")) {
      TileMapStmt tm{};
      tm.span = c.span();
      c.expect("(");
      c.keyword("grid_shape");
      c.parse_list([&] { tm.grid.push_back(c.parse_ident()); });
      c.expect(",");
      c.keyword("tile_shape");
      c.parse_list([&] { tm.tile_shape.push_back(c.parse_size()); });
      c.expect(",");
      c.keyword("fn");
      tm.fn = c.parse_ident();
      c.take(",");
      c.expect(")");
      k.tile_map = std::move(tm);
    } else {
      c.error("E000", "expected tile_map", c.span());
    }
  } catch (const ParseAbort&) {
    // Partial KernelDecl preserved for LSP diagnostics/completion.
  }
  return k;
}

}  // namespace tilefusion::pce::detail
