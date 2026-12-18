module tilefusion.pce;
import std;

namespace tilefusion::pce {
namespace detail {

void ElabContext::add_error(const char* code, const std::string& msg, Span sp) {
  res.diagnostics.push_back({code, msg, sp});
}

std::size_t ElabContext::add_def(std::string name, SymbolKind kind, Span sp,
                                 std::optional<SymTile> tile) {
  const auto id = res.symbols.defs.size();
  res.symbols.defs.push_back({std::move(name), kind, sp, std::move(tile), std::nullopt});
  return id;
}

void ElabContext::add_ref(Span sp, std::size_t def) { res.symbols.refs.push_back({sp, def}); }

SymExtent ElabContext::eval_size(const SizeAtom& sz) {
  if (sz.param.empty()) return SymExtent::literal(sz.literal);
  if (!tile_params.contains(sz.param)) {
    add_error("E201", "not a tile constexpr: " + sz.param, sz.span);
    return SymExtent::literal(1);
  }
  if (auto it = const_defs.find(sz.param); it != const_defs.end()) add_ref(sz.span, it->second);
  return SymExtent::symbol(sz.param);
}

void ElabContext::bind_tile_param(const SizeAtom& sz, const std::string& axis, Role role) {
  if (sz.param.empty()) return;
  if (!tile_params.contains(sz.param)) {
    add_error("E201", "not a tile constexpr: " + sz.param, sz.span);
    return;
  }
  auto it = bound_tile_params.find(sz.param);
  if (it != bound_tile_params.end()) {
    if (it->second.axis != axis || it->second.role != role)
      add_error("E602", "conflicting axis or role for " + sz.param, sz.span);
    return;
  }
  TileParam tp{sz.param, axis, role};
  bound_tile_params.emplace(sz.param, tp);
  prog.tile_params.push_back(std::move(tp));
}

}  // namespace detail

namespace {

using Id = std::size_t;
using Scope = std::map<std::string, Id>;
using detail::ElabContext;

std::optional<Op> l2_primitive(std::string_view key) {
  static const std::map<std::string_view, Op> ops{
      {"tile_dot", Op::dot},       {"tile_row_sum", Op::row_sum}, {"tile_row_max", Op::row_max},
      {"exp", Op::exp},            {"log", Op::log},              {"sqrt", Op::sqrt},
      {"rsqrt", Op::rsqrt},        {"silu", Op::silu},            {"transpose", Op::transpose},
      {"left_half", Op::left_half},{"right_half", Op::right_half},{"concat", Op::concat},
      {"ge", Op::ge},              {"lt", Op::lt},                {"select", Op::select},
  };
  auto it = ops.find(key);
  if (it == ops.end()) return std::nullopt;
  return it->second;
}

SymTile eval_tile(ElabContext& ctx, const TileTypeNode& t) {
  return {{ctx.eval_size(t.shape[0]), ctx.eval_size(t.shape[1])}, t.dtype};
}

Id emit_l2_expr(ElabContext& ctx, SymPayload& fn, Id pid, const Scope& vals,
                const std::map<std::string, Id>& vdefs, const L2Expr& e) {
  auto emit = [&](Op op, std::vector<Id> args) {
    fn.ops.push_back({op, std::move(args), {}});
    return fn.params.size() + fn.ops.size() - 1;
  };
  switch (e.kind) {
    case L2Expr::Kind::literal: {
      const auto id = emit(Op::literal, {});
      fn.ops.back().literal = e.literal;
      return id;
    }
    case L2Expr::Kind::dim_scalar: {
      const auto id = emit(Op::dim_extent, {});
      fn.ops.back().dim = e.text;
      return id;
    }
    case L2Expr::Kind::cast: {
      const auto arg = emit_l2_expr(ctx, fn, pid, vals, vdefs, *e.args[0]);
      const auto id = emit(Op::cast, {arg});
      fn.ops.back().type.dtype = e.cast_dtype;
      return id;
    }
    case L2Expr::Kind::binary: {
      const auto a = emit_l2_expr(ctx, fn, pid, vals, vdefs, *e.args[0]);
      const auto b = emit_l2_expr(ctx, fn, pid, vals, vdefs, *e.args[1]);
      const auto op = e.text == "+" ? Op::add
                    : e.text == "-" ? Op::sub
                    : e.text == "*" ? Op::mul
                                    : Op::div;
      return emit(op, {a, b});
    }
    case L2Expr::Kind::call: {
      if (e.text == fn.name) {
        ctx.add_error("E105", "recursive payload " + e.text, e.span);
        return 0;
      }
      const auto op = l2_primitive(e.text);
      if (!op) {
        ctx.add_error("E104", "not a pure L2 primitive: " + e.text, e.span);
        return 0;
      }
      std::vector<Id> args;
      for (const auto& a : e.args) args.push_back(emit_l2_expr(ctx, fn, pid, vals, vdefs, *a));
      return emit(*op, std::move(args));
    }
    case L2Expr::Kind::ident: {
      if (ctx.scalar_params.contains(e.text)) {
        ctx.used_scalars.insert(e.text);
        ctx.add_ref(e.span, ctx.const_defs.at(e.text));
        const auto id = emit(Op::scalar_param, {});
        fn.ops.back().dim = e.text;
        return id;
      }
      if (ctx.tile_params.contains(e.text)) {
        ctx.add_error("E602", "tile constexpr cannot be used as scalar value: " + e.text, e.span);
        return 0;
      }
      auto it = vals.find(e.text);
      if (it == vals.end()) {
        ctx.add_error("E104", "value outside payload: " + e.text, e.span);
        return 0;
      }
      if (auto dit = vdefs.find(e.text); dit != vdefs.end()) ctx.add_ref(e.span, dit->second);
      return it->second;
    }
    case L2Expr::Kind::error:
      return 0;
  }
  std::unreachable();
}

void elaborate_payload(ElabContext& ctx, const PayloadDecl& pd) {
  const auto pid = ctx.prog.payloads.size();
  if (!ctx.payloads.emplace(pd.name.text, pid).second)
    ctx.add_error("E000", "duplicate definition of " + pd.name.text, pd.name.span);
  ctx.payload_defs.push_back(ctx.add_def(pd.name.text, SymbolKind::payload, pd.name.span));

  SymPayload fn{};
  fn.name = pd.name.text;
  Scope vals;
  std::map<std::string, Id> vdefs;
  for (const auto& [pname, ptype] : pd.params) {
    if (ctx.scalar_params.contains(pname.text))
      ctx.add_error("E603", "definition shadows scalar " + pname.text, pname.span);
    const auto slot = fn.params.size();
    if (!vals.emplace(pname.text, slot).second)
      ctx.add_error("E000", "duplicate definition of " + pname.text, pname.span);
    const auto ty = eval_tile(ctx, ptype);
    fn.params.push_back(ty);
    const auto did = ctx.add_def(pname.text, SymbolKind::local, pname.span, ty);
    vdefs[pname.text] = did;
    ctx.payload_val_defs.push_back({did, {pid, slot}});
  }
  for (const auto& rt : pd.result_types) fn.result_types.push_back(eval_tile(ctx, rt));
  for (const auto& st : pd.stmts) {
    if (ctx.scalar_params.contains(st.target.text))
      ctx.add_error("E603", "definition shadows scalar " + st.target.text, st.target.span);
    const auto slot = emit_l2_expr(ctx, fn, pid, vals, vdefs, *st.value);
    if (!vals.emplace(st.target.text, slot).second)
      ctx.add_error("E000", "duplicate definition of " + st.target.text, st.target.span);
    const auto did = ctx.add_def(st.target.text, SymbolKind::local, st.target.span);
    vdefs[st.target.text] = did;
    ctx.payload_val_defs.push_back({did, {pid, slot}});
  }
  if (pd.returns.size() != fn.result_types.size())
    ctx.add_error("E204", "return arity does not match payload signature", pd.span);
  for (const auto& r : pd.returns) fn.results.push_back(emit_l2_expr(ctx, fn, pid, vals, vdefs, *r));
  ctx.prog.payloads.push_back(std::move(fn));
}

}  // namespace

ElaborateResult elaborate(const SyntaxModule& syntax) {
  ElabContext ctx{};
  ctx.res.diagnostics = syntax.diagnostics;
  if (!syntax.kernel) return std::move(ctx.res);
  const auto& kd = *syntax.kernel;
  ctx.prog.name = kd.name.text;
  if (kd.tensors.size() < 2) {
    ctx.add_error("E000", "expected input and output tensors", kd.span);
    return std::move(ctx.res);
  }

  for (const auto& t : kd.tensors) {
    if (!ctx.tensors.emplace(t.name.text, ctx.prog.tensors.size()).second)
      ctx.add_error("E000", "duplicate definition of " + t.name.text, t.name.span);
    ctx.tensor_defs.push_back(ctx.add_def(t.name.text, SymbolKind::tensor, t.name.span));
    ctx.prog.tensors.push_back({t.name.text, {t.shape[0].text, t.shape[1].text}, t.dtype});
  }
  for (const auto& cp : kd.const_params) {
    if (cp.is_scalar) {
      if (!ctx.scalar_params.insert(cp.name.text).second || ctx.tile_params.contains(cp.name.text)) {
        ctx.add_error("E603", "duplicate scalar " + cp.name.text, cp.name.span);
        continue;
      }
      ctx.prog.scalar_params.push_back(cp.name.text);
      ctx.const_defs[cp.name.text] = ctx.add_def(cp.name.text, SymbolKind::scalar_param, cp.name.span);
    } else {
      if (ctx.scalar_params.contains(cp.name.text) || !ctx.tile_params.insert(cp.name.text).second) {
        ctx.add_error("E602", "duplicate constexpr " + cp.name.text, cp.name.span);
        continue;
      }
      ctx.const_defs[cp.name.text] = ctx.add_def(cp.name.text, SymbolKind::tile_param, cp.name.span);
    }
  }
  for (const auto& t : kd.tensors) {
    if (ctx.tile_params.contains(t.name.text))
      ctx.add_error("E602", "tile constexpr shadows tensor " + t.name.text, t.name.span);
    if (ctx.scalar_params.contains(t.name.text))
      ctx.add_error("E603", "definition shadows scalar " + t.name.text, t.name.span);
    for (const auto& d : t.shape) {
      if (ctx.tile_params.contains(d.text))
        ctx.add_error("E602", "tile constexpr shadows dimension " + d.text, d.span);
      if (ctx.scalar_params.contains(d.text))
        ctx.add_error("E603", "scalar shadows dimension " + d.text, d.span);
    }
  }

  for (const auto& pd : syntax.payloads) elaborate_payload(ctx, pd);
  detail::elaborate_kernel(ctx, kd);

  if (!ctx.res.diagnostics.empty()) return std::move(ctx.res);
  try {
    verify_symbolic(ctx.prog);
  } catch (const Diagnostic& err) {
    ctx.add_error(err.code.c_str(), err.what(), err.span.line ? err.span : kd.span);
    return std::move(ctx.res);
  }

  for (const auto& [def_id, loc] : ctx.payload_val_defs) {
    const auto& fn = ctx.prog.payloads[loc.first];
    const auto slot = loc.second;
    if (slot < fn.params.size()) ctx.res.symbols.defs[def_id].tile = fn.params[slot];
    else if (slot - fn.params.size() < fn.ops.size())
      ctx.res.symbols.defs[def_id].tile = fn.ops[slot - fn.params.size()].type;
  }
  for (const auto& tp : ctx.prog.tile_params) {
    if (auto it = ctx.const_defs.find(tp.name); it != ctx.const_defs.end())
      ctx.res.symbols.defs[it->second].role = tp.role;
  }
  ctx.res.program = std::move(ctx.prog);
  return std::move(ctx.res);
}

SymbolicProgram parse_template(std::string_view source) {
  const auto ast = parse_syntax(source);
  auto res = elaborate(ast);
  if (!res.diagnostics.empty()) {
    const auto& d = res.diagnostics.front();
    throw Diagnostic(d.code, d.message, d.span);
  }
  return std::move(*res.program);
}

Kernel parse(std::string_view source, const Options& options) {
  return specialize(parse_template(source), options);
}

}  // namespace tilefusion::pce
