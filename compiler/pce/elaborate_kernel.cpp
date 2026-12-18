module tilefusion.pce;
import std;

namespace tilefusion::pce::detail {
namespace {

using Id = std::size_t;
using Scope = std::map<std::string, Id>;

Offsets eval_offsets(ElabContext& ctx, const std::array<OffsetAtom, 2>& atoms) {
  Offsets out{};
  for (Id i = 0; i < 2; ++i) {
    if (!atoms[i].coord) continue;
    const auto& c = *atoms[i].coord;
    auto it = ctx.coords.find(c.text);
    if (it == ctx.coords.end()) {
      ctx.add_error("E206", "unknown or escaped coordinate " + c.text, c.span);
      continue;
    }
    ctx.add_ref(c.span, ctx.coord_defs[it->second]);
    out[i] = it->second;
  }
  return out;
}

std::vector<Id> emit_l1_multi(ElabContext& ctx, SymBlock& blk, const Scope& vals,
                              const std::map<std::string, Id>& vdefs, Id& next_slot,
                              const L1Expr& e) {
  if (ctx.coords.contains(e.name.text) && e.kind == L1Expr::Kind::ident) {
    ctx.add_error("E206", "coordinate is not a tile: " + e.name.text, e.span);
    return {0};
  }
  if (e.kind == L1Expr::Kind::call && e.name.text == ctx.prog.name) {
    ctx.add_error("E102", "recursive kernel", e.span);
    return {0};
  }
  switch (e.kind) {
    case L1Expr::Kind::ident: {
      auto it = vals.find(e.name.text);
      if (it == vals.end()) {
        ctx.add_error("E101", "expected L2 payload or local, got " + e.name.text, e.span);
        return {0};
      }
      if (auto dit = vdefs.find(e.name.text); dit != vdefs.end()) ctx.add_ref(e.span, dit->second);
      return {it->second};
    }
    case L1Expr::Kind::coord: {
      std::optional<Id> cid;
      if (e.coord_ref) {
        auto it = ctx.coords.find(e.coord_ref->text);
        if (it == ctx.coords.end()) {
          ctx.add_error("E206", "unknown coordinate: " + e.coord_ref->text, e.coord_ref->span);
        } else {
          cid = it->second;
          ctx.add_ref(e.coord_ref->span, ctx.coord_defs[*cid]);
        }
      }
      const SymShape sh{ctx.eval_size(e.sizes[0]), ctx.eval_size(e.sizes[1])};
      blk.bindings.emplace_back(SymCoord{cid, {sh, DType::f32}});
      return {next_slot++};
    }
    case L1Expr::Kind::slice: {
      auto tit = ctx.tensors.find(e.name.text);
      if (tit == ctx.tensors.end()) {
        ctx.add_error("E101", "unknown tensor " + e.name.text, e.name.span);
        return {0};
      }
      const auto tid = tit->second;
      ctx.add_ref(e.name.span, ctx.tensor_defs[tid]);
      if (tid + 1 == ctx.prog.tensors.size())
        ctx.add_error("E305", "cannot read output " + e.name.text, e.name.span);
      const bool viewed = e.slice_kind == L1Expr::SliceKind::viewed;
      if (viewed && !std::ranges::contains(ctx.prog.view_tensors, e.name.text))
        ctx.prog.view_tensors.push_back(e.name.text);
      const SymShape sh{ctx.eval_size(e.sizes[0]), ctx.eval_size(e.sizes[1])};
      blk.bindings.emplace_back(SymSlice{tid, eval_offsets(ctx, e.offsets),
                                         {sh, ctx.prog.tensors[tid].dtype}, e.pad, {}, viewed});
      return {next_slot++};
    }
    case L1Expr::Kind::call: {
      auto pit = ctx.payloads.find(e.name.text);
      if (pit == ctx.payloads.end()) {
        ctx.add_error("E101", "expected L2 payload, got " + e.name.text, e.name.span);
        return {0};
      }
      const auto pid = pit->second;
      ctx.add_ref(e.name.span, ctx.payload_defs[pid]);
      Call call{pid, {}};
      for (const auto& a : e.args) {
        auto r = emit_l1_multi(ctx, blk, vals, vdefs, next_slot, *a);
        if (r.size() != 1) ctx.add_error("E204", "expected a single-tile expression", a->span);
        call.args.push_back(r.front());
      }
      blk.bindings.emplace_back(std::move(call));
      std::vector<Id> out;
      for (Id k = 0; k < ctx.prog.payloads[pid].result_types.size(); ++k) out.push_back(next_slot++);
      return out;
    }
    case L1Expr::Kind::error:
      return {0};
  }
  std::unreachable();
}

void infer_full_axes(ElabContext& ctx) {
  auto scan_block = [&](const SymBlock& blk) {
    for (const auto& b : blk.bindings) {
      const auto* sl = std::get_if<SymSlice>(&b);
      if (!sl) continue;
      const auto& tensor = ctx.prog.tensors[sl->tensor];
      for (Id i = 0; i < 2; ++i) {
        if (sl->offsets[i]) continue;
        const auto& ext = sl->type.shape[i];
        if (ext.param.empty() || tensor.shape[i] == "1") continue;
        if (!ctx.bound_tile_params.contains(ext.param)) {
          TileParam tp{ext.param, tensor.shape[i], Role::full_axis};
          ctx.bound_tile_params.emplace(ext.param, tp);
          ctx.prog.tile_params.push_back(std::move(tp));
        } else {
          const auto& prev = ctx.bound_tile_params.at(ext.param);
          if (prev.role != Role::full_axis || prev.axis != tensor.shape[i]) {
            const auto sp = ctx.res.symbols.defs[ctx.const_defs.at(ext.param)].span;
            ctx.add_error("E602", "conflicting axis or role for " + ext.param, sp);
          }
        }
      }
    }
  };
  auto bind_full = [&](const SymExtent& ext, const std::string& axis) {
    if (ext.param.empty() || axis == "1") return;
    if (!ctx.bound_tile_params.contains(ext.param)) {
      TileParam tp{ext.param, axis, Role::full_axis};
      ctx.bound_tile_params.emplace(ext.param, tp);
      ctx.prog.tile_params.push_back(std::move(tp));
    } else {
      const auto& prev = ctx.bound_tile_params.at(ext.param);
      if (prev.role != Role::full_axis || prev.axis != axis) {
        const auto sp = ctx.res.symbols.defs[ctx.const_defs.at(ext.param)].span;
        ctx.add_error("E602", "conflicting axis or role for " + ext.param, sp);
      }
    }
  };
  scan_block(ctx.prog.prologue);
  if (ctx.prog.reduce) scan_block(ctx.prog.reduce->step);
  scan_block(ctx.prog.body);

  // Also infer full_axis bindings from un-offset store dimensions (e.g. downsampling outputs).
  std::vector<SymTile> body_types;
  auto push_block = [&](const SymBlock& blk) {
    for (const auto& b : blk.bindings) {
      if (const auto* sl = std::get_if<SymSlice>(&b)) {
        body_types.push_back(sl->type);
      } else if (const auto* c = std::get_if<SymCoord>(&b)) {
        body_types.push_back(c->type);
      } else {
        const auto& fn = ctx.prog.payloads[std::get<Call>(b).payload];
        for (const auto& rt : fn.result_types) body_types.push_back(rt);
      }
    }
  };
  push_block(ctx.prog.prologue);
  if (ctx.prog.reduce) {
    for (const auto& init : ctx.prog.reduce->inits) body_types.push_back(init.tile);
  }
  push_block(ctx.prog.body);
  const Id out_base = ctx.prog.tensors.size() - ctx.prog.stores.size();
  for (Id si = 0; si < ctx.prog.stores.size(); ++si) {
    const auto& st = ctx.prog.stores[si];
    if (st.value >= body_types.size()) continue;
    const auto& tensor = ctx.prog.tensors[out_base + si];
    for (Id i = 0; i < 2; ++i) {
      if (!st.offsets[i]) {
        const auto& ext = body_types[st.value].shape[i];
        if (!ext.param.empty() && !ctx.bound_tile_params.contains(ext.param))
          bind_full(ext, tensor.shape[i]);
      }
    }
  }
}

}  // namespace

void elaborate_kernel(ElabContext& ctx, const KernelDecl& kd) {
  if (kd.block_coords.empty() || kd.block_coords.size() > 3)
    ctx.add_error("E207", "expected one to three map axes", kd.block_name.span);
  for (const auto& c : kd.block_coords) {
    if (ctx.tensors.contains(c.text)) ctx.add_error("E206", "coordinate shadows tensor " + c.text, c.span);
    if (ctx.scalar_params.contains(c.text))
      ctx.add_error("E603", "definition shadows scalar " + c.text, c.span);
    if (!ctx.coords.emplace(c.text, ctx.coords.size()).second)
      ctx.add_error("E000", "duplicate definition of " + c.text, c.span);
    ctx.coord_defs.push_back(ctx.add_def(c.text, SymbolKind::coord, c.span));
  }

  Scope vals;
  std::map<std::string, Id> vdefs;
  SymBlock prefix;
  Id next_slot = 0;
  auto cur_block = [&]() -> SymBlock& { return ctx.prog.reduce ? ctx.prog.body : prefix; };

  for (const auto& st : kd.assigns) {
    for (const auto& t : st.targets) {
      if (ctx.coords.contains(t.text)) ctx.add_error("E206", "coordinate cannot be rebound", t.span);
      if (ctx.tensors.contains(t.text)) ctx.add_error("E305", "cannot assign to tensor", t.span);
      if (ctx.scalar_params.contains(t.text))
        ctx.add_error("E603", "definition shadows scalar " + t.text, t.span);
    }
    if (st.reduce) {
      if (ctx.prog.reduce) {
        ctx.add_error("E102", "expected at most one reduction", st.span);
        continue;
      }
      ctx.prog.prologue = std::move(prefix);
      prefix = {};
      const auto& rn = *st.reduce;
      SymReduce r{};
      r.axis = {rn.axis.text, ctx.eval_size(rn.step)};
      ctx.bind_tile_param(rn.step, rn.axis.text, Role::reduction);
      if (rn.lower) {
        auto it = ctx.coords.find(rn.lower->coord.text);
        if (it == ctx.coords.end())
          ctx.add_error("E206", "unknown lower bound coordinate: " + rn.lower->coord.text, rn.lower->span);
        else {
          ctx.add_ref(rn.lower->coord.span, ctx.coord_defs[it->second]);
          r.lower = SymBound{it->second, SymExtent::literal(0)};
        }
      }
      if (rn.upper) {
        auto it = ctx.coords.find(rn.upper->coord.text);
        if (it == ctx.coords.end())
          ctx.add_error("E206", "unknown upper bound coordinate: " + rn.upper->coord.text, rn.upper->span);
        else {
          ctx.add_ref(rn.upper->coord.span, ctx.coord_defs[it->second]);
          r.upper = SymBound{it->second, ctx.eval_size(*rn.upper->offset)};
        }
      }
      for (const auto& in : rn.inits)
        r.inits.push_back({{{ctx.eval_size(in.shape[0]), ctx.eval_size(in.shape[1])}, in.dtype}, in.fill});
      if (rn.state_params.size() != r.inits.size())
        ctx.add_error("E204", "step_fn parameter count must equal state count plus reduction coordinate",
                      rn.span);
      if (ctx.tensors.contains(rn.coord_param.text) || ctx.coords.contains(rn.coord_param.text))
        ctx.add_error("E206", "ambiguous lambda binding", rn.coord_param.span);
      const auto rcid = ctx.coords.size();
      ctx.coords[rn.coord_param.text] = rcid;
      ctx.coord_defs.push_back(ctx.add_def(rn.coord_param.text, SymbolKind::coord, rn.coord_param.span));

      Scope step_vals = vals;
      auto step_vdefs = vdefs;
      Id step_slot = next_slot;
      for (Id k = 0; k < rn.state_params.size(); ++k) {
        const auto& sp = rn.state_params[k];
        if (ctx.scalar_params.contains(sp.text))
          ctx.add_error("E603", "reduction state shadows scalar " + sp.text, sp.span);
        if (ctx.coords.contains(sp.text) || ctx.tensors.contains(sp.text))
          ctx.add_error("E206", "ambiguous lambda binding", sp.span);
        if (!step_vals.emplace(sp.text, step_slot).second)
          ctx.add_error("E000", "duplicate definition of " + sp.text, sp.span);
        const auto tile = k < r.inits.size() ? std::optional(r.inits[k].tile) : std::nullopt;
        step_vdefs[sp.text] = ctx.add_def(sp.text, SymbolKind::local, sp.span, tile);
        ++step_slot;
      }
      if (rn.step_expr)
        r.step.results = emit_l1_multi(ctx, r.step, step_vals, step_vdefs, step_slot, *rn.step_expr);
      ctx.coords.erase(rn.coord_param.text);
      ctx.coord_defs.pop_back();
      r.associative = rn.associative;
      r.commutative = rn.commutative;
      if (rn.combine_fn) {
        auto pit = ctx.payloads.find(rn.combine_fn->text);
        if (pit == ctx.payloads.end())
          ctx.add_error("E402", "unknown combine payload " + rn.combine_fn->text, rn.combine_fn->span);
        else {
          ctx.add_ref(rn.combine_fn->span, ctx.payload_defs[pit->second]);
          r.combine = pit->second;
        }
      }
      if (st.targets.size() != r.inits.size())
        ctx.add_error("E204", "reduction target count must match init_val count", st.span);
      for (Id k = 0; k < st.targets.size(); ++k) {
        const auto& t = st.targets[k];
        if (!vals.emplace(t.text, next_slot++).second)
          ctx.add_error("E000", "duplicate definition of " + t.text, t.span);
        const auto tile = k < r.inits.size() ? std::optional(r.inits[k].tile) : std::nullopt;
        vdefs[t.text] = ctx.add_def(t.text, SymbolKind::local, t.span, tile);
      }
      ctx.prog.reduce = std::move(r);
    } else if (st.expr) {
      auto out = emit_l1_multi(ctx, cur_block(), vals, vdefs, next_slot, *st.expr);
      if (out.size() != st.targets.size()) ctx.add_error("E204", "assignment arity mismatch", st.span);
      for (Id j = 0; j < std::min(out.size(), st.targets.size()); ++j) {
        if (!vals.emplace(st.targets[j].text, out[j]).second)
          ctx.add_error("E000", "duplicate definition of " + st.targets[j].text, st.targets[j].span);
        vdefs[st.targets[j].text] = ctx.add_def(st.targets[j].text, SymbolKind::local, st.targets[j].span);
      }
    }
  }
  if (!ctx.prog.reduce && !prefix.bindings.empty()) ctx.prog.body = std::move(prefix);

  Id output = 0;
  for (const auto& st : kd.stores) {
    auto tit = ctx.tensors.find(st.tensor.text);
    if (tit == ctx.tensors.end()) {
      ctx.add_error("E305", "store requires an output tensor", st.tensor.span);
      continue;
    }
    ctx.add_ref(st.tensor.span, ctx.tensor_defs[tit->second]);
    if (ctx.prog.stores.empty()) output = tit->second;
    if (!output || tit->second != output++)
      ctx.add_error("E305", "outputs must be a tensor suffix", st.tensor.span);
    const auto pos = eval_offsets(ctx, st.offsets);
    auto r = emit_l1_multi(ctx, ctx.prog.body, vals, vdefs, next_slot, *st.value);
    if (r.size() != 1) ctx.add_error("E204", "expected a single-tile expression", st.value->span);
    ctx.prog.stores.push_back({pos, r.front(), st.batched});
  }
  if (kd.stores.empty() || output != ctx.prog.tensors.size())
    ctx.add_error("E305", "missing output store", kd.span);

  if (kd.tile_map) {
    const auto& tm = *kd.tile_map;
    if (tm.grid.size() != kd.block_coords.size())
      ctx.add_error("E207", "grid rank differs from block arity", tm.span);
    if (tm.tile_shape.size() != tm.grid.size())
      ctx.add_error("E207", "tile_shape rank differs from grid_shape", tm.span);
    if (tm.fn.text != kd.block_name.text)
      ctx.add_error("E102", "unknown block " + tm.fn.text, tm.fn.span);
    const bool batched = std::ranges::any_of(ctx.prog.stores, &Store::batched);
    if (batched && (tm.grid.size() < 2 || tm.grid[0].text != "B"))
      ctx.add_error("E207", "batch_store requires leading B map axis", tm.span);
    if (!batched && tm.grid.size() == 3)
      ctx.add_error("E207", "three map axes require batch_store", tm.span);
    for (Id i = 0; i < std::min(tm.grid.size(), tm.tile_shape.size()); ++i) {
      ctx.prog.grid.push_back({tm.grid[i].text, ctx.eval_size(tm.tile_shape[i])});
      ctx.bind_tile_param(tm.tile_shape[i], tm.grid[i].text, Role::parallel);
    }
  }

  infer_full_axes(ctx);
  for (const auto& tp : ctx.tile_params) {
    if (!ctx.bound_tile_params.contains(tp)) {
      const auto sp = ctx.res.symbols.defs[ctx.const_defs.at(tp)].span;
      ctx.add_error("E602", "TileParam not bound to a map or reduce axis: " + tp, sp);
    }
  }
  for (const auto& sc : ctx.scalar_params) {
    if (!ctx.used_scalars.contains(sc)) {
      const auto sp = ctx.res.symbols.defs[ctx.const_defs.at(sc)].span;
      ctx.add_error("E603", "unused scalar " + sc, sp);
    }
  }
}

}  // namespace tilefusion::pce::detail
