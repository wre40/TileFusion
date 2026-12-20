module;
#include <cstdint>
module tileir.graph.fusion_internal;

import std;

namespace tileir::fusion_detail {
namespace {

// Abstract scalar evaluator over pure ElemOp DAGs to prove whether a given pad value
// maps to the consumer reduction's algebraic identity on OOB tail lanes (zero pattern matching!).
std::optional<float> eval_expr_with_pad(const KernelIR& ir, ValId v, RegionId body_reg,
                                        float load_pad, int depth = 0) noexcept {
  if (depth > 16 || v == kInvalidVal || v >= ir.values.size()) return std::nullopt;
  const OpId def = ir.values[v].def_op;
  if (def == kInvalidOp) return std::nullopt;
  const Op& op = ir.ops[def];
  if (op.is<ConstF32Op>()) {
    const auto& c = op.as<ConstF32Op>();
    return (c.scalar_idx < 0) ? std::optional<float>(c.value) : std::nullopt;
  }
  if (op.parent_region != body_reg) return std::nullopt;  // row-invariant unknown scalar
  if (op.is<LoadOp>()) return load_pad;
  if (!op.is<ElemOpNode>()) return std::nullopt;

  const auto& e = op.as<ElemOpNode>();
  // Special sound abstract rules for unknown-shift exponentials: exp(-inf - u) == 0.0f for any finite u.
  if ((e.op == ElemOp::Exp || e.op == ElemOp::Exp2) && e.inputs.size() == 1) {
    const OpId id_arg = ir.values[e.inputs[0]].def_op;
    if (id_arg != kInvalidOp && ir.ops[id_arg].is<ElemOpNode>() &&
        ir.ops[id_arg].as<ElemOpNode>().op == ElemOp::Sub &&
        ir.ops[id_arg].as<ElemOpNode>().inputs.size() == 2) {
      if (auto lhs = eval_expr_with_pad(ir, ir.ops[id_arg].as<ElemOpNode>().inputs[0], body_reg, load_pad, depth + 1)) {
        if (*lhs <= -1e29f) return 0.0f;
      }
    }
  }

  SmallVec<float, 3> args;
  for (ValId iv : e.inputs) {
    auto r = eval_expr_with_pad(ir, iv, body_reg, load_pad, depth + 1);
    if (!r) return std::nullopt;
    args.push_back(*r);
  }
  switch (e.op) {
    case ElemOp::Add: return args.size() == 2 ? std::optional<float>(args[0] + args[1]) : std::nullopt;
    case ElemOp::Sub: return args.size() == 2 ? std::optional<float>(args[0] - args[1]) : std::nullopt;
    case ElemOp::Mul: return args.size() == 2 ? std::optional<float>(args[0] * args[1]) : std::nullopt;
    case ElemOp::Neg: return args.size() == 1 ? std::optional<float>(-args[0]) : std::nullopt;
    case ElemOp::Abs: return args.size() == 1 ? std::optional<float>(std::fabs(args[0])) : std::nullopt;
    case ElemOp::Sqrt: return (args.size() == 1 && args[0] >= 0.0f) ? std::optional<float>(std::sqrt(args[0])) : std::nullopt;
    case ElemOp::Exp: return args.size() == 1 ? std::optional<float>(std::exp(args[0])) : std::nullopt;
    case ElemOp::Exp2: return args.size() == 1 ? std::optional<float>(std::exp2(args[0])) : std::nullopt;
    case ElemOp::Tanh: return args.size() == 1 ? std::optional<float>(std::tanh(args[0])) : std::nullopt;
    case ElemOp::Max: return args.size() == 2 ? std::optional<float>(std::max(args[0], args[1])) : std::nullopt;
    case ElemOp::Min: return args.size() == 2 ? std::optional<float>(std::min(args[0], args[1])) : std::nullopt;
    default: return std::nullopt;
  }
}

std::optional<float> find_neutral_load_pad(const KernelIR& ir, ValId expr_root,
                                           RegionId body_reg, ReduceOp rop) noexcept {
  const float id_val = (rop == ReduceOp::Sum) ? 0.0f : -1e30f;
  for (float cand : {0.0f, -1e30f}) {
    if (auto v = eval_expr_with_pad(ir, expr_root, body_reg, cand)) {
      if ((rop == ReduceOp::Sum && *v == id_val) ||
          (rop == ReduceOp::Max && *v <= -1e29f)) {
        return cand;
      }
    }
  }
  return std::nullopt;
}

}  // namespace

bool consumer_reads_other_p_output_only_row_bcast(const Graph& g, const GraphNode& p,
                                                  const GraphNode& c, TensorId fused_root) {
  if (p.outputs.size() <= 1) return false;
  PointwiseInfo pi = analyze_pointwise_kernel(c);
  if (!pi.valid) return false;
  auto c_info = map_node_params(c);
  bool saw_other = false;
  for (TensorId pout : p.outputs) {
    const TensorId pr = resolve_alias_root(g, pout);
    if (pr == fused_root) continue;
    for (size_t ci = 0; ci < c.inputs.size(); ++ci) {
      if (resolve_alias_root(g, c.inputs[ci]) != pr) continue;
      if (pi.param_bcast[c_info.in_params[ci]] != BcastKind::BroadcastRowDim) return false;
      saw_other = true;
    }
  }
  return saw_other;
}

// Generic row-reduce merger: combines two Map{R} kernels sharing row count R where C reads P's
// row output at offset idx(0) (even inside a ForOp body).
bool try_merge_row_reduces(Graph& g, GraphNode& p, const GraphNode& c,
                           uint32_t consumed_c_param, size_t p_out_slot, bool keep_p_out) {
  auto p_info = map_node_params(p);
  const uint32_t p_out_param = p_info.out_params[p_out_slot];
  if (param_has_load_or_atomic(p.ir, p_out_param)) return false;
  auto stores = find_stores_to_param(p.ir, p_out_param);
  if (stores.size() != 1) return false;
  const OpSite site = stores[0];
  const StoreOp pst = p.ir.ops[site.oid].as<StoreOp>();

  const OpId p_map_oid = get_single_top_map(p.ir);
  const OpId c_map_oid = get_single_top_map(c.ir);
  if (p_map_oid == kInvalidOp || c_map_oid == kInvalidOp) return false;
  const MapOp& pm = p.ir.ops[p_map_oid].as<MapOp>();
  const MapOp& cm = c.ir.ops[c_map_oid].as<MapOp>();
  if (site.region != pm.body || pm.grid.size() != 1 || cm.grid.size() != 1) return false;
  if (!grids_match(p, pm, c, cm)) return false;

  Strides equiv_strides;
  if (!scalar_store_is_grid_identity(p.ir, pm, pst, equiv_strides) || equiv_strides != Strides{1}) {
    return false;
  }

  bool ok = true;
  auto check_loads = [&](auto& self, RegionId rid) -> void {
    for (OpId oid : c.ir.regions[rid].ops) {
      const Op& op = c.ir.ops[oid];
      if (op.erased) continue;
      if (op.is<LoadOp>()) {
        const auto& ld = op.as<LoadOp>();
        if (ld.param_idx == consumed_c_param) {
          if (ld.mask_val != kInvalidVal || !ld.tile_shape.empty()) { ok = false; return; }
          const bool row_id = (ld.offset_val == kInvalidVal && ld.strides == Strides{1}) ||
                              is_1d_grid_identity_offset(c.ir, cm, ld.offset_val);
          if (!row_id) { ok = false; return; }
        }
      } else if (op.is<AtomicRmwOp>() || op.is<AllocOp>() || op.is<BarrierOp>() ||
                 op.is<MapOp>() || op.is<DotOpNode>()) {
        ok = false;
        return;
      } else if (op.is<ForOp>()) {
        self(self, op.as<ForOp>().body);
        if (!ok) return;
      }
    }
  };
  check_loads(check_loads, cm.body);
  if (!ok) return false;
  for (const auto& bp : c.ir.params) {
    if (bp.space != MemSpace::Global) return false;
  }

  const ValId p_stored_val = pst.value;
  const RegionId pm_body = pm.body, cm_body = cm.body;
  std::vector<uint32_t> c_to_p =
      merge_consumer_into_producer(p, c, g, consumed_c_param, p_out_slot, keep_p_out);
  std::vector<ValId> val_map(c.ir.values.size(), kInvalidVal);
  std::vector<OpId> cloned_ops;
  clone_region_ops(p.ir, c.ir, p, c, g, cm_body, pm_body,
                   c_to_p, consumed_c_param, p_stored_val, val_map, cloned_ops);

  if (!keep_p_out) p.ir.ops[site.oid].erased = true;
  std::vector<OpId> new_ops;
  new_ops.reserve(p.ir.regions[pm_body].ops.size() + cloned_ops.size());
  for (OpId oid : p.ir.regions[pm_body].ops) {
    if (oid == site.oid) {
      if (keep_p_out) new_ops.push_back(oid);
      new_ops.insert(new_ops.end(), cloned_ops.begin(), cloned_ops.end());
    } else {
      new_ops.push_back(oid);
    }
  }
  p.ir.regions[pm_body].ops = std::move(new_ops);
  (void)try_merge_online_max_sum_in_kernel(p.ir);
  return true;
}

// Generic same-domain row-map loop merger:
//   P: map [R] { <stats>; for [0..D step BT] { store p_out[row, k] <- expr(x[row, k], stats) } }
//   C: map [R] { ... for [0..D step BT] { ... load p_out[row, k] ... } ... }
// Eliminates intermediate [R, D] buffer; for non-exact tails, uses abstract scalar evaluation to
// pick a sound neutral pad value for every consumer reduction (zero pattern matching).
bool try_merge_same_row_map_kernels(Graph& g, GraphNode& p, const GraphNode& c,
                                    uint32_t consumed_c_param, size_t p_out_slot, bool keep_p_out) {
  if (keep_p_out) return false;
  auto p_info = map_node_params(p);
  const uint32_t p_out_param = p_info.out_params[p_out_slot];
  if (param_has_load_or_atomic(p.ir, p_out_param)) return false;

  const OpId p_map_oid = get_single_top_map(p.ir);
  const OpId c_map_oid = get_single_top_map(c.ir);
  if (p_map_oid == kInvalidOp || c_map_oid == kInvalidOp) return false;
  const MapOp& pm = p.ir.ops[p_map_oid].as<MapOp>();
  const MapOp& cm = c.ir.ops[c_map_oid].as<MapOp>();
  if (pm.grid.size() != 1 || cm.grid.size() != 1 || !grids_match(p, pm, c, cm)) return false;
  for (const auto& bp : p.ir.params) if (bp.space != MemSpace::Global) return false;
  for (const auto& bp : c.ir.params) if (bp.space != MemSpace::Global) return false;

  auto stores = find_stores_to_param(p.ir, p_out_param);
  if (stores.size() != 1) return false;
  const OpSite p_st_site = stores[0];
  OpId p_writer_foid = kInvalidOp;
  for (OpId oid : p.ir.regions[pm.body].ops) {
    if (!p.ir.ops[oid].erased && p.ir.ops[oid].is<ForOp>() && p.ir.ops[oid].as<ForOp>().body == p_st_site.region) {
      p_writer_foid = oid;
      break;
    }
  }
  if (p_writer_foid == kInvalidOp) return false;
  const ForOp p_wf = p.ir.ops[p_writer_foid].as<ForOp>();
  if (!p_wf.outputs.empty() || !p_wf.iter_args.empty() || p_wf.ub_val != kInvalidVal) return false;
  const StoreOp p_st = p.ir.ops[p_st_site.oid].as<StoreOp>();
  if (p_st.tile_shape.size() != 2 || p_st.tile_shape[0] != 1 ||
      p_st.offset_val != kInvalidVal || p_st.mask_val != kInvalidVal) {
    return false;
  }

  for (OpId boid : p.ir.regions[p_wf.body].ops) {
    const Op& op = p.ir.ops[boid];
    if (op.erased || boid == p_st_site.oid) continue;
    if (op.is<IndexOp>()) {
      if (op.as<IndexOp>().dim_idx != 1 || op.as<IndexOp>().scale != 1) return false;
    } else if (op.is<LoadOp>()) {
      const auto& ld = op.as<LoadOp>();
      if (ld.tile_shape != p_st.tile_shape || ld.strides != p_st.strides ||
          ld.offset_val != kInvalidVal || ld.mask_val != kInvalidVal ||
          !same_coord_origin(p.ir, ld.coord_r, p_st.coord_r) ||
          !same_coord_origin(p.ir, ld.coord_c, p_st.coord_c)) return false;
    } else if (!(op.is<ConstF32Op>() || op.is<ConstI32Op>() || op.is<ElemOpNode>() ||
                 op.is<IntElemOpNode>() || op.is<CastOpNode>() || op.is<YieldOp>())) {
      return false;
    }
  }

  std::vector<OpSite> c_loads = find_loads_from_param(c.ir, consumed_c_param);
  if (c_loads.empty()) return false;
  const bool has_oob_tail = (p_st.static_bound_r >= 0 || p_st.static_bound_c >= 0);
  std::optional<float> forced_pad;
  for (const OpSite& ls : c_loads) {
    const LoadOp& ld = c.ir.ops[ls.oid].as<LoadOp>();
    if (ld.tile_shape != p_st.tile_shape || ld.strides != p_st.strides ||
        ld.offset_val != kInvalidVal || ld.mask_val != kInvalidVal) return false;
    OpId host_foid = kInvalidOp;
    for (OpId oid : c.ir.regions[cm.body].ops) {
      if (!c.ir.ops[oid].erased && c.ir.ops[oid].is<ForOp>() && c.ir.ops[oid].as<ForOp>().body == ls.region) {
        host_foid = oid;
        break;
      }
    }
    if (host_foid == kInvalidOp) return false;
    const ForOp& cf = c.ir.ops[host_foid].as<ForOp>();
    if (cf.lb != p_wf.lb || cf.ub != p_wf.ub || cf.step != p_wf.step || cf.ub_val != kInvalidVal) return false;
    if (ld.coord_r == kInvalidVal || ld.coord_c == kInvalidVal) return false;
    const OpId dr = c.ir.values[ld.coord_r].def_op, dc = c.ir.values[ld.coord_c].def_op;
    if (dr == kInvalidOp || dc == kInvalidOp || !c.ir.ops[dr].is<IndexOp>() ||
        !c.ir.ops[dc].is<IndexOp>() || c.ir.ops[dr].as<IndexOp>().dim_idx != 0 ||
        c.ir.ops[dc].as<IndexOp>().dim_idx != 1) return false;

    if (has_oob_tail) {
      for (OpId boid : c.ir.regions[ls.region].ops) {
        if (c.ir.ops[boid].erased || !c.ir.ops[boid].is<ReduceOpNode>()) continue;
        auto np = find_neutral_load_pad(p.ir, p_st.value, p_wf.body, c.ir.ops[boid].as<ReduceOpNode>().op);
        if (!np) return false;
        if (forced_pad && *forced_pad != *np) return false;
        forced_pad = np;
      }
    }
  }

  OpId last_p_op = kInvalidOp;
  for (OpId oid : p.ir.regions[pm.body].ops) if (!p.ir.ops[oid].erased) last_p_op = oid;
  if (last_p_op != p_writer_foid) return false;

  const std::vector<OpId> p_writer_ops = p.ir.regions[p_wf.body].ops;
  const ValId p_writer_val = p_st.value, p_row_coord = p_st.coord_r;
  const RegionId pm_body = pm.body, cm_body = cm.body;
  std::vector<uint32_t> c_to_p =
      merge_consumer_into_producer(p, c, g, consumed_c_param, p_out_slot, false);

  std::vector<ValId> val_map(c.ir.values.size(), kInvalidVal);
  std::vector<OpId> cloned_ops;
  auto clone_with_recompute = [&](auto& self, RegionId src_reg, RegionId dst_reg,
                                  std::vector<OpId>& out_list) -> void {
    ValId cached_recomp = kInvalidVal, cur_k = kInvalidVal;
    for (OpId coid : c.ir.regions[src_reg].ops) {
      if (c.ir.ops[coid].erased) continue;
      if (c.ir.ops[coid].is<IndexOp>() && c.ir.ops[coid].as<IndexOp>().dim_idx == 1) {
        IndexOp ni = c.ir.ops[coid].as<IndexOp>();
        const ValId old_o = ni.output;
        const OpId noid = static_cast<OpId>(p.ir.ops.size());
        cur_k = p.ir.create_value(c.ir.values[old_o].type, noid, dst_reg);
        ni.output = cur_k;
        p.ir.ops.push_back(Op{noid, dst_reg, false, std::move(ni)});
        val_map[old_o] = cur_k;
        out_list.push_back(noid);
        continue;
      }
      if (c.ir.ops[coid].is<LoadOp>() && c.ir.ops[coid].as<LoadOp>().param_idx == consumed_c_param) {
        if (cached_recomp == kInvalidVal) {
          std::unordered_map<ValId, ValId> pmap;
          auto map_pv = [&](ValId v) { auto it = pmap.find(v); return it != pmap.end() ? it->second : v; };
          for (OpId pboid : p_writer_ops) {
            if (p.ir.ops[pboid].erased || pboid == p_st_site.oid || p.ir.ops[pboid].is<YieldOp>()) continue;
            if (p.ir.ops[pboid].is<IndexOp>()) { pmap[p.ir.ops[pboid].as<IndexOp>().output] = cur_k; continue; }
            Op cloned = p.ir.ops[pboid];
            ValId pad_cv = kInvalidVal;
            if (cloned.is<LoadOp>() && forced_pad && cloned.as<LoadOp>().pad_val == kInvalidVal) {
              const OpId pcid = static_cast<OpId>(p.ir.ops.size());
              pad_cv = p.ir.create_value(TileType{{1}, DType::F32, DType::F32}, pcid, dst_reg);
              p.ir.ops.push_back(Op{pcid, dst_reg, false, ConstF32Op{*forced_pad, -1, {}, pad_cv}});
              out_list.push_back(pcid);
            }
            const OpId noid = static_cast<OpId>(p.ir.ops.size());
            cloned.id = noid;
            cloned.parent_region = dst_reg;
            if (cloned.is<LoadOp>()) {
              auto& q = cloned.as<LoadOp>();
              q.coord_r = p_row_coord; q.coord_c = cur_k;
              if (pad_cv != kInvalidVal) q.pad_val = pad_cv;
              const ValId nv = p.ir.create_value(p.ir.values[q.output].type, noid, dst_reg);
              pmap[q.output] = nv; q.output = nv;
            } else if (cloned.is<ConstF32Op>() || cloned.is<ConstI32Op>()) {
              auto& q = cloned.is<ConstF32Op>() ? cloned.as<ConstF32Op>().output : cloned.as<ConstI32Op>().output;
              const ValId nv = p.ir.create_value(p.ir.values[q].type, noid, dst_reg);
              pmap[q] = nv; q = nv;
            } else if (cloned.is<ElemOpNode>() || cloned.is<IntElemOpNode>()) {
              auto& ins = cloned.is<ElemOpNode>() ? cloned.as<ElemOpNode>().inputs : cloned.as<IntElemOpNode>().inputs;
              ValId& out_r = cloned.is<ElemOpNode>() ? cloned.as<ElemOpNode>().output : cloned.as<IntElemOpNode>().output;
              for (ValId& iv : ins) iv = map_pv(iv);
              const ValId nv = p.ir.create_value(p.ir.values[out_r].type, noid, dst_reg);
              pmap[out_r] = nv; out_r = nv;
            } else if (cloned.is<CastOpNode>()) {
              auto& q = cloned.as<CastOpNode>();
              q.input = map_pv(q.input);
              const ValId nv = p.ir.create_value(p.ir.values[q.output].type, noid, dst_reg);
              pmap[q.output] = nv; q.output = nv;
            }
            p.ir.ops.push_back(std::move(cloned));
            out_list.push_back(noid);
          }
          cached_recomp = map_pv(p_writer_val);
        }
        val_map[c.ir.ops[coid].as<LoadOp>().output] = cached_recomp;
        continue;
      }
      if (c.ir.ops[coid].is<ForOp>()) {
        const ForOp& cf = c.ir.ops[coid].as<ForOp>();
        ForOp nf;
        nf.lb = cf.lb; nf.ub = cf.ub; nf.step = cf.step;
        nf.ub_val = (cf.ub_val == kInvalidVal) ? kInvalidVal : val_map[cf.ub_val];
        for (ValId v : cf.init_args) nf.init_args.push_back(val_map[v]);
        const RegionId nbody = p.ir.create_region(dst_reg);
        nf.body = nbody;
        const OpId noid = static_cast<OpId>(p.ir.ops.size());
        for (ValId iv : cf.iter_args) { ValId niv = p.ir.create_value(c.ir.values[iv].type, noid, nbody); nf.iter_args.push_back(niv); val_map[iv] = niv; }
        for (ValId ov : cf.outputs) { ValId nov = p.ir.create_value(c.ir.values[ov].type, noid, dst_reg); nf.outputs.push_back(nov); val_map[ov] = nov; }
        p.ir.ops.push_back(Op{noid, dst_reg, false, std::move(nf)});
        std::vector<OpId> b_list;
        self(self, cf.body, nbody, b_list);
        p.ir.regions[nbody].ops = std::move(b_list);
        out_list.push_back(noid);
        continue;
      }
      // Clone single non-ForOp via shared helper semantics.
      Op cop = c.ir.ops[coid];
      auto mv = [&](ValId v) { return (v == kInvalidVal) ? kInvalidVal : val_map[v]; };
      auto ms = [&](int32_t s) { return (s < 0) ? -1 : merge_uniform(p, g, c.uniform_ids[static_cast<size_t>(s)]); };
      const OpId noid = static_cast<OpId>(p.ir.ops.size());
      cop.id = noid; cop.parent_region = dst_reg;
      std::visit([&](auto& q) {
        using T = std::decay_t<decltype(q)>;
        if constexpr (std::is_same_v<T, LoadOp>) {
          q.param_idx = c_to_p[q.param_idx];
          q.offset_val = mv(q.offset_val); q.coord_r = mv(q.coord_r); q.coord_c = mv(q.coord_c);
          q.bound_r = mv(q.bound_r); q.bound_c = mv(q.bound_c); q.mask_val = mv(q.mask_val); q.pad_val = mv(q.pad_val);
          ValId nv = p.ir.create_value(c.ir.values[q.output].type, noid, dst_reg); val_map[q.output] = nv; q.output = nv;
        } else if constexpr (std::is_same_v<T, StoreOp>) {
          q.param_idx = c_to_p[q.param_idx]; q.value = mv(q.value); q.offset_val = mv(q.offset_val);
          q.coord_r = mv(q.coord_r); q.coord_c = mv(q.coord_c); q.bound_r = mv(q.bound_r); q.bound_c = mv(q.bound_c); q.mask_val = mv(q.mask_val);
        } else if constexpr (std::is_same_v<T, ConstF32Op> || std::is_same_v<T, ConstI32Op>) {
          q.scalar_idx = ms(q.scalar_idx);
          ValId nv = p.ir.create_value(c.ir.values[q.output].type, noid, dst_reg); val_map[q.output] = nv; q.output = nv;
        } else if constexpr (std::is_same_v<T, IndexOp>) {
          ValId nv = p.ir.create_value(c.ir.values[q.output].type, noid, dst_reg); val_map[q.output] = nv; q.output = nv;
        } else if constexpr (std::is_same_v<T, ElemOpNode> || std::is_same_v<T, IntElemOpNode>) {
          for (ValId& iv : q.inputs) iv = mv(iv);
          ValId nv = p.ir.create_value(c.ir.values[q.output].type, noid, dst_reg); val_map[q.output] = nv; q.output = nv;
        } else if constexpr (std::is_same_v<T, CastOpNode> || std::is_same_v<T, ReduceOpNode>) {
          q.input = mv(q.input);
          ValId nv = p.ir.create_value(c.ir.values[q.output].type, noid, dst_reg); val_map[q.output] = nv; q.output = nv;
        } else if constexpr (std::is_same_v<T, YieldOp>) {
          for (ValId& iv : q.values) iv = mv(iv);
        }
      }, cop.payload);
      p.ir.ops.push_back(std::move(cop));
      out_list.push_back(noid);
    }
  };
  clone_with_recompute(clone_with_recompute, cm_body, pm_body, cloned_ops);

  for (OpId pboid : p_writer_ops) p.ir.ops[pboid].erased = true;
  p.ir.ops[p_writer_foid].erased = true;
  std::vector<OpId> new_pm_ops;
  new_pm_ops.reserve(p.ir.regions[pm_body].ops.size() + cloned_ops.size());
  for (OpId oid : p.ir.regions[pm_body].ops) {
    if (oid == p_writer_foid) new_pm_ops.insert(new_pm_ops.end(), cloned_ops.begin(), cloned_ops.end());
    else new_pm_ops.push_back(oid);
  }
  p.ir.regions[pm_body].ops = std::move(new_pm_ops);
  (void)try_merge_online_max_sum_in_kernel(p.ir);
  return true;
}

}  // namespace tileir::fusion_detail
