module;
#include <cstdint>
module tileir.graph.fusion_internal;

import std;

namespace tileir::fusion_detail {

GlobalParamInfo map_node_params(const GraphNode& nd) {
  GlobalParamInfo info;
  std::vector<uint32_t> globals;
  for (uint32_t i = 0; i < nd.ir.params.size(); ++i) {
    if (nd.ir.params[i].space == MemSpace::Global) globals.push_back(i);
    else info.local_params.push_back(i);
  }
  size_t off = 0;
  for (size_t i = 0; i < nd.inputs.size() && off < globals.size(); ++i) {
    info.in_params.push_back(globals[off++]);
  }
  for (size_t i = 0; i < nd.outputs.size() && off < globals.size(); ++i) {
    info.out_params.push_back(globals[off++]);
  }
  for (size_t i = 0; i < nd.mutates.size() && off < globals.size(); ++i) {
    info.mut_params.push_back(globals[off++]);
  }
  return info;
}

void remap_param_indices(KernelIR& ir, const std::vector<uint32_t>& old_to_new) {
  for (Op& op : ir.ops) {
    if (op.erased) continue;
    if (op.is<LoadOp>()) {
      op.as<LoadOp>().param_idx = old_to_new[op.as<LoadOp>().param_idx];
    } else if (op.is<StoreOp>()) {
      op.as<StoreOp>().param_idx = old_to_new[op.as<StoreOp>().param_idx];
    } else if (op.is<AtomicRmwOp>()) {
      op.as<AtomicRmwOp>().param_idx = old_to_new[op.as<AtomicRmwOp>().param_idx];
    } else if (op.is<AllocOp>()) {
      op.as<AllocOp>().param_idx = old_to_new[op.as<AllocOp>().param_idx];
    }
  }
}

int32_t merge_uniform(GraphNode& dst, const Graph& g, int32_t global_uid) {
  if (global_uid < 0) return -1;
  for (size_t i = 0; i < dst.uniform_ids.size(); ++i) {
    if (dst.uniform_ids[i] == global_uid) return static_cast<int32_t>(i);
  }
  int32_t local_idx = static_cast<int32_t>(dst.ir.scalar_names.size());
  dst.ir.scalar_names.push_back(g.uniform_names[static_cast<size_t>(global_uid)]);
  dst.uniform_ids.push_back(global_uid);
  return local_idx;
}

OpId get_single_top_map(const KernelIR& ir) {
  OpId found = kInvalidOp;
  for (OpId oid : ir.regions[ir.root_region].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    if (!op.is<MapOp>() || found != kInvalidOp) return kInvalidOp;
    found = oid;
  }
  return found;
}

bool grids_match(const GraphNode& p, const MapOp& pm,
                 const GraphNode& c, const MapOp& cm) {
  if (pm.grid.size() != cm.grid.size()) return false;
  for (size_t i = 0; i < pm.grid.size(); ++i) {
    if (pm.grid[i].max_val != cm.grid[i].max_val) return false;
    int32_t pg = (pm.grid[i].sym_id >= 0) ? p.uniform_ids[static_cast<size_t>(pm.grid[i].sym_id)] : -1;
    int32_t cg = (cm.grid[i].sym_id >= 0) ? c.uniform_ids[static_cast<size_t>(cm.grid[i].sym_id)] : -1;
    if (pg != cg) return false;
  }
  return true;
}

bool param_has_load_or_atomic(const KernelIR& ir, uint32_t pidx) {
  for (const Op& op : ir.ops) {
    if (op.erased) continue;
    if (op.is<LoadOp>() && op.as<LoadOp>().param_idx == pidx) return true;
    if (op.is<AtomicRmwOp>() && op.as<AtomicRmwOp>().param_idx == pidx) return true;
  }
  return false;
}

bool is_pure_storage_cast(const GraphNode& nd) {
  if (nd.inputs.size() != 1 || nd.outputs.size() != 1 || !nd.mutates.empty()) return false;
  const KernelIR& ir = nd.ir;
  if (ir.params.size() != 2 || ir.params[0].space != MemSpace::Global ||
      ir.params[1].space != MemSpace::Global) {
    return false;
  }
  if (ir.params[0].dtype != DType::F32 || ir.params[1].dtype != DType::F32) return false;
  if (ir.params[0].storage_dtype == ir.params[1].storage_dtype) return false;
  OpId map_oid = get_single_top_map(ir);
  if (map_oid == kInvalidOp) return false;
  RegionId body = ir.ops[map_oid].as<MapOp>().body;

  OpId load_oid = kInvalidOp, store_oid = kInvalidOp;
  for (OpId oid : ir.regions[body].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    if (op.is<LoadOp>() && load_oid == kInvalidOp) load_oid = oid;
    else if (op.is<StoreOp>() && store_oid == kInvalidOp) store_oid = oid;
    else return false;
  }
  if (load_oid == kInvalidOp || store_oid == kInvalidOp) return false;
  const auto& ld = ir.ops[load_oid].as<LoadOp>();
  const auto& st = ir.ops[store_oid].as<StoreOp>();
  if (ld.param_idx != 0 || st.param_idx != 1) return false;
  if (ld.offset_val != kInvalidVal || ld.coord_r != kInvalidVal || ld.mask_val != kInvalidVal ||
      !ld.tile_shape.empty()) {
    return false;
  }
  if (st.offset_val != kInvalidVal || st.coord_r != kInvalidVal || st.mask_val != kInvalidVal ||
      !st.tile_shape.empty() || st.value != ld.output || st.strides != ld.strides) {
    return false;
  }
  return true;
}

BcastKind classify_load_bcast(const Strides& ld_st, const Strides& st_st) {
  if (ld_st == st_st) return BcastKind::SameShape;
  bool all_zero = true;
  for (int32_t s : ld_st) {
    if (s != 0) all_zero = false;
  }
  if (all_zero) return BcastKind::BroadcastScalar;

  if (ld_st.size() == st_st.size() && st_st.size() >= 2 && st_st.back() == 1) {
    bool last_only = (ld_st.back() == 1);
    for (size_t i = 0; i + 1 < ld_st.size(); ++i) {
      if (ld_st[i] != 0) last_only = false;
    }
    if (last_only) return BcastKind::BroadcastLastDim;

    if (ld_st.size() == 2 && ld_st[0] == 1 && ld_st[1] == 0) {
      return BcastKind::BroadcastRowDim;
    }
  }
  return BcastKind::Invalid;
}

PointwiseInfo analyze_pointwise_kernel(const GraphNode& nd) {
  PointwiseInfo pi;
  if (nd.outputs.size() != 1 || !nd.mutates.empty()) return pi;
  const KernelIR& ir = nd.ir;
  for (const auto& bp : ir.params) {
    if (bp.space != MemSpace::Global) return pi;
  }
  OpId map_oid = get_single_top_map(ir);
  if (map_oid == kInvalidOp) return pi;
  const RegionId body = ir.ops[map_oid].as<MapOp>().body;
  const uint32_t out_param = static_cast<uint32_t>(nd.inputs.size());

  OpId store_oid = kInvalidOp;
  for (OpId oid : ir.regions[body].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    if (op.is<StoreOp>()) {
      if (store_oid != kInvalidOp) return pi;
      store_oid = oid;
    } else if (!(op.is<LoadOp>() || op.is<ConstF32Op>() || op.is<ConstI32Op>() ||
                 op.is<ElemOpNode>() || op.is<IntElemOpNode>() || op.is<CastOpNode>())) {
      return pi;
    }
  }
  if (store_oid == kInvalidOp) return pi;
  const auto& st = ir.ops[store_oid].as<StoreOp>();
  if (st.param_idx != out_param || st.offset_val != kInvalidVal || st.coord_r != kInvalidVal ||
      st.mask_val != kInvalidVal || !st.tile_shape.empty()) {
    return pi;
  }

  pi.param_bcast.assign(ir.params.size(), BcastKind::Invalid);
  for (OpId oid : ir.regions[body].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased || !op.is<LoadOp>()) continue;
    const auto& ld = op.as<LoadOp>();
    if (ld.offset_val != kInvalidVal || ld.coord_r != kInvalidVal || ld.mask_val != kInvalidVal ||
        !ld.tile_shape.empty()) {
      return pi;
    }
    BcastKind bk = classify_load_bcast(ld.strides, st.strides);
    if (bk == BcastKind::Invalid) return pi;
    if (pi.param_bcast[ld.param_idx] != BcastKind::Invalid &&
        pi.param_bcast[ld.param_idx] != bk) {
      return pi;
    }
    pi.param_bcast[ld.param_idx] = bk;
  }
  pi.valid = true;
  pi.map_oid = map_oid;
  pi.store_oid = store_oid;
  return pi;
}

std::vector<OpSite> find_stores_to_param(const KernelIR& ir, uint32_t out_param) {
  std::vector<OpSite> out;
  for (RegionId rid = 0; rid < ir.regions.size(); ++rid) {
    for (OpId oid : ir.regions[rid].ops) {
      const Op& op = ir.ops[oid];
      if (!op.erased && op.is<StoreOp>() && op.as<StoreOp>().param_idx == out_param) {
        out.push_back({oid, rid});
      }
    }
  }
  return out;
}

std::vector<OpSite> find_loads_from_param(const KernelIR& ir, uint32_t in_param) {
  std::vector<OpSite> out;
  for (RegionId rid = 0; rid < ir.regions.size(); ++rid) {
    for (OpId oid : ir.regions[rid].ops) {
      const Op& op = ir.ops[oid];
      if (!op.erased && op.is<LoadOp>() && op.as<LoadOp>().param_idx == in_param) {
        out.push_back({oid, rid});
      }
    }
  }
  return out;
}

Shape broadcast_tile_shape(const Shape& a, const Shape& b) {
  if (a.size() == 2 && b.size() == 2) {
    return Shape{std::max(a[0], b[0]), std::max(a[1], b[1])};
  }
  if (a.size() == 2) return a;
  if (b.size() == 2) return b;
  return Shape{1};
}

bool creates_cycle_on_merge(const Graph& g, const std::vector<uint8_t>& alive,
                            NodeId prod_id, NodeId cons_id) {
  std::vector<std::vector<NodeId>> adj(g.nodes.size());
  std::vector<NodeId> tensor_prod(g.tensors.size(), kNone);
  for (NodeId nid = 0; nid < g.nodes.size(); ++nid) {
    if (!alive[nid]) continue;
    for (TensorId tid : g.nodes[nid].outputs) {
      tensor_prod[resolve_alias_root(g, tid)] = nid;
    }
  }
  for (NodeId nid = 0; nid < g.nodes.size(); ++nid) {
    if (!alive[nid]) continue;
    for (TensorId tid : g.nodes[nid].inputs) {
      NodeId p = tensor_prod[resolve_alias_root(g, tid)];
      if (p != kNone && p != nid) {
        if (p == prod_id && nid == cons_id) continue;
        adj[p].push_back(nid);
      }
    }
    for (TensorId tid : g.nodes[nid].mutates) {
      NodeId p = tensor_prod[resolve_alias_root(g, tid)];
      if (p != kNone && p != nid) {
        if (p == prod_id && nid == cons_id) continue;
        adj[p].push_back(nid);
      }
    }
  }
  std::vector<uint8_t> vis(g.nodes.size(), 0);
  std::vector<NodeId> stk{prod_id};
  vis[prod_id] = 1;
  while (!stk.empty()) {
    NodeId u = stk.back();
    stk.pop_back();
    for (NodeId v : adj[u]) {
      if (v == cons_id) return true;
      if (!vis[v]) {
        vis[v] = 1;
        stk.push_back(v);
      }
    }
  }
  return false;
}

bool consumer_reads_other_p_output(const Graph& g, const GraphNode& p, const GraphNode& c,
                                   TensorId fused_root) {
  for (TensorId pout : p.outputs) {
    TensorId pr = resolve_alias_root(g, pout);
    if (pr == fused_root) continue;
    for (TensorId cin : c.inputs) {
      if (resolve_alias_root(g, cin) == pr) return true;
    }
  }
  return false;
}

bool is_1d_grid_identity_offset(const KernelIR& ir, const MapOp& m, ValId off_val) {
  if (m.grid.size() != 1 || off_val == kInvalidVal) return false;
  OpId def = ir.values[off_val].def_op;
  if (def == kInvalidOp) return false;
  const Op& op = ir.ops[def];
  if (op.is<IndexOp>() && op.as<IndexOp>().dim_idx == 0) return true;
  if (!m.grid[0].is_symbolic() && m.grid[0].max_val == 1 && op.is<ConstI32Op>()) {
    const auto& c = op.as<ConstI32Op>();
    if (c.scalar_idx < 0 && c.value == 0) return true;
  }
  return false;
}

bool scalar_store_is_grid_identity(const KernelIR& ir, const MapOp& pm,
                                   const StoreOp& pst, Strides& out_equiv_strides) {
  if (!pst.tile_shape.empty() || pst.coord_r != kInvalidVal || pst.mask_val != kInvalidVal) {
    return false;
  }
  if (pst.offset_val == kInvalidVal) {
    out_equiv_strides = pst.strides;
    return true;
  }
  if (is_1d_grid_identity_offset(ir, pm, pst.offset_val)) {
    out_equiv_strides = Strides{1};
    return true;
  }
  return false;
}

void replace_val_uses_in_ir(KernelIR& ir, ValId old_v, ValId new_v) {
  auto sub = [&](ValId& v) { if (v == old_v) v = new_v; };
  for (Op& op : ir.ops) {
    if (op.erased) continue;
    std::visit([&](auto& p) {
      using T = std::decay_t<decltype(p)>;
      if constexpr (std::is_same_v<T, LoadOp>) {
        sub(p.offset_val); sub(p.coord_r); sub(p.coord_c);
        sub(p.bound_r); sub(p.bound_c); sub(p.mask_val); sub(p.pad_val);
      } else if constexpr (std::is_same_v<T, StoreOp>) {
        sub(p.value); sub(p.offset_val); sub(p.coord_r); sub(p.coord_c);
        sub(p.bound_r); sub(p.bound_c); sub(p.mask_val);
      } else if constexpr (std::is_same_v<T, AtomicRmwOp>) {
        sub(p.value); sub(p.offset_val);
      } else if constexpr (std::is_same_v<T, ElemOpNode> || std::is_same_v<T, IntElemOpNode>) {
        for (ValId& v : p.inputs) sub(v);
      } else if constexpr (std::is_same_v<T, CastOpNode> || std::is_same_v<T, ReduceOpNode>) {
        sub(p.input);
      } else if constexpr (std::is_same_v<T, DotOpNode>) {
        sub(p.lhs); sub(p.rhs);
      } else if constexpr (std::is_same_v<T, ForOp>) {
        sub(p.ub_val);
        for (ValId& v : p.init_args) sub(v);
      } else if constexpr (std::is_same_v<T, YieldOp>) {
        for (ValId& v : p.values) sub(v);
      }
    }, op.payload);
  }
}

std::vector<uint32_t> merge_consumer_into_producer(GraphNode& p, const GraphNode& c,
                                                   const Graph& g, uint32_t consumed_c_param,
                                                   size_t p_out_slot, bool keep_p_out,
                                                   std::span<const uint8_t> skip_inputs) {
  auto p_info = map_node_params(p);
  auto c_info = map_node_params(c);
  std::vector<uint32_t> c_to_p(c.ir.params.size(), kNone);
  std::vector<uint32_t> new_in_old = p_info.in_params;
  std::vector<uint32_t> new_out_old = p_info.out_params;

  for (size_t i = 0; i < c.inputs.size(); ++i) {
    if (static_cast<uint32_t>(i) == consumed_c_param) continue;
    if (i < skip_inputs.size() && skip_inputs[i]) continue;
    TensorId c_tid = c.inputs[i];
    uint32_t c_pidx = c_info.in_params[i];
    uint32_t existing = kNone;
    for (size_t j = 0; j < p.inputs.size(); ++j) {
      if (p.inputs[j] == c_tid &&
          p.ir.params[p_info.in_params[j]].storage_dtype == c.ir.params[c_pidx].storage_dtype) {
        existing = p_info.in_params[j];
        break;
      }
    }
    if (existing != kNone) {
      c_to_p[c_pidx] = existing;
    } else {
      uint32_t added = static_cast<uint32_t>(p.ir.params.size());
      p.ir.params.push_back(c.ir.params[c_pidx]);
      p.inputs.push_back(c_tid);
      new_in_old.push_back(added);
      c_to_p[c_pidx] = added;
    }
  }

  for (size_t oi = 0; oi < c.outputs.size(); ++oi) {
    uint32_t c_opidx = c_info.out_params[oi];
    if (oi == 0 && !keep_p_out) {
      uint32_t p_opidx = p_info.out_params[p_out_slot];
      p.outputs[p_out_slot] = c.outputs[0];
      p.ir.params[p_opidx].name = c.ir.params[c_opidx].name;
      p.ir.params[p_opidx].shape = c.ir.params[c_opidx].shape;
      p.ir.params[p_opidx].dtype = c.ir.params[c_opidx].dtype;
      p.ir.params[p_opidx].storage_dtype = c.ir.params[c_opidx].storage_dtype;
      c_to_p[c_opidx] = p_opidx;
    } else {
      uint32_t added = static_cast<uint32_t>(p.ir.params.size());
      p.ir.params.push_back(c.ir.params[c_opidx]);
      p.outputs.push_back(c.outputs[oi]);
      new_out_old.push_back(added);
      c_to_p[c_opidx] = added;
    }
  }

  std::vector<uint32_t> old_to_new(p.ir.params.size(), 0);
  {
    std::vector<BufferParam> reordered;
    reordered.reserve(p.ir.params.size());
    auto add_grp = [&](const std::vector<uint32_t>& grp) {
      for (uint32_t oi : grp) {
        old_to_new[oi] = static_cast<uint32_t>(reordered.size());
        reordered.push_back(p.ir.params[oi]);
      }
    };
    add_grp(new_in_old);
    add_grp(new_out_old);
    add_grp(p_info.mut_params);
    add_grp(p_info.local_params);
    remap_param_indices(p.ir, old_to_new);
    p.ir.params = std::move(reordered);
  }
  for (uint32_t& mapped : c_to_p) {
    if (mapped != kNone) mapped = old_to_new[mapped];
  }
  p.name += "+" + c.name;
  p.ir.name = p.name;
  p.ir.passes_applied = false;
  (void)g;
  return c_to_p;
}

std::vector<uint32_t> merge_producer_into_consumer(GraphNode& c, const GraphNode& p,
                                                   const Graph& g, uint32_t consumed_c_param) {
  auto c_info = map_node_params(c);
  auto p_info = map_node_params(p);
  std::vector<uint32_t> p_to_c(p.ir.params.size(), kNone);

  // Build surviving C inputs (dropping consumed_c_param).
  std::vector<uint32_t> new_in_old;
  std::vector<TensorId> new_c_inputs;
  for (size_t i = 0; i < c.inputs.size(); ++i) {
    if (c_info.in_params[i] == consumed_c_param) continue;
    new_in_old.push_back(c_info.in_params[i]);
    new_c_inputs.push_back(c.inputs[i]);
  }

  // Merge P's inputs into C's inputs (deduplicating exact TensorId + storage_dtype).
  for (size_t i = 0; i < p.inputs.size(); ++i) {
    TensorId p_tid = p.inputs[i];
    uint32_t p_pidx = p_info.in_params[i];
    uint32_t existing = kNone;
    for (size_t j = 0; j < new_c_inputs.size(); ++j) {
      if (new_c_inputs[j] == p_tid &&
          c.ir.params[new_in_old[j]].storage_dtype == p.ir.params[p_pidx].storage_dtype) {
        existing = new_in_old[j];
        break;
      }
    }
    if (existing != kNone) {
      p_to_c[p_pidx] = existing;
    } else {
      uint32_t added = static_cast<uint32_t>(c.ir.params.size());
      c.ir.params.push_back(p.ir.params[p_pidx]);
      new_c_inputs.push_back(p_tid);
      new_in_old.push_back(added);
      p_to_c[p_pidx] = added;
    }
  }
  c.inputs = std::move(new_c_inputs);

  std::vector<uint32_t> old_to_new(c.ir.params.size(), 0);
  {
    std::vector<BufferParam> reordered;
    reordered.reserve(c.ir.params.size());
    auto add_grp = [&](const std::vector<uint32_t>& grp) {
      for (uint32_t oi : grp) {
        old_to_new[oi] = static_cast<uint32_t>(reordered.size());
        reordered.push_back(c.ir.params[oi]);
      }
    };
    add_grp(new_in_old);
    add_grp(c_info.out_params);
    add_grp(c_info.mut_params);
    add_grp(c_info.local_params);
    remap_param_indices(c.ir, old_to_new);
    c.ir.params = std::move(reordered);
  }
  for (uint32_t& mapped : p_to_c) {
    if (mapped != kNone) mapped = old_to_new[mapped];
  }
  c.name = p.name + "+" + c.name;
  c.ir.name = c.name;
  c.ir.passes_applied = false;
  (void)g;
  return p_to_c;
}

}  // namespace tileir::fusion_detail

