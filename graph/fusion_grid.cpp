module;
#include <cstdint>
module tileir.graph.fusion_internal;

import std;

namespace tileir::fusion_detail {

namespace {

bool consumer_reads_param_at_grid_pos(const KernelIR& ir, const MapOp& cm,
                                      uint32_t consumed_c_param, const Strides& expected_strides) {
  bool ok = true;
  auto walk = [&](auto& self, RegionId r) -> void {
    for (OpId oid : ir.regions[r].ops) {
      const Op& op = ir.ops[oid];
      if (op.erased) continue;
      if (op.is<LoadOp>()) {
        const auto& ld = op.as<LoadOp>();
        if (ld.param_idx == consumed_c_param) {
          if (ld.coord_r != kInvalidVal || ld.mask_val != kInvalidVal || !ld.tile_shape.empty()) {
            ok = false;
            return;
          }
          bool match = (ld.offset_val == kInvalidVal && ld.strides == expected_strides) ||
                       (expected_strides == Strides{1} && is_1d_grid_identity_offset(ir, cm, ld.offset_val));
          if (!match) {
            ok = false;
            return;
          }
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
  walk(walk, cm.body);
  return ok;
}

}  // namespace

// Primitive 3a: Same-Grid Vertical Merge (supports single- and multi-output P & C).
bool try_merge_same_grid(Graph& g, GraphNode& p, const GraphNode& c,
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
  if (site.region != pm.body) return false;

  Strides equiv_strides;
  if (!scalar_store_is_grid_identity(p.ir, pm, pst, equiv_strides)) return false;
  if (!grids_match(p, pm, c, cm)) return false;
  if (!consumer_reads_param_at_grid_pos(c.ir, cm, consumed_c_param, equiv_strides)) return false;

  for (const auto& bp : c.ir.params) {
    if (bp.space != MemSpace::Global) return false;
  }

  const ValId p_stored_val = pst.value;
  const RegionId pm_body = pm.body;
  const RegionId cm_body = cm.body;
  std::vector<uint32_t> c_to_p =
      merge_consumer_into_producer(p, c, g, consumed_c_param, p_out_slot, keep_p_out);

  std::vector<ValId> val_map(c.ir.values.size(), kInvalidVal);
  std::vector<OpId> cloned_ops;
  clone_region_ops(p.ir, c.ir, p, c, g, cm_body, pm_body,
                   c_to_p, consumed_c_param, p_stored_val, val_map, cloned_ops);

  if (!keep_p_out) {
    p.ir.ops[site.oid].erased = true;
  }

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

// Primitive 3b: Row-to-2D Loop-Fold Merge.
// Folds a 2D pointwise consumer C on MapOp{R, D} that reads 1D producer P (MapOp{R})
// with BroadcastRowDim (strides={1,0}) into an inner vectorized ForOp(0..D, step=BT)
// inside P's MapOp{R}. Automatically collapses RMSNorm, LayerNorm, Softmax, etc.
bool try_merge_row_to_2d_fold(Graph& g, GraphNode& p, const GraphNode& c,
                              uint32_t consumed_c_param, size_t p_out_slot, bool keep_p_out) {
  auto p_info = map_node_params(p);
  const uint32_t p_out_param = p_info.out_params[p_out_slot];
  if (param_has_load_or_atomic(p.ir, p_out_param)) return false;

  auto stores = find_stores_to_param(p.ir, p_out_param);
  if (stores.size() != 1) return false;
  const OpSite site = stores[0];
  const StoreOp pst = p.ir.ops[site.oid].as<StoreOp>();

  const OpId p_map_oid = get_single_top_map(p.ir);
  if (p_map_oid == kInvalidOp) return false;
  const MapOp& pm = p.ir.ops[p_map_oid].as<MapOp>();
  if (site.region != pm.body) return false;
  if (pm.grid.size() != 1 || pm.grid[0].is_symbolic()) return false;
  const int32_t R = pm.grid[0].max_val;

  Strides equiv_strides;
  if (!scalar_store_is_grid_identity(p.ir, pm, pst, equiv_strides)) return false;
  if (equiv_strides != Strides{1}) return false;

  PointwiseInfo pi = analyze_pointwise_kernel(c);
  if (!pi.valid || pi.param_bcast[consumed_c_param] != BcastKind::BroadcastRowDim) return false;
  const MapOp& cm = c.ir.ops[pi.map_oid].as<MapOp>();
  if (cm.grid.size() != 2 || spec_has_syms(cm.grid)) return false;
  if (cm.grid[0].max_val != R) return false;
  const int32_t D = cm.grid[1].max_val;
  if (D <= 0) return false;

  const StoreOp& c_st = c.ir.ops[pi.store_oid].as<StoreOp>();
  if (c_st.strides != Strides{D, 1}) return false;

  // All inputs of C must have compatible sizes.
  for (size_t k = 0; k < c.inputs.size(); ++k) {
    if (k == consumed_c_param) continue;
    BcastKind bk = pi.param_bcast[k];
    if (bk == BcastKind::SameShape) {
      if (g.tensors[c.inputs[k]].max_numel() != static_cast<uint64_t>(R) * static_cast<uint64_t>(D)) return false;
    } else if (bk == BcastKind::BroadcastLastDim) {
      if (g.tensors[c.inputs[k]].max_numel() != static_cast<uint64_t>(D)) return false;
    } else if (bk == BcastKind::BroadcastRowDim) {
      if (g.tensors[c.inputs[k]].max_numel() != static_cast<uint64_t>(R)) return false;
    } else if (bk == BcastKind::BroadcastScalar) {
      if (g.tensors[c.inputs[k]].max_numel() != 1) return false;
    } else {
      return false;
    }
  }

  const ValId p_stored_val = pst.value;
  const RegionId pm_body = pm.body;
  const RegionId cm_body = cm.body;

  // Map any extra BroadcastRowDim inputs of C that read other outputs of P directly
  // to P's already-computed scalar register (zero extra param / global roundtrip!).
  std::vector<ValId> extra_p_val(c.inputs.size(), kInvalidVal);
  std::vector<uint8_t> skip_in(c.inputs.size(), 0);
  std::vector<uint32_t> c_info_in = map_node_params(c).in_params;
  for (size_t k = 0; k < c.inputs.size(); ++k) {
    if (k == consumed_c_param) continue;
    const TensorId c_root = resolve_alias_root(g, c.inputs[k]);
    for (size_t slot = 0; slot < p.outputs.size(); ++slot) {
      if (slot == p_out_slot) continue;
      if (resolve_alias_root(g, p.outputs[slot]) != c_root) continue;
      if (pi.param_bcast[c_info_in[k]] != BcastKind::BroadcastRowDim) return false;
      auto o_stores = find_stores_to_param(p.ir, p_info.out_params[slot]);
      if (o_stores.size() != 1 || o_stores[0].region != pm_body) return false;
      extra_p_val[k] = p.ir.ops[o_stores[0].oid].as<StoreOp>().value;
      skip_in[k] = 1;
      break;
    }
  }

  std::vector<uint32_t> c_to_p =
      merge_consumer_into_producer(p, c, g, consumed_c_param, p_out_slot, keep_p_out, skip_in);

  KernelIR& p_ir = p.ir;
  const KernelIR& c_ir = c.ir;
  const int32_t BT = (D < 8) ? D : 8;

  std::vector<OpId> outer_ops;
  auto emit_i32 = [&](RegionId reg, std::vector<OpId>& list, int32_t v) -> ValId {
    OpId oid = static_cast<OpId>(p_ir.ops.size());
    ValId vid = p_ir.create_value(TileType{{1}, DType::Index, DType::Index}, oid, reg);
    p_ir.ops.push_back(Op{oid, reg, false, ConstI32Op{v, -1, {}, vid, 0, 0}});
    list.push_back(oid);
    return vid;
  };
  auto emit_idx = [&](RegionId reg, std::vector<OpId>& list, int32_t dim) -> ValId {
    OpId oid = static_cast<OpId>(p_ir.ops.size());
    ValId vid = p_ir.create_value(TileType{{1}, DType::Index, DType::Index}, oid, reg);
    p_ir.ops.push_back(Op{oid, reg, false, IndexOp{dim, vid}});
    list.push_back(oid);
    return vid;
  };

  const bool exact_d = (D % BT == 0);
  ValId o_idx = emit_idx(pm_body, outer_ops, 0);
  ValId v0 = emit_i32(pm_body, outer_ops, 0);
  auto get_v0 = [&]() { return v0; };

  // Hoist any loop-invariant BroadcastRowDim / BroadcastScalar loads of C before the ForOp.
  std::vector<ValId> preloaded(c_ir.params.size(), kInvalidVal);
  for (size_t k = 0; k < c.inputs.size(); ++k) {
    if (k == consumed_c_param) continue;
    if (extra_p_val[k] != kInvalidVal) {
      preloaded[k] = extra_p_val[k];
      continue;
    }
    BcastKind bk = pi.param_bcast[k];
    if (bk == BcastKind::BroadcastRowDim || bk == BcastKind::BroadcastScalar) {
      LoadOp nld;
      nld.param_idx = c_to_p[k];
      nld.strides = Strides{1};
      nld.offset_val = (bk == BcastKind::BroadcastRowDim) ? o_idx : get_v0();
      OpId noid = static_cast<OpId>(p_ir.ops.size());
      DType cdt = c_ir.params[k].dtype;
      ValId nv = p_ir.create_value(TileType{{1}, cdt, cdt}, noid, pm_body);
      nld.output = nv;
      p_ir.ops.push_back(Op{noid, pm_body, false, std::move(nld)});
      outer_ops.push_back(noid);
      preloaded[k] = nv;
    }
  }

  // Create ForOp(0, D, BT) with empty iter_args/outputs.
  RegionId for_body = p_ir.create_region(pm_body);
  ForOp nf;
  nf.lb = 0;
  nf.ub = D;
  nf.step = BT;
  nf.body = for_body;
  OpId for_oid = static_cast<OpId>(p_ir.ops.size());
  p_ir.ops.push_back(Op{for_oid, pm_body, false, std::move(nf)});
  outer_ops.push_back(for_oid);

  std::vector<OpId> body_ops;
  ValId k0 = emit_idx(for_body, body_ops, 1);

  std::vector<ValId> val_map(c_ir.values.size(), kInvalidVal);
  for (OpId coid : c_ir.regions[cm_body].ops) {
    const Op& cop = c_ir.ops[coid];
    if (cop.erased) continue;

    if (cop.is<LoadOp>()) {
      const auto& ld = cop.as<LoadOp>();
      if (ld.param_idx == consumed_c_param) {
        val_map[ld.output] = p_stored_val;
        continue;
      }
      BcastKind bk = pi.param_bcast[ld.param_idx];
      if (bk == BcastKind::BroadcastRowDim || bk == BcastKind::BroadcastScalar) {
        val_map[ld.output] = preloaded[ld.param_idx];
        continue;
      }
      LoadOp nld;
      nld.param_idx = c_to_p[ld.param_idx];
      nld.tile_shape = Shape{1, BT};
      nld.coord_addr = true;
      if (bk == BcastKind::SameShape) {
        nld.strides = Strides{D, 1};
        nld.coord_r = o_idx;
        nld.coord_c = k0;
        if (!exact_d) {
          nld.static_bound_r = R;
          nld.static_bound_c = D;
        }
      } else {  // BroadcastLastDim
        nld.strides = Strides{0, 1};
        nld.coord_r = v0;
        nld.coord_c = k0;
        if (!exact_d) {
          nld.static_bound_r = 1;
          nld.static_bound_c = D;
        }
      }
      OpId noid = static_cast<OpId>(p_ir.ops.size());
      DType cdt = c_ir.values[ld.output].type.dtype;
      ValId nv = p_ir.create_value(TileType{{1, BT}, cdt, cdt}, noid, for_body);
      nld.output = nv;
      p_ir.ops.push_back(Op{noid, for_body, false, std::move(nld)});
      val_map[ld.output] = nv;
      body_ops.push_back(noid);
    } else if (cop.is<ConstF32Op>()) {
      ConstF32Op nc = cop.as<ConstF32Op>();
      if (nc.scalar_idx >= 0) {
        nc.scalar_idx = merge_uniform(p, g, c.uniform_ids[static_cast<size_t>(nc.scalar_idx)]);
      }
      OpId noid = static_cast<OpId>(p_ir.ops.size());
      ValId nv = p_ir.create_value(TileType{{1}, DType::F32, DType::F32}, noid, for_body);
      nc.output = nv;
      p_ir.ops.push_back(Op{noid, for_body, false, std::move(nc)});
      val_map[cop.as<ConstF32Op>().output] = nv;
      body_ops.push_back(noid);
    } else if (cop.is<ConstI32Op>()) {
      ConstI32Op nc = cop.as<ConstI32Op>();
      if (nc.scalar_idx >= 0) {
        nc.scalar_idx = merge_uniform(p, g, c.uniform_ids[static_cast<size_t>(nc.scalar_idx)]);
      }
      OpId noid = static_cast<OpId>(p_ir.ops.size());
      DType cdt = c_ir.values[cop.as<ConstI32Op>().output].type.dtype;
      ValId nv = p_ir.create_value(TileType{{1}, cdt, cdt}, noid, for_body);
      nc.output = nv;
      p_ir.ops.push_back(Op{noid, for_body, false, std::move(nc)});
      val_map[cop.as<ConstI32Op>().output] = nv;
      body_ops.push_back(noid);
    } else if (cop.is<ElemOpNode>()) {
      ElemOpNode ne = cop.as<ElemOpNode>();
      Shape out_sh{1};
      for (ValId& v : ne.inputs) {
        v = val_map[v];
        out_sh = broadcast_tile_shape(out_sh, p_ir.values[v].type.shape);
      }
      OpId noid = static_cast<OpId>(p_ir.ops.size());
      DType cdt = c_ir.values[ne.output].type.dtype;
      ValId nv = p_ir.create_value(TileType{out_sh, cdt, cdt}, noid, for_body);
      ne.output = nv;
      p_ir.ops.push_back(Op{noid, for_body, false, std::move(ne)});
      val_map[cop.as<ElemOpNode>().output] = nv;
      body_ops.push_back(noid);
    } else if (cop.is<IntElemOpNode>()) {
      IntElemOpNode ne = cop.as<IntElemOpNode>();
      Shape out_sh{1};
      for (ValId& v : ne.inputs) {
        v = val_map[v];
        out_sh = broadcast_tile_shape(out_sh, p_ir.values[v].type.shape);
      }
      OpId noid = static_cast<OpId>(p_ir.ops.size());
      DType cdt = c_ir.values[ne.output].type.dtype;
      ValId nv = p_ir.create_value(TileType{out_sh, cdt, cdt}, noid, for_body);
      ne.output = nv;
      p_ir.ops.push_back(Op{noid, for_body, false, std::move(ne)});
      val_map[cop.as<IntElemOpNode>().output] = nv;
      body_ops.push_back(noid);
    } else if (cop.is<CastOpNode>()) {
      CastOpNode nc = cop.as<CastOpNode>();
      nc.input = val_map[nc.input];
      Shape out_sh = p_ir.values[nc.input].type.shape;
      OpId noid = static_cast<OpId>(p_ir.ops.size());
      DType cdt = c_ir.values[nc.output].type.dtype;
      ValId nv = p_ir.create_value(TileType{out_sh, cdt, cdt}, noid, for_body);
      nc.output = nv;
      p_ir.ops.push_back(Op{noid, for_body, false, std::move(nc)});
      val_map[cop.as<CastOpNode>().output] = nv;
      body_ops.push_back(noid);
    } else if (cop.is<StoreOp>()) {
      const auto& cst = cop.as<StoreOp>();
      StoreOp nst;
      nst.param_idx = c_to_p[cst.param_idx];
      nst.value = val_map[cst.value];
      nst.tile_shape = Shape{1, BT};
      nst.strides = Strides{D, 1};
      nst.coord_addr = true;
      nst.coord_r = o_idx;
      nst.coord_c = k0;
      if (!exact_d) {
        nst.static_bound_r = R;
        nst.static_bound_c = D;
      }
      OpId noid = static_cast<OpId>(p_ir.ops.size());
      p_ir.ops.push_back(Op{noid, for_body, false, std::move(nst)});
      body_ops.push_back(noid);
    }
  }

  // Emit empty YieldOp to terminate ForOp body.
  OpId y_oid = static_cast<OpId>(p_ir.ops.size());
  p_ir.ops.push_back(Op{y_oid, for_body, false, YieldOp{}});
  body_ops.push_back(y_oid);
  p_ir.regions[for_body].ops = std::move(body_ops);

  if (!keep_p_out) {
    p_ir.ops[site.oid].erased = true;
  }

  std::vector<OpId> new_ops;
  new_ops.reserve(p_ir.regions[pm_body].ops.size() + outer_ops.size());
  for (OpId oid : p_ir.regions[pm_body].ops) {
    if (oid == site.oid) {
      if (keep_p_out) new_ops.push_back(oid);
      new_ops.insert(new_ops.end(), outer_ops.begin(), outer_ops.end());
    } else {
      new_ops.push_back(oid);
    }
  }
  p_ir.regions[pm_body].ops = std::move(new_ops);
  return true;
}

}  // namespace tileir::fusion_detail
