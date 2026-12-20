module;
#include <cstdint>
module tileir.graph.fusion_internal;

import std;

namespace tileir::fusion_detail {

namespace {

struct TileSiteDesc {
  int32_t tm = 1;
  int32_t tn = 1;
  Strides strides;
  ValId offset_val = kInvalidVal;
  ValId coord_r = kInvalidVal;
  ValId coord_c = kInvalidVal;
  ValId bound_r = kInvalidVal;
  ValId bound_c = kInvalidVal;
  bool coord_addr = false;
  int32_t static_bound_r = -1;
  int32_t static_bound_c = -1;
  bool use_row_scalar = false;  // when true, BroadcastRowDim loads scalar at outer idx(0)
};

// Shared tile-lifting emitter for both Epilogue (inlining C at P's StoreOp)
// and Prologue (inlining P at C's LoadOp).
// Returns the ValId corresponding to `src_node`'s final stored value.
ValId emit_lifted_pointwise_ops(GraphNode& dst_node, const GraphNode& src_node, const Graph& g,
                                RegionId dst_reg, const PointwiseInfo& pi,
                                const TileSiteDesc& site,
                                const std::vector<uint32_t>& src_to_dst_param,
                                uint32_t replaced_src_param, ValId replaced_val,
                                std::vector<OpId>& inserted) {
  KernelIR& d_ir = dst_node.ir;
  const KernelIR& s_ir = src_node.ir;

  auto emit_const_i32 = [&](int32_t v) -> ValId {
    OpId oid = static_cast<OpId>(d_ir.ops.size());
    ValId vid = d_ir.create_value(TileType{{1}, DType::Index, DType::Index}, oid, dst_reg);
    d_ir.ops.push_back(Op{oid, dst_reg, false, ConstI32Op{v, -1, {}, vid, 0, 0}});
    inserted.push_back(oid);
    return vid;
  };
  auto emit_const_f32 = [&](float v) -> ValId {
    OpId oid = static_cast<OpId>(d_ir.ops.size());
    ValId vid = d_ir.create_value(TileType{{1}, DType::F32, DType::F32}, oid, dst_reg);
    d_ir.ops.push_back(Op{oid, dst_reg, false, ConstF32Op{v, -1, {}, vid}});
    inserted.push_back(oid);
    return vid;
  };
  auto emit_idx0 = [&]() -> ValId {
    OpId oid = static_cast<OpId>(d_ir.ops.size());
    ValId vid = d_ir.create_value(TileType{{1}, DType::Index, DType::Index}, oid, dst_reg);
    d_ir.ops.push_back(Op{oid, dst_reg, false, IndexOp{0, vid}});
    inserted.push_back(oid);
    return vid;
  };

  ValId zero_i32 = kInvalidVal;
  ValId one_i32 = kInvalidVal;
  ValId zero_f32 = kInvalidVal;
  ValId outer_idx0 = kInvalidVal;
  auto get_zero_i32 = [&]() { if (zero_i32 == kInvalidVal) zero_i32 = emit_const_i32(0); return zero_i32; };
  auto get_one_i32 = [&]() { if (one_i32 == kInvalidVal) one_i32 = emit_const_i32(1); return one_i32; };
  auto get_zero_f32 = [&]() { if (zero_f32 == kInvalidVal) zero_f32 = emit_const_f32(0.0f); return zero_f32; };
  auto get_idx0 = [&]() { if (outer_idx0 == kInvalidVal) outer_idx0 = emit_idx0(); return outer_idx0; };

  std::vector<ValId> val_map(s_ir.values.size(), kInvalidVal);
  const RegionId s_body = s_ir.ops[pi.map_oid].as<MapOp>().body;
  ValId result_val = kInvalidVal;

  for (OpId soid : s_ir.regions[s_body].ops) {
    const Op& sop = s_ir.ops[soid];
    if (sop.erased) continue;

    if (sop.is<LoadOp>()) {
      const auto& ld = sop.as<LoadOp>();
      if (ld.param_idx == replaced_src_param) {
        val_map[ld.output] = replaced_val;
        continue;
      }
      const uint32_t d_param = src_to_dst_param[ld.param_idx];
      const BcastKind bk = pi.param_bcast[ld.param_idx];
      LoadOp nld;
      nld.param_idx = d_param;
      Shape load_shape{1};
      if (bk == BcastKind::SameShape) {
        nld.tile_shape = Shape{site.tm, site.tn};
        nld.strides = site.strides;
        nld.offset_val = site.offset_val;
        nld.coord_r = site.coord_r;
        nld.coord_c = site.coord_c;
        nld.bound_r = site.bound_r;
        nld.bound_c = site.bound_c;
        nld.coord_addr = site.coord_addr;
        nld.static_bound_r = site.static_bound_r;
        nld.static_bound_c = site.static_bound_c;
        if (site.bound_r != kInvalidVal || site.bound_c != kInvalidVal) {
          nld.pad_val = get_zero_f32();
        }
        load_shape = Shape{site.tm, site.tn};
      } else if (bk == BcastKind::BroadcastLastDim) {
        nld.tile_shape = Shape{1, site.tn};
        nld.strides = Strides{0, 1};
        if (site.coord_addr || site.static_bound_c > 0) {
          nld.coord_addr = true;
          nld.coord_r = get_zero_i32();
          nld.coord_c = site.coord_c;
          if (site.static_bound_c > 0) {
            nld.static_bound_r = 1;
            nld.static_bound_c = site.static_bound_c;
          }
        } else {
          nld.offset_val = site.coord_c;
          if (site.bound_c != kInvalidVal) {
            nld.coord_r = get_zero_i32();
            nld.coord_c = site.coord_c;
            nld.bound_r = get_one_i32();
            nld.bound_c = site.bound_c;
            nld.pad_val = get_zero_f32();
          }
        }
        load_shape = Shape{1, site.tn};
      } else if (bk == BcastKind::BroadcastRowDim) {
        if (site.use_row_scalar) {
          nld.offset_val = get_idx0();
          nld.strides = Strides{1};
          load_shape = Shape{1};
        } else {
          nld.tile_shape = Shape{site.tm, 1};
          nld.strides = Strides{1, 0};
          if (site.coord_addr || site.static_bound_r > 0) {
            nld.coord_addr = true;
            nld.coord_r = site.coord_r;
            nld.coord_c = get_zero_i32();
            if (site.static_bound_r > 0) {
              nld.static_bound_r = site.static_bound_r;
              nld.static_bound_c = 1;
            }
          } else {
            nld.offset_val = site.coord_r;
            if (site.bound_r != kInvalidVal) {
              nld.coord_r = site.coord_r;
              nld.coord_c = get_zero_i32();
              nld.bound_r = site.bound_r;
              nld.bound_c = get_one_i32();
              nld.pad_val = get_zero_f32();
            }
          }
          load_shape = Shape{site.tm, 1};
        }
      } else {  // BroadcastScalar
        nld.offset_val = get_zero_i32();
        nld.strides = Strides{1};
        load_shape = Shape{1};
      }
      OpId noid = static_cast<OpId>(d_ir.ops.size());
      DType cdt = s_ir.values[ld.output].type.dtype;
      ValId nv = d_ir.create_value(TileType{load_shape, cdt, cdt}, noid, dst_reg);
      nld.output = nv;
      d_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nld)});
      val_map[ld.output] = nv;
      inserted.push_back(noid);
    } else if (sop.is<ConstF32Op>()) {
      ConstF32Op nc = sop.as<ConstF32Op>();
      if (nc.scalar_idx >= 0) {
        nc.scalar_idx = merge_uniform(dst_node, g, src_node.uniform_ids[static_cast<size_t>(nc.scalar_idx)]);
      }
      OpId noid = static_cast<OpId>(d_ir.ops.size());
      ValId nv = d_ir.create_value(TileType{{1}, DType::F32, DType::F32}, noid, dst_reg);
      nc.output = nv;
      d_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nc)});
      val_map[sop.as<ConstF32Op>().output] = nv;
      inserted.push_back(noid);
    } else if (sop.is<ConstI32Op>()) {
      ConstI32Op nc = sop.as<ConstI32Op>();
      if (nc.scalar_idx >= 0) {
        nc.scalar_idx = merge_uniform(dst_node, g, src_node.uniform_ids[static_cast<size_t>(nc.scalar_idx)]);
      }
      OpId noid = static_cast<OpId>(d_ir.ops.size());
      DType sdt = s_ir.values[sop.as<ConstI32Op>().output].type.dtype;
      ValId nv = d_ir.create_value(TileType{{1}, sdt, sdt}, noid, dst_reg);
      nc.output = nv;
      d_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nc)});
      val_map[sop.as<ConstI32Op>().output] = nv;
      inserted.push_back(noid);
    } else if (sop.is<ElemOpNode>()) {
      ElemOpNode ne = sop.as<ElemOpNode>();
      Shape out_sh{1};
      for (ValId& v : ne.inputs) {
        v = val_map[v];
        out_sh = broadcast_tile_shape(out_sh, d_ir.values[v].type.shape);
      }
      OpId noid = static_cast<OpId>(d_ir.ops.size());
      DType cdt = s_ir.values[ne.output].type.dtype;
      ValId nv = d_ir.create_value(TileType{out_sh, cdt, cdt}, noid, dst_reg);
      ne.output = nv;
      d_ir.ops.push_back(Op{noid, dst_reg, false, std::move(ne)});
      val_map[sop.as<ElemOpNode>().output] = nv;
      inserted.push_back(noid);
    } else if (sop.is<IntElemOpNode>()) {
      IntElemOpNode ne = sop.as<IntElemOpNode>();
      Shape out_sh{1};
      for (ValId& v : ne.inputs) {
        v = val_map[v];
        out_sh = broadcast_tile_shape(out_sh, d_ir.values[v].type.shape);
      }
      OpId noid = static_cast<OpId>(d_ir.ops.size());
      DType cdt = s_ir.values[ne.output].type.dtype;
      ValId nv = d_ir.create_value(TileType{out_sh, cdt, cdt}, noid, dst_reg);
      ne.output = nv;
      d_ir.ops.push_back(Op{noid, dst_reg, false, std::move(ne)});
      val_map[sop.as<IntElemOpNode>().output] = nv;
      inserted.push_back(noid);
    } else if (sop.is<CastOpNode>()) {
      CastOpNode nc = sop.as<CastOpNode>();
      nc.input = val_map[nc.input];
      Shape out_sh = d_ir.values[nc.input].type.shape;
      OpId noid = static_cast<OpId>(d_ir.ops.size());
      DType cdt = s_ir.values[nc.output].type.dtype;
      ValId nv = d_ir.create_value(TileType{out_sh, cdt, cdt}, noid, dst_reg);
      nc.output = nv;
      d_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nc)});
      val_map[sop.as<CastOpNode>().output] = nv;
      inserted.push_back(noid);
    } else if (sop.is<StoreOp>()) {
      result_val = val_map[sop.as<StoreOp>().value];
    }
  }
  return result_val;
}

bool is_const_i32_eq(const KernelIR& ir, ValId v, int32_t expected) {
  if (v == kInvalidVal) return false;
  OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || !ir.ops[def].is<ConstI32Op>()) return false;
  const auto& c = ir.ops[def].as<ConstI32Op>();
  return c.scalar_idx < 0 && c.value == expected;
}

// Check if a 2D tile LoadOp has zero out-of-bounds tail lanes (so pad_val is never used
// and inlining an arbitrary pointwise producer P at this LoadOp is 100% semantically exact).
bool is_tile_load_statically_in_bounds(const KernelIR& ir, const OpSite& load_site, const LoadOp& ld) {
  if (ld.bound_r == kInvalidVal && ld.bound_c == kInvalidVal && ld.static_bound_r <= 0 && ld.static_bound_c <= 0) return true;
  // Check common ForOp pattern from emit_reduce_kernel:
  // ForOp(lb=0, ub=D, step=BT) with D % BT == 0, cr=0, br=1, tm=1, cc=idx(depth), bc=D, tn=BT.
  if (ld.tile_shape.size() != 2 || ld.tile_shape[0] != 1) return false;
  if (!is_const_i32_eq(ir, ld.coord_r, 0) || !is_const_i32_eq(ir, ld.bound_r, 1)) return false;

  // Locate enclosing ForOp for load_site.region.
  const RegionId parent = ir.regions[load_site.region].parent;
  if (parent == kInvalidRegion) return false;
  for (OpId oid : ir.regions[parent].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased || !op.is<ForOp>()) continue;
    const auto& f = op.as<ForOp>();
    if (f.body != load_site.region) continue;
    if (f.ub_val != kInvalidVal || f.lb != 0 || f.step != ld.tile_shape[1] || f.step <= 0) {
      return false;
    }
    if (f.ub <= 0 || (f.ub % f.step) != 0) return false;
    if (!is_const_i32_eq(ir, ld.bound_c, f.ub)) return false;
    // Check cc is an IndexOp (the ForOp's induction variable).
    if (ld.coord_c == kInvalidVal) return false;
    OpId cc_def = ir.values[ld.coord_c].def_op;
    if (cc_def == kInvalidOp || !ir.ops[cc_def].is<IndexOp>()) return false;
    return true;
  }
  return false;
}

}  // namespace

// Epilogue: inline pure pointwise consumer C into a 2D-tiled StoreOp site of producer P.
// Supports both single-output (!keep_p_out) and multi-output (keep_p_out) fusion.
bool try_inline_pointwise_epilogue(Graph& g, GraphNode& p, const GraphNode& c,
                                   uint32_t consumed_c_param, size_t p_out_slot,
                                   TensorId root_tid, bool keep_p_out) {
  auto p_info = map_node_params(p);
  const uint32_t p_out_param = p_info.out_params[p_out_slot];
  if (param_has_load_or_atomic(p.ir, p_out_param)) return false;

  auto stores = find_stores_to_param(p.ir, p_out_param);
  if (stores.size() != 1) return false;
  const OpSite site = stores[0];
  const StoreOp orig_st = p.ir.ops[site.oid].as<StoreOp>();
  if (orig_st.mask_val != kInvalidVal) return false;
  if (orig_st.tile_shape.size() != 2 || orig_st.strides.size() != 2 || orig_st.strides[1] != 1) {
    return false;
  }

  PointwiseInfo pi = analyze_pointwise_kernel(c);
  if (!pi.valid || pi.param_bcast[consumed_c_param] != BcastKind::SameShape) return false;
  const MapOp& cm = c.ir.ops[pi.map_oid].as<MapOp>();
  if (spec_has_syms(cm.grid)) return false;
  if (shape_numel(spec_max_shape(cm.grid)) != g.tensors[root_tid].max_numel()) return false;

  // Detect 1D row-indexed outer MapOp{R} with [1, TN] inner tile store (e.g. Loop-Fold / Reduce).
  bool row_scalar_ok = false;
  OpId p_map_oid = get_single_top_map(p.ir);
  if (p_map_oid != kInvalidOp && g.tensors[c.outputs[0]].shape.size() == 2 &&
      orig_st.tile_shape[0] == 1 && orig_st.strides[0] == g.tensors[c.outputs[0]].shape[1]) {
    const MapOp& pm = p.ir.ops[p_map_oid].as<MapOp>();
    if (pm.grid.size() == 1 && !pm.grid[0].is_symbolic() &&
        pm.grid[0].max_val == g.tensors[c.outputs[0]].shape[0]) {
      row_scalar_ok = true;
    }
  }

  // Verify coordinate availability for all other inputs of C.
  for (size_t k = 0; k < c.inputs.size(); ++k) {
    if (k == consumed_c_param) continue;
    BcastKind bk = pi.param_bcast[k];
    if (bk == BcastKind::BroadcastLastDim) {
      if (orig_st.coord_c == kInvalidVal ||
          orig_st.strides[0] != g.tensors[c.outputs[0]].shape.back()) {
        return false;
      }
    } else if (bk == BcastKind::BroadcastRowDim) {
      if (g.tensors[c.outputs[0]].shape.size() != 2) return false;
      if (!row_scalar_ok) {
        if (orig_st.coord_r == kInvalidVal || orig_st.static_bound_r == 1 || is_const_i32_eq(p.ir, orig_st.bound_r, 1)) {
          return false;
        }
      }
    } else if (bk == BcastKind::SameShape) {
      if (g.tensors[c.inputs[k]].max_numel() != g.tensors[root_tid].max_numel()) return false;
    }
  }

  std::vector<uint32_t> c_to_p =
      merge_consumer_into_producer(p, c, g, consumed_c_param, p_out_slot, keep_p_out);

  TileSiteDesc desc;
  desc.tm = orig_st.tile_shape[0];
  desc.tn = orig_st.tile_shape[1];
  desc.strides = orig_st.strides;
  desc.offset_val = orig_st.offset_val;
  desc.coord_r = orig_st.coord_r;
  desc.coord_c = orig_st.coord_c;
  desc.bound_r = orig_st.bound_r;
  desc.bound_c = orig_st.bound_c;
  desc.coord_addr = orig_st.coord_addr;
  desc.static_bound_r = orig_st.static_bound_r;
  desc.static_bound_c = orig_st.static_bound_c;
  desc.use_row_scalar = row_scalar_ok;

  std::vector<OpId> inserted;
  ValId final_val = emit_lifted_pointwise_ops(
      p, c, g, site.region, pi, desc, c_to_p, consumed_c_param, orig_st.value, inserted);

  if (!keep_p_out) {
    p.ir.ops[site.oid].as<StoreOp>().value = final_val;
  } else {
    // Keep original StoreOp intact and emit a second 2D-tiled StoreOp for C's output.
    const uint32_t c_out_param = static_cast<uint32_t>(c.inputs.size());
    StoreOp new_st = p.ir.ops[site.oid].as<StoreOp>();
    new_st.param_idx = c_to_p[c_out_param];
    new_st.value = final_val;
    OpId st_oid = static_cast<OpId>(p.ir.ops.size());
    p.ir.ops.push_back(Op{st_oid, site.region, false, std::move(new_st)});
    inserted.push_back(st_oid);
  }

  // Splice `inserted` right before (single-out) or right after (multi-out) `site.oid`.
  std::vector<OpId> new_ops;
  new_ops.reserve(p.ir.regions[site.region].ops.size() + inserted.size());
  for (OpId oid : p.ir.regions[site.region].ops) {
    if (!keep_p_out && oid == site.oid) {
      new_ops.insert(new_ops.end(), inserted.begin(), inserted.end());
    }
    new_ops.push_back(oid);
    if (keep_p_out && oid == site.oid) {
      new_ops.insert(new_ops.end(), inserted.begin(), inserted.end());
    }
  }
  p.ir.regions[site.region].ops = std::move(new_ops);
  return true;
}

// Prologue: inline pure pointwise producer P directly into a 2D-tiled LoadOp site of consumer C.
bool try_inline_pointwise_prologue(Graph& g, const GraphNode& p, GraphNode& c,
                                   uint32_t consumed_c_param, TensorId root_tid) {
  PointwiseInfo pi = analyze_pointwise_kernel(p);
  if (!pi.valid) return false;
  const MapOp& pm = p.ir.ops[pi.map_oid].as<MapOp>();
  if (spec_has_syms(pm.grid)) return false;
  if (shape_numel(spec_max_shape(pm.grid)) != g.tensors[root_tid].max_numel()) return false;

  auto loads = find_loads_from_param(c.ir, consumed_c_param);
  if (loads.size() != 1) return false;
  const OpSite site = loads[0];
  const LoadOp orig_ld = c.ir.ops[site.oid].as<LoadOp>();
  if (orig_ld.mask_val != kInvalidVal) return false;
  if (orig_ld.tile_shape.size() != 2 || orig_ld.strides.size() != 2 || orig_ld.strides[1] != 1) {
    return false;
  }
  if (!is_tile_load_statically_in_bounds(c.ir, site, orig_ld)) return false;

  // Determine whether C's outer MapOp is 1D row-indexed (e.g. emit_reduce_kernel inner==1).
  bool row_scalar_ok = false;
  OpId c_map_oid = get_single_top_map(c.ir);
  if (c_map_oid != kInvalidOp && g.tensors[root_tid].shape.size() == 2 &&
      orig_ld.tile_shape[0] == 1 && orig_ld.strides[0] == g.tensors[root_tid].shape[1]) {
    const MapOp& cm = c.ir.ops[c_map_oid].as<MapOp>();
    if (cm.grid.size() == 1 && !cm.grid[0].is_symbolic() &&
        cm.grid[0].max_val == g.tensors[root_tid].shape[0]) {
      row_scalar_ok = true;
    }
  }

  // Verify coordinate availability for all inputs of P.
  for (size_t k = 0; k < p.inputs.size(); ++k) {
    BcastKind bk = pi.param_bcast[k];
    if (bk == BcastKind::BroadcastLastDim) {
      if (orig_ld.coord_c == kInvalidVal ||
          orig_ld.strides[0] != g.tensors[root_tid].shape.back()) {
        return false;
      }
    } else if (bk == BcastKind::BroadcastRowDim) {
      if (g.tensors[root_tid].shape.size() != 2) return false;
      if (!row_scalar_ok) {
        if (orig_ld.coord_r == kInvalidVal || orig_ld.static_bound_r == 1 || is_const_i32_eq(c.ir, orig_ld.bound_r, 1)) {
          return false;
        }
      }
    } else if (bk == BcastKind::SameShape) {
      if (g.tensors[p.inputs[k]].max_numel() != g.tensors[root_tid].max_numel()) return false;
    }
  }

  std::vector<uint32_t> p_to_c = merge_producer_into_consumer(c, p, g, consumed_c_param);

  TileSiteDesc desc;
  desc.tm = orig_ld.tile_shape[0];
  desc.tn = orig_ld.tile_shape[1];
  desc.strides = orig_ld.strides;
  desc.offset_val = orig_ld.offset_val;
  desc.coord_r = orig_ld.coord_r;
  desc.coord_c = orig_ld.coord_c;
  desc.bound_r = orig_ld.bound_r;
  desc.bound_c = orig_ld.bound_c;
  desc.coord_addr = orig_ld.coord_addr;
  desc.static_bound_r = orig_ld.static_bound_r;
  desc.static_bound_c = orig_ld.static_bound_c;
  desc.use_row_scalar = row_scalar_ok;

  std::vector<OpId> inserted;
  ValId final_val = emit_lifted_pointwise_ops(
      c, p, g, site.region, pi, desc, p_to_c, kNone, kInvalidVal, inserted);

  replace_val_uses_in_ir(c.ir, orig_ld.output, final_val);
  c.ir.ops[site.oid].erased = true;

  std::vector<OpId> new_ops;
  new_ops.reserve(c.ir.regions[site.region].ops.size() + inserted.size());
  for (OpId oid : c.ir.regions[site.region].ops) {
    if (oid == site.oid) {
      new_ops.insert(new_ops.end(), inserted.begin(), inserted.end());
    } else {
      new_ops.push_back(oid);
    }
  }
  c.ir.regions[site.region].ops = std::move(new_ops);
  return true;
}

}  // namespace tileir::fusion_detail
