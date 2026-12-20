module;
#include <cstdint>
module tileir.graph.fusion_internal;

import std;

namespace tileir::fusion_detail {

bool same_coord_origin(const KernelIR& ir, ValId a, ValId b) noexcept {
  if (a == b) return true;
  if (a == kInvalidVal || b == kInvalidVal) return false;
  const OpId da = ir.values[a].def_op, db = ir.values[b].def_op;
  if (da == kInvalidOp || db == kInvalidOp) return false;
  if (ir.ops[da].is<IndexOp>() && ir.ops[db].is<IndexOp>()) {
    const auto& ia = ir.ops[da].as<IndexOp>();
    const auto& ib = ir.ops[db].as<IndexOp>();
    return ia.dim_idx == ib.dim_idx && ia.scale == ib.scale;
  }
  return false;
}

void clone_region_ops(KernelIR& p_ir, const KernelIR& c_ir,
                      GraphNode& p_node, const GraphNode& c_node, const Graph& g,
                      RegionId src_reg, RegionId dst_reg,
                      const std::vector<uint32_t>& c_to_p_param,
                      uint32_t consumed_c_param, ValId consumed_replacement,
                      std::vector<ValId>& val_map,
                      std::vector<OpId>& out_ops) {
  auto map_val = [&](ValId v) -> ValId {
    return (v == kInvalidVal) ? kInvalidVal : val_map[v];
  };
  auto map_scalar = [&](int32_t sidx) -> int32_t {
    if (sidx < 0) return -1;
    return merge_uniform(p_node, g, c_node.uniform_ids[static_cast<size_t>(sidx)]);
  };

  for (OpId coid : c_ir.regions[src_reg].ops) {
    const Op& cop = c_ir.ops[coid];
    if (cop.erased) continue;

    if (cop.is<LoadOp>()) {
      const auto& ld = cop.as<LoadOp>();
      if (ld.param_idx == consumed_c_param) {
        val_map[ld.output] = consumed_replacement;
        continue;
      }
      LoadOp nld = ld;
      nld.param_idx = c_to_p_param[ld.param_idx];
      nld.offset_val = map_val(ld.offset_val);
      nld.coord_r = map_val(ld.coord_r);
      nld.coord_c = map_val(ld.coord_c);
      nld.bound_r = map_val(ld.bound_r);
      nld.bound_c = map_val(ld.bound_c);
      nld.mask_val = map_val(ld.mask_val);
      nld.pad_val = map_val(ld.pad_val);
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      const ValId nv = p_ir.create_value(c_ir.values[ld.output].type, noid, dst_reg);
      nld.output = nv;
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nld)});
      val_map[ld.output] = nv;
      out_ops.push_back(noid);
    } else if (cop.is<StoreOp>()) {
      StoreOp nst = cop.as<StoreOp>();
      nst.param_idx = c_to_p_param[nst.param_idx];
      nst.value = map_val(nst.value);
      nst.offset_val = map_val(nst.offset_val);
      nst.coord_r = map_val(nst.coord_r);
      nst.coord_c = map_val(nst.coord_c);
      nst.bound_r = map_val(nst.bound_r);
      nst.bound_c = map_val(nst.bound_c);
      nst.mask_val = map_val(nst.mask_val);
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nst)});
      out_ops.push_back(noid);
    } else if (cop.is<ConstF32Op>()) {
      ConstF32Op nc = cop.as<ConstF32Op>();
      const ValId old_o = nc.output;
      nc.scalar_idx = map_scalar(nc.scalar_idx);
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      const ValId nv = p_ir.create_value(c_ir.values[old_o].type, noid, dst_reg);
      nc.output = nv;
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nc)});
      val_map[old_o] = nv;
      out_ops.push_back(noid);
    } else if (cop.is<ConstI32Op>()) {
      ConstI32Op nc = cop.as<ConstI32Op>();
      const ValId old_o = nc.output;
      nc.scalar_idx = map_scalar(nc.scalar_idx);
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      const ValId nv = p_ir.create_value(c_ir.values[old_o].type, noid, dst_reg);
      nc.output = nv;
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nc)});
      val_map[old_o] = nv;
      out_ops.push_back(noid);
    } else if (cop.is<IndexOp>()) {
      IndexOp ni = cop.as<IndexOp>();
      const ValId old_o = ni.output;
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      const ValId nv = p_ir.create_value(c_ir.values[old_o].type, noid, dst_reg);
      ni.output = nv;
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(ni)});
      val_map[old_o] = nv;
      out_ops.push_back(noid);
    } else if (cop.is<ElemOpNode>()) {
      ElemOpNode ne = cop.as<ElemOpNode>();
      const ValId old_o = ne.output;
      for (ValId& v : ne.inputs) v = map_val(v);
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      const ValId nv = p_ir.create_value(c_ir.values[old_o].type, noid, dst_reg);
      ne.output = nv;
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(ne)});
      val_map[old_o] = nv;
      out_ops.push_back(noid);
    } else if (cop.is<IntElemOpNode>()) {
      IntElemOpNode ne = cop.as<IntElemOpNode>();
      const ValId old_o = ne.output;
      for (ValId& v : ne.inputs) v = map_val(v);
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      const ValId nv = p_ir.create_value(c_ir.values[old_o].type, noid, dst_reg);
      ne.output = nv;
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(ne)});
      val_map[old_o] = nv;
      out_ops.push_back(noid);
    } else if (cop.is<CastOpNode>()) {
      CastOpNode nc = cop.as<CastOpNode>();
      const ValId old_o = nc.output;
      nc.input = map_val(nc.input);
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      const ValId nv = p_ir.create_value(c_ir.values[old_o].type, noid, dst_reg);
      nc.output = nv;
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nc)});
      val_map[old_o] = nv;
      out_ops.push_back(noid);
    } else if (cop.is<ReduceOpNode>()) {
      ReduceOpNode nr = cop.as<ReduceOpNode>();
      const ValId old_o = nr.output;
      nr.input = map_val(nr.input);
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      const ValId nv = p_ir.create_value(c_ir.values[old_o].type, noid, dst_reg);
      nr.output = nv;
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nr)});
      val_map[old_o] = nv;
      out_ops.push_back(noid);
    } else if (cop.is<ForOp>()) {
      const auto& cf = cop.as<ForOp>();
      ForOp nf;
      nf.lb = cf.lb; nf.ub = cf.ub; nf.step = cf.step;
      nf.ub_val = map_val(cf.ub_val);
      for (ValId v : cf.init_args) nf.init_args.push_back(map_val(v));
      const RegionId nbody = p_ir.create_region(dst_reg);
      nf.body = nbody;
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      for (ValId iv : cf.iter_args) {
        ValId niv = p_ir.create_value(c_ir.values[iv].type, noid, nbody);
        nf.iter_args.push_back(niv);
        val_map[iv] = niv;
      }
      for (ValId ov : cf.outputs) {
        ValId nov = p_ir.create_value(c_ir.values[ov].type, noid, dst_reg);
        nf.outputs.push_back(nov);
        val_map[ov] = nov;
      }
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(nf)});
      std::vector<OpId> body_ops;
      clone_region_ops(p_ir, c_ir, p_node, c_node, g, cf.body, nbody,
                       c_to_p_param, consumed_c_param, consumed_replacement, val_map, body_ops);
      p_ir.regions[nbody].ops = std::move(body_ops);
      out_ops.push_back(noid);
    } else if (cop.is<YieldOp>()) {
      YieldOp ny;
      for (ValId v : cop.as<YieldOp>().values) ny.values.push_back(map_val(v));
      const OpId noid = static_cast<OpId>(p_ir.ops.size());
      p_ir.ops.push_back(Op{noid, dst_reg, false, std::move(ny)});
      out_ops.push_back(noid);
    }
  }
}

}  // namespace tileir::fusion_detail
