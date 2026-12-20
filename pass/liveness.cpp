module tileir.pass;

import std;

namespace tileir {

ForInPlacePlan analyze_for_in_place(const KernelIR& ir, const ForOp& op) {
  ForInPlacePlan plan;
  plan.dot_in_place.assign(ir.ops.size(), 0);
  plan.elem_in_place_dst.assign(ir.ops.size(), kInvalidVal);

  if (op.iter_args.empty() || op.body >= ir.regions.size()) return plan;

  // Map each tile iter_arg to its slot in [0..iter_args.size()).
  const size_t nvals = ir.values.size();
  std::vector<int32_t> iter_slot(nvals, -1);
  bool any_tile_iter = false;
  for (size_t i = 0; i < op.iter_args.size(); ++i) {
    const ValId iv = op.iter_args[i];
    if (iv < nvals && ir.values[iv].type.is_tile()) {
      iter_slot[iv] = static_cast<int32_t>(i);
      any_tile_iter = true;
    }
  }
  if (!any_tile_iter) return plan;

  // Single O(N) scan over the ForOp body (including nested regions) to count uses of each tile iter_arg.
  SmallVec<uint32_t, 4> use_cnt;
  SmallVec<OpId, 4> top_use_oid;
  for (size_t i = 0; i < op.iter_args.size(); ++i) {
    use_cnt.push_back(0);
    top_use_oid.push_back(kInvalidOp);
  }

  auto scan_nested = [&](auto& self, RegionId rid) -> void {
    if (rid >= ir.regions.size()) return;
    for (OpId oid : ir.regions[rid].ops) {
      const Op& cop = ir.ops[oid];
      if (cop.erased) continue;
      for_each_use(cop, [&](ValId u) {
        if (u < nvals && iter_slot[u] >= 0) ++use_cnt[static_cast<size_t>(iter_slot[u])];
      });
      if (RegionId body = op_body_region(cop); body != kInvalidRegion) {
        self(self, body);
      }
    }
  };

  for (OpId oid : ir.regions[op.body].ops) {
    const Op& bop = ir.ops[oid];
    if (bop.erased) continue;
    for_each_use(bop, [&](ValId u) {
      if (u < nvals && iter_slot[u] >= 0) {
        const size_t s = static_cast<size_t>(iter_slot[u]);
        ++use_cnt[s];
        if (top_use_oid[s] == kInvalidOp) top_use_oid[s] = oid;
      }
    });
    if (RegionId body = op_body_region(bop); body != kInvalidRegion) {
      scan_nested(scan_nested, body);
    }
  }

  for (size_t i = 0; i < op.iter_args.size(); ++i) {
    const ValId iv = op.iter_args[i];
    if (iv >= nvals || !ir.values[iv].type.is_tile()) continue;
    if (use_cnt[i] != 1 || top_use_oid[i] == kInvalidOp) continue;
    const OpId oid = top_use_oid[i];
    const Op& bop = ir.ops[oid];
    if (bop.is<DotOpNode>() && bop.as<DotOpNode>().acc == iv) {
      plan.dot_in_place[oid] = 1;
    } else if (bop.is<ElemOpNode>()) {
      const auto& ep = bop.as<ElemOpNode>();
      if (ep.output < nvals && ir.values[ep.output].type.is_tile() &&
          ir.values[ep.output].type.shape == ir.values[iv].type.shape) {
        plan.elem_in_place_dst[oid] = iv;
      }
    }
  }
  return plan;
}

}  // namespace tileir
