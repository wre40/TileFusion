module tileir.ir.def_use;

import std;

namespace tileir {

DefUseInfo DefUseInfo::build(const KernelIR& ir) {
  DefUseInfo info;
  info.uses.resize(ir.values.size());
  for (const Region& reg : ir.regions) {
    for (OpId oid : reg.ops) {
      const Op& op = ir.ops[oid];
      if (op.erased) continue;
      for_each_use(op, [&](ValId v) {
        if (v < info.uses.size()) info.uses[v].push_back(oid);
      });
    }
  }
  return info;
}

void IRRewriter::replace_all_uses_with(ValId old_v, ValId new_v) {
  if (old_v == new_v || old_v == kInvalidVal) return;
  for (Op& op : ir_.ops) {
    if (op.erased) continue;
    for_each_use_mut(op, [&](ValId& v) {
      if (v == old_v) v = new_v;
    });
  }
}

void IRRewriter::erase_op(OpId oid) {
  if (oid >= ir_.ops.size()) return;
  ir_.ops[oid].erased = true;
}

OpId IRRewriter::insert_before(OpId anchor, OpPayload payload) {
  RegionId reg = ir_.ops[anchor].parent_region;
  OpId oid = static_cast<OpId>(ir_.ops.size());
  ir_.ops.push_back(Op{oid, reg, false, std::move(payload)});
  auto& vec = ir_.regions[reg].ops;
  auto it = std::find(vec.begin(), vec.end(), anchor);
  vec.insert(it, oid);
  return oid;
}

OpId IRRewriter::insert_after(OpId anchor, OpPayload payload) {
  RegionId reg = ir_.ops[anchor].parent_region;
  OpId oid = static_cast<OpId>(ir_.ops.size());
  ir_.ops.push_back(Op{oid, reg, false, std::move(payload)});
  auto& vec = ir_.regions[reg].ops;
  auto it = std::find(vec.begin(), vec.end(), anchor);
  if (it != vec.end()) ++it;
  vec.insert(it, oid);
  return oid;
}

size_t IRRewriter::sweep_erased() {
  size_t removed = 0;
  for (Region& reg : ir_.regions) {
    auto old_sz = reg.ops.size();
    std::erase_if(reg.ops, [&](OpId oid) { return ir_.ops[oid].erased; });
    removed += (old_sz - reg.ops.size());
  }
  return removed;
}

}  // namespace tileir
