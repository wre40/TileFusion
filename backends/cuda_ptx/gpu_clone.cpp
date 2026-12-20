module tileir.backend.cuda_ptx.ir;

import std;

namespace tileir::cuda {

std::optional<int32_t> gpu_const_i32_of(const GpuIR& ir, GpuValId vid) noexcept {
  if (vid == kInvalidGpuVal || vid >= ir.values.size()) return std::nullopt;
  const GpuOpId oid = ir.values[vid].def_op;
  if (oid == kInvalidGpuOp || oid >= ir.ops.size() || ir.ops[oid].erased) return std::nullopt;
  if (!ir.ops[oid].is<GpuConstI32Op>()) return std::nullopt;
  const auto& c = ir.ops[oid].as<GpuConstI32Op>();
  if (c.scalar_idx >= 0) return std::nullopt;
  return c.value;
}

std::optional<int32_t> gpu_affine_iv_offset(const GpuIR& ir, GpuValId vid, GpuValId iv) noexcept {
  if (vid == kInvalidGpuVal) return std::nullopt;
  if (vid == iv) return 0;
  if (vid >= ir.values.size()) return std::nullopt;
  const GpuOpId oid = ir.values[vid].def_op;
  if (oid == kInvalidGpuOp || oid >= ir.ops.size() || ir.ops[oid].erased) return std::nullopt;
  if (!ir.ops[oid].is<GpuIntElemOp>()) return std::nullopt;
  const auto& e = ir.ops[oid].as<GpuIntElemOp>();
  if (e.op != IntOp::Add || e.inputs.size() != 2) return std::nullopt;
  if (e.inputs[0] == iv) {
    if (auto c = gpu_const_i32_of(ir, e.inputs[1]); c && *c >= 0) return *c;
  }
  if (e.inputs[1] == iv) {
    if (auto c = gpu_const_i32_of(ir, e.inputs[0]); c && *c >= 0) return *c;
  }
  return std::nullopt;
}

void resolve_gpu_global_bounds(const GpuIR& ir, uint32_t param_idx, const Strides& strides,
                               int32_t sbr, int32_t sbc, int32_t& out_br, int32_t& out_bc) noexcept {
  out_br = sbr;
  out_bc = sbc;
  if (out_br > 0 && out_bc > 0) return;
  if (param_idx >= ir.params.size()) return;
  const auto& psh = ir.params[param_idx].shape;
  if (psh.size() < 2) return;
  const int32_t p_last = psh.back();
  const int32_t p_prev = psh[psh.size() - 2];
  if (strides.size() >= 2 && strides[1] == 1 && strides[0] > 0) {
    if (out_bc <= 0) out_bc = p_last;
    if (out_br <= 0) out_br = p_prev;
  } else {
    if (out_br <= 0) out_br = p_last;
    if (out_bc <= 0) out_bc = p_prev;
  }
}

GpuValId emit_gpu_const_i32(GpuIR& ir, GpuRegId reg, int32_t value, std::vector<GpuOpId>& sink) {
  const GpuOpId oid = static_cast<GpuOpId>(ir.ops.size());
  const GpuValId vid = ir.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, oid, reg);
  ir.ops.push_back(GpuOp{oid, reg, false, GpuConstI32Op{value, -1, {}, 0, 0, vid}});
  sink.push_back(oid);
  return vid;
}

GpuOpId clone_gpu_op_fresh(GpuIR& ir, const GpuOp& src, GpuRegId dst_reg,
                           std::unordered_map<GpuValId, GpuValId>& vmap) {
  GpuOp cloned = src;
  const GpuOpId noid = static_cast<GpuOpId>(ir.ops.size());
  cloned.id = noid;
  cloned.parent_region = dst_reg;
  for_each_gpu_use_mut(cloned, [&](GpuValId& x) {
    if (auto it = vmap.find(x); it != vmap.end()) x = it->second;
  });
  for_each_gpu_def_mut(cloned, [&](GpuValId& d) {
    const GpuValue ov = ir.values[d];
    const GpuValId nv = ir.create_value(ov.dtype, ov.storage_dtype, ov.shape, ov.layout, noid, dst_reg);
    vmap[d] = nv;
    d = nv;
  });
  ir.ops.push_back(std::move(cloned));
  return noid;
}

}  // namespace tileir::cuda
