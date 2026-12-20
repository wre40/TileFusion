module tileir.backend.cuda_ptx.ptx;

import std;

namespace tileir::cuda {

Result<void> PtxEmitCtx::emit_for_op(const GpuForOp& f) {
  std::vector<ValRepr> acc(f.iter_args.size());
  for (size_t i = 0; i < f.iter_args.size(); ++i) {
    const ValRepr& iv = vals[f.init_args[i]];
    const GpuValue& ia_val = ir.values[f.iter_args[i]];
    acc[i] = iv;
    acc[i].layout = ia_val.layout;
    acc[i].shape = ia_val.shape;
    size_t want_regs = iv.regs.size();
    if (want_regs == 1 && !f.coop_stride && is_blocked_layout(ia_val.layout) && ia_val.shape.size() == 2) {
      if (ir.has_dot) {
        const auto& bl = std::get<BlockedLayout>(ia_val.layout);
        want_regs = static_cast<size_t>(bl.size_per_thread_m) * bl.size_per_thread_n;
      } else if (per_thread_grid) {
        want_regs = static_cast<size_t>(shape_numel(ia_val.shape));
      }
      if (want_regs > 1 || (ir.has_dot && is_blocked_layout(ia_val.layout) && ia_val.shape.size() == 2)) {
        acc[i].kind = ValRepr::Kind::RegTile;
      }
    }
    acc[i].regs.resize(want_regs);
    const bool is_i = dtype_is_int(iv.dtype);
    for (size_t k = 0; k < want_regs; ++k) {
      acc[i].regs[k] = is_i ? b.new_r() : b.new_f();
      const std::string& src_r = iv.regs[iv.regs.size() == 1 ? 0 : k];
      b.emit("mov.{} {}, {};", is_i ? "s32" : "f32", acc[i].regs[k], src_r);
    }
    vals[f.iter_args[i]] = acc[i];
  }

  const uint32_t coop_vec = f.coop_stride ? std::max(1u, f.vec_width) : 1u;
  std::string iv_r = b.new_r();
  if (f.coop_stride) {
    if (coop_vec == 4u) {
      std::string tid_v = b.new_r();
      b.emit("shl.b32 {}, {}, 2;", tid_v, tid_r);
      b.emit("add.s32 {}, {}, {};", iv_r, tid_v, f.lb);
    } else {
      b.emit("add.s32 {}, {}, {};", iv_r, tid_r, f.lb);
    }
  } else {
    b.emit("mov.s32 {}, {};", iv_r, f.lb);
  }

  std::string ub_r = b.new_r();
  if (f.ub_val != kInvalidGpuVal) b.emit("mov.s32 {}, {};", ub_r, vals[f.ub_val].scalar());
  else b.emit("mov.s32 {}, {};", ub_r, f.ub);

  std::string hd = b.new_label("for_hd"), ex = b.new_label("for_ex");
  b.emit("{}:", hd);
  std::string pd = b.new_p();
  b.emit("setp.ge.s32 {}, {}, {};", pd, iv_r, ub_r);
  b.emit("@{} bra {};", pd, ex);

  vals[f.iv] = {ValRepr::Kind::Scalar, DType::Index, {1}, ScalarLayout{!f.coop_stride}, {iv_r}, {}, {}, false};
  if (auto r = emit_region(f.body, f.coop_stride, iv_r, coop_vec); !r) return r;

  for (GpuOpId boid : ir.regions[f.body].ops) {
    if (ir.ops[boid].erased || !ir.ops[boid].is<GpuYieldOp>()) continue;
    const auto& y = ir.ops[boid].as<GpuYieldOp>();
    for (size_t i = 0; i < y.values.size() && i < acc.size(); ++i) {
      const ValRepr& yv = vals[y.values[i]];
      const bool is_i = dtype_is_int(acc[i].dtype);
      for (size_t k = 0; k < acc[i].regs.size(); ++k) {
        if (k >= yv.regs.size()) {
          return make_error(ErrorCode::BackendError,
                            "GpuForOp yield register count smaller than loop accumulator");
        }
        b.emit("mov.{} {}, {};", is_i ? "s32" : "f32", acc[i].regs[k], yv.regs[k]);
      }
      if (is_mma_layout(ir.values[f.iter_args[i]].layout) && acc[i].regs.size() != yv.regs.size()) {
        return make_error(ErrorCode::BackendError,
                          std::format("GpuForOp MmaLayout register mismatch: acc={} vs yield={}",
                                      acc[i].regs.size(), yv.regs.size()));
      }
    }
  }

  b.emit("add.s32 {}, {}, {};", iv_r, iv_r,
         f.coop_stride ? (block_threads * coop_vec) : static_cast<uint32_t>(f.step));
  b.emit("bra {};", hd);
  b.emit("{}:", ex);

  // Finalize cross-thread reduction for cooperative loops.
  if (f.coop_stride) {
    std::vector<ReduceOp> red_ops;
    for (GpuOpId boid : ir.regions[f.body].ops) {
      if (ir.ops[boid].erased) continue;
      if (ir.ops[boid].is<GpuBlockReduceOp>()) red_ops.push_back(ir.ops[boid].as<GpuBlockReduceOp>().op);
      else if (ir.ops[boid].is<GpuWarpReduceOp>()) red_ops.push_back(ir.ops[boid].as<GpuWarpReduceOp>().op);
    }
    std::string rs = b.new_r();
    if (reduce_smem_offset == 0) b.emit("mov.u32 {}, {};", rs, smem_base_r);
    else b.emit("add.u32 {}, {}, {};", rs, smem_base_r, reduce_smem_offset);

    if (f.outputs.size() == 1 && !red_ops.empty()) {
      acc[0].regs[0] = emit_block_reduce(b, red_ops[0], acc[0].scalar(), rs, num_warps, tid_r);
    } else if (f.outputs.size() == 2 && red_ops.size() >= 2 &&
               red_ops[0] == ReduceOp::Max && red_ops[1] == ReduceOp::Sum) {
      std::string mg = emit_block_reduce(b, ReduceOp::Max, acc[0].scalar(), rs, num_warps, tid_r);
      std::string p_eq = b.new_p(), sc = b.new_f();
      b.emit("setp.eq.f32 {}, {}, {};", p_eq, acc[0].scalar(), mg);
      std::string diff = emit_elem_op(b, ElemOp::Sub, acc[0].scalar(), mg, "", arch.has_tanh_approx);
      std::string ex_d = emit_elem_op(b, ElemOp::Exp, diff, "", "", arch.has_tanh_approx);
      b.emit("selp.f32 {}, 0f3f800000, {}, {};", sc, ex_d, p_eq);
      std::string ls = emit_elem_op(b, ElemOp::Mul, acc[1].scalar(), sc, "", arch.has_tanh_approx);
      std::string lg = emit_block_reduce(b, ReduceOp::Sum, ls, rs, num_warps, tid_r);
      acc[0].regs[0] = std::move(mg);
      acc[1].regs[0] = std::move(lg);
    }
  }

  for (size_t i = 0; i < f.outputs.size(); ++i) vals[f.outputs[i]] = std::move(acc[i]);
  return {};
}

}  // namespace tileir::cuda
