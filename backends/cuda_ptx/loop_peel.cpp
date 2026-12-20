module tileir.backend.cuda_ptx.ir;

import std;

namespace tileir::cuda {
namespace {

GpuRegId clone_peel_body(GpuIR& ir, GpuRegId src_body, GpuRegId parent_reg,
                         GpuValId old_iv, GpuValId new_iv,
                         const SmallVec<GpuValId, 4>& old_iter_args,
                         const SmallVec<GpuValId, 4>& new_iter_args) {
  GpuRegId dst_body = ir.create_region(parent_reg);
  std::unordered_map<GpuValId, GpuValId> vmap;
  vmap[old_iv] = new_iv;
  for (size_t i = 0; i < old_iter_args.size(); ++i) vmap[old_iter_args[i]] = new_iter_args[i];
  const std::vector<GpuOpId> src_ops = ir.regions[src_body].ops;
  ir.regions[dst_body].ops.reserve(src_ops.size());
  for (GpuOpId soid : src_ops) {
    if (ir.ops[soid].erased) continue;
    const GpuOpId noid = clone_gpu_op_fresh(ir, ir.ops[soid], dst_body, vmap);
    if (ir.ops[noid].is<GpuAsyncCopyOp>()) ir.ops[noid].as<GpuAsyncCopyOp>().pred_free = true;
    ir.regions[dst_body].ops.push_back(noid);
  }
  return dst_body;
}

class GpuLoopPeelPass final : public IGpuPass {
 public:
  std::string_view name() const noexcept override { return "gpu-loop-peel"; }

  Result<bool> run(GpuIR& ir, const HardwareSpec& /*hw*/, const GpuArchDesc& /*arch*/) override {
    bool changed = false;

    auto process_region = [&](auto& self, GpuRegId rid) -> void {
      const std::vector<GpuOpId> orig_ops = ir.regions[rid].ops;
      std::vector<GpuOpId> out_ops;
      out_ops.reserve(orig_ops.size() + 4);

      for (GpuOpId oid : orig_ops) {
        if (ir.ops[oid].erased) continue;
        if (!ir.ops[oid].is<GpuForOp>()) {
          if (ir.ops[oid].is<GpuIfOp>()) {
            const GpuRegId t = ir.ops[oid].as<GpuIfOp>().then_body;
            const GpuRegId e = ir.ops[oid].as<GpuIfOp>().else_body;
            self(self, t);
            if (e != kInvalidGpuReg) self(self, e);
          }
          out_ops.push_back(oid);
          continue;
        }

        const GpuForOp fop = ir.ops[oid].as<GpuForOp>();
        if (fop.num_stages < 2 || fop.lb != 0 || fop.ub <= fop.lb || fop.step <= 0 ||
            fop.ub_val != kInvalidGpuVal || fop.coop_stride) {
          out_ops.push_back(oid);
          continue;
        }

        bool eligible = true;
        uint32_t async_count = 0;
        int32_t ub_safe = fop.ub;
        for (GpuOpId boid : ir.regions[fop.body].ops) {
          const GpuOp& bop = ir.ops[boid];
          if (bop.erased) continue;
          if (bop.is<GpuForOp>() || bop.is<GpuIfOp>()) { eligible = false; break; }
          if (!bop.is<GpuAsyncCopyOp>()) continue;
          const auto& ac = bop.as<GpuAsyncCopyOp>();
          if (ac.pred_free || ac.mask_val != kInvalidGpuVal || ac.tile_shape.size() != 2 ||
              (ac.offset_val != kInvalidGpuVal && ir.values[ac.offset_val].parent_region == fop.body)) {
            eligible = false;
            break;
          }
          ++async_count;

          int32_t br = -1, bc = -1;
          resolve_gpu_global_bounds(ir, ac.param_idx, ac.strides, ac.static_bound_r, ac.static_bound_c, br, bc);
          const auto r_off = gpu_affine_iv_offset(ir, ac.coord_r, fop.iv);
          const auto c_off = gpu_affine_iv_offset(ir, ac.coord_c, fop.iv);
          if (r_off.has_value() == c_off.has_value()) { eligible = false; break; }

          const int32_t non_iv_sb = r_off.has_value() ? ac.static_bound_c : ac.static_bound_r;
          const int32_t iv_bound = r_off.has_value() ? br : bc;
          const int32_t iv_la = r_off.has_value() ? *r_off : *c_off;
          const int32_t iv_tile = r_off.has_value() ? ac.tile_shape[0] : ac.tile_shape[1];
          if (non_iv_sb >= 0 || iv_bound <= 0) { eligible = false; break; }
          const int32_t limit = iv_bound - iv_la - iv_tile;
          ub_safe = (limit < 0) ? 0 : std::min(ub_safe, ((limit + fop.step) / fop.step) * fop.step);
        }

        if (!eligible || async_count == 0 || ub_safe <= fop.lb) {
          out_ops.push_back(oid);
          continue;
        }

        // Align ub_safe down to (num_stages * step) so downstream unroll folds stage indices.
        const int32_t unroll_step = static_cast<int32_t>(fop.num_stages) * fop.step;
        if (ub_safe - fop.lb >= unroll_step) {
          const int32_t aligned = fop.lb + ((ub_safe - fop.lb) / unroll_step) * unroll_step;
          if (aligned > fop.lb) ub_safe = aligned;
        }

        if (ub_safe >= fop.ub) {
          for (GpuOpId boid : ir.regions[fop.body].ops) {
            if (!ir.ops[boid].erased && ir.ops[boid].is<GpuAsyncCopyOp>()) {
              ir.ops[boid].as<GpuAsyncCopyOp>().pred_free = true;
            }
          }
          out_ops.push_back(oid);
          changed = true;
          continue;
        }

        const GpuOpId main_oid = static_cast<GpuOpId>(ir.ops.size());
        GpuForOp main_for;
        main_for.lb = fop.lb;
        main_for.ub = ub_safe;
        main_for.step = fop.step;
        main_for.num_stages = fop.num_stages;
        main_for.init_args = fop.init_args;
        const GpuValue ivv = ir.values[fop.iv];
        main_for.iv = ir.create_value(ivv.dtype, ivv.storage_dtype, ivv.shape, ivv.layout, main_oid, kInvalidGpuReg);
        for (size_t i = 0; i < fop.iter_args.size(); ++i) {
          const GpuValue iav = ir.values[fop.iter_args[i]];
          const GpuValue ov = ir.values[fop.outputs[i]];
          main_for.iter_args.push_back(ir.create_value(iav.dtype, iav.storage_dtype, iav.shape, iav.layout, main_oid, kInvalidGpuReg));
          main_for.outputs.push_back(ir.create_value(ov.dtype, ov.storage_dtype, ov.shape, ov.layout, main_oid, rid));
        }
        ir.ops.push_back(GpuOp{main_oid, rid, false, main_for});
        const GpuRegId main_body = clone_peel_body(ir, fop.body, rid, fop.iv, main_for.iv, fop.iter_args, main_for.iter_args);
        ir.values[main_for.iv].parent_region = main_body;
        for (GpuValId ia : main_for.iter_args) ir.values[ia].parent_region = main_body;
        ir.ops[main_oid].as<GpuForOp>().body = main_body;

        auto& tail_for = ir.ops[oid].as<GpuForOp>();
        tail_for.lb = ub_safe;
        tail_for.init_args = main_for.outputs;
        out_ops.push_back(main_oid);
        out_ops.push_back(oid);
        changed = true;
      }

      ir.regions[rid].ops = std::move(out_ops);
    };

    process_region(process_region, ir.root_region);
    return changed;
  }
};

}  // namespace

std::unique_ptr<IGpuPass> make_gpu_loop_peel_pass() {
  return std::make_unique<GpuLoopPeelPass>();
}

}  // namespace tileir::cuda
