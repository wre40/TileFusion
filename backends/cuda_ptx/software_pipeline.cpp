module tileir.backend.cuda_ptx.ir;

import std;

namespace tileir::cuda {
namespace {

class SoftwarePipelinePass final : public IGpuPass {
 public:
  std::string_view name() const noexcept override { return "gpu-software-pipeline"; }

  Result<bool> run(GpuIR& ir, const HardwareSpec& hw, const GpuArchDesc& arch) override {
    if (ir.num_stages < 2 || !hw.has_async_copy || !arch.has_cp_async) {
      return false;
    }

    const uint32_t req_stages = std::min<uint32_t>(ir.num_stages, 4u);
    bool changed = false;

    auto run_region = [&](auto& self, GpuRegId rid) -> void {
      std::vector<GpuOpId> out_ops;
      out_ops.reserve(ir.regions[rid].ops.size() + 8);

      for (GpuOpId oid : ir.regions[rid].ops) {
        if (ir.ops[oid].erased) continue;
        if (!ir.ops[oid].is<GpuForOp>()) {
          if (ir.ops[oid].is<GpuIfOp>()) {
            auto& fi = ir.ops[oid].as<GpuIfOp>();
            self(self, fi.then_body);
            if (fi.else_body != kInvalidGpuReg) self(self, fi.else_body);
          }
          out_ops.push_back(oid);
          continue;
        }

        // Snapshot ForOp fields by value before any ir.ops.push_back() reallocates storage!
        const int32_t fop_lb = ir.ops[oid].as<GpuForOp>().lb;
        const int32_t fop_step = ir.ops[oid].as<GpuForOp>().step;
        const uint32_t fop_stages = ir.ops[oid].as<GpuForOp>().num_stages;
        const GpuValId fop_ub_val = ir.ops[oid].as<GpuForOp>().ub_val;
        const GpuValId fop_iv = ir.ops[oid].as<GpuForOp>().iv;
        const GpuRegId body = ir.ops[oid].as<GpuForOp>().body;
        if (fop_stages >= 2 || fop_ub_val != kInvalidGpuVal) {
          out_ops.push_back(oid);
          continue;
        }
        // Identify GlobalLoad -> SmemStore pairs inside the loop body.
        struct StageTransfer {
          GpuOpId load_oid;
          GpuOpId store_oid;
          GpuOpId view_oid;
          GpuValId alloc_val;
        };
        std::vector<StageTransfer> transfers;

        for (GpuOpId boid : ir.regions[body].ops) {
          const GpuOp& bop = ir.ops[boid];
          if (bop.erased || !bop.is<GpuSmemStoreOp>()) continue;
          const auto& st = bop.as<GpuSmemStoreOp>();
          const GpuOpId def_val = ir.values[st.value].def_op;
          const GpuOpId def_view = ir.values[st.view].def_op;
          if (def_val == kInvalidGpuOp || def_view == kInvalidGpuOp) continue;
          if (!ir.ops[def_val].is<GpuGlobalLoadOp>() || !ir.ops[def_view].is<GpuSmemViewOp>()) continue;
          const auto& gl = ir.ops[def_val].as<GpuGlobalLoadOp>();
          if (gl.tile_shape.size() != 2) continue;
          // Only pipeline loads whose def is inside this loop body.
          if (ir.ops[def_val].parent_region != body) continue;
          transfers.push_back(StageTransfer{def_val, boid, def_view, ir.ops[def_view].as<GpuSmemViewOp>().alloc});
        }

        if (transfers.empty()) {
          self(self, body);
          out_ops.push_back(oid);
          continue;
        }

        // Clamp ring depth so total dynamic SMEM always fits within device opt-in limit.
        uint64_t one_stage_bytes = 0;
        for (const auto& tr : transfers) {
          const GpuOpId alloc_oid = ir.values[tr.alloc_val].def_op;
          if (alloc_oid != kInvalidGpuOp && ir.ops[alloc_oid].is<GpuSmemAllocOp>()) {
            one_stage_bytes += align_up(ir.ops[alloc_oid].as<GpuSmemAllocOp>().bytes_per_stage, 128);
          }
        }
        const uint64_t max_budget = (arch.max_optin_smem_bytes > 512u)
                                        ? static_cast<uint64_t>(arch.max_optin_smem_bytes - 512u)
                                        : static_cast<uint64_t>(arch.max_default_smem_bytes);
        const uint32_t max_fit = (one_stage_bytes > 0)
                                     ? static_cast<uint32_t>(std::min<uint64_t>(req_stages, max_budget / one_stage_bytes))
                                     : 1u;
        const uint32_t stages = max_fit;
        if (stages < 2) {
          self(self, body);
          out_ops.push_back(oid);
          continue;
        }

        // Expand SMEM allocations to `stages` ring slots.
        for (const auto& tr : transfers) {
          const GpuOpId alloc_oid = ir.values[tr.alloc_val].def_op;
          if (alloc_oid != kInvalidGpuOp && ir.ops[alloc_oid].is<GpuSmemAllocOp>()) {
            ir.ops[alloc_oid].as<GpuSmemAllocOp>().stage_count = stages;
          }
        }

        // Build Prologue before the ForOp: prefetch stages 0 .. stages-2.
        auto make_const_i32 = [&](GpuRegId r, int32_t v) -> GpuValId {
          GpuOpId cid = static_cast<GpuOpId>(ir.ops.size());
          GpuValId cv = ir.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, cid, r);
          ir.ops.push_back(GpuOp{cid, r, false, GpuConstI32Op{v, -1, {}, 0, 0, cv}});
          return cv;
        };

        auto clone_coord = [&](GpuValId src, int32_t k_val, GpuRegId r, std::vector<GpuOpId>& sink) -> GpuValId {
          if (src == kInvalidGpuVal) return kInvalidGpuVal;
          // If defined by this loop's iv, substitute constant k_val.
          if (src == fop_iv) {
            GpuValId cv = make_const_i32(r, k_val);
            sink.push_back(ir.values[cv].def_op);
            return cv;
          }
          return src;
        };

        for (uint32_t s = 0; s + 1 < stages; ++s) {
          GpuValId st_val = make_const_i32(rid, static_cast<int32_t>(s));
          out_ops.push_back(ir.values[st_val].def_op);
          const int32_t k_prefetch = fop_lb + static_cast<int32_t>(s) * fop_step;
          for (const auto& tr : transfers) {
            const GpuGlobalLoadOp gl = std::get<GpuGlobalLoadOp>(ir.ops[tr.load_oid].payload);
            const GpuSmemViewOp vw = std::get<GpuSmemViewOp>(ir.ops[tr.view_oid].payload);
            const DType sdt = (gl.param_idx < ir.params.size()) ? ir.params[gl.param_idx].storage_dtype : DType::F32;
            const uint32_t vec_bytes = std::clamp<uint32_t>(
                gl.vec_width * static_cast<uint32_t>(dtype_bytes(sdt)), 4u, 16u);

            // Stage view
            GpuOpId pvid = static_cast<GpuOpId>(ir.ops.size());
            GpuValId pvv = ir.create_value(vw.shape.empty() ? DType::F32 : sdt, sdt, vw.shape,
                                           ir.values[vw.output].layout, pvid, rid);
            ir.ops.push_back(GpuOp{pvid, rid, false,
                                   GpuSmemViewOp{tr.alloc_val, st_val, vw.row_off, vw.col_off, vw.shape, pvv}});
            out_ops.push_back(pvid);

            GpuAsyncCopyOp ac;
            ac.param_idx = gl.param_idx;
            ac.smem_view = pvv;
            ac.tile_shape = gl.tile_shape;
            ac.strides = gl.strides;
            ac.offset_val = clone_coord(gl.offset_val, k_prefetch, rid, out_ops);
            ac.coord_r = clone_coord(gl.coord_r, k_prefetch, rid, out_ops);
            ac.coord_c = clone_coord(gl.coord_c, k_prefetch, rid, out_ops);
            ac.bound_r = gl.bound_r;
            ac.bound_c = gl.bound_c;
            ac.mask_val = gl.mask_val;
            ac.pad_val = gl.pad_val;
            ac.static_bound_r = gl.static_bound_r;
            ac.static_bound_c = gl.static_bound_c;
            ac.vec_bytes = vec_bytes;
            ac.coord_addr = gl.coord_addr;
            GpuOpId acid = static_cast<GpuOpId>(ir.ops.size());
            ir.ops.push_back(GpuOp{acid, rid, false, std::move(ac)});
            out_ops.push_back(acid);
          }
          GpuOpId cmid = static_cast<GpuOpId>(ir.ops.size());
          ir.ops.push_back(GpuOp{cmid, rid, false, GpuAsyncCommitOp{}});
          out_ops.push_back(cmid);
        }

        // Transform steady-state loop body:
        //   compute stage = ((iv - lb) / step) % stages
        //   wait_group (stages - 2) + bar.sync
        //   prefetch stage = (stage + stages - 1) % stages with AsyncCopy + AsyncCommit
        std::vector<GpuOpId> new_body;
        new_body.reserve(ir.regions[body].ops.size() + 12);

        const bool step_pow2 = (fop_step > 0) && std::has_single_bit(static_cast<uint32_t>(fop_step));
        const bool stages_pow2 = std::has_single_bit(stages);
        GpuValId c_step = make_const_i32(body, step_pow2 ? static_cast<int32_t>(std::countr_zero(static_cast<uint32_t>(fop_step))) : fop_step);
        new_body.push_back(ir.values[c_step].def_op);
        GpuValId c_stages = make_const_i32(body, stages_pow2 ? static_cast<int32_t>(stages - 1u) : static_cast<int32_t>(stages));
        new_body.push_back(ir.values[c_stages].def_op);
        GpuValId c_off = make_const_i32(body, static_cast<int32_t>(stages - 1u));
        new_body.push_back(ir.values[c_off].def_op);

        GpuOpId iter_div = static_cast<GpuOpId>(ir.ops.size());
        GpuValId v_iter = ir.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, iter_div, body);
        ir.ops.push_back(GpuOp{iter_div, body, false, GpuIntElemOp{step_pow2 ? IntOp::Shr : IntOp::Div, {fop_iv, c_step}, v_iter}});
        new_body.push_back(iter_div);

        GpuOpId st_mod = static_cast<GpuOpId>(ir.ops.size());
        GpuValId v_cur_stage = ir.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, st_mod, body);
        ir.ops.push_back(GpuOp{st_mod, body, false, GpuIntElemOp{stages_pow2 ? IntOp::And : IntOp::Mod, {v_iter, c_stages}, v_cur_stage}});
        new_body.push_back(st_mod);

        GpuOpId nx_add = static_cast<GpuOpId>(ir.ops.size());
        GpuValId v_nx_raw = ir.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, nx_add, body);
        ir.ops.push_back(GpuOp{nx_add, body, false, GpuIntElemOp{IntOp::Add, {v_cur_stage, c_off}, v_nx_raw}});
        new_body.push_back(nx_add);

        GpuOpId nx_mod = static_cast<GpuOpId>(ir.ops.size());
        GpuValId v_next_stage = ir.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, nx_mod, body);
        ir.ops.push_back(GpuOp{nx_mod, body, false, GpuIntElemOp{stages_pow2 ? IntOp::And : IntOp::Mod, {v_nx_raw, c_stages}, v_next_stage}});
        new_body.push_back(nx_mod);

        GpuOpId wait_id = static_cast<GpuOpId>(ir.ops.size());
        ir.ops.push_back(GpuOp{wait_id, body, false, GpuAsyncWaitOp{stages - 2u}});
        new_body.push_back(wait_id);

        // Single CTA barrier guarantees: (1) current stage cp.async data is visible, and
        // (2) all warps finished reading the ring slot before lookahead overwrites it.
        GpuOpId bar_id = static_cast<GpuOpId>(ir.ops.size());
        ir.ops.push_back(GpuOp{bar_id, body, false, GpuBarrierOp{Scope::Block}});
        new_body.push_back(bar_id);

        // Emit lookahead AsyncCopy ops for next stage
        GpuValId c_la = make_const_i32(body, static_cast<int32_t>(stages - 1u) * fop_step);
        new_body.push_back(ir.values[c_la].def_op);
        GpuOpId la_k_id = static_cast<GpuOpId>(ir.ops.size());
        GpuValId v_la_k = ir.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, la_k_id, body);
        ir.ops.push_back(GpuOp{la_k_id, body, false, GpuIntElemOp{IntOp::Add, {fop_iv, c_la}, v_la_k}});
        new_body.push_back(la_k_id);

        for (const auto& tr : transfers) {
          const GpuGlobalLoadOp gl = std::get<GpuGlobalLoadOp>(ir.ops[tr.load_oid].payload);
          const GpuSmemViewOp vw = std::get<GpuSmemViewOp>(ir.ops[tr.view_oid].payload);
          const DType sdt = (gl.param_idx < ir.params.size()) ? ir.params[gl.param_idx].storage_dtype : DType::F32;
          const uint32_t vec_bytes = std::clamp<uint32_t>(
              gl.vec_width * static_cast<uint32_t>(dtype_bytes(sdt)), 4u, 16u);

          GpuOpId nvid = static_cast<GpuOpId>(ir.ops.size());
          GpuValId nvv = ir.create_value(vw.shape.empty() ? DType::F32 : sdt, sdt, vw.shape,
                                         ir.values[vw.output].layout, nvid, body);
          ir.ops.push_back(GpuOp{nvid, body, false,
                                 GpuSmemViewOp{tr.alloc_val, v_next_stage, vw.row_off, vw.col_off, vw.shape, nvv}});
          new_body.push_back(nvid);

          GpuAsyncCopyOp ac;
          ac.param_idx = gl.param_idx;
          ac.smem_view = nvv;
          ac.tile_shape = gl.tile_shape;
          ac.strides = gl.strides;
          ac.offset_val = (gl.offset_val == fop_iv) ? v_la_k : gl.offset_val;
          ac.coord_r = (gl.coord_r == fop_iv) ? v_la_k : gl.coord_r;
          ac.coord_c = (gl.coord_c == fop_iv) ? v_la_k : gl.coord_c;
          ac.bound_r = gl.bound_r;
          ac.bound_c = gl.bound_c;
          ac.mask_val = gl.mask_val;
          ac.pad_val = gl.pad_val;
          ac.static_bound_r = gl.static_bound_r;
          ac.static_bound_c = gl.static_bound_c;
          ac.vec_bytes = vec_bytes;
          ac.coord_addr = gl.coord_addr;
          GpuOpId acid = static_cast<GpuOpId>(ir.ops.size());
          ir.ops.push_back(GpuOp{acid, body, false, std::move(ac)});
          new_body.push_back(acid);

          // Update consumer view to read from v_cur_stage and erase old sync load/store.
          std::get<GpuSmemViewOp>(ir.ops[tr.view_oid].payload).stage_val = v_cur_stage;
          ir.ops[tr.load_oid].erased = true;
          ir.ops[tr.store_oid].erased = true;
        }
        GpuOpId cmid = static_cast<GpuOpId>(ir.ops.size());
        ir.ops.push_back(GpuOp{cmid, body, false, GpuAsyncCommitOp{}});
        new_body.push_back(cmid);

        // Append remaining ops from original body (drop old per-operand barriers now subsumed
        // by the single pipeline barrier right after cp.async.wait_group).
        for (GpuOpId boid : ir.regions[body].ops) {
          if (ir.ops[boid].erased) continue;
          if (ir.ops[boid].is<GpuBarrierOp>()) {
            ir.ops[boid].erased = true;
            continue;
          }
          new_body.push_back(boid);
        }
        ir.regions[body].ops = std::move(new_body);
        std::get<GpuForOp>(ir.ops[oid].payload).num_stages = stages;
        ir.num_stages = stages;
        out_ops.push_back(oid);

        // Epilogue drain after loop
        GpuOpId drain_id = static_cast<GpuOpId>(ir.ops.size());
        ir.ops.push_back(GpuOp{drain_id, rid, false, GpuAsyncWaitOp{0}});
        out_ops.push_back(drain_id);
        changed = true;
      }

      ir.regions[rid].ops = std::move(out_ops);
    };

    run_region(run_region, ir.root_region);
    return changed;
  }
};

}  // namespace

std::unique_ptr<IGpuPass> make_gpu_software_pipeline_pass() {
  return std::make_unique<SoftwarePipelinePass>();
}

}  // namespace tileir::cuda
