module tileir.backend.cuda_ptx.ir;

import std;

namespace tileir::cuda {
namespace {

class LayoutAssignPass final : public IGpuPass {
 public:
  explicit LayoutAssignPass(bool allow_tf32) : allow_tf32_(allow_tf32) {}
  std::string_view name() const noexcept override { return "gpu-layout-assign"; }

  Result<bool> run(GpuIR& ir, const HardwareSpec& /*hw*/, const GpuArchDesc& arch) override {
    bool changed = false;
    uint32_t next_smem_id = 0;
    for (const auto& op : ir.ops) {
      if (!op.erased && op.is<GpuSmemAllocOp>()) {
        next_smem_id = std::max(next_smem_id, op.as<GpuSmemAllocOp>().smem_id + 1u);
      }
    }

    std::vector<GpuOpId> hoisted_allocs;

    auto process_region = [&](auto& self, GpuRegId rid) -> void {
      std::vector<GpuOpId> new_ops;
      new_ops.reserve(ir.regions[rid].ops.size() + 8);

      for (GpuOpId oid : ir.regions[rid].ops) {
        if (ir.ops[oid].erased) continue;
        if (ir.ops[oid].is<GpuForOp>()) {
          self(self, ir.ops[oid].as<GpuForOp>().body);
          new_ops.push_back(oid);
          continue;
        }
        if (ir.ops[oid].is<GpuIfOp>()) {
          auto& fi = ir.ops[oid].as<GpuIfOp>();
          self(self, fi.then_body);
          if (fi.else_body != kInvalidGpuReg) self(self, fi.else_body);
          new_ops.push_back(oid);
          continue;
        }
        if (!ir.ops[oid].is<GpuMmaOp>()) {
          new_ops.push_back(oid);
          continue;
        }

        // Already lowered to SMEM/MMA?
        GpuMmaOp m = ir.ops[oid].as<GpuMmaOp>();
        if (is_mma_layout(ir.values[m.lhs].layout)) {
          new_ops.push_back(oid);
          continue;
        }

        const Shape lhs_sh = ir.values[m.lhs].shape;
        const Shape rhs_sh = ir.values[m.rhs].shape;
        const Shape out_sh = ir.values[m.output].shape;
        if (lhs_sh.size() != 2 || rhs_sh.size() != 2 || out_sh.size() != 2) {
          new_ops.push_back(oid);
          continue;
        }

        const uint32_t BM = static_cast<uint32_t>(out_sh[0]);
        const uint32_t BN = static_cast<uint32_t>(out_sh[1]);
        const uint32_t BK = static_cast<uint32_t>(m.trans_a ? lhs_sh[0] : lhs_sh[1]);
        const MmaAtomDesc* atom = select_mma_atom(arch, m.operand_dtype, allow_tf32_);

        // Choose legal (wm, wn) partitioning of CTA tile across `ir.num_warps`.
        uint32_t wm = 1, wn = 1;
        bool tc_shape_ok = false;
        if (atom != nullptr && (BK % atom->k == 0) && (BM % atom->m == 0) && (BN % atom->n == 0)) {
          for (uint32_t cand_wm : {4u, 2u, 1u}) {
            if (ir.num_warps % cand_wm != 0) continue;
            uint32_t cand_wn = ir.num_warps / cand_wm;
            if ((BM % (cand_wm * atom->m) == 0) && (BN % (cand_wn * atom->n) == 0)) {
              wm = cand_wm;
              wn = cand_wn;
              tc_shape_ok = true;
              break;
            }
          }
        }
        const bool use_tc = (atom != nullptr) && tc_shape_ok;

        auto stage_operand = [&](GpuValId src_val, const Shape& sh, MmaRole role,
                                 bool is_trans) -> GpuValId {
          const SharedLayout sl = make_swizzled_shared_layout(static_cast<uint32_t>(sh[1]), m.operand_dtype);
          // 1. Allocate SMEM buffer in root region (hoisted outside any loop).
          GpuOpId aoid = static_cast<GpuOpId>(ir.ops.size());
          GpuValId alloc_v = ir.create_value(m.operand_dtype, m.operand_dtype, sh, sl, aoid, ir.root_region);
          GpuSmemAllocOp alloc;
          alloc.smem_id = next_smem_id++;
          alloc.elem_dtype = m.operand_dtype;
          alloc.tile_shape = sh;
          alloc.stage_count = 1;
          alloc.alignment = 128;
          alloc.bytes_per_stage = static_cast<uint64_t>(sh[0]) * sl.row_stride_elems * sl.elem_bytes;
          alloc.layout = sl;
          alloc.output = alloc_v;
          ir.ops.push_back(GpuOp{aoid, ir.root_region, false, std::move(alloc)});
          hoisted_allocs.push_back(aoid);

          // 2. View at stage 0 (SoftwarePipeline pass replaces stage_val with iter % stages).
          GpuOpId void_id = static_cast<GpuOpId>(ir.ops.size());
          GpuValId view_v = ir.create_value(m.operand_dtype, m.operand_dtype, sh, sl, void_id, rid);
          ir.ops.push_back(GpuOp{void_id, rid, false, GpuSmemViewOp{alloc_v, kInvalidGpuVal, 0, 0, sh, view_v}});
          new_ops.push_back(void_id);

          // 3. Store global/reg tile into SMEM + CTA barrier.
          GpuOpId stid = static_cast<GpuOpId>(ir.ops.size());
          ir.ops.push_back(GpuOp{stid, rid, false, GpuSmemStoreOp{view_v, src_val}});
          new_ops.push_back(stid);

          GpuOpId barid = static_cast<GpuOpId>(ir.ops.size());
          ir.ops.push_back(GpuOp{barid, rid, false, GpuBarrierOp{Scope::Block}});
          new_ops.push_back(barid);

          // 4. Load fragment from SMEM (using ldmatrix on Tensor Core path).
          const GpuLayout load_lay = use_tc
              ? GpuLayout{MmaLayout{role, atom->m, atom->n, atom->k, wm, wn, m.operand_dtype}}
              : GpuLayout{make_blocked_layout(sh[0], sh[1], ir.num_warps, 1)};
          GpuOpId ldid = static_cast<GpuOpId>(ir.ops.size());
          GpuValId frag_v = ir.create_value(m.operand_dtype, m.operand_dtype, sh, load_lay, ldid, rid);
          const bool can_ldmatrix = use_tc && arch.has_ldmatrix && atom->uses_ldmatrix;
          ir.ops.push_back(GpuOp{ldid, rid, false,
                                 GpuSmemLoadOp{view_v, can_ldmatrix, is_trans, frag_v}});
          new_ops.push_back(ldid);
          return frag_v;
        };

        GpuValId lhs_frag = stage_operand(m.lhs, lhs_sh, MmaRole::OperandA, m.trans_a);
        GpuValId rhs_frag = stage_operand(m.rhs, rhs_sh, MmaRole::OperandB, m.trans_b);

        GpuMmaOp& mo = ir.ops[oid].as<GpuMmaOp>();
        mo.lhs = lhs_frag;
        mo.rhs = rhs_frag;
        if (use_tc) {
          const MmaLayout acc_lay{MmaRole::AccumC, atom->m, atom->n, atom->k, wm, wn, DType::F32};
          mo.use_tensor_core = true;
          mo.atom_m = atom->m;
          mo.atom_n = atom->n;
          mo.atom_k = atom->k;
          ir.uses_tensor_core = true;
          if (mo.acc != kInvalidGpuVal && !layouts_compatible(ir.values[mo.acc].layout, acc_lay)) {
            GpuOpId cid = static_cast<GpuOpId>(ir.ops.size());
            GpuValId cv = ir.create_value(DType::F32, DType::F32, out_sh, acc_lay, cid, rid);
            ir.ops.push_back(GpuOp{cid, rid, false, GpuConvertLayoutOp{mo.acc, acc_lay, cv}});
            new_ops.push_back(cid);
            mo.acc = cv;
          }
          ir.values[mo.output].layout = acc_lay;
        }
        new_ops.push_back(oid);
        // Prevent WAR hazard on non-pipelined (stages=1) loops before next iteration overwrites SMEM.
        // SoftwarePipelinePass automatically removes subsumed inner barriers when stages >= 2.
        if (rid != ir.root_region) {
          GpuOpId post_bar = static_cast<GpuOpId>(ir.ops.size());
          ir.ops.push_back(GpuOp{post_bar, rid, false, GpuBarrierOp{Scope::Block}});
          new_ops.push_back(post_bar);
        }
        changed = true;
      }

      ir.regions[rid].ops = std::move(new_ops);
    };

    process_region(process_region, ir.root_region);
    if (!hoisted_allocs.empty()) {
      auto& root_ops = ir.regions[ir.root_region].ops;
      root_ops.insert(root_ops.begin(), hoisted_allocs.begin(), hoisted_allocs.end());
    }

    // Ensure any GpuGlobalStoreOp reading an MmaLayout value converts cleanly to BlockedLayout.
    auto fix_stores = [&](auto& self, GpuRegId rid) -> void {
      std::vector<GpuOpId> out_ops;
      out_ops.reserve(ir.regions[rid].ops.size() + 2);
      for (GpuOpId oid : ir.regions[rid].ops) {
        if (ir.ops[oid].erased) continue;
        if (ir.ops[oid].is<GpuForOp>()) {
          self(self, ir.ops[oid].as<GpuForOp>().body);
          out_ops.push_back(oid);
          continue;
        }
        if (ir.ops[oid].is<GpuGlobalStoreOp>()) {
          auto& gs = ir.ops[oid].as<GpuGlobalStoreOp>();
          if (gs.value != kInvalidGpuVal && is_mma_layout(ir.values[gs.value].layout)) {
            const Shape sh = ir.values[gs.value].shape;
            const BlockedLayout dst_lay = make_blocked_layout(
                sh.size() == 2 ? sh[0] : 1, sh.size() == 2 ? sh[1] : 1, ir.num_warps, ir.vec_width);
            GpuOpId cid = static_cast<GpuOpId>(ir.ops.size());
            GpuValId cv = ir.create_value(ir.values[gs.value].dtype, ir.values[gs.value].storage_dtype,
                                          sh, dst_lay, cid, rid);
            ir.ops.push_back(GpuOp{cid, rid, false, GpuConvertLayoutOp{gs.value, dst_lay, cv}});
            out_ops.push_back(cid);
            gs.value = cv;
            changed = true;
          }
        }
        out_ops.push_back(oid);
      }
      ir.regions[rid].ops = std::move(out_ops);
    };
    fix_stores(fix_stores, ir.root_region);

    // Propagate MmaLayout through ForOp iter_args / YieldOp if a loop yields an MMA accum.
    // Iterate by index and snapshot fields before ir.ops.push_back() to avoid dangling references!
    const size_t num_ops_snapshot = ir.ops.size();
    for (GpuOpId foid = 0; foid < num_ops_snapshot; ++foid) {
      if (ir.ops[foid].erased || !ir.ops[foid].is<GpuForOp>()) continue;
      const GpuRegId body = ir.ops[foid].as<GpuForOp>().body;
      const GpuRegId parent_reg = ir.ops[foid].parent_region;
      const GpuOpId self_id = ir.ops[foid].id;
      const int32_t fstep = ir.ops[foid].as<GpuForOp>().step;
      // Mark 1D-grid cooperative row loops purely from structure (1xBT tile ops inside 1D grid).
      // Also exclude Reduction loops whose `step == 1` (outer-axis reduction, handled per-thread).
      if (ir.launch_grid.size() == 1 && !ir.has_dot && fstep > 1) {
        for (GpuOpId boid : ir.regions[body].ops) {
          const GpuOp& bop = ir.ops[boid];
          if (bop.erased) continue;
          if ((bop.is<GpuGlobalLoadOp>() && bop.as<GpuGlobalLoadOp>().tile_shape.size() == 2 &&
               bop.as<GpuGlobalLoadOp>().tile_shape[0] == 1) ||
              (bop.is<GpuGlobalStoreOp>() && bop.as<GpuGlobalStoreOp>().tile_shape.size() == 2 &&
               bop.as<GpuGlobalStoreOp>().tile_shape[0] == 1)) {
            ir.ops[foid].as<GpuForOp>().coop_stride = true;
            break;
          }
        }
      }
      const std::vector<GpuOpId> body_ops = ir.regions[body].ops;
      for (GpuOpId boid : body_ops) {
        if (ir.ops[boid].erased || !ir.ops[boid].is<GpuYieldOp>()) continue;
        const auto yvals = ir.ops[boid].as<GpuYieldOp>().values;
        const size_t n_iter = ir.ops[foid].as<GpuForOp>().iter_args.size();
        for (size_t i = 0; i < yvals.size() && i < n_iter; ++i) {
          const GpuLayout ylay = ir.values[yvals[i]].layout;
          const GpuValId iter_v = ir.ops[foid].as<GpuForOp>().iter_args[i];
          const GpuValId out_v = ir.ops[foid].as<GpuForOp>().outputs[i];
          const GpuValId init_v = ir.ops[foid].as<GpuForOp>().init_args[i];
          if (is_mma_layout(ylay) && !is_mma_layout(ir.values[iter_v].layout)) {
            ir.values[iter_v].layout = ylay;
            ir.values[out_v].layout = ylay;
            if (!is_mma_layout(ir.values[init_v].layout)) {
              const DType idt = ir.values[init_v].dtype;
              const DType isdt = ir.values[init_v].storage_dtype;
              const Shape ish = ir.values[init_v].shape;
              GpuOpId cid = static_cast<GpuOpId>(ir.ops.size());
              GpuValId cv = ir.create_value(idt, isdt, ish, ylay, cid, parent_reg);
              ir.ops.push_back(GpuOp{cid, parent_reg, false, GpuConvertLayoutOp{init_v, ylay, cv}});
              auto& p_ops = ir.regions[parent_reg].ops;
              auto it = std::find(p_ops.begin(), p_ops.end(), self_id);
              if (it != p_ops.end()) p_ops.insert(it, cid);
              ir.ops[foid].as<GpuForOp>().init_args[i] = cv;
              changed = true;
            }
          }
        }
      }
    }

    // First propagate MmaLayout through ForOp iter_args / outputs, then propagate through
    // fused epilogue elementwise ops (e.g. dot + residual/bias) for BOTH MmaLayout and BlockedLayout.
    auto propagate_mma_epilogue = [&](auto& self, GpuRegId rid) -> void {
      const auto& r_ops = ir.regions[rid].ops;
      for (GpuOpId oid : r_ops) {
        if (ir.ops[oid].erased) continue;
        if (ir.ops[oid].is<GpuForOp>()) {
          self(self, ir.ops[oid].as<GpuForOp>().body);
          continue;
        }
        if (ir.ops[oid].is<GpuIfOp>()) {
          auto& fi = ir.ops[oid].as<GpuIfOp>();
          self(self, fi.then_body);
          if (fi.else_body != kInvalidGpuReg) self(self, fi.else_body);
          continue;
        }
        if (!ir.ops[oid].is<GpuElemOp>()) continue;
        const auto& e = ir.ops[oid].as<GpuElemOp>();
        bool has_tile_in = false;
        bool is_mma = false;
        GpuLayout target_lay;
        Shape target_sh;
        for (GpuValId iv : e.inputs) {
          if (is_mma_layout(ir.values[iv].layout) && ir.values[iv].shape.size() == 2) {
            has_tile_in = true;
            is_mma = true;
            target_lay = ir.values[iv].layout;
            target_sh = ir.values[iv].shape;
            break;
          }
        }
        if (!has_tile_in && ir.has_dot) {
          for (GpuValId iv : e.inputs) {
            if (is_blocked_layout(ir.values[iv].layout) && ir.values[iv].shape.size() == 2 &&
                ir.values[iv].shape[0] > 1 && ir.values[iv].shape[1] > 1) {
              has_tile_in = true;
              target_lay = ir.values[iv].layout;
              target_sh = ir.values[iv].shape;
              break;
            }
          }
        }
        if (!has_tile_in || target_sh.size() != 2) continue;
        if (ir.values[e.output].shape != target_sh) continue;
        if (is_mma) {
          const auto& acc_lay = std::get<MmaLayout>(target_lay);
          const uint32_t tm = static_cast<uint32_t>(target_sh[0]);
          const uint32_t tn = static_cast<uint32_t>(target_sh[1]);
          if (acc_lay.warps_m == 0 || acc_lay.warps_n == 0 ||
              tm % (acc_lay.warps_m * acc_lay.mma_m) != 0 ||
              tn % (acc_lay.warps_n * acc_lay.mma_n) != 0) continue;
        }
        ir.values[e.output].layout = target_lay;
        std::vector<GpuValId> work(e.inputs.begin(), e.inputs.end());
        while (!work.empty()) {
          GpuValId v = work.back();
          work.pop_back();
          if (ir.values[v].layout == target_lay && ir.values[v].shape == target_sh) continue;
          const bool exact_sh = (ir.values[v].shape == target_sh);
          const bool row_bcast = (ir.values[v].shape.size() == 2 &&
                                  ir.values[v].shape[0] == 1 && ir.values[v].shape[1] == target_sh[1]);
          const bool col_bcast = (ir.values[v].shape.size() == 2 &&
                                  ir.values[v].shape[1] == 1 && ir.values[v].shape[0] == target_sh[0]);
          if (!exact_sh && !row_bcast && !col_bcast) continue;
          const GpuOpId def = ir.values[v].def_op;
          if (def == kInvalidGpuOp || ir.ops[def].erased) continue;
          if (ir.ops[def].is<GpuGlobalLoadOp>()) {
            auto& gl = ir.ops[def].as<GpuGlobalLoadOp>();
            if (row_bcast && !gl.strides.empty()) {
              gl.strides[0] = 0;
              gl.static_bound_r = -1;
              gl.tile_shape = target_sh;
              ir.values[v].shape = target_sh;
            } else if (col_bcast && gl.strides.size() >= 2) {
              gl.strides[1] = 0;
              gl.static_bound_c = -1;
              gl.tile_shape = target_sh;
              ir.values[v].shape = target_sh;
            }
            ir.values[v].layout = target_lay;
            changed = true;
          } else if (exact_sh && ir.ops[def].is<GpuConstF32Op>()) {
            ir.values[v].layout = target_lay;
            changed = true;
          } else if (exact_sh && ir.ops[def].is<GpuElemOp>()) {
            ir.values[v].layout = target_lay;
            changed = true;
            for (GpuValId piv : ir.ops[def].as<GpuElemOp>().inputs) work.push_back(piv);
          } else if (exact_sh && ir.ops[def].is<GpuCastOp>()) {
            ir.values[v].layout = target_lay;
            changed = true;
            work.push_back(ir.ops[def].as<GpuCastOp>().input);
          }
        }
      }
    };
    propagate_mma_epilogue(propagate_mma_epilogue, ir.root_region);

    // Ensure stores reading any newly-propagated MmaLayout values convert cleanly.
    fix_stores(fix_stores, ir.root_region);

    return changed;
  }

 private:
  bool allow_tf32_ = false;
};

}  // namespace

std::unique_ptr<IGpuPass> make_gpu_layout_assign_pass(bool allow_tf32) {
  return std::make_unique<LayoutAssignPass>(allow_tf32);
}

}  // namespace tileir::cuda
