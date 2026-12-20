module tileir.backend.cuda_ptx.ir;

import std;

namespace tileir::cuda {
namespace {

class GpuLoopUnrollPass final : public IGpuPass {
 public:
  std::string_view name() const noexcept override { return "gpu-loop-unroll"; }

  Result<bool> run(GpuIR& ir, const HardwareSpec& /*hw*/, const GpuArchDesc& arch) override {
    bool changed = false;
    const size_t n_ops_init = ir.ops.size();

    for (GpuOpId foid = 0; foid < n_ops_init; ++foid) {
      if (ir.ops[foid].erased || !ir.ops[foid].is<GpuForOp>()) continue;
      const GpuForOp fop = ir.ops[foid].as<GpuForOp>();
      const uint32_t S = fop.num_stages;
      if (S < 2 || S > 4 || fop.coop_stride || fop.ub_val != kInvalidGpuVal || fop.step <= 0 ||
          fop.ub <= fop.lb || fop.iter_args.size() > 4) {
        continue;
      }
      const int64_t unroll_step = static_cast<int64_t>(S) * static_cast<int64_t>(fop.step);
      if ((static_cast<int64_t>(fop.lb) % unroll_step) != 0 ||
          (static_cast<int64_t>(fop.ub - fop.lb) % unroll_step) != 0) {
        continue;
      }

      // Skip outer unroll when MMA atom already uses internal ki/ki+1 ping-pong streaming.
      std::vector<GpuOpId> orig_ops;
      bool flat = true, has_async = false, already_pipelined_inner = false;
      for (GpuOpId boid : ir.regions[fop.body].ops) {
        const GpuOp& bop = ir.ops[boid];
        if (bop.erased) continue;
        if (bop.is<GpuForOp>() || bop.is<GpuIfOp>()) { flat = false; break; }
        if (bop.is<GpuAsyncCopyOp>()) has_async = true;
        if (bop.is<GpuMmaOp>() && bop.as<GpuMmaOp>().use_tensor_core) {
          const MmaAtomDesc* atom = select_mma_atom(arch, bop.as<GpuMmaOp>().operand_dtype, true);
          if (atom && atom->stream_k_slices) already_pipelined_inner = true;
        }
        orig_ops.push_back(boid);
      }
      if (!flat || !has_async || already_pipelined_inner || orig_ops.size() > 48) continue;

      const bool step_pow2 = std::has_single_bit(static_cast<uint32_t>(fop.step));
      const int32_t step_shift = step_pow2 ? static_cast<int32_t>(std::countr_zero(static_cast<uint32_t>(fop.step))) : 0;
      const bool stages_pow2 = std::has_single_bit(S);
      auto norm_mod_s = [&](int32_t x) -> uint32_t {
        return static_cast<uint32_t>(((x % static_cast<int32_t>(S)) + static_cast<int32_t>(S)) % static_cast<int32_t>(S));
      };

      std::vector<GpuOpId> new_body;
      new_body.reserve(orig_ops.size() * S + S * 2);
      SmallVec<GpuValId, 4> cur_iter = fop.iter_args;
      SmallVec<GpuValId, 4> last_yield;

      for (uint32_t j = 0; j < S; ++j) {
        GpuValId iv_j = fop.iv;
        if (j > 0) {
          GpuValId off_c = emit_gpu_const_i32(ir, fop.body, static_cast<int32_t>(j) * fop.step, new_body);
          const GpuOpId add_oid = static_cast<GpuOpId>(ir.ops.size());
          iv_j = ir.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, add_oid, fop.body);
          ir.ops.push_back(GpuOp{add_oid, fop.body, false, GpuIntElemOp{IntOp::Add, {fop.iv, off_c}, iv_j}});
          new_body.push_back(add_oid);
        }

        std::unordered_map<GpuValId, GpuValId> vmap;
        std::unordered_map<GpuValId, int32_t> const_vals;
        std::unordered_map<GpuValId, uint32_t> mod_s_vals;
        vmap[fop.iv] = iv_j;
        for (size_t i = 0; i < fop.iter_args.size(); ++i) vmap[fop.iter_args[i]] = cur_iter[i];
        auto map_v = [&](GpuValId v) {
          auto it = vmap.find(v);
          return (it != vmap.end()) ? it->second : v;
        };

        last_yield.clear();
        for (GpuOpId soid : orig_ops) {
          if (ir.ops[soid].is<GpuYieldOp>()) {
            for (GpuValId yv : ir.ops[soid].as<GpuYieldOp>().values) last_yield.push_back(map_v(yv));
            continue;
          }
          if (ir.ops[soid].is<GpuConstI32Op>() && ir.ops[soid].as<GpuConstI32Op>().scalar_idx < 0) {
            const auto& c = ir.ops[soid].as<GpuConstI32Op>();
            GpuValId cv = emit_gpu_const_i32(ir, fop.body, c.value, new_body);
            vmap[c.output] = cv;
            const_vals[cv] = c.value;
            mod_s_vals[cv] = norm_mod_s(c.value);
            continue;
          }
          if (ir.ops[soid].is<GpuIntElemOp>() && ir.ops[soid].as<GpuIntElemOp>().inputs.size() == 2) {
            const GpuIntElemOp ie = ir.ops[soid].as<GpuIntElemOp>();
            const GpuValId a = map_v(ie.inputs[0]), b = map_v(ie.inputs[1]);
            const auto ca = const_vals.find(a), cb = const_vals.find(b);
            const auto ma = mod_s_vals.find(a);
            if (a == iv_j && cb != const_vals.end() &&
                ((ie.op == IntOp::Shr && step_pow2 && cb->second == step_shift) ||
                 (ie.op == IntOp::Div && cb->second == fop.step))) {
              const GpuOpId noid = clone_gpu_op_fresh(ir, ir.ops[soid], fop.body, vmap);
              mod_s_vals[ir.ops[noid].as<GpuIntElemOp>().output] = j;
              new_body.push_back(noid);
              continue;
            }
            if (ma != mod_s_vals.end() && cb != const_vals.end() &&
                ((ie.op == IntOp::And && stages_pow2 && cb->second == static_cast<int32_t>(S - 1u)) ||
                 (ie.op == IntOp::Mod && cb->second == static_cast<int32_t>(S)))) {
              GpuValId cv = emit_gpu_const_i32(ir, fop.body, static_cast<int32_t>(ma->second), new_body);
              vmap[ie.output] = cv;
              const_vals[cv] = static_cast<int32_t>(ma->second);
              mod_s_vals[cv] = ma->second;
              continue;
            }
            if (ie.op == IntOp::Add && ca != const_vals.end() && cb != const_vals.end()) {
              const int32_t sum = ca->second + cb->second;
              GpuValId cv = emit_gpu_const_i32(ir, fop.body, sum, new_body);
              vmap[ie.output] = cv;
              const_vals[cv] = sum;
              mod_s_vals[cv] = norm_mod_s(sum);
              continue;
            }
            if (ie.op == IntOp::Add && ma != mod_s_vals.end()) {
              if (auto mb = mod_s_vals.find(b); mb != mod_s_vals.end()) {
                const GpuOpId noid = clone_gpu_op_fresh(ir, ir.ops[soid], fop.body, vmap);
                mod_s_vals[ir.ops[noid].as<GpuIntElemOp>().output] = (ma->second + mb->second) % S;
                new_body.push_back(noid);
                continue;
              }
            }
          }
          new_body.push_back(clone_gpu_op_fresh(ir, ir.ops[soid], fop.body, vmap));
        }
        cur_iter = last_yield;
      }

      const GpuOpId yoid = static_cast<GpuOpId>(ir.ops.size());
      ir.ops.push_back(GpuOp{yoid, fop.body, false, GpuYieldOp{cur_iter}});
      new_body.push_back(yoid);
      for (GpuOpId soid : orig_ops) ir.ops[soid].erased = true;
      ir.regions[fop.body].ops = std::move(new_body);
      ir.ops[foid].as<GpuForOp>().step = static_cast<int32_t>(unroll_step);
      changed = true;
    }

    return changed;
  }
};

}  // namespace

std::unique_ptr<IGpuPass> make_gpu_loop_unroll_pass() {
  return std::make_unique<GpuLoopUnrollPass>();
}

}  // namespace tileir::cuda
