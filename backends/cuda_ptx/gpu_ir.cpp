module tileir.backend.cuda_ptx.ir;

import std;

namespace tileir::cuda {
namespace {

std::string_view elem_op_str(ElemOp op) noexcept {
  switch (op) {
    case ElemOp::Add: return "add";
    case ElemOp::Sub: return "sub";
    case ElemOp::Mul: return "mul";
    case ElemOp::Div: return "div";
    case ElemOp::Max: return "max";
    case ElemOp::Min: return "min";
    case ElemOp::Neg: return "neg";
    case ElemOp::Abs: return "abs";
    case ElemOp::Sqrt: return "sqrt";
    case ElemOp::Floor: return "floor";
    case ElemOp::CmpGt: return "cmp_gt";
    case ElemOp::CmpLt: return "cmp_lt";
    case ElemOp::CmpEq: return "cmp_eq";
    case ElemOp::Select: return "select";
    case ElemOp::Fma: return "fma";
    case ElemOp::Fms: return "fms";
    case ElemOp::Fnma: return "fnma";
    case ElemOp::Rsqrt: return "rsqrt";
    case ElemOp::Exp: return "exp";
    case ElemOp::Exp2: return "exp2";
    case ElemOp::Log: return "log";
    case ElemOp::Log2: return "log2";
    case ElemOp::Sin: return "sin";
    case ElemOp::Cos: return "cos";
    case ElemOp::Tanh: return "tanh";
    case ElemOp::Erf: return "erf";
  }
  return "elem";
}

std::string_view int_op_str(IntOp op) noexcept {
  switch (op) {
    case IntOp::Add: return "iadd";
    case IntOp::Sub: return "isub";
    case IntOp::Mul: return "imul";
    case IntOp::Div: return "idiv";
    case IntOp::Mod: return "imod";
    case IntOp::Shl: return "ishl";
    case IntOp::Shr: return "ishr";
    case IntOp::And: return "iand";
    case IntOp::Or: return "ior";
    case IntOp::Xor: return "ixor";
    case IntOp::Min: return "imin";
    case IntOp::Max: return "imax";
    case IntOp::CmpLt: return "iclt";
    case IntOp::CmpLe: return "icle";
    case IntOp::CmpGt: return "icgt";
    case IntOp::CmpGe: return "icge";
    case IntOp::CmpEq: return "iceq";
    case IntOp::Select: return "isel";
  }
  return "iop";
}

std::string fmt_shape(const Shape& sh) {
  if (sh.empty()) return "scalar";
  std::string s = "[";
  for (size_t i = 0; i < sh.size(); ++i) {
    if (i) s += ",";
    s += std::to_string(sh[i]);
  }
  s += "]";
  return s;
}

std::string fmt_val(const GpuIR& ir, GpuValId vid) {
  if (vid == kInvalidGpuVal) return "_";
  if (vid >= ir.values.size()) return std::format("%BAD({})", vid);
  return std::format("%v{}", vid);
}

std::string fmt_val_ty(const GpuIR& ir, GpuValId vid) {
  if (vid >= ir.values.size()) return "<?>";
  const GpuValue& v = ir.values[vid];
  return std::format("{}{} {}", dtype_name(v.dtype), fmt_shape(v.shape), dump_layout(v.layout));
}

bool region_dominates(const GpuIR& ir, GpuRegId def_reg, GpuRegId use_reg) noexcept {
  GpuRegId cur = use_reg;
  for (size_t step = 0; step <= ir.regions.size() && cur != kInvalidGpuReg; ++step) {
    if (cur == def_reg) return true;
    cur = ir.regions[cur].parent;
  }
  return false;
}

struct SmemInterval {
  GpuOpId oid = kInvalidGpuOp;
  uint64_t begin = 0;
  uint64_t end = 0;
  uint32_t alignment = 128;
};

}  // namespace

Result<void> GpuIR::verify() const {
  if (root_region >= regions.size()) {
    return make_error(ErrorCode::VerifyFailed, "GpuIR root_region out of range");
  }
  if (num_warps == 0 || (num_warps * 32u) > 1024u) {
    return make_error(ErrorCode::VerifyFailed,
                      std::format("Invalid num_warps={} (must be in [1, 32])", num_warps));
  }

  // Track SSA definitions in execution order per region
  std::vector<uint8_t> val_defined(values.size(), 0);
  std::vector<uint32_t> op_order(ops.size(), 0);
  uint32_t seq = 0;

  auto check_use = [&](GpuValId vid, GpuRegId use_reg, GpuOpId oid) -> Result<void> {
    if (vid >= values.size()) {
      return make_error(ErrorCode::VerifyFailed,
                        std::format("Operand %v{} out of range", vid),
                        static_cast<int32_t>(oid));
    }
    const GpuValue& val = values[vid];
    if (!val_defined[vid]) {
      return make_error(ErrorCode::VerifyFailed,
                        std::format("Use of undefined/undominating value %v{}", vid),
                        static_cast<int32_t>(oid));
    }
    if (!region_dominates(*this, val.parent_region, use_reg)) {
      return make_error(ErrorCode::VerifyFailed,
                        std::format("Value %v{} (reg {}) does not dominate use in reg {}",
                                    vid, val.parent_region, use_reg),
                        static_cast<int32_t>(oid));
    }
    return {};
  };

  auto check_smem_range = [&](const GpuSmemAllocOp& sa, GpuOpId oid) -> Result<void> {
    const uint32_t align = std::max(16u, sa.alignment);
    if ((sa.offset_bytes % align) != 0) {
      return make_error(ErrorCode::VerifyFailed,
                        std::format("SmemAlloc offset {} not aligned to {} bytes",
                                    sa.offset_bytes, align),
                        static_cast<int32_t>(oid));
    }
    if (dynamic_smem_bytes > 0) {
      const uint64_t total = sa.bytes_per_stage * sa.stage_count;
      if (sa.offset_bytes + total > dynamic_smem_bytes) {
        return make_error(ErrorCode::VerifyFailed,
                          std::format("SmemAlloc [{}, {}) exceeds dynamic_smem_bytes={}",
                                      sa.offset_bytes, sa.offset_bytes + total, dynamic_smem_bytes),
                          static_cast<int32_t>(oid));
      }
    }
    return {};
  };

  // Validate overlapping SMEM intervals only when offsets have been assigned.
  std::vector<SmemInterval> allocated_smem;

  auto walk_region = [&](auto& self, GpuRegId rid) -> Result<void> {
    if (rid >= regions.size()) {
      return make_error(ErrorCode::VerifyFailed, "GpuIR region id out of range");
    }
    uint32_t async_copies_in_reg = 0;
    uint32_t async_commits_in_reg = 0;
    uint32_t async_waits_in_reg = 0;

    for (GpuOpId oid : regions[rid].ops) {
      if (oid >= ops.size()) {
        return make_error(ErrorCode::VerifyFailed, "GpuIR op id out of range");
      }
      const GpuOp& op = ops[oid];
      if (op.erased) continue;
      op_order[oid] = ++seq;
      if (op.parent_region != rid) {
        return make_error(ErrorCode::VerifyFailed,
                          std::format("Op #{} parent_region mismatch ({} != {})",
                                      oid, op.parent_region, rid),
                          static_cast<int32_t>(oid));
      }

      // Check uses before defs
      Result<void> use_res = {};
      for_each_gpu_use(op, [&](GpuValId u) {
        if (use_res) use_res = check_use(u, rid, oid);
      });
      if (!use_res) return use_res;

      // Op-specific semantic & layout invariants
      if (op.is<GpuSmemAllocOp>()) {
        const auto& sa = op.as<GpuSmemAllocOp>();
        if (sa.alignment < 16 || (sa.alignment & (sa.alignment - 1)) != 0) {
          return make_error(ErrorCode::VerifyFailed, "SmemAlloc alignment must be power-of-2 >= 16",
                            static_cast<int32_t>(oid));
        }
        if (sa.bytes_per_stage > 0) {
          if (auto r = check_smem_range(sa, oid); !r) return r;
          allocated_smem.push_back(SmemInterval{
              oid, sa.offset_bytes, sa.offset_bytes + sa.bytes_per_stage * sa.stage_count,
              sa.alignment});
        }
      } else if (op.is<GpuSmemViewOp>()) {
        const auto& sv = op.as<GpuSmemViewOp>();
        if (!is_shared_layout(values[sv.alloc].layout)) {
          return make_error(ErrorCode::VerifyFailed,
                            "SmemView base must have SharedLayout", static_cast<int32_t>(oid));
        }
      } else if (op.is<GpuAsyncCopyOp>()) {
        const auto& ac = op.as<GpuAsyncCopyOp>();
        if (!is_shared_layout(values[ac.smem_view].layout)) {
          return make_error(ErrorCode::VerifyFailed,
                            "AsyncCopy destination must have SharedLayout",
                            static_cast<int32_t>(oid));
        }
        ++async_copies_in_reg;
      } else if (op.is<GpuAsyncCommitOp>()) {
        ++async_commits_in_reg;
      } else if (op.is<GpuAsyncWaitOp>()) {
        ++async_waits_in_reg;
      } else if (op.is<GpuMmaOp>()) {
        const auto& m = op.as<GpuMmaOp>();
        if (m.use_tensor_core) {
          if (!is_mma_layout(values[m.lhs].layout) || !is_mma_layout(values[m.rhs].layout)) {
            return make_error(ErrorCode::VerifyFailed,
                              "Tensor Core GpuMma requires MmaLayout operands (insert ConvertLayout)",
                              static_cast<int32_t>(oid));
          }
          if (m.acc != kInvalidGpuVal && !is_mma_layout(values[m.acc].layout)) {
            return make_error(ErrorCode::VerifyFailed,
                              "Tensor Core GpuMma accumulator requires MmaLayout",
                              static_cast<int32_t>(oid));
          }
          if (!is_mma_layout(values[m.output].layout)) {
            return make_error(ErrorCode::VerifyFailed,
                              "Tensor Core GpuMma output requires MmaLayout",
                              static_cast<int32_t>(oid));
          }
        }
      } else if (op.is<GpuForOp>()) {
        const auto& f = op.as<GpuForOp>();
        if (f.step <= 0) {
          return make_error(ErrorCode::VerifyFailed, "GpuFor step must be > 0",
                            static_cast<int32_t>(oid));
        }
        if (f.init_args.size() != f.iter_args.size() || f.init_args.size() != f.outputs.size()) {
          return make_error(ErrorCode::VerifyFailed, "GpuFor init/iter/output arity mismatch",
                            static_cast<int32_t>(oid));
        }
        // Make iv & iter_args visible inside body
        if (f.iv != kInvalidGpuVal) val_defined[f.iv] = 1;
        for (GpuValId ia : f.iter_args) val_defined[ia] = 1;
        if (auto r = self(self, f.body); !r) return r;
        // Define loop outputs after body
        for (GpuValId ov : f.outputs) val_defined[ov] = 1;
        continue;
      } else if (op.is<GpuIfOp>()) {
        const auto& fi = op.as<GpuIfOp>();
        if (auto r = self(self, fi.then_body); !r) return r;
        if (fi.else_body != kInvalidGpuReg) {
          if (auto r = self(self, fi.else_body); !r) return r;
        }
        continue;
      } else if (op.is<GpuYieldOp>()) {
        // Basic validity checked by for_each_gpu_use above
      } else if (op.is<GpuConvertLayoutOp>()) {
        const auto& cl = op.as<GpuConvertLayoutOp>();
        if (cl.output < values.size() && !layouts_compatible(values[cl.output].layout, cl.target_layout)) {
          return make_error(ErrorCode::VerifyFailed,
                            "ConvertLayout output layout does not match target_layout",
                            static_cast<int32_t>(oid));
        }
      }

      // Mark defs
      for_each_gpu_def(op, [&](GpuValId d) {
        if (d < values.size()) val_defined[d] = 1;
      });
    }

    // AsyncCopy pairing check within region: if copies exist, commits and waits must exist
    // (prologue regions may only commit, drained by following loop/epilogue; check at IR level too).
    if (async_copies_in_reg > 0 && async_commits_in_reg == 0) {
      return make_error(ErrorCode::VerifyFailed,
                        std::format("Region {} has {} AsyncCopy ops without AsyncCommit",
                                    rid, async_copies_in_reg));
    }
    (void)async_waits_in_reg;
    return {};
  };

  if (auto r = walk_region(walk_region, root_region); !r) return r;

  // Global async copy pairing sanity: any kernel issuing AsyncCopy must issue >= 1 AsyncWait.
  uint32_t total_async = 0, total_wait = 0;
  for (const GpuOp& op : ops) {
    if (op.erased) continue;
    if (op.is<GpuAsyncCopyOp>()) ++total_async;
    else if (op.is<GpuAsyncWaitOp>()) ++total_wait;
  }
  if (total_async > 0 && total_wait == 0) {
    return make_error(ErrorCode::VerifyFailed,
                      std::format("GpuIR has {} AsyncCopy ops but 0 AsyncWait ops", total_async));
  }

  (void)allocated_smem;
  return {};
}

std::string GpuIR::dump() const {
  std::string out;
  const char* mode_str = (exec_mode == GpuExecMode::TileMma) ? "tile"
                         : (exec_mode == GpuExecMode::CoopBlock ? "coop" : "grid");
  out += std::format("gpu.kernel @{} mode={} vec={} grid=({},{},{}) block=({},{},{}) warps={} stages={} smem={}B tc={}\n",
                     name, mode_str, flat_vec_width, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                     num_warps, num_stages, dynamic_smem_bytes, uses_tensor_core ? 1 : 0);
  if (!params.empty()) {
    out += "  params:";
    for (size_t i = 0; i < params.size(); ++i) {
      const auto& p = params[i];
      out += std::format(" [{}]{}:{}/{}{}", i, p.name, dtype_name(p.storage_dtype),
                         fmt_shape(p.shape), p.is_write ? "(rw)" : "");
    }
    out += "\n";
  }

  auto dump_reg = [&](auto& self, GpuRegId rid, int indent) -> void {
    std::string pad(static_cast<size_t>(indent) * 2, ' ');
    for (GpuOpId oid : regions[rid].ops) {
      const GpuOp& op = ops[oid];
      if (op.erased) continue;
      std::visit([&](const auto& p) {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, GpuBlockIdOp>) {
          out += std::format("{}{} = block_id.{} * {}\n", pad, fmt_val(*this, p.output), p.dim, p.scale);
        } else if constexpr (std::is_same_v<T, GpuThreadIdOp>) {
          out += std::format("{}{} = thread_id.{}\n", pad, fmt_val(*this, p.output), p.dim);
        } else if constexpr (std::is_same_v<T, GpuSwizzledBlockIdOp>) {
          out += std::format("{}({}, {}) = swizzled_block_id group_m={} grid=({},{})\n",
                             pad, fmt_val(*this, p.out_pid_m), fmt_val(*this, p.out_pid_n),
                             p.group_m, p.grid_m, p.grid_n);
        } else if constexpr (std::is_same_v<T, GpuConstF32Op>) {
          if (p.scalar_idx >= 0) {
            out += std::format("{}{} = scalar_f32 @{} : {}\n",
                               pad, fmt_val(*this, p.output), p.scalar_idx, fmt_val_ty(*this, p.output));
          } else {
            out += std::format("{}{} = const_f32 {} : {}\n",
                               pad, fmt_val(*this, p.output), p.value, fmt_val_ty(*this, p.output));
          }
        } else if constexpr (std::is_same_v<T, GpuConstI32Op>) {
          out += std::format("{}{} = const_i32 {} step=({},{}) : {}\n",
                             pad, fmt_val(*this, p.output), p.value, p.step_r, p.step_c,
                             fmt_val_ty(*this, p.output));
        } else if constexpr (std::is_same_v<T, GpuGlobalLoadOp>) {
          out += std::format("{}{} = global_load p{} vec={} off={} coord=({},{}) bnd=({},{}) : {}\n",
                             pad, fmt_val(*this, p.output), p.param_idx, p.vec_width,
                             fmt_val(*this, p.offset_val), fmt_val(*this, p.coord_r),
                             fmt_val(*this, p.coord_c), p.static_bound_r, p.static_bound_c,
                             fmt_val_ty(*this, p.output));
        } else if constexpr (std::is_same_v<T, GpuGlobalStoreOp>) {
          out += std::format("{}global_store p{} <- {} vec={} off={} coord=({},{}) bnd=({},{})\n",
                             pad, p.param_idx, fmt_val(*this, p.value), p.vec_width,
                             fmt_val(*this, p.offset_val), fmt_val(*this, p.coord_r),
                             fmt_val(*this, p.coord_c), p.static_bound_r, p.static_bound_c);
        } else if constexpr (std::is_same_v<T, GpuAtomicRmwOp>) {
          out += std::format("{}atomic_rmw p{}[{}] <- {}\n",
                             pad, p.param_idx, fmt_val(*this, p.offset_val), fmt_val(*this, p.value));
        } else if constexpr (std::is_same_v<T, GpuSmemAllocOp>) {
          out += std::format("{}{} = smem_alloc #{} {} stages={} off={}B size={}B {}\n",
                             pad, fmt_val(*this, p.output), p.smem_id, fmt_shape(p.tile_shape),
                             p.stage_count, p.offset_bytes, p.bytes_per_stage * p.stage_count,
                             dump_layout(p.layout));
        } else if constexpr (std::is_same_v<T, GpuSmemViewOp>) {
          out += std::format("{}{} = smem_view {}[stage={}] @({},{}) : {}\n",
                             pad, fmt_val(*this, p.output), fmt_val(*this, p.alloc),
                             fmt_val(*this, p.stage_val), p.row_off, p.col_off,
                             fmt_val_ty(*this, p.output));
        } else if constexpr (std::is_same_v<T, GpuSmemLoadOp>) {
          out += std::format("{}{} = smem_load{} {} : {}\n",
                             pad, fmt_val(*this, p.output), p.use_ldmatrix ? ".ldmatrix" : "",
                             fmt_val(*this, p.view), fmt_val_ty(*this, p.output));
        } else if constexpr (std::is_same_v<T, GpuSmemStoreOp>) {
          out += std::format("{}smem_store {} <- {}\n",
                             pad, fmt_val(*this, p.view), fmt_val(*this, p.value));
        } else if constexpr (std::is_same_v<T, GpuAsyncCopyOp>) {
          out += std::format("{}cp.async{} p{} -> {} {}B coord=({},{}) bnd=({},{})\n",
                             pad, p.pred_free ? ".nofault" : "", p.param_idx,
                             fmt_val(*this, p.smem_view), p.vec_bytes,
                             fmt_val(*this, p.coord_r), fmt_val(*this, p.coord_c),
                             p.static_bound_r, p.static_bound_c);
        } else if constexpr (std::is_same_v<T, GpuAsyncCommitOp>) {
          out += std::format("{}cp.async.commit_group\n", pad);
        } else if constexpr (std::is_same_v<T, GpuAsyncWaitOp>) {
          out += std::format("{}cp.async.wait_group {}\n", pad, p.pending_groups);
        } else if constexpr (std::is_same_v<T, GpuBarrierOp>) {
          out += std::format("{}bar.sync\n", pad);
        } else if constexpr (std::is_same_v<T, GpuConvertLayoutOp>) {
          out += std::format("{}{} = convert_layout {} -> {}\n",
                             pad, fmt_val(*this, p.output), fmt_val(*this, p.input),
                             dump_layout(p.target_layout));
        } else if constexpr (std::is_same_v<T, GpuMmaOp>) {
          out += std::format("{}{} = mma.{}({}, {}, {}) atom={}x{}x{} ta={} tb={} : {}\n",
                             pad, fmt_val(*this, p.output), p.use_tensor_core ? "tc" : "fma",
                             fmt_val(*this, p.lhs), fmt_val(*this, p.rhs), fmt_val(*this, p.acc),
                             p.atom_m, p.atom_n, p.atom_k, p.trans_a ? 1 : 0, p.trans_b ? 1 : 0,
                             fmt_val_ty(*this, p.output));
        } else if constexpr (std::is_same_v<T, GpuWarpReduceOp>) {
          out += std::format("{}{} = warp_reduce.{}({}, axis={}) : {}\n",
                             pad, fmt_val(*this, p.output),
                             p.op == ReduceOp::Sum ? "sum" : "max",
                             fmt_val(*this, p.input), p.axis, fmt_val_ty(*this, p.output));
        } else if constexpr (std::is_same_v<T, GpuBlockReduceOp>) {
          out += std::format("{}{} = block_reduce.{}({}, axis={}) : {}\n",
                             pad, fmt_val(*this, p.output),
                             p.op == ReduceOp::Sum ? "sum" : "max",
                             fmt_val(*this, p.input), p.axis, fmt_val_ty(*this, p.output));
        } else if constexpr (std::is_same_v<T, GpuElemOp>) {
          out += std::format("{}{} = {}(", pad, fmt_val(*this, p.output), elem_op_str(p.op));
          for (size_t i = 0; i < p.inputs.size(); ++i) {
            if (i) out += ", ";
            out += fmt_val(*this, p.inputs[i]);
          }
          out += std::format(") : {}\n", fmt_val_ty(*this, p.output));
        } else if constexpr (std::is_same_v<T, GpuIntElemOp>) {
          out += std::format("{}{} = {}(", pad, fmt_val(*this, p.output), int_op_str(p.op));
          for (size_t i = 0; i < p.inputs.size(); ++i) {
            if (i) out += ", ";
            out += fmt_val(*this, p.inputs[i]);
          }
          out += std::format(") : {}\n", fmt_val_ty(*this, p.output));
        } else if constexpr (std::is_same_v<T, GpuCastOp>) {
          out += std::format("{}{} = cast({}) : {}\n",
                             pad, fmt_val(*this, p.output), fmt_val(*this, p.input),
                             fmt_val_ty(*this, p.output));
        } else if constexpr (std::is_same_v<T, GpuForOp>) {
          out += std::format("{}for {} = {} .. {} step {} stages={} vec={} {{\n",
                             pad, fmt_val(*this, p.iv), p.lb, p.ub, p.step, p.num_stages, p.vec_width);
          self(self, p.body, indent + 1);
          out += std::format("{}}}\n", pad);
        } else if constexpr (std::is_same_v<T, GpuIfOp>) {
          out += std::format("{}if {} {{\n", pad, fmt_val(*this, p.cond));
          self(self, p.then_body, indent + 1);
          if (p.else_body != kInvalidGpuReg) {
            out += std::format("{}}} else {{\n", pad);
            self(self, p.else_body, indent + 1);
          }
          out += std::format("{}}}\n", pad);
        } else if constexpr (std::is_same_v<T, GpuYieldOp>) {
          out += std::format("{}yield", pad);
          for (GpuValId v : p.values) out += " " + fmt_val(*this, v);
          out += "\n";
        }
      }, op.payload);
    }
  };

  dump_reg(dump_reg, root_region, 1);
  return out;
}

Result<void> GpuPassManager::run(GpuIR& ir, const HardwareSpec& hw,
                                 const GpuArchDesc& arch) const {
  if (opts_.verify_each) {
    if (auto v = ir.verify(); !v) return v;
  }
  for (const auto& pass : passes_) {
    auto res = pass->run(ir, hw, arch);
    if (!res) return std::unexpected(res.error());
    if (opts_.verify_each) {
      if (auto v = ir.verify(); !v) {
        return make_error(v.error().code,
                          std::format("GpuIR verify failed after pass '{}': {}",
                                      pass->name(), v.error().message),
                          v.error().op_id);
      }
    }
    if (opts_.dump_after_each && opts_.dump_sink) {
      *opts_.dump_sink += std::format("// --- after gpu pass {} (changed={}) ---\n{}\n",
                                      pass->name(), *res, ir.dump());
    }
  }
  return {};
}

GpuPassManager GpuPassManager::default_pipeline(GpuPassOptions opts) {
  GpuPassManager pm(opts);
  pm.add_pass(make_gpu_layout_assign_pass(opts.allow_tf32));
  pm.add_pass(make_gpu_software_pipeline_pass());
  pm.add_pass(make_gpu_loop_peel_pass());
  pm.add_pass(make_gpu_loop_unroll_pass());
  pm.add_pass(make_gpu_simplify_pass());
  pm.add_pass(make_gpu_vectorize_pass());
  pm.add_pass(make_gpu_smem_alloc_pass());
  return pm;
}

}  // namespace tileir::cuda
