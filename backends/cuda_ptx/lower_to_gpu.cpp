module tileir.backend.cuda_ptx.ir;

import std;

namespace tileir::cuda {
namespace {

uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
  return (b == 0) ? 1u : ((a + b - 1u) / b);
}

DType common_storage_dtype_for_dot(const KernelIR& ir, const DotOpNode& d) noexcept {
  auto trace_storage = [&](ValId v) -> DType {
    if (v == kInvalidVal || v >= ir.values.size()) return DType::F32;
    const Value& val = ir.values[v];
    if (val.def_op != kInvalidOp && ir.ops[val.def_op].is<LoadOp>()) {
      const auto& lo = ir.ops[val.def_op].as<LoadOp>();
      if (lo.param_idx < ir.params.size()) return ir.params[lo.param_idx].storage_dtype;
    }
    return val.type.storage_dtype;
  };
  DType da = trace_storage(d.lhs);
  DType db = trace_storage(d.rhs);
  if (da == DType::BF16 && db == DType::BF16) return DType::BF16;
  if (da == DType::F16 && db == DType::F16) return DType::F16;
  return DType::F32;
}

bool has_any_dot(const KernelIR& ir) noexcept {
  for (const Op& op : ir.ops) {
    if (!op.erased && op.is<DotOpNode>()) return true;
  }
  return false;
}

bool has_any_reduce(const KernelIR& ir) noexcept {
  for (const Op& op : ir.ops) {
    if (!op.erased && op.is<ReduceOpNode>()) return true;
  }
  return false;
}

bool has_any_2d_tile(const KernelIR& ir) noexcept {
  for (const Value& v : ir.values) {
    if (v.type.is_tile() && shape_numel(v.type.shape) > 1) return true;
  }
  return false;
}

}  // namespace

Result<GpuIR> lower_kernel_to_gpu_ir(const KernelIR& ir, const HardwareSpec& hw) {
  GpuIR g;
  g.name = ir.name.empty() ? "tileir_kernel" : ir.name;
  g.params = ir.params;
  g.scalar_names = ir.scalar_names;
  g.schedule = ir.schedule;
  g.has_dot = has_any_dot(ir);
  g.has_reduce = has_any_reduce(ir);

  // Pick launch geometry from schedule (or clean hardware-derived defaults)
  if (ir.schedule.has_value()) {
    g.num_warps = std::clamp(ir.schedule->num_warps, 1u, 32u);
    g.num_stages = std::max(1u, ir.schedule->num_stages);
    g.group_m = std::max(1u, ir.schedule->group_m);
    g.block_m = ir.schedule->block_m > 0 ? ir.schedule->block_m : ir.schedule->tile_m;
    g.block_n = ir.schedule->block_n > 0 ? ir.schedule->block_n : ir.schedule->tile_n;
    g.block_k = ir.schedule->block_k > 0 ? ir.schedule->block_k : ir.schedule->tile_k;
    g.vec_width = std::clamp(ir.schedule->vec_width, 1u, 4u);
  } else {
    g.num_warps = g.has_dot ? 4u : (g.has_reduce ? 4u : 4u);
    g.num_stages = (g.has_dot && hw.has_async_copy) ? 3u : 1u;
    g.group_m = g.has_dot ? 8u : 1u;
    g.vec_width = 4u;
  }

  // Register-file headroom guard for 2D Dot tiles: keep per-thread accumulators <= 64
  // to avoid ptxas register spilling (independent of op name or precision).
  if (g.has_dot && g.block_m > 0 && g.block_n > 0) {
    while (g.num_warps < 8u &&
           (static_cast<uint64_t>(g.block_m) * g.block_n) >
               static_cast<uint64_t>(g.num_warps) * 32ull * 64ull) {
      g.num_warps *= 2u;
    }
  }

  // Locate root MapOp
  const MapOp* root_map = nullptr;
  for (OpId oid : ir.regions[ir.root_region].ops) {
    if (!ir.ops[oid].erased && ir.ops[oid].is<MapOp>()) {
      root_map = &ir.ops[oid].as<MapOp>();
      break;
    }
  }
  if (!root_map) {
    return make_error(ErrorCode::InvalidIR, "KernelIR has no top-level MapOp for GPU lowering");
  }

  g.launch_grid = root_map->grid;
  const bool tiled_mode = g.has_dot || g.has_reduce || has_any_2d_tile(ir);
  const uint32_t threads_per_block = g.num_warps * 32u;

  if (root_map->grid.size() == 1) {
    const uint32_t n = static_cast<uint32_t>(std::max(1, root_map->grid[0].max_val));
    if (tiled_mode) {
      g.grid_x = n;
      g.block_x = threads_per_block;
    } else {
      g.block_x = std::min(threads_per_block, std::max(32u, n));
      g.grid_x = ceil_div_u32(n, g.block_x * std::max(1u, g.vec_width));
    }
  } else if (root_map->grid.size() == 2) {
    const uint32_t gm = static_cast<uint32_t>(std::max(1, root_map->grid[0].max_val));
    const uint32_t gn = static_cast<uint32_t>(std::max(1, root_map->grid[1].max_val));
    if (tiled_mode) {
      g.grid_x = g.has_dot ? (gm * gn) : gn;
      g.grid_y = g.has_dot ? 1u : gm;
      g.block_x = threads_per_block;
    } else {
      g.grid_x = gn;
      g.grid_y = gm;
      g.block_x = std::min(threads_per_block, 128u);
    }
  } else if (root_map->grid.size() >= 3) {
    const uint32_t gb = static_cast<uint32_t>(std::max(1, root_map->grid[0].max_val));
    const uint32_t gm = static_cast<uint32_t>(std::max(1, root_map->grid[1].max_val));
    const uint32_t gn = static_cast<uint32_t>(std::max(1, root_map->grid[2].max_val));
    g.grid_z = gb;
    g.grid_x = g.has_dot ? (gm * gn) : gn;
    g.grid_y = g.has_dot ? 1u : gm;
    g.block_x = threads_per_block;
  }

  std::vector<GpuValId> val_map(ir.values.size(), kInvalidGpuVal);
  std::vector<GpuValId> loop_iv_stack;

  // For 2D/3D Dot grids, emit SwizzledBlockId up front for L2 cache locality.
  GpuValId swz_m = kInvalidGpuVal;
  GpuValId swz_n = kInvalidGpuVal;
  const int32_t spatial_rank = static_cast<int32_t>(root_map->grid.size());
  const bool use_swizzle_bid = g.has_dot && (spatial_rank == 2 || spatial_rank == 3);
  if (use_swizzle_bid) {
    const int32_t m_dim = (spatial_rank == 3) ? 1 : 0;
    const uint32_t gm = static_cast<uint32_t>(std::max(1, root_map->grid[m_dim].max_val));
    const uint32_t gn = static_cast<uint32_t>(std::max(1, root_map->grid[m_dim + 1].max_val));
    GpuOpId oid = static_cast<GpuOpId>(g.ops.size());
    swz_m = g.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, oid, g.root_region);
    swz_n = g.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, oid, g.root_region);
    g.append_op(g.root_region, GpuSwizzledBlockIdOp{g.group_m, gm, gn, swz_m, swz_n});
  }

  auto map_val = [&](ValId v) -> GpuValId {
    if (v == kInvalidVal || v >= val_map.size()) return kInvalidGpuVal;
    return val_map[v];
  };

  auto lower_region = [&](auto& self, RegionId src_reg, GpuRegId dst_reg) -> Result<void> {
    for (OpId oid : ir.regions[src_reg].ops) {
      const Op& op = ir.ops[oid];
      if (op.erased) continue;

      if (op.is<AllocOp>()) {
        continue;
      } else if (op.is<BarrierOp>()) {
        g.append_op(dst_reg, GpuBarrierOp{op.as<BarrierOp>().scope});
      } else if (op.is<IndexOp>()) {
        const auto& idx = op.as<IndexOp>();
        if (idx.dim_idx >= spatial_rank) {
          const int32_t depth = idx.dim_idx - spatial_rank;
          GpuValId iv = (depth >= 0 && static_cast<size_t>(depth) < loop_iv_stack.size())
                            ? loop_iv_stack[depth]
                            : kInvalidGpuVal;
          if (iv == kInvalidGpuVal) {
            return make_error(ErrorCode::InvalidIR, "Loop IndexOp outside matching ForOp",
                              static_cast<int32_t>(oid));
          }
          if (idx.scale == 1) {
            val_map[idx.output] = iv;
          } else {
            GpuOpId cid = static_cast<GpuOpId>(g.ops.size());
            GpuValId sc = g.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, cid, dst_reg);
            g.append_op(dst_reg, GpuConstI32Op{idx.scale, -1, {}, 0, 0, sc});
            GpuOpId mid = static_cast<GpuOpId>(g.ops.size());
            GpuValId mv = g.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, mid, dst_reg);
            g.append_op(dst_reg, GpuIntElemOp{IntOp::Mul, {iv, sc}, mv});
            val_map[idx.output] = mv;
          }
        } else if (use_swizzle_bid && (idx.dim_idx == spatial_rank - 2 || idx.dim_idx == spatial_rank - 1)) {
          GpuValId base_pid = (idx.dim_idx == spatial_rank - 2) ? swz_m : swz_n;
          if (idx.scale == 1) {
            val_map[idx.output] = base_pid;
          } else {
            GpuOpId cid = static_cast<GpuOpId>(g.ops.size());
            GpuValId sc = g.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, cid, dst_reg);
            g.append_op(dst_reg, GpuConstI32Op{idx.scale, -1, {}, 0, 0, sc});
            GpuOpId mid = static_cast<GpuOpId>(g.ops.size());
            GpuValId mv = g.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, mid, dst_reg);
            g.append_op(dst_reg, GpuIntElemOp{IntOp::Mul, {base_pid, sc}, mv});
            val_map[idx.output] = mv;
          }
        } else {
          // Map dim -> GPU blockId axis (batch -> z, row -> y, col -> x)
          uint32_t gpu_dim = 0;
          if (spatial_rank == 1) gpu_dim = 0;
          else if (spatial_rank == 2) gpu_dim = (idx.dim_idx == 0) ? 1u : 0u;
          else gpu_dim = (idx.dim_idx == 0) ? 2u : (idx.dim_idx == 1 ? 1u : 0u);
          GpuOpId goid = static_cast<GpuOpId>(g.ops.size());
          GpuValId gv = g.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, goid, dst_reg);
          g.append_op(dst_reg, GpuBlockIdOp{gpu_dim, idx.scale, idx.dim_idx, gv});
          val_map[idx.output] = gv;
        }
      } else if (op.is<ConstF32Op>()) {
        const auto& c = op.as<ConstF32Op>();
        const auto& ty = ir.values[c.output].type;
        GpuOpId goid = static_cast<GpuOpId>(g.ops.size());
        GpuLayout lay = ty.is_tile() ? GpuLayout{make_blocked_layout(ty.shape[0], ty.shape[1], g.num_warps, g.has_dot ? 1u : g.vec_width)}
                                     : GpuLayout{ScalarLayout{true}};
        GpuValId gv = g.create_value(ty.dtype, ty.storage_dtype, ty.shape, lay, goid, dst_reg);
        g.append_op(dst_reg, GpuConstF32Op{c.value, c.scalar_idx, c.tile_shape, gv});
        val_map[c.output] = gv;
      } else if (op.is<ConstI32Op>()) {
        const auto& c = op.as<ConstI32Op>();
        const auto& ty = ir.values[c.output].type;
        GpuOpId goid = static_cast<GpuOpId>(g.ops.size());
        GpuLayout lay = ty.is_tile() ? GpuLayout{make_blocked_layout(ty.shape[0], ty.shape[1], g.num_warps, 1)}
                                     : GpuLayout{ScalarLayout{true}};
        GpuValId gv = g.create_value(ty.dtype, ty.storage_dtype, ty.shape, lay, goid, dst_reg);
        g.append_op(dst_reg, GpuConstI32Op{c.value, c.scalar_idx, c.tile_shape, c.step_r, c.step_c, gv});
        val_map[c.output] = gv;
      } else if (op.is<LoadOp>()) {
        const auto& lo = op.as<LoadOp>();
        const auto& ty = ir.values[lo.output].type;
        const DType sdt = (lo.param_idx < ir.params.size()) ? ir.params[lo.param_idx].storage_dtype : ty.storage_dtype;
        const uint32_t eb = static_cast<uint32_t>(dtype_bytes(sdt));
        const uint32_t vw = lo.tile_shape.size() == 2
                                ? (g.has_dot ? 1u : std::min<uint32_t>(16u / eb, static_cast<uint32_t>(std::max(1, lo.tile_shape[1]))))
                                : 1u;
        GpuLayout lay = lo.tile_shape.size() == 2
                            ? GpuLayout{make_blocked_layout(lo.tile_shape[0], lo.tile_shape[1], g.num_warps, vw)}
                            : GpuLayout{ScalarLayout{false}};
        GpuOpId goid = static_cast<GpuOpId>(g.ops.size());
        GpuValId gv = g.create_value(ty.dtype, sdt, ty.shape, lay, goid, dst_reg);
        GpuGlobalLoadOp glo;
        glo.param_idx = lo.param_idx;
        glo.tile_shape = lo.tile_shape;
        glo.strides = lo.strides;
        glo.offset_val = map_val(lo.offset_val);
        glo.coord_r = map_val(lo.coord_r);
        glo.coord_c = map_val(lo.coord_c);
        glo.bound_r = map_val(lo.bound_r);
        glo.bound_c = map_val(lo.bound_c);
        glo.mask_val = map_val(lo.mask_val);
        glo.pad_val = map_val(lo.pad_val);
        glo.static_bound_r = lo.static_bound_r;
        glo.static_bound_c = lo.static_bound_c;
        glo.vec_width = std::max(1u, vw);
        glo.coord_addr = lo.coord_addr;
        glo.output = gv;
        g.append_op(dst_reg, std::move(glo));
        val_map[lo.output] = gv;
      } else if (op.is<StoreOp>()) {
        const auto& so = op.as<StoreOp>();
        const DType sdt = (so.param_idx < ir.params.size()) ? ir.params[so.param_idx].storage_dtype : DType::F32;
        const uint32_t eb = static_cast<uint32_t>(dtype_bytes(sdt));
        const uint32_t vw = so.tile_shape.size() == 2
                                ? (g.has_dot ? 1u : std::min<uint32_t>(16u / eb, static_cast<uint32_t>(std::max(1, so.tile_shape[1]))))
                                : 1u;
        GpuGlobalStoreOp gso;
        gso.param_idx = so.param_idx;
        gso.value = map_val(so.value);
        gso.tile_shape = so.tile_shape;
        gso.strides = so.strides;
        gso.offset_val = map_val(so.offset_val);
        gso.coord_r = map_val(so.coord_r);
        gso.coord_c = map_val(so.coord_c);
        gso.bound_r = map_val(so.bound_r);
        gso.bound_c = map_val(so.bound_c);
        gso.mask_val = map_val(so.mask_val);
        gso.static_bound_r = so.static_bound_r;
        gso.static_bound_c = so.static_bound_c;
        gso.vec_width = std::max(1u, vw);
        gso.coord_addr = so.coord_addr;
        g.append_op(dst_reg, std::move(gso));
      } else if (op.is<AtomicRmwOp>()) {
        const auto& ar = op.as<AtomicRmwOp>();
        g.append_op(dst_reg, GpuAtomicRmwOp{
            ar.op, ar.param_idx, map_val(ar.offset_val), map_val(ar.value), map_val(ar.mask_val)});
      } else if (op.is<ElemOpNode>()) {
        const auto& e = op.as<ElemOpNode>();
        const auto& ty = ir.values[e.output].type;
        GpuLayout lay = ty.is_tile()
                            ? GpuLayout{make_blocked_layout(ty.shape[0], ty.shape[1], g.num_warps,
                                                            g.has_dot ? 1u : g.vec_width)}
                            : GpuLayout{ScalarLayout{false}};
        GpuOpId goid = static_cast<GpuOpId>(g.ops.size());
        GpuValId gv = g.create_value(ty.dtype, ty.storage_dtype, ty.shape, lay, goid, dst_reg);
        GpuElemOp ge;
        ge.op = e.op;
        for (ValId iv : e.inputs) ge.inputs.push_back(map_val(iv));
        ge.output = gv;
        g.append_op(dst_reg, std::move(ge));
        val_map[e.output] = gv;
      } else if (op.is<IntElemOpNode>()) {
        const auto& e = op.as<IntElemOpNode>();
        const auto& ty = ir.values[e.output].type;
        GpuLayout lay = ty.is_tile()
                            ? GpuLayout{make_blocked_layout(ty.shape[0], ty.shape[1], g.num_warps, 1)}
                            : GpuLayout{ScalarLayout{false}};
        GpuOpId goid = static_cast<GpuOpId>(g.ops.size());
        GpuValId gv = g.create_value(ty.dtype, ty.storage_dtype, ty.shape, lay, goid, dst_reg);
        GpuIntElemOp ge;
        ge.op = e.op;
        for (ValId iv : e.inputs) ge.inputs.push_back(map_val(iv));
        ge.output = gv;
        g.append_op(dst_reg, std::move(ge));
        val_map[e.output] = gv;
      } else if (op.is<CastOpNode>()) {
        const auto& c = op.as<CastOpNode>();
        const auto& ty = ir.values[c.output].type;
        GpuLayout lay = ty.is_tile()
                            ? GpuLayout{make_blocked_layout(ty.shape[0], ty.shape[1], g.num_warps, 1)}
                            : GpuLayout{ScalarLayout{false}};
        GpuOpId goid = static_cast<GpuOpId>(g.ops.size());
        GpuValId gv = g.create_value(ty.dtype, ty.storage_dtype, ty.shape, lay, goid, dst_reg);
        g.append_op(dst_reg, GpuCastOp{c.op, map_val(c.input), gv});
        val_map[c.output] = gv;
      } else if (op.is<ReduceOpNode>()) {
        const auto& r = op.as<ReduceOpNode>();
        const auto& ty = ir.values[r.output].type;
        GpuOpId goid = static_cast<GpuOpId>(g.ops.size());
        GpuLayout lay = ty.is_tile()
                            ? GpuLayout{make_blocked_layout(ty.shape[0], ty.shape[1], g.num_warps, 1)}
                            : GpuLayout{ScalarLayout{true}};
        GpuValId gv = g.create_value(ty.dtype, ty.storage_dtype, ty.shape, lay, goid, dst_reg);
        if (g.num_warps == 1) {
          g.append_op(dst_reg, GpuWarpReduceOp{r.op, map_val(r.input), r.axis, gv});
        } else {
          g.append_op(dst_reg, GpuBlockReduceOp{r.op, map_val(r.input), r.axis, gv});
        }
        val_map[r.output] = gv;
      } else if (op.is<DotOpNode>()) {
        const auto& d = op.as<DotOpNode>();
        const auto& ty = ir.values[d.output].type;
        const DType op_dt = common_storage_dtype_for_dot(ir, d);
        GpuOpId goid = static_cast<GpuOpId>(g.ops.size());
        GpuLayout lay = make_blocked_layout(ty.shape[0], ty.shape[1], g.num_warps, 1);
        GpuValId gv = g.create_value(ty.dtype, ty.storage_dtype, ty.shape, lay, goid, dst_reg);
        GpuMmaOp m;
        m.lhs = map_val(d.lhs);
        m.rhs = map_val(d.rhs);
        m.acc = map_val(d.acc);
        m.trans_a = d.trans_a;
        m.trans_b = d.trans_b;
        m.atom_m = 16;
        m.atom_n = 8;
        m.atom_k = (op_dt == DType::F32) ? 8u : 16u;
        m.use_tensor_core = false;  // decided by LayoutAssignPass
        m.operand_dtype = op_dt;
        m.output = gv;
        g.append_op(dst_reg, std::move(m));
        val_map[d.output] = gv;
      } else if (op.is<ForOp>()) {
        const auto& f = op.as<ForOp>();
        GpuRegId body = g.create_region(dst_reg);
        GpuOpId foid = static_cast<GpuOpId>(g.ops.size());
        GpuForOp gf;
        gf.lb = f.lb;
        gf.ub = f.ub;
        gf.step = std::max(1, f.step);
        gf.ub_val = map_val(f.ub_val);
        gf.num_stages = 1;
        gf.body = body;
        gf.iv = g.create_value(DType::Index, DType::Index, {1}, ScalarLayout{true}, foid, body);
        for (ValId init_v : f.init_args) {
          gf.init_args.push_back(map_val(init_v));
        }
        for (size_t i = 0; i < f.iter_args.size(); ++i) {
          const auto& ty = ir.values[f.iter_args[i]].type;
          const GpuLayout lay = g.values[gf.init_args[i]].layout;
          GpuValId ia = g.create_value(ty.dtype, ty.storage_dtype, ty.shape, lay, foid, body);
          GpuValId ov = g.create_value(ty.dtype, ty.storage_dtype, ty.shape, lay, foid, dst_reg);
          gf.iter_args.push_back(ia);
          gf.outputs.push_back(ov);
          val_map[f.iter_args[i]] = ia;
          val_map[f.outputs[i]] = ov;
        }
        g.append_op(dst_reg, std::move(gf));
        loop_iv_stack.push_back(g.ops[foid].as<GpuForOp>().iv);
        if (auto r = self(self, f.body, body); !r) return r;
        loop_iv_stack.pop_back();
      } else if (op.is<YieldOp>()) {
        GpuYieldOp gy;
        for (ValId v : op.as<YieldOp>().values) gy.values.push_back(map_val(v));
        g.append_op(dst_reg, std::move(gy));
      }
    }
    return {};
  };

  if (auto r = lower_region(lower_region, root_map->body, g.root_region); !r) return std::unexpected(r.error());
  if (auto v = g.verify(); !v) return std::unexpected(v.error());
  return g;
}

}  // namespace tileir::cuda
