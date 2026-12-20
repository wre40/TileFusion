module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;

namespace tileir::ujit_detail {

namespace {

bool is_32bit_gather_dtype(DType sdt) {
  return sdt == DType::F32 || sdt == DType::I32 || sdt == DType::Index;
}

bool region_supports_vec_inner(const KernelIR& ir, RegionId rid, size_t inner_dim,
                               const TargetProfile& target,
                               const std::vector<AffineStride>& val_strides) {
  for (OpId oid : ir.regions[rid].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    if (op.is<BarrierOp>() || op.is<AtomicRmwOp>() ||
        op.is<DotOpNode>() || op.is<ReduceOpNode>() || op.is<MapOp>()) {
      return false;
    }
    bool any_tile = false;
    for_each_def(op, [&](ValId v) { if (is_tile_val(ir, v)) any_tile = true; });
    for_each_use(op, [&](ValId v) { if (is_tile_val(ir, v)) any_tile = true; });
    if (any_tile) return false;

    if (op.is<ForOp>()) {
      const auto& p = op.as<ForOp>();
      if (p.ub_val != kInvalidVal && !val_strides[p.ub_val].is_uniform()) return false;
      for (ValId iv : p.iter_args) {
        if (is_tile_val(ir, iv)) return false;
      }
      if (!region_supports_vec_inner(ir, p.body, inner_dim, target, val_strides)) return false;
    } else if (op.is<IntElemOpNode>()) {
      const auto& p = op.as<IntElemOpNode>();
      if (p.op == IntOp::Div || p.op == IntOp::Mod) return false;
      if (p.op == IntOp::Shl || p.op == IntOp::Shr) {
        const Op& rhs_op = ir.ops[ir.values[p.inputs[1]].def_op];
        if (!rhs_op.is<ConstI32Op>() || rhs_op.as<ConstI32Op>().scalar_idx >= 0) return false;
      }
    } else if (op.is<LoadOp>()) {
      const auto& p = op.as<LoadOp>();
      if (p.bound_r != kInvalidVal || p.bound_c != kInvalidVal) return false;
      const DType sdt = ir.params[p.param_idx].storage_dtype;
      const bool has_mask = (p.mask_val != kInvalidVal);
      bool uniform_or_unit = false;
      if (p.offset_val != kInvalidVal) {
        const AffineStride s = val_strides[p.offset_val];
        uniform_or_unit = (s.is_uniform() || s.is_unit());
      } else {
        int32_t st = inner_dim < p.strides.size() ? p.strides[inner_dim] : 0;
        uniform_or_unit = (st == 0 || st == 1);
      }
      bool is_unit = false;
      if (p.offset_val != kInvalidVal) is_unit = val_strides[p.offset_val].is_unit();
      else is_unit = (inner_dim < p.strides.size() && p.strides[inner_dim] == 1);

      if (!has_mask && uniform_or_unit) {
        if (!can_vec_load_dtype(sdt, target.has_f16c)) return false;
      } else if (has_mask && is_unit && (target.has_avx2 || target.has_avx512) &&
                 is_32bit_gather_dtype(sdt)) {
        // Fast AVX2/AVX-512 contiguous masked load
      } else {
        if (!target.has_gather || !is_32bit_gather_dtype(sdt)) return false;
        if (p.offset_val == kInvalidVal && !uniform_or_unit) return false;
      }
    } else if (op.is<StoreOp>()) {
      const auto& p = op.as<StoreOp>();
      if (p.mask_val != kInvalidVal || p.bound_r != kInvalidVal || p.bound_c != kInvalidVal) {
        return false;
      }
      if (p.offset_val != kInvalidVal) {
        if (!val_strides[p.offset_val].is_unit()) return false;
      } else {
        int32_t st = inner_dim < p.strides.size() ? p.strides[inner_dim] : 0;
        if (st != 1) return false;
      }
      if (!can_vec_store_dtype(ir.params[p.param_idx].storage_dtype, target.has_f16c)) return false;
    }
  }
  return true;
}

bool region_needs_lane_iota(const KernelIR& ir, RegionId rid, size_t inner_dim) {
  for (OpId oid : ir.regions[rid].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    if (op.is<IndexOp>() && static_cast<size_t>(op.as<IndexOp>().dim_idx) == inner_dim) {
      return true;
    }
    if (op.is<LoadOp>()) {
      const auto& p = op.as<LoadOp>();
      if (p.mask_val != kInvalidVal && p.offset_val == kInvalidVal) return true;
    }
    if (op.is<ForOp>() && region_needs_lane_iota(ir, op.as<ForOp>().body, inner_dim)) {
      return true;
    }
  }
  return false;
}

bool region_has_for(const KernelIR& ir, RegionId rid) {
  for (OpId oid : ir.regions[rid].ops) {
    const Op& op = ir.ops[oid];
    if (!op.erased && op.is<ForOp>()) return true;
  }
  return false;
}

x86::Gp load_clamped_sym_bound(EmitCtx& ctx, int32_t sym_idx, int32_t max_val) {
  ujit::Vec tmp_f = ctx.simd.new_vec128();
  ctx.simd.v_loadu32_f32(tmp_f, x86::ptr(ctx.scalars_ptr, sym_idx * 4));
  x86::Gp b32 = ctx.simd.new_gp32();
  ctx.simd.s_cvt_trunc_f32_to_int(b32, tmp_f);
  x86::Gp b64 = ctx.simd.new_gp64("sym_bound");
  ctx.cc.movsxd(b64, b32);
  x86::Gp zero = ctx.simd.new_gp64(), cap = ctx.simd.new_gp64();
  ctx.simd.mov(zero, 0);
  ctx.simd.mov(cap, max_val);
  ctx.cc.cmp(b64, zero);
  ctx.cc.cmovl(b64, zero);
  ctx.cc.cmp(b64, cap);
  ctx.cc.cmovg(b64, cap);
  return b64;
}

void hoist_region_consts(EmitCtx& ctx, RegionId rid, std::vector<ujit::Vec>& hoisted, bool is_vec) {
  auto& simd = ctx.simd;
  for (OpId oid : ctx.ir.regions[rid].ops) {
    const Op& op = ctx.ir.ops[oid];
    if (op.erased) continue;
    if (op.is<ConstF32Op>()) {
      const auto& p = op.as<ConstF32Op>();
      if (is_tile_val(ctx.ir, p.output)) continue;
      if (p.scalar_idx >= 0) {
        ujit::Vec r = is_vec ? simd.new_vec() : simd.new_vec128();
        x86::Mem m = x86::ptr(ctx.scalars_ptr, p.scalar_idx * 4);
        if (is_vec) simd.v_broadcast_f32(r, m);
        else simd.v_loadu32_f32(r, m);
        hoisted[p.output] = r;
      } else {
        hoisted[p.output] = emit_const_f32_vec(simd, p.value, is_vec);
      }
    } else if (op.is<ConstI32Op>()) {
      const auto& p = op.as<ConstI32Op>();
      if (is_tile_val(ctx.ir, p.output)) continue;
      if (p.scalar_idx >= 0) {
        ujit::Vec r = is_vec ? simd.new_vec() : simd.new_vec128();
        ujit::Vec f = simd.new_vec128();
        simd.v_loadu32_f32(f, x86::ptr(ctx.scalars_ptr, p.scalar_idx * 4));
        x86::Gp g = simd.new_gp32();
        simd.s_cvt_trunc_f32_to_int(g, f);
        simd.s_mov_u32(r.xmm(), g);
        if (is_vec) simd.v_broadcast_u32(r, r.xmm());
        hoisted[p.output] = r;
      } else {
        hoisted[p.output] = emit_const_i32_vec(simd, p.value, is_vec);
      }
    } else if (op.is<ForOp>()) {
      hoist_region_consts(ctx, op.as<ForOp>().body, hoisted, is_vec);
    }
  }
}

}  // namespace

void emit_map_kernel(EmitCtx& ctx, const MapOp& op) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const size_t ndims = op.grid.size();
  const size_t inner = ndims - 1;
  const auto val_strides = analyze_region_strides(ctx.ir, op.body, inner);
  const bool can_vec = region_supports_vec_inner(ctx.ir, op.body, inner, ctx.target, val_strides);

  const size_t saved_ranges = ctx.loop_ranges.size();
  for (size_t d = 0; d < ndims; ++d) {
    if (!op.grid[d].is_symbolic() && op.grid[d].max_val > 0) {
      ctx.loop_ranges.push_back(LoopRange{true, 0, op.grid[d].max_val - 1});
    } else {
      ctx.loop_ranges.push_back(LoopRange{false, 0, 0});
    }
  }

  ujit::Vec lane_iota{};
  const ujit::Vec* lane_iota_ptr = nullptr;
  if (can_vec && region_needs_lane_iota(ctx.ir, op.body, inner)) {
    alignas(64) static constexpr int32_t kIota[16] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    x86::Mem iota_m = cc.new_const(asmjit::ConstPoolScope::kLocal, kIota,
                                   static_cast<size_t>(ctx.vl) * sizeof(int32_t));
    lane_iota = simd.new_vec("lane_iota");
    simd.v_loaduvec_u32(lane_iota, iota_m);
    lane_iota_ptr = &lane_iota;
  }

  if (ctx.has_blk_range && ctx.flatten_blk_01 && ndims >= 2) {
    x86::Gp flat_idx = simd.new_gp64("flat_blk");
    simd.mov(flat_idx, ctx.blk_begin);
    asmjit::Label l_fcond = cc.new_label();
    asmjit::Label l_fdone = cc.new_label();
    cc.bind(l_fcond);
    cc.cmp(flat_idx, ctx.blk_end);
    cc.jge(l_fdone);

    x86::Gp d0_gp = simd.new_gp64();
    x86::Gp d1_gp = simd.new_gp64();
    x86::Gp div_gp = simd.new_gp64();
    simd.mov(div_gp, ctx.blk_dim1);
    cc.mov(d0_gp, flat_idx);
    cc.cqo(d1_gp, d0_gp);
    cc.idiv(d1_gp, d0_gp, div_gp);

    std::vector<x86::Gp> indices(ndims);
    indices[0] = d0_gp;
    indices[1] = d1_gp;

    if (ndims >= 3 && !can_vec && !op.grid[inner].is_symbolic()) {
      std::vector<x86::Gp> bounds(ndims);
      std::vector<asmjit::Label> l_cond(ndims), l_done(ndims);
      for (size_t d = 2; d + 1 < ndims; ++d) {
        bounds[d] = op.grid[d].is_symbolic()
                        ? load_clamped_sym_bound(ctx, op.grid[d].sym_id, op.grid[d].max_val)
                        : [&]() { auto g = simd.new_gp64(); simd.mov(g, op.grid[d].max_val); return g; }();
        indices[d] = simd.new_gp64();
        simd.mov(indices[d], 0);
        l_cond[d] = cc.new_label();
        l_done[d] = cc.new_label();
        cc.bind(l_cond[d]);
        cc.cmp(indices[d], bounds[d]);
        cc.jge(l_done[d]);
      }
      indices[inner] = simd.new_gp64();
      if (!try_emit_interchanged_grid_reduction(ctx, op, indices, inner, op.grid[inner].max_val)) {
        x86::Gp ib = simd.new_gp64();
        simd.mov(ib, op.grid[inner].max_val);
        simd.mov(indices[inner], 0);
        asmjit::Label lc = cc.new_label(), ld = cc.new_label();
        cc.bind(lc);
        cc.cmp(indices[inner], ib);
        cc.jge(ld);
        std::vector<ujit::Vec> vregs(ctx.ir.values.size());
        std::vector<TileBuf> tile_bufs(ctx.ir.values.size());
        emit_region_body(ctx, op.body, indices, vregs, tile_bufs, false, inner);
        simd.add(indices[inner], indices[inner], 1);
        cc.jmp(lc);
        cc.bind(ld);
      }
      for (int d = static_cast<int>(ndims) - 2; d >= 2; --d) {
        simd.add(indices[d], indices[d], 1);
        cc.jmp(l_cond[d]);
        cc.bind(l_done[d]);
      }
      simd.add(flat_idx, flat_idx, 1);
      cc.jmp(l_fcond);
      cc.bind(l_fdone);
      ctx.loop_ranges.resize(saved_ranges);
      return;
    }

    std::vector<x86::Gp> bounds(ndims);
    std::vector<asmjit::Label> l_cond(ndims), l_done(ndims);
    for (size_t d = 2; d < ndims; ++d) {
      if (op.grid[d].is_symbolic()) {
        bounds[d] = load_clamped_sym_bound(ctx, op.grid[d].sym_id, op.grid[d].max_val);
      } else {
        bounds[d] = simd.new_gp64();
        simd.mov(bounds[d], op.grid[d].max_val);
      }
      indices[d] = simd.new_gp64();
      simd.mov(indices[d], 0);
      l_cond[d] = cc.new_label();
      l_done[d] = cc.new_label();
      cc.bind(l_cond[d]);
      cc.cmp(indices[d], bounds[d]);
      cc.jge(l_done[d]);
    }

    {
      std::vector<ujit::Vec> vregs(ctx.ir.values.size());
      std::vector<TileBuf> tile_bufs(ctx.ir.values.size());
      emit_region_body(ctx, op.body, indices, vregs, tile_bufs, false, inner);
    }

    for (int d = static_cast<int>(ndims) - 1; d >= 2; --d) {
      simd.add(indices[d], indices[d], 1);
      cc.jmp(l_cond[d]);
      cc.bind(l_done[d]);
    }
    simd.add(flat_idx, flat_idx, 1);
    cc.jmp(l_fcond);
    cc.bind(l_fdone);
    ctx.loop_ranges.resize(saved_ranges);
    return;
  }

  // Parallelizing along dim1 on a 2D grid (e.g. flat GEMM): outer loop is dim1, inner axis is dim0.
  if (ndims == 2 && ctx.has_blk_range && !ctx.flatten_blk_01 && ctx.parallel_dim == 1) {
    std::vector<x86::Gp> indices(2);
    indices[1] = simd.new_gp64("par_d1");
    simd.mov(indices[1], ctx.blk_begin);
    if (!can_vec && !op.grid[0].is_symbolic() && op.grid[0].max_val == 1) {
      x86::Gp d0_zero = simd.new_gp64();
      simd.mov(d0_zero, 0);
      try_advance_striped_outer_reduce_2d(ctx, op, d0_zero, indices[1], ctx.blk_end);
    }
    asmjit::Label l_o_cond = cc.new_label(), l_o_done = cc.new_label();
    cc.bind(l_o_cond);
    cc.cmp(indices[1], ctx.blk_end);
    cc.jge(l_o_done);

    indices[0] = simd.new_gp64("in_d0");
    if (!can_vec && !op.grid[0].is_symbolic() &&
        try_emit_interchanged_grid_reduction(ctx, op, indices, 0, op.grid[0].max_val)) {
      // Interchanged dim0 strip emitted
    } else {
      x86::Gp b0 = simd.new_gp64();
      simd.mov(b0, op.grid[0].max_val);
      simd.mov(indices[0], 0);
      asmjit::Label l_i_cond = cc.new_label(), l_i_done = cc.new_label();
      cc.bind(l_i_cond);
      cc.cmp(indices[0], b0);
      cc.jge(l_i_done);
      std::vector<ujit::Vec> vregs(ctx.ir.values.size());
      std::vector<TileBuf> tile_bufs(ctx.ir.values.size());
      emit_region_body(ctx, op.body, indices, vregs, tile_bufs, false, inner);
      simd.add(indices[0], indices[0], 1);
      cc.jmp(l_i_cond);
      cc.bind(l_i_done);
    }

    simd.add(indices[1], indices[1], 1);
    cc.jmp(l_o_cond);
    cc.bind(l_o_done);
    ctx.loop_ranges.resize(saved_ranges);
    return;
  }

  std::vector<x86::Gp> bounds(ndims);
  for (size_t d = 0; d < ndims; ++d) {
    if (d == 0 && ctx.has_blk_range) {
      bounds[d] = ctx.blk_end;
    } else if (op.grid[d].is_symbolic()) {
      bounds[d] = load_clamped_sym_bound(ctx, op.grid[d].sym_id, op.grid[d].max_val);
    } else {
      bounds[d] = simd.new_gp64();
      simd.mov(bounds[d], op.grid[d].max_val);
    }
  }

  std::vector<x86::Gp> indices(ndims);
  std::vector<asmjit::Label> l_cond(ndims), l_done(ndims);
  for (size_t d = 0; d + 1 < ndims; ++d) {
    indices[d] = simd.new_gp64();
    if (d == 0 && ctx.has_blk_range) simd.mov(indices[d], ctx.blk_begin);
    else simd.mov(indices[d], 0);
    l_cond[d] = cc.new_label();
    l_done[d] = cc.new_label();
    cc.bind(l_cond[d]);
    cc.cmp(indices[d], bounds[d]);
    cc.jge(l_done[d]);
  }

  indices[inner] = simd.new_gp64();
  if (ndims >= 2 && !can_vec && !op.grid[inner].is_symbolic() &&
      !(inner == 0 && ctx.has_blk_range) &&
      try_emit_interchanged_grid_reduction(ctx, op, indices, inner, op.grid[inner].max_val)) {
    for (int d = static_cast<int>(ndims) - 2; d >= 0; --d) {
      simd.add(indices[d], indices[d], 1);
      cc.jmp(l_cond[d]);
      cc.bind(l_done[d]);
    }
    ctx.loop_ranges.resize(saved_ranges);
    return;
  }

  if (inner == 0 && ctx.has_blk_range) simd.mov(indices[inner], ctx.blk_begin);
  else simd.mov(indices[inner], 0);

  if (ndims == 2 && !can_vec) {
    try_advance_striped_outer_reduce_2d(ctx, op, indices[0], indices[1], bounds[1]);
  }

  if (can_vec) {
    std::vector<ujit::Vec> hoisted_vec(ctx.ir.values.size());
    hoist_region_consts(ctx, op.body, hoisted_vec, true);

    if (ctx.target.unroll_factor >= 2 && !region_has_for(ctx.ir, op.body)) {
      x86::Gp u2_limit = simd.new_gp64();
      simd.sub(u2_limit, bounds[inner], ctx.vl * 2);
      asmjit::Label l_u2cond = cc.new_label();
      asmjit::Label l_u2done = cc.new_label();
      cc.bind(l_u2cond);
      cc.cmp(indices[inner], u2_limit);
      cc.jg(l_u2done);
      {
        std::vector<ujit::Vec> vregs0(ctx.ir.values.size());
        std::vector<TileBuf> tile_bufs0(ctx.ir.values.size());
        emit_region_body(ctx, op.body, indices, vregs0, tile_bufs0, true, inner,
                         &val_strides, lane_iota_ptr, nullptr, &hoisted_vec);
        simd.add(indices[inner], indices[inner], ctx.vl);
        std::vector<ujit::Vec> vregs1(ctx.ir.values.size());
        std::vector<TileBuf> tile_bufs1(ctx.ir.values.size());
        emit_region_body(ctx, op.body, indices, vregs1, tile_bufs1, true, inner,
                         &val_strides, lane_iota_ptr, nullptr, &hoisted_vec);
        simd.add(indices[inner], indices[inner], ctx.vl);
      }
      cc.jmp(l_u2cond);
      cc.bind(l_u2done);
    }

    x86::Gp vec_limit = simd.new_gp64();
    simd.sub(vec_limit, bounds[inner], ctx.vl);
    asmjit::Label l_vcond = cc.new_label();
    asmjit::Label l_vdone = cc.new_label();
    cc.bind(l_vcond);
    cc.cmp(indices[inner], vec_limit);
    cc.jg(l_vdone);
    std::vector<ujit::Vec> vregs(ctx.ir.values.size());
    std::vector<TileBuf> tile_bufs(ctx.ir.values.size());
    emit_region_body(ctx, op.body, indices, vregs, tile_bufs, true, inner,
                     &val_strides, lane_iota_ptr, nullptr, &hoisted_vec);
    simd.add(indices[inner], indices[inner], ctx.vl);
    cc.jmp(l_vcond);
    cc.bind(l_vdone);
  }

  asmjit::Label l_scond = cc.new_label();
  asmjit::Label l_sdone = cc.new_label();
  cc.bind(l_scond);
  cc.cmp(indices[inner], bounds[inner]);
  cc.jge(l_sdone);
  {
    std::vector<ujit::Vec> vregs(ctx.ir.values.size());
    std::vector<TileBuf> tile_bufs(ctx.ir.values.size());
    emit_region_body(ctx, op.body, indices, vregs, tile_bufs, false, inner);
  }
  simd.add(indices[inner], indices[inner], 1);
  cc.jmp(l_scond);
  cc.bind(l_sdone);

  for (int d = static_cast<int>(ndims) - 2; d >= 0; --d) {
    simd.add(indices[d], indices[d], 1);
    cc.jmp(l_cond[d]);
    cc.bind(l_done[d]);
  }
  ctx.loop_ranges.resize(saved_ranges);
}

}  // namespace tileir::ujit_detail
