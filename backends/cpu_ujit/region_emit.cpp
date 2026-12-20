module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import tileir.pass;
import :internal;

namespace tileir::ujit_detail {

uint32_t count_val_uses_in_region(const KernelIR& ir, RegionId rid, ValId target) {
  uint32_t cnt = 0;
  for (OpId oid : ir.regions[rid].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    for_each_use(op, [&](ValId v) { if (v == target) ++cnt; });
    if (op.is<ForOp>()) cnt += count_val_uses_in_region(ir, op.as<ForOp>().body, target);
    else if (op.is<MapOp>()) cnt += count_val_uses_in_region(ir, op.as<MapOp>().body, target);
  }
  return cnt;
}

void emit_single_op(EmitCtx& ctx, OpId oid, const std::vector<x86::Gp>& indices,
                    std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs,
                    bool is_vec, size_t vec_dim,
                    const std::vector<AffineStride>* val_strides,
                    const ujit::Vec* lane_iota,
                    const std::vector<uint8_t>* in_place_ops,
                    const std::vector<ujit::Vec>* hoisted_consts,
                    const std::vector<ValId>* in_place_dst_vals) {
  auto& simd = ctx.simd;
  auto new_reg = [&]() { return is_vec ? simd.new_vec() : simd.new_vec128(); };
  const Op& op = ctx.ir.ops[oid];
  if (op.erased) return;

  std::visit([&](const auto& p) {
    using T = std::decay_t<decltype(p)>;
    if constexpr (std::is_same_v<T, AllocOp> || std::is_same_v<T, YieldOp> ||
                  std::is_same_v<T, BarrierOp>) {
      // No-op on single-thread CPU
    } else if constexpr (std::is_same_v<T, ForOp>) {
      emit_for_kernel(ctx, p, indices, vregs, tile_bufs, is_vec, vec_dim, val_strides, lane_iota);
    } else if constexpr (std::is_same_v<T, IndexOp>) {
      ujit::Vec r = new_reg();
      if (p.scale != 1) {
        x86::Gp tmp = simd.new_gp32("idx_sc");
        ctx.cc.imul(tmp, indices[p.dim_idx].r32(), p.scale);
        simd.s_mov_u32(r.xmm(), tmp);
      } else {
        simd.s_mov_u32(r.xmm(), indices[p.dim_idx].r32());
      }
      if (is_vec) {
        simd.v_broadcast_u32(r, r.xmm());
        if (static_cast<size_t>(p.dim_idx) == vec_dim && lane_iota != nullptr) {
          if (p.scale != 1) {
            ujit::Vec sc_v = emit_const_i32_vec(simd, p.scale, true);
            ujit::Vec step_v = new_reg();
            simd.v_mul_i32(step_v, *lane_iota, sc_v);
            simd.v_add_i32(r, r, step_v);
          } else {
            simd.v_add_i32(r, r, *lane_iota);
          }
        }
      }
      vregs[p.output] = r;
    } else if constexpr (std::is_same_v<T, ConstF32Op>) {
      if (is_tile_val(ctx.ir, p.output)) {
        tile_bufs[p.output] = emit_tile_const_f32(ctx, p);
      } else if (hoisted_consts != nullptr && p.output < hoisted_consts->size() &&
                 (*hoisted_consts)[p.output].is_valid()) {
        vregs[p.output] = (*hoisted_consts)[p.output];
      } else {
        ujit::Vec r = new_reg();
        if (p.scalar_idx >= 0) {
          x86::Mem m = x86::ptr(ctx.scalars_ptr, p.scalar_idx * 4);
          if (is_vec) simd.v_broadcast_f32(r, m);
          else simd.v_loadu32_f32(r, m);
        } else {
          r = emit_const_f32_vec(simd, p.value, is_vec);
        }
        vregs[p.output] = r;
      }
    } else if constexpr (std::is_same_v<T, ConstI32Op>) {
      if (is_tile_val(ctx.ir, p.output)) {
        tile_bufs[p.output] = emit_tile_const_i32(ctx, p);
      } else if (hoisted_consts != nullptr && p.output < hoisted_consts->size() &&
                 (*hoisted_consts)[p.output].is_valid()) {
        vregs[p.output] = (*hoisted_consts)[p.output];
      } else {
        ujit::Vec r = new_reg();
        if (p.scalar_idx >= 0) {
          ujit::Vec f = simd.new_vec128();
          simd.v_loadu32_f32(f, x86::ptr(ctx.scalars_ptr, p.scalar_idx * 4));
          x86::Gp g = simd.new_gp32();
          simd.s_cvt_trunc_f32_to_int(g, f);
          simd.s_mov_u32(r.xmm(), g);
          if (is_vec) simd.v_broadcast_u32(r, r.xmm());
        } else {
          r = emit_const_i32_vec(simd, p.value, is_vec);
        }
        vregs[p.output] = r;
      }
    } else if constexpr (std::is_same_v<T, LoadOp>) {
      if (is_tile_val(ctx.ir, p.output)) tile_bufs[p.output] = emit_tile_load(ctx, p, vregs);
      else vregs[p.output] = emit_load_scalar(ctx, p, indices, vregs, is_vec, vec_dim, val_strides, lane_iota);
    } else if constexpr (std::is_same_v<T, StoreOp>) {
      if (is_tile_val(ctx.ir, p.value)) emit_tile_store(ctx, p, vregs, tile_bufs);
      else emit_store_scalar(ctx, p, indices, vregs, is_vec);
    } else if constexpr (std::is_same_v<T, AtomicRmwOp>) {
      emit_atomic_rmw(ctx, p, vregs);
    } else if constexpr (std::is_same_v<T, IntElemOpNode>) {
      if (is_tile_val(ctx.ir, p.output)) {
        tile_bufs[p.output] = emit_tile_int_elem(ctx, p, vregs, tile_bufs);
      } else {
        const ujit::Vec& a = vregs[p.inputs[0]];
        const ujit::Vec& b = p.inputs.size() >= 2 ? vregs[p.inputs[1]] : a;
        const ujit::Vec& c = p.inputs.size() >= 3 ? vregs[p.inputs[2]] : a;
        vregs[p.output] = emit_int_reg(ctx, p, a, b, c, is_vec);
      }
    } else if constexpr (std::is_same_v<T, CastOpNode>) {
      if (is_tile_val(ctx.ir, p.output)) tile_bufs[p.output] = emit_tile_cast(ctx, p, tile_bufs);
      else vregs[p.output] = emit_cast_reg(ctx, p.op, vregs[p.input], is_vec);
    } else if constexpr (std::is_same_v<T, ElemOpNode>) {
      if (is_tile_val(ctx.ir, p.output)) {
        const TileBuf* ip_dst = nullptr;
        if (in_place_dst_vals != nullptr && oid < in_place_dst_vals->size() &&
            (*in_place_dst_vals)[oid] != kInvalidVal) {
          ip_dst = &tile_bufs[(*in_place_dst_vals)[oid]];
        }
        tile_bufs[p.output] = emit_tile_elem(ctx, p, vregs, tile_bufs, ip_dst);
      } else {
        const ujit::Vec& a = vregs[p.inputs[0]];
        const ujit::Vec& b = p.inputs.size() >= 2 ? vregs[p.inputs[1]] : a;
        const ujit::Vec& c = p.inputs.size() >= 3 ? vregs[p.inputs[2]] : a;
        vregs[p.output] = emit_elem_reg(ctx, p.op, a, b, c, is_vec);
      }
    } else if constexpr (std::is_same_v<T, ReduceOpNode>) {
      emit_tile_reduce(ctx, p, vregs, tile_bufs);
    } else if constexpr (std::is_same_v<T, DotOpNode>) {
      bool in_place = (in_place_ops != nullptr && oid < in_place_ops->size() && (*in_place_ops)[oid]);
      emit_tile_dot(ctx, p, tile_bufs, in_place);
    }
  }, op.payload);
}

void emit_region_body(EmitCtx& ctx, RegionId rid, const std::vector<x86::Gp>& indices,
                      std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs,
                      bool is_vec, size_t vec_dim,
                      const std::vector<AffineStride>* val_strides,
                      const ujit::Vec* lane_iota,
                      const std::vector<uint8_t>* in_place_ops,
                      const std::vector<ujit::Vec>* hoisted_consts,
                      const std::vector<ValId>* in_place_dst_vals) {
  if (!is_vec && try_emit_fused_tile_region(ctx, rid, indices, vregs, tile_bufs,
                                            in_place_ops, in_place_dst_vals)) {
    return;
  }

  for (OpId oid : ctx.ir.regions[rid].ops) {
    emit_single_op(ctx, oid, indices, vregs, tile_bufs, is_vec, vec_dim,
                   val_strides, lane_iota, in_place_ops, hoisted_consts, in_place_dst_vals);
  }
}

void emit_tile_copy(EmitCtx& ctx, const TileBuf& dst, const TileBuf& src, const Shape& sh) {
  if (dst.ptr == src.ptr && dst.row_stride == src.row_stride) return;
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const int32_t TM = (sh.size() >= 2) ? sh[0] : 1;
  const int32_t TN = (sh.size() >= 2) ? sh[1] : static_cast<int32_t>(shape_numel(sh));

  if (dst.row_stride == TN && src.row_stride == TN) {
    int32_t total = TM * TN;
    int32_t v_total = (total / ctx.vl) * ctx.vl;
    if (v_total >= ctx.vl * 8) {
      x86::Gp ps = simd.new_gp64(), pd = simd.new_gp64(), rem = simd.new_gp64();
      cc.mov(ps, src.ptr);
      cc.mov(pd, dst.ptr);
      simd.mov(rem, v_total / ctx.vl);
      asmjit::Label l_loop = cc.new_label();
      cc.bind(l_loop);
      ujit::Vec v = simd.new_vec();
      simd.v_loaduvec_f32(v, x86::ptr(ps, 0));
      simd.v_storeuvec_f32(x86::ptr(pd, 0), v);
      cc.add(ps, ctx.vl * 4);
      cc.add(pd, ctx.vl * 4);
      cc.sub(rem, 1);
      cc.jnz(l_loop);
    } else {
      for (int32_t i = 0; i < v_total; i += ctx.vl) {
        ujit::Vec v = simd.new_vec();
        simd.v_loaduvec_f32(v, x86::ptr(src.ptr, i * 4));
        simd.v_storeuvec_f32(x86::ptr(dst.ptr, i * 4), v);
      }
    }
    int32_t i = v_total;
    if (ctx.is_avx2 && i + 8 <= total) {
      ujit::Vec v = simd.new_vec256();
      cc.vmovups(v.ymm(), x86::ptr(src.ptr, i * 4));
      cc.vmovups(x86::ptr(dst.ptr, i * 4), v.ymm());
      i += 8;
    }
    if (i + 4 <= total) {
      ujit::Vec v = simd.new_vec128();
      if (ctx.is_avx2) {
        cc.vmovups(v.xmm(), x86::ptr(src.ptr, i * 4));
        cc.vmovups(x86::ptr(dst.ptr, i * 4), v.xmm());
      } else {
        cc.movups(v.xmm(), x86::ptr(src.ptr, i * 4));
        cc.movups(x86::ptr(dst.ptr, i * 4), v.xmm());
      }
      i += 4;
    }
    for (; i < total; ++i) {
      ujit::Vec v = simd.new_vec128();
      simd.v_loadu32_f32(v, x86::ptr(src.ptr, i * 4));
      simd.v_storeu32_f32(x86::ptr(dst.ptr, i * 4), v);
    }
    return;
  }

  x86::Gp ps = simd.new_gp64(), pd = simd.new_gp64(), r_rem = simd.new_gp64();
  cc.mov(ps, src.ptr);
  cc.mov(pd, dst.ptr);
  simd.mov(r_rem, TM);
  asmjit::Label l_row = cc.new_label();
  cc.bind(l_row);
  int32_t c = 0;
  for (; c + ctx.vl <= TN; c += ctx.vl) {
    ujit::Vec v = simd.new_vec();
    simd.v_loaduvec_f32(v, x86::ptr(ps, c * 4));
    simd.v_storeuvec_f32(x86::ptr(pd, c * 4), v);
  }
  for (; c < TN; ++c) {
    ujit::Vec v = simd.new_vec128();
    simd.v_loadu32_f32(v, x86::ptr(ps, c * 4));
    simd.v_storeu32_f32(x86::ptr(pd, c * 4), v);
  }
  cc.add(ps, src.row_stride * 4);
  cc.add(pd, dst.row_stride * 4);
  cc.sub(r_rem, 1);
  cc.jnz(l_row);
}

void emit_for_kernel(EmitCtx& ctx, const ForOp& op, const std::vector<x86::Gp>& indices,
                     std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs,
                     bool is_vec, size_t vec_dim,
                     const std::vector<AffineStride>* val_strides,
                     const ujit::Vec* lane_iota) {
  if (!is_vec && try_emit_fast_reduce_for(ctx, op, indices, vregs, tile_bufs)) return;
  if (!is_vec && try_emit_fused_tile_for(ctx, op, indices, vregs, tile_bufs)) return;

  auto& cc = ctx.cc;
  auto& simd = ctx.simd;

  const size_t n_iter = op.iter_args.size();
  const ForInPlacePlan ip = analyze_for_in_place(ctx.ir, op);

  for (size_t i = 0; i < n_iter; ++i) {
    ValId iv = op.iter_args[i];
    ValId init_v = op.init_args[i];
    if (is_tile_val(ctx.ir, iv)) {
      tile_bufs[iv] = alloc_dense_tile(ctx, ctx.ir.values[iv].type.shape);
      emit_tile_copy(ctx, tile_bufs[iv], tile_bufs[init_v], ctx.ir.values[iv].type.shape);
    } else {
      ujit::Vec acc = is_vec ? simd.new_vec() : simd.new_vec128();
      simd.v_mov(acc, vregs[init_v]);
      vregs[iv] = acc;
    }
  }

  x86::Gp ub = simd.new_gp64("for_ub");
  if (op.ub_val != kInvalidVal) {
    x86::Gp ub32 = simd.new_gp32();
    simd.s_mov_u32(ub32, vregs[op.ub_val].xmm());
    cc.movsxd(ub, ub32);
  } else {
    simd.mov(ub, op.ub);
  }

  LoopRange for_range{};
  if (op.ub_val == kInvalidVal && op.step > 0 && op.ub > op.lb) {
    for_range.known = true;
    for_range.min_val = op.lb;
    for_range.max_val = op.lb + ((op.ub - op.lb - 1) / op.step) * op.step;
  }
  ctx.loop_ranges.push_back(for_range);

  x86::Gp iv_gp = simd.new_gp64("for_iv");
  simd.mov(iv_gp, op.lb);
  asmjit::Label l_cond = cc.new_label();
  asmjit::Label l_done = cc.new_label();
  cc.bind(l_cond);
  cc.cmp(iv_gp, ub);
  cc.jge(l_done);

  auto sub_indices = indices;
  sub_indices.push_back(iv_gp);
  emit_region_body(ctx, op.body, sub_indices, vregs, tile_bufs, is_vec, vec_dim,
                   val_strides, lane_iota, &ip.dot_in_place, nullptr, &ip.elem_in_place_dst);

  for (OpId oid : ctx.ir.regions[op.body].ops) {
    const Op& yop = ctx.ir.ops[oid];
    if (!yop.erased && yop.is<YieldOp>()) {
      const auto& yp = yop.as<YieldOp>();
      for (size_t i = 0; i < yp.values.size(); ++i) {
        ValId iv = op.iter_args[i];
        ValId yv = yp.values[i];
        if (is_tile_val(ctx.ir, iv)) {
          if (tile_bufs[iv].ptr != tile_bufs[yv].ptr) {
            emit_tile_copy(ctx, tile_bufs[iv], tile_bufs[yv], ctx.ir.values[iv].type.shape);
          }
        } else {
          simd.v_mov(vregs[iv], vregs[yv]);
        }
      }
      break;
    }
  }

  simd.add(iv_gp, iv_gp, op.step);
  cc.jmp(l_cond);
  cc.bind(l_done);

  ctx.loop_ranges.pop_back();

  for (size_t i = 0; i < n_iter; ++i) {
    ValId ov = op.outputs[i];
    ValId iv = op.iter_args[i];
    if (is_tile_val(ctx.ir, ov)) tile_bufs[ov] = tile_bufs[iv];
    else vregs[ov] = vregs[iv];
  }
}

}  // namespace tileir::ujit_detail
