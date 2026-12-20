module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import tileir.pass;
import :internal;

namespace tileir::ujit_detail {

// General SSA axis-dependency analysis + strip-mined loop interchange for 2D/ND reduction grids.
// When a MapOp's inner grid axis has static bound >= 2 and its body contains a tile reduction
// ForOp(k) with inner-axis-invariant contraction operands, interchanges ForOp(k) outside a
// cache-sized strip of inner_axis and hoists + pre-packs invariant operands once per strip.
bool try_emit_interchanged_grid_reduction(EmitCtx& ctx, const MapOp& op,
                                          std::vector<x86::Gp>& indices,
                                          size_t inner_axis, int32_t inner_bound) {
  if (inner_bound < 2 || inner_axis >= 30) return false;
  const KernelIR& ir = ctx.ir;
  const uint32_t inner_bit = 1u << static_cast<uint32_t>(inner_axis);
  constexpr uint32_t kIterBit = 1u << 31;

  // Locate single top-level ForOp in MapOp.body.
  OpId for_oid = kInvalidOp;
  for (OpId oid : ir.regions[op.body].ops) {
    const Op& o = ir.ops[oid];
    if (o.erased) continue;
    if (o.is<ForOp>()) {
      if (for_oid != kInvalidOp) return false;
      for_oid = oid;
    } else if (o.is<MapOp>()) {
      return false;
    }
  }
  if (for_oid == kInvalidOp) return false;
  const ForOp& fop = ir.ops[for_oid].as<ForOp>();
  if (fop.iter_args.empty()) return false;
  for (ValId iv : fop.iter_args) {
    if (!is_tile_val(ir, iv)) return false;
  }

  // Compute transitive grid-axis dependency bitmask for every ValId.
  std::vector<uint32_t> dep(ir.values.size(), 0);
  auto analyze_op_dep = [&](OpId oid) -> uint32_t {
    const Op& o = ir.ops[oid];
    if (o.erased) return 0;
    uint32_t m = 0;
    if (o.is<IndexOp>()) {
      int32_t d = o.as<IndexOp>().dim_idx;
      m = (d < 30) ? (1u << static_cast<uint32_t>(d)) : kIterBit;
    } else {
      for_each_use(o, [&](ValId u) { if (u < dep.size()) m |= dep[u]; });
    }
    for_each_def(o, [&](ValId d) { if (d < dep.size()) dep[d] = m; });
    return m;
  };

  std::vector<OpId> pre_inv, pre_var, post_ops;
  bool seen_for = false;
  for (OpId oid : ir.regions[op.body].ops) {
    const Op& o = ir.ops[oid];
    if (o.erased) continue;
    if (oid == for_oid) {
      seen_for = true;
      for (ValId iv : fop.iter_args) dep[iv] = kIterBit | inner_bit;
      for (OpId koid : ir.regions[fop.body].ops) {
        const Op& ko = ir.ops[koid];
        if (ko.erased) continue;
        if (ko.is<StoreOp>() || ko.is<AtomicRmwOp>() || ko.is<ForOp>() || ko.is<MapOp>()) {
          return false;
        }
        analyze_op_dep(koid);
      }
      for (ValId ov : fop.outputs) dep[ov] = kIterBit | inner_bit;
      continue;
    }
    uint32_t m = analyze_op_dep(oid);
    if (!seen_for) {
      if ((m & inner_bit) == 0) pre_inv.push_back(oid);
      else pre_var.push_back(oid);
    } else {
      post_ops.push_back(oid);
    }
  }

  if (fop.ub_val != kInvalidVal && (dep[fop.ub_val] & inner_bit) != 0) return false;

  // Ensure post_ops don't reference any tile produced in pre_var (only scalars need re-eval).
  std::vector<uint8_t> pre_var_tile(ir.values.size(), 0);
  for (OpId oid : pre_var) {
    for_each_def(ir.ops[oid], [&](ValId d) { if (is_tile_val(ir, d)) pre_var_tile[d] = 1; });
  }
  for (OpId oid : post_ops) {
    bool bad = false;
    for_each_use(ir.ops[oid], [&](ValId u) { if (u < pre_var_tile.size() && pre_var_tile[u]) bad = true; });
    if (bad) return false;
  }

  // Partition ForOp.body into inner-axis-invariant ops (hoisted out of t-strip) vs variant ops.
  std::vector<OpId> k_inv, k_var;
  const ForInPlacePlan ip = analyze_for_in_place(ir, fop);

  struct HoistedPack {
    ValId val_id = kInvalidVal;
    const DotOpNode* dot = nullptr;
    bool is_lhs = true;
    uint32_t pack_bytes = 0;
    x86::Gp buf{};
  };
  std::vector<HoistedPack> hoisted_packs;

  for (OpId koid : ir.regions[fop.body].ops) {
    const Op& ko = ir.ops[koid];
    if (ko.erased || ko.is<YieldOp>()) continue;
    uint32_t m = 0;
    if (ko.is<IndexOp>()) {
      int32_t d = ko.as<IndexOp>().dim_idx;
      m = (d < 30) ? (1u << static_cast<uint32_t>(d)) : kIterBit;
    } else {
      for_each_use(ko, [&](ValId u) { if (u < dep.size()) m |= dep[u]; });
    }
    if ((m & (inner_bit | kIterBit)) == 0) {
      k_inv.push_back(koid);
    } else {
      k_var.push_back(koid);
    }
  }

  // Identify inner-axis-invariant tile values consumed by DotOpNode operands for strip pre-packing.
  for (OpId koid : k_var) {
    const Op& ko = ir.ops[koid];
    if (!ko.is<DotOpNode>()) continue;
    const auto& dot = ko.as<DotOpNode>();
    auto check_operand = [&](ValId v, bool is_lhs) {
      if ((dep[v] & (inner_bit | kIterBit)) != 0) return;
      for (const auto& hp : hoisted_packs) if (hp.val_id == v) return;
      uint32_t pb = dot_operand_pack_bytes(ctx, dot, is_lhs);
      if (pb > 0) hoisted_packs.push_back({v, &dot, is_lhs, pb, {}});
    };
    check_operand(dot.lhs, true);
    check_operand(dot.rhs, false);
  }
  if (hoisted_packs.empty()) return false;

  // Compute accumulator footprint and L2/stack-safe strip size T_strip (<= 256 KB total stack).
  const size_t n_iter = fop.iter_args.size();
  std::vector<uint32_t> acc_tile_bytes(n_iter, 0);
  std::vector<int32_t> acc_stride(n_iter, 0);
  uint32_t total_acc_bytes = 0;
  for (size_t i = 0; i < n_iter; ++i) {
    const Shape& sh = ir.values[fop.iter_args[i]].type.shape;
    acc_stride[i] = (sh.size() >= 2) ? sh[1] : static_cast<int32_t>(shape_numel(sh));
    acc_tile_bytes[i] = static_cast<uint32_t>(align_up(shape_numel(sh) * 4, 64));
    total_acc_bytes += acc_tile_bytes[i];
  }
  if (total_acc_bytes == 0 || total_acc_bytes > 131072u) return false;
  const int32_t T_strip = std::clamp<int32_t>(
      static_cast<int32_t>(262144u / total_acc_bytes), 2, std::min<int32_t>(inner_bound, 8));

  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  std::vector<ujit::Vec> vregs(ir.values.size());
  std::vector<TileBuf> tile_bufs(ir.values.size());

  // 1) Emit inner-axis-invariant pre-ForOp ops once.
  for (OpId oid : pre_inv) {
    emit_single_op(ctx, oid, indices, vregs, tile_bufs, false, inner_axis);
  }

  // Allocate stack storage for T_strip accumulator tiles and hoisted pack buffers.
  std::vector<x86::Gp> acc_arr(n_iter);
  for (size_t i = 0; i < n_iter; ++i) {
    acc_arr[i] = alloc_bytes_stack(ctx, acc_tile_bytes[i] * static_cast<uint32_t>(T_strip));
  }
  for (auto& hp : hoisted_packs) {
    hp.buf = alloc_bytes_stack(ctx, hp.pack_bytes);
  }

  // Pre-compute ForOp upper bound once (invariant to inner_axis).
  x86::Gp k_ub = simd.new_gp64("for_ub");
  if (fop.ub_val != kInvalidVal) {
    x86::Gp ub32 = simd.new_gp32();
    simd.s_mov_u32(ub32, vregs[fop.ub_val].xmm());
    cc.movsxd(k_ub, ub32);
  } else {
    simd.mov(k_ub, fop.ub);
  }

  // 2) Strip-mined outer loop over inner_axis in chunks of T_strip.
  x86::Gp in_base = simd.new_gp64("in_base");
  simd.mov(in_base, 0);
  asmjit::Label l_scond = cc.new_label(), l_sdone = cc.new_label();
  cc.bind(l_scond);
  cc.cmp(in_base, inner_bound);
  cc.jge(l_sdone);

  x86::Gp t_cur = simd.new_gp64("t_cur");
  x86::Gp t_cap = simd.new_gp64();
  simd.mov(t_cur, inner_bound);
  cc.sub(t_cur, in_base);
  simd.mov(t_cap, T_strip);
  cc.cmp(t_cur, t_cap);
  cc.cmovg(t_cur, t_cap);

  // Phase A: Initialize acc_arr[0..t_cur-1].
  {
    x86::Gp t = simd.new_gp64("t_init");
    cc.xor_(t, t);
    asmjit::Label l_icond = cc.new_label(), l_idone = cc.new_label();
    cc.bind(l_icond);
    cc.cmp(t, t_cur);
    cc.jge(l_idone);
    cc.lea(indices[inner_axis], x86::ptr(in_base, t, 0));
    for (OpId oid : pre_var) {
      emit_single_op(ctx, oid, indices, vregs, tile_bufs, false, inner_axis);
    }
    for (size_t i = 0; i < n_iter; ++i) {
      x86::Gp off = simd.new_gp64();
      x86::Gp dst_p = simd.new_gp64();
      cc.imul(off, t, static_cast<int32_t>(acc_tile_bytes[i]));
      cc.lea(dst_p, x86::ptr(acc_arr[i], off, 0));
      TileBuf dst_tb{dst_p, acc_stride[i]};
      emit_tile_copy(ctx, dst_tb, tile_bufs[fop.init_args[i]],
                     ir.values[fop.iter_args[i]].type.shape);
    }
    cc.add(t, 1);
    cc.jmp(l_icond);
    cc.bind(l_idone);
  }

  // Phase B: Interchanged ForOp(k) outside t in [0, t_cur) with hoisted invariant pack.
  {
    LoopRange for_range{};
    if (fop.ub_val == kInvalidVal && fop.step > 0 && fop.ub > fop.lb) {
      for_range.known = true;
      for_range.min_val = fop.lb;
      for_range.max_val = fop.lb + ((fop.ub - fop.lb - 1) / fop.step) * fop.step;
    }
    ctx.loop_ranges.push_back(for_range);

    x86::Gp iv_gp = simd.new_gp64("for_iv");
    simd.mov(iv_gp, fop.lb);
    asmjit::Label l_kcond = cc.new_label(), l_kdone = cc.new_label();
    cc.bind(l_kcond);
    cc.cmp(iv_gp, k_ub);
    cc.jge(l_kdone);

    auto sub_indices = indices;
    sub_indices.push_back(iv_gp);

    // Emit inner-axis-invariant K-body ops ONCE and pre-pack invariant contraction operands.
    for (OpId koid : k_inv) {
      emit_single_op(ctx, koid, sub_indices, vregs, tile_bufs, false, inner_axis);
    }
    for (const auto& hp : hoisted_packs) {
      tile_bufs[hp.val_id] = emit_prepack_dot_operand(ctx, *hp.dot, hp.is_lhs,
                                                      tile_bufs[hp.val_id], hp.buf);
    }

    // Inner loop over t in [0, t_cur) reusing pre-packed invariant panels.
    x86::Gp t = simd.new_gp64("t_k");
    cc.xor_(t, t);
    asmjit::Label l_tcond = cc.new_label(), l_tdone = cc.new_label();
    cc.bind(l_tcond);
    cc.cmp(t, t_cur);
    cc.jge(l_tdone);
    cc.lea(sub_indices[inner_axis], x86::ptr(in_base, t, 0));

    for (OpId oid : pre_var) {
      bool defines_tile = false;
      for_each_def(ir.ops[oid], [&](ValId d) { if (is_tile_val(ir, d)) defines_tile = true; });
      if (!defines_tile) {
        emit_single_op(ctx, oid, sub_indices, vregs, tile_bufs, false, inner_axis);
      }
    }
    for (size_t i = 0; i < n_iter; ++i) {
      x86::Gp off = simd.new_gp64();
      x86::Gp acc_p = simd.new_gp64();
      cc.imul(off, t, static_cast<int32_t>(acc_tile_bytes[i]));
      cc.lea(acc_p, x86::ptr(acc_arr[i], off, 0));
      tile_bufs[fop.iter_args[i]] = TileBuf{acc_p, acc_stride[i]};
    }
    for (OpId koid : k_var) {
      emit_single_op(ctx, koid, sub_indices, vregs, tile_bufs, false, inner_axis,
                     nullptr, nullptr, &ip.dot_in_place);
    }
    for (OpId koid : ir.regions[fop.body].ops) {
      const Op& yop = ir.ops[koid];
      if (!yop.erased && yop.is<YieldOp>()) {
        const auto& yp = yop.as<YieldOp>();
        for (size_t i = 0; i < yp.values.size(); ++i) {
          ValId iv = fop.iter_args[i];
          ValId yv = yp.values[i];
          if (tile_bufs[iv].ptr != tile_bufs[yv].ptr) {
            emit_tile_copy(ctx, tile_bufs[iv], tile_bufs[yv], ir.values[iv].type.shape);
          }
        }
        break;
      }
    }

    cc.add(t, 1);
    cc.jmp(l_tcond);
    cc.bind(l_tdone);

    simd.add(iv_gp, iv_gp, fop.step);
    cc.jmp(l_kcond);
    cc.bind(l_kdone);
    ctx.loop_ranges.pop_back();
  }

  // Phase C: Re-evaluate scalar coordinates and emit post-ForOp ops (e.g. TileStore) for [0..t_cur-1].
  {
    x86::Gp t = simd.new_gp64("t_post");
    cc.xor_(t, t);
    asmjit::Label l_pcond = cc.new_label(), l_pdone = cc.new_label();
    cc.bind(l_pcond);
    cc.cmp(t, t_cur);
    cc.jge(l_pdone);
    cc.lea(indices[inner_axis], x86::ptr(in_base, t, 0));

    for (OpId oid : pre_var) {
      bool defines_tile = false;
      for_each_def(ir.ops[oid], [&](ValId d) { if (is_tile_val(ir, d)) defines_tile = true; });
      if (!defines_tile) {
        emit_single_op(ctx, oid, indices, vregs, tile_bufs, false, inner_axis);
      }
    }
    for (size_t i = 0; i < n_iter; ++i) {
      x86::Gp off = simd.new_gp64();
      x86::Gp acc_p = simd.new_gp64();
      cc.imul(off, t, static_cast<int32_t>(acc_tile_bytes[i]));
      cc.lea(acc_p, x86::ptr(acc_arr[i], off, 0));
      tile_bufs[fop.outputs[i]] = TileBuf{acc_p, acc_stride[i]};
    }
    for (OpId oid : post_ops) {
      emit_single_op(ctx, oid, indices, vregs, tile_bufs, false, inner_axis);
    }

    cc.add(t, 1);
    cc.jmp(l_pcond);
    cc.bind(l_pdone);
  }

  cc.add(in_base, T_strip);
  cc.jmp(l_scond);
  cc.bind(l_sdone);
  return true;
}

}  // namespace tileir::ujit_detail
