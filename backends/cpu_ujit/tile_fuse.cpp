module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import tileir.pass;
import :internal;
import :tile_fuse_internal;

namespace tileir::ujit_detail {

namespace {

struct RedState {
  OpId oid = kInvalidOp;
  ValId output = kInvalidVal;
  ReduceOp rop = ReduceOp::Sum;
  int32_t axis = -1;
  bool promoted = false;
  VerticalRedPromo* promo = nullptr;
  int32_t acc_ways = 1;
  SmallVec<ujit::Vec, 4> vaccs{};
  ujit::Vec sacc{};
  TileBuf dst_tile{};
};

void emit_tile_cluster(EmitCtx& ctx, const TileCluster& cl,
                       const std::vector<x86::Gp>& indices,
                       std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs,
                       const std::vector<ujit::Vec>* hoisted_tile_vecs,
                       int32_t hoisted_cnt,
                       std::vector<VerticalRedPromo>* promos,
                       RegionId rid) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const KernelIR& ir = ctx.ir;
  const int32_t TM = cl.TM, TN = cl.TN;

  // 1) Emit pre-hoisted pure scalar ops belonging before this cluster.
  auto used_only_by_cl_arith = [&](ValId v) -> bool {
    bool any_use = false;
    bool only_arith = true;
    for (OpId roid : ir.regions[rid].ops) {
      const Op& ro = ir.ops[roid];
      if (ro.erased) continue;
      bool in_cl = std::find(cl.tile_ops.begin(), cl.tile_ops.end(), roid) != cl.tile_ops.end();
      bool is_arith = in_cl && (ro.is<ElemOpNode>() || ro.is<IntElemOpNode>());
      for_each_use(ro, [&](ValId u) {
        if (u == v) {
          any_use = true;
          if (!is_arith) only_arith = false;
        }
      });
    }
    return any_use && only_arith;
  };
  for (OpId oid : cl.pre_scalar_ops) {
    const Op& sop = ir.ops[oid];
    if (sop.is<ConstF32Op>() && sop.as<ConstF32Op>().scalar_idx < 0 &&
        used_only_by_cl_arith(sop.as<ConstF32Op>().output)) {
      continue;
    }
    if (sop.is<ConstI32Op>() && sop.as<ConstI32Op>().scalar_idx < 0 &&
        used_only_by_cl_arith(sop.as<ConstI32Op>().output)) {
      continue;
    }
    emit_single_op(ctx, oid, indices, vregs, tile_bufs, false, 0);
  }

  // 2) Mark internal defs and escaping outputs inside this cluster.
  std::vector<uint8_t> is_cl_def(ir.values.size(), 0);
  std::vector<uint8_t> is_escaping(ir.values.size(), 0);
  for (OpId oid : cl.tile_ops) {
    for_each_def(ir.ops[oid], [&](ValId v) {
      if (v < is_cl_def.size()) is_cl_def[v] = 1;
    });
  }
  for (ValId v : cl.escaping_tiles) {
    is_escaping[v] = 1;
    tile_bufs[v] = alloc_dense_tile(ctx, ir.values[v].type.shape);
  }

  // 3) Prepare MemOpStates, RedStates, static masked-tail eligibility, and register-budgeted ILP.
  std::vector<MemOpState> mem_states;
  std::vector<int32_t> op_to_mem(ir.ops.size(), -1);
  bool any_dynamic_bounds = false;
  bool all_mem_raw32 = true;

  for (OpId oid : cl.tile_ops) {
    const Op& op = ir.ops[oid];
    if (op.is<LoadOp>()) {
      const auto& p = op.as<LoadOp>();
      MemOpState ms;
      ms.oid = oid;
      ms.is_load = true;
      ms.param_idx = p.param_idx;
      ms.sr = p.strides.size() > 0 ? p.strides[0] : TN;
      ms.sdt = ir.params[p.param_idx].storage_dtype;
      if (ms.sdt != DType::F32 && ms.sdt != DType::I32 && ms.sdt != DType::Index) all_mem_raw32 = false;
      ms.base = ctx.ptrs[p.param_idx];
      const int32_t sc = p.strides.size() > 1 ? p.strides[1] : 1;
      ms.off0 = simd.new_gp64("cl_loff");
      if (p.offset_val != kInvalidVal) {
        x86::Gp t32 = simd.new_gp32();
        simd.s_mov_u32(t32, vregs[p.offset_val].xmm());
        cc.movsxd(ms.off0, t32);
      } else {
        simd.mov(ms.off0, 0);
      }
      if (p.coord_addr) {
        if (ms.sr != 0) {
          x86::Gp r32 = simd.new_gp32(), r64 = simd.new_gp64();
          simd.s_mov_u32(r32, vregs[p.coord_r].xmm());
          cc.movsxd(r64, r32);
          if (ms.sr != 1) cc.imul(r64, r64, ms.sr);
          cc.add(ms.off0, r64);
        }
        if (sc != 0) {
          x86::Gp c32 = simd.new_gp32(), c64 = simd.new_gp64();
          simd.s_mov_u32(c32, vregs[p.coord_c].xmm());
          cc.movsxd(c64, c32);
          if (sc != 1) cc.imul(c64, c64, sc);
          cc.add(ms.off0, c64);
        }
      }
      const bool has_sb = (p.static_bound_r > 0 && p.static_bound_c > 0);
      ms.has_bounds = has_sb || ((p.bound_r != kInvalidVal && p.bound_c != kInvalidVal) &&
                                 !(dim_statically_inbounds(ctx, p.coord_r, p.bound_r, TM) &&
                                   dim_statically_inbounds(ctx, p.coord_c, p.bound_c, TN)));
      if (ms.has_bounds) {
        any_dynamic_bounds = true;
        ms.nonneg_coords = dim_statically_nonneg(ctx, p.coord_r) &&
                           dim_statically_nonneg(ctx, p.coord_c);
        ms.cr = simd.new_gp32(); ms.cc_g = simd.new_gp32();
        ms.br = simd.new_gp32(); ms.bc = simd.new_gp32();
        simd.s_mov_u32(ms.cr, vregs[p.coord_r].xmm());
        simd.s_mov_u32(ms.cc_g, vregs[p.coord_c].xmm());
        if (has_sb) { cc.mov(ms.br, p.static_bound_r); cc.mov(ms.bc, p.static_bound_c); }
        else { simd.s_mov_u32(ms.br, vregs[p.bound_r].xmm()); simd.s_mov_u32(ms.bc, vregs[p.bound_c].xmm()); }
        ms.pad_s = simd.new_vec128();
        ms.pad_v = simd.new_vec();
        if (p.pad_val != kInvalidVal) {
          simd.v_mov(ms.pad_s, vregs[p.pad_val]);
          simd.v_broadcast_f32(ms.pad_v, ms.pad_s.xmm());
        } else {
          simd.v_zero_f(ms.pad_s);
          simd.v_zero_f(ms.pad_v);
        }
      }
      op_to_mem[oid] = static_cast<int32_t>(mem_states.size());
      mem_states.push_back(ms);
    } else if (op.is<StoreOp>()) {
      const auto& p = op.as<StoreOp>();
      MemOpState ms;
      ms.oid = oid;
      ms.is_load = false;
      ms.param_idx = p.param_idx;
      ms.sr = p.strides.size() > 0 ? p.strides[0] : TN;
      ms.sdt = ir.params[p.param_idx].storage_dtype;
      if (ms.sdt != DType::F32 && ms.sdt != DType::I32 && ms.sdt != DType::Index) all_mem_raw32 = false;
      ms.base = ctx.ptrs[p.param_idx];
      const int32_t sc = p.strides.size() > 1 ? p.strides[1] : 1;
      ms.off0 = simd.new_gp64("cl_soff");
      if (p.offset_val != kInvalidVal) {
        x86::Gp t32 = simd.new_gp32();
        simd.s_mov_u32(t32, vregs[p.offset_val].xmm());
        cc.movsxd(ms.off0, t32);
      } else {
        simd.mov(ms.off0, 0);
      }
      if (p.coord_addr) {
        if (ms.sr != 0) {
          x86::Gp r32 = simd.new_gp32(), r64 = simd.new_gp64();
          simd.s_mov_u32(r32, vregs[p.coord_r].xmm());
          cc.movsxd(r64, r32);
          if (ms.sr != 1) cc.imul(r64, r64, ms.sr);
          cc.add(ms.off0, r64);
        }
        if (sc != 0) {
          x86::Gp c32 = simd.new_gp32(), c64 = simd.new_gp64();
          simd.s_mov_u32(c32, vregs[p.coord_c].xmm());
          cc.movsxd(c64, c32);
          if (sc != 1) cc.imul(c64, c64, sc);
          cc.add(ms.off0, c64);
        }
      }
      const bool has_sb = (p.static_bound_r > 0 && p.static_bound_c > 0);
      ms.has_bounds = has_sb || ((p.bound_r != kInvalidVal && p.bound_c != kInvalidVal) &&
                                 !(dim_statically_inbounds(ctx, p.coord_r, p.bound_r, TM) &&
                                   dim_statically_inbounds(ctx, p.coord_c, p.bound_c, TN)));
      if (ms.has_bounds) {
        any_dynamic_bounds = true;
        ms.nonneg_coords = dim_statically_nonneg(ctx, p.coord_r) &&
                           dim_statically_nonneg(ctx, p.coord_c);
        ms.cr = simd.new_gp32(); ms.cc_g = simd.new_gp32();
        ms.br = simd.new_gp32(); ms.bc = simd.new_gp32();
        simd.s_mov_u32(ms.cr, vregs[p.coord_r].xmm());
        simd.s_mov_u32(ms.cc_g, vregs[p.coord_c].xmm());
        if (has_sb) { cc.mov(ms.br, p.static_bound_r); cc.mov(ms.bc, p.static_bound_c); }
        else { simd.s_mov_u32(ms.br, vregs[p.bound_r].xmm()); simd.s_mov_u32(ms.bc, vregs[p.bound_c].xmm()); }
      }
      op_to_mem[oid] = static_cast<int32_t>(mem_states.size());
      mem_states.push_back(ms);
    }
  }

  const int32_t rem = TN % ctx.vl;
  const bool has_vec_chunks = (TN >= ctx.vl);
  const bool has_scalar_tail = (rem != 0);
  const bool can_static_masked_tail =
      has_scalar_tail && all_mem_raw32 &&
      (ctx.is_avx512 || (ctx.is_avx2 && rem >= 4));
  const bool uses_vec_acc = has_vec_chunks || can_static_masked_tail;

  const int32_t peak_live = fuse_estimate_cluster_peak_live(ir, cl);
  const int32_t local_acc_ways = fuse_choose_acc_ways(ctx, TN, peak_live);

  std::vector<RedState> red_states;
  std::vector<int32_t> op_to_red(ir.ops.size(), -1);
  int32_t max_acc_regs = 0;

  for (OpId oid : cl.tile_ops) {
    const Op& op = ir.ops[oid];
    if (!op.is<ReduceOpNode>()) continue;
    const auto& p = op.as<ReduceOpNode>();
    RedState rs;
    rs.oid = oid;
    rs.output = p.output;
    rs.rop = p.op;
    rs.axis = p.axis;
    if (promos != nullptr) {
      for (auto& pr : *promos) {
        if (pr.reduce_oid == oid) {
          rs.promoted = true;
          rs.promo = &pr;
          rs.acc_ways = pr.acc_ways;
          break;
        }
      }
    }
    if (!rs.promoted) {
      rs.acc_ways = local_acc_ways;
      const float id_v = fuse_reduce_identity_f32(p.op);
      if (p.axis == -1) {
        if (uses_vec_acc) {
          for (int32_t w = 0; w < rs.acc_ways; ++w) {
            rs.vaccs.push_back(emit_const_pool_f32_vec(ctx, id_v, true));
          }
        }
        if (has_scalar_tail) rs.sacc = emit_const_f32_vec(simd, id_v, false);
      } else if (is_tile_val(ir, p.output)) {
        rs.dst_tile = alloc_dense_tile(ctx, ir.values[p.output].type.shape);
        tile_bufs[p.output] = rs.dst_tile;
      }
    }
    max_acc_regs += rs.acc_ways;
    op_to_red[oid] = static_cast<int32_t>(red_states.size());
    red_states.push_back(rs);
  }

  const int32_t reg_limit = ctx.is_avx512 ? 26 : 12;
  const bool use_interleave_2 =
      (TN / ctx.vl >= 2) && (peak_live * 2 + hoisted_cnt + max_acc_regs <= reg_limit);

  auto load_operand = [&](ValId v, const ujit::Vec& cur_v, x86::Gp r_gp, x86::Gp c_gp,
                          int32_t c_const, bool is_vec, const StaticTailMask* tm) -> ujit::Vec {
    if (is_cl_def[v] && cur_v.is_valid()) return cur_v;
    if (!is_tile_val(ir, v)) {
      if (is_vec && hoisted_tile_vecs != nullptr && v < hoisted_tile_vecs->size() &&
          (*hoisted_tile_vecs)[v].is_valid()) {
        return (*hoisted_tile_vecs)[v];
      }
      const OpId def = ir.values[v].def_op;
      if (def != kInvalidOp && ir.ops[def].is<ConstF32Op>() &&
          ir.ops[def].as<ConstF32Op>().scalar_idx < 0) {
        return emit_const_pool_f32_vec(ctx, ir.ops[def].as<ConstF32Op>().value, is_vec);
      }
      if (def != kInvalidOp && ir.ops[def].is<ConstI32Op>() &&
          ir.ops[def].as<ConstI32Op>().scalar_idx < 0) {
        return emit_const_pool_i32_vec(ctx, ir.ops[def].as<ConstI32Op>().value, is_vec);
      }
      if (!is_vec) return vregs[v];
      ujit::Vec out = simd.new_vec();
      simd.v_broadcast_f32(out, vregs[v].xmm());
      return out;
    }
    const Shape& sh = ir.values[v].type.shape;
    auto [sm, sn] = fuse_tile_dims(sh);
    const TileBuf& tb = tile_bufs[v];
    x86::Gp row_ptr = tb.ptr;
    if (sm > 1 && r_gp.is_valid()) {
      row_ptr = simd.new_gp64();
      if (tb.is_dynamic_stride()) {
        cc.mov(row_ptr, r_gp);
        cc.imul(row_ptr, tb.row_stride_bytes);
        cc.add(row_ptr, tb.ptr);
      } else {
        x86::Gp ro = simd.new_gp64();
        cc.imul(ro, r_gp, tb.row_stride * 4);
        cc.lea(row_ptr, x86::ptr(tb.ptr, ro));
      }
    }
    if (sn == 1) {
      ujit::Vec s = simd.new_vec128();
      simd.v_loadu32_f32(s, x86::ptr(row_ptr, 0));
      if (!is_vec) return s;
      ujit::Vec out = simd.new_vec();
      simd.v_broadcast_f32(out, s.xmm());
      return out;
    }
    x86::Mem m = c_gp.is_valid() ? x86::ptr(row_ptr, c_gp, 2, c_const * 4)
                                 : x86::ptr(row_ptr, c_const * 4);
    if (!is_vec) {
      ujit::Vec s = simd.new_vec128();
      simd.v_loadu32_f32(s, m);
      return s;
    }
    ujit::Vec out = simd.new_vec();
    if (tm && tm->active) {
      if (ctx.is_avx512) cc.k(tm->k_rem).z().vmovups(out.zmm(), m);
      else cc.vmaskmovps(out.ymm(), tm->ymm_mask.ymm(), m);
    } else {
      simd.v_loaduvec_f32(out, m);
    }
    return out;
  };

  auto store_escaping = [&](ValId def_v, const ujit::Vec& val, x86::Gp r_gp, x86::Gp c_gp,
                            int32_t c_const, bool is_vec, const StaticTailMask* tm) {
    const TileBuf& dst = tile_bufs[def_v];
    x86::Gp dp = dst.ptr;
    if (TM > 1 && r_gp.is_valid()) {
      x86::Gp ro = simd.new_gp64();
      cc.imul(ro, r_gp, dst.row_stride * 4);
      dp = simd.new_gp64();
      cc.lea(dp, x86::ptr(dst.ptr, ro));
    }
    x86::Mem dm = c_gp.is_valid() ? x86::ptr(dp, c_gp, 2, c_const * 4)
                                  : x86::ptr(dp, c_const * 4);
    if (!is_vec) {
      simd.v_storeu32_f32(dm, val);
    } else if (tm && tm->active) {
      if (ctx.is_avx512) cc.k(tm->k_rem).vmovups(dm, val.zmm());
      else cc.vmaskmovps(dm, tm->ymm_mask.ymm(), val.ymm());
    } else {
      simd.v_storeuvec_f32(dm, val);
    }
  };

  // Unified W-way (W=1 or W=2) interleaved chunk emitter.
  auto emit_chunk_group = [&]<size_t W>(
      x86::Gp r_gp, x86::Gp c_gp, const std::array<int32_t, W>& c_offs,
      const std::array<int32_t, W>& acc_slots, bool is_vec, bool boundary_mode,
      x86::Gp scratch_ptr, const StaticTailMask* tm,
      std::vector<SmallVec<ujit::Vec, 4>>& row_vaccs, std::vector<ujit::Vec>& row_sacc) {
    std::vector<std::array<ujit::Vec, W>> cur_regs(ir.values.size());

    auto make_eo = [&](const MemOpState& ms, int32_t c_off) {
      x86::Gp eo = simd.new_gp64();
      if (c_gp.is_valid()) {
        cc.lea(eo, x86::ptr(ms.row_off, c_gp, 0, c_off));
      } else if (c_off != 0) {
        cc.lea(eo, x86::ptr(ms.row_off, c_off));
      } else {
        cc.mov(eo, ms.row_off);
      }
      return eo;
    };

    for (OpId oid : cl.tile_ops) {
      const Op& op = ir.ops[oid];
      ValId def_v = kInvalidVal;
      if (op.is<LoadOp>()) {
        const auto& p = op.as<LoadOp>();
        const MemOpState& ms = mem_states[static_cast<size_t>(op_to_mem[oid])];
        for (size_t w = 0; w < W; ++w) {
          if (boundary_mode && ms.has_bounds) {
            cur_regs[p.output][w] =
                fuse_emit_boundary_chunk_load(ctx, ms, r_gp, c_gp, c_offs[w], is_vec, scratch_ptr);
          } else {
            x86::Gp eo = make_eo(ms, c_offs[w]);
            ujit::Vec v = is_vec ? simd.new_vec() : simd.new_vec128();
            if (!is_vec) {
              emit_scalar_load_typed(ctx, v, ms.base, eo, ms.sdt);
            } else if (tm && tm->active) {
              if (ctx.is_avx512) cc.k(tm->k_rem).z().vmovups(v.zmm(), x86::ptr(ms.base, eo, 2));
              else cc.vmaskmovps(v.ymm(), tm->ymm_mask.ymm(), x86::ptr(ms.base, eo, 2));
            } else {
              emit_vec_load_typed(ctx, v, ms.base, eo, ms.sdt);
            }
            cur_regs[p.output][w] = v;
          }
        }
        def_v = p.output;
      } else if (op.is<StoreOp>()) {
        const auto& p = op.as<StoreOp>();
        const MemOpState& ms = mem_states[static_cast<size_t>(op_to_mem[oid])];
        for (size_t w = 0; w < W; ++w) {
          ujit::Vec val = load_operand(p.value, cur_regs[p.value][w], r_gp, c_gp, c_offs[w], is_vec, tm);
          if (boundary_mode && ms.has_bounds) {
            fuse_emit_boundary_chunk_store(ctx, ms, val, r_gp, c_gp, c_offs[w], is_vec, scratch_ptr);
          } else {
            x86::Gp eo = make_eo(ms, c_offs[w]);
            if (!is_vec) {
              emit_scalar_store_typed(ctx, ms.base, eo, val, ms.sdt);
            } else if (tm && tm->active) {
              if (ctx.is_avx512) cc.k(tm->k_rem).vmovups(x86::ptr(ms.base, eo, 2), val.zmm());
              else cc.vmaskmovps(x86::ptr(ms.base, eo, 2), tm->ymm_mask.ymm(), val.ymm());
            } else {
              emit_vec_store_typed(ctx, ms.base, eo, val, ms.sdt);
            }
          }
        }
      } else if (op.is<ElemOpNode>()) {
        const auto& p = op.as<ElemOpNode>();
        for (size_t w = 0; w < W; ++w) {
          ujit::Vec a = load_operand(p.inputs[0], cur_regs[p.inputs[0]][w], r_gp, c_gp, c_offs[w], is_vec, tm);
          ujit::Vec b = (p.inputs.size() >= 2)
                            ? load_operand(p.inputs[1], cur_regs[p.inputs[1]][w], r_gp, c_gp, c_offs[w], is_vec, tm) : a;
          ujit::Vec c = (p.inputs.size() >= 3)
                            ? load_operand(p.inputs[2], cur_regs[p.inputs[2]][w], r_gp, c_gp, c_offs[w], is_vec, tm) : a;
          cur_regs[p.output][w] = emit_elem_reg(ctx, p.op, a, b, c, is_vec);
        }
        def_v = p.output;
      } else if (op.is<IntElemOpNode>()) {
        const auto& p = op.as<IntElemOpNode>();
        for (size_t w = 0; w < W; ++w) {
          ujit::Vec a = load_operand(p.inputs[0], cur_regs[p.inputs[0]][w], r_gp, c_gp, c_offs[w], is_vec, tm);
          ujit::Vec b = (p.inputs.size() >= 2)
                            ? load_operand(p.inputs[1], cur_regs[p.inputs[1]][w], r_gp, c_gp, c_offs[w], is_vec, tm) : a;
          ujit::Vec c = (p.inputs.size() >= 3)
                            ? load_operand(p.inputs[2], cur_regs[p.inputs[2]][w], r_gp, c_gp, c_offs[w], is_vec, tm) : a;
          cur_regs[p.output][w] = emit_int_reg(ctx, p, a, b, c, is_vec);
        }
        def_v = p.output;
      } else if (op.is<CastOpNode>()) {
        const auto& p = op.as<CastOpNode>();
        for (size_t w = 0; w < W; ++w) {
          ujit::Vec a = load_operand(p.input, cur_regs[p.input][w], r_gp, c_gp, c_offs[w], is_vec, tm);
          cur_regs[p.output][w] = emit_cast_reg(ctx, p.op, a, is_vec);
        }
        def_v = p.output;
      } else if (op.is<ReduceOpNode>()) {
        const auto& p = op.as<ReduceOpNode>();
        const size_t ri = static_cast<size_t>(op_to_red[oid]);
        RedState& rs = red_states[ri];
        for (size_t w = 0; w < W; ++w) {
          ujit::Vec v = load_operand(p.input, cur_regs[p.input][w], r_gp, c_gp, c_offs[w], is_vec, tm);
          if (is_vec && tm && tm->active) v = fuse_mask_reduce_lanes(ctx, rs.rop, v, *tm);
          if (rs.promoted) {
            const size_t slot = static_cast<size_t>(acc_slots[w] % rs.promo->acc_ways);
            if (is_vec) fuse_comb_v_f32(simd, rs.rop, rs.promo->vaccs[slot], rs.promo->vaccs[slot], v);
            else fuse_comb_s_f32(simd, rs.rop, rs.promo->sacc, rs.promo->sacc, v);
          } else if (rs.axis == -1) {
            const size_t slot = static_cast<size_t>(acc_slots[w] % rs.acc_ways);
            if (is_vec) fuse_comb_v_f32(simd, rs.rop, rs.vaccs[slot], rs.vaccs[slot], v);
            else fuse_comb_s_f32(simd, rs.rop, rs.sacc, rs.sacc, v);
          } else {
            const size_t slot = static_cast<size_t>(acc_slots[w] % rs.acc_ways);
            if (is_vec) fuse_comb_v_f32(simd, rs.rop, row_vaccs[ri][slot], row_vaccs[ri][slot], v);
            else fuse_comb_s_f32(simd, rs.rop, row_sacc[ri], row_sacc[ri], v);
          }
        }
      }

      if (def_v != kInvalidVal && is_escaping[def_v]) {
        for (size_t w = 0; w < W; ++w) {
          store_escaping(def_v, cur_regs[def_v][w], r_gp, c_gp, c_offs[w], is_vec, tm);
        }
      }
    }
  };

  auto emit_domain = [&](bool boundary_mode, x86::Gp scratch_ptr) {
    for (auto& ms : mem_states) {
      ms.row_off = simd.new_gp64();
      cc.mov(ms.row_off, ms.off0);
    }

    StaticTailMask tail_mask{};
    const bool use_masked_tail = !boundary_mode && can_static_masked_tail;
    if (use_masked_tail) tail_mask = fuse_make_static_tail_mask(ctx, rem);

    x86::Gp r_gp{};
    asmjit::Label l_rcond, l_rdone;
    if (TM > 1) {
      r_gp = simd.new_gp64("cl_r");
      cc.xor_(r_gp, r_gp);
      l_rcond = cc.new_label();
      l_rdone = cc.new_label();
      cc.bind(l_rcond);
      cc.cmp(r_gp, TM);
      cc.jge(l_rdone);
    }

    std::vector<SmallVec<ujit::Vec, 4>> row_vaccs(red_states.size());
    std::vector<ujit::Vec> row_sacc(red_states.size());
    for (size_t ri = 0; ri < red_states.size(); ++ri) {
      const auto& rs = red_states[ri];
      if (!rs.promoted && rs.axis == 1) {
        const float id_v = fuse_reduce_identity_f32(rs.rop);
        if (uses_vec_acc) {
          for (int32_t w = 0; w < rs.acc_ways; ++w) {
            row_vaccs[ri].push_back(emit_const_pool_f32_vec(ctx, id_v, true));
          }
        }
        if (has_scalar_tail) row_sacc[ri] = emit_const_f32_vec(simd, id_v, false);
      }
    }

    const int32_t c_vec_end = (TN / ctx.vl) * ctx.vl;
    const int32_t n_vec_chunks = TN / ctx.vl;
    if (c_vec_end > 0) {
      if (!boundary_mode && n_vec_chunks <= 4) {
        int32_t ci = 0;
        if (use_interleave_2) {
          for (; ci + 2 <= n_vec_chunks; ci += 2) {
            emit_chunk_group.template operator()<2>(
                r_gp, x86::Gp{}, {ci * ctx.vl, (ci + 1) * ctx.vl}, {ci, ci + 1},
                true, false, scratch_ptr, nullptr, row_vaccs, row_sacc);
          }
        }
        for (; ci < n_vec_chunks; ++ci) {
          emit_chunk_group.template operator()<1>(
              r_gp, x86::Gp{}, {ci * ctx.vl}, {ci},
              true, false, scratch_ptr, nullptr, row_vaccs, row_sacc);
        }
      } else if (!boundary_mode && use_interleave_2) {
        const int32_t c_pair_end = (n_vec_chunks / 2) * 2 * ctx.vl;
        x86::Gp c_gp = simd.new_gp64("cl_c2");
        cc.xor_(c_gp, c_gp);
        asmjit::Label l_ccond = cc.new_label(), l_cdone = cc.new_label();
        cc.bind(l_ccond);
        cc.cmp(c_gp, c_pair_end);
        cc.jge(l_cdone);
        emit_chunk_group.template operator()<2>(
            r_gp, c_gp, {0, ctx.vl}, {0, 1},
            true, false, scratch_ptr, nullptr, row_vaccs, row_sacc);
        cc.add(c_gp, ctx.vl * 2);
        cc.jmp(l_ccond);
        cc.bind(l_cdone);
        if (c_pair_end < c_vec_end) {
          emit_chunk_group.template operator()<1>(
              r_gp, x86::Gp{}, {c_pair_end}, {0},
              true, false, scratch_ptr, nullptr, row_vaccs, row_sacc);
        }
      } else {
        x86::Gp c_gp = simd.new_gp64("cl_c");
        cc.xor_(c_gp, c_gp);
        asmjit::Label l_ccond = cc.new_label(), l_cdone = cc.new_label();
        cc.bind(l_ccond);
        cc.cmp(c_gp, c_vec_end);
        cc.jge(l_cdone);
        emit_chunk_group.template operator()<1>(
            r_gp, c_gp, {0}, {0},
            true, boundary_mode, scratch_ptr, nullptr, row_vaccs, row_sacc);
        cc.add(c_gp, ctx.vl);
        cc.jmp(l_ccond);
        cc.bind(l_cdone);
      }
    }

    if (has_scalar_tail) {
      if (use_masked_tail) {
        emit_chunk_group.template operator()<1>(
            r_gp, x86::Gp{}, {c_vec_end}, {0},
            true, false, scratch_ptr, &tail_mask, row_vaccs, row_sacc);
      } else if (!boundary_mode && rem <= 4) {
        for (int32_t c = c_vec_end; c < TN; ++c) {
          emit_chunk_group.template operator()<1>(
              r_gp, x86::Gp{}, {c}, {0},
              false, false, scratch_ptr, nullptr, row_vaccs, row_sacc);
        }
      } else {
        x86::Gp c_gp = simd.new_gp64("cl_cs");
        simd.mov(c_gp, c_vec_end);
        asmjit::Label l_scond = cc.new_label(), l_sdone = cc.new_label();
        cc.bind(l_scond);
        cc.cmp(c_gp, TN);
        cc.jge(l_sdone);
        emit_chunk_group.template operator()<1>(
            r_gp, c_gp, {0}, {0},
            false, boundary_mode, scratch_ptr, nullptr, row_vaccs, row_sacc);
        cc.add(c_gp, 1);
        cc.jmp(l_scond);
        cc.bind(l_sdone);
      }
    }

    for (size_t ri = 0; ri < red_states.size(); ++ri) {
      const auto& rs = red_states[ri];
      if (rs.promoted || rs.axis != 1) continue;
      ujit::Vec acc{};
      if (uses_vec_acc) {
        fuse_fold_vaccs(simd, rs.rop, row_vaccs[ri]);
        acc = emit_hreduce_f32(ctx, rs.rop, row_vaccs[ri][0]);
        if (has_scalar_tail) fuse_comb_s_f32(simd, rs.rop, acc, acc, row_sacc[ri]);
      } else {
        acc = row_sacc[ri];
      }
      if (is_tile_val(ir, rs.output)) {
        x86::Mem dm = (TM > 1 && r_gp.is_valid()) ? x86::ptr(rs.dst_tile.ptr, r_gp, 2)
                                                  : x86::ptr(rs.dst_tile.ptr, 0);
        simd.v_storeu32_f32(dm, acc);
      } else {
        vregs[rs.output] = acc;
      }
    }

    if (TM > 1) {
      for (auto& ms : mem_states) cc.add(ms.row_off, ms.sr);
      cc.add(r_gp, 1);
      cc.jmp(l_rcond);
      cc.bind(l_rdone);
    }
  };

  if (!any_dynamic_bounds) {
    emit_domain(false, x86::Gp{});
  } else {
    asmjit::Label l_slow = cc.new_label();
    asmjit::Label l_done = cc.new_label();
    x86::Gp tmp = simd.new_gp32();
    for (const auto& ms : mem_states) {
      if (!ms.has_bounds) continue;
      cc.test(ms.cr, ms.cr);
      cc.js(l_slow);
      cc.test(ms.cc_g, ms.cc_g);
      cc.js(l_slow);
      cc.lea(tmp, x86::ptr(ms.cr, TM));
      cc.cmp(tmp, ms.br);
      cc.jg(l_slow);
      cc.lea(tmp, x86::ptr(ms.cc_g, TN));
      cc.cmp(tmp, ms.bc);
      cc.jg(l_slow);
    }
    emit_domain(false, x86::Gp{});
    cc.jmp(l_done);

    cc.bind(l_slow);
    x86::Gp scratch_ptr = alloc_bytes_stack(ctx, static_cast<uint32_t>(ctx.vl * 4));
    emit_domain(true, scratch_ptr);
    cc.bind(l_done);
  }

  for (auto& rs : red_states) {
    if (rs.promoted || rs.axis != -1) continue;
    ujit::Vec acc{};
    if (uses_vec_acc) {
      fuse_fold_vaccs(simd, rs.rop, rs.vaccs);
      acc = emit_hreduce_f32(ctx, rs.rop, rs.vaccs[0]);
      if (has_scalar_tail) fuse_comb_s_f32(simd, rs.rop, acc, acc, rs.sacc);
    } else {
      acc = rs.sacc;
    }
    if (is_tile_val(ir, rs.output)) {
      TileBuf dst = alloc_dense_tile(ctx, ir.values[rs.output].type.shape);
      simd.v_storeu32_f32(x86::ptr(dst.ptr, 0), acc);
      tile_bufs[rs.output] = dst;
    } else {
      vregs[rs.output] = acc;
    }
  }
}

void emit_region_with_plan(EmitCtx& ctx, RegionId rid, const RegionTilePlan& plan,
                           const std::vector<x86::Gp>& indices,
                           std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs,
                           const std::vector<uint8_t>* in_place_ops,
                           const std::vector<ValId>* in_place_dst_vals,
                           const std::vector<ujit::Vec>* hoisted_tile_vecs,
                           int32_t hoisted_cnt,
                           std::vector<VerticalRedPromo>* promos) {
  for (const auto& item : plan.items) {
    if (item.is_cluster) {
      emit_tile_cluster(ctx, plan.clusters[item.cluster_idx], indices, vregs, tile_bufs,
                        hoisted_tile_vecs, hoisted_cnt, promos, rid);
    } else {
      emit_single_op(ctx, item.single_oid, indices, vregs, tile_bufs, false, 0,
                     nullptr, nullptr, in_place_ops, nullptr, in_place_dst_vals);
    }
  }
}

}  // namespace

bool try_emit_fused_tile_region(EmitCtx& ctx, RegionId rid, const std::vector<x86::Gp>& indices,
                                std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs,
                                const std::vector<uint8_t>* in_place_ops,
                                const std::vector<ValId>* in_place_dst_vals) {
  RegionTilePlan plan = fuse_analyze_region_tile_clusters(ctx, rid, nullptr);
  if (!plan.has_any_cluster) return false;
  emit_region_with_plan(ctx, rid, plan, indices, vregs, tile_bufs,
                        in_place_ops, in_place_dst_vals, nullptr, 0, nullptr);
  return true;
}

bool try_emit_fused_tile_for(EmitCtx& ctx, const ForOp& op, const std::vector<x86::Gp>& indices,
                             std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs) {
  auto promos = fuse_analyze_for_vertical_reductions(ctx, op);
  RegionTilePlan plan = fuse_analyze_region_tile_clusters(ctx, op.body, &promos);
  if (!plan.has_any_cluster) return false;

  std::vector<int32_t> op_to_cluster(ctx.ir.ops.size(), -1);
  for (size_t ci = 0; ci < plan.clusters.size(); ++ci) {
    for (OpId oid : plan.clusters[ci].tile_ops) op_to_cluster[oid] = static_cast<int32_t>(ci);
  }
  bool dropped = false;
  for (auto it = promos.begin(); it != promos.end();) {
    if (op_to_cluster[it->reduce_oid] < 0) {
      it = promos.erase(it);
      dropped = true;
    } else {
      const auto& cl = plan.clusters[static_cast<size_t>(op_to_cluster[it->reduce_oid])];
      const int32_t pl = fuse_estimate_cluster_peak_live(ctx.ir, cl);
      it->acc_ways = fuse_choose_acc_ways(ctx, it->tn, pl);
      ++it;
    }
  }
  if (dropped) {
    plan = fuse_analyze_region_tile_clusters(ctx, op.body, &promos);
    if (!plan.has_any_cluster) return false;
  }

  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const size_t n_iter = op.iter_args.size();

  std::vector<uint8_t> is_iter_promoted(n_iter, 0);
  for (const auto& pr : promos) is_iter_promoted[pr.iter_idx] = 1;

  const ForInPlacePlan ip = analyze_for_in_place(ctx.ir, op);

  for (size_t i = 0; i < n_iter; ++i) {
    if (is_iter_promoted[i]) continue;
    ValId iv = op.iter_args[i];
    ValId init_v = op.init_args[i];
    if (is_tile_val(ctx.ir, iv)) {
      tile_bufs[iv] = alloc_dense_tile(ctx, ctx.ir.values[iv].type.shape);
      emit_tile_copy(ctx, tile_bufs[iv], tile_bufs[init_v], ctx.ir.values[iv].type.shape);
    } else {
      ujit::Vec acc = simd.new_vec128();
      simd.v_mov(acc, vregs[init_v]);
      vregs[iv] = acc;
    }
  }
  for (auto& pr : promos) {
    for (int32_t w = 0; w < pr.acc_ways; ++w) {
      ujit::Vec va = simd.new_vec();
      if (pr.rop == ReduceOp::Sum) simd.v_zero_f(va);
      else simd.v_broadcast_f32(va, vregs[pr.init_val].xmm());
      pr.vaccs.push_back(va);
    }
    if (pr.has_scalar_tail) {
      pr.sacc = simd.new_vec128();
      if (pr.rop == ReduceOp::Sum) simd.v_zero_f(pr.sacc);
      else simd.v_mov(pr.sacc, vregs[pr.init_val]);
    }
  }

  auto [hoisted_tile_vecs, hoisted_cnt] = fuse_hoist_for_tile_consts(ctx, op, plan, vregs);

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
  emit_region_with_plan(ctx, op.body, plan, sub_indices, vregs, tile_bufs,
                        &ip.dot_in_place, &ip.elem_in_place_dst,
                        &hoisted_tile_vecs, hoisted_cnt, &promos);

  for (OpId oid : ctx.ir.regions[op.body].ops) {
    const Op& yop = ctx.ir.ops[oid];
    if (!yop.erased && yop.is<YieldOp>()) {
      const auto& yp = yop.as<YieldOp>();
      for (size_t i = 0; i < yp.values.size(); ++i) {
        if (is_iter_promoted[i]) continue;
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
    if (is_iter_promoted[i]) continue;
    ValId ov = op.outputs[i];
    ValId iv = op.iter_args[i];
    if (is_tile_val(ctx.ir, ov)) tile_bufs[ov] = tile_bufs[iv];
    else vregs[ov] = vregs[iv];
  }
  for (auto& pr : promos) {
    fuse_fold_vaccs(simd, pr.rop, pr.vaccs);
    ujit::Vec hr = emit_hreduce_f32(ctx, pr.rop, pr.vaccs[0]);
    if (pr.has_scalar_tail) fuse_comb_s_f32(simd, pr.rop, hr, hr, pr.sacc);
    if (pr.rop == ReduceOp::Sum) simd.s_add_f32(hr, hr, vregs[pr.init_val]);
    vregs[op.outputs[pr.iter_idx]] = hr;
  }
  return true;
}

}  // namespace tileir::ujit_detail
