module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;

namespace tileir::ujit_detail {

namespace {

bool eval_static_i32(const KernelIR& ir, ValId v, int32_t& out) {
  if (v == kInvalidVal || v >= ir.values.size()) return false;
  const OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return false;
  const Op& op = ir.ops[def];
  if (op.is<ConstI32Op>() && op.as<ConstI32Op>().scalar_idx < 0) {
    out = op.as<ConstI32Op>().value;
    return true;
  }
  return false;
}

bool eval_coord_range(const EmitCtx& ctx, ValId v, int32_t& out_min, int32_t& out_max) {
  int32_t c = 0;
  if (eval_static_i32(ctx.ir, v, c)) {
    out_min = out_max = c;
    return true;
  }
  if (v == kInvalidVal || v >= ctx.ir.values.size()) return false;
  const OpId def = ctx.ir.values[v].def_op;
  if (def == kInvalidOp || def >= ctx.ir.ops.size()) return false;
  const Op& op = ctx.ir.ops[def];
  if (op.is<IndexOp>()) {
    const auto& ip = op.as<IndexOp>();
    const size_t d = static_cast<size_t>(ip.dim_idx);
    if (d < ctx.loop_ranges.size() && ctx.loop_ranges[d].known) {
      int32_t a = ctx.loop_ranges[d].min_val * ip.scale;
      int32_t b = ctx.loop_ranges[d].max_val * ip.scale;
      out_min = std::min(a, b);
      out_max = std::max(a, b);
      return true;
    }
    return false;
  }
  if (op.is<IntElemOpNode>()) {
    const auto& p = op.as<IntElemOpNode>();
    if (p.inputs.size() == 2) {
      int32_t lmin = 0, lmax = 0, rmin = 0, rmax = 0;
      if (eval_coord_range(ctx, p.inputs[0], lmin, lmax) &&
          eval_coord_range(ctx, p.inputs[1], rmin, rmax)) {
        if (p.op == IntOp::Add) {
          out_min = lmin + rmin;
          out_max = lmax + rmax;
          return true;
        }
        if (p.op == IntOp::Mul && rmin >= 0 && lmin >= 0) {
          out_min = lmin * rmin;
          out_max = lmax * rmax;
          return true;
        }
      }
    }
  }
  return false;
}



}  // namespace

bool dim_statically_nonneg(const EmitCtx& ctx, ValId coord_v) {
  int32_t cmin = 0, cmax = 0;
  return eval_coord_range(ctx, coord_v, cmin, cmax) && cmin >= 0;
}

bool dim_statically_inbounds(const EmitCtx& ctx, ValId coord_v, ValId bound_v, int32_t tile_dim) {
  int32_t bound = 0;
  if (!eval_static_i32(ctx.ir, bound_v, bound)) return false;
  int32_t cmin = 0, cmax = 0;
  if (!eval_coord_range(ctx, coord_v, cmin, cmax)) return false;
  return cmin >= 0 && (cmax + tile_dim) <= bound;
}

namespace {

bool dim_statically_inbounds_const(const EmitCtx& ctx, ValId coord_v, int32_t bound, int32_t tile_dim) {
  int32_t cmin = 0, cmax = 0;
  if (!eval_coord_range(ctx, coord_v, cmin, cmax)) return false;
  return cmin >= 0 && (cmax + tile_dim) <= bound;
}

template <typename MemOpT>
bool tile_op_has_bounds_spec(const MemOpT& op) noexcept {
  return (op.bound_r != kInvalidVal && op.bound_c != kInvalidVal) ||
         (op.static_bound_r > 0 && op.static_bound_c > 0);
}

template <typename MemOpT>
bool tile_op_statically_inbounds(const EmitCtx& ctx, const MemOpT& op, int32_t TM, int32_t TN) {
  if (op.static_bound_r > 0 && op.static_bound_c > 0) {
    return dim_statically_inbounds_const(ctx, op.coord_r, op.static_bound_r, TM) &&
           dim_statically_inbounds_const(ctx, op.coord_c, op.static_bound_c, TN);
  }
  if (op.bound_r == kInvalidVal && op.bound_c == kInvalidVal) return true;
  if (op.bound_r == kInvalidVal || op.bound_c == kInvalidVal) return false;
  return dim_statically_inbounds(ctx, op.coord_r, op.bound_r, TM) &&
         dim_statically_inbounds(ctx, op.coord_c, op.bound_c, TN);
}

template <typename MemOpT>
x86::Gp emit_tile_base_offset(EmitCtx& ctx, const MemOpT& op,
                              const std::vector<ujit::Vec>& vregs,
                              int32_t sr, int32_t sc, const char* tag) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  x86::Gp off0 = simd.new_gp64(tag);
  if (op.offset_val != kInvalidVal) {
    x86::Gp t32 = simd.new_gp32();
    simd.s_mov_u32(t32, vregs[op.offset_val].xmm());
    cc.movsxd(off0, t32);
  } else {
    simd.mov(off0, 0);
  }
  if (op.coord_addr) {
    if (sr != 0) {
      x86::Gp r32 = simd.new_gp32(), r64 = simd.new_gp64();
      simd.s_mov_u32(r32, vregs[op.coord_r].xmm());
      cc.movsxd(r64, r32);
      if (sr != 1) cc.imul(r64, r64, sr);
      cc.add(off0, r64);
    }
    if (sc != 0) {
      x86::Gp c32 = simd.new_gp32(), c64 = simd.new_gp64();
      simd.s_mov_u32(c32, vregs[op.coord_c].xmm());
      cc.movsxd(c64, c32);
      if (sc != 1) cc.imul(c64, c64, sc);
      cc.add(off0, c64);
    }
  }
  return off0;
}

template <typename MemOpT>
void emit_load_tile_bounds_gprs(EmitCtx& ctx, const MemOpT& op,
                                const std::vector<ujit::Vec>& vregs,
                                x86::Gp cr, x86::Gp cc_g, x86::Gp br, x86::Gp bc) {
  ctx.simd.s_mov_u32(cr, vregs[op.coord_r].xmm());
  ctx.simd.s_mov_u32(cc_g, vregs[op.coord_c].xmm());
  if (op.static_bound_r > 0) {
    ctx.cc.mov(br, op.static_bound_r);
    ctx.cc.mov(bc, op.static_bound_c);
  } else {
    ctx.simd.s_mov_u32(br, vregs[op.bound_r].xmm());
    ctx.simd.s_mov_u32(bc, vregs[op.bound_c].xmm());
  }
}

x86::Gp emit_clamp_valid_extent(EmitCtx& ctx, x86::Gp coord, x86::Gp bound, int32_t tile_dim) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  x86::Gp ext = simd.new_gp32("vext");
  x86::Gp zero = simd.new_gp32();
  x86::Gp cap = simd.new_gp32();
  cc.mov(ext, bound);
  cc.sub(ext, coord);
  cc.xor_(zero, zero);
  cc.cmp(ext, zero);
  cc.cmovl(ext, zero);
  simd.mov(cap, tile_dim);
  cc.cmp(ext, cap);
  cc.cmovg(ext, cap);
  return ext;
}



bool used_only_by_dot_operands(const KernelIR& ir, ValId v) {
  bool has_dot_use = false;
  for (const Op& op : ir.ops) {
    bool used_here = false;
    std::visit([&](const auto& node) {
      using T = std::decay_t<decltype(node)>;
      if constexpr (std::is_same_v<T, DotOpNode>) {
        if (node.lhs == v || node.rhs == v) has_dot_use = true;
        if (node.acc == v) used_here = true;
      } else if constexpr (std::is_same_v<T, StoreOp>) {
        if (node.value == v || node.offset_val == v || node.mask_val == v ||
            node.coord_r == v || node.coord_c == v || node.bound_r == v || node.bound_c == v)
          used_here = true;
      } else if constexpr (std::is_same_v<T, ElemOpNode> || std::is_same_v<T, IntElemOpNode>) {
        for (ValId in : node.inputs) if (in == v) used_here = true;
      } else if constexpr (std::is_same_v<T, CastOpNode> || std::is_same_v<T, ReduceOpNode>) {
        if (node.input == v) used_here = true;
      } else if constexpr (std::is_same_v<T, ForOp>) {
        for (ValId in : node.init_args) if (in == v) used_here = true;
      } else if constexpr (std::is_same_v<T, YieldOp>) {
        for (ValId in : node.values) if (in == v) used_here = true;
      }
    }, op.payload);
    if (used_here) return false;
  }
  return has_dot_use;
}



void emit_tile_fill_vec(EmitCtx& ctx, x86::Gp dst, int32_t total,
                        const ujit::Vec& vv, const ujit::Vec& vs) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const int32_t v_total = (total / ctx.vl) * ctx.vl;
  if (v_total >= ctx.vl * 8) {
    x86::Gp p = simd.new_gp64();
    x86::Gp rem = simd.new_gp64();
    cc.mov(p, dst);
    simd.mov(rem, v_total / ctx.vl);
    asmjit::Label l_loop = cc.new_label();
    cc.bind(l_loop);
    simd.v_storeuvec_f32(x86::ptr(p, 0), vv);
    cc.add(p, ctx.vl * 4);
    cc.sub(rem, 1);
    cc.jnz(l_loop);
  } else {
    for (int32_t i = 0; i < v_total; i += ctx.vl) {
      simd.v_storeuvec_f32(x86::ptr(dst, i * 4), vv);
    }
  }
  for (int32_t i = v_total; i < total; ++i) {
    simd.v_storeu32_f32(x86::ptr(dst, i * 4), vs.xmm());
  }
}

void emit_interior_bounds_branch(EmitCtx& ctx, x86::Gp cr, x86::Gp cc_g,
                                 x86::Gp br, x86::Gp bc, int32_t TM, int32_t TN,
                                 asmjit::Label l_slow) {
  auto& cc = ctx.cc;
  x86::Gp tmp = ctx.simd.new_gp32();
  cc.test(cr, cr);
  cc.js(l_slow);
  cc.test(cc_g, cc_g);
  cc.js(l_slow);
  cc.lea(tmp, x86::ptr(cr, TM));
  cc.cmp(tmp, br);
  cc.jg(l_slow);
  cc.lea(tmp, x86::ptr(cc_g, TN));
  cc.cmp(tmp, bc);
  cc.jg(l_slow);
}

void emit_row_load_unchecked(EmitCtx& ctx, x86::Gp base, x86::Gp row_off, x86::Gp dst_row,
                             int32_t TN, int32_t sc, DType sdt, bool vec_ok) {
  int32_t c = 0;
  const bool raw32 = (sdt == DType::F32 || sdt == DType::I32 || sdt == DType::Index);
  if (vec_ok) {
    for (; c + ctx.vl <= TN; c += ctx.vl) {
      x86::Gp eo = ctx.simd.new_gp64();
      ctx.cc.lea(eo, x86::ptr(row_off, c));
      ujit::Vec v = ctx.simd.new_vec();
      emit_vec_load_typed(ctx, v, base, eo, sdt);
      ctx.simd.v_storeuvec_f32(x86::ptr(dst_row, c * 4), v);
    }
    if (raw32 && ctx.is_avx2 && c + 8 <= TN) {
      x86::Gp eo = ctx.simd.new_gp64();
      ctx.cc.lea(eo, x86::ptr(row_off, c));
      ujit::Vec v = ctx.simd.new_vec256();
      ctx.cc.vmovups(v.ymm(), x86::ptr(base, eo, 2));
      ctx.cc.vmovups(x86::ptr(dst_row, c * 4), v.ymm());
      c += 8;
    }
    if (raw32 && c + 4 <= TN) {
      x86::Gp eo = ctx.simd.new_gp64();
      ctx.cc.lea(eo, x86::ptr(row_off, c));
      ujit::Vec v = ctx.simd.new_vec128();
      if (ctx.is_avx2) {
        ctx.cc.vmovups(v.xmm(), x86::ptr(base, eo, 2));
        ctx.cc.vmovups(x86::ptr(dst_row, c * 4), v.xmm());
      } else {
        ctx.cc.movups(v.xmm(), x86::ptr(base, eo, 2));
        ctx.cc.movups(x86::ptr(dst_row, c * 4), v.xmm());
      }
      c += 4;
    }
  }
  for (; c < TN; ++c) {
    x86::Gp eo = ctx.simd.new_gp64();
    ctx.cc.lea(eo, x86::ptr(row_off, c * sc));
    ujit::Vec sv = ctx.simd.new_vec128();
    emit_scalar_load_typed(ctx, sv, base, eo, sdt);
    ctx.simd.v_storeu32_f32(x86::ptr(dst_row, c * 4), sv);
  }
}

void emit_row_store_unchecked(EmitCtx& ctx, x86::Gp base, x86::Gp row_off, x86::Gp src_row,
                              int32_t TN, int32_t sc, DType sdt, bool vec_ok) {
  int32_t c = 0;
  const bool raw32 = (sdt == DType::F32 || sdt == DType::I32 || sdt == DType::Index);
  if (vec_ok) {
    for (; c + ctx.vl <= TN; c += ctx.vl) {
      x86::Gp eo = ctx.simd.new_gp64();
      ctx.cc.lea(eo, x86::ptr(row_off, c));
      ujit::Vec v = ctx.simd.new_vec();
      ctx.simd.v_loaduvec_f32(v, x86::ptr(src_row, c * 4));
      emit_vec_store_typed(ctx, base, eo, v, sdt);
    }
    if (raw32 && ctx.is_avx2 && c + 8 <= TN) {
      x86::Gp eo = ctx.simd.new_gp64();
      ctx.cc.lea(eo, x86::ptr(row_off, c));
      ujit::Vec v = ctx.simd.new_vec256();
      ctx.cc.vmovups(v.ymm(), x86::ptr(src_row, c * 4));
      ctx.cc.vmovups(x86::ptr(base, eo, 2), v.ymm());
      c += 8;
    }
    if (raw32 && c + 4 <= TN) {
      x86::Gp eo = ctx.simd.new_gp64();
      ctx.cc.lea(eo, x86::ptr(row_off, c));
      ujit::Vec v = ctx.simd.new_vec128();
      if (ctx.is_avx2) {
        ctx.cc.vmovups(v.xmm(), x86::ptr(src_row, c * 4));
        ctx.cc.vmovups(x86::ptr(base, eo, 2), v.xmm());
      } else {
        ctx.cc.movups(v.xmm(), x86::ptr(src_row, c * 4));
        ctx.cc.movups(x86::ptr(base, eo, 2), v.xmm());
      }
      c += 4;
    }
  }
  for (; c < TN; ++c) {
    x86::Gp eo = ctx.simd.new_gp64();
    ctx.cc.lea(eo, x86::ptr(row_off, c * sc));
    ujit::Vec sv = ctx.simd.new_vec128();
    ctx.simd.v_loadu32_f32(sv, x86::ptr(src_row, c * 4));
    emit_scalar_store_typed(ctx, base, eo, sv, sdt);
  }
}

// Fast AVX-512 masked boundary store for contiguous non-negative F32 tiles.
void emit_tile_store_masked_avx512(EmitCtx& ctx, x86::Gp base, x86::Gp off0,
                                   const TileBuf& src, int32_t sr,
                                   x86::Gp vr, x86::Gp vc) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  asmjit::Label l_end = cc.new_label();
  x86::Gp r_rem = simd.new_gp64();
  x86::Gp c_tot = simd.new_gp64();
  cc.movsxd(r_rem, vr);
  cc.movsxd(c_tot, vc);
  cc.test(r_rem, r_rem);
  cc.jle(l_end);
  cc.test(c_tot, c_tot);
  cc.jle(l_end);

  x86::Gp c_full = simd.new_gp64();
  x86::Gp c_tail = simd.new_gp64();
  cc.mov(c_full, c_tot);
  cc.and_(c_full, ~int64_t{15});
  cc.mov(c_tail, c_tot);
  cc.and_(c_tail, 15);

  alignas(32) static constexpr uint16_t kMasks[16] = {
      0x0000, 0x0001, 0x0003, 0x0007, 0x000F, 0x001F, 0x003F, 0x007F,
      0x00FF, 0x01FF, 0x03FF, 0x07FF, 0x0FFF, 0x1FFF, 0x3FFF, 0x7FFF};
  x86::Mem m_tbl = cc.new_const(asmjit::ConstPoolScope::kLocal, kMasks, sizeof(kMasks));
  x86::Gp tbl_p = simd.new_gp64();
  cc.lea(tbl_p, m_tbl);
  x86::KReg k_tail = cc.new_kw("st_kmask");
  cc.kmovw(k_tail, x86::word_ptr(tbl_p, c_tail, 1));

  x86::Gp dst_row = simd.new_gp64();
  x86::Gp src_row = simd.new_gp64();
  cc.lea(dst_row, x86::ptr(base, off0, 2));
  cc.mov(src_row, src.ptr);

  asmjit::Label l_row = cc.new_label();
  cc.bind(l_row);
  x86::Gp c_idx = simd.new_gp64();
  cc.xor_(c_idx, c_idx);
  asmjit::Label l_vec = cc.new_label(), l_tail = cc.new_label(), l_rnext = cc.new_label();
  cc.bind(l_vec);
  cc.cmp(c_idx, c_full);
  cc.jge(l_tail);
  {
    ujit::Vec v = simd.new_vec();
    simd.v_loaduvec_f32(v, x86::ptr(src_row, c_idx, 2));
    simd.v_storeuvec_f32(x86::ptr(dst_row, c_idx, 2), v);
  }
  cc.add(c_idx, 16);
  cc.jmp(l_vec);

  cc.bind(l_tail);
  cc.test(c_tail, c_tail);
  cc.jz(l_rnext);
  {
    ujit::Vec v = simd.new_vec();
    cc.k(k_tail).z().vmovups(v.zmm(), x86::ptr(src_row, c_idx, 2));
    cc.k(k_tail).vmovups(x86::ptr(dst_row, c_idx, 2), v.zmm());
  }
  cc.bind(l_rnext);
  cc.add(dst_row, sr * 4);
  cc.add(src_row, src.row_stride * 4);
  cc.sub(r_rem, 1);
  cc.jnz(l_row);
  cc.bind(l_end);
}

}  // namespace

TileBuf emit_tile_const_f32(EmitCtx& ctx, const ConstF32Op& op) {
  const Shape& sh = ctx.ir.values[op.output].type.shape;
  TileBuf dst = alloc_dense_tile(ctx, sh);
  int32_t total = static_cast<int32_t>(shape_numel(sh));
  ujit::Vec vv = emit_const_f32_vec(ctx.simd, op.value, true);
  emit_tile_fill_vec(ctx, dst.ptr, total, vv, vv);
  return dst;
}

TileBuf emit_tile_const_i32(EmitCtx& ctx, const ConstI32Op& op) {
  const Shape& sh = ctx.ir.values[op.output].type.shape;
  TileBuf dst = alloc_dense_tile(ctx, sh);
  int32_t total = static_cast<int32_t>(shape_numel(sh));
  if (sh.size() == 2 && (op.step_r != 0 || op.step_c != 0)) {
    const int32_t TM = sh[0], TN = sh[1];
    std::vector<int32_t> vals(static_cast<size_t>(total));
    for (int32_t r = 0; r < TM; ++r) {
      for (int32_t c = 0; c < TN; ++c) {
        vals[static_cast<size_t>(r) * TN + c] = op.value + r * op.step_r + c * op.step_c;
      }
    }
    x86::Mem pool = ctx.cc.new_const(asmjit::ConstPoolScope::kLocal, vals.data(),
                                     vals.size() * sizeof(int32_t));
    x86::Gp src = ctx.simd.new_gp64("iota_src");
    ctx.cc.lea(src, pool);
    int32_t i = 0;
    for (; i + ctx.vl <= total; i += ctx.vl) {
      ujit::Vec v = ctx.simd.new_vec();
      ctx.simd.v_loaduvec_u32(v, x86::ptr(src, i * 4));
      ctx.simd.v_storeuvec_f32(x86::ptr(dst.ptr, i * 4), v);
    }
    for (; i < total; ++i) {
      ujit::Vec v = ctx.simd.new_vec128();
      ctx.simd.v_loadu32_f32(v, x86::ptr(src, i * 4));
      ctx.simd.v_storeu32_f32(x86::ptr(dst.ptr, i * 4), v);
    }
    return dst;
  }
  ujit::Vec vv = emit_const_i32_vec(ctx.simd, op.value, true);
  emit_tile_fill_vec(ctx, dst.ptr, total, vv, vv);
  return dst;
}

TileBuf emit_tile_load(EmitCtx& ctx, const LoadOp& op, const std::vector<ujit::Vec>& vregs) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const Shape& sh = ctx.ir.values[op.output].type.shape;
  const int32_t TM = sh[0], TN = sh[1];
  const int32_t sr = op.strides.size() > 0 ? op.strides[0] : TN;
  const int32_t sc = op.strides.size() > 1 ? op.strides[1] : 1;
  const DType sdt = ctx.ir.params[op.param_idx].storage_dtype;
  const bool vec_ok = (sc == 1) && can_vec_load_dtype(sdt, ctx.has_f16c);

  x86::Gp base = ctx.ptrs[op.param_idx];
  x86::Gp off0 = emit_tile_base_offset(ctx, op, vregs, sr, sc, "tload_off");

  const bool static_inbounds = tile_op_statically_inbounds(ctx, op, TM, TN);
  const bool zero_copy_eligible =
      op.mask_val == kInvalidVal && sc == 1 && !ctx.ir.params[op.param_idx].is_write &&
      (sdt == DType::F32 || sdt == DType::I32 || sdt == DType::Index);

  // 1) Statically in-bounds zero-copy strided view.
  if (static_inbounds && zero_copy_eligible) {
    x86::Gp view_ptr = simd.new_gp64("tload_view");
    cc.lea(view_ptr, x86::ptr(base, off0, 2));
    return TileBuf{view_ptr, sr, {}, sr};
  }

  const bool has_bounds = !static_inbounds && tile_op_has_bounds_spec(op);

  // 2) Boundary-checked zero-copy view with runtime valid extents (zero stack alloc, zero l_slow):
  //    consumers (k-major strip packer / dot micro-kernel) read only [0..valid_r) x [0..valid_c).
  if (has_bounds && zero_copy_eligible && op.pad_val == kInvalidVal &&
      dim_statically_nonneg(ctx, op.coord_r) && dim_statically_nonneg(ctx, op.coord_c) &&
      used_only_by_dot_operands(ctx.ir, op.output)) {
    x86::Gp cr = simd.new_gp32(), cc_g = simd.new_gp32();
    x86::Gp br = simd.new_gp32(), bc = simd.new_gp32();
    emit_load_tile_bounds_gprs(ctx, op, vregs, cr, cc_g, br, bc);
    x86::Gp vr{}, vc{};
    const bool r_in = (op.static_bound_r > 0)
                          ? dim_statically_inbounds_const(ctx, op.coord_r, op.static_bound_r, TM)
                          : dim_statically_inbounds(ctx, op.coord_r, op.bound_r, TM);
    const bool c_in = (op.static_bound_c > 0)
                          ? dim_statically_inbounds_const(ctx, op.coord_c, op.static_bound_c, TN)
                          : dim_statically_inbounds(ctx, op.coord_c, op.bound_c, TN);
    if (!r_in) vr = emit_clamp_valid_extent(ctx, cr, br, TM);
    if (!c_in) vc = emit_clamp_valid_extent(ctx, cc_g, bc, TN);
    x86::Gp view_ptr = simd.new_gp64("tload_bview");
    cc.lea(view_ptr, x86::ptr(base, off0, 2));
    return TileBuf{view_ptr, sr, {}, sr, vr, vc};
  }

  TileBuf dst = alloc_dense_tile(ctx, sh);

  ujit::Vec pad_s = simd.new_vec128();
  ujit::Vec pad_v = simd.new_vec();
  if (op.pad_val != kInvalidVal) {
    simd.v_mov(pad_s, vregs[op.pad_val]);
    simd.v_broadcast_f32(pad_v, pad_s.xmm());
  } else {
    simd.v_zero_f(pad_s);
    simd.v_zero_f(pad_v);
  }

  x86::Gp cr = simd.new_gp32(), cc_g = simd.new_gp32();
  x86::Gp br = simd.new_gp32(), bc = simd.new_gp32();
  if (has_bounds) {
    emit_load_tile_bounds_gprs(ctx, op, vregs, cr, cc_g, br, bc);
  }

  asmjit::Label l_mask_skip = cc.new_label();
  asmjit::Label l_slow = cc.new_label();
  asmjit::Label l_done = cc.new_label();
  if (op.mask_val != kInvalidVal) {
    x86::Gp m = simd.new_gp32();
    simd.s_mov_u32(m, vregs[op.mask_val].xmm());
    cc.test(m, m);
    cc.jz(l_mask_skip);
  }

  if (has_bounds) {
    emit_interior_bounds_branch(ctx, cr, cc_g, br, bc, TM, TN, l_slow);
  }

  {
    x86::Gp row_off = simd.new_gp64();
    x86::Gp dst_cur = simd.new_gp64();
    x86::Gp r_rem = simd.new_gp64();
    cc.mov(row_off, off0);
    cc.mov(dst_cur, dst.ptr);
    simd.mov(r_rem, TM);
    asmjit::Label l_frow = cc.new_label();
    cc.bind(l_frow);
    emit_row_load_unchecked(ctx, base, row_off, dst_cur, TN, sc, sdt, vec_ok);
    cc.add(row_off, sr);
    cc.add(dst_cur, TN * 4);
    cc.sub(r_rem, 1);
    cc.jnz(l_frow);
  }

  if (has_bounds) {
    cc.jmp(l_done);
    cc.bind(l_slow);
    x86::Gp row_off = simd.new_gp64();
    x86::Gp dst_cur = simd.new_gp64();
    x86::Gp rr = simd.new_gp32();
    x86::Gp r_rem = simd.new_gp64();
    cc.mov(row_off, off0);
    cc.mov(dst_cur, dst.ptr);
    cc.mov(rr, cr);
    simd.mov(r_rem, TM);

    asmjit::Label l_srow = cc.new_label();
    cc.bind(l_srow);
    asmjit::Label l_row_pad = cc.new_label();
    asmjit::Label l_row_next = cc.new_label();
    cc.test(rr, rr);
    cc.js(l_row_pad);
    cc.cmp(rr, br);
    cc.jge(l_row_pad);

    int32_t c = 0;
    if (vec_ok) {
      for (; c + ctx.vl <= TN; c += ctx.vl) {
        asmjit::Label l_v_scalar = cc.new_label();
        asmjit::Label l_v_next = cc.new_label();
        x86::Gp cs = simd.new_gp32();
        cc.lea(cs, x86::ptr(cc_g, c));
        cc.test(cs, cs);
        cc.js(l_v_scalar);
        x86::Gp ce = simd.new_gp32();
        cc.lea(ce, x86::ptr(cc_g, c + ctx.vl));
        cc.cmp(ce, bc);
        cc.jg(l_v_scalar);
        x86::Gp eo = simd.new_gp64();
        cc.lea(eo, x86::ptr(row_off, c));
        ujit::Vec v = simd.new_vec();
        emit_vec_load_typed(ctx, v, base, eo, sdt);
        simd.v_storeuvec_f32(x86::ptr(dst_cur, c * 4), v);
        cc.jmp(l_v_next);
        cc.bind(l_v_scalar);
        for (int32_t k = 0; k < ctx.vl; ++k) {
          asmjit::Label l_cpad = cc.new_label();
          asmjit::Label l_cdone = cc.new_label();
          x86::Gp ck = simd.new_gp32();
          cc.lea(ck, x86::ptr(cc_g, c + k));
          cc.test(ck, ck);
          cc.js(l_cpad);
          cc.cmp(ck, bc);
          cc.jge(l_cpad);
          x86::Gp seo = simd.new_gp64();
          cc.lea(seo, x86::ptr(row_off, c + k));
          ujit::Vec sv = simd.new_vec128();
          emit_scalar_load_typed(ctx, sv, base, seo, sdt);
          simd.v_storeu32_f32(x86::ptr(dst_cur, (c + k) * 4), sv);
          cc.jmp(l_cdone);
          cc.bind(l_cpad);
          simd.v_storeu32_f32(x86::ptr(dst_cur, (c + k) * 4), pad_s);
          cc.bind(l_cdone);
        }
        cc.bind(l_v_next);
      }
    }
    for (; c < TN; ++c) {
      asmjit::Label l_cpad = cc.new_label();
      asmjit::Label l_cdone = cc.new_label();
      x86::Gp ck = simd.new_gp32();
      cc.lea(ck, x86::ptr(cc_g, c));
      cc.test(ck, ck);
      cc.js(l_cpad);
      cc.cmp(ck, bc);
      cc.jge(l_cpad);
      x86::Gp eo = simd.new_gp64();
      cc.lea(eo, x86::ptr(row_off, c * sc));
      ujit::Vec sv = simd.new_vec128();
      emit_scalar_load_typed(ctx, sv, base, eo, sdt);
      simd.v_storeu32_f32(x86::ptr(dst_cur, c * 4), sv);
      cc.jmp(l_cdone);
      cc.bind(l_cpad);
      simd.v_storeu32_f32(x86::ptr(dst_cur, c * 4), pad_s);
      cc.bind(l_cdone);
    }

    cc.jmp(l_row_next);
    cc.bind(l_row_pad);
    int32_t pc = 0;
    for (; pc + ctx.vl <= TN; pc += ctx.vl) {
      simd.v_storeuvec_f32(x86::ptr(dst_cur, pc * 4), pad_v);
    }
    for (; pc < TN; ++pc) {
      simd.v_storeu32_f32(x86::ptr(dst_cur, pc * 4), pad_s);
    }
    cc.bind(l_row_next);
    cc.add(row_off, sr);
    cc.add(dst_cur, TN * 4);
    cc.add(rr, 1);
    cc.sub(r_rem, 1);
    cc.jnz(l_srow);
  }

  if (op.mask_val != kInvalidVal) {
    cc.jmp(l_done);
    cc.bind(l_mask_skip);
    emit_tile_fill_vec(ctx, dst.ptr, TM * TN, pad_v, pad_s);
  }
  cc.bind(l_done);
  return dst;
}

void emit_tile_store(EmitCtx& ctx, const StoreOp& op, const std::vector<ujit::Vec>& vregs,
                     const std::vector<TileBuf>& tile_bufs) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const Shape& sh = op.tile_shape;
  const int32_t TM = sh[0], TN = sh[1];
  const int32_t sr = op.strides.size() > 0 ? op.strides[0] : TN;
  const int32_t sc = op.strides.size() > 1 ? op.strides[1] : 1;
  const DType sdt = ctx.ir.params[op.param_idx].storage_dtype;
  const bool vec_ok = (sc == 1) && can_vec_store_dtype(sdt, ctx.has_f16c);

  const TileBuf& src = tile_bufs[op.value];
  x86::Gp base = ctx.ptrs[op.param_idx];

  asmjit::Label l_slow = cc.new_label();
  asmjit::Label l_done = cc.new_label();
  if (op.mask_val != kInvalidVal) {
    x86::Gp m = simd.new_gp32();
    simd.s_mov_u32(m, vregs[op.mask_val].xmm());
    cc.test(m, m);
    cc.jz(l_done);
  }

  x86::Gp off0 = emit_tile_base_offset(ctx, op, vregs, sr, sc, "tstore_off");

  const bool static_inbounds = tile_op_statically_inbounds(ctx, op, TM, TN);
  const bool has_bounds = !static_inbounds && tile_op_has_bounds_spec(op);
  x86::Gp cr = simd.new_gp32(), cc_g = simd.new_gp32();
  x86::Gp br = simd.new_gp32(), bc = simd.new_gp32();
  if (has_bounds) {
    emit_load_tile_bounds_gprs(ctx, op, vregs, cr, cc_g, br, bc);
    emit_interior_bounds_branch(ctx, cr, cc_g, br, bc, TM, TN, l_slow);
  }

  {
    x86::Gp row_off = simd.new_gp64();
    x86::Gp src_cur = simd.new_gp64();
    x86::Gp r_rem = simd.new_gp64();
    cc.mov(row_off, off0);
    cc.mov(src_cur, src.ptr);
    simd.mov(r_rem, TM);
    asmjit::Label l_frow = cc.new_label();
    cc.bind(l_frow);
    emit_row_store_unchecked(ctx, base, row_off, src_cur, TN, sc, sdt, vec_ok);
    cc.add(row_off, sr);
    cc.add(src_cur, src.row_stride * 4);
    cc.sub(r_rem, 1);
    cc.jnz(l_frow);
  }

  if (has_bounds) {
    cc.jmp(l_done);
    cc.bind(l_slow);
    if (ctx.is_avx512 && vec_ok && sdt == DType::F32 &&
        dim_statically_nonneg(ctx, op.coord_r) && dim_statically_nonneg(ctx, op.coord_c)) {
      x86::Gp vr = emit_clamp_valid_extent(ctx, cr, br, TM);
      x86::Gp vc = emit_clamp_valid_extent(ctx, cc_g, bc, TN);
      emit_tile_store_masked_avx512(ctx, base, off0, src, sr, vr, vc);
    } else {
      x86::Gp row_off = simd.new_gp64();
      x86::Gp src_cur = simd.new_gp64();
      x86::Gp rr = simd.new_gp32();
      x86::Gp r_rem = simd.new_gp64();
      cc.mov(row_off, off0);
      cc.mov(src_cur, src.ptr);
      cc.mov(rr, cr);
      simd.mov(r_rem, TM);

      asmjit::Label l_srow = cc.new_label();
      cc.bind(l_srow);
      asmjit::Label l_row_skip = cc.new_label();
      cc.test(rr, rr);
      cc.js(l_row_skip);
      cc.cmp(rr, br);
      cc.jge(l_row_skip);

      int32_t c = 0;
      if (vec_ok) {
        for (; c + ctx.vl <= TN; c += ctx.vl) {
          asmjit::Label l_v_scalar = cc.new_label();
          asmjit::Label l_v_next = cc.new_label();
          x86::Gp cs = simd.new_gp32();
          cc.lea(cs, x86::ptr(cc_g, c));
          cc.test(cs, cs);
          cc.js(l_v_scalar);
          x86::Gp ce = simd.new_gp32();
          cc.lea(ce, x86::ptr(cc_g, c + ctx.vl));
          cc.cmp(ce, bc);
          cc.jg(l_v_scalar);
          x86::Gp eo = simd.new_gp64();
          cc.lea(eo, x86::ptr(row_off, c));
          ujit::Vec v = simd.new_vec();
          simd.v_loaduvec_f32(v, x86::ptr(src_cur, c * 4));
          emit_vec_store_typed(ctx, base, eo, v, sdt);
          cc.jmp(l_v_next);
          cc.bind(l_v_scalar);
          for (int32_t k = 0; k < ctx.vl; ++k) {
            asmjit::Label l_cskip = cc.new_label();
            x86::Gp ck = simd.new_gp32();
            cc.lea(ck, x86::ptr(cc_g, c + k));
            cc.test(ck, ck);
            cc.js(l_cskip);
            cc.cmp(ck, bc);
            cc.jge(l_cskip);
            x86::Gp seo = simd.new_gp64();
            cc.lea(seo, x86::ptr(row_off, c + k));
            ujit::Vec sv = simd.new_vec128();
            simd.v_loadu32_f32(sv, x86::ptr(src_cur, (c + k) * 4));
            emit_scalar_store_typed(ctx, base, seo, sv, sdt);
            cc.bind(l_cskip);
          }
          cc.bind(l_v_next);
        }
      }
      for (; c < TN; ++c) {
        asmjit::Label l_cskip = cc.new_label();
        x86::Gp ck = simd.new_gp32();
        cc.lea(ck, x86::ptr(cc_g, c));
        cc.test(ck, ck);
        cc.js(l_cskip);
        cc.cmp(ck, bc);
        cc.jge(l_cskip);
        x86::Gp eo = simd.new_gp64();
        cc.lea(eo, x86::ptr(row_off, c * sc));
        ujit::Vec sv = simd.new_vec128();
        simd.v_loadu32_f32(sv, x86::ptr(src_cur, c * 4));
        emit_scalar_store_typed(ctx, base, eo, sv, sdt);
        cc.bind(l_cskip);
      }

      cc.bind(l_row_skip);
      cc.add(row_off, sr);
      cc.add(src_cur, src.row_stride * 4);
      cc.add(rr, 1);
      cc.sub(r_rem, 1);
      cc.jnz(l_srow);
    }
  }
  cc.bind(l_done);
}

}  // namespace tileir::ujit_detail
