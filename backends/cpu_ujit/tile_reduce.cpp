module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;

namespace tileir::ujit_detail {

namespace {

inline void comb_s_f32(ujit::UniCompiler& simd, ReduceOp rop, ujit::Vec d,
                       const ujit::Vec& a, const ujit::Vec& b) {
  if (rop == ReduceOp::Sum) simd.s_add_f32(d, a, b);
  else simd.s_max_f32(d, a, b);
}

inline void comb_v_f32(ujit::UniCompiler& simd, ReduceOp rop, ujit::Vec d,
                       const ujit::Vec& a, const ujit::Vec& b) {
  if (rop == ReduceOp::Sum) simd.v_add_f32(d, a, b);
  else simd.v_max_f32(d, a, b);
}

inline void comb_ymm_f32(x86::Compiler& cc, ReduceOp rop, const x86::Vec& d,
                         const x86::Vec& a, const x86::Vec& b) {
  if (rop == ReduceOp::Sum) cc.vaddps(d, a, b);
  else cc.vmaxps(d, a, b);
}

inline void comb_xmm_f32(EmitCtx& ctx, ReduceOp rop, const x86::Vec& d,
                         const x86::Vec& a, const x86::Vec& b) {
  if (ctx.is_avx2) {
    if (rop == ReduceOp::Sum) ctx.cc.vaddps(d, a, b);
    else ctx.cc.vmaxps(d, a, b);
  } else {
    if (rop == ReduceOp::Sum) ctx.simd.v_add_f32(d, a, b);
    else ctx.simd.v_max_f32(d, a, b);
  }
}

inline ujit::Vec load_ymm_const_f32(EmitCtx& ctx, float val) {
  ujit::Vec s = emit_const_f32_vec(ctx.simd, val, false);
  ujit::Vec y = ctx.simd.new_vec256();
  ctx.cc.vbroadcastss(y.ymm(), s.xmm());
  return y;
}

inline ujit::Vec load_xmm_const_f32(EmitCtx& ctx, float val) {
  ujit::Vec s = emit_const_f32_vec(ctx.simd, val, false);
  ujit::Vec x = ctx.simd.new_vec128();
  if (ctx.is_avx2) ctx.cc.vbroadcastss(x.xmm(), s.xmm());
  else ctx.simd.v_swizzle_f32x4(x, s, ujit::swizzle(0, 0, 0, 0));
  return x;
}

}  // namespace

ujit::Vec emit_hreduce_xmm_f32(EmitCtx& ctx, ReduceOp rop, const ujit::Vec& v128) {
  auto& simd = ctx.simd;
  ujit::Vec lo = simd.new_vec128();
  simd.v_mov(lo, v128.xmm());
  ujit::Vec sh1 = simd.new_vec128();
  simd.v_swizzle_f32x4(sh1, lo, ujit::swizzle(2, 3, 0, 1));
  comb_xmm_f32(ctx, rop, lo.xmm(), lo.xmm(), sh1.xmm());
  ujit::Vec sh2 = simd.new_vec128();
  simd.v_swizzle_f32x4(sh2, lo, ujit::swizzle(1, 0, 3, 2));
  comb_s_f32(simd, rop, lo, lo, sh2);
  return lo;
}

ujit::Vec emit_hreduce_ymm_f32(EmitCtx& ctx, ReduceOp rop, const ujit::Vec& v256) {
  ujit::Vec hi = ctx.simd.new_vec128();
  ujit::Vec lo = ctx.simd.new_vec128();
  ctx.cc.vextractf128(hi.xmm(), v256.ymm(), 1);
  comb_xmm_f32(ctx, rop, lo.xmm(), v256.xmm(), hi.xmm());
  return emit_hreduce_xmm_f32(ctx, rop, lo);
}

ujit::Vec emit_hreduce_f32(EmitCtx& ctx, ReduceOp rop, const ujit::Vec& v) {
  if (ctx.is_avx512) {
    ujit::Vec hi256 = ctx.simd.new_vec256();
    ujit::Vec sum256 = ctx.simd.new_vec256();
    ctx.cc.vextractf32x8(hi256.ymm(), v.zmm(), 1);
    comb_ymm_f32(ctx.cc, rop, sum256.ymm(), v.ymm(), hi256.ymm());
    return emit_hreduce_ymm_f32(ctx, rop, sum256);
  }
  if (ctx.is_avx2) return emit_hreduce_ymm_f32(ctx, rop, v);
  return emit_hreduce_xmm_f32(ctx, rop, v);
}

void emit_tile_reduce(EmitCtx& ctx, const ReduceOpNode& op, std::vector<ujit::Vec>& vregs,
                      std::vector<TileBuf>& tile_bufs) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const Shape& in_sh = ctx.ir.values[op.input].type.shape;
  const Shape& out_sh = ctx.ir.values[op.output].type.shape;
  const int32_t TM = (in_sh.size() == 2) ? in_sh[0] : 1;
  const int32_t TN = (in_sh.size() == 2) ? in_sh[1] : static_cast<int32_t>(shape_numel(in_sh));
  const float init_val = (op.op == ReduceOp::Sum) ? 0.0f : -1e30f;

  const TileBuf& src = tile_bufs[op.input];
  const bool out_is_tile = is_tile_val(ctx.ir, op.output);

  if (op.axis < 0) {
    const bool use_zmm = (TN >= ctx.vl);
    const bool use_ymm = !use_zmm && ctx.is_avx2 && (TN >= 8);
    const bool use_xmm = !use_zmm && !use_ymm && (TN >= 4);
    ujit::Vec vacc = use_zmm ? emit_const_f32_vec(simd, init_val, true)
                             : (use_ymm ? load_ymm_const_f32(ctx, init_val)
                                        : (use_xmm ? load_xmm_const_f32(ctx, init_val)
                                                   : simd.new_vec128()));
    ujit::Vec sacc = emit_const_f32_vec(simd, init_val, false);
    bool has_tail = false;

    for (int32_t r = 0; r < TM; ++r) {
      int32_t c = 0;
      if (use_zmm) {
        for (; c + ctx.vl <= TN; c += ctx.vl) {
          ujit::Vec v = simd.new_vec();
          simd.v_loaduvec_f32(v, x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
          comb_v_f32(simd, op.op, vacc, vacc, v);
        }
      } else if (use_ymm) {
        for (; c + 8 <= TN; c += 8) {
          ujit::Vec v = simd.new_vec256();
          cc.vmovups(v.ymm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
          comb_ymm_f32(cc, op.op, vacc.ymm(), vacc.ymm(), v.ymm());
        }
      } else if (use_xmm) {
        for (; c + 4 <= TN; c += 4) {
          ujit::Vec v = simd.new_vec128();
          if (ctx.is_avx2) cc.vmovups(v.xmm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
          else cc.movups(v.xmm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
          comb_xmm_f32(ctx, op.op, vacc.xmm(), vacc.xmm(), v.xmm());
        }
      }
      if (use_zmm && ctx.is_avx2 && c + 8 <= TN) {
        ujit::Vec v = simd.new_vec256();
        cc.vmovups(v.ymm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        ujit::Vec hr = emit_hreduce_ymm_f32(ctx, op.op, v);
        comb_s_f32(simd, op.op, sacc, sacc, hr);
        has_tail = true;
        c += 8;
      }
      if (c + 4 <= TN) {
        ujit::Vec v = simd.new_vec128();
        if (ctx.is_avx2) cc.vmovups(v.xmm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        else cc.movups(v.xmm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        ujit::Vec hr = emit_hreduce_xmm_f32(ctx, op.op, v);
        comb_s_f32(simd, op.op, sacc, sacc, hr);
        has_tail = true;
        c += 4;
      }
      for (; c < TN; ++c) {
        ujit::Vec v = simd.new_vec128();
        simd.v_loadu32_f32(v, x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        comb_s_f32(simd, op.op, sacc, sacc, v);
        has_tail = true;
      }
    }
    ujit::Vec acc = use_zmm ? emit_hreduce_f32(ctx, op.op, vacc)
                            : (use_ymm ? emit_hreduce_ymm_f32(ctx, op.op, vacc)
                                       : (use_xmm ? emit_hreduce_xmm_f32(ctx, op.op, vacc) : sacc));
    if ((use_zmm || use_ymm || use_xmm) && has_tail) comb_s_f32(simd, op.op, acc, acc, sacc);
    if (out_is_tile) {
      TileBuf dst = alloc_dense_tile(ctx, out_sh);
      simd.v_storeu32_f32(x86::ptr(dst.ptr, 0), acc);
      tile_bufs[op.output] = dst;
    } else {
      vregs[op.output] = acc;
    }
    return;
  }

  TileBuf dst = alloc_dense_tile(ctx, out_sh);
  if (op.axis == 0) {
    int32_t c = 0;
    for (; c + ctx.vl <= TN; c += ctx.vl) {
      ujit::Vec acc = emit_const_f32_vec(simd, init_val, true);
      for (int32_t r = 0; r < TM; ++r) {
        ujit::Vec v = simd.new_vec();
        simd.v_loaduvec_f32(v, x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        comb_v_f32(simd, op.op, acc, acc, v);
      }
      simd.v_storeuvec_f32(x86::ptr(dst.ptr, c * 4), acc);
    }
    if (ctx.is_avx2 && c + 8 <= TN) {
      ujit::Vec acc = load_ymm_const_f32(ctx, init_val);
      for (int32_t r = 0; r < TM; ++r) {
        ujit::Vec v = simd.new_vec256();
        cc.vmovups(v.ymm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        comb_ymm_f32(cc, op.op, acc.ymm(), acc.ymm(), v.ymm());
      }
      cc.vmovups(x86::ptr(dst.ptr, c * 4), acc.ymm());
      c += 8;
    }
    if (c + 4 <= TN) {
      ujit::Vec acc = load_xmm_const_f32(ctx, init_val);
      for (int32_t r = 0; r < TM; ++r) {
        ujit::Vec v = simd.new_vec128();
        if (ctx.is_avx2) cc.vmovups(v.xmm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        else cc.movups(v.xmm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        comb_xmm_f32(ctx, op.op, acc.xmm(), acc.xmm(), v.xmm());
      }
      if (ctx.is_avx2) cc.vmovups(x86::ptr(dst.ptr, c * 4), acc.xmm());
      else cc.movups(x86::ptr(dst.ptr, c * 4), acc.xmm());
      c += 4;
    }
    for (; c < TN; ++c) {
      ujit::Vec acc = emit_const_f32_vec(simd, init_val, false);
      for (int32_t r = 0; r < TM; ++r) {
        ujit::Vec v = simd.new_vec128();
        simd.v_loadu32_f32(v, x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        comb_s_f32(simd, op.op, acc, acc, v);
      }
      simd.v_storeu32_f32(x86::ptr(dst.ptr, c * 4), acc);
    }
  } else {
    for (int32_t r = 0; r < TM; ++r) {
      ujit::Vec acc = emit_const_f32_vec(simd, init_val, false);
      int32_t c = 0;
      if (c + ctx.vl <= TN) {
        ujit::Vec vacc = emit_const_f32_vec(simd, init_val, true);
        for (; c + ctx.vl <= TN; c += ctx.vl) {
          ujit::Vec v = simd.new_vec();
          simd.v_loaduvec_f32(v, x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
          comb_v_f32(simd, op.op, vacc, vacc, v);
        }
        acc = emit_hreduce_f32(ctx, op.op, vacc);
      }
      if (ctx.is_avx2 && c + 8 <= TN) {
        ujit::Vec v = simd.new_vec256();
        cc.vmovups(v.ymm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        ujit::Vec hr = emit_hreduce_ymm_f32(ctx, op.op, v);
        comb_s_f32(simd, op.op, acc, acc, hr);
        c += 8;
      }
      if (c + 4 <= TN) {
        ujit::Vec v = simd.new_vec128();
        if (ctx.is_avx2) cc.vmovups(v.xmm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        else cc.movups(v.xmm(), x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        ujit::Vec hr = emit_hreduce_xmm_f32(ctx, op.op, v);
        comb_s_f32(simd, op.op, acc, acc, hr);
        c += 4;
      }
      for (; c < TN; ++c) {
        ujit::Vec v = simd.new_vec128();
        simd.v_loadu32_f32(v, x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
        comb_s_f32(simd, op.op, acc, acc, v);
      }
      simd.v_storeu32_f32(x86::ptr(dst.ptr, r * 4), acc);
    }
  }

  if (out_is_tile) tile_bufs[op.output] = dst;
  else {
    ujit::Vec sv = simd.new_vec128();
    simd.v_loadu32_f32(sv, x86::ptr(dst.ptr, 0));
    vregs[op.output] = sv;
  }
}

}  // namespace tileir::ujit_detail
