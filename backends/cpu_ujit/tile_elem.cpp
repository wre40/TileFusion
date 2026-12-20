module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;

namespace tileir::ujit_detail {

namespace {

ujit::Vec load_tile_operand_vec(EmitCtx& ctx, ValId v, int32_t r, int32_t c,
                                const std::vector<ujit::Vec>& vregs,
                                const std::vector<TileBuf>& tile_bufs) {
  auto& simd = ctx.simd;
  ujit::Vec out = simd.new_vec();
  if (!is_tile_val(ctx.ir, v)) {
    simd.v_broadcast_f32(out, vregs[v].xmm());
    return out;
  }
  const Shape& sh = ctx.ir.values[v].type.shape;
  const TileBuf& tb = tile_bufs[v];
  int32_t rr = (sh[0] == 1) ? 0 : r;
  if (sh[1] == 1) {
    ujit::Vec s = simd.new_vec128();
    simd.v_loadu32_f32(s, x86::ptr(tb.ptr, rr * tb.row_stride * 4));
    simd.v_broadcast_f32(out, s.xmm());
  } else {
    simd.v_loaduvec_f32(out, x86::ptr(tb.ptr, (rr * tb.row_stride + c) * 4));
  }
  return out;
}

ujit::Vec load_tile_operand_ymm(EmitCtx& ctx, ValId v, int32_t r, int32_t c,
                                const std::vector<ujit::Vec>& vregs,
                                const std::vector<TileBuf>& tile_bufs) {
  ujit::Vec out = ctx.simd.new_vec256();
  if (!is_tile_val(ctx.ir, v)) {
    ctx.cc.vbroadcastss(out.ymm(), vregs[v].xmm());
    return out;
  }
  const Shape& sh = ctx.ir.values[v].type.shape;
  const TileBuf& tb = tile_bufs[v];
  int32_t rr = (sh[0] == 1) ? 0 : r;
  if (sh[1] == 1) {
    ctx.cc.vbroadcastss(out.ymm(), x86::dword_ptr(tb.ptr, rr * tb.row_stride * 4));
  } else {
    ctx.cc.vmovups(out.ymm(), x86::ptr(tb.ptr, (rr * tb.row_stride + c) * 4));
  }
  return out;
}

ujit::Vec load_tile_operand_scalar(EmitCtx& ctx, ValId v, int32_t r, int32_t c,
                                   const std::vector<ujit::Vec>& vregs,
                                   const std::vector<TileBuf>& tile_bufs) {
  if (!is_tile_val(ctx.ir, v)) return vregs[v];
  const Shape& sh = ctx.ir.values[v].type.shape;
  const TileBuf& tb = tile_bufs[v];
  int32_t rr = (sh[0] == 1) ? 0 : r;
  int32_t cc = (sh[1] == 1) ? 0 : c;
  ujit::Vec out = ctx.simd.new_vec128();
  ctx.simd.v_loadu32_f32(out, x86::ptr(tb.ptr, (rr * tb.row_stride + cc) * 4));
  return out;
}

bool is_simple_arith_elem(ElemOp op) {
  return op == ElemOp::Add || op == ElemOp::Sub || op == ElemOp::Mul ||
         op == ElemOp::Div || op == ElemOp::Max || op == ElemOp::Min;
}

void emit_elem_ymm(x86::Compiler& cc, ElemOp op, const x86::Vec& d,
                   const x86::Vec& a, const x86::Vec& b) {
  switch (op) {
    case ElemOp::Add: cc.vaddps(d, a, b); break;
    case ElemOp::Sub: cc.vsubps(d, a, b); break;
    case ElemOp::Mul: cc.vmulps(d, a, b); break;
    case ElemOp::Div: cc.vdivps(d, a, b); break;
    case ElemOp::Max: cc.vmaxps(d, a, b); break;
    case ElemOp::Min: cc.vminps(d, a, b); break;
    default: break;
  }
}

}  // namespace

TileBuf emit_tile_elem(EmitCtx& ctx, const ElemOpNode& op, const std::vector<ujit::Vec>& vregs,
                       const std::vector<TileBuf>& tile_bufs,
                       const TileBuf* in_place_dst) {
  const Shape& sh = ctx.ir.values[op.output].type.shape;
  const int32_t TM = sh[0], TN = sh[1];
  TileBuf dst = in_place_dst ? *in_place_dst : alloc_dense_tile(ctx, sh);
  const int32_t dst_stride = dst.row_stride;
  const bool ymm_ok = ctx.is_avx2 && is_simple_arith_elem(op.op);

  for (int32_t r = 0; r < TM; ++r) {
    int32_t c = 0;
    for (; c + ctx.vl <= TN; c += ctx.vl) {
      ujit::Vec a = load_tile_operand_vec(ctx, op.inputs[0], r, c, vregs, tile_bufs);
      ujit::Vec b = (op.inputs.size() >= 2)
                        ? load_tile_operand_vec(ctx, op.inputs[1], r, c, vregs, tile_bufs)
                        : a;
      ujit::Vec cc = (op.inputs.size() >= 3)
                         ? load_tile_operand_vec(ctx, op.inputs[2], r, c, vregs, tile_bufs)
                         : a;
      ujit::Vec d = emit_elem_reg(ctx, op.op, a, b, cc, true);
      ctx.simd.v_storeuvec_f32(x86::ptr(dst.ptr, (r * dst_stride + c) * 4), d);
    }
    if (ymm_ok && c + 8 <= TN) {
      ujit::Vec a = load_tile_operand_ymm(ctx, op.inputs[0], r, c, vregs, tile_bufs);
      ujit::Vec b = load_tile_operand_ymm(ctx, op.inputs[1], r, c, vregs, tile_bufs);
      ujit::Vec d = ctx.simd.new_vec256();
      emit_elem_ymm(ctx.cc, op.op, d.ymm(), a.ymm(), b.ymm());
      ctx.cc.vmovups(x86::ptr(dst.ptr, (r * dst_stride + c) * 4), d.ymm());
      c += 8;
    }
    for (; c < TN; ++c) {
      ujit::Vec a = load_tile_operand_scalar(ctx, op.inputs[0], r, c, vregs, tile_bufs);
      ujit::Vec b = (op.inputs.size() >= 2)
                        ? load_tile_operand_scalar(ctx, op.inputs[1], r, c, vregs, tile_bufs)
                        : a;
      ujit::Vec cc = (op.inputs.size() >= 3)
                         ? load_tile_operand_scalar(ctx, op.inputs[2], r, c, vregs, tile_bufs)
                         : a;
      ujit::Vec d = emit_elem_reg(ctx, op.op, a, b, cc, false);
      ctx.simd.v_storeu32_f32(x86::ptr(dst.ptr, (r * dst_stride + c) * 4), d);
    }
  }
  return dst;
}

TileBuf emit_tile_int_elem(EmitCtx& ctx, const IntElemOpNode& op,
                           const std::vector<ujit::Vec>& vregs,
                           const std::vector<TileBuf>& tile_bufs) {
  const Shape& sh = ctx.ir.values[op.output].type.shape;
  const int32_t TM = sh[0], TN = sh[1];
  TileBuf dst = alloc_dense_tile(ctx, sh);
  const bool vec_ok = (op.op != IntOp::Div && op.op != IntOp::Mod);

  for (int32_t r = 0; r < TM; ++r) {
    int32_t c = 0;
    if (vec_ok) {
      for (; c + ctx.vl <= TN; c += ctx.vl) {
        ujit::Vec a = load_tile_operand_vec(ctx, op.inputs[0], r, c, vregs, tile_bufs);
        ujit::Vec b = (op.inputs.size() >= 2)
                          ? load_tile_operand_vec(ctx, op.inputs[1], r, c, vregs, tile_bufs)
                          : a;
        ujit::Vec cc = (op.inputs.size() >= 3)
                           ? load_tile_operand_vec(ctx, op.inputs[2], r, c, vregs, tile_bufs)
                           : a;
        ujit::Vec d = emit_int_reg(ctx, op, a, b, cc, true);
        ctx.simd.v_storeuvec_f32(x86::ptr(dst.ptr, (r * TN + c) * 4), d);
      }
    }
    for (; c < TN; ++c) {
      ujit::Vec a = load_tile_operand_scalar(ctx, op.inputs[0], r, c, vregs, tile_bufs);
      ujit::Vec b = (op.inputs.size() >= 2)
                        ? load_tile_operand_scalar(ctx, op.inputs[1], r, c, vregs, tile_bufs)
                        : a;
      ujit::Vec cc = (op.inputs.size() >= 3)
                         ? load_tile_operand_scalar(ctx, op.inputs[2], r, c, vregs, tile_bufs)
                         : a;
      ujit::Vec d = emit_int_reg(ctx, op, a, b, cc, false);
      ctx.simd.v_storeu32_f32(x86::ptr(dst.ptr, (r * TN + c) * 4), d);
    }
  }
  return dst;
}

TileBuf emit_tile_cast(EmitCtx& ctx, const CastOpNode& op, const std::vector<TileBuf>& tile_bufs) {
  const Shape& sh = ctx.ir.values[op.output].type.shape;
  const int32_t TM = (sh.size() >= 2) ? sh[0] : 1;
  const int32_t TN = (sh.size() >= 2) ? sh[1] : static_cast<int32_t>(shape_numel(sh));
  const TileBuf& src = tile_bufs[op.input];
  TileBuf dst = alloc_dense_tile(ctx, sh);

  for (int32_t r = 0; r < TM; ++r) {
    int32_t c = 0;
    for (; c + ctx.vl <= TN; c += ctx.vl) {
      ujit::Vec a = ctx.simd.new_vec();
      ctx.simd.v_loaduvec_f32(a, x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
      ujit::Vec d = emit_cast_reg(ctx, op.op, a, true);
      ctx.simd.v_storeuvec_f32(x86::ptr(dst.ptr, (r * TN + c) * 4), d);
    }
    for (; c < TN; ++c) {
      ujit::Vec a = ctx.simd.new_vec128();
      ctx.simd.v_loadu32_f32(a, x86::ptr(src.ptr, (r * src.row_stride + c) * 4));
      ujit::Vec d = emit_cast_reg(ctx, op.op, a, false);
      ctx.simd.v_storeu32_f32(x86::ptr(dst.ptr, (r * TN + c) * 4), d);
    }
  }
  return dst;
}

}  // namespace tileir::ujit_detail
