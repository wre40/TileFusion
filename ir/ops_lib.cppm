export module tileir.ir.ops_lib;

import std;
export import tileir.ir.builder;

export namespace tileir::ops {

inline ValId relu(IRBuilder& b, ValId x) {
  return b.emit_elem(ElemOp::Max, x, b.emit_const_f32(0.0f));
}

inline ValId relu_grad(IRBuilder& b, ValId z, ValId dy) {
  ValId zero = b.emit_const_f32(0.0f);
  ValId mask = b.emit_elem(ElemOp::CmpGt, z, zero);
  return b.emit_elem(ElemOp::Select, mask, dy, zero);
}

inline ValId rsqrt_f32(IRBuilder& b, ValId x) {
  return b.emit_elem(ElemOp::Div, b.emit_const_f32(1.0f),
                     b.emit_elem(ElemOp::Sqrt, x));
}

// Schraudolph / Cephes-style degree-5 minimax exp(x) built purely from orthogonal IR ops
inline ValId exp_f32(IRBuilder& b, ValId x) {
  ValId x_lo = b.emit_elem(ElemOp::Max, x, b.emit_const_f32(-87.33654475f));
  ValId xc = b.emit_elem(ElemOp::Min, x_lo, b.emit_const_f32(88.72283905f));

  ValId log2e = b.emit_const_f32(1.4426950408889634f);
  ValId ln2 = b.emit_const_f32(0.6931471805599453f);

  ValId n_f = b.emit_elem(ElemOp::Floor,
                          b.emit_elem(ElemOp::Add,
                                      b.emit_elem(ElemOp::Mul, xc, log2e),
                                      b.emit_const_f32(0.5f)));
  ValId r = b.emit_elem(ElemOp::Sub, xc, b.emit_elem(ElemOp::Mul, n_f, ln2));

  ValId p = b.emit_const_f32(1.3888889e-3f);
  p = b.emit_elem(ElemOp::Add, b.emit_elem(ElemOp::Mul, p, r), b.emit_const_f32(8.3333333e-3f));
  p = b.emit_elem(ElemOp::Add, b.emit_elem(ElemOp::Mul, p, r), b.emit_const_f32(4.1666667e-2f));
  p = b.emit_elem(ElemOp::Add, b.emit_elem(ElemOp::Mul, p, r), b.emit_const_f32(1.6666667e-1f));
  p = b.emit_elem(ElemOp::Add, b.emit_elem(ElemOp::Mul, p, r), b.emit_const_f32(0.5f));
  p = b.emit_elem(ElemOp::Add, b.emit_elem(ElemOp::Mul, p, r), b.emit_const_f32(1.0f));
  p = b.emit_elem(ElemOp::Add, b.emit_elem(ElemOp::Mul, p, r), b.emit_const_f32(1.0f));

  ValId n_i = b.emit_cast(CastOp::F32ToI32, n_f);
  ValId exp_bits = b.emit_int_elem(IntOp::Shl,
                                   b.emit_int_elem(IntOp::Add, n_i, b.emit_const_i32(127)),
                                   b.emit_const_i32(23));
  ValId pow2n = b.emit_cast(CastOp::BitCastI32ToF32, exp_bits);
  return b.emit_elem(ElemOp::Mul, p, pow2n);
}

inline ValId sigmoid_f32(IRBuilder& b, ValId x) {
  ValId one = b.emit_const_f32(1.0f);
  ValId e = exp_f32(b, b.emit_elem(ElemOp::Neg, x));
  return b.emit_elem(ElemOp::Div, one, b.emit_elem(ElemOp::Add, one, e));
}

inline ValId silu_f32(IRBuilder& b, ValId x) {
  return b.emit_elem(ElemOp::Mul, x, sigmoid_f32(b, x));
}

inline ValId tanh_f32(IRBuilder& b, ValId x) {
  ValId two = b.emit_const_f32(2.0f);
  ValId one = b.emit_const_f32(1.0f);
  ValId s = sigmoid_f32(b, b.emit_elem(ElemOp::Mul, two, x));
  return b.emit_elem(ElemOp::Sub, b.emit_elem(ElemOp::Mul, two, s), one);
}

}  // namespace tileir::ops
