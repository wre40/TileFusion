export module tileir.ops.math;

import std;
export import tileir.ir.expr;

export namespace tileir::ops {

inline ValId relu(IRBuilder& b, ValId x) {
  return max(expr(b, x), 0.0f);
}

inline ValId relu_grad(IRBuilder& b, ValId z, ValId dy) {
  return select(expr(b, z) > 0.0f, expr(b, dy), 0.0f);
}

// First-class transcendental IR primitives (GPU -> hardware SFU, CPU -> LowerMathPass SIMD approx).
inline ValId rsqrt_f32(IRBuilder& b, ValId x) { return b.emit_elem(ElemOp::Rsqrt, x); }
inline ValId exp_f32(IRBuilder& b, ValId x)   { return b.emit_elem(ElemOp::Exp, x); }
inline ValId exp2_f32(IRBuilder& b, ValId x)  { return b.emit_elem(ElemOp::Exp2, x); }
inline ValId log_f32(IRBuilder& b, ValId x)   { return b.emit_elem(ElemOp::Log, x); }
inline ValId log2_f32(IRBuilder& b, ValId x)  { return b.emit_elem(ElemOp::Log2, x); }
inline ValId sin_f32(IRBuilder& b, ValId x)   { return b.emit_elem(ElemOp::Sin, x); }
inline ValId cos_f32(IRBuilder& b, ValId x)   { return b.emit_elem(ElemOp::Cos, x); }
inline ValId tanh_f32(IRBuilder& b, ValId x)  { return b.emit_elem(ElemOp::Tanh, x); }
inline ValId erf_f32(IRBuilder& b, ValId x)   { return b.emit_elem(ElemOp::Erf, x); }

// Composite ML activations built on top of transcendental primitives.
inline ValId sigmoid_f32(IRBuilder& b, ValId x) {
  return 1.0f / (1.0f + exp(-expr(b, x)));
}

inline ValId silu_f32(IRBuilder& b, ValId x) {
  Expr v = expr(b, x);
  return v * (1.0f / (1.0f + exp(-v)));
}

inline ValId gelu_f32(IRBuilder& b, ValId x_id) {
  Expr x = expr(b, x_id);
  Expr u = 0.7978845608f * (x + 0.044715f * (x * x * x));
  return 0.5f * x * (1.0f + tanh(u));
}

inline ValId gelu_exact_f32(IRBuilder& b, ValId x_id) {
  Expr x = expr(b, x_id);
  return 0.5f * x * (1.0f + erf(x * 0.7071067811865475f));
}

}  // namespace tileir::ops

export namespace tileir {

// Composite ADL overloads for Expr (primitive transcendentals live in tileir.ir.expr).
inline Expr sigmoid(Expr a)    { return {a.b, ops::sigmoid_f32(*a.b, a.id)}; }
inline Expr silu(Expr a)       { return {a.b, ops::silu_f32(*a.b, a.id)}; }
inline Expr gelu(Expr a)       { return {a.b, ops::gelu_f32(*a.b, a.id)}; }
inline Expr gelu_exact(Expr a) { return {a.b, ops::gelu_exact_f32(*a.b, a.id)}; }

}  // namespace tileir
