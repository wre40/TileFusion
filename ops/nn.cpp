module tileir.ops.nn;

import std;
import tileir.ir.expr;
import tileir.ops.math;
import :helpers;

namespace tileir::nn {

namespace {

template <typename Fn>
TensorId emit_unary(GraphBuilder& gb, const std::string& name, TensorId x, Fn&& fn) {
  const ShapeSpec spec = gb.graph().tensors[x].shape_spec;
  const DType dt = gb.graph().tensors[x].dtype;
  const int32_t n = static_cast<int32_t>(shape_numel(gb.graph().tensors[x].shape));
  TensorId out = gb.add_temp(name + "_out", spec, dt);
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t px = add_typed_param(b, gb, x, false);
  uint32_t po = add_typed_param(b, gb, out, true);
  b.begin_map({n});
  store(b, po, fn(b, load(b, px)));
  b.end_map();
  gb.add_op(name, std::move(ir), {x}, {out});
  return out;
}

template <typename Fn>
TensorId emit_binary(GraphBuilder& gb, const std::string& name, TensorId a, TensorId b_tid,
                     DType out_dt, Fn&& fn) {
  const ShapeSpec spec = gb.graph().tensors[a].shape_spec;
  const int32_t n = static_cast<int32_t>(shape_numel(gb.graph().tensors[a].shape));
  TensorId out = gb.add_temp(name + "_out", spec, out_dt);
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t pa = add_typed_param(b, gb, a, false);
  uint32_t pb = add_typed_param(b, gb, b_tid, false);
  uint32_t po = add_typed_param(b, gb, out, true);
  b.begin_map({n});
  store(b, po, fn(b, load(b, pa), load(b, pb)));
  b.end_map();
  gb.add_op(name, std::move(ir), {a, b_tid}, {out});
  return out;
}

Expr pow_expr(IRBuilder& b, Expr x, float p) {
  if (p == 0.0f) return f32(b, 1.0f);
  if (p == 1.0f) return x;
  if (p == 2.0f) return x * x;
  if (p == 3.0f) return x * x * x;
  if (p == 0.5f) return sqrt(x);
  if (p == -0.5f) return rsqrt(x);
  if (p == -1.0f) return 1.0f / x;
  return exp(log(x) * p);
}

}  // namespace

AdamWUniforms register_adamw_uniforms(GraphBuilder& gb) {
  return {
      gb.find_or_add_uniform("adamw.lr"),
      gb.find_or_add_uniform("adamw.beta1"),
      gb.find_or_add_uniform("adamw.one_minus_b1"),
      gb.find_or_add_uniform("adamw.beta2"),
      gb.find_or_add_uniform("adamw.one_minus_b2"),
      gb.find_or_add_uniform("adamw.eps"),
      gb.find_or_add_uniform("adamw.wd_factor"),
      gb.find_or_add_uniform("adamw.bc1_inv"),
      gb.find_or_add_uniform("adamw.bc2_inv"),
  };
}

void fill_adamw_uniforms(const AdamWUniforms& u, const AdamWConfig& cfg,
                         uint64_t step_1based, std::span<float> uniforms) {
  double t = static_cast<double>(step_1based);
  uniforms[u.lr] = cfg.lr;
  uniforms[u.beta1] = cfg.beta1;
  uniforms[u.one_minus_b1] = 1.0f - cfg.beta1;
  uniforms[u.beta2] = cfg.beta2;
  uniforms[u.one_minus_b2] = 1.0f - cfg.beta2;
  uniforms[u.eps] = cfg.eps;
  uniforms[u.wd_factor] = 1.0f - cfg.lr * cfg.weight_decay;
  uniforms[u.bc1_inv] = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(cfg.beta1), t)));
  uniforms[u.bc2_inv] = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(cfg.beta2), t)));
}

TensorId zero_fill(GraphBuilder& gb, const std::string& name, Shape shape, DType dt) {
  TensorId out = gb.add_temp(name + "_out", shape, dt);
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t po = add_typed_param(b, gb, out, true);
  b.begin_map({static_cast<int32_t>(shape_numel(shape))});
  store(b, po, f32(b, 0.0f));
  b.end_map();
  gb.add_op(name, std::move(ir), {}, {out});
  return out;
}

TensorId scale(GraphBuilder& gb, const std::string& name, TensorId x, float factor) {
  return emit_unary(gb, name, x, [factor](IRBuilder&, Expr v) { return v * factor; });
}

TensorId exp_tensor(GraphBuilder& gb, const std::string& name, TensorId x) {
  return emit_unary(gb, name, x, [](IRBuilder&, Expr v) { return exp(v); });
}

TensorId log_tensor(GraphBuilder& gb, const std::string& name, TensorId x) {
  return emit_unary(gb, name, x, [](IRBuilder&, Expr v) { return log(v); });
}

TensorId sqrt_tensor(GraphBuilder& gb, const std::string& name, TensorId x) {
  return emit_unary(gb, name, x, [](IRBuilder&, Expr v) { return sqrt(v); });
}

TensorId pow_scalar(GraphBuilder& gb, const std::string& name, TensorId x, float exponent) {
  return emit_unary(gb, name, x, [exponent](IRBuilder& b, Expr v) { return pow_expr(b, v, exponent); });
}

TensorId pow_scalar_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy,
                         float exponent) {
  DType out_dt = gb.graph().tensors[dy].dtype;
  return emit_binary(gb, name, x, dy, out_dt, [exponent](IRBuilder& b, Expr vx, Expr vdy) {
    return vdy * (exponent * pow_expr(b, vx, exponent - 1.0f));
  });
}

TensorId clamp(GraphBuilder& gb, const std::string& name, TensorId x, float min_val, float max_val) {
  return emit_unary(gb, name, x, [min_val, max_val](IRBuilder&, Expr v) {
    return min(max(v, min_val), max_val);
  });
}

TensorId clamp_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy,
                    float min_val, float max_val) {
  DType out_dt = gb.graph().tensors[dy].dtype;
  return emit_binary(gb, name, x, dy, out_dt, [min_val, max_val](IRBuilder&, Expr vx, Expr vdy) {
    Expr ge_min = select(vx < min_val, 0.0f, 1.0f);
    Expr le_max = select(vx > max_val, 0.0f, 1.0f);
    return vdy * (ge_min * le_max);
  });
}

TensorId abs_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy) {
  DType out_dt = gb.graph().tensors[dy].dtype;
  return emit_binary(gb, name, x, dy, out_dt, [](IRBuilder&, Expr vx, Expr vdy) {
    Expr pos = select(vx > 0.0f, vdy, 0.0f);
    return select(vx < 0.0f, -vdy, pos);
  });
}

TensorId bias_add(GraphBuilder& gb, const std::string& name, TensorId x, TensorId bias) {
  return gb.elem(name, ElemOp::Add, {x, bias});
}

TensorId relu(GraphBuilder& gb, const std::string& name, TensorId x) {
  return emit_unary(gb, name, x, [](IRBuilder&, Expr v) { return max(v, 0.0f); });
}

TensorId relu_grad(GraphBuilder& gb, const std::string& name, TensorId z, TensorId dy) {
  DType out_dt = gb.graph().tensors[dy].dtype;
  return emit_binary(gb, name, z, dy, out_dt, [](IRBuilder&, Expr vz, Expr vdy) {
    return select(vz > 0.0f, vdy, 0.0f);
  });
}

TensorId leaky_relu(GraphBuilder& gb, const std::string& name, TensorId x, float negative_slope) {
  return emit_unary(gb, name, x, [negative_slope](IRBuilder&, Expr v) {
    return select(v > 0.0f, v, v * negative_slope);
  });
}

TensorId leaky_relu_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy,
                         float negative_slope) {
  DType out_dt = gb.graph().tensors[dy].dtype;
  return emit_binary(gb, name, x, dy, out_dt, [negative_slope](IRBuilder&, Expr vx, Expr vdy) {
    return select(vx > 0.0f, vdy, vdy * negative_slope);
  });
}

TensorId sigmoid(GraphBuilder& gb, const std::string& name, TensorId x) {
  return emit_unary(gb, name, x, [](IRBuilder&, Expr v) { return tileir::sigmoid(v); });
}

TensorId sigmoid_grad(GraphBuilder& gb, const std::string& name, TensorId y, TensorId dy) {
  DType out_dt = gb.graph().tensors[dy].dtype;
  return emit_binary(gb, name, y, dy, out_dt, [](IRBuilder&, Expr vy, Expr vdy) {
    return vdy * (vy * (1.0f - vy));
  });
}

TensorId tanh_tensor(GraphBuilder& gb, const std::string& name, TensorId x) {
  return emit_unary(gb, name, x, [](IRBuilder&, Expr v) { return tileir::tanh(v); });
}

TensorId tanh_grad(GraphBuilder& gb, const std::string& name, TensorId y, TensorId dy) {
  DType out_dt = gb.graph().tensors[dy].dtype;
  return emit_binary(gb, name, y, dy, out_dt, [](IRBuilder&, Expr vy, Expr vdy) {
    return vdy * (1.0f - vy * vy);
  });
}

TensorId silu(GraphBuilder& gb, const std::string& name, TensorId x) {
  return emit_unary(gb, name, x, [](IRBuilder&, Expr v) { return tileir::silu(v); });
}

TensorId silu_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy) {
  DType out_dt = gb.graph().tensors[dy].dtype;
  return emit_binary(gb, name, x, dy, out_dt, [](IRBuilder&, Expr vx, Expr vdy) {
    Expr sig = tileir::sigmoid(vx);
    return vdy * (sig * (1.0f + vx * (1.0f - sig)));
  });
}

TensorId gelu(GraphBuilder& gb, const std::string& name, TensorId x) {
  return emit_unary(gb, name, x, [](IRBuilder&, Expr v) { return tileir::gelu(v); });
}

TensorId gelu_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId dy) {
  DType out_dt = gb.graph().tensors[dy].dtype;
  return emit_binary(gb, name, x, dy, out_dt, [](IRBuilder&, Expr vx, Expr vdy) {
    constexpr float k = 0.7978845608f;
    constexpr float c = 0.044715f;
    Expr x2 = vx * vx;
    Expr t = tileir::tanh(k * (vx + c * (x2 * vx)));
    Expr dt = (1.0f - t * t) * (k * (1.0f + (3.0f * c) * x2));
    return vdy * (0.5f * (1.0f + t) + 0.5f * vx * dt);
  });
}

TensorId mse_loss(GraphBuilder& gb, const std::string& name, TensorId pred, TensorId target,
                  TensorId loss_out) {
  const float inv_n = 1.0f / static_cast<float>(shape_numel(gb.graph().tensors[pred].shape));
  TensorId sq = emit_binary(gb, name + "_sqerr", pred, target, DType::F32,
                            [inv_n](IRBuilder&, Expr p, Expr t) {
                              Expr d = p - t;
                              return (d * d) * inv_n;
                            });
  return gb.reduce(name + "_sum", ReduceOp::Sum, sq, -1, loss_out);
}

TensorId mse_grad(GraphBuilder& gb, const std::string& name, TensorId pred, TensorId target) {
  const float factor = 2.0f / static_cast<float>(shape_numel(gb.graph().tensors[pred].shape));
  return emit_binary(gb, name, pred, target, DType::F32,
                     [factor](IRBuilder&, Expr p, Expr t) { return (p - t) * factor; });
}

TensorId bce_with_logits_loss(GraphBuilder& gb, const std::string& name, TensorId logits,
                              TensorId targets, TensorId loss_out) {
  const float inv_n = 1.0f / static_cast<float>(shape_numel(gb.graph().tensors[logits].shape));
  TensorId elem = emit_binary(gb, name + "_elem", logits, targets, DType::F32,
                              [inv_n](IRBuilder&, Expr x, Expr y) {
                                Expr loss = max(x, 0.0f) - x * y + log(1.0f + exp(-abs(x)));
                                return loss * inv_n;
                              });
  return gb.reduce(name + "_sum", ReduceOp::Sum, elem, -1, loss_out);
}

TensorId bce_with_logits_grad(GraphBuilder& gb, const std::string& name, TensorId logits,
                              TensorId targets) {
  const float inv_n = 1.0f / static_cast<float>(shape_numel(gb.graph().tensors[logits].shape));
  return emit_binary(gb, name, logits, targets, DType::F32,
                     [inv_n](IRBuilder&, Expr x, Expr y) {
                       return (tileir::sigmoid(x) - y) * inv_n;
                     });
}

NodeId adamw_update(GraphBuilder& gb, const std::string& name,
                    TensorId param, TensorId grad, TensorId m, TensorId v,
                    const AdamWUniforms& u) {
  const int32_t n = static_cast<int32_t>(shape_numel(gb.graph().tensors[param].shape));
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);

  uint32_t pg = add_typed_param(b, gb, grad, false);
  uint32_t pp = add_typed_param(b, gb, param, true);
  uint32_t pm = add_typed_param(b, gb, m, true);
  uint32_t pv = add_typed_param(b, gb, v, true);

  int32_t s_lr = b.add_scalar("lr"), s_b1 = b.add_scalar("beta1"), s_omb1 = b.add_scalar("one_minus_b1");
  int32_t s_b2 = b.add_scalar("beta2"), s_omb2 = b.add_scalar("one_minus_b2"), s_eps = b.add_scalar("eps");
  int32_t s_wd = b.add_scalar("wd_factor"), s_bc1 = b.add_scalar("bc1_inv"), s_bc2 = b.add_scalar("bc2_inv");

  b.begin_map({n});
  Expr vg = load(b, pg), vp = load(b, pp), vm = load(b, pm), vv = load(b, pv);
  Expr new_m = scalar_f32(b, s_b1) * vm + scalar_f32(b, s_omb1) * vg;
  Expr new_v = scalar_f32(b, s_b2) * vv + scalar_f32(b, s_omb2) * (vg * vg);
  Expr denom = sqrt(new_v * scalar_f32(b, s_bc2)) + scalar_f32(b, s_eps);
  Expr new_p = vp * scalar_f32(b, s_wd) - scalar_f32(b, s_lr) * ((new_m * scalar_f32(b, s_bc1)) / denom);
  store(b, pm, new_m);
  store(b, pv, new_v);
  store(b, pp, new_p);
  b.end_map();

  return gb.add_op(name, std::move(ir), {grad}, {}, {param, m, v},
                   {u.lr, u.beta1, u.one_minus_b1, u.beta2, u.one_minus_b2,
                    u.eps, u.wd_factor, u.bc1_inv, u.bc2_inv});
}

}  // namespace tileir::nn
