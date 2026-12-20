module tileir.graph.nn;

import std;
import tileir.ir.ops_lib;

namespace tileir::nn {

namespace {

uint32_t add_typed_param(IRBuilder& b, const TensorDesc& td, bool is_write) {
  DType comp = (td.dtype == DType::BF16 || td.dtype == DType::F16) ? DType::F32 : td.dtype;
  return b.add_param(td.name, td.shape, comp, is_write, td.dtype, comp != td.dtype);
}

}  // namespace


AdamWUniforms register_adamw_uniforms(GraphBuilder& gb) {
  AdamWUniforms u;
  u.lr = gb.find_or_add_uniform("adamw.lr");
  u.beta1 = gb.find_or_add_uniform("adamw.beta1");
  u.one_minus_b1 = gb.find_or_add_uniform("adamw.one_minus_b1");
  u.beta2 = gb.find_or_add_uniform("adamw.beta2");
  u.one_minus_b2 = gb.find_or_add_uniform("adamw.one_minus_b2");
  u.eps = gb.find_or_add_uniform("adamw.eps");
  u.wd_factor = gb.find_or_add_uniform("adamw.wd_factor");
  u.bc1_inv = gb.find_or_add_uniform("adamw.bc1_inv");
  u.bc2_inv = gb.find_or_add_uniform("adamw.bc2_inv");
  return u;
}

void fill_adamw_uniforms(const AdamWUniforms& u, const AdamWConfig& cfg,
                         uint64_t step_1based, std::span<float> uniforms) {
  double t = static_cast<double>(step_1based);
  double bc1_inv = 1.0 / (1.0 - std::pow(static_cast<double>(cfg.beta1), t));
  double bc2_inv = 1.0 / (1.0 - std::pow(static_cast<double>(cfg.beta2), t));
  uniforms[u.lr] = cfg.lr;
  uniforms[u.beta1] = cfg.beta1;
  uniforms[u.one_minus_b1] = 1.0f - cfg.beta1;
  uniforms[u.beta2] = cfg.beta2;
  uniforms[u.one_minus_b2] = 1.0f - cfg.beta2;
  uniforms[u.eps] = cfg.eps;
  uniforms[u.wd_factor] = 1.0f - cfg.lr * cfg.weight_decay;
  uniforms[u.bc1_inv] = static_cast<float>(bc1_inv);
  uniforms[u.bc2_inv] = static_cast<float>(bc2_inv);
}

TensorId bias_add(GraphBuilder& gb, const std::string& name, TensorId x, TensorId bias) {
  return gb.elem(name, ElemOp::Add, {x, bias});
}

TensorId relu(GraphBuilder& gb, const std::string& name, TensorId x) {
  const auto& td = gb.graph().tensors[x];
  TensorId out = gb.add_temp(name + "_out", td.shape_spec, td.dtype);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t px = add_typed_param(b, td, false);
  uint32_t po = add_typed_param(b, gb.graph().tensors[out], true);
  b.begin_map({static_cast<int32_t>(shape_numel(td.shape))});
  ValId vx = b.emit_load(px, {1});
  b.emit_store(po, ops::relu(b, vx), {1});
  b.end_map();

  gb.add_custom(name, std::move(ir), {x}, {out}, {});
  return out;
}

TensorId relu_grad(GraphBuilder& gb, const std::string& name, TensorId z, TensorId dy) {
  const auto& td = gb.graph().tensors[z];
  TensorId out = gb.add_temp(name + "_out", td.shape_spec, td.dtype);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t pz = add_typed_param(b, td, false);
  uint32_t pdy = add_typed_param(b, gb.graph().tensors[dy], false);
  uint32_t po = add_typed_param(b, gb.graph().tensors[out], true);
  b.begin_map({static_cast<int32_t>(shape_numel(td.shape))});
  ValId vz = b.emit_load(pz, {1});
  ValId vdy = b.emit_load(pdy, {1});
  b.emit_store(po, ops::relu_grad(b, vz, vdy), {1});
  b.end_map();

  gb.add_custom(name, std::move(ir), {z, dy}, {out}, {});
  return out;
}

TensorId mse_loss(GraphBuilder& gb, const std::string& name, TensorId pred, TensorId target,
                  TensorId loss_out) {
  const auto& td = gb.graph().tensors[pred];
  const float inv_n = 1.0f / static_cast<float>(shape_numel(td.shape));
  TensorId sq = gb.add_temp(name + "_sqerr_out", td.shape);

  KernelIR ir;
  ir.name = name + "_sqerr";
  IRBuilder b(ir);
  uint32_t pp = add_typed_param(b, td, false);
  uint32_t pt = add_typed_param(b, gb.graph().tensors[target], false);
  uint32_t po = add_typed_param(b, gb.graph().tensors[sq], true);
  b.begin_map({static_cast<int32_t>(shape_numel(td.shape))});
  ValId d = b.emit_elem(ElemOp::Sub, b.emit_load(pp, {1}), b.emit_load(pt, {1}));
  ValId s = b.emit_elem(ElemOp::Mul, b.emit_elem(ElemOp::Mul, d, d), b.emit_const_f32(inv_n));
  b.emit_store(po, s, {1});
  b.end_map();

  gb.add_custom(name + "_sqerr", std::move(ir), {pred, target}, {sq}, {});
  return gb.reduce(name + "_sum", ReduceOp::Sum, sq, -1, loss_out);
}

TensorId mse_grad(GraphBuilder& gb, const std::string& name, TensorId pred, TensorId target) {
  const auto& td = gb.graph().tensors[pred];
  const float scale = 2.0f / static_cast<float>(shape_numel(td.shape));
  TensorId out = gb.add_temp(name + "_out", td.shape);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t pp = add_typed_param(b, td, false);
  uint32_t pt = add_typed_param(b, gb.graph().tensors[target], false);
  uint32_t po = add_typed_param(b, gb.graph().tensors[out], true);
  b.begin_map({static_cast<int32_t>(shape_numel(td.shape))});
  ValId d = b.emit_elem(ElemOp::Sub, b.emit_load(pp, {1}), b.emit_load(pt, {1}));
  b.emit_store(po, b.emit_elem(ElemOp::Mul, d, b.emit_const_f32(scale)), {1});
  b.end_map();

  gb.add_custom(name, std::move(ir), {pred, target}, {out}, {});
  return out;
}

NodeId adamw_update(GraphBuilder& gb, const std::string& name,
                    TensorId param, TensorId grad, TensorId m, TensorId v,
                    const AdamWUniforms& u) {
  const auto& ptd = gb.graph().tensors[param];
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);

  uint32_t pg = add_typed_param(b, gb.graph().tensors[grad], false);
  uint32_t pp = add_typed_param(b, ptd, true);
  uint32_t pm = add_typed_param(b, gb.graph().tensors[m], true);
  uint32_t pv = add_typed_param(b, gb.graph().tensors[v], true);

  int32_t s_lr = b.add_scalar("lr");
  int32_t s_b1 = b.add_scalar("beta1");
  int32_t s_omb1 = b.add_scalar("one_minus_b1");
  int32_t s_b2 = b.add_scalar("beta2");
  int32_t s_omb2 = b.add_scalar("one_minus_b2");
  int32_t s_eps = b.add_scalar("eps");
  int32_t s_wd = b.add_scalar("wd_factor");
  int32_t s_bc1 = b.add_scalar("bc1_inv");
  int32_t s_bc2 = b.add_scalar("bc2_inv");

  b.begin_map({static_cast<int32_t>(shape_numel(ptd.shape))});
  ValId vg = b.emit_load(pg, {1});
  ValId vp = b.emit_load(pp, {1});
  ValId vm = b.emit_load(pm, {1});
  ValId vv = b.emit_load(pv, {1});

  ValId lr = b.emit_scalar_f32(s_lr);
  ValId b1 = b.emit_scalar_f32(s_b1);
  ValId omb1 = b.emit_scalar_f32(s_omb1);
  ValId b2 = b.emit_scalar_f32(s_b2);
  ValId omb2 = b.emit_scalar_f32(s_omb2);
  ValId eps = b.emit_scalar_f32(s_eps);
  ValId wd = b.emit_scalar_f32(s_wd);
  ValId bc1 = b.emit_scalar_f32(s_bc1);
  ValId bc2 = b.emit_scalar_f32(s_bc2);

  ValId new_m = b.emit_elem(ElemOp::Add, b.emit_elem(ElemOp::Mul, b1, vm),
                            b.emit_elem(ElemOp::Mul, omb1, vg));
  ValId g2 = b.emit_elem(ElemOp::Mul, vg, vg);
  ValId new_v = b.emit_elem(ElemOp::Add, b.emit_elem(ElemOp::Mul, b2, vv),
                            b.emit_elem(ElemOp::Mul, omb2, g2));
  ValId denom = b.emit_elem(ElemOp::Add,
                            b.emit_elem(ElemOp::Sqrt, b.emit_elem(ElemOp::Mul, new_v, bc2)),
                            eps);
  ValId step = b.emit_elem(ElemOp::Mul, lr,
                           b.emit_elem(ElemOp::Div, b.emit_elem(ElemOp::Mul, new_m, bc1), denom));
  ValId new_p = b.emit_elem(ElemOp::Sub, b.emit_elem(ElemOp::Mul, vp, wd), step);

  b.emit_store(pm, new_m, {1});
  b.emit_store(pv, new_v, {1});
  b.emit_store(pp, new_p, {1});
  b.end_map();

  std::vector<int32_t> uids = {u.lr, u.beta1, u.one_minus_b1, u.beta2,
                               u.one_minus_b2, u.eps, u.wd_factor, u.bc1_inv, u.bc2_inv};
  return gb.add_custom(name, std::move(ir), {grad}, {}, {param, m, v}, std::move(uids));
}

}  // namespace tileir::nn
