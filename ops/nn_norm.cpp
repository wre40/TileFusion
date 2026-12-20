module tileir.ops.nn;

import std;
import tileir.ir.expr;
import tileir.ops.math;
import :helpers;

namespace tileir::nn {

namespace {

int32_t leading_numel(const Shape& s) {
  int32_t r = 1;
  for (size_t i = 0; i + 1 < s.size(); ++i) r *= s[i];
  return r;
}

// Helper: permute `axis` to last dimension if needed, run `fn(t_last)`, and permute back.
template <typename Fn>
TensorId with_last_axis(GraphBuilder& gb, const std::string& name, TensorId x, int32_t axis,
                        Fn&& fn) {
  const Shape sh = gb.graph().tensors[x].shape;
  const int32_t rank = static_cast<int32_t>(sh.size());
  const int32_t ax = normalize_axis(axis, sh.size());
  if (ax == rank - 1) return fn(x);
  Strides perm, inv;
  for (int32_t i = 0; i < rank; ++i) {
    if (i != ax) perm.push_back(i);
  }
  perm.push_back(ax);
  inv.len = perm.size();
  for (int32_t i = 0; i < rank; ++i) inv[perm[i]] = i;
  TensorId xt = gb.transpose(name + "_t_in", x, perm);
  TensorId yt = fn(xt);
  return gb.transpose(name + "_t_out", yt, inv);
}

}  // namespace

RmsNormOut rmsnorm(GraphBuilder& gb, const std::string& name, TensorId x, TensorId weight, float eps) {
  const Shape x_sh = gb.graph().tensors[x].shape;
  const int32_t d = x_sh.back();
  const int32_t r = leading_numel(x_sh);
  TensorId x2d = gb.reshape(name + "_x2d", x, Shape{r, d});
  TensorId sum_sq = gb.reduce(name + "_sumsq", ReduceOp::Sum,
                              gb.elem(name + "_sq", ElemOp::Mul, {x2d, x2d}), 1);

  TensorId inv_rms = gb.add_temp(name + "_inv_rms", Shape{r}, DType::F32);
  {
    KernelIR ir;
    ir.name = name + "_rsqrt";
    IRBuilder b(ir);
    uint32_t ps = b.add_param(gb.graph().tensors[sum_sq].name, Shape{r}, DType::F32, false);
    uint32_t po = b.add_param(gb.graph().tensors[inv_rms].name, Shape{r}, DType::F32, true);
    b.begin_map({r});
    store(b, po, rsqrt(load(b, ps) * (1.0f / static_cast<float>(d)) + eps));
    b.end_map();
    gb.add_op(name + "_rsqrt", std::move(ir), {sum_sq}, {inv_rms});
  }
  TensorId inv_rms_2d = gb.reshape(name + "_inv2d", inv_rms, Shape{r, 1});
  TensorId y2d = gb.elem(name + "_scale", ElemOp::Mul,
                         {gb.elem(name + "_norm", ElemOp::Mul, {x2d, inv_rms_2d}), weight});
  return {gb.reshape(name + "_out", y2d, x_sh), inv_rms_2d};
}

RmsNormGradOut rmsnorm_grad(GraphBuilder& gb, const std::string& name, TensorId x, TensorId weight,
                            TensorId inv_rms_2d, TensorId dy) {
  const Shape x_sh = gb.graph().tensors[x].shape;
  const int32_t d = x_sh.back();
  const int32_t r = leading_numel(x_sh);
  TensorId x2d = gb.reshape(name + "_x2d", x, Shape{r, d});
  TensorId dy2d = gb.reshape(name + "_dy2d", dy, Shape{r, d});

  TensorId x_norm = gb.elem(name + "_xnorm", ElemOp::Mul, {x2d, inv_rms_2d});
  TensorId dw = gb.reduce(name + "_dw", ReduceOp::Sum,
                          gb.elem(name + "_dw_elem", ElemOp::Mul, {dy2d, x_norm}), 0);

  TensorId gw = gb.elem(name + "_gw", ElemOp::Mul, {dy2d, weight});
  TensorId dot_v = gb.reduce(name + "_dot", ReduceOp::Sum,
                             gb.elem(name + "_dot_elem", ElemOp::Mul, {gw, x2d}), 1);

  TensorId coeff = gb.add_temp(name + "_coeff", Shape{r}, DType::F32);
  {
    KernelIR ir;
    ir.name = name + "_coeff_k";
    IRBuilder b(ir);
    uint32_t pd = b.add_param(gb.graph().tensors[dot_v].name, Shape{r}, DType::F32, false);
    uint32_t pi = b.add_param(gb.graph().tensors[inv_rms_2d].name, Shape{r}, DType::F32, false);
    uint32_t po = b.add_param(gb.graph().tensors[coeff].name, Shape{r}, DType::F32, true);
    b.begin_map({r});
    Expr irv = load(b, pi);
    store(b, po, load(b, pd) * (irv * irv * (1.0f / static_cast<float>(d))));
    b.end_map();
    gb.add_op(name + "_coeff_k", std::move(ir), {dot_v, inv_rms_2d}, {coeff});
  }
  TensorId coeff_2d = gb.reshape(name + "_c2d", coeff, Shape{r, 1});
  TensorId dx2d = gb.elem(name + "_dx2d", ElemOp::Mul,
                          {inv_rms_2d, gb.elem(name + "_sub", ElemOp::Sub,
                                               {gw, gb.elem(name + "_xc", ElemOp::Mul, {x2d, coeff_2d})})});
  return {gb.reshape(name + "_dx", dx2d, x_sh), dw};
}

LayerNormOut layernorm(GraphBuilder& gb, const std::string& name, TensorId x,
                       TensorId weight, TensorId bias, float eps) {
  const Shape x_sh = gb.graph().tensors[x].shape;
  const int32_t d = x_sh.back();
  const int32_t r = leading_numel(x_sh);
  const float inv_d = 1.0f / static_cast<float>(d);

  TensorId x2d = gb.reshape(name + "_x2d", x, Shape{r, d});
  TensorId mean = gb.reshape(name + "_mean2",
                             scale(gb, name + "_mean", gb.reduce(name + "_sum", ReduceOp::Sum, x2d, 1), inv_d),
                             Shape{r, 1});
  TensorId xc = gb.elem(name + "_xc", ElemOp::Sub, {x2d, mean});
  TensorId sum_sq = gb.reduce(name + "_sumsq", ReduceOp::Sum,
                              gb.elem(name + "_sq", ElemOp::Mul, {xc, xc}), 1);

  TensorId inv_std = gb.add_temp(name + "_inv_std", Shape{r}, DType::F32);
  {
    KernelIR ir;
    ir.name = name + "_rsqrt";
    IRBuilder b(ir);
    uint32_t ps = b.add_param(gb.graph().tensors[sum_sq].name, Shape{r}, DType::F32, false);
    uint32_t po = b.add_param(gb.graph().tensors[inv_std].name, Shape{r}, DType::F32, true);
    b.begin_map({r});
    store(b, po, rsqrt(load(b, ps) * inv_d + eps));
    b.end_map();
    gb.add_op(name + "_rsqrt", std::move(ir), {sum_sq}, {inv_std});
  }
  TensorId inv_std_2d = gb.reshape(name + "_inv2d", inv_std, Shape{r, 1});
  TensorId x_hat = gb.elem(name + "_xhat", ElemOp::Mul, {xc, inv_std_2d});
  TensorId y2d = x_hat;
  if (weight != kInvalidTensor) y2d = gb.elem(name + "_w", ElemOp::Mul, {y2d, weight});
  if (bias != kInvalidTensor) y2d = gb.elem(name + "_b", ElemOp::Add, {y2d, bias});
  return {gb.reshape(name + "_out", y2d, x_sh), x_hat, inv_std_2d};
}

LayerNormGradOut layernorm_grad(GraphBuilder& gb, const std::string& name, TensorId x_hat,
                                TensorId inv_std_2d, TensorId dy, Shape orig_shape,
                                TensorId weight, bool need_dbias) {
  const int32_t d = orig_shape.back();
  const int32_t r = leading_numel(orig_shape);
  const float inv_d = 1.0f / static_cast<float>(d);
  TensorId dy2d = gb.reshape(name + "_dy2d", dy, Shape{r, d});

  TensorId dbias = need_dbias ? gb.reduce(name + "_db", ReduceOp::Sum, dy2d, 0) : kInvalidTensor;
  TensorId dweight = kInvalidTensor;
  TensorId dx_hat = dy2d;
  if (weight != kInvalidTensor) {
    dweight = gb.reduce(name + "_dw", ReduceOp::Sum,
                        gb.elem(name + "_dw_elem", ElemOp::Mul, {dy2d, x_hat}), 0);
    dx_hat = gb.elem(name + "_dxhat", ElemOp::Mul, {dy2d, weight});
  }

  TensorId m1 = gb.reshape(name + "_m1",
                           scale(gb, name + "_m1s", gb.reduce(name + "_s1", ReduceOp::Sum, dx_hat, 1), inv_d),
                           Shape{r, 1});
  TensorId m2 = gb.reshape(
      name + "_m2",
      scale(gb, name + "_m2s",
            gb.reduce(name + "_s2", ReduceOp::Sum,
                      gb.elem(name + "_s2e", ElemOp::Mul, {dx_hat, x_hat}), 1),
            inv_d),
      Shape{r, 1});
  TensorId inner = gb.elem(name + "_sub2", ElemOp::Sub,
                           {gb.elem(name + "_sub1", ElemOp::Sub, {dx_hat, m1}),
                            gb.elem(name + "_xm2", ElemOp::Mul, {x_hat, m2})});
  TensorId dx2d = gb.elem(name + "_dx2d", ElemOp::Mul, {inv_std_2d, inner});
  return {gb.reshape(name + "_dx", dx2d, orig_shape), dweight, dbias};
}

TensorId softmax(GraphBuilder& gb, const std::string& name, TensorId x, int32_t axis) {
  return with_last_axis(gb, name, x, axis, [&](TensorId xl) {
    const Shape sh = gb.graph().tensors[xl].shape;
    const int32_t d = sh.back(), r = leading_numel(sh);
    TensorId x2d = gb.reshape(name + "_2d", xl, Shape{r, d});
    TensorId rmax = gb.reshape(name + "_max2", gb.reduce(name + "_max", ReduceOp::Max, x2d, 1),
                               Shape{r, 1});
    TensorId ex = exp_tensor(gb, name + "_exp", gb.elem(name + "_shift", ElemOp::Sub, {x2d, rmax}));
    TensorId rsum = gb.reshape(name + "_sum2", gb.reduce(name + "_sum", ReduceOp::Sum, ex, 1),
                               Shape{r, 1});
    return gb.reshape(name + "_out", gb.elem(name + "_div", ElemOp::Div, {ex, rsum}), sh);
  });
}

TensorId softmax_grad(GraphBuilder& gb, const std::string& name, TensorId probs, TensorId dy,
                      int32_t axis) {
  const Shape sh = gb.graph().tensors[probs].shape;
  const int32_t rank = static_cast<int32_t>(sh.size());
  const int32_t ax = normalize_axis(axis, sh.size());
  auto run_last = [&](TensorId pl, TensorId dyl) {
    const Shape lsh = gb.graph().tensors[pl].shape;
    const int32_t d = lsh.back(), r = leading_numel(lsh);
    TensorId p2d = gb.reshape(name + "_p2d", pl, Shape{r, d});
    TensorId dy2d = gb.reshape(name + "_dy2d", dyl, Shape{r, d});
    TensorId dot_v = gb.reshape(
        name + "_dot2",
        gb.reduce(name + "_dot", ReduceOp::Sum, gb.elem(name + "_mul", ElemOp::Mul, {dy2d, p2d}), 1),
        Shape{r, 1});
    TensorId dx2d = gb.elem(name + "_dx2d", ElemOp::Mul,
                            {p2d, gb.elem(name + "_sub", ElemOp::Sub, {dy2d, dot_v})});
    return gb.reshape(name + "_dx", dx2d, lsh);
  };
  if (ax == rank - 1) return run_last(probs, dy);
  Strides perm, inv;
  for (int32_t i = 0; i < rank; ++i) if (i != ax) perm.push_back(i);
  perm.push_back(ax);
  inv.len = perm.size();
  for (int32_t i = 0; i < rank; ++i) inv[perm[i]] = i;
  return gb.transpose(name + "_t_out",
                      run_last(gb.transpose(name + "_tp", probs, perm),
                               gb.transpose(name + "_tdy", dy, perm)),
                      inv);
}

TensorId log_softmax(GraphBuilder& gb, const std::string& name, TensorId x, int32_t axis) {
  return with_last_axis(gb, name, x, axis, [&](TensorId xl) {
    const Shape sh = gb.graph().tensors[xl].shape;
    const int32_t d = sh.back(), r = leading_numel(sh);
    TensorId x2d = gb.reshape(name + "_2d", xl, Shape{r, d});
    TensorId rmax = gb.reshape(name + "_max2", gb.reduce(name + "_max", ReduceOp::Max, x2d, 1),
                               Shape{r, 1});
    TensorId shifted = gb.elem(name + "_shift", ElemOp::Sub, {x2d, rmax});
    TensorId lse = gb.reshape(
        name + "_lse2",
        log_tensor(gb, name + "_log", gb.reduce(name + "_sum", ReduceOp::Sum,
                                                exp_tensor(gb, name + "_exp", shifted), 1)),
        Shape{r, 1});
    return gb.reshape(name + "_out", gb.elem(name + "_sub", ElemOp::Sub, {shifted, lse}), sh);
  });
}

TensorId log_softmax_grad(GraphBuilder& gb, const std::string& name, TensorId log_probs,
                          TensorId dy, int32_t axis) {
  const Shape sh = gb.graph().tensors[log_probs].shape;
  const int32_t rank = static_cast<int32_t>(sh.size());
  const int32_t ax = normalize_axis(axis, sh.size());
  auto run_last = [&](TensorId lpl, TensorId dyl) {
    const Shape lsh = gb.graph().tensors[lpl].shape;
    const int32_t d = lsh.back(), r = leading_numel(lsh);
    TensorId lp2d = gb.reshape(name + "_lp2d", lpl, Shape{r, d});
    TensorId dy2d = gb.reshape(name + "_dy2d", dyl, Shape{r, d});
    TensorId s = gb.reshape(name + "_s2", gb.reduce(name + "_s", ReduceOp::Sum, dy2d, 1),
                            Shape{r, 1});
    TensorId dx2d = gb.elem(name + "_dx2d", ElemOp::Sub,
                            {dy2d, gb.elem(name + "_mul", ElemOp::Mul,
                                           {exp_tensor(gb, name + "_p", lp2d), s})});
    return gb.reshape(name + "_dx", dx2d, lsh);
  };
  if (ax == rank - 1) return run_last(log_probs, dy);
  Strides perm, inv;
  for (int32_t i = 0; i < rank; ++i) if (i != ax) perm.push_back(i);
  perm.push_back(ax);
  inv.len = perm.size();
  for (int32_t i = 0; i < rank; ++i) inv[perm[i]] = i;
  return gb.transpose(name + "_t_out",
                      run_last(gb.transpose(name + "_tlp", log_probs, perm),
                               gb.transpose(name + "_tdy", dy, perm)),
                      inv);
}

TensorId causal_softmax(GraphBuilder& gb, const std::string& name, TensorId scores, float scale_factor) {
  const Shape sc_sh = gb.graph().tensors[scores].shape;
  const int32_t B = sc_sh[0], H = sc_sh[1], T = sc_sh[2];
  const int32_t bh = B * H;
  TensorId masked = gb.add_temp(name + "_masked", sc_sh, DType::F32);
  {
    KernelIR ir;
    ir.name = name + "_mask";
    IRBuilder b(ir);
    uint32_t ps = add_typed_param(b, gb, scores, false);
    uint32_t po = b.add_param(gb.graph().tensors[masked].name, sc_sh, DType::F32, true);
    b.begin_map({bh, T, T});
    Expr v = load(b, ps, {T * T, T, 1}) * scale_factor;
    store(b, po, select(to_f32(idx(b, 2)) > to_f32(idx(b, 1)), -1e9f, v), {T * T, T, 1});
    b.end_map();
    gb.add_op(name + "_mask", std::move(ir), {scores}, {masked});
  }
  TensorId rmax = gb.reshape(name + "_max4", gb.reduce(name + "_max", ReduceOp::Max, masked, 3),
                             Shape{B, H, T, 1});
  TensorId ex = exp_tensor(gb, name + "_exp", gb.elem(name + "_shift", ElemOp::Sub, {masked, rmax}));
  TensorId rsum = gb.reshape(name + "_sum4", gb.reduce(name + "_sum", ReduceOp::Sum, ex, 3),
                             Shape{B, H, T, 1});
  return gb.elem(name + "_probs", ElemOp::Div, {ex, rsum});
}

TensorId causal_softmax_grad(GraphBuilder& gb, const std::string& name, TensorId probs, TensorId dy,
                             float scale_factor) {
  const Shape sh = gb.graph().tensors[probs].shape;
  TensorId dot_v = gb.reshape(
      name + "_dot4",
      gb.reduce(name + "_dot", ReduceOp::Sum, gb.elem(name + "_mul", ElemOp::Mul, {dy, probs}), 3),
      Shape{sh[0], sh[1], sh[2], 1});
  TensorId ds = gb.elem(name + "_ds", ElemOp::Mul,
                        {probs, gb.elem(name + "_sub", ElemOp::Sub, {dy, dot_v})});
  return (scale_factor != 1.0f) ? scale(gb, name + "_sc", ds, scale_factor) : ds;
}

CrossEntropyOut cross_entropy_loss(GraphBuilder& gb, const std::string& name, TensorId logits,
                                   TensorId targets, TensorId loss_out) {
  const Shape l_sh = gb.graph().tensors[logits].shape;
  const int32_t V = l_sh.back();
  const int32_t N = leading_numel(l_sh);
  TensorId l2d = gb.reshape(name + "_l2d", logits, Shape{N, V});
  TensorId rmax = gb.reshape(name + "_max2", gb.reduce(name + "_max", ReduceOp::Max, l2d, 1),
                             Shape{N, 1});
  TensorId ex = exp_tensor(gb, name + "_exp", gb.elem(name + "_shift", ElemOp::Sub, {l2d, rmax}));
  TensorId rsum = gb.reshape(name + "_sum2", gb.reduce(name + "_sum", ReduceOp::Sum, ex, 1),
                             Shape{N, 1});
  TensorId probs = gb.elem(name + "_probs", ElemOp::Div, {ex, rsum});

  TensorId nll = gb.add_temp(name + "_nll", Shape{N}, DType::F32);
  {
    KernelIR ir;
    ir.name = name + "_nll_k";
    IRBuilder b(ir);
    uint32_t pp = b.add_param(gb.graph().tensors[probs].name, Shape{N, V}, DType::F32, false);
    uint32_t pt = b.add_param(gb.graph().tensors[targets].name, gb.graph().tensors[targets].shape,
                              DType::I32, false);
    uint32_t po = b.add_param(gb.graph().tensors[nll].name, Shape{N}, DType::F32, true);
    b.begin_map({N});
    Expr i = idx(b, 0);
    Expr p_t = load_at(b, pp, i * V + load_at(b, pt, i));
    store(b, po, (-log(p_t)) * (1.0f / static_cast<float>(N)));
    b.end_map();
    gb.add_op(name + "_nll_k", std::move(ir), {probs, targets}, {nll});
  }
  return {gb.reduce(name + "_sum", ReduceOp::Sum, nll, -1, loss_out), probs};
}

TensorId cross_entropy_grad(GraphBuilder& gb, const std::string& name, TensorId probs,
                            TensorId targets, Shape orig_shape) {
  const Shape psh = gb.graph().tensors[probs].shape;
  const int32_t N = psh[0], V = psh[1];
  TensorId out2d = gb.add_temp(name + "_out2d", Shape{N, V}, DType::F32);
  {
    KernelIR ir;
    ir.name = name;
    IRBuilder b(ir);
    uint32_t pp = b.add_param(gb.graph().tensors[probs].name, Shape{N, V}, DType::F32, false);
    uint32_t pt = b.add_param(gb.graph().tensors[targets].name, gb.graph().tensors[targets].shape,
                              DType::I32, false);
    uint32_t po = b.add_param(gb.graph().tensors[out2d].name, Shape{N, V}, DType::F32, true);
    b.begin_map({N, V});
    Expr tgt = load_at(b, pt, idx(b, 0));
    Expr oh = select(eq(to_f32(idx(b, 1)), to_f32(tgt)), 1.0f, 0.0f);
    store(b, po, (load(b, pp, {V, 1}) - oh) * (1.0f / static_cast<float>(N)), {V, 1});
    b.end_map();
    gb.add_op(name, std::move(ir), {probs, targets}, {out2d});
  }
  return gb.reshape(name + "_out", out2d, orig_shape);
}

}  // namespace tileir::nn
