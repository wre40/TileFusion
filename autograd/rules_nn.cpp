module tileir.autograd;

import std;

namespace tileir::autograd {

VarId Tape::relu(VarId x, const std::string& name) {
  VarId x_c = cast(x, low_prec_dtype(dtype(x)));
  TensorId tx = tensor(x_c);
  DType c_dt = dtype(x_c);
  TensorId out_t = nn::relu(gb_, name.empty() ? auto_name("relu") : name, tx);
  VarId out = make_var(out_t, requires_grad(x_c));
  record({out}, {x_c}, [this, tx, c_dt](const std::vector<TensorId>& og) -> std::vector<TensorId> {
    if (og[0] == kInvalidTensor) return {kInvalidTensor};
    return {nn::relu_grad(gb_, auto_name("relu_grad"), tx, cast_tensor(og[0], c_dt))};
  });
  return out;
}

VarId Tape::leaky_relu(VarId x, float negative_slope, const std::string& name) {
  VarId x_c = cast(x, low_prec_dtype(dtype(x)));
  TensorId tx = tensor(x_c);
  DType c_dt = dtype(x_c);
  TensorId out_t = nn::leaky_relu(gb_, name.empty() ? auto_name("lrelu") : name, tx, negative_slope);
  VarId out = make_var(out_t, requires_grad(x_c));
  record({out}, {x_c},
         [this, tx, c_dt, negative_slope](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor) return {kInvalidTensor};
           return {nn::leaky_relu_grad(gb_, auto_name("lrelu_grad"), tx,
                                       cast_tensor(og[0], c_dt), negative_slope)};
         });
  return out;
}

VarId Tape::sigmoid(VarId x, const std::string& name) {
  VarId x_c = cast(x, low_prec_dtype(dtype(x)));
  DType c_dt = dtype(x_c);
  TensorId y = nn::sigmoid(gb_, name.empty() ? auto_name("sigmoid") : name, tensor(x_c));
  VarId out = make_var(y, requires_grad(x_c));
  record({out}, {x_c}, [this, y, c_dt](const std::vector<TensorId>& og) -> std::vector<TensorId> {
    if (og[0] == kInvalidTensor) return {kInvalidTensor};
    return {nn::sigmoid_grad(gb_, auto_name("sigmoid_grad"), y, cast_tensor(og[0], c_dt))};
  });
  return out;
}

VarId Tape::tanh(VarId x, const std::string& name) {
  VarId x_c = cast(x, low_prec_dtype(dtype(x)));
  DType c_dt = dtype(x_c);
  TensorId y = nn::tanh_tensor(gb_, name.empty() ? auto_name("tanh") : name, tensor(x_c));
  VarId out = make_var(y, requires_grad(x_c));
  record({out}, {x_c}, [this, y, c_dt](const std::vector<TensorId>& og) -> std::vector<TensorId> {
    if (og[0] == kInvalidTensor) return {kInvalidTensor};
    return {nn::tanh_grad(gb_, auto_name("tanh_grad"), y, cast_tensor(og[0], c_dt))};
  });
  return out;
}

VarId Tape::silu(VarId x, const std::string& name) {
  VarId x_c = cast(x, low_prec_dtype(dtype(x)));
  TensorId tx = tensor(x_c);
  DType c_dt = dtype(x_c);
  TensorId out_t = nn::silu(gb_, name.empty() ? auto_name("silu") : name, tx);
  VarId out = make_var(out_t, requires_grad(x_c));
  record({out}, {x_c}, [this, tx, c_dt](const std::vector<TensorId>& og) -> std::vector<TensorId> {
    if (og[0] == kInvalidTensor) return {kInvalidTensor};
    return {nn::silu_grad(gb_, auto_name("silu_grad"), tx, cast_tensor(og[0], c_dt))};
  });
  return out;
}

VarId Tape::gelu(VarId x, const std::string& name) {
  VarId x_c = cast(x, low_prec_dtype(dtype(x)));
  TensorId tx = tensor(x_c);
  DType c_dt = dtype(x_c);
  TensorId out_t = nn::gelu(gb_, name.empty() ? auto_name("gelu") : name, tx);
  VarId out = make_var(out_t, requires_grad(x_c));
  record({out}, {x_c}, [this, tx, c_dt](const std::vector<TensorId>& og) -> std::vector<TensorId> {
    if (og[0] == kInvalidTensor) return {kInvalidTensor};
    return {nn::gelu_grad(gb_, auto_name("gelu_grad"), tx, cast_tensor(og[0], c_dt))};
  });
  return out;
}

VarId Tape::embedding(VarId table, VarId indices, const std::string& name) {
  TensorId tidx = tensor(indices);
  int32_t vocab = shape(table)[0];
  bool req_tbl = requires_grad(table);
  TensorId out_t = nn::embedding(gb_, name.empty() ? auto_name("emb") : name, tensor(table), tidx);
  VarId out = make_var(out_t, req_tbl);
  record({out}, {table, indices},
         [this, tidx, vocab, req_tbl](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor || !req_tbl) return {kInvalidTensor, kInvalidTensor};
           return {nn::embedding_grad(gb_, auto_name("emb_grad"), og[0], tidx, vocab), kInvalidTensor};
         });
  return out;
}

VarId Tape::rmsnorm(VarId x, VarId weight, float eps, const std::string& name) {
  VarId x_f32 = cast(x, DType::F32), w_f32 = cast(weight, DType::F32);
  TensorId tx = tensor(x_f32), tw = tensor(w_f32);
  bool req_x = requires_grad(x_f32), req_w = requires_grad(w_f32);
  auto [y, inv_rms] = nn::rmsnorm(gb_, name.empty() ? auto_name("rmsnorm") : name, tx, tw, eps);
  VarId out = make_var(y, req_x || req_w);
  record({out}, {x_f32, w_f32},
         [this, tx, tw, inv_rms, req_x, req_w](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor) return {kInvalidTensor, kInvalidTensor};
           auto [dx, dw] = nn::rmsnorm_grad(gb_, auto_name("rmsnorm_grad"), tx, tw, inv_rms,
                                            cast_tensor(og[0], DType::F32));
           return {req_x ? dx : kInvalidTensor, req_w ? dw : kInvalidTensor};
         });
  return out;
}

VarId Tape::layernorm(VarId x, VarId weight, VarId bias, float eps, const std::string& name) {
  VarId x_f32 = cast(x, DType::F32);
  VarId w_f32 = (weight != kInvalidVar) ? cast(weight, DType::F32) : kInvalidVar;
  VarId b_f32 = (bias != kInvalidVar) ? cast(bias, DType::F32) : kInvalidVar;
  TensorId tx = tensor(x_f32);
  TensorId tw = (w_f32 != kInvalidVar) ? tensor(w_f32) : kInvalidTensor;
  TensorId tb = (b_f32 != kInvalidVar) ? tensor(b_f32) : kInvalidTensor;
  Shape x_sh = shape(x_f32);
  bool req_x = requires_grad(x_f32);
  bool req_w = (w_f32 != kInvalidVar) && requires_grad(w_f32);
  bool req_b = (b_f32 != kInvalidVar) && requires_grad(b_f32);

  auto [y, x_hat, inv_std] = nn::layernorm(gb_, name.empty() ? auto_name("layernorm") : name,
                                           tx, tw, tb, eps);
  VarId out = make_var(y, req_x || req_w || req_b);
  record({out}, {x_f32, w_f32, b_f32},
         [this, x_hat, inv_std, x_sh, tw, req_x, req_w, req_b](
             const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor) return {kInvalidTensor, kInvalidTensor, kInvalidTensor};
           auto [dx, dw, db] = nn::layernorm_grad(gb_, auto_name("ln_grad"), x_hat, inv_std,
                                                  cast_tensor(og[0], DType::F32), x_sh, tw, req_b);
           return {req_x ? dx : kInvalidTensor, req_w ? dw : kInvalidTensor,
                   req_b ? db : kInvalidTensor};
         });
  return out;
}

VarId Tape::softmax(VarId x, int32_t axis, const std::string& name) {
  VarId x_f32 = cast(x, DType::F32);
  TensorId probs = nn::softmax(gb_, name.empty() ? auto_name("softmax") : name, tensor(x_f32), axis);
  VarId out = make_var(probs, requires_grad(x_f32));
  record({out}, {x_f32}, [this, probs, axis](const std::vector<TensorId>& og) -> std::vector<TensorId> {
    if (og[0] == kInvalidTensor) return {kInvalidTensor};
    return {nn::softmax_grad(gb_, auto_name("softmax_grad"), probs,
                             cast_tensor(og[0], DType::F32), axis)};
  });
  return out;
}

VarId Tape::log_softmax(VarId x, int32_t axis, const std::string& name) {
  VarId x_f32 = cast(x, DType::F32);
  TensorId lp = nn::log_softmax(gb_, name.empty() ? auto_name("log_softmax") : name, tensor(x_f32), axis);
  VarId out = make_var(lp, requires_grad(x_f32));
  record({out}, {x_f32}, [this, lp, axis](const std::vector<TensorId>& og) -> std::vector<TensorId> {
    if (og[0] == kInvalidTensor) return {kInvalidTensor};
    return {nn::log_softmax_grad(gb_, auto_name("lsm_grad"), lp,
                                 cast_tensor(og[0], DType::F32), axis)};
  });
  return out;
}

VarId Tape::causal_softmax(VarId scores, float scale_factor, const std::string& name) {
  VarId s_f32 = cast(scores, DType::F32);
  bool req_s = requires_grad(s_f32);
  TensorId probs = nn::causal_softmax(gb_, name.empty() ? auto_name("csoftmax") : name,
                                      tensor(s_f32), scale_factor);
  VarId out = make_var(probs, req_s);
  record({out}, {s_f32},
         [this, probs, scale_factor, req_s](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor || !req_s) return {kInvalidTensor};
           return {nn::causal_softmax_grad(gb_, auto_name("csoftmax_grad"), probs,
                                           cast_tensor(og[0], DType::F32), scale_factor)};
         });
  return out;
}

VarId Tape::cross_entropy_loss(VarId logits, VarId targets, TensorId loss_out, const std::string& name) {
  VarId l_f32 = cast(logits, DType::F32);
  Shape orig_sh = shape(l_f32);
  TensorId ttgt = tensor(targets);
  bool req_l = requires_grad(l_f32);
  auto [loss_t, probs] = nn::cross_entropy_loss(gb_, name, tensor(l_f32), ttgt, loss_out);
  VarId out = make_var(loss_t, req_l);
  record({out}, {l_f32, targets},
         [this, probs, ttgt, orig_sh, req_l](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor || !req_l) return {kInvalidTensor, kInvalidTensor};
           return {nn::cross_entropy_grad(gb_, auto_name("ce_grad"), probs, ttgt, orig_sh),
                   kInvalidTensor};
         });
  return out;
}

VarId Tape::mse_loss(VarId pred, VarId target, TensorId loss_out, const std::string& name) {
  VarId p_f32 = cast(pred, DType::F32), t_f32 = cast(target, DType::F32);
  TensorId tp = tensor(p_f32), tt = tensor(t_f32);
  bool req_p = requires_grad(p_f32);
  TensorId loss_t = nn::mse_loss(gb_, name, tp, tt, loss_out);
  VarId out = make_var(loss_t, req_p);
  record({out}, {p_f32, t_f32},
         [this, tp, tt, req_p](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor || !req_p) return {kInvalidTensor, kInvalidTensor};
           return {nn::mse_grad(gb_, auto_name("mse_grad"), tp, tt), kInvalidTensor};
         });
  return out;
}

VarId Tape::bce_with_logits_loss(VarId logits, VarId targets, TensorId loss_out, const std::string& name) {
  VarId l_f32 = cast(logits, DType::F32), t_f32 = cast(targets, DType::F32);
  TensorId tl = tensor(l_f32), tt = tensor(t_f32);
  bool req_l = requires_grad(l_f32);
  TensorId loss_t = nn::bce_with_logits_loss(gb_, name, tl, tt, loss_out);
  VarId out = make_var(loss_t, req_l);
  record({out}, {l_f32, t_f32},
         [this, tl, tt, req_l](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor || !req_l) return {kInvalidTensor, kInvalidTensor};
           return {nn::bce_with_logits_grad(gb_, auto_name("bce_grad"), tl, tt), kInvalidTensor};
         });
  return out;
}

VarId Tape::rope(VarId x, TensorId cos_table, TensorId sin_table,
                 int32_t pos_offset_uid, int32_t t_sym_uid, const std::string& name) {
  VarId x_c = cast(x, low_prec_dtype(dtype(x)));
  DType c_dt = dtype(x_c);
  bool req_x = requires_grad(x_c);
  TensorId out_t = nn::rope(gb_, name.empty() ? auto_name("rope") : name,
                            tensor(x_c), cos_table, sin_table, pos_offset_uid, t_sym_uid, false);
  VarId out = make_var(out_t, req_x);
  record({out}, {x_c},
         [this, cos_table, sin_table, pos_offset_uid, t_sym_uid, c_dt, req_x](
             const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor || !req_x) return {kInvalidTensor};
           return {nn::rope(gb_, auto_name("rope_grad"), cast_tensor(og[0], c_dt),
                            cos_table, sin_table, pos_offset_uid, t_sym_uid, true)};
         });
  return out;
}

VarId Tape::gather(VarId x, int32_t axis, VarId index, const std::string& name) {
  TensorId tx = tensor(x), tidx = tensor(index);
  Shape x_sh = shape(x);
  bool req_x = requires_grad(x);
  TensorId out_t = nn::gather(gb_, name.empty() ? auto_name("gather") : name, tx, axis, tidx);
  VarId out = make_var(out_t, req_x);
  record({out}, {x, index},
         [this, x_sh, axis, tidx, req_x](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor || !req_x) return {kInvalidTensor, kInvalidTensor};
           return {nn::gather_grad(gb_, auto_name("gather_grad"), og[0], x_sh, axis, tidx),
                   kInvalidTensor};
         });
  return out;
}

VarId Tape::scatter_add(VarId src, int32_t axis, VarId index, VarId values, const std::string& name) {
  TensorId tsrc = tensor(src), tidx = tensor(index), tval = tensor(values);
  bool req_s = requires_grad(src), req_v = requires_grad(values);
  TensorId out_t = nn::scatter_add(gb_, name.empty() ? auto_name("scatter_add") : name,
                                   tsrc, axis, tidx, tval);
  VarId out = make_var(out_t, req_s || req_v);
  record({out}, {src, index, values},
         [this, axis, tidx, req_s, req_v](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor) return {kInvalidTensor, kInvalidTensor, kInvalidTensor};
           TensorId dsrc = req_s ? og[0] : kInvalidTensor;
           TensorId dval = req_v ? nn::gather(gb_, auto_name("scatter_add_dval"), og[0], axis, tidx)
                                 : kInvalidTensor;
           return {dsrc, kInvalidTensor, dval};
         });
  return out;
}

VarId Tape::maxpool2d(VarId x, int32_t kh, int32_t kw, int32_t stride_h, int32_t stride_w,
                      int32_t pad_h, int32_t pad_w, const std::string& name) {
  int32_t sh = (stride_h > 0) ? stride_h : kh;
  int32_t sw = (stride_w > 0) ? stride_w : kw;
  TensorId tx = tensor(x);
  Shape x_sh = shape(x);
  bool req_x = requires_grad(x);
  nn::MaxPool2dOut res = nn::maxpool2d(gb_, name.empty() ? auto_name("maxpool2d") : name,
                                       tx, kh, kw, sh, sw, pad_h, pad_w);
  VarId out = make_var(res.out, req_x);
  TensorId argmax = res.argmax;
  record({out}, {x},
         [this, argmax, x_sh, kh, kw, sh, sw, pad_h, pad_w, req_x](
             const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor || !req_x) return {kInvalidTensor};
           return {nn::maxpool2d_grad(gb_, auto_name("maxpool2d_grad"), og[0], argmax, x_sh,
                                      kh, kw, sh, sw, pad_h, pad_w)};
         });
  return out;
}

VarId Tape::scatter_reduce(VarId src, int32_t axis, VarId index, VarId values, AtomicOp op,
                           const std::string& name) {
  if (op == AtomicOp::Add) return scatter_add(src, axis, index, values, name);
  TensorId out_t = nn::scatter_reduce(gb_, name.empty() ? auto_name("scatter_rmw") : name,
                                      tensor(src), axis, tensor(index), tensor(values), op);
  return make_var(out_t, false);
}

VarId Tape::avgpool2d(VarId x, int32_t kh, int32_t kw, int32_t stride_h, int32_t stride_w,
                      int32_t pad_h, int32_t pad_w, bool count_include_pad,
                      const std::string& name) {
  const int32_t sh = stride_h > 0 ? stride_h : kh;
  const int32_t sw = stride_w > 0 ? stride_w : kw;
  const Shape in_sh = shape(x);
  const bool req_x = requires_grad(x);
  TensorId out_t = nn::avgpool2d(gb_, name.empty() ? auto_name("avgpool2d") : name,
                                 tensor(x), kh, kw, sh, sw, pad_h, pad_w, count_include_pad);
  VarId out = make_var(out_t, req_x);
  record({out}, {x},
         [this, in_sh, kh, kw, sh, sw, pad_h, pad_w, count_include_pad, req_x](
             const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor || !req_x) return {kInvalidTensor};
           return {nn::avgpool2d_grad(gb_, auto_name("avgpool2d_grad"), og[0], in_sh,
                                      kh, kw, sh, sw, pad_h, pad_w, count_include_pad)};
         });
  return out;
}

}  // namespace tileir::autograd
