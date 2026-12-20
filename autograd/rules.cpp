module tileir.autograd;

import std;

namespace tileir::autograd {

namespace {

Shape resolve_reshape_shape(const Shape& src, const Shape& spec) {
  int64_t total = static_cast<int64_t>(shape_numel(src));
  int64_t known = 1;
  int neg_idx = -1;
  Shape out = spec;
  for (size_t i = 0; i < out.size(); ++i) {
    if (out[i] < 0) neg_idx = static_cast<int>(i);
    else known *= out[i];
  }
  if (neg_idx >= 0 && known > 0) out[neg_idx] = static_cast<int32_t>(total / known);
  return out;
}

int32_t resolve_axis(int32_t axis, size_t rank) {
  if (axis == kReduceAll) return -1;
  return axis < 0 ? static_cast<int32_t>(rank) + axis : axis;
}

// High-order unary autograd rule: handles optional dtype cast, forward emit, and 1-input backward guard.
template <typename FwdFn, typename BwdFn>
VarId unary_rule(Tape& t, VarId x, std::optional<DType> force_dt,
                 std::string_view prefix, const std::string& name,
                 FwdFn&& fwd, BwdFn&& bwd) {
  VarId xc = force_dt ? t.cast(x, *force_dt) : x;
  const TensorId tx = t.tensor(xc);
  const std::string op_name = name.empty() ? t.auto_name(prefix) : name;
  const TensorId y = fwd(op_name, tx);
  const VarId out = t.make_var(y, t.requires_grad(xc));
  t.record({out}, {xc},
           [&t, tx, y, force_dt, bwd = std::forward<BwdFn>(bwd)](
               const std::vector<TensorId>& og) -> std::vector<TensorId> {
             if (og[0] == kInvalidTensor) return {kInvalidTensor};
             TensorId dy = force_dt ? t.cast_tensor(og[0], *force_dt) : og[0];
             return {bwd(tx, y, dy)};
           });
  return out;
}

// High-order binary autograd rule with AMP casting and broadcast-gradient reduction.
template <typename FwdFn, typename BwdFn>
VarId binary_rule(Tape& t, VarId a, VarId b, std::string_view prefix, const std::string& name,
                  FwdFn&& fwd, BwdFn&& bwd) {
  const DType target_dt = t.low_prec_dtype(t.dtype(a));
  const VarId ac = t.cast(a, target_dt), bc = t.cast(b, target_dt);
  const TensorId ta = t.tensor(ac), tb = t.tensor(bc);
  const Shape a_sh = t.shape(ac), b_sh = t.shape(bc);
  const DType c_dt = t.dtype(ac);
  const bool req_a = t.requires_grad(ac), req_b = t.requires_grad(bc);
  const std::string op_name = name.empty() ? t.auto_name(prefix) : name;
  const TensorId y = fwd(op_name, ta, tb);
  const VarId out = t.make_var(y, req_a || req_b);
  t.record({out}, {ac, bc},
           [&t, ta, tb, a_sh, b_sh, c_dt, req_a, req_b, bwd = std::forward<BwdFn>(bwd)](
               const std::vector<TensorId>& og) -> std::vector<TensorId> {
             if (og[0] == kInvalidTensor) return {kInvalidTensor, kInvalidTensor};
             TensorId dy = t.cast_tensor(og[0], c_dt);
             auto [da, db] = bwd(ta, tb, dy, req_a, req_b);
             return {da != kInvalidTensor ? t.reduce_broadcast_grad(da, a_sh) : kInvalidTensor,
                     db != kInvalidTensor ? t.reduce_broadcast_grad(db, b_sh) : kInvalidTensor};
           });
  return out;
}

}  // namespace

VarId Tape::cast(VarId x, DType target_dtype, const std::string& name) {
  if (dtype(x) == target_dtype) return x;
  DType src_dt = dtype(x);
  return unary_rule(*this, x, std::nullopt, "cast", name,
                    [&](const std::string& n, TensorId tx) { return gb_.cast(n, tx, target_dtype); },
                    [this, src_dt](TensorId, TensorId, TensorId dy) { return cast_tensor(dy, src_dt); });
}

VarId Tape::reshape(VarId x, Shape new_shape, const std::string& name) {
  Shape src_sh = shape(x);
  Shape resolved = resolve_reshape_shape(src_sh, new_shape);
  return unary_rule(*this, x, std::nullopt, "reshape", name,
                    [&](const std::string& n, TensorId tx) { return gb_.reshape(n, tx, resolved); },
                    [this, src_sh](TensorId, TensorId, TensorId dy) {
                      return gb_.reshape(auto_name("reshape_bwd"), dy, src_sh);
                    });
}

VarId Tape::transpose(VarId x, Strides perm, const std::string& name) {
  Strides inv_perm;
  inv_perm.len = perm.size();
  for (size_t i = 0; i < perm.size(); ++i) inv_perm[perm[i]] = static_cast<int32_t>(i);
  return unary_rule(*this, x, std::nullopt, "transpose", name,
                    [&](const std::string& n, TensorId tx) { return gb_.transpose(n, tx, perm); },
                    [this, inv_perm](TensorId, TensorId, TensorId dy) {
                      return gb_.transpose(auto_name("transpose_bwd"), dy, inv_perm);
                    });
}

VarId Tape::slice(VarId x, int32_t axis, int32_t start, int32_t length, const std::string& name) {
  Shape src_sh = shape(x);
  int32_t ax = axis < 0 ? static_cast<int32_t>(src_sh.size()) + axis : axis;
  return unary_rule(*this, x, std::nullopt, "slice", name,
                    [&](const std::string& n, TensorId tx) { return nn::slice_tensor(gb_, n, tx, ax, start, length); },
                    [this, src_sh, ax, start](TensorId, TensorId, TensorId dy) {
                      return nn::slice_grad(gb_, auto_name("slice_bwd"), dy, src_sh, ax, start);
                    });
}

VarId Tape::concat(std::span<const VarId> inputs, int32_t axis, const std::string& name) {
  const Shape sh0 = shape(inputs[0]);
  int32_t ax = axis < 0 ? static_cast<int32_t>(sh0.size()) + axis : axis;
  std::vector<TensorId> tids;
  std::vector<VarId> in_vars;
  std::vector<int32_t> lens;
  bool any_req = false;
  for (VarId v : inputs) {
    tids.push_back(tensor(v));
    in_vars.push_back(v);
    lens.push_back(shape(v)[ax]);
    if (requires_grad(v)) any_req = true;
  }
  TensorId out_t = nn::concat(gb_, name.empty() ? auto_name("concat") : name, tids, ax);
  VarId out = make_var(out_t, any_req);
  record({out}, std::move(in_vars),
         [this, ax, lens](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor) return std::vector<TensorId>(lens.size(), kInvalidTensor);
           std::vector<TensorId> grads;
           grads.reserve(lens.size());
           int32_t off = 0;
           for (int32_t len : lens) {
             grads.push_back(nn::slice_tensor(gb_, auto_name("concat_bwd"), og[0], ax, off, len));
             off += len;
           }
           return grads;
         });
  return out;
}

VarId Tape::matmul(VarId a, VarId b, bool trans_a, bool trans_b, const std::string& name) {
  const Shape a_sh = shape(a);
  const Shape b_sh = shape(b);
  if (a_sh.size() > 2 && b_sh.size() == 2 && !trans_a) {
    Shape out_sh;
    for (size_t i = 0; i + 1 < a_sh.size(); ++i) out_sh.push_back(a_sh[i]);
    out_sh.push_back(trans_b ? b_sh[0] : b_sh[1]);
    VarId a2d = reshape(a, Shape{-1, a_sh.back()});
    VarId y2d = matmul(a2d, b, false, trans_b, name);
    return reshape(y2d, out_sh);
  }
  DType target_dt = low_prec_dtype(dtype(a));
  VarId a_c = cast(a, target_dt), b_c = cast(b, target_dt);
  TensorId ta = tensor(a_c), tb = tensor(b_c);
  DType c_dt = dtype(a_c);
  bool req_a = requires_grad(a_c), req_b = requires_grad(b_c);
  TensorId out_t = gb_.matmul(name.empty() ? auto_name("matmul") : name, ta, tb, trans_a, trans_b);
  VarId out = make_var(out_t, req_a || req_b);
  record({out}, {a_c, b_c},
         [this, ta, tb, c_dt, req_a, req_b, trans_a, trans_b](
             const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor) return {kInvalidTensor, kInvalidTensor};
           TensorId dy_c = cast_tensor(og[0], c_dt);
           TensorId da = kInvalidTensor, db = kInvalidTensor;
           if (req_a) {
             if (!trans_a && !trans_b) da = gb_.matmul(auto_name("mm_da"), dy_c, tb, false, true);
             else if (!trans_a && trans_b) da = gb_.matmul(auto_name("mm_da"), dy_c, tb, false, false);
             else if (trans_a && !trans_b) da = gb_.matmul(auto_name("mm_da"), tb, dy_c, false, true);
             else da = gb_.matmul(auto_name("mm_da"), tb, dy_c, true, true);
           }
           if (req_b) {
             if (!trans_a && !trans_b) db = gb_.matmul(auto_name("mm_db"), ta, dy_c, true, false);
             else if (!trans_a && trans_b) db = gb_.matmul(auto_name("mm_db"), dy_c, ta, true, false);
             else if (trans_a && !trans_b) db = gb_.matmul(auto_name("mm_db"), ta, dy_c, false, false);
             else db = gb_.matmul(auto_name("mm_db"), dy_c, ta, true, true);
           }
           return {da, db};
         });
  return out;
}

VarId Tape::bias_add(VarId x, VarId bias, const std::string& name) {
  DType target_dt = low_prec_dtype(dtype(x));
  VarId x_c = cast(x, target_dt), b_c = cast(bias, target_dt);
  DType c_dt = dtype(x_c);
  bool req_x = requires_grad(x_c), req_b = requires_grad(b_c);
  TensorId out_t = nn::bias_add(gb_, name.empty() ? auto_name("bias_add") : name, tensor(x_c), tensor(b_c));
  VarId out = make_var(out_t, req_x || req_b);
  record({out}, {x_c, b_c},
         [this, c_dt, req_x, req_b](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor) return {kInvalidTensor, kInvalidTensor};
           TensorId dy_c = cast_tensor(og[0], c_dt);
           TensorId dx = req_x ? dy_c : kInvalidTensor, db = kInvalidTensor;
           if (req_b) {
             const Shape sh = gb_.graph().tensors[dy_c].shape;
             int32_t last = sh.back();
             int32_t rows = static_cast<int32_t>(shape_numel(sh)) / last;
             db = gb_.reduce(auto_name("b_db"), ReduceOp::Sum,
                             gb_.reshape(auto_name("b_dy2d"), dy_c, Shape{rows, last}), 0);
           }
           return {dx, db};
         });
  return out;
}

VarId Tape::add(VarId a, VarId b, const std::string& name) {
  return binary_rule(*this, a, b, "add", name,
                     [&](const std::string& n, TensorId ta, TensorId tb) {
                       return gb_.elem(n, ElemOp::Add, {ta, tb});
                     },
                     [](TensorId, TensorId, TensorId dy, bool ra, bool rb) {
                       return std::pair{ra ? dy : kInvalidTensor, rb ? dy : kInvalidTensor};
                     });
}

VarId Tape::sub(VarId a, VarId b, const std::string& name) {
  return binary_rule(*this, a, b, "sub", name,
                     [&](const std::string& n, TensorId ta, TensorId tb) {
                       return gb_.elem(n, ElemOp::Sub, {ta, tb});
                     },
                     [this](TensorId, TensorId, TensorId dy, bool ra, bool rb) {
                       return std::pair{ra ? dy : kInvalidTensor,
                                        rb ? gb_.elem(auto_name("sub_neg"), ElemOp::Neg, {dy}) : kInvalidTensor};
                     });
}

VarId Tape::mul(VarId a, VarId b, const std::string& name) {
  return binary_rule(*this, a, b, "mul", name,
                     [&](const std::string& n, TensorId ta, TensorId tb) {
                       return gb_.elem(n, ElemOp::Mul, {ta, tb});
                     },
                     [this](TensorId ta, TensorId tb, TensorId dy, bool ra, bool rb) {
                       return std::pair{ra ? gb_.elem(auto_name("mul_da"), ElemOp::Mul, {dy, tb}) : kInvalidTensor,
                                        rb ? gb_.elem(auto_name("mul_db"), ElemOp::Mul, {dy, ta}) : kInvalidTensor};
                     });
}

VarId Tape::div(VarId a, VarId b, const std::string& name) {
  return binary_rule(*this, a, b, "div", name,
                     [&](const std::string& n, TensorId ta, TensorId tb) {
                       return gb_.elem(n, ElemOp::Div, {ta, tb});
                     },
                     [this](TensorId ta, TensorId tb, TensorId dy, bool ra, bool rb) {
                       TensorId da = ra ? gb_.elem(auto_name("div_da"), ElemOp::Div, {dy, tb}) : kInvalidTensor;
                       TensorId db = kInvalidTensor;
                       if (rb) {
                         TensorId b2 = gb_.elem(auto_name("div_b2"), ElemOp::Mul, {tb, tb});
                         TensorId num = gb_.elem(auto_name("div_num"), ElemOp::Neg,
                                                 {gb_.elem(auto_name("div_da2"), ElemOp::Mul, {dy, ta})});
                         db = gb_.elem(auto_name("div_db"), ElemOp::Div, {num, b2});
                       }
                       return std::pair{da, db};
                     });
}

VarId Tape::neg(VarId x, const std::string& name) {
  return unary_rule(*this, x, std::nullopt, "neg", name,
                    [&](const std::string& n, TensorId tx) { return gb_.elem(n, ElemOp::Neg, {tx}); },
                    [this](TensorId, TensorId, TensorId dy) { return gb_.elem(auto_name("neg_bwd"), ElemOp::Neg, {dy}); });
}

VarId Tape::abs(VarId x, const std::string& name) {
  return unary_rule(*this, x, std::nullopt, "abs", name,
                    [&](const std::string& n, TensorId tx) { return gb_.elem(n, ElemOp::Abs, {tx}); },
                    [this](TensorId tx, TensorId, TensorId dy) { return nn::abs_grad(gb_, auto_name("abs_bwd"), tx, dy); });
}

VarId Tape::scale(VarId x, float factor, const std::string& name) {
  return unary_rule(*this, x, std::nullopt, "scale", name,
                    [&](const std::string& n, TensorId tx) { return nn::scale(gb_, n, tx, factor); },
                    [this, factor](TensorId, TensorId, TensorId dy) { return nn::scale(gb_, auto_name("scale_bwd"), dy, factor); });
}

VarId Tape::exp(VarId x, const std::string& name) {
  return unary_rule(*this, x, DType::F32, "exp", name,
                    [&](const std::string& n, TensorId tx) { return nn::exp_tensor(gb_, n, tx); },
                    [this](TensorId, TensorId y, TensorId dy) { return gb_.elem(auto_name("exp_bwd"), ElemOp::Mul, {dy, y}); });
}

VarId Tape::log(VarId x, const std::string& name) {
  return unary_rule(*this, x, DType::F32, "log", name,
                    [&](const std::string& n, TensorId tx) { return nn::log_tensor(gb_, n, tx); },
                    [this](TensorId tx, TensorId, TensorId dy) { return gb_.elem(auto_name("log_bwd"), ElemOp::Div, {dy, tx}); });
}

VarId Tape::sqrt(VarId x, const std::string& name) {
  return unary_rule(*this, x, DType::F32, "sqrt", name,
                    [&](const std::string& n, TensorId tx) { return nn::sqrt_tensor(gb_, n, tx); },
                    [this](TensorId, TensorId y, TensorId dy) {
                      return gb_.elem(auto_name("sqrt_bwd"), ElemOp::Div, {dy, nn::scale(gb_, auto_name("sqrt_2y"), y, 2.0f)});
                    });
}

VarId Tape::pow(VarId x, float exponent, const std::string& name) {
  return unary_rule(*this, x, DType::F32, "pow", name,
                    [&](const std::string& n, TensorId tx) { return nn::pow_scalar(gb_, n, tx, exponent); },
                    [this, exponent](TensorId tx, TensorId, TensorId dy) {
                      return nn::pow_scalar_grad(gb_, auto_name("pow_bwd"), tx, dy, exponent);
                    });
}

VarId Tape::clamp(VarId x, float min_val, float max_val, const std::string& name) {
  return unary_rule(*this, x, std::nullopt, "clamp", name,
                    [&](const std::string& n, TensorId tx) { return nn::clamp(gb_, n, tx, min_val, max_val); },
                    [this, min_val, max_val](TensorId tx, TensorId, TensorId dy) {
                      return nn::clamp_grad(gb_, auto_name("clamp_bwd"), tx, dy, min_val, max_val);
                    });
}

VarId Tape::sum(VarId x, int32_t axis, bool keepdim, const std::string& name) {
  VarId x_f = cast(x, DType::F32);
  const Shape src_sh = shape(x_f);
  const int32_t ax = resolve_axis(axis, src_sh.size());
  TensorId out_t = gb_.reduce(name.empty() ? auto_name("sum") : name, ReduceOp::Sum, tensor(x_f), ax);
  Shape keep_sh;
  if (ax < 0) {
    keep_sh = Shape{1};
    if (keepdim) {
      Shape ones;
      for (size_t i = 0; i < src_sh.size(); ++i) ones.push_back(1);
      out_t = gb_.reshape(auto_name("sum_kd"), out_t, ones);
    }
  } else {
    keep_sh = src_sh;
    keep_sh[ax] = 1;
    if (keepdim) out_t = gb_.reshape(auto_name("sum_kd"), out_t, keep_sh);
  }
  VarId out = make_var(out_t, requires_grad(x_f));
  record({out}, {x_f}, [this, src_sh, keep_sh, ax](const std::vector<TensorId>& og) -> std::vector<TensorId> {
    if (og[0] == kInvalidTensor) return {kInvalidTensor};
    TensorId dy = cast_tensor(og[0], DType::F32);
    TensorId dy_k = (ax < 0) ? gb_.reshape(auto_name("sum_dy1"), dy, Shape{1})
                             : gb_.reshape(auto_name("sum_dyk"), dy, keep_sh);
    TensorId zeros = nn::zero_fill(gb_, auto_name("sum_z"), src_sh, DType::F32);
    return {gb_.elem(auto_name("sum_bwd"), ElemOp::Add, {zeros, dy_k})};
  });
  return out;
}

VarId Tape::mean(VarId x, int32_t axis, bool keepdim, const std::string& name) {
  const Shape src_sh = shape(x);
  const int32_t ax = resolve_axis(axis, src_sh.size());
  const float denom = (ax < 0) ? static_cast<float>(shape_numel(src_sh))
                               : static_cast<float>(src_sh[ax]);
  VarId s = sum(x, axis, keepdim, name.empty() ? auto_name("mean_sum") : name + "_sum");
  return scale(s, 1.0f / denom, name.empty() ? auto_name("mean") : name);
}

VarId Tape::max(VarId x, int32_t axis, bool keepdim, const std::string& name) {
  VarId x_f = cast(x, DType::F32);
  const Shape src_sh = shape(x_f);
  const int32_t ax = resolve_axis(axis, src_sh.size());
  TensorId tx = tensor(x_f);
  TensorId m_raw = gb_.reduce(name.empty() ? auto_name("max") : name, ReduceOp::Max, tx, ax);
  Shape keep_sh;
  TensorId m_keep = m_raw;
  TensorId out_t = m_raw;
  if (ax < 0) {
    keep_sh = Shape{1};
    if (keepdim) {
      Shape ones;
      for (size_t i = 0; i < src_sh.size(); ++i) ones.push_back(1);
      out_t = gb_.reshape(auto_name("max_kd"), m_raw, ones);
    }
  } else {
    keep_sh = src_sh;
    keep_sh[ax] = 1;
    m_keep = gb_.reshape(auto_name("max_mk"), m_raw, keep_sh);
    out_t = keepdim ? m_keep : m_raw;
  }
  VarId out = make_var(out_t, requires_grad(x_f));
  record({out}, {x_f},
         [this, tx, m_keep, keep_sh, ax](const std::vector<TensorId>& og) -> std::vector<TensorId> {
           if (og[0] == kInvalidTensor) return {kInvalidTensor};
           TensorId dy = cast_tensor(og[0], DType::F32);
           TensorId dy_k = (ax < 0) ? gb_.reshape(auto_name("max_dy1"), dy, Shape{1})
                                    : gb_.reshape(auto_name("max_dyk"), dy, keep_sh);
           return {nn::max_reduce_grad(gb_, auto_name("max_bwd"), tx, m_keep, dy_k, ax)};
         });
  return out;
}

}  // namespace tileir::autograd
