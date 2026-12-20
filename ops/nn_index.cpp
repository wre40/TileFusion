module tileir.ops.nn;

import std;
import tileir.ir.expr;
import :helpers;

namespace tileir::nn {

namespace {

TensorId copy_to_dtype(GraphBuilder& gb, const std::string& name, TensorId src, DType dst_dt) {
  const Shape sh = gb.graph().tensors[src].shape;
  const int32_t n = static_cast<int32_t>(shape_numel(sh));
  TensorId out = gb.add_temp(name, sh, dst_dt);
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t ps = add_typed_param(b, gb, src, false);
  uint32_t po = add_typed_param(b, gb, out, true);
  b.begin_map({n});
  store(b, po, load(b, ps));
  b.end_map();
  gb.add_op(name, std::move(ir), {src}, {out});
  return out;
}

}  // namespace

TensorId gather(GraphBuilder& gb, const std::string& name, TensorId x,
                int32_t axis, TensorId index) {
  const Shape x_sh = gb.graph().tensors[x].shape;
  const DType x_dt = gb.graph().tensors[x].dtype;
  const Shape idx_sh = gb.graph().tensors[index].shape;
  const AxisSplit sp = AxisSplit::from(idx_sh, axis);
  const int32_t src_d = x_sh[sp.axis];

  TensorId out = gb.add_temp(name + "_out", idx_sh, x_dt);
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t px = add_typed_param(b, gb, x, false);
  uint32_t pidx = add_typed_param(b, gb, index, false);
  uint32_t po = add_typed_param(b, gb, out, true);

  b.begin_map({sp.outer, sp.dim, sp.inner});
  Expr o = idx(b, 0), i = idx(b, 2);
  Expr g = load(b, pidx, {sp.dim * sp.inner, sp.inner, 1});
  Expr valid = (g >= 0) & (g < src_d);
  Expr src_off = (o * src_d + g) * sp.inner + i;
  store(b, po, load_at_masked(b, px, src_off, valid, f32(b, 0.0f)), {sp.dim * sp.inner, sp.inner, 1});
  b.end_map();

  gb.add_op(name, std::move(ir), {x, index}, {out});
  return out;
}

TensorId scatter_reduce(GraphBuilder& gb, const std::string& name, TensorId src,
                        int32_t axis, TensorId index, TensorId values,
                        AtomicOp op, std::optional<Shape> out_shape_override) {
  const Shape dst_sh = (src != kInvalidTensor) ? gb.graph().tensors[src].shape
                                               : *out_shape_override;
  const DType dst_dt = (src != kInvalidTensor) ? gb.graph().tensors[src].dtype
                                               : DTypePolicy::grad_dtype(gb.graph().tensors[values].dtype);
  const DType acc_dt = DTypePolicy::accum_dtype(dst_dt);
  const Shape idx_sh = gb.graph().tensors[index].shape;
  const AxisSplit sp = AxisSplit::from(idx_sh, axis);
  const int32_t dst_d = dst_sh[sp.axis];

  TensorId acc = (src != kInvalidTensor)
                     ? copy_to_dtype(gb, name + "_init", src, acc_dt)
                     : zero_fill(gb, name + "_zero", dst_sh, acc_dt);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t pidx = add_typed_param(b, gb, index, false);
  uint32_t pval = add_typed_param(b, gb, values, false);
  uint32_t pacc = add_typed_param(b, gb, acc, true);

  b.begin_map({sp.outer, sp.dim, sp.inner});
  Expr o = idx(b, 0), i = idx(b, 2);
  Expr g = load(b, pidx, {sp.dim * sp.inner, sp.inner, 1});
  Expr valid = (g >= 0) & (g < dst_d);
  Expr dst_off = (o * dst_d + g) * sp.inner + i;
  Expr val = load(b, pval, {sp.dim * sp.inner, sp.inner, 1});
  atomic_rmw_masked(b, op, pacc, dst_off, val, valid);
  b.end_map();

  gb.add_op(name, std::move(ir), {index, values}, {}, {acc});
  if (dst_dt != acc_dt) return copy_to_dtype(gb, name + "_cast", acc, dst_dt);
  return acc;
}

TensorId scatter_add(GraphBuilder& gb, const std::string& name, TensorId src,
                     int32_t axis, TensorId index, TensorId values,
                     std::optional<Shape> out_shape_override) {
  return scatter_reduce(gb, name, src, axis, index, values, AtomicOp::Add, out_shape_override);
}

TensorId gather_grad(GraphBuilder& gb, const std::string& name, TensorId dy,
                     Shape x_shape, int32_t axis, TensorId index) {
  return scatter_add(gb, name, kInvalidTensor, axis, index, dy, x_shape);
}

MaxPool2dOut maxpool2d(GraphBuilder& gb, const std::string& name, TensorId x,
                       int32_t kh, int32_t kw, int32_t stride_h, int32_t stride_w,
                       int32_t pad_h, int32_t pad_w) {
  const Window2D w = Window2D::from(gb.graph().tensors[x].shape, kh, kw, stride_h, stride_w, pad_h, pad_w);
  const DType x_dt = gb.graph().tensors[x].dtype;
  const DType argmax_dt = select_index_dtype(static_cast<uint64_t>(kh) * static_cast<uint64_t>(kw));

  TensorId out = gb.add_temp(name + "_out", w.out_shape(), x_dt);
  TensorId argmax = gb.add_temp(name + "_argmax", w.out_shape(), argmax_dt);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t px = add_typed_param(b, gb, x, false);
  uint32_t po = add_typed_param(b, gb, out, true);
  uint32_t parg = add_typed_param(b, gb, argmax, true);

  b.begin_map({w.N * w.C, w.out_h, w.out_w});
  Expr neg_inf = f32(b, -std::numeric_limits<float>::infinity());
  auto [best_val, best_idx] = emit_window_2d<2>(
      b, w, idx(b, 0), idx(b, 1), idx(b, 2), {neg_inf, i32(b, 0)},
      [&](Expr r, Expr c, Expr off, Expr valid, std::array<Expr, 2> st) {
        Expr v = load_at_masked(b, px, off, valid, neg_inf);
        Expr better = v > st[0];
        return std::array<Expr, 2>{select(better, v, st[0]),
                                   select(better, r * kw + c, st[1])};
      });

  store(b, po, best_val, {w.out_h * w.out_w, w.out_w, 1});
  store(b, parg, best_idx, {w.out_h * w.out_w, w.out_w, 1});
  b.end_map();

  gb.add_op(name, std::move(ir), {x}, {out, argmax});
  return {out, argmax};
}

TensorId maxpool2d_grad(GraphBuilder& gb, const std::string& name, TensorId dy,
                        TensorId argmax, Shape in_shape,
                        int32_t kh, int32_t kw, int32_t stride_h, int32_t stride_w,
                        int32_t pad_h, int32_t pad_w) {
  const Window2D w = Window2D::from(in_shape, kh, kw, stride_h, stride_w, pad_h, pad_w);
  const DType dx_dt = DTypePolicy::grad_dtype(gb.graph().tensors[dy].dtype);
  TensorId dx = zero_fill(gb, name + "_zero", in_shape, dx_dt);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t pdy = add_typed_param(b, gb, dy, false);
  uint32_t parg = add_typed_param(b, gb, argmax, false);
  uint32_t pdx = add_typed_param(b, gb, dx, true);

  b.begin_map({w.N * w.C, w.out_h, w.out_w});
  Expr nc = idx(b, 0), oh = idx(b, 1), ow = idx(b, 2);
  Expr g = load(b, pdy, {w.out_h * w.out_w, w.out_w, 1});
  Expr local_idx = load(b, parg, {w.out_h * w.out_w, w.out_w, 1});
  Expr ih = oh * stride_h - pad_h + (local_idx / kw);
  Expr iw = ow * stride_w - pad_w + (local_idx % kw);
  Expr valid = (ih >= 0) & (ih < w.H) & (iw >= 0) & (iw < w.W);
  Expr dst_off = nc * (w.H * w.W) + ih * w.W + iw;
  atomic_add_masked(b, pdx, dst_off, g, valid);
  b.end_map();

  gb.add_op(name, std::move(ir), {dy, argmax}, {}, {dx});
  return dx;
}

TensorId avgpool2d(GraphBuilder& gb, const std::string& name, TensorId x,
                   int32_t kh, int32_t kw, int32_t stride_h, int32_t stride_w,
                   int32_t pad_h, int32_t pad_w, bool count_include_pad) {
  const Window2D w = Window2D::from(gb.graph().tensors[x].shape, kh, kw, stride_h, stride_w, pad_h, pad_w);
  const DType x_dt = gb.graph().tensors[x].dtype;
  TensorId out = gb.add_temp(name + "_out", w.out_shape(), x_dt);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t px = add_typed_param(b, gb, x, false);
  uint32_t po = add_typed_param(b, gb, out, true);

  b.begin_map({w.N * w.C, w.out_h, w.out_w});
  Expr zero_f = f32(b, 0.0f);
  if (count_include_pad) {
    auto [acc] = emit_window_2d<1>(
        b, w, idx(b, 0), idx(b, 1), idx(b, 2), {zero_f},
        [&](Expr, Expr, Expr off, Expr valid, std::array<Expr, 1> st) {
          return std::array<Expr, 1>{st[0] + load_at_masked(b, px, off, valid, zero_f)};
        });
    store(b, po, acc * (1.0f / static_cast<float>(kh * kw)), {w.out_h * w.out_w, w.out_w, 1});
  } else {
    auto [acc, cnt] = emit_window_2d<2>(
        b, w, idx(b, 0), idx(b, 1), idx(b, 2), {zero_f, zero_f},
        [&](Expr, Expr, Expr off, Expr valid, std::array<Expr, 2> st) {
          Expr v = load_at_masked(b, px, off, valid, zero_f);
          Expr c1 = select(valid, f32(b, 1.0f), zero_f);
          return std::array<Expr, 2>{st[0] + v, st[1] + c1};
        });
    store(b, po, acc / max(cnt, f32(b, 1.0f)), {w.out_h * w.out_w, w.out_w, 1});
  }
  b.end_map();

  gb.add_op(name, std::move(ir), {x}, {out});
  return out;
}

TensorId avgpool2d_grad(GraphBuilder& gb, const std::string& name, TensorId dy,
                        Shape in_shape, int32_t kh, int32_t kw,
                        int32_t stride_h, int32_t stride_w,
                        int32_t pad_h, int32_t pad_w, bool count_include_pad) {
  const Window2D w = Window2D::from(in_shape, kh, kw, stride_h, stride_w, pad_h, pad_w);
  const DType dx_dt = DTypePolicy::grad_dtype(gb.graph().tensors[dy].dtype);
  TensorId dx = zero_fill(gb, name + "_zero", in_shape, dx_dt);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t pdy = add_typed_param(b, gb, dy, false);
  uint32_t pdx = add_typed_param(b, gb, dx, true);

  b.begin_map({w.N * w.C, w.out_h, w.out_w});
  Expr nc = idx(b, 0), oh = idx(b, 1), ow = idx(b, 2);
  Expr g = load(b, pdy, {w.out_h * w.out_w, w.out_w, 1});
  Expr denom = f32(b, static_cast<float>(kh * kw));
  if (!count_include_pad) {
    Expr zero_f = f32(b, 0.0f);
    auto [cnt] = emit_window_2d<1>(
        b, w, nc, oh, ow, {zero_f},
        [&](Expr, Expr, Expr, Expr valid, std::array<Expr, 1> st) {
          return std::array<Expr, 1>{st[0] + select(valid, f32(b, 1.0f), zero_f)};
        });
    denom = max(cnt, f32(b, 1.0f));
  }
  Expr scaled_g = g / denom;
  emit_window_2d<1>(
      b, w, nc, oh, ow, {i32(b, 0)},
      [&](Expr, Expr, Expr off, Expr valid, std::array<Expr, 1> st) {
        atomic_add_masked(b, pdx, off, scaled_g, valid);
        return st;
      });
  b.end_map();

  gb.add_op(name, std::move(ir), {dy}, {}, {dx});
  return dx;
}

}  // namespace tileir::nn
