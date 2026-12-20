module tileir.ops.nn;

import std;
import tileir.ir.expr;
import tileir.ops.math;
import :helpers;

namespace tileir::nn {

TensorId embedding(GraphBuilder& gb, const std::string& name, TensorId table, TensorId indices) {
  const int32_t d = gb.graph().tensors[table].shape[1];
  const DType tbl_dt = gb.graph().tensors[table].dtype;
  const Shape idx_sh = gb.graph().tensors[indices].shape;
  const int32_t n_tok = static_cast<int32_t>(shape_numel(idx_sh));
  Shape out_sh = idx_sh;
  out_sh.push_back(d);
  TensorId out = gb.add_temp(name + "_out", out_sh, tbl_dt);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t ptbl = add_typed_param(b, gb, table, false);
  uint32_t pidx = add_typed_param(b, gb, indices, false);
  uint32_t po = add_typed_param(b, gb, out, true);
  b.begin_map({n_tok, d});
  Expr tok = load_at(b, pidx, idx(b, 0));
  store(b, po, load_at(b, ptbl, tok * d + idx(b, 1)), {d, 1});
  b.end_map();
  gb.add_op(name, std::move(ir), {table, indices}, {out});
  return out;
}

TensorId embedding_grad(GraphBuilder& gb, const std::string& name, TensorId dy, TensorId indices,
                        int32_t vocab_size) {
  const int32_t d = gb.graph().tensors[dy].shape.back();
  const Shape idx_sh = gb.graph().tensors[indices].shape;
  const int32_t n_tok = static_cast<int32_t>(shape_numel(idx_sh));
  const DType grad_dt = DTypePolicy::grad_dtype(gb.graph().tensors[dy].dtype);
  TensorId dtable = zero_fill(gb, name + "_zero", Shape{vocab_size, d}, grad_dt);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t pdy = add_typed_param(b, gb, dy, false);
  uint32_t pidx = add_typed_param(b, gb, indices, false);
  uint32_t pdt = add_typed_param(b, gb, dtable, true);
  b.begin_map({n_tok, d});
  Expr tok = load_at(b, pidx, idx(b, 0));
  atomic_add(b, pdt, tok * d + idx(b, 1), load(b, pdy, {d, 1}));
  b.end_map();
  gb.add_op(name, std::move(ir), {dy, indices}, {}, {dtable});
  return dtable;
}


TensorId max_reduce_grad(GraphBuilder& gb, const std::string& name, TensorId x,
                         TensorId max_keep, TensorId dy_keep, int32_t axis) {
  const Shape x_sh = gb.graph().tensors[x].shape;
  const int32_t n = static_cast<int32_t>(shape_numel(x_sh));
  TensorId mask = gb.add_temp(name + "_mask", x_sh, DType::F32);
  if (axis < 0) {
    KernelIR ir;
    ir.name = name + "_mk";
    IRBuilder b(ir);
    uint32_t px = add_typed_param(b, gb, x, false);
    uint32_t pm = add_typed_param(b, gb, max_keep, false);
    uint32_t po = b.add_param(gb.graph().tensors[mask].name, x_sh, DType::F32, true);
    b.begin_map({n});
    store(b, po, select(eq(load(b, px), load_at(b, pm, index_c(b, 0))), 1.0f, 0.0f));
    b.end_map();
    gb.add_op(name + "_mk", std::move(ir), {x, max_keep}, {mask});
    TensorId cnt = gb.reduce(name + "_cnt", ReduceOp::Sum, mask, -1);
    TensorId w = gb.elem(name + "_w", ElemOp::Div, {mask, cnt});
    return gb.elem(name + "_dx", ElemOp::Mul, {w, dy_keep});
  }
  const AxisSplit sp = AxisSplit::from(x_sh, axis);
  const int32_t d = sp.dim, outer = sp.outer, inner = sp.inner;
  {
    KernelIR ir;
    ir.name = name + "_mk";
    IRBuilder b(ir);
    uint32_t px = add_typed_param(b, gb, x, false);
    uint32_t pm = add_typed_param(b, gb, max_keep, false);
    uint32_t po = b.add_param(gb.graph().tensors[mask].name, x_sh, DType::F32, true);
    b.begin_map({outer, d, inner});
    Expr o = idx(b, 0), i = idx(b, 2);
    Expr x_val = load(b, px, {d * inner, inner, 1});
    Expr m_val = load_at(b, pm, o * inner + i);
    store(b, po, select(eq(x_val, m_val), 1.0f, 0.0f), {d * inner, inner, 1});
    b.end_map();
    gb.add_op(name + "_mk", std::move(ir), {x, max_keep}, {mask});
  }
  Shape keep_sh = x_sh;
  keep_sh[axis] = 1;
  TensorId cnt = gb.reshape(name + "_cntk", gb.reduce(name + "_cnt", ReduceOp::Sum, mask, axis), keep_sh);
  TensorId w = gb.elem(name + "_w", ElemOp::Div, {mask, cnt});
  return gb.elem(name + "_dx", ElemOp::Mul, {w, dy_keep});
}

TensorId slice_tensor(GraphBuilder& gb, const std::string& name, TensorId x,
                      int32_t axis, int32_t start, int32_t length) {
  const Shape src_sh = gb.graph().tensors[x].shape;
  const DType dt = gb.graph().tensors[x].dtype;
  const AxisSplit sp = AxisSplit::from(src_sh, axis);
  const int32_t ax = sp.axis, outer = sp.outer, inner = sp.inner;
  if (outer == 1) return gb.slice(name, x, ax, start, length);

  Shape out_sh = src_sh;
  out_sh[ax] = length;
  const int32_t src_d = src_sh[ax];
  TensorId out = gb.add_temp(name + "_out", out_sh, dt);
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t px = add_typed_param(b, gb, x, false);
  uint32_t po = add_typed_param(b, gb, out, true);
  b.begin_map({outer, length, inner});
  Expr o = idx(b, 0), d = idx(b, 1), i = idx(b, 2);
  Expr src_off = (o * src_d + (d + start)) * inner + i;
  store(b, po, load_at(b, px, src_off), {length * inner, inner, 1});
  b.end_map();
  gb.add_op(name, std::move(ir), {x}, {out});
  return out;
}

TensorId slice_grad(GraphBuilder& gb, const std::string& name, TensorId dy, Shape src_shape,
                    int32_t axis, int32_t start) {
  const AxisSplit sp = AxisSplit::from(src_shape, axis);
  const int32_t ax = sp.axis, outer = sp.outer, inner = sp.inner;
  const DType dt = gb.graph().tensors[dy].dtype;
  const int32_t len_d = gb.graph().tensors[dy].shape[ax];
  const int32_t src_d = sp.dim;

  TensorId dx = zero_fill(gb, name + "_zero", src_shape, dt);
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t pdy = add_typed_param(b, gb, dy, false);
  uint32_t pdx = add_typed_param(b, gb, dx, true);
  b.begin_map({outer, len_d, inner});
  Expr o = idx(b, 0), d = idx(b, 1), i = idx(b, 2);
  Expr dst_off = (o * src_d + (d + start)) * inner + i;
  store_at(b, pdx, dst_off, load(b, pdy, {len_d * inner, inner, 1}));
  b.end_map();
  gb.add_op(name, std::move(ir), {dy}, {}, {dx});
  return dx;
}

TensorId concat(GraphBuilder& gb, const std::string& name, std::span<const TensorId> inputs,
                int32_t axis) {
  const Shape sh0 = gb.graph().tensors[inputs[0]].shape;
  const DType dt = gb.graph().tensors[inputs[0]].dtype;
  const int32_t ax = normalize_axis(axis, sh0.size());
  int32_t total_d = 0;
  for (TensorId t : inputs) total_d += gb.graph().tensors[t].shape[ax];
  Shape out_sh = sh0;
  out_sh[ax] = total_d;
  const AxisSplit sp = AxisSplit::from(out_sh, ax);
  const int32_t outer = sp.outer, inner = sp.inner;

  TensorId out = gb.add_temp(name + "_out", out_sh, dt);
  int32_t offset = 0;
  for (size_t k = 0; k < inputs.size(); ++k) {
    TensorId tk = inputs[k];
    const int32_t dk = gb.graph().tensors[tk].shape[ax];
    std::string kname = name + "_cp" + std::to_string(k);
    KernelIR ir;
    ir.name = kname;
    IRBuilder b(ir);
    uint32_t pi = add_typed_param(b, gb, tk, false);
    uint32_t po = add_typed_param(b, gb, out, true);
    b.begin_map({outer, dk, inner});
    Expr o = idx(b, 0), d = idx(b, 1), i = idx(b, 2);
    Expr dst_off = (o * total_d + (d + offset)) * inner + i;
    store_at(b, po, dst_off, load(b, pi, {dk * inner, inner, 1}));
    b.end_map();
    if (k == 0) gb.add_op(kname, std::move(ir), {tk}, {out});
    else gb.add_op(kname, std::move(ir), {tk}, {}, {out});
    offset += dk;
  }
  return out;
}

RopeTables rope_sincos_table(GraphBuilder& gb, const std::string& name, int32_t max_seq,
                             int32_t head_dim, float theta) {
  const int32_t half = head_dim / 2;
  TensorId packed = gb.add_temp(name + "_packed", Shape{2, max_seq, half}, DType::F32);
  {
    KernelIR ir;
    ir.name = name;
    IRBuilder b(ir);
    uint32_t po = b.add_param(gb.graph().tensors[packed].name, Shape{2, max_seq, half}, DType::F32, true);
    const float k_exp = -2.0f * std::log(theta) / static_cast<float>(head_dim);
    b.begin_map({max_seq, half});
    Expr t_i = idx(b, 0), j_i = idx(b, 1);
    Expr angle = to_f32(t_i) * exp(to_f32(j_i) * k_exp);
    Expr off0 = t_i * half + j_i;
    store_at(b, po, off0, cos(angle));
    store_at(b, po, off0 + (max_seq * half), sin(angle));
    b.end_map();
    gb.add_op(name, std::move(ir), {}, {packed});
  }
  TensorId cos_v = gb.reshape(name + "_cos", gb.slice(name + "_cos_sl", packed, 0, 0, 1),
                              Shape{max_seq, half});
  TensorId sin_v = gb.reshape(name + "_sin", gb.slice(name + "_sin_sl", packed, 0, 1, 1),
                              Shape{max_seq, half});
  return {cos_v, sin_v};
}

TensorId rope(GraphBuilder& gb, const std::string& name, TensorId x, TensorId cos_table,
              TensorId sin_table, int32_t pos_offset_uid, int32_t t_sym_uid, bool inverse) {
  const Shape x_sh = gb.graph().tensors[x].shape;
  const DType x_dt = gb.graph().tensors[x].dtype;
  const int32_t B = x_sh[0], H = x_sh[1], T_max = x_sh[2], hd = x_sh[3];
  const int32_t half = hd / 2;
  ShapeSpec out_spec = {DimSpec{B}, DimSpec{H}, DimSpec{T_max, t_sym_uid}, DimSpec{hd}};
  TensorId out = gb.add_temp(name + "_out", out_spec, x_dt);

  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t px = add_typed_param(b, gb, x, false);
  uint32_t pcos = b.add_param(gb.graph().tensors[cos_table].name, gb.graph().tensors[cos_table].shape,
                              DType::F32, false);
  uint32_t psin = b.add_param(gb.graph().tensors[sin_table].name, gb.graph().tensors[sin_table].shape,
                              DType::F32, false);
  uint32_t po = add_typed_param(b, gb, out, true);

  std::vector<int32_t> uni_ids;
  ShapeSpec grid = {DimSpec{B}, DimSpec{H}, DimSpec{T_max}, DimSpec{half}};
  if (t_sym_uid >= 0) {
    grid[2].sym_id = b.add_scalar("t_cur");
    uni_ids.push_back(t_sym_uid);
  }
  int32_t local_pos = -1;
  if (pos_offset_uid >= 0) {
    local_pos = b.add_scalar("pos_offset");
    uni_ids.push_back(pos_offset_uid);
  }

  b.begin_map(grid);
  Expr ib = idx(b, 0), ih = idx(b, 1), it = idx(b, 2), ij = idx(b, 3);
  Expr pos = (local_pos >= 0) ? (it + scalar_i32(b, local_pos)) : it;
  Expr cs_off = pos * half + ij;
  Expr c = load_at(b, pcos, cs_off), s = load_at(b, psin, cs_off);
  Expr off0 = ((ib * H + ih) * T_max + it) * hd + ij;
  Expr off1 = off0 + half;
  Expr x0 = load_at(b, px, off0), x1 = load_at(b, px, off1);
  Expr y0 = inverse ? (x0 * c + x1 * s) : (x0 * c - x1 * s);
  Expr y1 = inverse ? (x1 * c - x0 * s) : (x0 * s + x1 * c);
  store_at(b, po, off0, y0);
  store_at(b, po, off1, y1);
  b.end_map();

  gb.add_op(name, std::move(ir), {x, cos_table, sin_table}, {out}, {}, std::move(uni_ids));
  return out;
}

}  // namespace tileir::nn
