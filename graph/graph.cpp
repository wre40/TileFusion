module tileir.graph.core;

import std;
import tileir.ops.kernels;

namespace tileir {

namespace {

ShapeSpec broadcast_shape_spec(const ShapeSpec& a, const ShapeSpec& b) {
  size_t ra = a.size(), rb = b.size();
  size_t r = std::max(ra, rb);
  ShapeSpec out;
  out.len = r;
  for (size_t i = 0; i < r; ++i) {
    DimSpec da = (i + ra >= r) ? a[i + ra - r] : static_dim(1);
    DimSpec db = (i + rb >= r) ? b[i + rb - r] : static_dim(1);
    if (da.max_val > db.max_val) out[i] = da;
    else if (db.max_val > da.max_val) out[i] = db;
    else out[i] = da.is_symbolic() ? da : db;
  }
  return out;
}

ops::TensorMeta to_meta(const TensorDesc& td) {
  return ops::TensorMeta{td.name, td.shape, td.shape_spec, td.dtype};
}

}  // namespace

int32_t GraphBuilder::add_uniform(const std::string& name) {
  int32_t id = static_cast<int32_t>(g_.uniform_names.size());
  g_.uniform_names.push_back(name);
  return id;
}

int32_t GraphBuilder::find_or_add_uniform(const std::string& name) {
  for (size_t i = 0; i < g_.uniform_names.size(); ++i) {
    if (g_.uniform_names[i] == name) return static_cast<int32_t>(i);
  }
  return add_uniform(name);
}

TensorId GraphBuilder::add_input(const std::string& name, Shape shape, DType dt) {
  return add_input(name, shape_to_spec(shape), dt);
}

TensorId GraphBuilder::add_input(const std::string& name, ShapeSpec spec, DType dt) {
  TensorId id = static_cast<TensorId>(g_.tensors.size());
  g_.tensors.push_back(TensorDesc{id, name, TensorKind::Input, spec_max_shape(spec), spec,
                                  dt, {}, kInvalidTensor, 0, {}});
  return id;
}

TensorId GraphBuilder::add_output(const std::string& name, Shape shape, DType dt) {
  return add_output(name, shape_to_spec(shape), dt);
}

TensorId GraphBuilder::add_output(const std::string& name, ShapeSpec spec, DType dt) {
  TensorId id = static_cast<TensorId>(g_.tensors.size());
  g_.tensors.push_back(TensorDesc{id, name, TensorKind::Output, spec_max_shape(spec), spec,
                                  dt, {}, kInvalidTensor, 0, {}});
  return id;
}

TensorId GraphBuilder::add_state(const std::string& name, Shape shape, DType dt,
                                 std::vector<TransformStep> transforms) {
  TensorId id = static_cast<TensorId>(g_.tensors.size());
  g_.tensors.push_back(TensorDesc{id, name, TensorKind::State, shape, shape_to_spec(shape),
                                  dt, std::move(transforms), kInvalidTensor, 0, {}});
  return id;
}

TensorId GraphBuilder::add_temp(const std::string& name, Shape shape, DType dt) {
  return add_temp(name, shape_to_spec(shape), dt);
}

TensorId GraphBuilder::add_temp(const std::string& name, ShapeSpec spec, DType dt) {
  TensorId id = static_cast<TensorId>(g_.tensors.size());
  g_.tensors.push_back(TensorDesc{id, name, TensorKind::Temp, spec_max_shape(spec), spec,
                                  dt, {}, kInvalidTensor, 0, {}});
  return id;
}

TensorId GraphBuilder::reshape(const std::string& name, TensorId src, Shape new_shape) {
  return reshape(name, src, shape_to_spec(new_shape));
}

TensorId GraphBuilder::reshape(const std::string& name, TensorId src, ShapeSpec new_spec) {
  const auto& ts = g_.tensors[src];
  TensorId id = static_cast<TensorId>(g_.tensors.size());
  g_.tensors.push_back(TensorDesc{id, name, ts.kind, spec_max_shape(new_spec), new_spec,
                                  ts.dtype, {}, src, 0, {}});
  return id;
}

TensorId GraphBuilder::slice(const std::string& name, TensorId src, int32_t dim,
                             int32_t start, int32_t len, int32_t len_sym_id) {
  const auto& ts = g_.tensors[src];
  uint64_t stride_elems = 1;
  for (size_t i = static_cast<size_t>(dim) + 1; i < ts.shape.size(); ++i) {
    stride_elems *= static_cast<uint64_t>(ts.shape[i]);
  }
  uint64_t byte_off = static_cast<uint64_t>(start) * stride_elems * dtype_bytes(ts.dtype);

  ShapeSpec new_spec = ts.shape_spec;
  new_spec[static_cast<size_t>(dim)] = DimSpec{len, len_sym_id};
  TensorId id = static_cast<TensorId>(g_.tensors.size());
  g_.tensors.push_back(TensorDesc{id, name, ts.kind, spec_max_shape(new_spec), new_spec,
                                  ts.dtype, {}, src, byte_off, {}});
  return id;
}

NodeId GraphBuilder::add_op(const std::string& name, KernelIR ir,
                            std::vector<TensorId> inputs,
                            std::vector<TensorId> outputs,
                            std::vector<TensorId> mutates,
                            std::vector<int32_t> uniform_ids) {
  NodeId nid = static_cast<NodeId>(g_.nodes.size());
  g_.nodes.push_back(GraphNode{nid, name, std::move(inputs), std::move(outputs),
                               std::move(mutates), std::move(uniform_ids), std::move(ir)});
  return nid;
}

TensorId GraphBuilder::matmul(const std::string& name, TensorId a, TensorId b,
                              bool trans_a, bool trans_b,
                              std::optional<DType> out_dtype) {
  const Shape sa = g_.tensors[a].shape;
  const Shape sb = g_.tensors[b].shape;
  const DType dt = out_dtype.value_or(
      g_.tensors[a].dtype == g_.tensors[b].dtype ? g_.tensors[a].dtype : DType::F32);
  const size_t ra = sa.size(), rb = sb.size();
  const int32_t M = trans_a ? sa[ra - 1] : sa[ra - 2];
  const int32_t N = trans_b ? sb[rb - 2] : sb[rb - 1];

  Shape out_sh;
  if (ra >= rb) {
    for (size_t i = 0; i + 2 < ra; ++i) out_sh.push_back(sa[i]);
  } else {
    for (size_t i = 0; i + 2 < rb; ++i) out_sh.push_back(sb[i]);
  }
  out_sh.push_back(M);
  out_sh.push_back(N);

  TensorId out = add_temp(name + "_out", out_sh, dt);
  auto built = ops::make_matmul_kernel(name, to_meta(g_.tensors[a]), to_meta(g_.tensors[b]),
                                       to_meta(g_.tensors[out]), trans_a, trans_b);
  add_op(name, std::move(built.ir), {a, b}, {out}, {}, std::move(built.uniform_ids));
  return out;
}

TensorId GraphBuilder::elem(const std::string& name, ElemOp op, std::vector<TensorId> inputs,
                            std::optional<DType> out_dtype) {
  ShapeSpec out_spec = g_.tensors[inputs[0]].shape_spec;
  DType dt = out_dtype.value_or(g_.tensors[inputs[0]].dtype);
  for (size_t i = 1; i < inputs.size(); ++i) {
    out_spec = broadcast_shape_spec(out_spec, g_.tensors[inputs[i]].shape_spec);
  }
  TensorId out = add_temp(name + "_out", out_spec, dt);

  std::vector<ops::TensorMeta> in_metas;
  in_metas.reserve(inputs.size());
  for (TensorId tid : inputs) in_metas.push_back(to_meta(g_.tensors[tid]));
  auto built = ops::make_elem_kernel(name, op, in_metas, to_meta(g_.tensors[out]), g_.uniform_names);
  add_op(name, std::move(built.ir), std::move(inputs), {out}, {}, std::move(built.uniform_ids));
  return out;
}

TensorId GraphBuilder::reduce(const std::string& name, ReduceOp op, TensorId in,
                              int32_t axis, TensorId explicit_out,
                              std::optional<DType> out_dtype) {
  TensorId out = explicit_out;
  if (out == kInvalidTensor) {
    const auto& tin = g_.tensors[in];
    Shape osh;
    if (axis < 0) {
      osh = Shape{1};
    } else {
      for (size_t i = 0; i < tin.shape.size(); ++i) {
        if (static_cast<int32_t>(i) != axis) osh.push_back(tin.shape[i]);
      }
      if (osh.empty()) osh = Shape{1};
    }
    out = add_temp(name + "_out", osh, out_dtype.value_or(DType::F32));
  }
  auto built = ops::make_reduce_kernel(name, op, to_meta(g_.tensors[in]),
                                       to_meta(g_.tensors[out]), axis);
  add_op(name, std::move(built.ir), {in}, {out}, {}, std::move(built.uniform_ids));
  return out;
}

TensorId GraphBuilder::cast(const std::string& name, TensorId in, DType target_dtype,
                            TensorId explicit_out) {
  TensorId out = (explicit_out != kInvalidTensor)
                     ? explicit_out
                     : add_temp(name + "_out", g_.tensors[in].shape_spec, target_dtype);
  auto built = ops::make_cast_kernel(name, to_meta(g_.tensors[in]),
                                     to_meta(g_.tensors[out]), g_.uniform_names);
  if (explicit_out != kInvalidTensor && g_.tensors[explicit_out].kind == TensorKind::State) {
    add_op(name, std::move(built.ir), {in}, {}, {explicit_out}, std::move(built.uniform_ids));
  } else {
    add_op(name, std::move(built.ir), {in}, {out}, {}, std::move(built.uniform_ids));
  }
  return out;
}

TensorId GraphBuilder::transpose(const std::string& name, TensorId in, Strides perm) {
  ShapeSpec ospec;
  for (size_t i = 0; i < perm.size(); ++i) {
    ospec.push_back(g_.tensors[in].shape_spec[perm[i]]);
  }
  TensorId out = add_temp(name + "_out", ospec, g_.tensors[in].dtype);
  auto built = ops::make_transpose_kernel(name, to_meta(g_.tensors[in]),
                                          to_meta(g_.tensors[out]), perm, g_.uniform_names);
  add_op(name, std::move(built.ir), {in}, {out}, {}, std::move(built.uniform_ids));
  return out;
}

}  // namespace tileir
