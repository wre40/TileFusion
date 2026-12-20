module tileir.autograd;

import std;

namespace tileir::autograd {

std::string Tape::auto_name(std::string_view prefix) {
  return std::string(prefix) + "_" + std::to_string(next_id_++);
}

DType Tape::low_prec_dtype(DType fallback) const noexcept {
  return amp_dtype_.value_or(fallback);
}

TensorId Tape::cast_tensor(TensorId t, DType target_dtype) {
  if (gb_.graph().tensors[t].dtype == target_dtype) return t;
  return gb_.cast(auto_name("cast"), t, target_dtype);
}

VarId Tape::make_var(TensorId tensor, bool requires_grad) {
  VarId id = static_cast<VarId>(vars_.size());
  vars_.push_back(VarInfo{tensor, kInvalidTensor, requires_grad});
  return id;
}

void Tape::record(std::vector<VarId> outputs, std::vector<VarId> inputs, BwdFn bwd) {
  bool any_req = false;
  for (VarId v : inputs) {
    if (v != kInvalidVar && vars_[v].requires_grad) {
      any_req = true;
      break;
    }
  }
  if (!any_req) return;
  for (VarId o : outputs) {
    if (o != kInvalidVar) vars_[o].requires_grad = true;
  }
  nodes_.push_back(TapeNode{std::move(outputs), std::move(inputs), std::move(bwd)});
}

void Tape::backward(VarId root, TensorId root_grad) {
  std::vector<TensorId> grads(vars_.size(), kInvalidTensor);
  if (root_grad != kInvalidTensor) {
    grads[root] = root_grad;
  } else {
    const auto& rt = gb_.graph().tensors[vars_[root].tensor];
    const int32_t n = static_cast<int32_t>(std::max<uint64_t>(1, shape_numel(rt.shape)));
    KernelIR kir;
    kir.name = auto_name("grad_ones");
    IRBuilder kb(kir);
    uint32_t po = kb.add_param("out", rt.shape, DType::F32, true, rt.dtype, true);
    kb.begin_map(Shape{n});
    kb.emit_store(po, kb.emit_const_f32(1.0f));
    kb.end_map();
    TensorId out = gb_.add_temp(kir.name + "_out", rt.shape, rt.dtype);
    gb_.add_op(kir.name, std::move(kir), {}, {out});
    grads[root] = out;
  }

  for (auto it = nodes_.rbegin(); it != nodes_.rend(); ++it) {
    const TapeNode& node = *it;
    std::vector<TensorId> out_grads;
    out_grads.reserve(node.outputs.size());
    bool any_grad = false;
    for (VarId ov : node.outputs) {
      TensorId g = (ov != kInvalidVar) ? grads[ov] : kInvalidTensor;
      if (g != kInvalidTensor) any_grad = true;
      out_grads.push_back(g);
    }
    if (!any_grad) continue;

    std::vector<TensorId> in_grads = node.backward(out_grads);
    for (size_t i = 0; i < node.inputs.size() && i < in_grads.size(); ++i) {
      VarId iv = node.inputs[i];
      TensorId ig = in_grads[i];
      if (iv == kInvalidVar || ig == kInvalidTensor || !vars_[iv].requires_grad) continue;
      if (grads[iv] == kInvalidTensor) {
        grads[iv] = ig;
      } else {
        TensorId existing = grads[iv];
        DType dst_dt = gb_.graph().tensors[existing].dtype;
        TensorId ig_cast = cast_tensor(ig, dst_dt);
        grads[iv] = gb_.elem(auto_name("grad_acc"), ElemOp::Add, {existing, ig_cast});
      }
    }
  }

  for (size_t i = 0; i < vars_.size(); ++i) {
    if (grads[i] != kInvalidTensor) vars_[i].grad = grads[i];
  }
}

TensorId Tape::reduce_broadcast_grad(TensorId dy, const Shape& target_shape) {
  TensorId cur = dy;
  while (gb_.graph().tensors[cur].shape.size() > target_shape.size()) {
    cur = gb_.reduce(auto_name("bcast_red"), ReduceOp::Sum, cur, 0);
  }
  for (size_t ax = 0; ax < target_shape.size(); ++ax) {
    const Shape cur_sh = gb_.graph().tensors[cur].shape;
    if (target_shape[ax] == 1 && cur_sh[ax] != 1) {
      cur = gb_.reduce(auto_name("bcast_red"), ReduceOp::Sum, cur, static_cast<int32_t>(ax));
      Shape kept = cur_sh;
      kept[ax] = 1;
      cur = gb_.reshape(auto_name("bcast_keep"), cur, kept);
    }
  }
  return cur;
}

}  // namespace tileir::autograd
