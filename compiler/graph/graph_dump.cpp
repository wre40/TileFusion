module tilefusion.graph;
import std;

namespace tilefusion {

std::string Graph::dump() const {
  std::ostringstream out;
  auto ids = [&](std::span<const ValueId> values) {
    const char* sep = "";
    for (auto id : values) {
      out << sep << "%" << id.index();
      sep = ", ";
    }
  };
  for (std::size_t i = 0; i < values_.size(); ++i) {
    const auto& [type, def] = values_[i];
    if (std::holds_alternative<AdditionalResult>(def)) continue;
    out << "%" << i;
    if (const auto* node = std::get_if<Node>(&def)) {
      const auto count = op_table[std::to_underlying(node->op)].outputs;
      for (std::size_t j = 1; j < count; ++j) out << ", %" << i + j;
    }
    out << " = ";
    if (const auto* input = std::get_if<Input>(&def)) {
      out << "input " << input->name;
    } else {
      const auto& node = std::get<Node>(def);
      out << op_table[std::to_underlying(node.op)].name << "(";
      ids(node.operands);
      out << ")";
      if (auto* p = std::get_if<AdamWParams>(&node.params))
        out << std::format(" [lr={}, beta1={}, beta2={}, eps={}, weight_decay={}, step={}]",
                           p->lr, p->beta1, p->beta2, p->eps, p->weight_decay, p->step);
      if (auto* p = std::get_if<AdamWOptions>(&node.params))
        out << std::format(" [beta1={}, beta2={}, eps={}, weight_decay={}]",
                           p->beta1, p->beta2, p->eps, p->weight_decay);
      if (auto* p = std::get_if<NormParams>(&node.params)) out << std::format(" [eps={}]", p->eps);
      if (auto* p = std::get_if<AttentionParams>(&node.params))
        out << std::format(" [scale={}]", p->scale);
      if (auto* p = std::get_if<Conv2dParams>(&node.params))
        out << (p->out_h > 0
                    ? std::format(" [s={}, p={}, g={}, out={}x{}]",
                                  p->stride, p->padding, p->groups, p->out_h, p->out_w)
                    : std::format(" [s={}, p={}, g={}]", p->stride, p->padding, p->groups));
      if (auto* p = std::get_if<PermuteParams>(&node.params)) {
        out << " [order=(";
        for (std::uint8_t k = 0; k < p->rank; ++k) {
          if (k) out << ",";
          out << int(p->order[k]);
        }
        out << ")]";
      }
      if (auto* p = std::get_if<ReshapeParams>(&node.params))
        out << " [target=" << p->target.format() << "]";
      if (auto* p = std::get_if<Pool2dParams>(&node.params))
        out << (p->out_h > 0
                    ? std::format(" [k={}x{}, s={}, p={}, out={}x{}]",
                                  p->kh, p->kw, p->stride, p->padding, p->out_h, p->out_w)
                    : std::format(" [k={}x{}, s={}, p={}]", p->kh, p->kw, p->stride, p->padding));
      if (auto* p = std::get_if<ReduceParams>(&node.params))
        out << std::format(" [axis={}, keepdim={}]", int(p->axis), p->keepdim);
      if (auto* p = std::get_if<ScatterParams>(&node.params))
        out << std::format(" [size={}]", p->size);
    }
    out << " : " << dtype_name(type.dtype) << "[";
    for (std::size_t j = 0; j < type.shape.size(); ++j) {
      if (j) out << ", ";
      out << type.shape[j].format();
    }
    out << "]\n";
  }
  out << "return ";
  ids(outputs_);
  return out.str();
}

}  // namespace tilefusion
