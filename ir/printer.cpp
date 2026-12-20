module tileir.ir.printer;

import std;

namespace tileir {

namespace {

std::string fmt_shape(const Shape& s) {
  std::string out = "[";
  for (size_t i = 0; i < s.size(); ++i) {
    if (i > 0) out += "x";
    out += std::to_string(s[i]);
  }
  out += "]";
  return out;
}

std::string fmt_strides(const Strides& st) {
  std::string out = "[";
  for (size_t i = 0; i < st.size(); ++i) {
    if (i > 0) out += ",";
    out += std::to_string(st[i]);
  }
  out += "]";
  return out;
}

std::string fmt_type(const TileType& ty) {
  std::string out(dtype_name(ty.dtype));
  if (ty.shape.size() > 1 || (ty.shape.size() == 1 && ty.shape[0] > 1)) {
    out += fmt_shape(ty.shape);
  }
  return out;
}

std::string_view scope_str(Scope sc) {
  switch (sc) {
    case Scope::Logical: return "logical";
    case Scope::Device: return "device";
    case Scope::Block: return "block";
    case Scope::Warp: return "warp";
    case Scope::Lane: return "lane";
  }
  return "logical";
}

std::string_view elem_str(ElemOp op) {
  switch (op) {
    case ElemOp::Add: return "add"; case ElemOp::Sub: return "sub";
    case ElemOp::Mul: return "mul"; case ElemOp::Div: return "div";
    case ElemOp::Max: return "max"; case ElemOp::Min: return "min";
    case ElemOp::Neg: return "neg"; case ElemOp::Abs: return "abs";
    case ElemOp::Sqrt: return "sqrt"; case ElemOp::Floor: return "floor";
    case ElemOp::CmpGt: return "cmp_gt"; case ElemOp::CmpLt: return "cmp_lt";
    case ElemOp::CmpEq: return "cmp_eq"; case ElemOp::Select: return "select";
    case ElemOp::Fma: return "fma"; case ElemOp::Fms: return "fms"; case ElemOp::Fnma: return "fnma";
    case ElemOp::Rsqrt: return "rsqrt"; case ElemOp::Exp: return "exp"; case ElemOp::Exp2: return "exp2";
    case ElemOp::Log: return "log"; case ElemOp::Log2: return "log2";
    case ElemOp::Sin: return "sin"; case ElemOp::Cos: return "cos";
    case ElemOp::Tanh: return "tanh"; case ElemOp::Erf: return "erf";
  }
  return "add";
}

std::string_view int_str(IntOp op) {
  switch (op) {
    case IntOp::Add: return "add"; case IntOp::Sub: return "sub";
    case IntOp::Mul: return "mul"; case IntOp::Div: return "div";
    case IntOp::Mod: return "mod"; case IntOp::Shl: return "shl";
    case IntOp::Shr: return "shr"; case IntOp::And: return "and";
    case IntOp::Or: return "or"; case IntOp::Xor: return "xor";
    case IntOp::Min: return "min"; case IntOp::Max: return "max";
    case IntOp::CmpLt: return "cmp_lt"; case IntOp::CmpLe: return "cmp_le";
    case IntOp::CmpGt: return "cmp_gt"; case IntOp::CmpGe: return "cmp_ge";
    case IntOp::CmpEq: return "cmp_eq"; case IntOp::Select: return "select";
  }
  return "add";
}

std::string_view cast_str(CastOp op) {
  switch (op) {
    case CastOp::FpToSi: return "fptosi";
    case CastOp::FpToSiRound: return "fptosi_round";
    case CastOp::SiToFp: return "sitofp";
    case CastOp::BitCast: return "bitcast";
  }
  return "f32_to_i32";
}

void dump_region(const KernelIR& ir, RegionId rid, int indent, std::string& out) {
  const std::string pad(static_cast<size_t>(indent) * 2, ' ');
  for (OpId oid : ir.regions[rid].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    std::visit([&](const auto& p) {
      using T = std::decay_t<decltype(p)>;
      if constexpr (std::is_same_v<T, MapOp>) {
        out += std::format("{}map<{}> [", pad, scope_str(p.scope));
        for (size_t i = 0; i < p.grid.size(); ++i) {
          if (i > 0) out += ", ";
          if (p.grid[i].is_symbolic()) {
            out += std::format("@{}<={}", ir.scalar_names[p.grid[i].sym_id], p.grid[i].max_val);
          } else {
            out += std::to_string(p.grid[i].max_val);
          }
        }
        out += "] {\n";
        dump_region(ir, p.body, indent + 1, out);
        out += std::format("{}}}\n", pad);
      } else if constexpr (std::is_same_v<T, ForOp>) {
        out += pad;
        if (!p.outputs.empty()) {
          out += "(";
          for (size_t i = 0; i < p.outputs.size(); ++i) {
            if (i > 0) out += ", ";
            out += std::format("%v{}: {}", p.outputs[i], fmt_type(ir.values[p.outputs[i]].type));
          }
          out += ") = ";
        }
        if (p.ub_val != kInvalidVal) {
          out += std::format("for [{}..%v{} step {}]", p.lb, p.ub_val, p.step);
        } else {
          out += std::format("for [{}..{} step {}]", p.lb, p.ub, p.step);
        }
        if (!p.iter_args.empty()) {
          out += " iter(";
          for (size_t i = 0; i < p.iter_args.size(); ++i) {
            if (i > 0) out += ", ";
            out += std::format("%v{}: {} = %v{}", p.iter_args[i],
                               fmt_type(ir.values[p.iter_args[i]].type), p.init_args[i]);
          }
          out += ")";
        }
        out += " {\n";
        dump_region(ir, p.body, indent + 1, out);
        out += std::format("{}}}\n", pad);
      } else if constexpr (std::is_same_v<T, YieldOp>) {
        out += pad + "yield";
        for (size_t i = 0; i < p.values.size(); ++i) {
          out += (i == 0 ? " " : ", ");
          out += std::format("%v{}", p.values[i]);
        }
        out += "\n";
      } else if constexpr (std::is_same_v<T, AllocOp>) {
        const auto& bp = ir.params[p.param_idx];
        out += std::format("{}alloc %{} : {}{}\n", pad, bp.name,
                           dtype_name(bp.dtype), fmt_shape(bp.shape));
      } else if constexpr (std::is_same_v<T, BarrierOp>) {
        out += std::format("{}barrier.{}\n", pad, scope_str(p.scope));
      } else if constexpr (std::is_same_v<T, IndexOp>) {
        if (p.scale != 1) {
          out += std::format("{}%v{}: {} = index dim={} * {}\n", pad, p.output,
                             fmt_type(ir.values[p.output].type), p.dim_idx, p.scale);
        } else {
          out += std::format("{}%v{}: {} = index dim={}\n", pad, p.output,
                             fmt_type(ir.values[p.output].type), p.dim_idx);
        }
      } else if constexpr (std::is_same_v<T, LoadOp>) {
        out += std::format("{}%v{}: {} = load %{}", pad, p.output,
                           fmt_type(ir.values[p.output].type), ir.params[p.param_idx].name);
        if (p.coord_addr) {
          if (p.offset_val != kInvalidVal) out += std::format("[%v{} + %v{}, %v{}]", p.offset_val, p.coord_r, p.coord_c);
          else out += std::format("[%v{}, %v{}]", p.coord_r, p.coord_c);
        } else if (p.offset_val != kInvalidVal) {
          out += std::format("[%v{}]", p.offset_val);
        }
        if (!p.tile_shape.empty()) out += std::format(" tile={}", fmt_shape(p.tile_shape));
        if (!p.strides.empty()) out += std::format(" strides={}", fmt_strides(p.strides));
        if (p.static_bound_r > 0 && p.static_bound_c > 0) {
          if (p.coord_addr) out += std::format(" bounds=(<{}, <{})", p.static_bound_r, p.static_bound_c);
          else out += std::format(" bounds=(%v{}<{}, %v{}<{})", p.coord_r, p.static_bound_r, p.coord_c, p.static_bound_c);
        } else if (p.bound_r != kInvalidVal) {
          out += std::format(" bounds=(%v{}<%v{}, %v{}<%v{})",
                             p.coord_r, p.bound_r, p.coord_c, p.bound_c);
        }
        if (p.mask_val != kInvalidVal) out += std::format(" mask=%v{}", p.mask_val);
        if (p.pad_val != kInvalidVal) out += std::format(" pad=%v{}", p.pad_val);
        out += "\n";
      } else if constexpr (std::is_same_v<T, StoreOp>) {
        out += std::format("{}store %{}", pad, ir.params[p.param_idx].name);
        if (p.coord_addr) {
          if (p.offset_val != kInvalidVal) out += std::format("[%v{} + %v{}, %v{}]", p.offset_val, p.coord_r, p.coord_c);
          else out += std::format("[%v{}, %v{}]", p.coord_r, p.coord_c);
        } else if (p.offset_val != kInvalidVal) {
          out += std::format("[%v{}]", p.offset_val);
        }
        if (!p.tile_shape.empty()) out += std::format(" tile={}", fmt_shape(p.tile_shape));
        if (!p.strides.empty()) out += std::format(" strides={}", fmt_strides(p.strides));
        out += std::format(" <- %v{}", p.value);
        if (p.static_bound_r > 0 && p.static_bound_c > 0) {
          if (p.coord_addr) out += std::format(" bounds=(<{}, <{})", p.static_bound_r, p.static_bound_c);
          else out += std::format(" bounds=(%v{}<{}, %v{}<{})", p.coord_r, p.static_bound_r, p.coord_c, p.static_bound_c);
        } else if (p.bound_r != kInvalidVal) {
          out += std::format(" bounds=(%v{}<%v{}, %v{}<%v{})",
                             p.coord_r, p.bound_r, p.coord_c, p.bound_c);
        }
        if (p.mask_val != kInvalidVal) out += std::format(" mask=%v{}", p.mask_val);
        out += "\n";
      } else if constexpr (std::is_same_v<T, AtomicRmwOp>) {
        std::string_view kw = "atomic_add";
        if (p.op == AtomicOp::Max) kw = "atomic_max";
        else if (p.op == AtomicOp::Min) kw = "atomic_min";
        else if (p.op == AtomicOp::Exch) kw = "atomic_exch";
        out += std::format("{}{} %{}[%v{}] += %v{}", pad, kw,
                           ir.params[p.param_idx].name, p.offset_val, p.value);
        if (p.mask_val != kInvalidVal) out += std::format(" mask=%v{}", p.mask_val);
        out += "\n";
      } else if constexpr (std::is_same_v<T, ConstF32Op>) {
        if (p.scalar_idx >= 0) {
          out += std::format("{}%v{}: {} = scalar @{}\n", pad, p.output,
                             fmt_type(ir.values[p.output].type), ir.scalar_names[p.scalar_idx]);
        } else {
          out += std::format("{}%v{}: {} = const {:g}\n", pad, p.output,
                             fmt_type(ir.values[p.output].type), p.value);
        }
      } else if constexpr (std::is_same_v<T, ConstI32Op>) {
        if (p.scalar_idx >= 0) {
          out += std::format("{}%v{}: {} = scalar @{}\n", pad, p.output,
                             fmt_type(ir.values[p.output].type), ir.scalar_names[p.scalar_idx]);
        } else if (p.step_r != 0 || p.step_c != 0) {
          out += std::format("{}%v{}: {} = const {} step=[{}, {}]\n", pad, p.output,
                             fmt_type(ir.values[p.output].type), p.value, p.step_r, p.step_c);
        } else {
          out += std::format("{}%v{}: {} = const {}\n", pad, p.output,
                             fmt_type(ir.values[p.output].type), p.value);
        }
      } else if constexpr (std::is_same_v<T, ElemOpNode>) {
        out += std::format("{}%v{}: {} = elem.{}", pad, p.output,
                           fmt_type(ir.values[p.output].type), elem_str(p.op));
        for (ValId v : p.inputs) out += std::format(" %v{}", v);
        out += "\n";
      } else if constexpr (std::is_same_v<T, IntElemOpNode>) {
        const char* prefix = (ir.values[p.output].type.dtype == DType::Index) ? "index" : "int";
        out += std::format("{}%v{}: {} = {}.{}", pad, p.output,
                           fmt_type(ir.values[p.output].type), prefix, int_str(p.op));
        for (ValId v : p.inputs) out += std::format(" %v{}", v);
        out += "\n";
      } else if constexpr (std::is_same_v<T, CastOpNode>) {
        out += std::format("{}%v{}: {} = cast.{} %v{}\n", pad, p.output,
                           fmt_type(ir.values[p.output].type), cast_str(p.op), p.input);
      } else if constexpr (std::is_same_v<T, ReduceOpNode>) {
        out += std::format("{}%v{}: {} = reduce.{} %v{} axis={}\n", pad, p.output,
                           fmt_type(ir.values[p.output].type),
                           (p.op == ReduceOp::Sum ? "sum" : "max"), p.input, p.axis);
      } else if constexpr (std::is_same_v<T, DotOpNode>) {
        out += std::format("{}%v{}: {} = dot %v{}{} @ %v{}{}", pad, p.output,
                           fmt_type(ir.values[p.output].type),
                           p.lhs, (p.trans_a ? "^T" : ""),
                           p.rhs, (p.trans_b ? "^T" : ""));
        if (p.acc != kInvalidVal) out += std::format(" + %v{}", p.acc);
        out += "\n";
      }
    }, op.payload);
  }
}

}  // namespace

std::string dump_ir(const KernelIR& ir) {
  std::string out = std::format("kernel @{}(", ir.name);
  bool first = true;
  for (const auto& bp : ir.params) {
    if (bp.space != MemSpace::Global) continue;
    if (!first) out += ", ";
    first = false;
    if (bp.is_write) out += "mut ";
    out += std::format("%{}: {}{}", bp.name, dtype_name(bp.dtype), fmt_shape(bp.shape));
    if (bp.storage_dtype != bp.dtype) {
      out += std::format(" as {}", dtype_name(bp.storage_dtype));
    }
  }
  out += ")";
  if (!ir.scalar_names.empty()) {
    out += " scalars=[";
    for (size_t i = 0; i < ir.scalar_names.size(); ++i) {
      if (i > 0) out += ", ";
      out += ir.scalar_names[i];
    }
    out += "]";
  }
  out += " {\n";
  dump_region(ir, ir.root_region, 1, out);
  out += "}\n";
  return out;
}

}  // namespace tileir
