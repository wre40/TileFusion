module tileir.ir.verifier;

import std;

namespace tileir {

namespace {

bool is_valid_shape(const Shape& s) {
  if (s.empty()) return false;
  for (int32_t d : s) {
    if (d <= 0) return false;
  }
  return true;
}

bool shapes_broadcastable(const Shape& a, const Shape& b) {
  if (a == b) return true;
  if (shape_numel(a) == 1 || shape_numel(b) == 1) return true;
  if (a.size() == 2 && b.size() == 2) {
    bool ok0 = (a[0] == b[0] || a[0] == 1 || b[0] == 1);
    bool ok1 = (a[1] == b[1] || a[1] == 1 || b[1] == 1);
    return ok0 && ok1;
  }
  return false;
}

Result<void> check_region(const KernelIR& ir, RegionId rid,
                          int32_t loop_depth,
                          std::vector<uint8_t>& defined,
                          const ForOp* enclosing_for) {
  if (rid >= ir.regions.size()) {
    return make_error(ErrorCode::VerifyFailed, "Invalid region id");
  }
  const Region& reg = ir.regions[rid];
  auto check_use = [&](ValId v, OpId oid, std::string_view role) -> Result<void> {
    if (v >= ir.values.size() || !defined[v]) {
      return make_error(ErrorCode::VerifyFailed,
                        std::format("Undefined SSA value %v{} used as {}", v, role),
                        static_cast<int32_t>(oid));
    }
    return {};
  };

  bool saw_yield = false;
  for (OpId oid : reg.ops) {
    if (oid >= ir.ops.size()) {
      return make_error(ErrorCode::VerifyFailed, "Invalid OpId in region");
    }
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    const int32_t iop = static_cast<int32_t>(oid);

    Result<void> r = std::visit([&](const auto& p) -> Result<void> {
      using T = std::decay_t<decltype(p)>;
      if constexpr (std::is_same_v<T, MapOp>) {
        if (p.grid.empty()) {
          return make_error(ErrorCode::VerifyFailed, "Map grid must be non-empty", iop);
        }
        for (const DimSpec& d : p.grid) {
          if (d.max_val <= 0) {
            return make_error(ErrorCode::VerifyFailed,
                              "Map dimension max_val must be > 0", iop);
          }
          if (d.sym_id >= static_cast<int32_t>(ir.scalar_names.size())) {
            return make_error(ErrorCode::VerifyFailed, "Map sym_id out of range", iop);
          }
        }
        auto sub_def = defined;
        return check_region(ir, p.body,
                            loop_depth + static_cast<int32_t>(p.grid.size()),
                            sub_def, nullptr);
      } else if constexpr (std::is_same_v<T, ForOp>) {
        if (p.step <= 0) {
          return make_error(ErrorCode::VerifyFailed, "For step must be > 0", iop);
        }
        if (p.ub_val != kInvalidVal) {
          if (auto e = check_use(p.ub_val, oid, "for.ub"); !e) return e;
        } else if (p.ub <= p.lb) {
          return make_error(ErrorCode::VerifyFailed,
                            "For constant loop range must be non-empty (ub > lb)", iop);
        }
        if (p.init_args.size() != p.iter_args.size() ||
            p.init_args.size() != p.outputs.size()) {
          return make_error(ErrorCode::VerifyFailed, "For iter_args/outputs arity mismatch", iop);
        }
        auto sub_def = defined;
        for (size_t i = 0; i < p.init_args.size(); ++i) {
          if (auto e = check_use(p.init_args[i], oid, "for.init"); !e) return e;
          sub_def[p.iter_args[i]] = 1;
        }
        if (auto e = check_region(ir, p.body, loop_depth + 1, sub_def, &p); !e) return e;
        for (ValId ov : p.outputs) defined[ov] = 1;
        return {};
      } else if constexpr (std::is_same_v<T, YieldOp>) {
        if (!enclosing_for) {
          return make_error(ErrorCode::VerifyFailed, "Yield outside For body", iop);
        }
        if (p.values.size() != enclosing_for->iter_args.size()) {
          return make_error(ErrorCode::VerifyFailed, "Yield arity mismatch with For", iop);
        }
        for (size_t i = 0; i < p.values.size(); ++i) {
          if (auto e = check_use(p.values[i], oid, "yield"); !e) return e;
          if (ir.values[p.values[i]].type.shape !=
              ir.values[enclosing_for->iter_args[i]].type.shape) {
            return make_error(ErrorCode::VerifyFailed, "Yield value shape mismatch", iop);
          }
        }
        saw_yield = true;
        return {};
      } else if constexpr (std::is_same_v<T, AllocOp>) {
        if (p.param_idx >= ir.params.size()) {
          return make_error(ErrorCode::VerifyFailed, "Alloc param_idx out of range", iop);
        }
        return {};
      } else if constexpr (std::is_same_v<T, BarrierOp>) {
        return {};
      } else if constexpr (std::is_same_v<T, IndexOp>) {
        if (p.dim_idx < 0 || p.dim_idx >= loop_depth) {
          return make_error(ErrorCode::VerifyFailed,
                            std::format("Index dim {} out of loop depth {}", p.dim_idx, loop_depth),
                            iop);
        }
        defined[p.output] = 1;
        return {};
      } else if constexpr (std::is_same_v<T, LoadOp>) {
        if (p.param_idx >= ir.params.size()) {
          return make_error(ErrorCode::VerifyFailed, "Load param_idx out of range", iop);
        }
        if (!p.tile_shape.empty() && !is_valid_shape(p.tile_shape)) {
          return make_error(ErrorCode::VerifyFailed, "Load tile_shape must be positive", iop);
        }
        if (p.offset_val != kInvalidVal) {
          if (auto e = check_use(p.offset_val, oid, "load.offset"); !e) return e;
        }
        if (p.coord_addr) {
          if (p.coord_r == kInvalidVal || p.coord_c == kInvalidVal || p.tile_shape.size() != 2 ||
              p.strides.size() != 2) {
            return make_error(ErrorCode::VerifyFailed,
                              "Load coord_addr requires 2D tile, 2D strides, and coord_r/c", iop);
          }
          if (auto e = check_use(p.coord_r, oid, "load.coord_r"); !e) return e;
          if (auto e = check_use(p.coord_c, oid, "load.coord_c"); !e) return e;
        }
        bool has_static_b = (p.static_bound_r > 0 || p.static_bound_c > 0);
        if (has_static_b && (p.static_bound_r <= 0 || p.static_bound_c <= 0 ||
                             p.coord_r == kInvalidVal || p.coord_c == kInvalidVal)) {
          return make_error(ErrorCode::VerifyFailed,
                            "Load static 2D bounds require positive bound_r/c and coord_r/c", iop);
        }
        bool has_ssa_b = (p.bound_r != kInvalidVal || p.bound_c != kInvalidVal) ||
                         (!p.coord_addr && !has_static_b &&
                          (p.coord_r != kInvalidVal || p.coord_c != kInvalidVal));
        if (has_ssa_b) {
          if (p.coord_r == kInvalidVal || p.coord_c == kInvalidVal ||
              p.bound_r == kInvalidVal || p.bound_c == kInvalidVal) {
            return make_error(ErrorCode::VerifyFailed,
                              "Load 2D bounds require all four of coord_r/c and bound_r/c", iop);
          }
          for (ValId bv : {p.coord_r, p.coord_c, p.bound_r, p.bound_c}) {
            if (auto e = check_use(bv, oid, "load.bounds"); !e) return e;
          }
        }
        if (p.mask_val != kInvalidVal) {
          if (auto e = check_use(p.mask_val, oid, "load.mask"); !e) return e;
        }
        if (p.pad_val != kInvalidVal) {
          if (auto e = check_use(p.pad_val, oid, "load.pad"); !e) return e;
        }
        defined[p.output] = 1;
        return {};
      } else if constexpr (std::is_same_v<T, StoreOp>) {
        if (p.param_idx >= ir.params.size()) {
          return make_error(ErrorCode::VerifyFailed, "Store param_idx out of range", iop);
        }
        if (!ir.params[p.param_idx].is_write) {
          return make_error(ErrorCode::VerifyFailed, "Store to read-only buffer param", iop);
        }
        if (auto e = check_use(p.value, oid, "store.value"); !e) return e;
        if (p.offset_val != kInvalidVal) {
          if (auto e = check_use(p.offset_val, oid, "store.offset"); !e) return e;
        }
        if (p.coord_addr) {
          if (p.coord_r == kInvalidVal || p.coord_c == kInvalidVal || p.tile_shape.size() != 2 ||
              p.strides.size() != 2) {
            return make_error(ErrorCode::VerifyFailed,
                              "Store coord_addr requires 2D tile, 2D strides, and coord_r/c", iop);
          }
          if (auto e = check_use(p.coord_r, oid, "store.coord_r"); !e) return e;
          if (auto e = check_use(p.coord_c, oid, "store.coord_c"); !e) return e;
        }
        bool has_static_b = (p.static_bound_r > 0 || p.static_bound_c > 0);
        if (has_static_b && (p.static_bound_r <= 0 || p.static_bound_c <= 0 ||
                             p.coord_r == kInvalidVal || p.coord_c == kInvalidVal)) {
          return make_error(ErrorCode::VerifyFailed,
                            "Store static 2D bounds require positive bound_r/c and coord_r/c", iop);
        }
        bool has_ssa_b = (p.bound_r != kInvalidVal || p.bound_c != kInvalidVal) ||
                         (!p.coord_addr && !has_static_b &&
                          (p.coord_r != kInvalidVal || p.coord_c != kInvalidVal));
        if (has_ssa_b) {
          if (p.coord_r == kInvalidVal || p.coord_c == kInvalidVal ||
              p.bound_r == kInvalidVal || p.bound_c == kInvalidVal) {
            return make_error(ErrorCode::VerifyFailed,
                              "Store 2D bounds require all four of coord_r/c and bound_r/c", iop);
          }
          for (ValId bv : {p.coord_r, p.coord_c, p.bound_r, p.bound_c}) {
            if (auto e = check_use(bv, oid, "store.bounds"); !e) return e;
          }
        }
        if (p.mask_val != kInvalidVal) {
          if (auto e = check_use(p.mask_val, oid, "store.mask"); !e) return e;
        }
        return {};
      } else if constexpr (std::is_same_v<T, AtomicRmwOp>) {
        if (p.param_idx >= ir.params.size() || !ir.params[p.param_idx].is_write) {
          return make_error(ErrorCode::VerifyFailed, "AtomicAdd invalid target param", iop);
        }
        if (ir.params[p.param_idx].storage_dtype != DType::F32) {
          return make_error(ErrorCode::VerifyFailed, "AtomicAdd requires F32 storage_dtype", iop);
        }
        if (auto e = check_use(p.offset_val, oid, "atomic.offset"); !e) return e;
        if (auto e = check_use(p.value, oid, "atomic.value"); !e) return e;
        if (p.mask_val != kInvalidVal) {
          if (auto e = check_use(p.mask_val, oid, "atomic.mask"); !e) return e;
        }
        return {};
      } else if constexpr (std::is_same_v<T, ConstF32Op> || std::is_same_v<T, ConstI32Op>) {
        if (p.scalar_idx >= static_cast<int32_t>(ir.scalar_names.size())) {
          return make_error(ErrorCode::VerifyFailed, "Const scalar_idx out of range", iop);
        }
        if (!p.tile_shape.empty() && !is_valid_shape(p.tile_shape)) {
          return make_error(ErrorCode::VerifyFailed, "Const tile_shape must be positive", iop);
        }
        defined[p.output] = 1;
        return {};
      } else if constexpr (std::is_same_v<T, ElemOpNode>) {
        if (p.inputs.empty()) {
          return make_error(ErrorCode::VerifyFailed, "ElemOp requires at least 1 input", iop);
        }
        for (ValId v : p.inputs) {
          if (auto e = check_use(v, oid, "elem.in"); !e) return e;
        }
        if (is_unary_elem_op(p.op) && p.inputs.size() != 1) {
          return make_error(ErrorCode::VerifyFailed, "Unary ElemOp requires 1 input", iop);
        }
        if (is_ternary_elem_op(p.op) && p.inputs.size() != 3) {
          return make_error(ErrorCode::VerifyFailed, "Ternary ElemOp requires 3 inputs", iop);
        }
        if (!is_unary_elem_op(p.op) && !is_ternary_elem_op(p.op) && p.inputs.size() != 2) {
          return make_error(ErrorCode::VerifyFailed, "Binary ElemOp requires 2 inputs", iop);
        }
        for (size_t i = 1; i < p.inputs.size(); ++i) {
          if (!shapes_broadcastable(ir.values[p.inputs[0]].type.shape,
                                    ir.values[p.inputs[i]].type.shape)) {
            return make_error(ErrorCode::VerifyFailed, "ElemOp incompatible tile shapes", iop);
          }
        }
        defined[p.output] = 1;
        return {};
      } else if constexpr (std::is_same_v<T, IntElemOpNode>) {
        if (p.inputs.empty()) {
          return make_error(ErrorCode::VerifyFailed, "IntElemOp requires at least 1 input", iop);
        }
        for (ValId v : p.inputs) {
          if (auto e = check_use(v, oid, "int_elem.in"); !e) return e;
        }
        defined[p.output] = 1;
        return {};
      } else if constexpr (std::is_same_v<T, CastOpNode>) {
        if (auto e = check_use(p.input, oid, "cast.in"); !e) return e;
        defined[p.output] = 1;
        return {};
      } else if constexpr (std::is_same_v<T, ReduceOpNode>) {
        if (auto e = check_use(p.input, oid, "reduce.in"); !e) return e;
        if (p.axis < -1 || p.axis > 1) {
          return make_error(ErrorCode::VerifyFailed, "Tile Reduce axis must be -1, 0, or 1", iop);
        }
        defined[p.output] = 1;
        return {};
      } else if constexpr (std::is_same_v<T, DotOpNode>) {
        if (auto e = check_use(p.lhs, oid, "dot.lhs"); !e) return e;
        if (auto e = check_use(p.rhs, oid, "dot.rhs"); !e) return e;
        if (p.acc != kInvalidVal) {
          if (auto e = check_use(p.acc, oid, "dot.acc"); !e) return e;
        }
        const Shape& sa = ir.values[p.lhs].type.shape;
        const Shape& sb = ir.values[p.rhs].type.shape;
        if (sa.size() != 2 || sb.size() != 2) {
          return make_error(ErrorCode::VerifyFailed, "Dot inputs must be 2D tiles", iop);
        }
        int32_t ka = p.trans_a ? sa[0] : sa[1];
        int32_t kb = p.trans_b ? sb[1] : sb[0];
        if (ka != kb) {
          return make_error(ErrorCode::VerifyFailed,
                            std::format("Dot inner K mismatch ({} vs {})", ka, kb), iop);
        }
        defined[p.output] = 1;
        return {};
      }
    }, op.payload);

    if (!r) return r;
  }

  if (enclosing_for && !enclosing_for->iter_args.empty() && !saw_yield) {
    return make_error(ErrorCode::VerifyFailed, "For with iter_args missing Yield");
  }
  return {};
}

}  // namespace

Result<void> verify_ir(const KernelIR& ir) {
  for (size_t i = 0; i < ir.params.size(); ++i) {
    if (!is_valid_shape(ir.params[i].shape)) {
      return make_error(ErrorCode::VerifyFailed,
                        std::format("BufferParam '{}' has empty or non-positive shape",
                                    ir.params[i].name));
    }
  }
  std::vector<uint8_t> defined(ir.values.size(), 0);
  return check_region(ir, ir.root_region, 0, defined, nullptr);
}

}  // namespace tileir
