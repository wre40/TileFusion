module tileir.pass;

import std;

namespace tileir {

namespace {

std::optional<int32_t> get_const_i32(const KernelIR& ir, ValId v) {
  if (v == kInvalidVal || v >= ir.values.size()) return std::nullopt;
  const Op& op = ir.ops[ir.values[v].def_op];
  if (op.erased || !op.is<ConstI32Op>()) return std::nullopt;
  const auto& c = op.as<ConstI32Op>();
  if (c.scalar_idx >= 0 || !c.tile_shape.empty()) return std::nullopt;
  return c.value;
}

std::optional<float> get_const_f32(const KernelIR& ir, ValId v) {
  if (v == kInvalidVal || v >= ir.values.size()) return std::nullopt;
  const Op& op = ir.ops[ir.values[v].def_op];
  if (op.erased || !op.is<ConstF32Op>()) return std::nullopt;
  const auto& c = op.as<ConstF32Op>();
  if (c.scalar_idx >= 0 || !c.tile_shape.empty()) return std::nullopt;
  return c.value;
}

class ConstFoldPass final : public IKernelPass {
 public:
  std::string_view name() const noexcept override { return "const-fold"; }

  Result<PassResult> run(KernelIR& ir, AnalysisManager&) override {
    IRRewriter rw(ir);
    bool changed = false;

    for (size_t rid = 0; rid < ir.regions.size(); ++rid) {
      std::vector<OpId> snapshot = ir.regions[rid].ops;
      for (OpId oid : snapshot) {
        Op& op = ir.ops[oid];
        if (op.erased) continue;

        if (op.is<IntElemOpNode>()) {
          const auto& n = op.as<IntElemOpNode>();
          if (n.inputs.size() == 2) {
            auto a = get_const_i32(ir, n.inputs[0]);
            auto b = get_const_i32(ir, n.inputs[1]);
            if (a && b) {
              std::optional<int32_t> folded;
              switch (n.op) {
                case IntOp::Add: folded = *a + *b; break;
                case IntOp::Sub: folded = *a - *b; break;
                case IntOp::Mul: folded = *a * *b; break;
                case IntOp::Div: if (*b != 0) folded = *a / *b; break;
                case IntOp::Mod: if (*b != 0) folded = *a % *b; break;
                case IntOp::Shl: folded = *a << (*b & 31); break;
                case IntOp::Shr: folded = *a >> (*b & 31); break;
                case IntOp::And: folded = *a & *b; break;
                case IntOp::Or:  folded = *a | *b; break;
                case IntOp::Xor: folded = *a ^ *b; break;
                case IntOp::Min: folded = std::min(*a, *b); break;
                case IntOp::Max: folded = std::max(*a, *b); break;
                case IntOp::CmpLt: folded = (*a < *b) ? 1 : 0; break;
                case IntOp::CmpLe: folded = (*a <= *b) ? 1 : 0; break;
                case IntOp::CmpGt: folded = (*a > *b) ? 1 : 0; break;
                case IntOp::CmpEq: folded = (*a == *b) ? 1 : 0; break;
              }
              if (folded) {
                ValId old_v = n.output;
                OpId new_oid = rw.insert_before(oid, ConstI32Op{*folded, -1, {}, kInvalidVal});
                ValId new_v = ir.create_value(TileType{{1}, DType::I32, DType::I32},
                                              new_oid, op.parent_region);
                ir.ops[new_oid].as<ConstI32Op>().output = new_v;
                rw.replace_all_uses_with(old_v, new_v);
                rw.erase_op(oid);
                changed = true;
              }
            }
          }
        } else if (op.is<ElemOpNode>()) {
          const auto& n = op.as<ElemOpNode>();
          if (n.inputs.size() == 2) {
            auto a = get_const_f32(ir, n.inputs[0]);
            auto b = get_const_f32(ir, n.inputs[1]);
            if (a && b) {
              std::optional<float> folded;
              switch (n.op) {
                case ElemOp::Add: folded = *a + *b; break;
                case ElemOp::Sub: folded = *a - *b; break;
                case ElemOp::Mul: folded = *a * *b; break;
                case ElemOp::Div: if (*b != 0.0f) folded = *a / *b; break;
                case ElemOp::Max: folded = std::max(*a, *b); break;
                case ElemOp::Min: folded = std::min(*a, *b); break;
                default: break;
              }
              if (folded) {
                ValId old_v = n.output;
                OpId new_oid = rw.insert_before(oid, ConstF32Op{*folded, -1, {}, kInvalidVal});
                ValId new_v = ir.create_value(TileType{{1}, DType::F32, DType::F32},
                                              new_oid, op.parent_region);
                ir.ops[new_oid].as<ConstF32Op>().output = new_v;
                rw.replace_all_uses_with(old_v, new_v);
                rw.erase_op(oid);
                changed = true;
              }
            }
          }
        }
      }
    }

    if (changed) rw.sweep_erased();
    return PassResult{changed};
  }
};

}  // namespace

std::unique_ptr<IKernelPass> make_const_fold_pass() {
  return std::make_unique<ConstFoldPass>();
}

}  // namespace tileir
