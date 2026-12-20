module tileir.pass;

import std;

namespace tileir {

namespace {

bool shapes_broadcastable_local(const Shape& a, const Shape& b) noexcept {
  if (a == b) return true;
  if (a.size() == 1 && a[0] == 1) return true;
  if (b.size() == 1 && b[0] == 1) return true;
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i] && a[i] != 1 && b[i] != 1) return false;
  }
  return true;
}

std::optional<int32_t> get_const_i32(const KernelIR& ir, ValId v) noexcept {
  if (v == kInvalidVal || v >= ir.values.size()) return std::nullopt;
  const OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return std::nullopt;
  const Op& op = ir.ops[def];
  if (op.erased || !op.is<ConstI32Op>()) return std::nullopt;
  const auto& c = op.as<ConstI32Op>();
  if (c.scalar_idx >= 0 || c.step_r != 0 || c.step_c != 0) return std::nullopt;
  return c.value;
}

std::optional<float> get_const_f32(const KernelIR& ir, ValId v) noexcept {
  if (v == kInvalidVal || v >= ir.values.size()) return std::nullopt;
  const OpId def = ir.values[v].def_op;
  if (def == kInvalidOp || def >= ir.ops.size()) return std::nullopt;
  const Op& op = ir.ops[def];
  if (op.erased || !op.is<ConstF32Op>()) return std::nullopt;
  const auto& c = op.as<ConstF32Op>();
  if (c.scalar_idx >= 0) return std::nullopt;
  return c.value;
}

bool is_commutative_elem(ElemOp op) noexcept {
  return op == ElemOp::Add || op == ElemOp::Mul || op == ElemOp::Max ||
         op == ElemOp::Min || op == ElemOp::CmpEq;
}

bool is_commutative_int(IntOp op) noexcept {
  return op == IntOp::Add || op == IntOp::Mul || op == IntOp::Min ||
         op == IntOp::Max || op == IntOp::And || op == IntOp::Or ||
         op == IntOp::Xor || op == IntOp::CmpEq;
}

struct CseKey {
  uint8_t kind = 0;
  uint8_t subop = 0;
  uint16_t extra = 0;
  uint32_t a = 0;
  uint32_t b = 0;
  uint32_t c = 0;
  uint32_t d = 0;
  uint32_t shape_r = 0;
  uint32_t shape_c = 0;

  bool operator==(const CseKey&) const noexcept = default;
};

struct CseKeyHash {
  size_t operator()(const CseKey& k) const noexcept {
    uint64_t h = (static_cast<uint64_t>(k.kind) << 56) |
                 (static_cast<uint64_t>(k.subop) << 48) |
                 (static_cast<uint64_t>(k.extra) << 32) | k.a;
    auto mix = [&](uint64_t x) {
      h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix((static_cast<uint64_t>(k.b) << 32) | k.c);
    mix((static_cast<uint64_t>(k.d) << 32) | k.shape_r);
    mix(k.shape_c);
    return static_cast<size_t>(h);
  }
};

std::optional<CseKey> make_cse_key(const KernelIR& ir, const Op& op) noexcept {
  CseKey k{};
  k.kind = static_cast<uint8_t>(op.kind());

  auto fill_shape = [&](ValId out) {
    if (out < ir.values.size()) {
      const Shape& sh = ir.values[out].type.shape;
      if (sh.size() >= 1) k.shape_r = static_cast<uint32_t>(sh[0]);
      if (sh.size() >= 2) k.shape_c = static_cast<uint32_t>(sh[1]);
    }
  };

  if (op.is<IndexOp>()) {
    const auto& p = op.as<IndexOp>();
    k.a = static_cast<uint32_t>(p.dim_idx);
    k.b = static_cast<uint32_t>(p.scale);
    fill_shape(p.output);
    return k;
  }
  if (op.is<ConstF32Op>()) {
    const auto& p = op.as<ConstF32Op>();
    k.subop = (p.scalar_idx >= 0) ? 1 : 0;
    k.a = (p.scalar_idx >= 0) ? static_cast<uint32_t>(p.scalar_idx)
                              : std::bit_cast<uint32_t>(p.value);
    fill_shape(p.output);
    return k;
  }
  if (op.is<ConstI32Op>()) {
    const auto& p = op.as<ConstI32Op>();
    k.subop = (p.scalar_idx >= 0) ? 1 : 0;
    k.a = (p.scalar_idx >= 0) ? static_cast<uint32_t>(p.scalar_idx)
                              : static_cast<uint32_t>(p.value);
    k.b = static_cast<uint32_t>(p.step_r);
    k.c = static_cast<uint32_t>(p.step_c);
    fill_shape(p.output);
    return k;
  }
  if (op.is<ElemOpNode>()) {
    const auto& p = op.as<ElemOpNode>();
    k.subop = static_cast<uint8_t>(p.op);
    k.extra = static_cast<uint16_t>(p.inputs.size());
    k.a = p.inputs.size() >= 1 ? p.inputs[0] : kInvalidVal;
    k.b = p.inputs.size() >= 2 ? p.inputs[1] : kInvalidVal;
    k.c = p.inputs.size() >= 3 ? p.inputs[2] : kInvalidVal;
    if (p.inputs.size() == 2 && is_commutative_elem(p.op) && k.a > k.b) {
      std::swap(k.a, k.b);
    } else if (p.inputs.size() == 3 &&
               (p.op == ElemOp::Fma || p.op == ElemOp::Fms || p.op == ElemOp::Fnma) &&
               k.a > k.b) {
      std::swap(k.a, k.b);
    }
    fill_shape(p.output);
    return k;
  }
  if (op.is<IntElemOpNode>()) {
    const auto& p = op.as<IntElemOpNode>();
    k.subop = static_cast<uint8_t>(p.op);
    k.extra = static_cast<uint16_t>(p.inputs.size());
    k.a = p.inputs.size() >= 1 ? p.inputs[0] : kInvalidVal;
    k.b = p.inputs.size() >= 2 ? p.inputs[1] : kInvalidVal;
    k.c = p.inputs.size() >= 3 ? p.inputs[2] : kInvalidVal;
    if (p.inputs.size() == 2 && is_commutative_int(p.op) && k.a > k.b) {
      std::swap(k.a, k.b);
    }
    fill_shape(p.output);
    return k;
  }
  if (op.is<CastOpNode>()) {
    const auto& p = op.as<CastOpNode>();
    k.subop = static_cast<uint8_t>(p.op);
    k.extra = static_cast<uint16_t>(ir.values[p.output].type.dtype);
    k.a = p.input;
    fill_shape(p.output);
    return k;
  }
  if (op.is<ReduceOpNode>()) {
    const auto& p = op.as<ReduceOpNode>();
    k.subop = static_cast<uint8_t>(p.op);
    k.extra = static_cast<uint16_t>(p.axis + 2);
    k.a = p.input;
    fill_shape(p.output);
    return k;
  }
  if (op.is<LoadOp>()) {
    const auto& p = op.as<LoadOp>();
    if (p.param_idx < ir.params.size() && !ir.params[p.param_idx].is_write &&
        !p.coord_addr && p.static_bound_r <= 0 && p.coord_r == kInvalidVal && p.bound_r == kInvalidVal &&
        p.mask_val == kInvalidVal && p.pad_val == kInvalidVal &&
        p.strides.size() <= 2) {
      k.extra = static_cast<uint16_t>(p.param_idx);
      k.a = p.offset_val;
      k.b = p.strides.size() >= 1 ? static_cast<uint32_t>(p.strides[0]) : 0u;
      k.c = p.strides.size() >= 2 ? static_cast<uint32_t>(p.strides[1]) : 0u;
      fill_shape(p.output);
      return k;
    }
  }
  return std::nullopt;
}

ValId single_output(const Op& op) noexcept {
  ValId out = kInvalidVal;
  if (op.is<IndexOp>()) out = op.as<IndexOp>().output;
  else if (op.is<LoadOp>()) out = op.as<LoadOp>().output;
  else if (op.is<ConstF32Op>()) out = op.as<ConstF32Op>().output;
  else if (op.is<ConstI32Op>()) out = op.as<ConstI32Op>().output;
  else if (op.is<ElemOpNode>()) out = op.as<ElemOpNode>().output;
  else if (op.is<IntElemOpNode>()) out = op.as<IntElemOpNode>().output;
  else if (op.is<CastOpNode>()) out = op.as<CastOpNode>().output;
  else if (op.is<ReduceOpNode>()) out = op.as<ReduceOpNode>().output;
  else if (op.is<DotOpNode>()) out = op.as<DotOpNode>().output;
  return out;
}

class SimplifyPass final : public IKernelPass {
 public:
  std::string_view name() const noexcept override { return "simplify"; }

  Result<PassResult> run(KernelIR& ir, AnalysisManager&) override {
    const size_t nvals = ir.values.size();
    std::vector<ValId> remap(nvals);
    for (size_t i = 0; i < nvals; ++i) remap[i] = static_cast<ValId>(i);

    std::vector<uint32_t> use_count(nvals, 0);
    for (const Region& reg : ir.regions) {
      for (OpId oid : reg.ops) {
        const Op& op = ir.ops[oid];
        if (op.erased) continue;
        for_each_use(op, [&](ValId v) {
          if (v < nvals) ++use_count[v];
        });
      }
    }

    std::vector<uint32_t> val_depth(nvals, 0);
    std::unordered_map<CseKey, ValId, CseKeyHash> cse_table;
    cse_table.reserve(ir.ops.size());
    std::vector<CseKey> undo_log;
    undo_log.reserve(ir.ops.size());

    bool changed = false;

    auto resolve = [&](ValId v) -> ValId {
      if (v >= nvals) return v;
      ValId r = v;
      while (remap[r] != r) r = remap[r];
      while (remap[v] != r) {
        ValId nxt = remap[v];
        remap[v] = r;
        v = nxt;
      }
      return r;
    };

    auto same_type = [&](ValId a, ValId b) -> bool {
      return a < nvals && b < nvals && ir.values[a].type == ir.values[b].type;
    };

    auto dec_uses = [&](const Op& op) {
      for_each_use(op, [&](ValId v) {
        ValId rv = resolve(v);
        if (rv < nvals && use_count[rv] > 0) --use_count[rv];
      });
    };

    auto replace_op_with_val = [&](Op& op, ValId out, ValId rep) {
      dec_uses(op);
      if (rep < nvals) use_count[rep] += use_count[out];
      use_count[out] = 0;
      remap[out] = rep;
      op.erased = true;
      changed = true;
    };

    auto fold_to_i32 = [&](Op& op, ValId out, int32_t val) {
      dec_uses(op);
      Shape tsh;
      if (out < nvals && ir.values[out].type.is_tile()) {
        tsh = ir.values[out].type.shape;
      }
      op.payload = ConstI32Op{val, -1, tsh, out, 0, 0};
      changed = true;
    };

    auto fold_to_f32 = [&](Op& op, ValId out, float val) {
      dec_uses(op);
      Shape tsh;
      if (out < nvals && ir.values[out].type.is_tile()) {
        tsh = ir.values[out].type.shape;
      }
      op.payload = ConstF32Op{val, -1, tsh, out};
      changed = true;
    };

    auto simplify_op = [&](Op& op, RegionId cur_reg) -> bool {
      // Rewrite all operands through remap (O(1) amortized).
      for_each_use_mut(op, [&](ValId& v) {
        ValId rv = resolve(v);
        if (rv != v) {
          v = rv;
          changed = true;
        }
      });

      if (op.is<IntElemOpNode>()) {
        const auto& n = op.as<IntElemOpNode>();
        const ValId out = n.output;
        if (n.inputs.size() == 2) {
          const ValId lhs = n.inputs[0];
          const ValId rhs = n.inputs[1];
          auto a = get_const_i32(ir, lhs);
          auto b = get_const_i32(ir, rhs);
          if (a && b) {
            std::optional<int32_t> f;
            switch (n.op) {
              case IntOp::Add: f = static_cast<int32_t>(static_cast<uint32_t>(*a) + static_cast<uint32_t>(*b)); break;
              case IntOp::Sub: f = static_cast<int32_t>(static_cast<uint32_t>(*a) - static_cast<uint32_t>(*b)); break;
              case IntOp::Mul: f = static_cast<int32_t>(static_cast<uint32_t>(*a) * static_cast<uint32_t>(*b)); break;
              case IntOp::Div: if (*b != 0 && !(*a == std::numeric_limits<int32_t>::min() && *b == -1)) f = *a / *b; break;
              case IntOp::Mod: if (*b != 0 && !(*a == std::numeric_limits<int32_t>::min() && *b == -1)) f = *a % *b; break;
              case IntOp::Shl: f = static_cast<int32_t>(static_cast<uint32_t>(*a) << (*b & 31)); break;
              case IntOp::Shr: f = *a >> (*b & 31); break;
              case IntOp::And: f = *a & *b; break;
              case IntOp::Or:  f = *a | *b; break;
              case IntOp::Xor: f = *a ^ *b; break;
              case IntOp::Min: f = std::min(*a, *b); break;
              case IntOp::Max: f = std::max(*a, *b); break;
              case IntOp::CmpLt: f = (*a < *b) ? 1 : 0; break;
              case IntOp::CmpLe: f = (*a <= *b) ? 1 : 0; break;
              case IntOp::CmpGt: f = (*a > *b) ? 1 : 0; break;
              case IntOp::CmpGe: f = (*a >= *b) ? 1 : 0; break;
              case IntOp::CmpEq: f = (*a == *b) ? 1 : 0; break;
              case IntOp::Select: break;
            }
            if (f) {
              fold_to_i32(op, out, *f);
              return true;
            }
          }
          // Algebraic identities
          switch (n.op) {
            case IntOp::Add:
              if (b && *b == 0 && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              if (a && *a == 0 && same_type(out, rhs)) { replace_op_with_val(op, out, rhs); return true; }
              break;
            case IntOp::Sub:
              if (b && *b == 0 && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              if (lhs == rhs) { fold_to_i32(op, out, 0); return true; }
              break;
            case IntOp::Mul:
              if ((a && *a == 0) || (b && *b == 0)) { fold_to_i32(op, out, 0); return true; }
              if (b && *b == 1 && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              if (a && *a == 1 && same_type(out, rhs)) { replace_op_with_val(op, out, rhs); return true; }
              break;
            case IntOp::Div:
              if (b && *b == 1 && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              break;
            case IntOp::And:
              if ((a && *a == 0) || (b && *b == 0)) { fold_to_i32(op, out, 0); return true; }
              if (lhs == rhs && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              break;
            case IntOp::Or:
              if (b && *b == 0 && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              if (a && *a == 0 && same_type(out, rhs)) { replace_op_with_val(op, out, rhs); return true; }
              if (lhs == rhs && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              break;
            case IntOp::Xor:
              if (b && *b == 0 && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              if (a && *a == 0 && same_type(out, rhs)) { replace_op_with_val(op, out, rhs); return true; }
              if (lhs == rhs) { fold_to_i32(op, out, 0); return true; }
              break;
            case IntOp::Shl:
            case IntOp::Shr:
              if (b && *b == 0 && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              break;
            default:
              break;
          }
        } else if (n.op == IntOp::Select && n.inputs.size() == 3) {
          if (auto c = get_const_i32(ir, n.inputs[0])) {
            ValId chosen = (*c != 0) ? n.inputs[1] : n.inputs[2];
            if (same_type(out, chosen)) { replace_op_with_val(op, out, chosen); return true; }
          }
          if (n.inputs[1] == n.inputs[2] && same_type(out, n.inputs[1])) {
            replace_op_with_val(op, out, n.inputs[1]);
            return true;
          }
        }
      } else if (op.is<ElemOpNode>()) {
        auto& n = op.as<ElemOpNode>();
        const ValId out = n.output;
        if (n.inputs.size() == 1) {
          const ValId x = n.inputs[0];
          if (auto a = get_const_f32(ir, x)) {
            std::optional<float> f;
            switch (n.op) {
              case ElemOp::Neg: f = -(*a); break;
              case ElemOp::Abs: f = std::fabs(*a); break;
              case ElemOp::Sqrt: if (*a >= 0.0f) f = std::sqrt(*a); break;
              case ElemOp::Floor: f = std::floor(*a); break;
              case ElemOp::Rsqrt: if (*a > 0.0f) f = 1.0f / std::sqrt(*a); break;
              case ElemOp::Exp: f = std::exp(*a); break;
              case ElemOp::Exp2: f = std::exp2(*a); break;
              case ElemOp::Log: if (*a > 0.0f) f = std::log(*a); break;
              case ElemOp::Log2: if (*a > 0.0f) f = std::log2(*a); break;
              case ElemOp::Sin: f = std::sin(*a); break;
              case ElemOp::Cos: f = std::cos(*a); break;
              case ElemOp::Tanh: f = std::tanh(*a); break;
              case ElemOp::Erf: f = std::erf(*a); break;
              default: break;
            }
            if (f) { fold_to_f32(op, out, *f); return true; }
          }
          if (n.op == ElemOp::Neg && x < nvals) {
            const OpId dx = ir.values[x].def_op;
            if (dx != kInvalidOp && !ir.ops[dx].erased && ir.ops[dx].is<ElemOpNode>()) {
              const auto& inner = ir.ops[dx].as<ElemOpNode>();
              if (inner.op == ElemOp::Neg && inner.inputs.size() == 1 &&
                  same_type(out, inner.inputs[0])) {
                replace_op_with_val(op, out, inner.inputs[0]);
                return true;
              }
            }
          }
        } else if (n.inputs.size() == 2) {
          const ValId lhs = n.inputs[0];
          const ValId rhs = n.inputs[1];
          auto a = get_const_f32(ir, lhs);
          auto b = get_const_f32(ir, rhs);
          if (a && b) {
            std::optional<float> f;
            switch (n.op) {
              case ElemOp::Add: f = *a + *b; break;
              case ElemOp::Sub: f = *a - *b; break;
              case ElemOp::Mul: f = *a * *b; break;
              case ElemOp::Div: if (*b != 0.0f) f = *a / *b; break;
              case ElemOp::Max: f = std::max(*a, *b); break;
              case ElemOp::Min: f = std::min(*a, *b); break;
              case ElemOp::CmpGt: f = (*a > *b) ? 1.0f : 0.0f; break;
              case ElemOp::CmpLt: f = (*a < *b) ? 1.0f : 0.0f; break;
              case ElemOp::CmpEq: f = (*a == *b) ? 1.0f : 0.0f; break;
              default: break;
            }
            if (f) { fold_to_f32(op, out, *f); return true; }
          }
          // Algebraic identities
          switch (n.op) {
            case ElemOp::Add:
              if (b && *b == 0.0f && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              if (a && *a == 0.0f && same_type(out, rhs)) { replace_op_with_val(op, out, rhs); return true; }
              break;
            case ElemOp::Sub:
              if (b && *b == 0.0f && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              break;
            case ElemOp::Mul:
              if (b && *b == 1.0f && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              if (a && *a == 1.0f && same_type(out, rhs)) { replace_op_with_val(op, out, rhs); return true; }
              break;
            case ElemOp::Div:
              if (b && *b == 1.0f && same_type(out, lhs)) { replace_op_with_val(op, out, lhs); return true; }
              break;
            default:
              break;
          }
          // O(1) FMA contraction: single-use Mul in same region + Add/Sub -> Fma/Fms/Fnma
          if (n.op == ElemOp::Add || n.op == ElemOp::Sub) {
            auto try_contract = [&](ValId mul_v, ValId other_v, ElemOp fma_op) -> bool {
              if (mul_v >= nvals || use_count[mul_v] != 1) return false;
              if (ir.values[mul_v].parent_region != cur_reg) return false;
              const OpId def_m = ir.values[mul_v].def_op;
              if (def_m == kInvalidOp || ir.ops[def_m].erased || !ir.ops[def_m].is<ElemOpNode>()) {
                return false;
              }
              const auto& mp = ir.ops[def_m].as<ElemOpNode>();
              if (mp.op != ElemOp::Mul || mp.inputs.size() != 2) return false;
              const ValId ma = mp.inputs[0];
              const ValId mb = mp.inputs[1];
              if (!shapes_broadcastable_local(ir.values[ma].type.shape, ir.values[mb].type.shape) ||
                  !shapes_broadcastable_local(ir.values[ma].type.shape, ir.values[other_v].type.shape)) {
                return false;
              }
              n.op = fma_op;
              n.inputs.clear();
              n.inputs.push_back(ma);
              n.inputs.push_back(mb);
              n.inputs.push_back(other_v);
              use_count[mul_v] = 0;
              ir.ops[def_m].erased = true;
              changed = true;
              return true;
            };
            if (n.op == ElemOp::Add) {
              if (!try_contract(lhs, rhs, ElemOp::Fma)) {
                try_contract(rhs, lhs, ElemOp::Fma);
              }
            } else {  // Sub
              if (!try_contract(lhs, rhs, ElemOp::Fms)) {
                try_contract(rhs, lhs, ElemOp::Fnma);
              }
            }
          }
        } else if (n.inputs.size() == 3) {
          if (n.op == ElemOp::Select) {
            if (auto c = get_const_f32(ir, n.inputs[0])) {
              ValId chosen = (*c != 0.0f) ? n.inputs[1] : n.inputs[2];
              if (same_type(out, chosen)) { replace_op_with_val(op, out, chosen); return true; }
            }
            if (n.inputs[1] == n.inputs[2] && same_type(out, n.inputs[1])) {
              replace_op_with_val(op, out, n.inputs[1]);
              return true;
            }
          } else if (n.op == ElemOp::Fma || n.op == ElemOp::Fms || n.op == ElemOp::Fnma) {
            auto a = get_const_f32(ir, n.inputs[0]);
            auto b = get_const_f32(ir, n.inputs[1]);
            auto c = get_const_f32(ir, n.inputs[2]);
            if (a && b && c) {
              float f = (n.op == ElemOp::Fma) ? std::fmaf(*a, *b, *c)
                      : (n.op == ElemOp::Fms) ? std::fmaf(*a, *b, -(*c))
                                              : std::fmaf(-(*a), *b, *c);
              fold_to_f32(op, out, f);
              return true;
            }
          }
        }
      } else if (op.is<CastOpNode>()) {
        const auto& n = op.as<CastOpNode>();
        const ValId out = n.output;
        const ValId in = n.input;
        // Inverse BitCast cancellation (fully type-generic)
        if (n.op == CastOp::BitCast && in < nvals) {
          const OpId din = ir.values[in].def_op;
          if (din != kInvalidOp && !ir.ops[din].erased && ir.ops[din].is<CastOpNode>()) {
            const auto& inner = ir.ops[din].as<CastOpNode>();
            if (inner.op == CastOp::BitCast && same_type(out, inner.input)) {
              replace_op_with_val(op, out, inner.input);
              return true;
            }
          }
        }
        // Constant folding for CastOpNode
        switch (n.op) {
          case CastOp::FpToSi:
            if (auto a = get_const_f32(ir, in); a && std::isfinite(*a)) {
              fold_to_i32(op, out, static_cast<int32_t>(*a));
              return true;
            }
            break;
          case CastOp::FpToSiRound:
            if (auto a = get_const_f32(ir, in); a && std::isfinite(*a)) {
              fold_to_i32(op, out, static_cast<int32_t>(std::nearbyintf(*a)));
              return true;
            }
            break;
          case CastOp::SiToFp:
            if (auto a = get_const_i32(ir, in)) {
              fold_to_f32(op, out, static_cast<float>(*a));
              return true;
            }
            break;
          case CastOp::BitCast:
            if (dtype_is_int(ir.values[out].type.dtype)) {
              if (auto a = get_const_f32(ir, in)) {
                fold_to_i32(op, out, std::bit_cast<int32_t>(*a));
                return true;
              }
            } else {
              if (auto a = get_const_i32(ir, in)) {
                fold_to_f32(op, out, std::bit_cast<float>(*a));
                return true;
              }
            }
            break;
        }
      }
      return false;
    };

    auto is_licm_hoistable = [&](const Op& op, uint32_t target_depth, int32_t target_loop_depth) -> bool {
      if (op.erased) return false;
      const ValId out = single_output(op);
      if (out == kInvalidVal || out >= nvals) return false;
      // Keep tile ops inside their loop to avoid inflating tile stack live-ranges.
      if (ir.values[out].type.is_tile()) return false;

      if (op.is<IndexOp>()) {
        return op.as<IndexOp>().dim_idx < target_loop_depth;
      }
      if (op.is<ConstF32Op>() || op.is<ConstI32Op>()) {
        return true;
      }
      if (op.is<IntElemOpNode>() || op.is<ElemOpNode>() || op.is<CastOpNode>()) {
        bool all_inv = true;
        for_each_use(op, [&](ValId u) {
          if (u < nvals && val_depth[u] > target_depth) all_inv = false;
        });
        return all_inv;
      }
      if (op.is<LoadOp>()) {
        const auto& p = op.as<LoadOp>();
        if (p.param_idx >= ir.params.size() || ir.params[p.param_idx].is_write) return false;
        bool all_inv = true;
        for_each_use(op, [&](ValId u) {
          if (u < nvals && val_depth[u] > target_depth) all_inv = false;
        });
        return all_inv;
      }
      return false;
    };

    auto walk_region = [&](auto& self, RegionId rid, uint32_t depth, int32_t loop_depth,
                           std::vector<OpId>* hoist_out, RegionId hoist_target_reg,
                           uint32_t hoist_target_depth, int32_t hoist_target_loop_depth) -> void {
      if (rid >= ir.regions.size()) return;
      const size_t cse_mark = undo_log.size();

      std::vector<OpId> orig_ops = std::move(ir.regions[rid].ops);
      std::vector<OpId> kept_ops;
      kept_ops.reserve(orig_ops.size());

      auto record_cse = [&](Op& op, ValId out, bool push_undo) -> bool {
        if (auto key = make_cse_key(ir, op)) {
          auto it = cse_table.find(*key);
          if (it != cse_table.end()) {
            const ValId hit = it->second;
            const OpId hit_def = (hit < nvals) ? ir.values[hit].def_op : kInvalidOp;
            if (hit_def != kInvalidOp && !ir.ops[hit_def].erased && same_type(out, hit)) {
              replace_op_with_val(op, out, hit);
              return true;
            }
            cse_table.erase(it);
          }
          cse_table.emplace(*key, out);
          if (push_undo) undo_log.push_back(*key);
        }
        return false;
      };

      for (OpId oid : orig_ops) {
        Op& op = ir.ops[oid];
        if (op.erased) continue;

        if (op.is<MapOp>()) {
          const auto& p = op.as<MapOp>();
          const int32_t gdims = static_cast<int32_t>(p.grid.size());
          self(self, p.body, depth + 1, loop_depth + gdims, nullptr, kInvalidRegion, 0, 0);
          kept_ops.push_back(oid);
          continue;
        }

        if (op.is<ForOp>()) {
          // Rewrite ForOp's own operands (ub_val, init_args) first.
          for_each_use_mut(op, [&](ValId& v) {
            ValId rv = resolve(v);
            if (rv != v) {
              v = rv;
              changed = true;
            }
          });
          const auto& p = op.as<ForOp>();
          for (ValId iv : p.iter_args) {
            if (iv < nvals) val_depth[iv] = depth + 1;
          }
          std::vector<OpId> child_hoisted;
          self(self, p.body, depth + 1, loop_depth + 1, &child_hoisted, rid, depth, loop_depth);
          // Re-check if any hoisted op can bubble up further to our own enclosing ForOp.
          for (OpId hid : child_hoisted) {
            Op& hop = ir.ops[hid];
            if (hop.erased) continue;
            const ValId hout = single_output(hop);
            if (hoist_out && is_licm_hoistable(hop, hoist_target_depth, hoist_target_loop_depth)) {
              hop.parent_region = hoist_target_reg;
              if (hout < nvals) {
                ir.values[hout].parent_region = hoist_target_reg;
                val_depth[hout] = hoist_target_depth;
              }
              hoist_out->push_back(hid);
            } else {
              kept_ops.push_back(hid);
            }
          }
          for (ValId ov : p.outputs) {
            if (ov < nvals) val_depth[ov] = depth;
          }
          kept_ops.push_back(oid);
          continue;
        }

        simplify_op(op, rid);
        if (op.erased) continue;

        const ValId out = single_output(op);
        if (out != kInvalidVal && out < nvals) {
          val_depth[out] = depth;
        }

        // Check LICM before CSE so hoisted ops stay valid in the outer CSE scope.
        if (hoist_out && is_licm_hoistable(op, hoist_target_depth, hoist_target_loop_depth)) {
          if (out != kInvalidVal && record_cse(op, out, /*push_undo=*/true)) {
            continue;
          }
          op.parent_region = hoist_target_reg;
          if (out < nvals) {
            ir.values[out].parent_region = hoist_target_reg;
            val_depth[out] = hoist_target_depth;
          }
          hoist_out->push_back(oid);
          changed = true;
          continue;
        }

        if (out != kInvalidVal && record_cse(op, out, /*push_undo=*/true)) {
          continue;
        }

        kept_ops.push_back(oid);
      }

      // Sweep any ops erased retroactively (e.g., Mul contracted into Fma).
      std::erase_if(kept_ops, [&](OpId id) { return ir.ops[id].erased; });
      ir.regions[rid].ops = std::move(kept_ops);

      while (undo_log.size() > cse_mark) {
        cse_table.erase(undo_log.back());
        undo_log.pop_back();
      }
    };

    walk_region(walk_region, ir.root_region, 0, 0, nullptr, kInvalidRegion, 0, 0);
    return PassResult{changed};
  }
};

}  // namespace

std::unique_ptr<IKernelPass> make_simplify_pass() {
  return std::make_unique<SimplifyPass>();
}

}  // namespace tileir
