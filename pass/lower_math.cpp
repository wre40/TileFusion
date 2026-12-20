module tileir.pass;

import std;
import tileir.ir.expr;

namespace tileir {
namespace {

// Branchless SIMD-friendly minimax polynomial approximations for CPU backends.
// Every helper emits ONLY orthogonal basic IR ops (no recursive transcendentals),
// and works uniformly on both scalar and 2D tile operands across AVX-512/AVX2/SSE2/NEON.

Expr lower_exp_poly(Expr x) {
  Expr xc = min(max(x, -87.33654475f), 88.72283905f);
  Expr n_f = floor(xc * 1.4426950408889634f + 0.5f);
  Expr r = xc - n_f * 0.6931471805599453f;
  Expr p = (((((1.3888889e-3f * r + 8.3333333e-3f) * r + 4.1666667e-2f) * r
              + 1.6666667e-1f) * r + 0.5f) * r + 1.0f) * r + 1.0f;
  Expr pow2n = bitcast_f32((to_i32(n_f) + 127) << 23);
  return p * pow2n;
}

Expr lower_exp2_poly(Expr x) {
  Expr xc = min(max(x, -126.0f), 127.0f);
  Expr n_f = floor(xc + 0.5f);
  Expr r = (xc - n_f) * 0.6931471805599453f;
  Expr p = (((((1.3888889e-3f * r + 8.3333333e-3f) * r + 4.1666667e-2f) * r
              + 1.6666667e-1f) * r + 0.5f) * r + 1.0f) * r + 1.0f;
  Expr pow2n = bitcast_f32((to_i32(n_f) + 127) << 23);
  return p * pow2n;
}

Expr lower_log_poly(IRBuilder& b, Expr x) {
  Expr xc = max(x, 1.17549435e-38f);
  Expr adj = bitcast_i32(xc) - 0x3f3504f3;
  Expr e_f = to_f32(adj >> 23);
  Expr m = bitcast_f32((adj & i32(b, 0x007fffff)) + 0x3f3504f3);
  Expr y = (m - 1.0f) / (m + 1.0f);
  Expr y2 = y * y;
  Expr p = ((((1.0f / 9.0f) * y2 + (1.0f / 7.0f)) * y2 + (1.0f / 5.0f)) * y2
            + (1.0f / 3.0f)) * y2 + 1.0f;
  return (2.0f * y) * p + e_f * 0.6931471805599453f;
}

Expr lower_log2_poly(IRBuilder& b, Expr x) {
  Expr xc = max(x, 1.17549435e-38f);
  Expr adj = bitcast_i32(xc) - 0x3f3504f3;
  Expr e_f = to_f32(adj >> 23);
  Expr m = bitcast_f32((adj & i32(b, 0x007fffff)) + 0x3f3504f3);
  Expr y = (m - 1.0f) / (m + 1.0f);
  Expr y2 = y * y;
  Expr p = ((((1.0f / 9.0f) * y2 + (1.0f / 7.0f)) * y2 + (1.0f / 5.0f)) * y2
            + (1.0f / 3.0f)) * y2 + 1.0f;
  return (2.8853900817779268f * y) * p + e_f;
}

Expr lower_trig_poly(IRBuilder& b, Expr x, int32_t quadrant_bias) {
  Expr k_f = floor(x * 0.6366197723675814f + 0.5f);
  Expr r = ((x - k_f * 1.5703125f) - k_f * 4.837512969970703e-4f) - k_f * 7.549789948768648e-8f;
  Expr r2 = r * r;

  Expr s = ((((2.7557319e-6f * r2 - 1.9841270e-4f) * r2 + 8.3333333e-3f) * r2
             - 1.6666667e-1f) * r2 + 1.0f) * r;
  Expr c = (((2.4801587e-5f * r2 - 1.3888889e-3f) * r2 + 4.1666667e-2f) * r2
            - 0.5f) * r2 + 1.0f;

  Expr q = to_i32(k_f);
  if (quadrant_bias != 0) q = q + quadrant_bias;
  Expr swap_mask = to_f32(q & i32(b, 1)) > 0.5f;
  Expr neg_mask = to_f32(q & i32(b, 2)) > 0.5f;
  Expr mag = select(swap_mask, c, s);
  return select(neg_mask, -mag, mag);
}

// Overflow-free odd-symmetric tanh(x) via exp(-2|x|): max abs err < 2e-7 on (-inf, +inf).
Expr lower_tanh_poly(Expr x) {
  Expr ax = min(abs(x), 10.0f);
  Expr e = lower_exp_poly(-2.0f * ax);
  Expr mag = (1.0f - e) / (1.0f + e);
  return select(x < 0.0f, -mag, mag);
}

// Abramowitz & Stegun 7.1.26 minimax erf(x): branchless, odd-symmetric, max abs err < 1.5e-7.
Expr lower_erf_poly(Expr x) {
  Expr ax = abs(x);
  Expr t = 1.0f / (1.0f + 0.3275911f * ax);
  Expr poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                - 0.284496736f) * t + 0.254829592f) * t;
  Expr mag = 1.0f - poly * lower_exp_poly(-(ax * ax));
  return select(x < 0.0f, -mag, mag);
}

ValId lower_transcendental(IRBuilder& b, ElemOp op, ValId x_id) {
  Expr x = expr(b, x_id);
  switch (op) {
    case ElemOp::Rsqrt: return (1.0f / sqrt(x)).id;
    case ElemOp::Exp:   return lower_exp_poly(x).id;
    case ElemOp::Exp2:  return lower_exp2_poly(x).id;
    case ElemOp::Log:   return lower_log_poly(b, x).id;
    case ElemOp::Log2:  return lower_log2_poly(b, x).id;
    case ElemOp::Sin:   return lower_trig_poly(b, x, 0).id;
    case ElemOp::Cos:   return lower_trig_poly(b, x, 1).id;
    case ElemOp::Tanh:  return lower_tanh_poly(x).id;
    case ElemOp::Erf:   return lower_erf_poly(x).id;
    default:            return x_id;
  }
}

class LowerMathPass final : public IKernelPass {
 public:
  std::string_view name() const noexcept override { return "lower_math"; }

  Result<PassResult> run(KernelIR& ir, AnalysisManager& am) override {
    // O(N) fast-path: skip allocation and region rewrite if no transcendental ops exist.
    bool has_transcendental = false;
    for (const Op& op : ir.ops) {
      if (!op.erased && op.is<ElemOpNode>() && is_transcendental_elem_op(op.as<ElemOpNode>().op)) {
        has_transcendental = true;
        break;
      }
    }
    if (!has_transcendental) return PassResult{false};

    IRBuilder b(ir);
    std::vector<std::pair<ValId, ValId>> replacements;

    auto lower_region = [&](auto&& self, RegionId rid) -> void {
      if (rid >= ir.regions.size()) return;
      std::vector<OpId> old_ops = std::move(ir.regions[rid].ops);
      ir.regions[rid].ops.clear();
      ir.regions[rid].ops.reserve(old_ops.size());

      for (OpId oid : old_ops) {
        if (ir.ops[oid].erased) continue;
        if (ir.ops[oid].is<ElemOpNode>() && is_transcendental_elem_op(ir.ops[oid].as<ElemOpNode>().op)) {
          const ElemOp eop = ir.ops[oid].as<ElemOpNode>().op;
          const ValId in_val = ir.ops[oid].as<ElemOpNode>().inputs[0];
          const ValId old_out = ir.ops[oid].as<ElemOpNode>().output;
          b.set_insertion_region(rid);
          ValId new_out = lower_transcendental(b, eop, in_val);
          replacements.emplace_back(old_out, new_out);
          ir.ops[oid].erased = true;
          continue;
        }
        // Keep op in place and recurse into nested regions.
        ir.regions[rid].ops.push_back(oid);
        if (ir.ops[oid].is<MapOp>()) {
          const RegionId body = ir.ops[oid].as<MapOp>().body;
          self(self, body);
        } else if (ir.ops[oid].is<ForOp>()) {
          const RegionId body = ir.ops[oid].as<ForOp>().body;
          self(self, body);
        }
      }
    };

    lower_region(lower_region, ir.root_region);

    if (!replacements.empty()) {
      IRRewriter rw(ir);
      for (const auto& [old_v, new_v] : replacements) {
        rw.replace_all_uses_with(old_v, new_v);
      }
      am.invalidate_all();
      return PassResult{true};
    }
    return PassResult{false};
  }
};

}  // namespace

std::unique_ptr<IKernelPass> make_lower_math_pass() {
  return std::make_unique<LowerMathPass>();
}

}  // namespace tileir
