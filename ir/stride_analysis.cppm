export module tileir.ir.stride_analysis;

import std;
import tileir.core;
import tileir.ir.op;
import tileir.ir.kernel;

export namespace tileir {

// General SSA affine-stride lattice relative to a target grid/loop dimension:
//   - Linear(s): value(lane k) = base + s * k  (s == 0 => uniform/broadcast across lanes)
//   - Varying  : non-affine or unknown dependence on the target dimension
// Shared by CPU SIMD vectorization and future GPU warp-coalescing passes.
struct AffineStride {
  bool is_affine = false;
  int32_t stride = 0;

  static constexpr AffineStride uniform() noexcept { return {true, 0}; }
  static constexpr AffineStride linear(int32_t s) noexcept { return {true, s}; }
  static constexpr AffineStride varying() noexcept { return {false, 0}; }

  constexpr bool is_uniform() const noexcept { return is_affine && stride == 0; }
  constexpr bool is_unit() const noexcept { return is_affine && stride == 1; }
  constexpr bool operator==(const AffineStride&) const noexcept = default;
};

// Analyze SSA values inside `rid` with respect to grid dimension `target_dim`.
// Returns a dense table indexed by ValId (values outside `rid` default to Varying).
inline std::vector<AffineStride> analyze_region_strides(
    const KernelIR& ir, RegionId rid, size_t target_dim) {
  std::vector<AffineStride> res(ir.values.size(), AffineStride::varying());
  if (rid >= ir.regions.size()) return res;

  auto const_i32_of = [&](ValId v) -> std::optional<int32_t> {
    if (v == kInvalidVal || v >= ir.values.size()) return std::nullopt;
    OpId def = ir.values[v].def_op;
    if (def == kInvalidOp || def >= ir.ops.size()) return std::nullopt;
    const Op& dop = ir.ops[def];
    if (dop.is<ConstI32Op>() && dop.as<ConstI32Op>().scalar_idx < 0) {
      return dop.as<ConstI32Op>().value;
    }
    return std::nullopt;
  };

  auto visit_region = [&](auto&& self, RegionId r_cur) -> void {
    if (r_cur >= ir.regions.size()) return;
    for (OpId oid : ir.regions[r_cur].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;

    std::visit([&](const auto& p) {
      using T = std::decay_t<decltype(p)>;
      if constexpr (std::is_same_v<T, ConstI32Op> || std::is_same_v<T, ConstF32Op>) {
        res[p.output] = AffineStride::uniform();
      } else if constexpr (std::is_same_v<T, IndexOp>) {
        res[p.output] = (static_cast<size_t>(p.dim_idx) == target_dim)
                            ? AffineStride::linear(p.scale)
                            : AffineStride::uniform();
      } else if constexpr (std::is_same_v<T, IntElemOpNode>) {
        const AffineStride a = res[p.inputs[0]];
        const AffineStride b = p.inputs.size() >= 2 ? res[p.inputs[1]] : AffineStride::uniform();
        switch (p.op) {
          case IntOp::Add:
            if (a.is_affine && b.is_affine) res[p.output] = AffineStride::linear(a.stride + b.stride);
            break;
          case IntOp::Sub:
            if (a.is_affine && b.is_affine) res[p.output] = AffineStride::linear(a.stride - b.stride);
            break;
          case IntOp::Mul:
            if (a.is_uniform() && b.is_uniform()) {
              res[p.output] = AffineStride::uniform();
            } else if (auto c = const_i32_of(p.inputs[1]); a.is_affine && c) {
              res[p.output] = AffineStride::linear(a.stride * *c);
            } else if (auto c = const_i32_of(p.inputs[0]); b.is_affine && c) {
              res[p.output] = AffineStride::linear(b.stride * *c);
            }
            break;
          case IntOp::Shl:
            if (a.is_uniform() && b.is_uniform()) {
              res[p.output] = AffineStride::uniform();
            } else if (auto c = const_i32_of(p.inputs[1]); a.is_affine && c && *c >= 0 && *c < 31) {
              res[p.output] = AffineStride::linear(a.stride << *c);
            }
            break;
          default:
            if (a.is_uniform() && b.is_uniform()) res[p.output] = AffineStride::uniform();
            break;
        }
      } else if constexpr (std::is_same_v<T, CastOpNode>) {
        if (res[p.input].is_uniform()) res[p.output] = AffineStride::uniform();
      } else if constexpr (std::is_same_v<T, ElemOpNode>) {
        bool all_u = true;
        for (ValId in : p.inputs) {
          if (!res[in].is_uniform()) { all_u = false; break; }
        }
        if (all_u) res[p.output] = AffineStride::uniform();
      } else if constexpr (std::is_same_v<T, LoadOp>) {
        const bool guard_u =
            (p.mask_val == kInvalidVal || res[p.mask_val].is_uniform()) &&
            (p.coord_r == kInvalidVal || res[p.coord_r].is_uniform()) &&
            (p.coord_c == kInvalidVal || res[p.coord_c].is_uniform()) &&
            (p.bound_r == kInvalidVal || res[p.bound_r].is_uniform()) &&
            (p.bound_c == kInvalidVal || res[p.bound_c].is_uniform()) &&
            (p.pad_val == kInvalidVal || res[p.pad_val].is_uniform());
        if (guard_u) {
          if (p.offset_val != kInvalidVal) {
            if (res[p.offset_val].is_uniform()) res[p.output] = AffineStride::uniform();
          } else {
            int32_t st = target_dim < p.strides.size() ? p.strides[target_dim] : 0;
            if (st == 0) res[p.output] = AffineStride::uniform();
          }
        }
      } else if constexpr (std::is_same_v<T, ForOp>) {
        for (size_t i = 0; i < p.iter_args.size(); ++i) {
          res[p.iter_args[i]] = res[p.init_args[i]];
        }
        self(self, p.body);
        bool changed = false;
        for (OpId yid : ir.regions[p.body].ops) {
          const Op& yop = ir.ops[yid];
          if (!yop.erased && yop.is<YieldOp>()) {
            const auto& yp = yop.as<YieldOp>();
            for (size_t i = 0; i < yp.values.size() && i < p.iter_args.size(); ++i) {
              const AffineStride ys = res[yp.values[i]];
              const AffineStride is = res[p.iter_args[i]];
              if (ys.is_affine != is.is_affine || ys.stride != is.stride) {
                res[p.iter_args[i]] = AffineStride{};
                changed = true;
              }
            }
            break;
          }
        }
        if (changed) self(self, p.body);
        for (size_t i = 0; i < p.outputs.size() && i < p.iter_args.size(); ++i) {
          res[p.outputs[i]] = res[p.iter_args[i]];
        }
      }
    }, op.payload);
    }
  };

  visit_region(visit_region, rid);
  return res;
}

}  // namespace tileir
