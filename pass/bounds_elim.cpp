module tileir.pass;

import std;

namespace tileir {

namespace {

struct Interval {
  int64_t lo = 0;
  int64_t hi = 0;
  bool known = false;
};

constexpr bool fits_i32(int64_t v) noexcept {
  return v >= std::numeric_limits<int32_t>::min() &&
         v <= std::numeric_limits<int32_t>::max();
}

Interval eval_int_interval(IntOp op, Interval l, Interval r) noexcept {
  if (!l.known || !r.known) return {};
  int64_t lo = 0, hi = 0;
  switch (op) {
    case IntOp::Add:
      lo = l.lo + r.lo;
      hi = l.hi + r.hi;
      break;
    case IntOp::Sub:
      lo = l.lo - r.hi;
      hi = l.hi - r.lo;
      break;
    case IntOp::Mul: {
      int64_t p0 = l.lo * r.lo;
      int64_t p1 = l.lo * r.hi;
      int64_t p2 = l.hi * r.lo;
      int64_t p3 = l.hi * r.hi;
      lo = std::min({p0, p1, p2, p3});
      hi = std::max({p0, p1, p2, p3});
      break;
    }
    case IntOp::Div:
      if (l.lo < 0 || r.lo <= 0) return {};
      lo = l.lo / r.hi;
      hi = l.hi / r.lo;
      break;
    case IntOp::Mod:
      if (l.lo < 0 || r.lo <= 0 || r.lo != r.hi) return {};
      lo = 0;
      hi = r.hi - 1;
      break;
    case IntOp::Min:
      lo = std::min(l.lo, r.lo);
      hi = std::min(l.hi, r.hi);
      break;
    case IntOp::Max:
      lo = std::max(l.lo, r.lo);
      hi = std::max(l.hi, r.hi);
      break;
    case IntOp::Shl:
      if (l.lo < 0 || r.lo < 0 || r.hi > 30) return {};
      lo = l.lo << r.lo;
      hi = l.hi << r.hi;
      break;
    case IntOp::Shr:
      if (l.lo < 0 || r.lo < 0 || r.hi > 30) return {};
      lo = l.lo >> r.hi;
      hi = l.hi >> r.lo;
      break;
    default:
      return {};
  }
  if (!fits_i32(lo) || !fits_i32(hi) || lo > hi) return {};
  return Interval{lo, hi, true};
}

class BoundsElimPass final : public IKernelPass {
 public:
  std::string_view name() const noexcept override { return "bounds-elim"; }

  Result<PassResult> run(KernelIR& ir, AnalysisManager&) override {
    std::vector<Interval> range(ir.values.size());
    std::vector<Interval> loop_stack;
    loop_stack.reserve(8);
    bool changed = false;

    auto dim_inbounds = [&](ValId coord_v, ValId bound_v, int32_t tile_dim) -> bool {
      if (coord_v >= range.size() || bound_v >= range.size()) return false;
      const Interval& c = range[coord_v];
      const Interval& b = range[bound_v];
      if (!c.known || !b.known) return false;
      return c.lo >= 0 && (c.hi + static_cast<int64_t>(tile_dim)) <= b.lo;
    };
    auto dim_inbounds_static = [&](ValId coord_v, int32_t bound_val, int32_t tile_dim) -> bool {
      if (coord_v >= range.size()) return false;
      const Interval& c = range[coord_v];
      if (!c.known) return false;
      return c.lo >= 0 && (c.hi + static_cast<int64_t>(tile_dim)) <= static_cast<int64_t>(bound_val);
    };

    auto walk = [&](auto& self, RegionId rid) -> void {
      if (rid >= ir.regions.size()) return;
      for (OpId oid : ir.regions[rid].ops) {
        Op& op = ir.ops[oid];
        if (op.erased) continue;

        if (op.is<ConstI32Op>()) {
          const auto& p = op.as<ConstI32Op>();
          if (p.scalar_idx < 0 && p.tile_shape.empty() && p.output < range.size()) {
            range[p.output] = Interval{p.value, p.value, true};
          }
        } else if (op.is<IndexOp>()) {
          const auto& p = op.as<IndexOp>();
          if (p.dim_idx >= 0 && static_cast<size_t>(p.dim_idx) < loop_stack.size() &&
              p.output < range.size()) {
            Interval iv = loop_stack[static_cast<size_t>(p.dim_idx)];
            if (iv.known && p.scale != 1) {
              iv = eval_int_interval(IntOp::Mul, iv, Interval{p.scale, p.scale, true});
            }
            range[p.output] = iv;
          }
        } else if (op.is<IntElemOpNode>()) {
          const auto& p = op.as<IntElemOpNode>();
          if (p.inputs.size() == 2 && p.output < range.size() &&
              p.inputs[0] < range.size() && p.inputs[1] < range.size()) {
            range[p.output] = eval_int_interval(p.op, range[p.inputs[0]], range[p.inputs[1]]);
          }
        } else if (op.is<LoadOp>()) {
          auto& p = op.as<LoadOp>();
          const int32_t tr = (p.tile_shape.size() == 2) ? p.tile_shape[0] : 1;
          const int32_t tc = (p.tile_shape.size() == 2) ? p.tile_shape[1] : 1;
          const bool ok_ssa = (p.bound_r != kInvalidVal && p.bound_c != kInvalidVal &&
                               dim_inbounds(p.coord_r, p.bound_r, tr) &&
                               dim_inbounds(p.coord_c, p.bound_c, tc));
          const bool ok_static = (p.static_bound_r > 0 && p.static_bound_c > 0 &&
                                  dim_inbounds_static(p.coord_r, p.static_bound_r, tr) &&
                                  dim_inbounds_static(p.coord_c, p.static_bound_c, tc));
          if (ok_ssa || ok_static) {
            if (!p.coord_addr) { p.coord_r = kInvalidVal; p.coord_c = kInvalidVal; }
            p.bound_r = kInvalidVal;
            p.bound_c = kInvalidVal;
            p.static_bound_r = -1;
            p.static_bound_c = -1;
            if (p.mask_val == kInvalidVal) p.pad_val = kInvalidVal;
            changed = true;
          }
        } else if (op.is<StoreOp>()) {
          auto& p = op.as<StoreOp>();
          const int32_t tr = (p.tile_shape.size() == 2) ? p.tile_shape[0] : 1;
          const int32_t tc = (p.tile_shape.size() == 2) ? p.tile_shape[1] : 1;
          const bool ok_ssa = (p.bound_r != kInvalidVal && p.bound_c != kInvalidVal &&
                               dim_inbounds(p.coord_r, p.bound_r, tr) &&
                               dim_inbounds(p.coord_c, p.bound_c, tc));
          const bool ok_static = (p.static_bound_r > 0 && p.static_bound_c > 0 &&
                                  dim_inbounds_static(p.coord_r, p.static_bound_r, tr) &&
                                  dim_inbounds_static(p.coord_c, p.static_bound_c, tc));
          if (ok_ssa || ok_static) {
            if (!p.coord_addr) { p.coord_r = kInvalidVal; p.coord_c = kInvalidVal; }
            p.bound_r = kInvalidVal;
            p.bound_c = kInvalidVal;
            p.static_bound_r = -1;
            p.static_bound_c = -1;
            changed = true;
          }
        } else if (op.is<MapOp>()) {
          const auto& p = op.as<MapOp>();
          const size_t saved = loop_stack.size();
          for (const DimSpec& d : p.grid) {
            if (!d.is_symbolic() && d.max_val > 0) {
              loop_stack.push_back(Interval{0, static_cast<int64_t>(d.max_val) - 1, true});
            } else {
              loop_stack.push_back(Interval{});
            }
          }
          self(self, p.body);
          loop_stack.resize(saved);
        } else if (op.is<ForOp>()) {
          const auto& p = op.as<ForOp>();
          Interval iv{};
          if (p.step > 0) {
            if (p.ub_val == kInvalidVal && p.ub > p.lb) {
              int64_t last = static_cast<int64_t>(p.lb) +
                             ((static_cast<int64_t>(p.ub) - 1 - p.lb) / p.step) * p.step;
              iv = Interval{p.lb, last, true};
            } else if (p.ub_val != kInvalidVal && p.ub_val < range.size() &&
                       range[p.ub_val].known && range[p.ub_val].hi > p.lb) {
              int64_t last = static_cast<int64_t>(p.lb) +
                             ((range[p.ub_val].hi - 1 - p.lb) / p.step) * p.step;
              iv = Interval{p.lb, last, true};
            }
          }
          loop_stack.push_back(iv);
          self(self, p.body);
          loop_stack.pop_back();
        }
      }
    };

    walk(walk, ir.root_region);
    return PassResult{changed};
  }
};

}  // namespace

std::unique_ptr<IKernelPass> make_bounds_elim_pass() {
  return std::make_unique<BoundsElimPass>();
}

}  // namespace tileir
