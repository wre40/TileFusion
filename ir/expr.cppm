export module tileir.ir.expr;

import std;
export import tileir.ir.builder;

export namespace tileir {

// Zero-overhead C++23 expression handle over IRBuilder for writing clean TileIR kernels.
struct Expr {
  IRBuilder* b = nullptr;
  ValId id = kInvalidVal;

  DType dtype() const noexcept { return b->ir().values[id].type.dtype; }
  bool is_i32() const noexcept { return dtype_is_int(dtype()); }
  operator ValId() const noexcept { return id; }
};

inline Expr expr(IRBuilder& b, ValId v) noexcept { return Expr{&b, v}; }
inline Expr idx(IRBuilder& b, int32_t dim, int32_t scale = 1) { return {&b, b.emit_index(dim, scale)}; }
inline Expr f32(IRBuilder& b, float v) { return {&b, b.emit_const_f32(v)}; }
inline Expr index_c(IRBuilder& b, int32_t v) { return {&b, b.emit_const_index(v)}; }
inline Expr i32(IRBuilder& b, int32_t v) { return {&b, b.emit_const_i32(v)}; }
inline Expr int_lit(Expr peer, int32_t v) {
  return (peer.dtype() == DType::Index) ? index_c(*peer.b, v) : i32(*peer.b, v);
}
inline Expr scalar_f32(IRBuilder& b, int32_t sid) { return {&b, b.emit_scalar_f32(sid)}; }
inline Expr scalar_i32(IRBuilder& b, int32_t sid) { return {&b, b.emit_scalar_i32(sid)}; }
inline Expr f32_tile(IRBuilder& b, float v, Shape sh) { return {&b, b.emit_const_f32_tile(v, sh)}; }
inline Expr i32_tile(IRBuilder& b, int32_t v, Shape sh) { return {&b, b.emit_const_i32_tile(v, sh)}; }
inline Expr iota_tile(IRBuilder& b, Shape sh, int32_t step_r, int32_t step_c, int32_t base = 0) {
  return {&b, b.emit_iota_tile_2d(sh, step_r, step_c, base)};
}

// --- Operators (auto-dispatched by F32 vs I32) ---

inline Expr operator-(Expr a) {
  return a.is_i32() ? Expr{a.b, a.b->emit_int_elem(IntOp::Sub, int_lit(a, 0).id, a.id)}
                    : Expr{a.b, a.b->emit_elem(ElemOp::Neg, a.id)};
}

inline Expr operator+(Expr a, Expr b) {
  return a.is_i32() ? Expr{a.b, a.b->emit_int_elem(IntOp::Add, a.id, b.id)}
                    : Expr{a.b, a.b->emit_elem(ElemOp::Add, a.id, b.id)};
}
inline Expr operator-(Expr a, Expr b) {
  return a.is_i32() ? Expr{a.b, a.b->emit_int_elem(IntOp::Sub, a.id, b.id)}
                    : Expr{a.b, a.b->emit_elem(ElemOp::Sub, a.id, b.id)};
}
inline Expr operator*(Expr a, Expr b) {
  return a.is_i32() ? Expr{a.b, a.b->emit_int_elem(IntOp::Mul, a.id, b.id)}
                    : Expr{a.b, a.b->emit_elem(ElemOp::Mul, a.id, b.id)};
}
inline Expr operator/(Expr a, Expr b) {
  return a.is_i32() ? Expr{a.b, a.b->emit_int_elem(IntOp::Div, a.id, b.id)}
                    : Expr{a.b, a.b->emit_elem(ElemOp::Div, a.id, b.id)};
}
inline Expr operator%(Expr a, Expr b) { return {a.b, a.b->emit_int_elem(IntOp::Mod, a.id, b.id)}; }
inline Expr operator&(Expr a, Expr b) { return {a.b, a.b->emit_int_elem(IntOp::And, a.id, b.id)}; }
inline Expr operator|(Expr a, Expr b) { return {a.b, a.b->emit_int_elem(IntOp::Or, a.id, b.id)}; }
inline Expr operator^(Expr a, Expr b) { return {a.b, a.b->emit_int_elem(IntOp::Xor, a.id, b.id)}; }
inline Expr operator<<(Expr a, Expr b) { return {a.b, a.b->emit_int_elem(IntOp::Shl, a.id, b.id)}; }
inline Expr operator>>(Expr a, Expr b) { return {a.b, a.b->emit_int_elem(IntOp::Shr, a.id, b.id)}; }

inline Expr operator<(Expr a, Expr b) {
  return a.is_i32() ? Expr{a.b, a.b->emit_int_elem(IntOp::CmpLt, a.id, b.id)}
                    : Expr{a.b, a.b->emit_elem(ElemOp::CmpLt, a.id, b.id)};
}
inline Expr operator<=(Expr a, Expr b) { return {a.b, a.b->emit_int_elem(IntOp::CmpLe, a.id, b.id)}; }
inline Expr operator>(Expr a, Expr b) {
  return a.is_i32() ? Expr{a.b, a.b->emit_int_elem(IntOp::CmpGt, a.id, b.id)}
                    : Expr{a.b, a.b->emit_elem(ElemOp::CmpGt, a.id, b.id)};
}
inline Expr operator>=(Expr a, Expr b) {
  return {a.b, a.b->emit_int_elem(IntOp::CmpGe, a.id, b.id)};
}
inline Expr operator==(Expr a, Expr b) {
  return a.is_i32() ? Expr{a.b, a.b->emit_int_elem(IntOp::CmpEq, a.id, b.id)}
                    : Expr{a.b, a.b->emit_elem(ElemOp::CmpEq, a.id, b.id)};
}

// Scalar literal promotions (float / int32_t on either side)
inline Expr operator+(Expr a, float c) { return a + f32(*a.b, c); }
inline Expr operator+(float c, Expr a) { return f32(*a.b, c) + a; }
inline Expr operator-(Expr a, float c) { return a - f32(*a.b, c); }
inline Expr operator-(float c, Expr a) { return f32(*a.b, c) - a; }
inline Expr operator*(Expr a, float c) { return a * f32(*a.b, c); }
inline Expr operator*(float c, Expr a) { return f32(*a.b, c) * a; }
inline Expr operator/(Expr a, float c) { return a / f32(*a.b, c); }
inline Expr operator/(float c, Expr a) { return f32(*a.b, c) / a; }
inline Expr operator<(Expr a, float c) { return a < f32(*a.b, c); }
inline Expr operator>(Expr a, float c) { return a > f32(*a.b, c); }

inline Expr operator+(Expr a, int32_t c) { return a + int_lit(a, c); }
inline Expr operator+(int32_t c, Expr a) { return int_lit(a, c) + a; }
inline Expr operator-(Expr a, int32_t c) { return a - int_lit(a, c); }
inline Expr operator-(int32_t c, Expr a) { return int_lit(a, c) - a; }
inline Expr operator*(Expr a, int32_t c) { return a * int_lit(a, c); }
inline Expr operator*(int32_t c, Expr a) { return int_lit(a, c) * a; }
inline Expr operator/(Expr a, int32_t c) { return a / int_lit(a, c); }
inline Expr operator%(Expr a, int32_t c) { return a % int_lit(a, c); }
inline Expr operator<<(Expr a, int32_t c) { return a << int_lit(a, c); }
inline Expr operator>>(Expr a, int32_t c) { return a >> int_lit(a, c); }
inline Expr operator<(Expr a, int32_t c) { return a < int_lit(a, c); }
inline Expr operator<=(Expr a, int32_t c) { return a <= int_lit(a, c); }
inline Expr operator>(Expr a, int32_t c) { return a > int_lit(a, c); }
inline Expr operator>=(Expr a, int32_t c) { return a >= int_lit(a, c); }

// --- Math, cast, tile reduce & dot helpers ---

inline Expr max(Expr a, Expr b) {
  return a.is_i32() ? Expr{a.b, a.b->emit_int_elem(IntOp::Max, a.id, b.id)}
                    : Expr{a.b, a.b->emit_elem(ElemOp::Max, a.id, b.id)};
}
inline Expr min(Expr a, Expr b) {
  return a.is_i32() ? Expr{a.b, a.b->emit_int_elem(IntOp::Min, a.id, b.id)}
                    : Expr{a.b, a.b->emit_elem(ElemOp::Min, a.id, b.id)};
}
inline Expr max(Expr a, float c) { return max(a, f32(*a.b, c)); }
inline Expr min(Expr a, float c) { return min(a, f32(*a.b, c)); }
inline Expr max(Expr a, int32_t c) { return max(a, int_lit(a, c)); }
inline Expr min(Expr a, int32_t c) { return min(a, int_lit(a, c)); }

inline Expr abs(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Abs, a.id)}; }
inline Expr sqrt(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Sqrt, a.id)}; }
inline Expr floor(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Floor, a.id)}; }
inline Expr rsqrt(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Rsqrt, a.id)}; }
inline Expr exp(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Exp, a.id)}; }
inline Expr exp2(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Exp2, a.id)}; }
inline Expr log(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Log, a.id)}; }
inline Expr log2(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Log2, a.id)}; }
inline Expr sin(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Sin, a.id)}; }
inline Expr cos(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Cos, a.id)}; }
inline Expr tanh(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Tanh, a.id)}; }
inline Expr erf(Expr a) { return {a.b, a.b->emit_elem(ElemOp::Erf, a.id)}; }
inline Expr select(Expr cond, Expr t, Expr f) {
  if (t.is_i32()) {
    ValId mask = cond.is_i32() ? cond.id : cond.b->emit_cast(CastOp::BitCast, cond.id, DType::I32);
    return {cond.b, cond.b->emit_int_elem(IntOp::Select, mask, t.id, f.id)};
  }
  ValId mask = cond.is_i32() ? cond.b->emit_cast(CastOp::BitCast, cond.id, DType::F32) : cond.id;
  return {cond.b, cond.b->emit_elem(ElemOp::Select, mask, t.id, f.id)};
}
inline Expr select(Expr cond, float t, Expr f) { return select(cond, f32(*cond.b, t), f); }
inline Expr select(Expr cond, Expr t, float f) { return select(cond, t, f32(*cond.b, f)); }
inline Expr select(Expr cond, float t, float f) { return select(cond, f32(*cond.b, t), f32(*cond.b, f)); }
inline Expr select(Expr cond, int32_t t, Expr f) { return select(cond, i32(*cond.b, t), f); }
inline Expr select(Expr cond, Expr t, int32_t f) { return select(cond, t, i32(*cond.b, f)); }
inline Expr eq(Expr a, Expr b) { return {a.b, a.b->emit_elem(ElemOp::CmpEq, a.id, b.id)}; }

inline Expr to_f32(Expr a) { return {a.b, a.b->emit_cast(CastOp::SiToFp, a.id, DType::F32)}; }
inline Expr to_i32(Expr a) { return {a.b, a.b->emit_cast(CastOp::FpToSi, a.id, DType::I32)}; }
inline Expr to_i32_round(Expr a) { return {a.b, a.b->emit_cast(CastOp::FpToSiRound, a.id, DType::I32)}; }
inline Expr bitcast_i32(Expr a) { return {a.b, a.b->emit_cast(CastOp::BitCast, a.id, DType::I32)}; }
inline Expr bitcast_f32(Expr a) { return {a.b, a.b->emit_cast(CastOp::BitCast, a.id, DType::F32)}; }

inline Expr reduce_sum(Expr a, int32_t axis = -1) {
  return {a.b, a.b->emit_tile_reduce(ReduceOp::Sum, a.id, axis)};
}
inline Expr reduce_max(Expr a, int32_t axis = -1) {
  return {a.b, a.b->emit_tile_reduce(ReduceOp::Max, a.id, axis)};
}
inline Expr dot(Expr a, Expr b, bool trans_a = false, bool trans_b = false) {
  return {a.b, a.b->emit_tile_dot(a.id, b.id, kInvalidVal, trans_a, trans_b)};
}
inline Expr dot(Expr a, Expr b, Expr acc, bool trans_a = false, bool trans_b = false) {
  return {a.b, a.b->emit_tile_dot(a.id, b.id, acc.id, trans_a, trans_b)};
}

// --- Memory & structured loop helpers ---

inline Expr load(IRBuilder& b, uint32_t p, Strides strides = {1}) {
  return {&b, b.emit_load(p, strides)};
}
inline Expr load_at(IRBuilder& b, uint32_t p, Expr off) {
  return {&b, b.emit_load_at(p, off.id)};
}
inline Expr load_at_masked(IRBuilder& b, uint32_t p, Expr off, Expr mask, Expr pad) {
  return {&b, b.emit_load_at(p, off.id, mask.id, pad.id)};
}
inline Expr load_tile_2d(IRBuilder& b, uint32_t p, Expr off, Shape sh, Strides strides,
                         Expr cr, Expr cc, Expr br, Expr bc, float pad = 0.0f) {
  return {&b, b.emit_load_tile_2d(p, off.id, sh, strides, cr.id, cc.id, br.id, bc.id,
                                  b.emit_const_f32(pad))};
}
inline void store(IRBuilder& b, uint32_t p, Expr v, Strides strides = {1}) {
  b.emit_store(p, v.id, strides);
}
inline void store_at(IRBuilder& b, uint32_t p, Expr off, Expr v) {
  b.emit_store_at(p, off.id, v.id);
}
inline void atomic_add(IRBuilder& b, uint32_t p, Expr off, Expr v) {
  b.emit_atomic_add(p, off.id, v.id);
}
inline void atomic_add_masked(IRBuilder& b, uint32_t p, Expr off, Expr v, Expr mask) {
  b.emit_atomic_add(p, off.id, v.id, mask.id);
}
inline void atomic_rmw_masked(IRBuilder& b, AtomicOp op, uint32_t p, Expr off, Expr v, Expr mask) {
  b.emit_atomic_rmw(op, p, off.id, v.id, mask.id);
}
inline void store_tile_2d(IRBuilder& b, uint32_t p, Expr off, Expr v, Shape sh,
                          Strides strides, Expr cr, Expr cc, Expr br, Expr bc) {
  b.emit_store_tile_2d(p, off.id, v.id, sh, strides, cr.id, cc.id, br.id, bc.id);
}

namespace detail {

inline int32_t enclosing_index_count(IRBuilder& b) {
  const KernelIR& ir = b.ir();
  int32_t count = 0;
  for (RegionId r = b.current_region(); r != kInvalidRegion && r < ir.regions.size();
       r = ir.regions[r].parent) {
    RegionId pr = ir.regions[r].parent;
    if (pr == kInvalidRegion) break;
    for (OpId oid : ir.regions[pr].ops) {
      const Op& op = ir.ops[oid];
      if (op.erased) continue;
      if (op.is<MapOp>() && op.as<MapOp>().body == r) {
        count += static_cast<int32_t>(op.as<MapOp>().grid.size());
      } else if (op.is<ForOp>() && op.as<ForOp>().body == r) {
        ++count;
      }
    }
  }
  return count;
}

template <size_t N, typename UbT, typename Fn>
std::array<Expr, N> for_loop_impl(IRBuilder& b, int32_t lb, UbT ub, int32_t step,
                                  const std::array<Expr, N>& init, Fn&& body) {
  const int32_t iv_dim = enclosing_index_count(b);
  SmallVec<ValId, 4> init_ids;
  for (size_t i = 0; i < N; ++i) init_ids.push_back(init[i].id);
  ForHandle h = [&]() {
    if constexpr (std::is_same_v<UbT, Expr>) return b.begin_for(lb, ub.id, step, init_ids);
    else return b.begin_for(lb, ub, step, init_ids);
  }();
  std::array<Expr, N> iter_exprs{};
  for (size_t i = 0; i < N; ++i) iter_exprs[i] = Expr{&b, h.iter_args[i]};
  Expr iv{&b, b.emit_index(iv_dim)};
  if constexpr (N == 0) {
    body(iv);
  } else {
    std::array<Expr, N> next = body(iv, iter_exprs);
    SmallVec<ValId, 4> yield_ids;
    for (size_t i = 0; i < N; ++i) yield_ids.push_back(next[i].id);
    b.emit_yield(yield_ids);
  }
  b.end_for();
  std::array<Expr, N> outs{};
  for (size_t i = 0; i < N; ++i) outs[i] = Expr{&b, h.outputs[i]};
  return outs;
}

}  // namespace detail

template <size_t N, typename Fn>
std::array<Expr, N> for_loop(IRBuilder& b, int32_t lb, int32_t ub, int32_t step,
                             const std::array<Expr, N>& init, Fn&& body) {
  return detail::for_loop_impl(b, lb, ub, step, init, std::forward<Fn>(body));
}

template <size_t N, typename Fn>
std::array<Expr, N> for_loop(IRBuilder& b, int32_t lb, Expr ub, int32_t step,
                             const std::array<Expr, N>& init, Fn&& body) {
  return detail::for_loop_impl(b, lb, ub, step, init, std::forward<Fn>(body));
}

template <typename Fn>
void for_loop(IRBuilder& b, int32_t lb, int32_t ub, int32_t step, Fn&& body) {
  (void)detail::for_loop_impl<0>(b, lb, ub, step, std::array<Expr, 0>{}, std::forward<Fn>(body));
}

template <typename Fn>
void for_loop(IRBuilder& b, int32_t lb, Expr ub, int32_t step, Fn&& body) {
  (void)detail::for_loop_impl<0>(b, lb, ub, step, std::array<Expr, 0>{}, std::forward<Fn>(body));
}

}  // namespace tileir
