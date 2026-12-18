#include "ttir_builder.hpp"

namespace tilefusion::host::detail::cuda {
namespace {

using std::format;
using std::size_t;
using std::string;

enum class Rank : std::uint8_t { scalar = 0, row = 1, col = 2, tile = 3 };

Rank promote(Rank a, Rank b) {
  return static_cast<Rank>(static_cast<std::uint8_t>(a) | static_cast<std::uint8_t>(b));
}

struct AxisVal {
  string name;       // Empty represents an unconstrained (always-true) i1 mask.
  Rank rank = Rank::scalar;
  bool is_i1 = false;
  bool is_lanes = false;  // True iff unclamped contiguous lanes_1d(len, axis, base).
  string base;            // Empty with is_lanes=true means base == 0.
  size_t len = 0;
};

struct WindowCoords {
  AxisVal pos, tap, ch;
};

// Lazy-rank coordinate algebra: keeps all indexing math in Scalar / 1D (Row or Col)
// until a row expression meets a column expression, preserving Triton's 16B AxisInfo.
struct AxisCtx {
  TtirBuilder& b;
  pce::Shape s;
  pce::Shape r1;
  pce::Shape c1;

  AxisCtx(TtirBuilder& builder, pce::Shape tile)
      : b(builder), s(tile), r1{std::bit_ceil(tile[0]), 1}, c1{1, std::bit_ceil(tile[1])} {}

  pce::Shape shape_of(Rank r) const {
    return r == Rank::row ? r1 : r == Rank::col ? c1 : s;
  }

  string type_of(Rank r, bool is_i1) const {
    const char* elem = is_i1 ? "i1" : "i32";
    return r == Rank::scalar ? string(elem) : ttir_type(shape_of(r), elem);
  }

  AxisVal scalar_const(std::int64_t v) const {
    return {b.put(format("arith.constant {} : i32", v)), Rank::scalar};
  }

  AxisVal const_at(std::int64_t v, Rank r) const {
    if (r == Rank::scalar) return scalar_const(v);
    return {b.iconst(v, shape_of(r)), r};
  }

  string materialize(const AxisVal& v, Rank target) const {
    if (v.rank == target) return v.name;
    const char* elem = v.is_i1 ? "i1" : "i32";
    if (v.rank == Rank::scalar) return b.splat(v.name, shape_of(target), elem);
    return b.expand({v.name, shape_of(v.rank)}, shape_of(target), elem);
  }

  AxisVal bin(std::string_view op, const AxisVal& x, const AxisVal& y, bool res_i1 = false) const {
    const Rank r = promote(x.rank, y.rank);
    const auto ty = type_of(r, x.is_i1);
    return {b.binary(op, materialize(x, r), materialize(y, r), ty), r, res_i1};
  }

  AxisVal add(const AxisVal& x, const AxisVal& y) const { return bin("arith.addi", x, y); }
  AxisVal sub(const AxisVal& x, const AxisVal& y) const { return bin("arith.subi", x, y); }

  AxisVal add_c(const AxisVal& x, std::int64_t c) const {
    return c == 0 ? x : add(x, const_at(c, x.rank));
  }
  AxisVal sub_c(const AxisVal& x, std::int64_t c) const {
    return c == 0 ? x : sub(x, const_at(c, x.rank));
  }
  AxisVal mul_c(const AxisVal& x, std::int64_t c) const {
    if (c == 1) return x;
    if (c == 0) return scalar_const(0);
    return bin("arith.muli", x, const_at(c, x.rank));
  }

  AxisVal cmp(std::string_view pred, const AxisVal& x, std::int64_t c) const {
    return bin(pred, x, const_at(c, x.rank), true);
  }

  AxisVal and_mask(const AxisVal& a, const AxisVal& y) const {
    if (a.name.empty()) return y;
    if (y.name.empty()) return a;
    return bin("arith.andi", a, y, true);
  }

  AxisVal select_zero(const AxisVal& cond, const AxisVal& v) const {
    if (cond.name.empty()) return v;
    const Rank r = promote(cond.rank, v.rank);
    const auto c = materialize(cond, r);
    const auto a = materialize(v, r);
    const auto z = const_at(0, r).name;
    if (r == Rank::scalar) return {b.put(format("arith.select {}, {}, {} : i32", c, a, z)), r};
    return {b.select(c, a, z, shape_of(r), "i32"), r};
  }

  // Exact tile-aligned division hoists quotient to Scalar and keeps remainder contiguous 1D.
  std::pair<AxisVal, AxisVal> divmod_c(const AxisVal& x, std::int64_t d) const {
    if (d <= 1) return {x, scalar_const(0)};
    if (x.is_lanes && (x.rank == Rank::row || x.rank == Rank::col) &&
        std::has_single_bit(x.len) && d % static_cast<std::int64_t>(x.len) == 0) {
      if (x.base.empty()) return {scalar_const(0), x};
      const auto ds = b.integer(static_cast<size_t>(d));
      const auto q = b.binary("arith.divui", x.base, ds, "i32");
      const auto rb = b.binary("arith.remui", x.base, ds, "i32");
      const size_t axis = x.rank == Rank::row ? 0 : 1;
      return {{q, Rank::scalar}, {b.lanes_1d(x.len, axis, rb), x.rank, false, true, rb, x.len}};
    }
    const auto dc = const_at(d, x.rank);
    return {bin("arith.divui", x, dc), bin("arith.remui", x, dc)};
  }

  std::pair<AxisVal, AxisVal> make_axis(size_t axis, size_t len, size_t logical,
                                        const string& base) const {
    const Rank rank = axis == 0 ? Rank::row : Rank::col;
    const auto raw_name = b.lanes_1d(len, axis, base);
    const bool exact = std::has_single_bit(len) && logical % len == 0;
    AxisVal raw{raw_name, rank, false, true, base, len};
    if (exact) return {raw, AxisVal{}};
    const auto mask = cmp("arith.cmpi slt,", raw, static_cast<std::int64_t>(logical));
    return {select_zero(mask, raw), mask};
  }
};

TtirValue emit_loaded(TtirBuilder& b, size_t tensor, pce::Shape s, const string& flat_i32,
                      const string& valid, float pad, bool use_i32) {
  const auto ptr = b.splat(format("%arg{}", tensor), s, "!tt.ptr<" + b.element + ">");
  string addr;
  if (use_i32) {
    addr = b.put(format("tt.addptr {}, {} : {}, {}", ptr, flat_i32,
                        b.pointer_type(s), ttir_type(s, "i32")));
  } else {
    const auto wide = ttir_type(s, "i64");
    const auto off = b.cast("arith.extui", flat_i32, ttir_type(s, "i32"), wide);
    addr = b.put(format("tt.addptr {}, {} : {}, {}", ptr, off, b.pointer_type(s), wide));
  }
  auto raw = valid.empty()
                 ? b.put(format("tt.load {} : {}", addr, b.pointer_type(s)))
                 : b.put(format("tt.load {}, {}, {} : {}", addr, valid,
                                b.constant(pad, s, b.element), b.pointer_type(s)));
  if (b.element == "f16") {
    auto ext = b.cast("arith.extf", raw, ttir_type(s, b.element), ttir_type(s));
    return {ext, s, raw};
  }
  return {raw, s};
}

AxisVal eval_modes_axis(const AxisCtx& ctx, std::span<const pce::AxisMode> modes, AxisVal x) {
  AxisVal acc{};
  auto accum = [&](AxisVal term) { acc = acc.name.empty() ? std::move(term) : ctx.add(acc, term); };
  if (modes.empty()) return ctx.scalar_const(0);
  for (size_t i = modes.size(); --i > 0;) {
    auto [q, rem] = ctx.divmod_c(x, modes[i].size);
    x = std::move(q);
    if (modes[i].stride != 0) accum(ctx.mul_c(rem, modes[i].stride));
  }
  if (modes[0].stride != 0) accum(ctx.mul_c(x, modes[0].stride));
  return acc.name.empty() ? ctx.scalar_const(0) : acc;
}

AxisVal strided_addr(const AxisCtx& ctx, const pce::StridedView& sv, const string& batch_coord,
                     pce::Shape logical, const AxisVal& r, const AxisVal& c) {
  AxisVal flat{};
  auto accum = [&](AxisVal term) { flat = flat.name.empty() ? std::move(term) : ctx.add(flat, term); };
  if (sv.has_batch() && !batch_coord.empty()) {
    const AxisVal b_val{batch_coord, Rank::scalar};
    if (sv.dense_batch) {
      accum(ctx.mul_c(b_val, static_cast<std::int64_t>(logical[0] * logical[1])));
    } else {
      accum(eval_modes_axis(ctx, sv.batch_modes(), b_val));
    }
  }
  if (sv.contiguous_plane) {
    accum(ctx.add(ctx.mul_c(r, static_cast<std::int64_t>(logical[1])), c));
  } else if (sv.coupled_rc) {
    const auto idx = ctx.add(ctx.mul_c(r, static_cast<std::int64_t>(logical[1])), c);
    accum(eval_modes_axis(ctx, sv.row_modes(), idx));
  } else {
    if (sv.n_row > 0) accum(eval_modes_axis(ctx, sv.row_modes(), r));
    if (sv.n_col > 0) accum(eval_modes_axis(ctx, sv.col_modes(), c));
  }
  return flat.name.empty() ? ctx.scalar_const(0) : flat;
}

WindowCoords unpack_window(const AxisCtx& ctx, pce::WindowLayout layout, const AxisVal& r,
                           const AxisVal& c, const string& k_scalar, std::int64_t channels) {
  switch (layout) {
    case pce::WindowLayout::pos_x_tap_ch: {
      auto [tap, ch] = ctx.divmod_c(c, channels);
      return {r, tap, ch};
    }
    case pce::WindowLayout::tap_ch_x_pos: {
      auto [tap, ch] = ctx.divmod_c(r, channels);
      return {c, tap, ch};
    }
    case pce::WindowLayout::tap_x_pos_ch: {
      auto [pos, ch] = ctx.divmod_c(c, channels);
      return {pos, r, ch};
    }
    case pce::WindowLayout::pos_x_ch_k_tap:
      return {r, {k_scalar, Rank::scalar}, c};
    case pce::WindowLayout::tap_x_ch_k_pos:
      return {{k_scalar, Rank::scalar}, r, c};
    case pce::WindowLayout::pos_ch_x_tap: {
      auto [pos, ch] = ctx.divmod_c(r, channels);
      return {pos, c, ch};
    }
  }
  std::unreachable();
}

std::pair<AxisVal, AxisVal> window_forward(const AxisCtx& ctx, const pce::WindowView& v,
                                           const WindowCoords& x, const AxisVal& in_bounds) {
  const auto [bi, lp] = v.batch > 1 ? ctx.divmod_c(x.pos, v.out_h * v.out_w)
                                    : std::pair{ctx.scalar_const(0), x.pos};
  const auto [oh, ow] = ctx.divmod_c(lp, v.out_w);
  const auto [kh, kw] = ctx.divmod_c(x.tap, v.kw);
  const auto ih = ctx.sub_c(ctx.add(ctx.mul_c(oh, v.stride), kh), v.pad);
  const auto iw = ctx.sub_c(ctx.add(ctx.mul_c(ow, v.stride), kw), v.pad);

  auto sp = ctx.cmp("arith.cmpi sge,", ih, 0);
  sp = ctx.and_mask(sp, ctx.cmp("arith.cmpi slt,", ih, v.h));
  sp = ctx.and_mask(sp, ctx.cmp("arith.cmpi sge,", iw, 0));
  sp = ctx.and_mask(sp, ctx.cmp("arith.cmpi slt,", iw, v.w));

  const auto sih = ctx.select_zero(sp, ih);
  const auto siw = ctx.select_zero(sp, iw);
  const auto sbi = v.batch > 1 ? ctx.select_zero(sp, bi) : ctx.scalar_const(0);
  const auto row = v.batch > 1 ? ctx.add(ctx.mul_c(sbi, v.h), sih) : sih;
  const auto pix = ctx.add(ctx.mul_c(row, v.w), siw);
  // x.ch is already in-bounds [0, v.channels); omitting select preserves 16B col contiguity.
  return {ctx.add(ctx.mul_c(pix, v.channels), x.ch), ctx.and_mask(in_bounds, sp)};
}

std::pair<AxisVal, AxisVal> window_inverse(const AxisCtx& ctx, const pce::WindowView& v,
                                           const WindowCoords& x, const AxisVal& in_bounds) {
  const auto [bi, lp] = v.batch > 1 ? ctx.divmod_c(x.pos, v.h * v.w)
                                    : std::pair{ctx.scalar_const(0), x.pos};
  const auto [ih, iw] = ctx.divmod_c(lp, v.w);
  const auto [kh, kw] = ctx.divmod_c(x.tap, v.kw);
  const auto hn = ctx.sub(ctx.add_c(ih, v.pad), kh);
  const auto wn = ctx.sub(ctx.add_c(iw, v.pad), kw);

  const auto nn = ctx.and_mask(ctx.cmp("arith.cmpi sge,", hn, 0), ctx.cmp("arith.cmpi sge,", wn, 0));
  const auto shn = ctx.select_zero(nn, hn);
  const auto swn = ctx.select_zero(nn, wn);
  const auto [oh, oh_rem] = ctx.divmod_c(shn, v.stride);
  const auto [ow, ow_rem] = ctx.divmod_c(swn, v.stride);

  auto sp = nn;
  if (v.stride > 1) {
    sp = ctx.and_mask(sp, ctx.cmp("arith.cmpi eq,", oh_rem, 0));
    sp = ctx.and_mask(sp, ctx.cmp("arith.cmpi eq,", ow_rem, 0));
  }
  sp = ctx.and_mask(sp, ctx.cmp("arith.cmpi slt,", oh, v.out_h));
  sp = ctx.and_mask(sp, ctx.cmp("arith.cmpi slt,", ow, v.out_w));

  const auto soh = ctx.select_zero(sp, oh);
  const auto sow = ctx.select_zero(sp, ow);
  const auto sbi = v.batch > 1 ? ctx.select_zero(sp, bi) : ctx.scalar_const(0);
  const auto row = v.batch > 1 ? ctx.add(ctx.mul_c(sbi, v.out_h), soh) : soh;
  const auto pix = ctx.add(ctx.mul_c(row, v.out_w), sow);
  auto flat = ctx.add(ctx.mul_c(pix, v.channels), x.ch);
  if (v.tap_stride) {
    flat = ctx.add(ctx.mul_c(flat, v.kh * v.kw), ctx.mul_c(x.tap, v.tap_stride));
  }
  return {flat, ctx.and_mask(in_bounds, sp)};
}

AxisVal untile_2d_addr(const AxisCtx& ctx, const pce::Untile2dView& v,
                       const AxisVal& r, const AxisVal& c) {
  const auto [bi, lr] = v.batch > 1 ? ctx.divmod_c(r, v.oh * v.ow)
                                    : std::pair{ctx.scalar_const(0), r};
  const auto [oh, ow] = ctx.divmod_c(lr, v.ow);
  const auto [th, th_r] = ctx.divmod_c(oh, v.m);
  const auto [tw, tw_r] = ctx.divmod_c(ow, v.m);
  const auto tap = ctx.add(ctx.mul_c(th_r, v.m), tw_r);
  const auto th_b = v.batch > 1 ? ctx.add(ctx.mul_c(bi, v.th), th) : th;
  const auto tile = ctx.add(ctx.mul_c(th_b, v.tw), tw);
  const auto row_off = ctx.add(ctx.mul_c(tap, v.batch * v.th * v.tw * v.cout),
                               ctx.mul_c(tile, v.cout));
  return ctx.add(row_off, c);
}

}  // namespace

TtirValue lower_view_load(TtirBuilder& b, const ViewLoad& req) {
  const AxisCtx ctx(b, req.tile);
  const auto [r, in_r] = ctx.make_axis(0, req.tile[0], req.logical[0], req.row_base);
  const auto [c, in_c] = ctx.make_axis(1, req.tile[1], req.logical[1], req.col_base);
  const auto in_bounds = ctx.and_mask(in_r, in_c);

  AxisVal flat, valid = in_bounds;
  if (const auto* sv = std::get_if<pce::StridedView>(&req.view)) {
    flat = strided_addr(ctx, *sv, req.batch_coord, req.logical, r, c);
  } else if (const auto* wv = std::get_if<pce::WindowView>(&req.view)) {
    const auto coords = unpack_window(ctx, wv->layout, r, c, req.k_coord, wv->channels);
    std::tie(flat, valid) = wv->inverse ? window_inverse(ctx, *wv, coords, in_bounds)
                                        : window_forward(ctx, *wv, coords, in_bounds);
  } else if (const auto* uv = std::get_if<pce::Untile2dView>(&req.view)) {
    flat = untile_2d_addr(ctx, *uv, r, c);
  } else {
    throw std::invalid_argument("CUDA: unsupported slice view");
  }
  const auto span = pce::view_source_span(req.view, req.logical);
  const bool use_i32 = span <= static_cast<size_t>(std::numeric_limits<int>::max());
  const string flat_2d = ctx.materialize(flat, Rank::tile);
  const string valid_2d = valid.name.empty() ? string{} : ctx.materialize(valid, Rank::tile);
  return emit_loaded(b, req.tensor, req.tile, flat_2d, valid_2d, req.pad, use_i32);
}

}  // namespace tilefusion::host::detail::cuda
