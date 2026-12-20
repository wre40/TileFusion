export module tileir.ops.nn:helpers;

import std;
import tileir.graph.core;
import tileir.ir.expr;

export namespace tileir::nn {

inline uint32_t add_typed_param(IRBuilder& b, const GraphBuilder& gb, TensorId tid, bool is_write) {
  const auto& td = gb.graph().tensors[tid];
  const DType comp = DTypePolicy::compute_dtype(td.dtype);
  return b.add_param(td.name, td.shape, comp, is_write, td.dtype, comp != td.dtype);
}

inline int32_t normalize_axis(int32_t axis, size_t rank) noexcept {
  return axis < 0 ? static_cast<int32_t>(rank) + axis : axis;
}

struct AxisSplit {
  int32_t axis = 0;
  int32_t outer = 1;
  int32_t dim = 1;
  int32_t inner = 1;

  static AxisSplit from(const Shape& sh, int32_t raw_axis) noexcept {
    const int32_t rank = static_cast<int32_t>(sh.size());
    const int32_t ax = normalize_axis(raw_axis, sh.size());
    AxisSplit s{ax, 1, sh[ax], 1};
    for (int32_t i = 0; i < ax; ++i) s.outer *= sh[i];
    for (int32_t i = ax + 1; i < rank; ++i) s.inner *= sh[i];
    return s;
  }
};

struct Window2D {
  int32_t N = 0, C = 0, H = 0, W = 0;
  int32_t kh = 1, kw = 1, stride_h = 1, stride_w = 1, pad_h = 0, pad_w = 0;
  int32_t out_h = 0, out_w = 0;

  static Window2D from(const Shape& in_sh, int32_t kh, int32_t kw,
                       int32_t stride_h, int32_t stride_w,
                       int32_t pad_h, int32_t pad_w) noexcept {
    Window2D w{in_sh[0], in_sh[1], in_sh[2], in_sh[3], kh, kw, stride_h, stride_w, pad_h, pad_w, 0, 0};
    w.out_h = (w.H + 2 * pad_h - kh) / stride_h + 1;
    w.out_w = (w.W + 2 * pad_w - kw) / stride_w + 1;
    return w;
  }

  Shape out_shape() const noexcept { return Shape{N, C, out_h, out_w}; }
};

template <size_t K, typename BodyFn>
std::array<Expr, K> emit_window_2d(IRBuilder& b, const Window2D& w,
                                   Expr nc, Expr oh, Expr ow,
                                   std::array<Expr, K> init_state,
                                   BodyFn&& on_elem) {
  Expr base_nc = nc * (w.H * w.W);
  Expr oh_s = oh * w.stride_h - w.pad_h;
  Expr ow_s = ow * w.stride_w - w.pad_w;
  return for_loop<K>(
      b, 0, w.kh, 1, init_state,
      [&](Expr r, std::array<Expr, K> st_h) {
        Expr ih = oh_s + r;
        Expr row_ok = (ih >= 0) & (ih < w.H);
        Expr row_off = base_nc + ih * w.W;
        return for_loop<K>(
            b, 0, w.kw, 1, st_h,
            [&](Expr c, std::array<Expr, K> st_w) {
              Expr iw = ow_s + c;
              Expr valid = row_ok & (iw >= 0) & (iw < w.W);
              return on_elem(r, c, row_off + iw, valid, st_w);
            });
      });
}

}  // namespace tileir::nn
