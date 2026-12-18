export module tilefusion.pce.view;
import std;

export namespace tilefusion::pce {

struct AxisMode {
  std::int64_t size = 1;    // Logical extent (> 0).
  std::int64_t stride = 0;  // Physical element stride (0 = broadcast).
  auto operator<=>(const AxisMode&) const = default;
};

// Pure affine/strided virtual-to-physical index mapping (no OOB padding):
//   batch_off(b) + plane_off(r, c)
// - dense_batch==true (with n_batch==0): batch_off = b * (virtual_rows * virtual_cols).
// - n_batch > 0: batch_off = eval_modes(batch_modes(), b).
// - contiguous_plane==true: plane_off = r * virtual_cols + c.
// - coupled_rc==false: plane_off = eval_modes(row_modes(), r) + eval_modes(col_modes(), c).
// - coupled_rc==true:  plane_off = eval_modes(row_modes(), r * virtual_cols + c).
struct StridedView {
  static constexpr std::size_t kMaxModes = 8;

  std::array<AxisMode, kMaxModes> modes{};
  std::uint8_t n_batch = 0;
  std::uint8_t n_row = 0;
  std::uint8_t n_col = 0;
  bool coupled_rc = false;
  bool contiguous_plane = false;
  bool dense_batch = false;
  std::int64_t source_span = 0;  // Physical source element count (0 when symbolic dense_batch).

  auto operator<=>(const StridedView&) const = default;

  [[nodiscard]] std::span<const AxisMode> batch_modes() const noexcept {
    return {modes.data(), n_batch};
  }
  [[nodiscard]] std::span<const AxisMode> row_modes() const noexcept {
    return {modes.data() + n_batch, n_row};
  }
  [[nodiscard]] std::span<const AxisMode> col_modes() const noexcept {
    return {modes.data() + n_batch + n_row, n_col};
  }
  [[nodiscard]] bool has_batch() const noexcept { return dense_batch || n_batch > 0; }

  static StridedView dense_batched() {
    StridedView v{};
    v.contiguous_plane = true;
    v.dense_batch = true;
    return v;
  }

  static StridedView batched(std::int64_t batch, std::int64_t rows, std::int64_t cols) {
    StridedView v{};
    v.modes[0] = {batch, rows * cols};
    v.n_batch = 1;
    v.contiguous_plane = true;
    v.source_span = batch * rows * cols;
    return v;
  }

  static StridedView gqa_batched(std::int64_t batch_kv, std::int64_t group,
                                 std::int64_t rows, std::int64_t cols) {
    if (group <= 1) return batched(batch_kv, rows, cols);
    StridedView v{};
    v.modes[0] = {batch_kv, rows * cols};
    v.modes[1] = {group, 0};
    v.n_batch = 2;
    v.contiguous_plane = true;
    v.source_span = batch_kv * rows * cols;
    return v;
  }

  static StridedView transpose_3d(std::int64_t taps, std::int64_t cin, std::int64_t cout) {
    StridedView v{};
    v.modes[0] = {taps, cin * cout};
    v.modes[1] = {cout, 1};
    v.modes[2] = {cin, cout};
    v.n_row = 2;
    v.n_col = 1;
    v.source_span = taps * cin * cout;
    return v;
  }

  // Factor an arbitrary N-D permuted/strided mode list (outermost-first) onto [rows, out_cols].
  static StridedView from_nd(std::span<const AxisMode> raw_modes, std::int64_t out_cols,
                             std::int64_t span) {
    std::array<AxisMode, kMaxModes> clean{};
    std::uint8_t n = 0;
    for (const auto& m : raw_modes) {
      if (m.size <= 1) continue;
      if (n > 0 && clean[n - 1].stride == m.size * m.stride) {
        clean[n - 1].size *= m.size;
        clean[n - 1].stride = m.stride;
      } else {
        if (n >= kMaxModes) throw std::invalid_argument("StridedView exceeds kMaxModes");
        clean[n++] = m;
      }
    }
    StridedView v{};
    v.source_span = span;
    if (n == 0) return v;

    // Split cleanly into row_modes and col_modes whenever a suffix product matches out_cols.
    std::int64_t suffix = 1;
    std::uint8_t split = n;
    for (std::uint8_t i = n; i-- > 0;) {
      if (suffix == out_cols) { split = i + 1; break; }
      if (suffix > out_cols) break;
      suffix *= clean[i].size;
      if (suffix == out_cols) { split = i; break; }
    }
    if (suffix == out_cols) {
      for (std::uint8_t i = 0; i < n; ++i) v.modes[i] = clean[i];
      v.n_row = split;
      v.n_col = static_cast<std::uint8_t>(n - split);
      v.coupled_rc = false;
      return v;
    }
    // Check if out_cols divides cleanly into the innermost mode.
    if (out_cols > 0 && clean[n - 1].size % out_cols == 0 && n < kMaxModes) {
      const std::int64_t outer_part = clean[n - 1].size / out_cols;
      for (std::uint8_t i = 0; i + 1 < n; ++i) v.modes[i] = clean[i];
      v.modes[n - 1] = {outer_part, clean[n - 1].stride * out_cols};
      v.modes[n] = {out_cols, clean[n - 1].stride};
      v.n_row = n;
      v.n_col = 1;
      v.coupled_rc = false;
      return v;
    }
    for (std::uint8_t i = 0; i < n; ++i) v.modes[i] = clean[i];
    v.n_row = n;
    v.n_col = 0;
    v.coupled_rc = true;
    return v;
  }
};

// Orthogonal binding of logical sliding-window triple (pos, tap, ch) onto 2D tile (r, c, k).
enum class WindowLayout : std::uint8_t {
  pos_x_tap_ch,    // [pos, tap*C + ch]
  tap_ch_x_pos,    // [tap*C + ch, pos]
  tap_x_pos_ch,    // [tap, pos*C + ch]
  pos_x_ch_k_tap,  // [pos, ch], k = tap
  tap_x_ch_k_pos,  // [tap, ch], k = pos
  pos_ch_x_tap,    // [pos*C + ch, tap]
};

struct WindowView {
  WindowLayout layout = WindowLayout::pos_x_tap_ch;
  bool inverse = false;  // false = forward im2col/pool gather, true = inverse (bwd_input/fold).
  std::int64_t h = 0, w = 0, out_h = 0, out_w = 0;
  std::int64_t kh = 0, kw = 0, stride = 1, pad = 0;
  std::int64_t channels = 0, batch = 1;
  std::int64_t tap_stride = 0;  // 0 = standard NHWC; 1 = unfolded [..., kh*kw] (spatial_fold).
  auto operator<=>(const WindowView&) const = default;
};

// Winograd F(m x m, 3x3) spatial untile: [m*m, B*th*tw*C] -> [B*oh*ow, C].
struct Untile2dView {
  std::int64_t oh = 0, ow = 0, th = 0, tw = 0, m = 0, cout = 0, batch = 1;
  auto operator<=>(const Untile2dView&) const = default;
};

using View = std::variant<std::monostate, StridedView, WindowView, Untile2dView>;

[[nodiscard]] constexpr bool has_view(const View& v) noexcept {
  return !std::holds_alternative<std::monostate>(v);
}

[[nodiscard]] constexpr bool is_batched_view(const View& v) noexcept {
  const auto* sv = std::get_if<StridedView>(&v);
  return sv && sv->has_batch();
}

// True when a slice reads a contiguous 2D plane [r * virtual_cols + c] with optional scalar batch offset.
[[nodiscard]] constexpr bool is_simple_plane(const View& v) noexcept {
  if (std::holds_alternative<std::monostate>(v)) return true;
  const auto* sv = std::get_if<StridedView>(&v);
  return sv && sv->contiguous_plane;
}

[[nodiscard]] constexpr bool view_binds_reduce_k(const View& v) noexcept {
  const auto* wv = std::get_if<WindowView>(&v);
  return wv && (wv->layout == WindowLayout::pos_x_ch_k_tap ||
                wv->layout == WindowLayout::tap_x_ch_k_pos);
}

[[nodiscard]] constexpr std::int64_t eval_modes(std::span<const AxisMode> modes,
                                                std::int64_t x) noexcept {
  if (modes.empty()) return 0;
  std::int64_t off = 0;
  for (std::size_t i = modes.size(); --i > 0;) {
    const auto sz = modes[i].size;
    const auto coord = x % sz;
    x /= sz;
    off += coord * modes[i].stride;
  }
  return off + x * modes[0].stride;
}

[[nodiscard]] constexpr std::int64_t eval_batch_offset(const StridedView& sv, std::int64_t b,
                                                       std::int64_t plane_elems) noexcept {
  if (sv.dense_batch) return b * plane_elems;
  return eval_modes(sv.batch_modes(), b);
}

[[nodiscard]] constexpr std::size_t view_source_span(const View& v,
                                                     std::array<std::size_t, 2> virtual_shape,
                                                     std::size_t grid_batch = 1) noexcept {
  if (std::holds_alternative<std::monostate>(v)) return virtual_shape[0] * virtual_shape[1];
  if (const auto* sv = std::get_if<StridedView>(&v)) {
    if (sv->source_span > 0) return static_cast<std::size_t>(sv->source_span);
    const auto mult = sv->dense_batch ? std::max<std::size_t>(1, grid_batch) : 1;
    return mult * virtual_shape[0] * virtual_shape[1];
  }
  if (const auto* wv = std::get_if<WindowView>(&v)) {
    const auto b = static_cast<std::size_t>(std::max<std::int64_t>(1, wv->batch));
    if (!wv->inverse) return b * static_cast<std::size_t>(wv->h * wv->w * wv->channels);
    const auto taps = wv->tap_stride ? wv->kh * wv->kw : 1;
    return b * static_cast<std::size_t>(wv->out_h * wv->out_w * wv->channels * taps);
  }
  const auto& uv = std::get<Untile2dView>(v);
  const auto b = static_cast<std::size_t>(std::max<std::int64_t>(1, uv.batch));
  return b * static_cast<std::size_t>(uv.m * uv.m * uv.th * uv.tw * uv.cout);
}

// Contiguous unit-stride inner column segment size for CostModel coalescing (0 = fully aligned).
[[nodiscard]] constexpr std::size_t view_inner_align(const View& v,
                                                     std::size_t virtual_cols) noexcept {
  const auto* sv = std::get_if<StridedView>(&v);
  if (!sv || sv->contiguous_plane) return 0;
  const auto inner_modes = sv->coupled_rc ? sv->row_modes() : sv->col_modes();
  if (inner_modes.empty()) return 0;
  const auto& last = inner_modes.back();
  if (last.stride == 1 && last.size > 0 && static_cast<std::size_t>(last.size) < virtual_cols) {
    return static_cast<std::size_t>(last.size);
  }
  return 0;
}

}  // namespace tilefusion::pce
