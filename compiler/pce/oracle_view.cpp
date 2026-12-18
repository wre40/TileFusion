#include "pce_oracle.hpp"

namespace tilefusion::pce::detail {
namespace {

using std::int64_t;
using std::size_t;

struct WindowTriple {
  int64_t pos, tap, ch;
};

WindowTriple unpack_window(WindowLayout layout, int64_t r, int64_t c, int64_t k, int64_t ch) {
  switch (layout) {
    case WindowLayout::pos_x_tap_ch: return {r, c / ch, c % ch};
    case WindowLayout::tap_ch_x_pos: return {c, r / ch, r % ch};
    case WindowLayout::tap_x_pos_ch: return {c / ch, r, c % ch};
    case WindowLayout::pos_x_ch_k_tap: return {r, k, c};
    case WindowLayout::tap_x_ch_k_pos: return {k, r, c};
    case WindowLayout::pos_ch_x_tap: return {r / ch, c, r % ch};
  }
  std::unreachable();
}

int64_t eval_strided(const StridedView& sv, Shape virtual_shape, int64_t b, int64_t r, int64_t c) {
  const int64_t cols = static_cast<int64_t>(virtual_shape[1]);
  const int64_t plane = static_cast<int64_t>(virtual_shape[0]) * cols;
  const int64_t base = eval_batch_offset(sv, b, plane);
  if (sv.contiguous_plane) return base + r * cols + c;
  if (sv.coupled_rc) return base + eval_modes(sv.row_modes(), r * cols + c);
  return base + eval_modes(sv.row_modes(), r) + eval_modes(sv.col_modes(), c);
}

float eval_window(const WindowView& wv, Input in, int64_t r, int64_t c, int64_t k, float pad) {
  const auto [pos, tap, ch] = unpack_window(wv.layout, r, c, k, wv.channels);
  if (!wv.inverse) {
    const int64_t out_plane = wv.out_h * wv.out_w;
    const int64_t bi = wv.batch > 1 ? pos / out_plane : 0;
    const int64_t lp = wv.batch > 1 ? pos % out_plane : pos;
    const int64_t ih = (lp / wv.out_w) * wv.stride + tap / wv.kw - wv.pad;
    const int64_t iw = (lp % wv.out_w) * wv.stride + tap % wv.kw - wv.pad;
    if (ih < 0 || ih >= wv.h || iw < 0 || iw >= wv.w) return pad;
    return in[static_cast<size_t>(((bi * wv.h + ih) * wv.w + iw) * wv.channels + ch)];
  }
  const int64_t in_plane = wv.h * wv.w;
  const int64_t bi = wv.batch > 1 ? pos / in_plane : 0;
  const int64_t lp = wv.batch > 1 ? pos % in_plane : pos;
  const int64_t hn = lp / wv.w + wv.pad - tap / wv.kw;
  const int64_t wn = lp % wv.w + wv.pad - tap % wv.kw;
  if (hn < 0 || wn < 0 || hn % wv.stride != 0 || wn % wv.stride != 0 ||
      hn / wv.stride >= wv.out_h || wn / wv.stride >= wv.out_w)
    return pad;
  const int64_t pix = ((bi * wv.out_h + hn / wv.stride) * wv.out_w + wn / wv.stride) * wv.channels + ch;
  const int64_t flat = wv.tap_stride ? pix * (wv.kh * wv.kw) + tap * wv.tap_stride : pix;
  return in[static_cast<size_t>(flat)];
}

int64_t eval_untile(const Untile2dView& uv, int64_t r, int64_t c) {
  const int64_t img_plane = uv.oh * uv.ow;
  const int64_t bi = uv.batch > 1 ? r / img_plane : 0;
  const int64_t lr = uv.batch > 1 ? r % img_plane : r;
  const int64_t oh_i = lr / uv.ow, ow_i = lr % uv.ow;
  const int64_t tap = (oh_i % uv.m) * uv.m + (ow_i % uv.m);
  const int64_t tile = (bi * uv.th + oh_i / uv.m) * uv.tw + (ow_i / uv.m);
  return tap * (uv.batch * uv.th * uv.tw * uv.cout) + tile * uv.cout + c;
}

}  // namespace

size_t view_input_size(const View& v, Shape virtual_shape, size_t grid_batch) {
  return view_source_span(v, virtual_shape, grid_batch);
}

void load_view_tile(const View& v, Input in, Shape virtual_shape, Shape tile_shape,
                    size_t row0, size_t col0, size_t batch, size_t k_coord,
                    float pad, std::span<float> dst) {
  const size_t rows = row0 < virtual_shape[0] ? std::min(tile_shape[0], virtual_shape[0] - row0) : 0;
  const size_t cols = col0 < virtual_shape[1] ? std::min(tile_shape[1], virtual_shape[1] - col0) : 0;
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < cols; ++j) {
      const int64_t r = static_cast<int64_t>(row0 + i);
      const int64_t c = static_cast<int64_t>(col0 + j);
      const int64_t k = static_cast<int64_t>(k_coord);
      float val = pad;
      if (std::holds_alternative<std::monostate>(v)) {
        val = in[(row0 + i) * virtual_shape[1] + (col0 + j)];
      } else if (const auto* sv = std::get_if<StridedView>(&v)) {
        val = in[static_cast<size_t>(eval_strided(*sv, virtual_shape, static_cast<int64_t>(batch), r, c))];
      } else if (const auto* wv = std::get_if<WindowView>(&v)) {
        val = eval_window(*wv, in, r, c, k, pad);
      } else {
        val = in[static_cast<size_t>(eval_untile(std::get<Untile2dView>(v), r, c))];
      }
      dst[i * tile_shape[1] + j] = val;
    }
  }
}

}  // namespace tilefusion::pce::detail
