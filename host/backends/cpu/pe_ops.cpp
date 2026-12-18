#include "native.hpp"

namespace tilefusion::host::detail::cpu {
namespace {

using std::int64_t;
using std::size_t;

struct WindowTriple {
  int64_t pos, tap, ch;
};

WindowTriple unpack_window(pce::WindowLayout layout, int64_t r, int64_t c, int64_t k, int64_t ch) {
  switch (layout) {
    case pce::WindowLayout::pos_x_tap_ch: return {r, c / ch, c % ch};
    case pce::WindowLayout::tap_ch_x_pos: return {c, r / ch, r % ch};
    case pce::WindowLayout::tap_x_pos_ch: return {c / ch, r, c % ch};
    case pce::WindowLayout::pos_x_ch_k_tap: return {r, k, c};
    case pce::WindowLayout::tap_x_ch_k_pos: return {k, r, c};
    case pce::WindowLayout::pos_ch_x_tap: return {r / ch, c, r % ch};
  }
  std::unreachable();
}

float read_elem(const void* raw, bool half, int64_t idx) {
  if (half) return static_cast<float>(static_cast<const _Float16*>(raw)[idx]);
  return static_cast<const float*>(raw)[idx];
}

void copy_span(const void* raw, bool half, int64_t base, size_t count, float* dst) {
  if (half) {
    const auto* src = static_cast<const _Float16*>(raw) + base;
    for (size_t j = 0; j < count; ++j) dst[j] = static_cast<float>(src[j]);
  } else {
    std::copy_n(static_cast<const float*>(raw) + base, count, dst);
  }
}

void materialize_strided(const void* raw, bool half, const pce::StridedView& sv,
                         size_t tensor_rows, size_t tensor_cols, size_t batch,
                         size_t r0, size_t c0, size_t rows, size_t cols, size_t out_stride,
                         float pad, float* dst) {
  const int64_t tcols = static_cast<int64_t>(tensor_cols);
  const int64_t plane = static_cast<int64_t>(tensor_rows) * tcols;
  const int64_t b_off = pce::eval_batch_offset(sv, static_cast<int64_t>(batch), plane);

  if (sv.contiguous_plane) {
    for (size_t i = 0; i < rows; ++i) {
      float* out = dst + i * out_stride;
      copy_span(raw, half, b_off + static_cast<int64_t>(r0 + i) * tcols + static_cast<int64_t>(c0),
                cols, out);
      std::fill(out + cols, out + out_stride, pad);
    }
    return;
  }

  if (sv.coupled_rc) {
    const auto modes = sv.row_modes();
    const bool unit_inner = !modes.empty() && modes.back().stride == 1 && modes.back().size > 0;
    const int64_t inner = unit_inner ? modes.back().size : 1;
    for (size_t i = 0; i < rows; ++i) {
      float* out = dst + i * out_stride;
      const int64_t row_base = static_cast<int64_t>(r0 + i) * tcols;
      if (unit_inner) {
        for (size_t j = 0; j < cols;) {
          const int64_t idx = row_base + static_cast<int64_t>(c0 + j);
          const int64_t ci = idx % inner;
          const size_t run = std::min<size_t>(cols - j, static_cast<size_t>(inner - ci));
          copy_span(raw, half, b_off + pce::eval_modes(modes, idx), run, out + j);
          j += run;
        }
      } else {
        for (size_t j = 0; j < cols; ++j) {
          const int64_t idx = row_base + static_cast<int64_t>(c0 + j);
          out[j] = read_elem(raw, half, b_off + pce::eval_modes(modes, idx));
        }
      }
      std::fill(out + cols, out + out_stride, pad);
    }
    return;
  }

  const auto rmodes = sv.row_modes();
  const auto cmodes = sv.col_modes();
  const bool unit_col = !cmodes.empty() && cmodes.back().stride == 1 && cmodes.back().size > 0;
  const int64_t inner = unit_col ? cmodes.back().size : 1;
  for (size_t i = 0; i < rows; ++i) {
    float* out = dst + i * out_stride;
    const int64_t r_off = b_off + pce::eval_modes(rmodes, static_cast<int64_t>(r0 + i));
    if (cmodes.empty()) {
      std::fill_n(out, cols, read_elem(raw, half, r_off));
    } else if (unit_col) {
      for (size_t j = 0; j < cols;) {
        const int64_t c = static_cast<int64_t>(c0 + j);
        const int64_t ci = c % inner;
        const size_t run = std::min<size_t>(cols - j, static_cast<size_t>(inner - ci));
        copy_span(raw, half, r_off + pce::eval_modes(cmodes, c), run, out + j);
        j += run;
      }
    } else {
      for (size_t j = 0; j < cols; ++j) {
        out[j] = read_elem(raw, half, r_off + pce::eval_modes(cmodes, static_cast<int64_t>(c0 + j)));
      }
    }
    std::fill(out + cols, out + out_stride, pad);
  }
}

// Compute NHWC pixel base for a single (pos, tap); returns -1 if out-of-bounds.
int64_t window_pixel_base(const pce::WindowView& wv, int64_t pos, int64_t tap) {
  if (!wv.inverse) {
    const int64_t out_plane = wv.out_h * wv.out_w;
    const int64_t bi = wv.batch > 1 ? pos / out_plane : 0;
    const int64_t lp = wv.batch > 1 ? pos % out_plane : pos;
    const int64_t ih = (lp / wv.out_w) * wv.stride + tap / wv.kw - wv.pad;
    const int64_t iw = (lp % wv.out_w) * wv.stride + tap % wv.kw - wv.pad;
    if (ih < 0 || ih >= wv.h || iw < 0 || iw >= wv.w) return -1;
    return ((bi * wv.h + ih) * wv.w + iw) * wv.channels;
  }
  const int64_t in_plane = wv.h * wv.w;
  const int64_t bi = wv.batch > 1 ? pos / in_plane : 0;
  const int64_t lp = wv.batch > 1 ? pos % in_plane : pos;
  const int64_t hn = lp / wv.w + wv.pad - tap / wv.kw;
  const int64_t wn = lp % wv.w + wv.pad - tap % wv.kw;
  if (hn < 0 || wn < 0 || hn % wv.stride || wn % wv.stride ||
      hn / wv.stride >= wv.out_h || wn / wv.stride >= wv.out_w)
    return -1;
  return ((bi * wv.out_h + hn / wv.stride) * wv.out_w + wn / wv.stride) * wv.channels;
}

void materialize_window(const void* raw, bool half, const pce::WindowView& wv,
                        size_t r0, size_t c0, size_t k_coord,
                        size_t rows, size_t cols, size_t out_stride,
                        float pad, float* dst) {
  // Fast paths when channels run contiguously along the inner column axis (both fwd & inv!).
  if (wv.tap_stride == 0 && wv.layout == pce::WindowLayout::pos_x_ch_k_tap) {
    const int64_t tap = static_cast<int64_t>(k_coord);
    for (size_t i = 0; i < rows; ++i) {
      float* out = dst + i * out_stride;
      const int64_t pix = window_pixel_base(wv, static_cast<int64_t>(r0 + i), tap);
      if (pix < 0) {
        std::fill_n(out, out_stride, pad);
      } else {
        copy_span(raw, half, pix + static_cast<int64_t>(c0), cols, out);
        std::fill(out + cols, out + out_stride, pad);
      }
    }
    return;
  }
  if (wv.tap_stride == 0 &&
      (wv.layout == pce::WindowLayout::pos_x_tap_ch ||
       wv.layout == pce::WindowLayout::tap_x_pos_ch)) {
    const bool by_tap = wv.layout == pce::WindowLayout::tap_x_pos_ch;
    for (size_t i = 0; i < rows; ++i) {
      float* out = dst + i * out_stride;
      const int64_t r = static_cast<int64_t>(r0 + i);
      for (size_t j = 0; j < cols;) {
        const int64_t c = static_cast<int64_t>(c0 + j);
        const int64_t ch = c % wv.channels;
        const size_t run = std::min<size_t>(cols - j, static_cast<size_t>(wv.channels - ch));
        const int64_t pos = by_tap ? (c / wv.channels) : r;
        const int64_t tap = by_tap ? r : (c / wv.channels);
        const int64_t pix = window_pixel_base(wv, pos, tap);
        if (pix < 0) std::fill_n(out + j, run, pad);
        else copy_span(raw, half, pix + ch, run, out + j);
        j += run;
      }
      std::fill(out + cols, out + out_stride, pad);
    }
    return;
  }

  const int64_t k = static_cast<int64_t>(k_coord);
  const int64_t taps = wv.kh * wv.kw;
  for (size_t i = 0; i < rows; ++i) {
    float* out = dst + i * out_stride;
    const int64_t r = static_cast<int64_t>(r0 + i);
    for (size_t j = 0; j < cols; ++j) {
      const auto [pos, tap, ch] = unpack_window(wv.layout, r, static_cast<int64_t>(c0 + j), k, wv.channels);
      const int64_t pix = window_pixel_base(wv, pos, tap);
      if (pix < 0) {
        out[j] = pad;
      } else {
        const int64_t base = pix + ch;
        const int64_t flat = wv.tap_stride ? base * taps + tap * wv.tap_stride : base;
        out[j] = read_elem(raw, half, flat);
      }
    }
    std::fill(out + cols, out + out_stride, pad);
  }
}

void materialize_untile(const void* raw, bool half, const pce::Untile2dView& uv,
                        size_t r0, size_t c0, size_t rows, size_t cols, size_t out_stride,
                        float pad, float* dst) {
  const int64_t img_plane = uv.oh * uv.ow;
  const int64_t tap_stride = uv.batch * uv.th * uv.tw * uv.cout;
  for (size_t i = 0; i < rows; ++i) {
    float* out = dst + i * out_stride;
    const int64_t r = static_cast<int64_t>(r0 + i);
    const int64_t bi = uv.batch > 1 ? r / img_plane : 0;
    const int64_t lr = uv.batch > 1 ? r % img_plane : r;
    const int64_t oh_i = lr / uv.ow, ow_i = lr % uv.ow;
    const int64_t tap = (oh_i % uv.m) * uv.m + (ow_i % uv.m);
    const int64_t tile = (bi * uv.th + oh_i / uv.m) * uv.tw + (ow_i / uv.m);
    copy_span(raw, half, tap * tap_stride + tile * uv.cout + static_cast<int64_t>(c0), cols, out);
    std::fill(out + cols, out + out_stride, pad);
  }
}

}  // namespace

size_t tile_dim_extent(const pce::Program& ir, ProblemShape s, std::string_view name) {
  if (name == "B") return std::max<size_t>(1, s.batch);
  if (name == "M") return s.m;
  if (name == "N") return s.n;
  if (name == "K") return s.k;
  if (name == "H") return s.n / 2;
  if (name == "1") return 1;
  return ir.full_axes.at(std::string(name));
}

void materialize_view(const void* raw, bool half, const pce::View& v, size_t tensor_rows,
                      size_t tensor_cols, size_t batch, size_t r0, size_t c0, size_t k_coord,
                      size_t rows, size_t cols, size_t out_stride, float pad, float* dst) {
  if (std::holds_alternative<std::monostate>(v)) {
    for (size_t i = 0; i < rows; ++i) {
      float* out = dst + i * out_stride;
      copy_span(raw, half, static_cast<int64_t>((r0 + i) * tensor_cols + c0), cols, out);
      std::fill(out + cols, out + out_stride, pad);
    }
    return;
  }
  if (const auto* sv = std::get_if<pce::StridedView>(&v)) {
    materialize_strided(raw, half, *sv, tensor_rows, tensor_cols, batch, r0, c0, rows, cols,
                        out_stride, pad, dst);
    return;
  }
  if (const auto* wv = std::get_if<pce::WindowView>(&v)) {
    materialize_window(raw, half, *wv, r0, c0, k_coord, rows, cols, out_stride, pad, dst);
    return;
  }
  materialize_untile(raw, half, std::get<pce::Untile2dView>(v), r0, c0, rows, cols, out_stride, pad,
                     dst);
}

}  // namespace tilefusion::host::detail::cpu
