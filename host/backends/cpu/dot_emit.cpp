#include "native.hpp"

namespace tilefusion::host::detail::cpu {
namespace {

namespace x = asmjit::x86;

// Runtime-kc 6xNR microkernel: 12 vector accumulators live across K on both
// SSE2 (6x8) and AVX2 (6x16), with arbitrary row strides and in-place accumulate.
void emit_dot(x::Compiler& c, Simd& simd) {
  const int bytes = simd.use_256bit_simd() ? 32 : 16;
  auto* fn = c.add_func(asmjit::FuncSignature::build<
      void, const float*, const float*, float*, std::size_t, std::size_t, std::size_t, int>());
  if (simd.has_avx()) {
    fn->frame().set_avx_enabled();
    fn->frame().set_avx_auto_cleanup();
  }
  auto a0 = c.new_gp_ptr(), b = c.new_gp_ptr(), dst = c.new_gp_ptr();
  auto a_stride = c.new_gp64(), c_stride = c.new_gp64(), kc = c.new_gp64();
  auto accumulate = c.new_gp32();
  fn->set_arg(0, a0);
  fn->set_arg(1, b);
  fn->set_arg(2, dst);
  fn->set_arg(3, a_stride);
  fn->set_arg(4, c_stride);
  fn->set_arg(5, kc);
  fn->set_arg(6, accumulate);

  std::array<x::Vec, DOT_MR * 2> acc;
  for (auto& v : acc) v = simd.new_vec();

  auto do_zero = c.new_label(), k_loop = c.new_label();
  c.test(accumulate, accumulate);
  c.jz(do_zero);
  {
    auto cp = c.new_gp_ptr();
    c.mov(cp, dst);
    for (int row = 0; row < DOT_MR; ++row) {
      simd.v_loaduvec_f32(acc[2 * row], x::ptr(cp));
      simd.v_loaduvec_f32(acc[2 * row + 1], x::ptr(cp, bytes));
      if (row + 1 < DOT_MR) c.add(cp, c_stride);
    }
    c.jmp(k_loop);
  }
  c.bind(do_zero);
  for (auto& v : acc) simd.v_zero_f(v);

  c.bind(k_loop);
  std::array<x::Gp, DOT_MR> a_rows;
  a_rows[0] = a0;
  for (int row = 1; row < DOT_MR; ++row) {
    a_rows[row] = c.new_gp_ptr();
    c.lea(a_rows[row], x::ptr(a_rows[row - 1], a_stride));
  }

  auto k_off = c.new_gp64();
  c.xor_(k_off, k_off);
  auto step = [&](int u) {
    auto lo = simd.new_vec(), hi = simd.new_vec();
    simd.v_loaduvec_f32(lo, x::ptr(b, 2 * u * bytes));
    simd.v_loaduvec_f32(hi, x::ptr(b, (2 * u + 1) * bytes));
    for (int row = 0; row < DOT_MR; ++row) {
      auto v = simd.new_vec();
      simd.v_broadcast_f32(v, x::dword_ptr(a_rows[row], k_off, 0, 4 * u));
      simd.v_madd_f32(acc[2 * row], v, lo, acc[2 * row]);
      simd.v_madd_f32(acc[2 * row + 1], v, hi, acc[2 * row + 1]);
    }
  };

  auto tail = c.new_label(), loop4 = c.new_label();
  c.cmp(kc, 4);
  c.jb(tail);
  c.bind(loop4);
  for (int u = 0; u < 4; ++u) step(u);
  c.add(k_off, 16);
  c.add(b, 8 * bytes);
  c.sub(kc, 4);
  c.cmp(kc, 4);
  c.jae(loop4);

  c.bind(tail);
  auto store = c.new_label(), loop1 = c.new_label();
  c.test(kc, kc);
  c.jz(store);
  c.bind(loop1);
  step(0);
  c.add(k_off, 4);
  c.add(b, 2 * bytes);
  c.dec(kc);
  c.jnz(loop1);

  c.bind(store);
  auto cp = c.new_gp_ptr();
  c.mov(cp, dst);
  for (int row = 0; row < DOT_MR; ++row) {
    simd.v_storeuvec_f32(x::ptr(cp), acc[2 * row]);
    simd.v_storeuvec_f32(x::ptr(cp, bytes), acc[2 * row + 1]);
    if (row + 1 < DOT_MR) c.add(cp, c_stride);
  }
  c.end_func();
}

}  // namespace

std::shared_ptr<Native<DotFn>> compile_dot_microkernel() {
  static const auto cached =
      std::make_shared<Native<DotFn>>([](auto& c, Simd& simd) { emit_dot(c, simd); });
  return cached;
}

void run_dot_tile(const float* a, const float* b, const float* acc, float* out,
                  const DotTileDesc* d, float* pack_scratch, const TileCtx* ctx, DotFn dot_fn) {
  const std::size_t nr = static_cast<std::size_t>(dot_nr());
  const std::size_t m = d->m_axis >= 0 ? std::min<std::size_t>(d->m, ctx->valid[d->m_axis]) : d->m;
  const std::size_t n = d->n_axis >= 0 ? std::min<std::size_t>(d->n, ctx->valid[d->n_axis]) : d->n;
  const std::size_t k = d->k_axis >= 0
                            ? (d->collapse_k ? std::size_t(ctx->valid[d->k_axis])
                                             : std::min<std::size_t>(d->k, ctx->valid[d->k_axis]))
                            : d->k;
  const bool first_zero = d->zero_on_first && (ctx->flags & 1u);
  const int do_acc = (acc != nullptr && !first_zero) ? 1 : 0;

  if (do_acc && acc != out) {
    for (std::size_t r = 0; r < m; ++r) {
      std::copy_n(acc + r * d->acc_stride_floats, n, out + r * d->out_stride_floats);
    }
  }
  if (k == 0) {
    if (!do_acc) {
      for (std::size_t r = 0; r < m; ++r) std::fill_n(out + r * d->out_stride_floats, n, 0.0f);
    }
    return;
  }

  float* const b_pack = pack_scratch;
  float* const a_pack = pack_scratch + align_up(k * nr, 16);
  alignas(64) float c_tail[DOT_MR * 16];

  for (std::size_t col = 0; col < n; col += nr) {
    const std::size_t nc = std::min(n - col, nr);
    const float* bp = nullptr;
    if (d->b_panel_stride_floats != 0) {
      bp = b + (col / nr) * d->b_panel_stride_floats;
    } else {
      if (d->b_transposed) {
        transpose_f32(b + col * d->b_stride_floats, b_pack, nc, k, d->b_stride_floats, nr);
        if (nc < nr) {
          for (std::size_t kk = 0; kk < k; ++kk) {
            std::fill(b_pack + kk * nr + nc, b_pack + kk * nr + nr, 0.0f);
          }
        }
      } else {
        for (std::size_t kk = 0; kk < k; ++kk) {
          float* dst = b_pack + kk * nr;
          std::copy_n(b + kk * d->b_stride_floats + col, nc, dst);
          std::fill(dst + nc, dst + nr, 0.0f);
        }
      }
      bp = b_pack;
    }

    for (std::size_t r = 0; r < m; r += DOT_MR) {
      const std::size_t mr = std::min(m - r, std::size_t{DOT_MR});
      const float* ap = nullptr;
      std::size_t a_stride_bytes = 0;
      if (!d->a_transposed && (mr == DOT_MR || d->a_packed)) {
        ap = a + r * d->a_stride_floats;
        a_stride_bytes = d->a_stride_floats * sizeof(float);
      } else {
        if (d->a_transposed) {
          transpose_f32(a + r, a_pack, k, mr, d->a_stride_floats, k);
        } else {
          for (std::size_t i = 0; i < mr; ++i) {
            std::copy_n(a + (r + i) * d->a_stride_floats, k, a_pack + i * k);
          }
        }
        std::fill(a_pack + mr * k, a_pack + DOT_MR * k, 0.0f);
        ap = a_pack;
        a_stride_bytes = k * sizeof(float);
      }

      if (mr == DOT_MR && nc == nr) {
        dot_fn(ap, bp, out + r * d->out_stride_floats + col,
               a_stride_bytes, d->out_stride_floats * sizeof(float), k, do_acc);
      } else {
        if (do_acc) {
          for (std::size_t i = 0; i < mr; ++i) {
            std::copy_n(out + (r + i) * d->out_stride_floats + col, nc, c_tail + i * nr);
          }
        }
        dot_fn(ap, bp, c_tail, a_stride_bytes, nr * sizeof(float), k, do_acc);
        for (std::size_t i = 0; i < mr; ++i) {
          std::copy_n(c_tail + i * nr, nc, out + (r + i) * d->out_stride_floats + col);
        }
      }
    }
  }
}

}  // namespace tilefusion::host::detail::cpu
