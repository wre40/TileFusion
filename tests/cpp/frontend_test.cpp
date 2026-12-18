#include "tilefusion/frontend/autograd.hpp"
#include "tilefusion/frontend/compiler.hpp"
#include "tilefusion/frontend/dtype.hpp"
#include "tilefusion/frontend/eager_engine.hpp"
#include "tilefusion/frontend/init.hpp"
#include "tilefusion/frontend/ops.hpp"
#include "tilefusion/frontend/optim.hpp"
#include "tilefusion/frontend/tensor.hpp"
#include "tilefusion/runtime/backend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace tf = tilefusion::frontend;
namespace tr = tilefusion::runtime;
namespace ops = tf;

namespace {

bool g_ok = true;

void check(bool cond, std::string_view msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    g_ok = false;
  }
}

template <typename T>
T unwrap(std::expected<T, tf::FrontendError> res, std::string_view label) {
  if (!res) {
    std::cerr << "FAIL [" << label << "]: " << res.error().message << '\n';
    std::exit(1);
  }
  return std::move(*res);
}

void unwrap_void(std::expected<void, tf::FrontendError> res, std::string_view label) {
  if (!res) {
    std::cerr << "FAIL [" << label << "]: " << res.error().message << '\n';
    std::exit(1);
  }
}

std::vector<float> make_random_f32(std::size_t n, std::uint32_t seed, float scale = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

tf::Tensor upload_f32(const std::vector<float>& data,
                      std::span<const std::int64_t> shape,
                      tf::DType dt = tf::DType::f32) {
  auto cpu = unwrap(tf::Tensor::from_host_bytes(data.data(), data.size() * sizeof(float), shape,
                                                tf::DType::f32, tr::Device::cpu()),
                    "upload_f32 cpu");
  if (dt != tf::DType::f32) {
    cpu = unwrap(cpu.to(dt), "upload_f32 cast cpu");
  }
  return unwrap(cpu.cuda(), "upload_f32 cuda");
}

std::vector<float> download_as_f32(const tf::Tensor& t) {
  auto cpu = unwrap(t.to(tr::Device::cpu(), tf::DType::f32), "download_as_f32");
  std::vector<float> out(static_cast<std::size_t>(cpu.numel()));
  if (!out.empty()) {
    unwrap_void(cpu.copy_to_host(out.data(), out.size() * sizeof(float)), "download copy");
  }
  return out;
}

std::vector<std::int32_t> download_as_i32(const tf::Tensor& t) {
  auto cpu = unwrap(t.to(tr::Device::cpu(), tf::DType::i32), "download_as_i32");
  std::vector<std::int32_t> out(static_cast<std::size_t>(cpu.numel()));
  if (!out.empty()) {
    unwrap_void(cpu.copy_to_host(out.data(), out.size() * sizeof(std::int32_t)), "download copy i32");
  }
  return out;
}

void check_close(std::span<const float> got,
                 std::span<const float> ref,
                 float atol,
                 std::string_view label) {
  if (got.size() != ref.size()) {
    std::cerr << "FAIL [" << label << "]: size mismatch got=" << got.size()
              << " ref=" << ref.size() << '\n';
    g_ok = false;
    return;
  }
  float max_err = 0.0f;
  std::size_t worst_i = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float err = std::abs(got[i] - ref[i]);
    if (std::isnan(got[i]) || std::isnan(ref[i]) || err > max_err) {
      max_err = err;
      worst_i = i;
    }
  }
  if (max_err > atol || std::isnan(max_err)) {
    std::cerr << "FAIL [" << label << "]: max_err=" << max_err << " at idx=" << worst_i
              << " (got=" << got[worst_i] << ", ref=" << ref[worst_i] << ", atol=" << atol
              << ")\n";
    g_ok = false;
  }
}

void test_group1_eager_ops_and_promotion() {
  std::cout << "[Group 1] Eager ops, broadcasting, dtype promotion, views, indexing, reductions...\n";

  // Pointwise binary, unary, activations, ternary
  {
    const auto va = make_random_f32(16 * 32, 101, 1.5f);
    const auto vb = make_random_f32(16 * 32, 102, 1.5f);
    auto a = upload_f32(va, std::array<std::int64_t, 2>{16, 32});
    auto b = upload_f32(vb, std::array<std::int64_t, 2>{16, 32});

    auto y = unwrap(ops::add(unwrap(ops::silu(a), "silu"),
                             unwrap(ops::mul(b, tf::ScalarValue::from_f64(0.5)), "mul_s")),
                    "add");
    auto yg = download_as_f32(y);
    std::vector<float> ref(va.size());
    for (std::size_t i = 0; i < va.size(); ++i) {
      const float s = va[i] / (1.0f + std::exp(-va[i]));
      ref[i] = s + 0.5f * vb[i];
    }
    check_close(yg, ref, 1e-4f, "silu + 0.5*b");

    // where(a > 0, a, -1.0)
    auto cond = unwrap(ops::gt(a, tf::ScalarValue::from_f64(0.0)), "gt0");
    auto w = unwrap(ops::where(cond, a, tf::ScalarValue::from_f64(-1.0)), "where");
    auto wg = download_as_f32(w);
    std::vector<float> wref(va.size());
    for (std::size_t i = 0; i < va.size(); ++i) wref[i] = (va[i] > 0.0f) ? va[i] : -1.0f;
    check_close(wg, wref, 1e-5f, "where scalar");

    // swiglu + clamp + fma
    auto sw = unwrap(ops::swiglu(a, b), "swiglu");
    auto cl = unwrap(ops::clamp(sw, tf::ScalarValue::from_f64(-0.5), tf::ScalarValue::from_f64(0.5)),
                     "clamp");
    auto fm = unwrap(ops::fma(a, b, cl), "fma");
    auto fmg = download_as_f32(fm);
    std::vector<float> fmref(va.size());
    for (std::size_t i = 0; i < va.size(); ++i) {
      const float s = va[i] / (1.0f + std::exp(-va[i])) * vb[i];
      const float c = std::clamp(s, -0.5f, 0.5f);
      fmref[i] = va[i] * vb[i] + c;
    }
    check_close(fmg, fmref, 1e-4f, "swiglu + clamp + fma");
  }

  // Broadcast + mixed dtype promotion (f16 [4, 8] + f32 [8] -> f32 [4, 8])
  {
    const auto vx = make_random_f32(4 * 8, 201, 2.0f);
    const auto vbias = make_random_f32(8, 202, 1.0f);
    auto x16 = upload_f32(vx, std::array<std::int64_t, 2>{4, 8}, tf::DType::f16);
    auto bias32 = upload_f32(vbias, std::array<std::int64_t, 1>{8}, tf::DType::f32);
    auto out = unwrap(ops::add(x16, bias32), "mixed broadcast add");
    check(out.dtype() == tf::DType::f32, "mixed f16 + f32 promotes to f32");
    check(out.shape() == std::vector<std::int64_t>({4, 8}), "broadcast shape [4, 8]");
    auto x16_rt = download_as_f32(x16);
    auto og = download_as_f32(out);
    std::vector<float> ref(32);
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 8; ++c) ref[r * 8 + c] = x16_rt[r * 8 + c] + vbias[c];
    check_close(og, ref, 1e-5f, "mixed broadcast f16+f32");
  }

  // Slice, cat, stack, split, chunk, gather, embedding, scatter_add, reductions, item()
  {
    auto ar = unwrap(tf::Tensor::arange(0, 12, 1, tf::DType::f32, tr::Device::cuda(0)), "arange");
    auto mat = unwrap(ops::reshape(ar, std::array<std::int64_t, 2>{3, 4}), "reshape 3x4");
    auto sl = unwrap(ops::slice(mat, std::array<std::int64_t, 2>{1, 1},
                                std::array<std::int64_t, 2>{3, 4}),
                     "slice");
    check(sl.shape() == std::vector<std::int64_t>({2, 3}), "slice shape [2,3]");
    check_close(download_as_f32(sl), std::array<float, 6>{5, 6, 7, 9, 10, 11}, 1e-5f, "slice values");

    auto sp = unwrap(ops::split(mat, std::array<std::int64_t, 2>{1, 3}, 1), "split");
    check(sp.size() == 2 && sp[0].shape() == std::vector<std::int64_t>({3, 1}) &&
              sp[1].shape() == std::vector<std::int64_t>({3, 3}),
          "split shapes");
    auto ct = unwrap(ops::cat(sp, 1), "cat");
    check_close(download_as_f32(ct),
                std::array<float, 12>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 1e-5f, "split+cat");

    // Embedding + scatter_add
    std::vector<std::int32_t> idx_host{2, 0, 2};
    auto idx_cpu = unwrap(
        tf::Tensor::from_host_bytes(idx_host.data(), idx_host.size() * sizeof(std::int32_t),
                                    std::array<std::int64_t, 1>{3}, tf::DType::i32,
                                    tr::Device::cpu()),
        "idx");
    auto idx = unwrap(idx_cpu.cuda(), "idx cuda");
    auto emb = unwrap(ops::embedding(mat, idx), "embedding");
    check(emb.shape() == std::vector<std::int64_t>({3, 4}), "embedding shape");
    check_close(download_as_f32(emb),
                std::array<float, 12>{8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11}, 1e-5f, "embedding");

    auto base = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 2>{3, 4}, tf::DType::f32,
                                         tr::Device::cuda(0)),
                       "scatter base");
    auto sca = unwrap(ops::scatter_add(base, idx, emb, 0), "scatter_add");
    check_close(download_as_f32(sca),
                std::array<float, 12>{0, 1, 2, 3, 0, 0, 0, 0, 16, 18, 20, 22}, 1e-5f, "scatter_add");

    // Reductions & .item()
    auto total_sum = unwrap(ops::sum(mat), "sum all");
    auto total_mean = unwrap(ops::mean(mat), "mean all");
    auto row_argm = unwrap(ops::argmax(mat, 1), "argmax row");
    check(std::abs(unwrap(total_sum.item_double(), "sum item") - 66.0) < 1e-4, "sum == 66");
    check(std::abs(unwrap(total_mean.item_double(), "mean item") - 5.5) < 1e-4, "mean == 5.5");
    auto argm_v = download_as_i32(row_argm);
    check(argm_v == std::vector<std::int32_t>({3, 3, 3}), "row argmax == [3,3,3]");

    auto eq_all = unwrap(ops::all(unwrap(ops::ge(mat, tf::ScalarValue::from_f64(0.0)), "ge0")),
                         "all >= 0");
    check(unwrap(eq_all.item_bool(), "all item_bool"), "all >= 0 is true");
  }
}

void test_group2_eager_symbolic_cache() {
  std::cout << "[Group 2] Eager symbolic bucketing & scalar cache hits...\n";

  // Pre-allocate before resetting cache so fill("ones") doesn't count against add/mul stats.
  auto a1 = unwrap(tf::Tensor::ones(std::array<std::int64_t, 2>{3, 17}, tf::DType::f32), "a1");
  auto b1 = unwrap(tf::Tensor::ones(std::array<std::int64_t, 2>{3, 17}, tf::DType::f32), "b1");
  auto a2 = unwrap(tf::Tensor::ones(std::array<std::int64_t, 2>{5, 29}, tf::DType::f32), "a2");
  auto b2 = unwrap(tf::Tensor::ones(std::array<std::int64_t, 2>{5, 29}, tf::DType::f32), "b2");
  tf::clear_eager_cache();

  auto c1 = unwrap(ops::add(a1, b1), "add 3x17");
  (void)c1;
  auto st1 = tf::eager_cache_stats();
  check(st1.misses == 1 && st1.hits == 0, "first add should miss once");

  auto c2 = unwrap(ops::add(a2, b2), "add 5x29");
  check(std::abs(unwrap(ops::mean(c2), "mean c2").item_double().value() - 2.0) < 1e-5,
        "cached 5x29 add result == 2.0");
  auto st2 = tf::eager_cache_stats();
  // Note: ops::mean also runs 1 Eager micro-graph (misses += 1) and add hit (hits == 1).
  check(st2.hits == 1, "5x29 add should hit 1D [1..256] symbolic bucket");

  // Scalar changes reuse compiled binary_scalar kernel.
  auto m1 = unwrap(ops::mul(a1, tf::ScalarValue::from_f64(1.5)), "mul 1.5");
  auto m2 = unwrap(ops::mul(a2, tf::ScalarValue::from_f64(3.25)), "mul 3.25");
  auto st3 = tf::eager_cache_stats();
  check(st3.hits == 2 && st3.misses == 3, "varying scalar + shape hits binary_scalar cache");
  check(std::abs(unwrap(ops::mean(m1), "mean m1").item_double().value() - 1.5) < 1e-5, "mul 1.5");
  check(std::abs(unwrap(ops::mean(m2), "mean m2").item_double().value() - 3.25) < 1e-5, "mul 3.25");
}

void test_group3_pending_views_and_linear_fusion() {
  std::cout << "[Group 3] PendingView zero-copy transpose/broadcast, view vs reshape, linear fusion...\n";

  // Zero-copy transpose & expand
  const auto vx = make_random_f32(16 * 32, 301, 1.0f);
  auto x = upload_f32(vx, std::array<std::int64_t, 2>{16, 32});
  auto xt = unwrap(ops::transpose(x, 0, 1), "transpose");
  check(!xt.is_contiguous() && xt.data_ptr() == x.data_ptr(), "transpose is zero-copy PendingView");
  check(xt.shape() == std::vector<std::int64_t>({32, 16}), "transposed shape [32,16]");

  auto view_err = ops::view(xt, std::array<std::int64_t, 1>{512});
  check(!view_err.has_value(), "view() on non-contiguous tensor must fail");

  auto x_rsh = unwrap(ops::reshape(xt, std::array<std::int64_t, 2>{8, 64}), "reshape noncontig");
  check(x_rsh.is_contiguous() && x_rsh.shape() == std::vector<std::int64_t>({8, 64}),
        "reshape materializes non-contiguous PendingView");

  // PendingView broadcast expand + pointwise add
  auto row = upload_f32(make_random_f32(32, 302, 1.0f), std::array<std::int64_t, 2>{1, 32});
  auto exp_row = unwrap(ops::expand(row, std::array<std::int64_t, 2>{16, 32}), "expand");
  check(!exp_row.is_contiguous() && exp_row.data_ptr() == row.data_ptr(),
        "expand is zero-copy PendingView");
  auto added = unwrap(ops::add(x, exp_row), "add with PendingView broadcast");
  auto x_added_ref = unwrap(ops::add(x, row), "add direct broadcast");
  check_close(download_as_f32(added), download_as_f32(x_added_ref), 1e-5f,
              "PendingView expand matches broadcast add");

  // matmul(a, b.T) absorbing transpose_b & linear(x, w, bias) fused
  constexpr int B = 2, M = 16, K = 32, N = 24;
  const auto va = make_random_f32(B * M * K, 303, 0.5f);
  const auto vw = make_random_f32(N * K, 304, 0.5f);
  const auto vbias = make_random_f32(N, 305, 0.5f);

  auto ta = upload_f32(va, std::array<std::int64_t, 3>{B, M, K}, tf::DType::f16);
  auto tw = upload_f32(vw, std::array<std::int64_t, 2>{N, K}, tf::DType::f16);
  auto tbias = upload_f32(vbias, std::array<std::int64_t, 1>{N}, tf::DType::f16);

  auto tw_t = unwrap(ops::transpose(tw, 0, 1), "w.T");
  auto mm_out = unwrap(ops::matmul(ta, tw_t), "matmul(a, w.T)");
  auto mm_b_out = unwrap(ops::add(mm_out, tbias), "mm + bias");
  auto lin_out = unwrap(ops::linear(ta, tw, tbias), "linear(a, w, bias)");

  auto va_q = download_as_f32(ta);
  auto vw_q = download_as_f32(tw);
  auto vb_q = download_as_f32(tbias);
  std::vector<float> ref(B * M * N, 0.0f);
  for (int bi = 0; bi < B; ++bi) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = vb_q[n];
        for (int k = 0; k < K; ++k) {
          acc += va_q[(bi * M + m) * K + k] * vw_q[n * K + k];
        }
        ref[(bi * M + m) * N + n] = acc;
      }
    }
  }
  check_close(download_as_f32(mm_b_out), ref, 2e-2f, "matmul(a, w.T) + bias");
  check_close(download_as_f32(lin_out), ref, 2e-2f, "fused linear(a, w, bias)");
}

void test_group4_tier2_eager_ops() {
  std::cout << "[Group 4] Tier 2 Eager ops (rms_norm, layer_norm, softmax, rope, sdpa, cross_entropy, topk)...\n";

  // rms_norm + layer_norm + softmax
  {
    constexpr int R = 4, C = 64;
    auto vx = make_random_f32(R * C, 401, 1.0f);
    auto vw = make_random_f32(C, 402, 1.0f);
    auto vb = make_random_f32(C, 403, 0.5f);
    auto x = upload_f32(vx, std::array<std::int64_t, 2>{R, C});
    auto w = upload_f32(vw, std::array<std::int64_t, 1>{C});
    auto b = upload_f32(vb, std::array<std::int64_t, 1>{C});

    auto rn = unwrap(ops::rms_norm(x, w, 1e-5f, true), "rms_norm");
    check(rn.rstd.has_value() && rn.rstd->shape() == std::vector<std::int64_t>({R}),
          "rms_norm rstd shape");
    std::vector<float> rn_ref(R * C);
    for (int r = 0; r < R; ++r) {
      float ss = 0.0f;
      for (int c = 0; c < C; ++c) ss += vx[r * C + c] * vx[r * C + c];
      const float rstd = 1.0f / std::sqrt(ss / C + 1e-5f);
      for (int c = 0; c < C; ++c) rn_ref[r * C + c] = vx[r * C + c] * rstd * vw[c];
    }
    check_close(download_as_f32(rn.out), rn_ref, 1e-4f, "rms_norm");

    auto ln = unwrap(ops::layer_norm(x, w, b, 1e-5f, true), "layer_norm");
    check(ln.mean.has_value() && ln.rstd.has_value(), "layer_norm stats returned");
    std::vector<float> ln_ref(R * C);
    for (int r = 0; r < R; ++r) {
      float sum = 0.0f;
      for (int c = 0; c < C; ++c) sum += vx[r * C + c];
      const float mean = sum / C;
      float var = 0.0f;
      for (int c = 0; c < C; ++c) var += (vx[r * C + c] - mean) * (vx[r * C + c] - mean);
      const float rstd = 1.0f / std::sqrt(var / C + 1e-5f);
      for (int c = 0; c < C; ++c) ln_ref[r * C + c] = (vx[r * C + c] - mean) * rstd * vw[c] + vb[c];
    }
    check_close(download_as_f32(ln.out), ln_ref, 1e-4f, "layer_norm");

    auto sm = unwrap(ops::softmax(x, -1, false), "softmax");
    std::vector<float> sm_ref(R * C);
    for (int r = 0; r < R; ++r) {
      float mx = -1e30f;
      for (int c = 0; c < C; ++c) mx = std::max(mx, vx[r * C + c]);
      float den = 0.0f;
      for (int c = 0; c < C; ++c) {
        sm_ref[r * C + c] = std::exp(vx[r * C + c] - mx);
        den += sm_ref[r * C + c];
      }
      for (int c = 0; c < C; ++c) sm_ref[r * C + c] /= den;
    }
    check_close(download_as_f32(sm), sm_ref, 1e-5f, "softmax");
  }

  // RoPE & SDPA GQA causal
  {
    constexpr int B = 2, S = 32, Hq = 4, Hkv = 2, D = 64;
    auto q = upload_f32(make_random_f32(B * S * Hq * D, 404, 0.5f),
                        std::array<std::int64_t, 4>{B, S, Hq, D}, tf::DType::f16);
    auto k = upload_f32(make_random_f32(B * S * Hkv * D, 405, 0.5f),
                        std::array<std::int64_t, 4>{B, S, Hkv, D}, tf::DType::f16);
    auto v = upload_f32(make_random_f32(B * S * Hkv * D, 406, 0.5f),
                        std::array<std::int64_t, 4>{B, S, Hkv, D}, tf::DType::f16);

    std::vector<float> cos_v(S * (D / 2)), sin_v(S * (D / 2));
    for (int s = 0; s < S; ++s) {
      for (int d = 0; d < D / 2; ++d) {
        const float freq = static_cast<float>(s) / std::pow(10000.0f, 2.0f * d / D);
        cos_v[s * (D / 2) + d] = std::cos(freq);
        sin_v[s * (D / 2) + d] = std::sin(freq);
      }
    }
    auto t_cos = upload_f32(cos_v, std::array<std::int64_t, 2>{S, D / 2});
    auto t_sin = upload_f32(sin_v, std::array<std::int64_t, 2>{S, D / 2});

    auto rq = unwrap(ops::rope(q, t_cos, t_sin, tf::AttentionLayoutKind::bshd), "rope q");
    auto rk = unwrap(ops::rope(k, t_cos, t_sin, tf::AttentionLayoutKind::bshd), "rope k");
    check(rq.shape() == std::vector<std::int64_t>({B, S, Hq, D}), "rope shape");

    auto sdpa = unwrap(ops::scaled_dot_product_attention(
                           rq, rk, v,
                           {.layout = tf::AttentionLayoutKind::bshd,
                            .is_causal = true,
                            .return_lse = true}),
                       "sdpa");
    check(sdpa.out.shape() == std::vector<std::int64_t>({B, S, Hq, D}), "sdpa out shape");
    check(sdpa.lse.has_value() && sdpa.lse->shape() == std::vector<std::int64_t>({B, Hq, S}),
          "sdpa lse shape");

    // Verify SDPA numerical accuracy against CPU reference using actual rq, rk, v.
    auto rq_f = download_as_f32(rq);
    auto rk_f = download_as_f32(rk);
    auto v_f = download_as_f32(v);
    std::vector<float> ref(B * S * Hq * D, 0.0f);
    const float sc = 1.0f / std::sqrt(static_cast<float>(D));
    for (int b = 0; b < B; ++b) {
      for (int h = 0; h < Hq; ++h) {
        const int kv_h = h / (Hq / Hkv);
        for (int sq = 0; sq < S; ++sq) {
          std::vector<float> scores(sq + 1);
          float mx = -1e30f;
          for (int sk = 0; sk <= sq; ++sk) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) {
              dot += rq_f[((b * S + sq) * Hq + h) * D + d] *
                     rk_f[((b * S + sk) * Hkv + kv_h) * D + d];
            }
            scores[sk] = dot * sc;
            mx = std::max(mx, scores[sk]);
          }
          float den = 0.0f;
          for (int sk = 0; sk <= sq; ++sk) {
            scores[sk] = std::exp(scores[sk] - mx);
            den += scores[sk];
          }
          for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int sk = 0; sk <= sq; ++sk) {
              acc += (scores[sk] / den) * v_f[((b * S + sk) * Hkv + kv_h) * D + d];
            }
            ref[((b * S + sq) * Hq + h) * D + d] = acc;
          }
        }
      }
    }
    check_close(download_as_f32(sdpa.out), ref, 2e-2f, "sdpa GQA causal");
  }

  // cross_entropy + topk
  {
    constexpr int N = 12, C = 32;
    auto vl = make_random_f32(N * C, 407, 1.5f);
    std::vector<std::int32_t> vt(N);
    for (int i = 0; i < N; ++i) vt[i] = (i * 7 + 3) % C;

    auto logits = upload_f32(vl, std::array<std::int64_t, 2>{N, C});
    auto targets = unwrap(
        unwrap(tf::Tensor::from_host_bytes(vt.data(), vt.size() * sizeof(std::int32_t),
                                           std::array<std::int64_t, 1>{N}, tf::DType::i32,
                                           tr::Device::cpu()),
               "ce tgt")
            .cuda(),
        "ce tgt cuda");

    auto ce = unwrap(ops::cross_entropy(logits, targets, tf::LossReductionKind::mean, -100, 0.0f, true),
                     "cross_entropy");
    double ref_loss = 0.0;
    for (int i = 0; i < N; ++i) {
      float mx = -1e30f;
      for (int c = 0; c < C; ++c) mx = std::max(mx, vl[i * C + c]);
      double sum_exp = 0.0;
      for (int c = 0; c < C; ++c) sum_exp += std::exp(vl[i * C + c] - mx);
      ref_loss += (mx + std::log(sum_exp) - vl[i * C + vt[i]]);
    }
    ref_loss /= N;
    check(std::abs(unwrap(ce.loss.item_double(), "ce loss") - ref_loss) < 1e-4, "cross_entropy mean");

    auto tk = unwrap(ops::topk(logits, 3, -1, true, true, tf::DType::i32), "topk");
    check(tk.values.shape() == std::vector<std::int64_t>({N, 3}), "topk shape");
    auto got_v = download_as_f32(tk.values);
    auto got_i = download_as_i32(tk.indices);
    for (int i = 0; i < N; ++i) {
      std::vector<std::pair<float, int>> row;
      for (int c = 0; c < C; ++c) row.emplace_back(vl[i * C + c], c);
      std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      for (int k = 0; k < 3; ++k) {
        check(std::abs(got_v[i * 3 + k] - row[k].first) < 1e-5f, "topk value match");
        check(got_i[i * 3 + k] == row[k].second, "topk index match");
      }
    }
  }
}

void test_group5_compiled_function_and_llama1b() {
  std::cout << "[Group 5] CompiledFunction (dynamic=auto, copy_ weights, reshape retry, item_double error, Llama-1B)...\n";

  // 1. DynamicMode::auto_ + captured weight copy_()
  {
    auto w = upload_f32(make_random_f32(16 * 16, 501, 0.5f),
                        std::array<std::int64_t, 2>{16, 16}, tf::DType::f16);
    auto bias = upload_f32(make_random_f32(16, 502, 0.2f),
                           std::array<std::int64_t, 1>{16}, tf::DType::f16);

    tf::CompiledFunction fn({.dynamic = tf::DynamicMode::auto_});
    auto trace_fn = [&](std::span<const tf::Tensor> args)
        -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
      auto y = ops::linear(args[0], w, bias);
      if (!y) return std::unexpected(y.error());
      auto g = ops::gelu(*y);
      if (!g) return std::unexpected(g.error());
      return std::vector<tf::Tensor>{std::move(*g)};
    };

    auto x1 = upload_f32(make_random_f32(1 * 16, 503, 0.5f),
                         std::array<std::int64_t, 2>{1, 16}, tf::DType::f16);
    auto o1 = unwrap(fn.invoke("mlp", std::array{x1}, {}, trace_fn), "auto call1");
    check(fn.compile_count() == 1, "auto call 1 compiles static entry");

    auto o1b = unwrap(fn.invoke("mlp", std::array{x1}, {}, trace_fn), "auto call1b");
    check(fn.compile_count() == 1 && fn.cache_hit_count() == 1, "auto call 1b cache hit");
    check_close(download_as_f32(o1[0]), download_as_f32(o1b[0]), 1e-4f, "auto repeat match");

    auto x2 = upload_f32(make_random_f32(4 * 16, 504, 0.5f),
                         std::array<std::int64_t, 2>{4, 16}, tf::DType::f16);
    auto o2 = unwrap(fn.invoke("mlp", std::array{x2}, {}, trace_fn), "auto call2");
    check(fn.compile_count() == 2, "auto call 2 promotes to dynamic");

    auto x3 = upload_f32(make_random_f32(7 * 16, 505, 0.5f),
                         std::array<std::int64_t, 2>{7, 16}, tf::DType::f16);
    auto o3 = unwrap(fn.invoke("mlp", std::array{x3}, {}, trace_fn), "auto call3");
    check(fn.compile_count() == 2 && fn.cache_hit_count() == 2,
          "auto call 3 hits dynamic cache (no recompile)");
    auto ref3 = unwrap(ops::gelu(unwrap(ops::linear(x3, w, bias), "eager lin")), "eager gelu");
    check_close(download_as_f32(o3[0]), download_as_f32(ref3), 2e-2f, "auto call 3 vs eager");

    // Update captured weights via copy_() without recompiling.
    auto w_new = upload_f32(make_random_f32(16 * 16, 506, 0.5f),
                            std::array<std::int64_t, 2>{16, 16}, tf::DType::f16);
    unwrap_void(w.copy_(w_new), "w.copy_");
    auto o4 = unwrap(fn.invoke("mlp", std::array{x3}, {}, trace_fn), "auto call4 after copy_");
    check(fn.compile_count() == 2 && fn.cache_hit_count() == 3,
          "in-place copy_ reuses compiled kernel with updated weight");
    auto ref4 = unwrap(ops::gelu(unwrap(ops::linear(x3, w, bias), "eager lin4")), "eager gelu4");
    check_close(download_as_f32(o4[0]), download_as_f32(ref4), 2e-2f, "updated weight matches eager");
  }

  // 2. Multi-symbol reshape auto-pin retry + .item_double() trace error
  {
    tf::CompiledFunction fn({.dynamic = tf::DynamicMode::enabled});
    auto trace_retry = [](std::span<const tf::Tensor> args)
        -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
      const auto& sh = args[0].shape();
      auto flat = ops::reshape(args[0], std::array<std::int64_t, 2>{sh[0] * sh[1], sh[2]});
      if (!flat) return std::unexpected(flat.error());
      auto y = ops::gelu(*flat);
      if (!y) return std::unexpected(y.error());
      return std::vector<tf::Tensor>{std::move(*y)};
    };
    auto x = upload_f32(make_random_f32(2 * 8 * 16, 507, 1.0f),
                        std::array<std::int64_t, 3>{2, 8, 16});
    auto out = unwrap(fn.invoke("rsh_retry", std::array{x}, {}, trace_retry), "multi-sym reshape retry");
    check(out[0].shape() == std::vector<std::int64_t>({16, 16}), "reshape retry output shape [16,16]");

    tf::CompiledFunction fn_err({.dynamic = tf::DynamicMode::enabled});
    auto x1 = upload_f32(make_random_f32(4, 508, 1.0f), std::array<std::int64_t, 1>{4});
    auto bad_res = fn_err.invoke(
        "item_err", std::array{x1}, {},
        [](std::span<const tf::Tensor> args)
            -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
          auto s = ops::sum(args[0]);
          if (!s) return std::unexpected(s.error());
          auto it = s->item_double();
          if (!it) return std::unexpected(it.error());
          return std::vector<tf::Tensor>{*s};
        });
    check(!bad_res.has_value() && bad_res.error().is_trace_error,
          "item_double() during @compile trace sets is_trace_error = true");
  }

  // 3. Llama-1B Transformer Block: CompiledFunction vs Eager + IrDump (9 fused kernels, arena saved)
  {
    constexpr int H = 2048;
    constexpr int F = 5632;
    constexpr int Hq = 32;
    constexpr int Hkv = 8;
    constexpr int D = 64;
    constexpr int QkvOut = (Hq + Hkv + Hkv) * D;  // 3072
    constexpr int MaxS = 256;

    auto w_n1 = upload_f32(make_random_f32(H, 601, 0.5f), std::array<std::int64_t, 1>{H}, tf::DType::bf16);
    auto w_qkv = upload_f32(make_random_f32(QkvOut * H, 602, 0.05f),
                            std::array<std::int64_t, 2>{QkvOut, H}, tf::DType::bf16);
    auto w_o = upload_f32(make_random_f32(H * H, 603, 0.05f),
                          std::array<std::int64_t, 2>{H, H}, tf::DType::bf16);
    auto w_n2 = upload_f32(make_random_f32(H, 604, 0.5f), std::array<std::int64_t, 1>{H}, tf::DType::bf16);
    auto w_gu = upload_f32(make_random_f32(2 * F * H, 605, 0.05f),
                           std::array<std::int64_t, 2>{2 * F, H}, tf::DType::bf16);
    auto w_down = upload_f32(make_random_f32(H * F, 606, 0.05f),
                             std::array<std::int64_t, 2>{H, F}, tf::DType::bf16);

    std::vector<float> cos_v(MaxS * (D / 2)), sin_v(MaxS * (D / 2));
    for (int s = 0; s < MaxS; ++s) {
      for (int d = 0; d < D / 2; ++d) {
        const float freq = static_cast<float>(s) / std::pow(10000.0f, 2.0f * d / D);
        cos_v[s * (D / 2) + d] = std::cos(freq);
        sin_v[s * (D / 2) + d] = std::sin(freq);
      }
    }
    auto t_cos = upload_f32(cos_v, std::array<std::int64_t, 2>{MaxS, D / 2});
    auto t_sin = upload_f32(sin_v, std::array<std::int64_t, 2>{MaxS, D / 2});

    auto llama_block = [&](std::span<const tf::Tensor> args)
        -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
      const auto& x = args[0];
      const auto sym_sh = x.sym_shape();
      const auto& dB = sym_sh[0];
      const auto& dS = sym_sh[1];

      auto h1 = ops::rms_norm(x, w_n1, 1e-6f);
      if (!h1) return std::unexpected(h1.error());
      auto qkv = ops::linear(h1->out, w_qkv);
      if (!qkv) return std::unexpected(qkv.error());

      auto parts = ops::split(*qkv, std::array<std::int64_t, 3>{Hq * D, Hkv * D, Hkv * D}, 2);
      if (!parts) return std::unexpected(parts.error());

      auto q4 = ops::reshape_sym((*parts)[0], std::array{dB, dS, tf::SymInt::fixed(Hq), tf::SymInt::fixed(D)});
      auto k4 = ops::reshape_sym((*parts)[1], std::array{dB, dS, tf::SymInt::fixed(Hkv), tf::SymInt::fixed(D)});
      auto v4 = ops::reshape_sym((*parts)[2], std::array{dB, dS, tf::SymInt::fixed(Hkv), tf::SymInt::fixed(D)});
      if (!q4 || !k4 || !v4) return std::unexpected(tf::FrontendError{"reshape qkv failed"});

      auto rq = ops::rope(*q4, t_cos, t_sin, tf::AttentionLayoutKind::bshd);
      auto rk = ops::rope(*k4, t_cos, t_sin, tf::AttentionLayoutKind::bshd);
      if (!rq || !rk) return std::unexpected(tf::FrontendError{"rope failed"});

      auto attn = ops::scaled_dot_product_attention(
          *rq, *rk, *v4, {.layout = tf::AttentionLayoutKind::bshd, .is_causal = true});
      if (!attn) return std::unexpected(attn.error());

      auto merged = ops::reshape_sym(attn->out, std::array{dB, dS, tf::SymInt::fixed(H)});
      if (!merged) return std::unexpected(merged.error());
      auto o_proj = ops::linear(*merged, w_o);
      if (!o_proj) return std::unexpected(o_proj.error());
      auto resid1 = ops::add(x, *o_proj);
      if (!resid1) return std::unexpected(resid1.error());

      auto h2 = ops::rms_norm(*resid1, w_n2, 1e-6f);
      if (!h2) return std::unexpected(h2.error());
      auto gate_up = ops::linear(h2->out, w_gu);
      if (!gate_up) return std::unexpected(gate_up.error());
      auto gu_parts = ops::split(*gate_up, std::array<std::int64_t, 2>{F, F}, 2);
      if (!gu_parts) return std::unexpected(gu_parts.error());
      auto ffn_mid = ops::swiglu((*gu_parts)[0], (*gu_parts)[1]);
      if (!ffn_mid) return std::unexpected(ffn_mid.error());
      auto ffn_down = ops::linear(*ffn_mid, w_down);
      if (!ffn_down) return std::unexpected(ffn_down.error());
      auto out = ops::add(*resid1, *ffn_down);
      if (!out) return std::unexpected(out.error());
      return std::vector<tf::Tensor>{std::move(*out)};
    };

    auto x_large = upload_f32(make_random_f32(2 * 128 * H, 607, 0.5f),
                              std::array<std::int64_t, 3>{2, 128, H}, tf::DType::bf16);
    auto eager_ref = unwrap(llama_block(std::array{x_large}), "eager llama-1b");

    tf::CompiledFunction compiled_llama({
        .dynamic = tf::DynamicMode::enabled,
        .dynamic_dims = {{0, 0, {"B", 1, 8, 1}}, {0, 1, {"S", 1, 512, 16}}},
    });
    auto comp_out1 = unwrap(compiled_llama.invoke("llama1b", std::array{x_large}, {}, llama_block),
                            "compiled llama-1b run1");
    check_close(download_as_f32(comp_out1[0]), download_as_f32(eager_ref[0]), 6e-2f,
                "compiled Llama-1B vs eager");

    auto dump = compiled_llama.last_ir_dump();
    check(dump.has_value(), "last_ir_dump available");
    if (dump) {
      std::cout << "  [INFO] Llama-1B CompiledFunction: kernels=" << dump->num_kernels
                << ", arena=" << dump->arena_bytes
                << " bytes vs naive=" << dump->naive_temp_bytes << " bytes\n";
      check(dump->num_kernels == 9, "Llama-1B fused into 9 kernels");
      check(dump->arena_bytes < dump->naive_temp_bytes,
            "Static arena memory planning reduces peak temp allocation");
    }

    // Dynamic second call with smaller shape (B=1, S=64) must hit cache (0 recompiles).
    auto x_small = upload_f32(make_random_f32(1 * 64 * H, 608, 0.5f),
                              std::array<std::int64_t, 3>{1, 64, H}, tf::DType::bf16);
    auto eager_small = unwrap(llama_block(std::array{x_small}), "eager llama-1b small");
    auto comp_out2 = unwrap(compiled_llama.invoke("llama1b", std::array{x_small}, {}, llama_block),
                            "compiled llama-1b run2");
    check(compiled_llama.compile_count() == 1 && compiled_llama.cache_hit_count() == 1,
          "Llama-1B B=1,S=64 hits dynamic cache");
    check_close(download_as_f32(comp_out2[0]), download_as_f32(eager_small[0]), 6e-2f,
                "compiled Llama-1B small vs eager");
  }
}

void test_group6_optimizer_and_aliasing() {
  std::cout << "[Group 6] Testing Buffer Aliasing, Dynamic host_scalar, and Fused Optimizers...\n";

  // 1. Eager in-place aliasing + version bump
  {
    std::vector<float> init_v = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> delta_v = {2.0f, 4.0f, 6.0f, 8.0f};
    auto w = upload_f32(init_v, std::array<std::int64_t, 1>{4}, tf::DType::f32);
    auto d = upload_f32(delta_v, std::array<std::int64_t, 1>{4}, tf::DType::f32);
    void* orig_ptr = w.data_ptr();
    const auto v0 = w.version();
    unwrap_void(w.add_(d, tf::ScalarValue::from_f64(0.5)), "eager add_");
    check(w.data_ptr() == orig_ptr, "add_ keeps data_ptr unchanged");
    check(w.version() == v0 + 1, "add_ increments version");
    check_close(download_as_f32(w), std::array<float, 4>{2.0f, 4.0f, 6.0f, 8.0f}, 1e-5f,
                "eager add_ values");

    unwrap_void(w.mul_(tf::ScalarValue::from_f64(0.5)), "eager mul_");
    check(w.data_ptr() == orig_ptr && w.version() == v0 + 2, "mul_ keeps ptr and bumps version");
    check_close(download_as_f32(w), std::array<float, 4>{1.0f, 2.0f, 3.0f, 4.0f}, 1e-5f,
                "eager mul_ values");

    unwrap_void(w.zero_(), "eager zero_");
    check(w.data_ptr() == orig_ptr && w.version() == v0 + 3, "zero_ keeps ptr and bumps version");
    check_close(download_as_f32(w), std::array<float, 4>{0.0f, 0.0f, 0.0f, 0.0f}, 1e-6f,
                "eager zero_ values");
  }

  // 2. Compiled dynamic host_scalar (0 recompiles across lr) + input donation + fwd cache intact
  {
    auto w = upload_f32(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
                        std::array<std::int64_t, 2>{4, 2}, tf::DType::f32);
    auto g = upload_f32(std::vector<float>{0.5f, 0.5f, 1.0f, 1.0f, 1.5f, 1.5f, 2.0f, 2.0f},
                        std::array<std::int64_t, 2>{4, 2}, tf::DType::f32);
    auto x = upload_f32(std::vector<float>{1.0f, 0.0f, 0.0f, 1.0f},
                        std::array<std::int64_t, 2>{1, 4}, tf::DType::f32);
    void* orig_w_ptr = w.data_ptr();

    tf::CompiledFunction fwd_fn;
    auto fwd_trace = [](std::span<const tf::Tensor> a)
        -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
      auto y = ops::matmul(a[0], a[1]);
      if (!y) return std::unexpected(y.error());
      return std::vector<tf::Tensor>{*y};
    };
    auto y0 = unwrap(fwd_fn.invoke("fwd", std::array{x, w}, {}, fwd_trace), "fwd run 1");
    check(fwd_fn.compile_count() == 1, "fwd compiled once");

    tf::CompiledFunction upd_fn;
    auto upd_trace = [](std::span<const tf::Tensor> args, std::span<const tf::SymScalar> sc)
        -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
      tf::Tensor pw = args[0];
      if (auto r = pw.sub_(args[1], sc[0].to_scalar_value()); !r) return std::unexpected(r.error());
      return std::vector<tf::Tensor>{};
    };

    const double lrs[] = {0.1, 0.2, 0.5};
    std::vector<float> expected = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> grad_v = {0.5f, 0.5f, 1.0f, 1.0f, 1.5f, 1.5f, 2.0f, 2.0f};
    for (double lr : lrs) {
      unwrap(upd_fn.invoke_with_scalars("upd", std::array{w, g},
                                        std::array{tf::ScalarValue::from_f64(lr)}, upd_trace),
             "upd invoke_with_scalars");
      for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] -= static_cast<float>(lr) * grad_v[i];
      }
      check(w.data_ptr() == orig_w_ptr, "compiled sub_ keeps w.data_ptr unchanged");
    }
    check(upd_fn.compile_count() == 1 && upd_fn.cache_hit_count() == 2,
          "dynamic host_scalar lr triggers 0 recompiles across 3 different values");
    check_close(download_as_f32(w), expected, 1e-4f, "compiled aliased sub_ numerical");

    auto y1 = unwrap(fwd_fn.invoke("fwd", std::array{x, w}, {}, fwd_trace), "fwd run 2");
    check(fwd_fn.compile_count() == 1 && fwd_fn.cache_hit_count() == 1,
          "forward CompiledFunction hits cache after in-place w mutation");
    check_close(download_as_f32(y1[0]),
                std::array<float, 2>{expected[0] + expected[6], expected[1] + expected[7]}, 1e-4f,
                "forward reflects mutated w without recompilation");
    (void)y0;
  }

  // 3. Fused SGD step (momentum + weight_decay + nesterov)
  {
    std::vector<float> p_ref = {1.0f, -2.0f, 3.5f, 0.25f};
    std::vector<float> g_v = {0.4f, -0.8f, 1.2f, 0.1f};
    std::vector<float> m_ref(4, 0.0f);
    auto p = upload_f32(p_ref, std::array<std::int64_t, 1>{4}, tf::DType::f32);
    auto g = upload_f32(g_v, std::array<std::int64_t, 1>{4}, tf::DType::f32);
    void* p_ptr = p.data_ptr();

    tf::optim::SgdStepConfig cfg;
    cfg.momentum = 0.9;
    cfg.dampening = 0.0;
    cfg.weight_decay = 0.05;
    cfg.nesterov = true;
    std::optional<tf::Tensor> mom_buf;

    for (int step = 0; step < 3; ++step) {
      cfg.is_first_step = (step == 0);
      unwrap_void(tf::optim::sgd_step_(p, g, mom_buf, tf::ScalarValue::from_f64(0.1), cfg),
                  "sgd_step_");
      check(p.data_ptr() == p_ptr, "sgd_step_ keeps param data_ptr unchanged");
      for (std::size_t i = 0; i < 4; ++i) {
        float d = g_v[i] + 0.05f * p_ref[i];
        m_ref[i] = (step == 0) ? d : (0.9f * m_ref[i] + d);
        float upd = d + 0.9f * m_ref[i];
        p_ref[i] -= 0.1f * upd;
      }
    }
    check_close(download_as_f32(p), p_ref, 1e-4f, "sgd_step_ 3-step numerical");
  }

  // 4. Fused AdamW (f32 and bf16 + f32 master_param)
  {
    std::vector<float> p_ref = {1.0f, -1.5f, 2.0f, -0.5f};
    std::vector<float> g_v = {0.2f, -0.4f, 0.6f, -0.1f};
    std::vector<float> m_ref(4, 0.0f), v_ref(4, 0.0f);

    auto p = upload_f32(p_ref, std::array<std::int64_t, 1>{4}, tf::DType::f32);
    auto g = upload_f32(g_v, std::array<std::int64_t, 1>{4}, tf::DType::f32);
    auto m = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 1>{4}, tf::DType::f32, p.device()),
                    "adamw m");
    auto v = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 1>{4}, tf::DType::f32, p.device()),
                    "adamw v");
    void* p_ptr = p.data_ptr();

    tf::optim::AdamWStepConfig cfg;
    cfg.beta1 = 0.9;
    cfg.beta2 = 0.999;
    cfg.eps = 1e-8;
    cfg.weight_decay = 0.01;
    const double lr = 1e-2;
    for (int t = 1; t <= 3; ++t) {
      const double bc1 = 1.0 - std::pow(cfg.beta1, t);
      const double bc2 = 1.0 - std::pow(cfg.beta2, t);
      const double step_size = lr / bc1;
      const double inv_bc2_sqrt = 1.0 / std::sqrt(bc2);
      unwrap_void(tf::optim::adamw_step_(
                      p, g, m, v, std::nullopt, std::nullopt,
                      tf::ScalarValue::from_f64(step_size),
                      tf::ScalarValue::from_f64(inv_bc2_sqrt),
                      tf::ScalarValue::from_f64(lr), cfg),
                  "adamw_step_ f32");
      check(p.data_ptr() == p_ptr, "adamw_step_ f32 preserves data_ptr");
      for (std::size_t i = 0; i < 4; ++i) {
        m_ref[i] = 0.9f * m_ref[i] + 0.1f * g_v[i];
        v_ref[i] = 0.999f * v_ref[i] + 0.001f * g_v[i] * g_v[i];
        float mhat = m_ref[i] / static_cast<float>(bc1);
        float vhat = v_ref[i] / static_cast<float>(bc2);
        p_ref[i] = p_ref[i] * (1.0f - static_cast<float>(lr * cfg.weight_decay)) -
                   static_cast<float>(lr) * (mhat / (std::sqrt(vhat) + 1e-8f));
      }
    }
    check_close(download_as_f32(p), p_ref, 1e-4f, "adamw_step_ f32 numerical");

    // bf16 param + f32 master weight single-pass test
    std::vector<float> p_bf_ref = {1.0f, -1.5f, 2.0f, -0.5f};
    auto p_bf = upload_f32(p_bf_ref, std::array<std::int64_t, 1>{4}, tf::DType::bf16);
    auto g_bf = upload_f32(g_v, std::array<std::int64_t, 1>{4}, tf::DType::bf16);
    auto master = upload_f32(p_bf_ref, std::array<std::int64_t, 1>{4}, tf::DType::f32);
    auto m_bf = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 1>{4}, tf::DType::f32, p.device()),
                       "bf16 m");
    auto v_bf = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 1>{4}, tf::DType::f32, p.device()),
                       "bf16 v");
    void* p_bf_ptr = p_bf.data_ptr();
    const double bc1 = 1.0 - cfg.beta1;
    const double bc2 = 1.0 - cfg.beta2;
    unwrap_void(tf::optim::adamw_step_(
                    p_bf, g_bf, m_bf, v_bf, master, std::nullopt,
                    tf::ScalarValue::from_f64(lr / bc1),
                    tf::ScalarValue::from_f64(1.0 / std::sqrt(bc2)),
                    tf::ScalarValue::from_f64(lr), cfg),
                "adamw_step_ bf16 master");
    check(p_bf.data_ptr() == p_bf_ptr, "adamw_step_ bf16 preserves data_ptr");
    check_close(download_as_f32(master), download_as_f32(p_bf), 1e-2f,
                "adamw_step_ bf16 matches master_f32");
  }

  // 5. clip_grad_norm_ zero-sync device clipping
  {
    auto g1 = upload_f32(std::vector<float>{3.0f, 4.0f}, std::array<std::int64_t, 1>{2});
    auto g2 = upload_f32(std::vector<float>{12.0f}, std::array<std::int64_t, 1>{1});
    std::vector<tf::Tensor> grads = {g1, g2};
    auto total_norm = unwrap(tf::optim::clip_grad_norm_(grads, 6.5, 2.0, 1e-6), "clip_grad_norm_");
    check(total_norm.shape().empty() && total_norm.numel() == 1, "total_norm is 0-D scalar tensor");
    check_close(download_as_f32(total_norm), std::array<float, 1>{13.0f}, 1e-4f, "total_norm=13");
    check_close(download_as_f32(g1), std::array<float, 2>{1.5f, 2.0f}, 1e-4f, "g1 clipped x0.5");
    check_close(download_as_f32(g2), std::array<float, 1>{6.0f}, 1e-4f, "g2 clipped x0.5");
  }

  // 6. Muon + Newton-Schulz
  {
    auto p = upload_f32(make_random_f32(16 * 16, 701, 0.5f),
                        std::array<std::int64_t, 2>{16, 16}, tf::DType::f32);
    auto g = upload_f32(make_random_f32(16 * 16, 702, 0.5f),
                        std::array<std::int64_t, 2>{16, 16}, tf::DType::f32);
    auto mom = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 2>{16, 16}, tf::DType::f32, p.device()),
                      "muon mom");
    void* p_ptr = p.data_ptr();
    auto orth = unwrap(tf::optim::newton_schulz(g, 5), "newton_schulz");
    check(orth.shape() == g.shape(), "newton_schulz preserves shape");
    tf::optim::MuonStepConfig mcfg;
    mcfg.use_bf16_ns = false;
    unwrap_void(tf::optim::muon_step_(p, g, mom, tf::ScalarValue::from_f64(0.02), mcfg),
                "muon_step_");
    check(p.data_ptr() == p_ptr, "muon_step_ keeps param data_ptr");
    auto pv = download_as_f32(p);
    bool all_finite = true;
    for (float x : pv) {
      if (!std::isfinite(x)) all_finite = false;
    }
    check(all_finite, "muon_step_ produces finite weights");
  }

  // 7. FlatParamBucket alignment, rebinding, clip_grad_norm_, and single-kernel adamw_step
  {
    std::vector<float> p1_init(7, 1.0f);
    std::vector<float> p2_init(17, -2.0f);
    std::vector<float> g1_v(7, 0.3f);
    std::vector<float> g2_v(17, -0.4f);
    auto p1 = upload_f32(p1_init, std::array<std::int64_t, 1>{7});
    auto p2 = upload_f32(p2_init, std::array<std::int64_t, 1>{17});
    auto g1 = upload_f32(g1_v, std::array<std::int64_t, 1>{7});
    auto g2 = upload_f32(g2_v, std::array<std::int64_t, 1>{17});
    unwrap_void(p1.set_grad(g1), "set_grad p1");
    unwrap_void(p2.set_grad(g2), "set_grad p2");

    std::vector<tf::Tensor> bucket_params = {p1, p2};
    auto bucket = unwrap(tf::optim::FlatParamBucket::create(bucket_params, true, true, false, false),
                         "FlatParamBucket::create");
    check(bucket->total_active_elems() == 24, "active elems = 7 + 17");
    check(bucket->total_aligned_elems() == 256, "two non-multiple tensors padded to 128-elem blocks");
    check_close(download_as_f32(p1), p1_init, 1e-6f, "FlatParamBucket preserves p1 values");
    check_close(download_as_f32(p2), p2_init, 1e-6f, "FlatParamBucket preserves p2 values");

    const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(bucket->flat_param().data_ptr());
    const std::uintptr_t p1_addr = reinterpret_cast<std::uintptr_t>(p1.data_ptr());
    const std::uintptr_t p2_addr = reinterpret_cast<std::uintptr_t>(p2.data_ptr());
    check(p1_addr == base_addr && p2_addr == base_addr + 128 * sizeof(float),
          "p1/p2 rebound to 128-elem (>=256B) aligned slices inside flat_param");

    unwrap_void(bucket->sync_grads_from_params(), "sync_grads_from_params");
    const tf::optim::AdamWStepConfig cfg;
    const double lr = 1e-2;
    const double bc1 = 1.0 - cfg.beta1;
    const double bc2 = 1.0 - cfg.beta2;
    unwrap_void(bucket->adamw_step(tf::ScalarValue::from_f64(lr / bc1),
                                   tf::ScalarValue::from_f64(1.0 / std::sqrt(bc2)),
                                   tf::ScalarValue::from_f64(lr), cfg),
                "bucket adamw_step");
    check(reinterpret_cast<std::uintptr_t>(p1.data_ptr()) == p1_addr &&
              reinterpret_cast<std::uintptr_t>(p2.data_ptr()) == p2_addr,
          "bucket adamw_step keeps rebound slice pointers intact");

    // Verify p1/p2 changed accurately relative to single-tensor formula
    auto p1_after = download_as_f32(p1);
    float m_ref = 0.1f * 0.3f;
    float v_ref = 0.001f * 0.09f;
    float expected_p1 = 1.0f * (1.0f - 0.01f * 0.01f) -
                        0.01f * ((m_ref / static_cast<float>(bc1)) /
                                 (std::sqrt(v_ref / static_cast<float>(bc2)) + 1e-8f));
    check(std::abs(p1_after[0] - expected_p1) < 1e-4f, "bucket adamw_step p1[0] exact");
  }

  // 8. Split-K parallel reduction GPU correctness + BatchedMuonBucket parity
  {
    constexpr std::int64_t N = 262145;  // > 2 * 128 * 1024, odd size exercises tail mask too
    std::vector<float> xv(static_cast<std::size_t>(N));
    double expected_sum = 0.0;
    float expected_max = -1e30f;
    float expected_min = 1e30f;
    for (std::int64_t i = 0; i < N; ++i) {
      const float v = std::sin(static_cast<float>(i) * 0.0013f) * 0.25f;
      xv[static_cast<std::size_t>(i)] = v;
      expected_sum += static_cast<double>(v);
      expected_max = std::max(expected_max, v);
      expected_min = std::min(expected_min, v);
    }
    auto xt = upload_f32(xv, std::array<std::int64_t, 1>{N});
    auto s_res = unwrap(tf::sum(xt), "splitk sum");
    auto mx_res = unwrap(tf::max(xt), "splitk max");
    auto mn_res = unwrap(tf::min(xt), "splitk min");
    check(std::abs(unwrap(s_res.item_double(), "s item") - expected_sum) < 1e-2,
          "Split-K 0-D sum matches CPU reference");
    check(std::abs(static_cast<float>(unwrap(mx_res.item_double(), "mx item")) - expected_max) < 1e-6f,
          "Split-K 0-D max matches CPU reference");
    check(std::abs(static_cast<float>(unwrap(mn_res.item_double(), "mn item")) - expected_min) < 1e-6f,
          "Split-K 0-D min matches CPU reference");

    // 4 x 65536 few-row reduction
    std::vector<float> rows_v(4ULL * 65536ULL);
    std::vector<float> rows_ref(4, 0.0f);
    for (int r = 0; r < 4; ++r) {
      double acc = 0.0;
      for (int c = 0; c < 65536; ++c) {
        const float v = static_cast<float>(((r * 7 + c) % 19) - 9) * 0.01f;
        rows_v[static_cast<std::size_t>(r) * 65536ULL + static_cast<std::size_t>(c)] = v;
        acc += static_cast<double>(v);
      }
      rows_ref[static_cast<std::size_t>(r)] = static_cast<float>(acc);
    }
    auto rt = upload_f32(rows_v, std::array<std::int64_t, 2>{4, 65536});
    auto rs = unwrap(tf::sum(rt, std::array<std::int64_t, 1>{1}, false), "few-row splitk sum");
    check_close(download_as_f32(rs), rows_ref, 5e-3f, "Split-K few-row sum matches CPU reference");

    // BatchedMuonBucket vs individual muon_step_ parity (with master_param_f32)
    std::vector<float> w0_v(16 * 16), w1_v(16 * 16), g0_v(16 * 16), g1_v(16 * 16);
    for (std::size_t i = 0; i < 256; ++i) {
      w0_v[i] = 0.1f * std::sin(static_cast<float>(i));
      w1_v[i] = -0.1f * std::cos(static_cast<float>(i));
      g0_v[i] = 0.05f * std::cos(static_cast<float>(i) * 0.5f);
      g1_v[i] = -0.05f * std::sin(static_cast<float>(i) * 0.7f);
    }
    auto w0_ref = unwrap(upload_f32(w0_v, std::array<std::int64_t, 2>{16, 16}).to(tf::DType::bf16), "bf16");
    auto w1_ref = unwrap(upload_f32(w1_v, std::array<std::int64_t, 2>{16, 16}).to(tf::DType::bf16), "bf16");
    auto g0_ref = unwrap(upload_f32(g0_v, std::array<std::int64_t, 2>{16, 16}).to(tf::DType::bf16), "bf16");
    auto g1_ref = unwrap(upload_f32(g1_v, std::array<std::int64_t, 2>{16, 16}).to(tf::DType::bf16), "bf16");
    auto mom0 = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 2>{16, 16}, tf::DType::f32), "mom0");
    auto mom1 = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 2>{16, 16}, tf::DType::f32), "mom1");
    auto m0 = unwrap(w0_ref.to(tf::DType::f32), "m0");
    auto m1 = unwrap(w1_ref.to(tf::DType::f32), "m1");

    auto w0_b = unwrap(w0_ref.clone(), "w0_b");
    auto w1_b = unwrap(w1_ref.clone(), "w1_b");
    auto g0_b = unwrap(g0_ref.clone(), "g0_b");
    auto g1_b = unwrap(g1_ref.clone(), "g1_b");
    unwrap_void(w0_b.set_grad(g0_b), "set_grad w0_b");
    unwrap_void(w1_b.set_grad(g1_b), "set_grad w1_b");

    tf::optim::MuonStepConfig mcfg;
    mcfg.use_bf16_ns = false;
    mcfg.weight_decay = 0.01;
    unwrap_void(tf::optim::muon_step_(w0_ref, g0_ref, mom0, tf::ScalarValue::from_f64(0.02), mcfg, m0),
                "muon_step_ ref0");
    unwrap_void(tf::optim::muon_step_(w1_ref, g1_ref, mom1, tf::ScalarValue::from_f64(0.02), mcfg, m1),
                "muon_step_ ref1");

    std::vector<tf::Tensor> mparams{w0_b, w1_b};
    auto mbucket = unwrap(tf::optim::BatchedMuonBucket::create(mparams, true), "BatchedMuonBucket");
    unwrap_void(mbucket->muon_step(tf::ScalarValue::from_f64(0.02), mcfg), "mbucket muon_step");
    check_close(download_as_f32(w0_b), download_as_f32(w0_ref), 1e-3f,
                "BatchedMuonBucket bf16+master slice 0 parity");
    check_close(download_as_f32(w1_b), download_as_f32(w1_ref), 1e-3f,
                "BatchedMuonBucket bf16+master slice 1 parity");
  }
}

void test_group7_unified_autograd() {
  std::cout << "[Group 7] Unified Eager vs Compiled Autograd (Case A & Case B)...\n";
  // linear -> rms_norm -> silu -> linear -> sum
  constexpr std::int64_t B = 4;
  constexpr std::int64_t D = 8;
  constexpr std::int64_t H = 12;
  constexpr std::int64_t OutD = 3;

  auto make_vec = [](std::size_t n, float scale, float phase) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
      v[i] = scale * std::sin(static_cast<float>(i) * 0.37f + phase);
    }
    return v;
  };

  const auto x_v = make_vec(B * D, 0.5f, 0.1f);
  const auto w1_v = make_vec(H * D, 0.3f, 0.5f);
  const auto b1_v = make_vec(H, 0.2f, 1.1f);
  const auto gamma_v = [&]() {
    auto v = make_vec(H, 0.2f, 2.0f);
    for (float& x : v) x += 1.0f;
    return v;
  }();
  const auto w2_v = make_vec(OutD * H, 0.3f, 1.7f);
  const auto b2_v = make_vec(OutD, 0.15f, 2.5f);

  // --- (a) Eager reference ---
  auto x_e = upload_f32(x_v, std::array<std::int64_t, 2>{B, D});
  auto w1_e = upload_f32(w1_v, std::array<std::int64_t, 2>{H, D});
  auto b1_e = upload_f32(b1_v, std::array<std::int64_t, 1>{H});
  auto gamma_e = upload_f32(gamma_v, std::array<std::int64_t, 1>{H});
  auto w2_e = upload_f32(w2_v, std::array<std::int64_t, 2>{OutD, H});
  auto b2_e = upload_f32(b2_v, std::array<std::int64_t, 1>{OutD});
  for (tf::Tensor* t : {&x_e, &w1_e, &b1_e, &gamma_e, &w2_e, &b2_e}) {
    unwrap_void(t->set_requires_grad_checked(true), "eager req_grad");
  }

  auto run_step = [](const tf::Tensor& x, const tf::Tensor& w1, const tf::Tensor& b1,
                     const tf::Tensor& gamma, const tf::Tensor& w2,
                     const tf::Tensor& b2) -> std::expected<tf::Tensor, tf::FrontendError> {
    auto h1 = tf::linear(x, w1, b1);
    if (!h1) return std::unexpected(h1.error());
    auto rn = tf::rms_norm(*h1, gamma, 1e-5f, false);
    if (!rn) return std::unexpected(rn.error());
    auto act = tf::silu(rn->out);
    if (!act) return std::unexpected(act.error());
    auto h2 = tf::linear(*act, w2, b2);
    if (!h2) return std::unexpected(h2.error());
    auto loss = tf::sum(*h2);
    if (!loss) return std::unexpected(loss.error());
    if (auto br = loss->backward(); !br) return std::unexpected(br.error());
    return *loss;
  };

  auto loss_e = unwrap(run_step(x_e, w1_e, b1_e, gamma_e, w2_e, b2_e), "eager step");
  check(!x_e.grad()->defined() ? false : true, "eager x.grad populated");

  // --- (b) Compiled Case B (grad == None on weights, hidden writeback outputs) ---
  {
    auto w1_c = upload_f32(w1_v, std::array<std::int64_t, 2>{H, D});
    auto b1_c = upload_f32(b1_v, std::array<std::int64_t, 1>{H});
    auto gamma_c = upload_f32(gamma_v, std::array<std::int64_t, 1>{H});
    auto w2_c = upload_f32(w2_v, std::array<std::int64_t, 2>{OutD, H});
    auto b2_c = upload_f32(b2_v, std::array<std::int64_t, 1>{OutD});
    for (tf::Tensor* t : {&w1_c, &b1_c, &gamma_c, &w2_c, &b2_c}) {
      unwrap_void(t->set_requires_grad_checked(true), "caseB req_grad");
    }

    tf::CompileOptions opts;
    opts.dynamic = tf::DynamicMode::disabled;
    tf::CompiledFunction cf(opts);

    auto trace_fn = [&](std::span<const tf::Tensor> args)
        -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
      auto loss = run_step(args[0], w1_c, b1_c, gamma_c, w2_c, b2_c);
      if (!loss) return std::unexpected(loss.error());
      return std::vector<tf::Tensor>{*loss};
    };

    auto x_c = upload_f32(x_v, std::array<std::int64_t, 2>{B, D});
    auto out1 = unwrap(cf.invoke("case_b", std::array{x_c}, {}, trace_fn), "caseB call 1");
    check(cf.compile_count() == 1, "Case B compile_count == 1 after first call");
    check(std::abs(static_cast<float>(unwrap(out1[0].item_double(), "l1")) -
                   static_cast<float>(unwrap(loss_e.item_double(), "le"))) < 1e-4f,
          "Case B loss matches eager");
    check(w1_c.grad().has_value() && b1_c.grad().has_value() && gamma_c.grad().has_value() &&
              w2_c.grad().has_value() && b2_c.grad().has_value(),
          "Case B weights have .grad populated after call 1");
    check_close(download_as_f32(*w1_c.grad()), download_as_f32(*w1_e.grad()), 1e-4f,
                "Case B w1.grad parity");
    check_close(download_as_f32(*b1_c.grad()), download_as_f32(*b1_e.grad()), 1e-4f,
                "Case B b1.grad parity");
    check_close(download_as_f32(*gamma_c.grad()), download_as_f32(*gamma_e.grad()), 1e-4f,
                "Case B gamma.grad parity");
    check_close(download_as_f32(*w2_c.grad()), download_as_f32(*w2_e.grad()), 1e-4f,
                "Case B w2.grad parity");
    check_close(download_as_f32(*b2_c.grad()), download_as_f32(*b2_e.grad()), 1e-4f,
                "Case B b2.grad parity");

    // Zero grads, call a second time to verify cache hit (compile_count still 1) and grad parity
    for (tf::Tensor* t : {&w1_c, &b1_c, &gamma_c, &w2_c, &b2_c}) {
      unwrap_void(t->zero_grad_(true), "zero_grad_(true)");
    }
    auto out2 = unwrap(cf.invoke("case_b", std::array{x_c}, {}, trace_fn), "caseB call 2");
    check(cf.compile_count() == 1, "Case B call 2 is a cache hit (compile_count == 1)");
    check_close(download_as_f32(*w1_c.grad()), download_as_f32(*w1_e.grad()), 1e-4f,
                "Case B call 2 w1.grad parity");
  }

  // --- (c) Compiled Case A (pre-allocated bucket .grad, in-place accumulation, 0 recompiles) ---
  {
    auto w1_a = upload_f32(w1_v, std::array<std::int64_t, 2>{H, D});
    auto b1_a = upload_f32(b1_v, std::array<std::int64_t, 1>{H});
    auto gamma_a = upload_f32(gamma_v, std::array<std::int64_t, 1>{H});
    auto w2_a = upload_f32(w2_v, std::array<std::int64_t, 2>{OutD, H});
    auto b2_a = upload_f32(b2_v, std::array<std::int64_t, 1>{OutD});
    for (tf::Tensor* t : {&w1_a, &b1_a, &gamma_a, &w2_a, &b2_a}) {
      unwrap_void(t->set_requires_grad_checked(true), "caseA req_grad");
      unwrap_void(t->set_grad(unwrap(tf::Tensor::zeros(t->shape(), t->dtype(), t->device()),
                                     "prealloc grad")),
                  "caseA set_grad");
    }
    void* const w1_grad_ptr = w1_a.grad()->data_ptr();

    tf::CompileOptions opts;
    opts.dynamic = tf::DynamicMode::disabled;
    tf::CompiledFunction cf(opts);
    auto trace_fn = [&](std::span<const tf::Tensor> args)
        -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
      auto loss = run_step(args[0], w1_a, b1_a, gamma_a, w2_a, b2_a);
      if (!loss) return std::unexpected(loss.error());
      return std::vector<tf::Tensor>{*loss};
    };

    auto x_a = upload_f32(x_v, std::array<std::int64_t, 2>{B, D});
    unwrap(cf.invoke("case_a", std::array{x_a}, {}, trace_fn), "caseA call 1");
    check(cf.compile_count() == 1, "Case A compile_count == 1");
    check(w1_a.grad()->data_ptr() == w1_grad_ptr, "Case A updated pre-allocated .grad in-place");
    check_close(download_as_f32(*w1_a.grad()), download_as_f32(*w1_e.grad()), 1e-4f,
                "Case A step 1 w1.grad parity");

    // Second call without zero_grad_ accumulates 2x gradient into the exact same pre-allocated buffer!
    unwrap(cf.invoke("case_a", std::array{x_a}, {}, trace_fn), "caseA call 2");
    check(cf.compile_count() == 1, "Case A step 2 is a cache hit (compile_count == 1)");
    check(w1_a.grad()->data_ptr() == w1_grad_ptr, "Case A step 2 preserves pre-allocated ptr");
    auto expected_2x = download_as_f32(*w1_e.grad());
    for (float& v : expected_2x) v *= 2.0f;
    check_close(download_as_f32(*w1_a.grad()), expected_2x, 1e-4f,
                "Case A step 2 accumulated 2x grad in-place");
  }
}

void test_group8_llm_training_primitives() {
  std::cout << "[Group 8] Testing PRNG/Init, Eager CE Backward, Dropout, Masking, Chunked CE, "
               "Autocast, GradScaler, Kahan/SR, Serialization, and SymInt B*S...\n";

  // 1. PRNG, Generator, init::* (including orthogonal_ QR)
  {
    tf::Generator g1(tr::Device::cuda(0), 42ULL);
    tf::Generator g2(tr::Device::cuda(0), 42ULL);
    auto r1 = unwrap(tf::randn(std::array<std::int64_t, 2>{64, 64}, tf::DType::f32, tr::Device::cuda(0), g1),
                     "randn g1");
    auto r2 = unwrap(tf::randn(std::array<std::int64_t, 2>{64, 64}, tf::DType::f32, tr::Device::cuda(0), g2),
                     "randn g2");
    check_close(download_as_f32(r1), download_as_f32(r2), 0.0f, "Generator reproducibility");

    auto ri = unwrap(tf::randint(10, 50, std::array<std::int64_t, 1>{128}, tf::DType::i32, tr::Device::cuda(0), g1),
                     "randint");
    auto ri_cpu = unwrap(ri.to(tr::Device::cpu()), "randint cpu");
    const auto* ri_ptr = static_cast<const std::int32_t*>(ri_cpu.data_ptr());
    bool bounds_ok = true;
    for (int i = 0; i < 128; ++i) {
      if (ri_ptr[i] < 10 || ri_ptr[i] >= 50) bounds_ok = false;
    }
    check(bounds_ok, "randint bounds [10, 50)");

    auto w_orth = unwrap(tf::Tensor::empty(std::array<std::int64_t, 2>{16, 16}, tf::DType::f32, tr::Device::cuda(0)),
                         "w_orth empty");
    unwrap_void(tf::init::orthogonal_(w_orth, 1.0, g1), "orthogonal_");
    auto wt = unwrap(ops::transpose(w_orth, 0, 1), "orth transpose");
    auto qqt = unwrap(ops::matmul(w_orth, wt), "orth Q*Q^T");
    auto qqt_h = download_as_f32(qqt);
    float max_eye_err = 0.0f;
    for (int i = 0; i < 16; ++i) {
      for (int j = 0; j < 16; ++j) {
        const float target = (i == j) ? 1.0f : 0.0f;
        max_eye_err = std::max(max_eye_err, std::abs(qqt_h[i * 16 + j] - target));
      }
    }
    check(max_eye_err < 1e-4f, "orthogonal_ produces orthonormal rows/cols");

    auto w_tn = unwrap(tf::Tensor::empty(std::array<std::int64_t, 2>{32, 32}, tf::DType::f32, tr::Device::cuda(0)),
                       "w_tn empty");
    unwrap_void(tf::init::trunc_normal_(w_tn, 0.0, 0.5, -1.0, 1.0, g1), "trunc_normal_");
    auto tn_h = download_as_f32(w_tn);
    bool tn_ok = true;
    for (float v : tn_h) {
      if (v < -1.0001f || v > 1.0001f) tn_ok = false;
    }
    check(tn_ok, "trunc_normal_ respects [-1, 1] bounds");
  }

  // 2. Eager cross_entropy backward (mean, sum, none with label_smoothing & ignore_index)
  {
    auto logits = upload_f32(make_random_f32(4 * 6, 801, 0.8f), std::array<std::int64_t, 2>{4, 6});
    unwrap_void(logits.set_requires_grad_checked(true), "ce logits req_grad");
    std::vector<std::int64_t> t_vec{1, -100, 4, 2};
    auto targets = unwrap(tf::Tensor::from_host_bytes(
        t_vec.data(), t_vec.size() * sizeof(std::int64_t),
        std::array<std::int64_t, 1>{4}, tf::DType::i64, tr::Device::cuda(0)), "ce targets");

    auto ce = unwrap(ops::cross_entropy(logits, targets, tf::LossReductionKind::mean, -100, 0.1f, false),
                     "ce eager mean");
    unwrap_void(tf::autograd::backward(ce.loss), "ce eager mean backward");
    check(logits.grad().has_value(), "ce eager mean produced logits.grad");
    auto gx = download_as_f32(*logits.grad());
    float ignored_row_norm = 0.0f;
    for (int c = 0; c < 6; ++c) ignored_row_norm += std::abs(gx[1 * 6 + c]);
    check(ignored_row_norm < 1e-6f, "ce eager ignore_index=-100 row has 0 grad");
  }

  // 3. Dropout forward + zero-memory backward & tril/triu/masked_fill
  {
    auto x = unwrap(tf::Tensor::ones(std::array<std::int64_t, 2>{64, 64}, tf::DType::f32, tr::Device::cuda(0)),
                    "drop x");
    unwrap_void(x.set_requires_grad_checked(true), "drop req_grad");
    auto y = unwrap(ops::dropout(x, 0.4, true), "dropout fwd");
    auto ys = download_as_f32(y);
    int zeros = 0;
    double mean_val = 0.0;
    for (float v : ys) {
      if (v == 0.0f) zeros++;
      mean_val += v;
    }
    mean_val /= ys.size();
    check(zeros > 1000 && zeros < 2300, "dropout zero rate around 0.4");
    check(std::abs(mean_val - 1.0) < 0.08, "inverted dropout preserves expected value ~1");

    auto loss = unwrap(ops::sum(y), "drop sum");
    unwrap_void(tf::autograd::backward(loss), "drop backward");
    auto gx = download_as_f32(*x.grad());
    bool mask_match = true;
    for (std::size_t i = 0; i < ys.size(); ++i) {
      if (std::abs(gx[i] - ys[i]) > 1e-5f) mask_match = false;
    }
    check(mask_match, "dropout backward reproduces exact forward keep mask / (1-p)");

    auto m = unwrap(tf::Tensor::ones(std::array<std::int64_t, 2>{4, 4}, tf::DType::f32, tr::Device::cuda(0)),
                    "tril m");
    auto tl = unwrap(ops::tril(m, 0), "tril");
    auto tu = unwrap(ops::triu(m, 1), "triu");
    auto tl_h = download_as_f32(tl);
    auto tu_h = download_as_f32(tu);
    check(tl_h[0 * 4 + 1] == 0.0f && tl_h[2 * 4 + 1] == 1.0f && tu_h[0 * 4 + 1] == 1.0f &&
              tu_h[1 * 4 + 1] == 0.0f,
          "tril and triu mask entries match");
  }

  // 4. chunked_linear_cross_entropy value + gradient parity vs full linear + cross_entropy
  {
    const std::int64_t N = 20, D = 8, V = 16;
    auto x_v = make_random_f32(N * D, 804, 0.5f);
    auto w_v = make_random_f32(V * D, 805, 0.4f);
    auto b_v = make_random_f32(V, 806, 0.2f);
    std::vector<std::int64_t> t_v(N);
    for (int i = 0; i < N; ++i) t_v[i] = (i % 5 == 1) ? -100 : (i * 3) % V;
    auto targets = unwrap(tf::Tensor::from_host_bytes(
        t_v.data(), t_v.size() * sizeof(std::int64_t),
        std::array<std::int64_t, 1>{N}, tf::DType::i64, tr::Device::cuda(0)), "cce targets");

    auto x1 = upload_f32(x_v, std::array<std::int64_t, 2>{N, D});
    auto w1 = upload_f32(w_v, std::array<std::int64_t, 2>{V, D});
    auto b1 = upload_f32(b_v, std::array<std::int64_t, 1>{V});
    unwrap_void(x1.set_requires_grad_checked(true), "x1 rg");
    unwrap_void(w1.set_requires_grad_checked(true), "w1 rg");
    unwrap_void(b1.set_requires_grad_checked(true), "b1 rg");
    auto logits_ref = unwrap(ops::linear(x1, w1, b1), "ref linear");
    auto ce_ref = unwrap(ops::cross_entropy(logits_ref, targets, tf::LossReductionKind::mean, -100, 0.1f),
                         "ref ce");
    unwrap_void(tf::autograd::backward(ce_ref.loss), "ref ce bwd");

    auto x2 = upload_f32(x_v, std::array<std::int64_t, 2>{N, D});
    auto w2 = upload_f32(w_v, std::array<std::int64_t, 2>{V, D});
    auto b2 = upload_f32(b_v, std::array<std::int64_t, 1>{V});
    unwrap_void(x2.set_requires_grad_checked(true), "x2 rg");
    unwrap_void(w2.set_requires_grad_checked(true), "w2 rg");
    unwrap_void(b2.set_requires_grad_checked(true), "b2 rg");
    auto loss_c = unwrap(ops::chunked_linear_cross_entropy(
        x2, w2, targets, b2, tf::LossReductionKind::mean, -100, 0.1f, 6), "chunked lce");
    unwrap_void(tf::autograd::backward(loss_c), "chunked lce bwd");

    check(std::abs(unwrap(loss_c.item_double(), "lc") - unwrap(ce_ref.loss.item_double(), "lr")) < 1e-4,
          "chunked_linear_cross_entropy loss parity");
    check_close(download_as_f32(*x2.grad()), download_as_f32(*x1.grad()), 1e-4f, "chunked lce dx parity");
    check_close(download_as_f32(*w2.grad()), download_as_f32(*w1.grad()), 1e-4f, "chunked lce dw parity");
    check_close(download_as_f32(*b2.grad()), download_as_f32(*b1.grad()), 1e-4f, "chunked lce db parity");
  }

  // 5. AutocastGuard, GradScaler device-side helpers, and Kahan BF16 accumulation
  {
    auto a = upload_f32(make_random_f32(16 * 16, 807, 0.5f), std::array<std::int64_t, 2>{16, 16});
    auto b = upload_f32(make_random_f32(16 * 16, 808, 0.5f), std::array<std::int64_t, 2>{16, 16});
    {
      ops::AutocastGuard guard(tf::DType::bf16, true);
      auto mm = unwrap(ops::matmul(a, b), "autocast bf16 mm");
      check(mm.dtype() == tf::DType::bf16, "AutocastGuard casts f32 matmul inputs to bf16");
    }
    check(!ops::is_autocast_enabled(), "AutocastGuard restores state on exit");

    // Kahan compensation allows tiny BF16 updates that would vanish under standard RTNE truncation.
    auto p_kahan = unwrap(tf::Tensor::ones(std::array<std::int64_t, 1>{8}, tf::DType::bf16, tr::Device::cuda(0)),
                          "p_kahan");
    auto p_naive = unwrap(tf::Tensor::ones(std::array<std::int64_t, 1>{8}, tf::DType::bf16, tr::Device::cuda(0)),
                          "p_naive");
    auto kcomp = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 1>{8}, tf::DType::bf16, tr::Device::cuda(0)),
                        "kcomp");
    auto g = unwrap(tf::Tensor::full(std::array<std::int64_t, 1>{8}, tf::ScalarValue::from_f64(1.0),
                                     tf::DType::bf16, tr::Device::cuda(0)), "kahan g");
    auto m1 = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 1>{8}, tf::DType::f32, tr::Device::cuda(0)), "m1");
    auto v1 = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 1>{8}, tf::DType::f32, tr::Device::cuda(0)), "v1");
    auto m2 = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 1>{8}, tf::DType::f32, tr::Device::cuda(0)), "m2");
    auto v2 = unwrap(tf::Tensor::zeros(std::array<std::int64_t, 1>{8}, tf::DType::f32, tr::Device::cuda(0)), "v2");

    tf::optim::AdamWStepConfig kcfg{.beta1 = 0.9, .beta2 = 0.999, .eps = 1e-8, .weight_decay = 0.0,
                                    .use_kahan = true};
    tf::optim::AdamWStepConfig ncfg{.beta1 = 0.9, .beta2 = 0.999, .eps = 1e-8, .weight_decay = 0.0};
    // Tiny lr (5e-4 < bf16 ULP 0.0078 around 1.0): standard bf16 truncates every step; 20 Kahan steps cross ULP!
    for (int s = 1; s <= 20; ++s) {
      const double bc1 = 1.0 - std::pow(0.9, s);
      const double bc2 = 1.0 - std::pow(0.999, s);
      const double ss = 5e-4 / bc1;
      const double ibc2 = 1.0 / std::sqrt(bc2);
      unwrap_void(tf::optim::adamw_step_(
          p_kahan, g, m1, v1, std::nullopt, std::nullopt,
          tf::ScalarValue::from_f64(ss), tf::ScalarValue::from_f64(ibc2),
          tf::ScalarValue::from_f64(5e-4), kcfg, kcomp), "kahan step");
      unwrap_void(tf::optim::adamw_step_(
          p_naive, g, m2, v2, std::nullopt, std::nullopt,
          tf::ScalarValue::from_f64(ss), tf::ScalarValue::from_f64(ibc2),
          tf::ScalarValue::from_f64(5e-4), ncfg), "naive step");
    }
    const float pk_val = download_as_f32(p_kahan)[0];
    const float pn_val = download_as_f32(p_naive)[0];
    check(pk_val < 0.995f && std::abs(pn_val - 1.0f) < 1e-4f,
          "Kahan compensation accumulates sub-ULP BF16 AdamW updates");
  }

  // 6. Native binary checkpoint save_tensors / load_tensors (bf16 bit-exact)
  {
    const auto ckpt_path = (std::filesystem::temp_directory_path() / "tf_gpu_test_ckpt.tfbin").string();
    auto w_bf16 = unwrap(ops::cast(
        upload_f32(make_random_f32(12, 809, 1.0f), std::array<std::int64_t, 2>{3, 4}), tf::DType::bf16),
        "bf16 ckpt tensor");
    std::vector<std::int64_t> idx_v{7, 8, 9};
    auto t_i64 = unwrap(tf::Tensor::from_host_bytes(
        idx_v.data(), idx_v.size() * sizeof(std::int64_t),
        std::array<std::int64_t, 1>{3}, tf::DType::i64, tr::Device::cuda(0)), "i64 ckpt");
    std::array<tf::NamedTensor, 2> to_save{
        tf::NamedTensor{"w", w_bf16},
        tf::NamedTensor{"idx", t_i64},
    };
    unwrap_void(ops::save_tensors(ckpt_path, to_save), "save_tensors");
    auto loaded = unwrap(ops::load_tensors(ckpt_path, tr::Device::cuda(0)), "load_tensors");
    std::filesystem::remove(ckpt_path);
    check(loaded.size() == 2 && loaded[0].name == "w" && loaded[0].tensor.dtype() == tf::DType::bf16 &&
              loaded[1].name == "idx" && loaded[1].tensor.dtype() == tf::DType::i64,
          "load_tensors restored names/dtypes");
    check_close(download_as_f32(loaded[0].tensor), download_as_f32(w_bf16), 0.0f,
                "load_tensors bit-exact bf16");
  }

  // 7. Dual-dynamic (B, S) CompiledFunction with B*S reshape_sym + Dropout + SDPA(dropout_p)
  {
    const std::int64_t H = 16;
    auto w = upload_f32(make_random_f32(H * H, 810, 0.2f), std::array<std::int64_t, 2>{H, H});
    unwrap_void(w.set_requires_grad_checked(true), "dyn bs w rg");
    tf::CompiledFunction cf({
        .dynamic = tf::DynamicMode::enabled,
        .dynamic_dims = {{0, 0, {"B", 1, 8, 1}}, {0, 1, {"S", 1, 64, 4}}},
    });
    auto dyn_step = [&](std::span<const tf::Tensor> args)
        -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
      const auto& x = args[0];
      const auto sym_sh = x.sym_shape();
      const auto bs_dim = sym_sh[0] * sym_sh[1];
      auto flat = ops::reshape_sym(x, std::array{bs_dim, tf::SymInt::fixed(H)});
      if (!flat) return std::unexpected(flat.error());
      auto dropped = ops::dropout(*flat, 0.1, false);
      if (!dropped) return std::unexpected(dropped.error());
      auto y = ops::linear(*dropped, w);
      if (!y) return std::unexpected(y.error());
      auto loss = ops::sum(*y);
      if (!loss) return std::unexpected(loss.error());
      auto gs = tf::autograd::grad(std::array{*loss}, std::array{w});
      if (!gs) return std::unexpected(gs.error());
      return std::vector<tf::Tensor>{*loss, *(*gs)[0]};
    };
    auto x1 = upload_f32(make_random_f32(2 * 12 * H, 811, 0.3f), std::array<std::int64_t, 3>{2, 12, H});
    auto x2 = upload_f32(make_random_f32(3 * 20 * H, 812, 0.3f), std::array<std::int64_t, 3>{3, 20, H});
    auto o1 = unwrap(cf.invoke("dyn_bs_step", std::array{x1}, {}, dyn_step), "dyn bs run1");
    auto o2 = unwrap(cf.invoke("dyn_bs_step", std::array{x2}, {}, dyn_step), "dyn bs run2");
    check(cf.compile_count() == 1 && cf.cache_hit_count() == 1 && o1[1].shape() == o2[1].shape(),
          "Dual-dynamic B*S reshape + LinearBackward compiles once across changing (B, S)");
  }
}

void test_group9_cpp_dx_and_ergonomics() {
  std::cout << "[Group 9] Testing C++ DX (ScalarValue, initializer_list, from/to_vector, compile(), "
               "autograd::checkpoint, checkpoint metadata)...\n";

  // 1. ScalarValue implicit construction + initializer_list shapes + from_vector/to_vector + slice_axis
  {
    std::vector<float> vals{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    auto t = unwrap(tf::Tensor::from_vector(vals, {2, 3}), "from_vector");
    auto scaled = unwrap(ops::add(unwrap(ops::mul(t, 2.0), "mul 2.0"), 0.5), "add 0.5");
    auto sl = unwrap(ops::slice_axis(scaled, 1, 1, 3), "slice_axis");
    check(sl.shape() == std::vector<std::int64_t>({2, 2}), "slice_axis shape {2,2}");
    auto vec = unwrap(sl.to_vector<float>(), "to_vector");
    check_close(vec, std::array<float, 4>{4.5f, 6.5f, 10.5f, 12.5f}, 1e-5f,
                "ScalarValue + slice_axis + to_vector");

    auto rs = unwrap(ops::reshape(t, {3, 2}), "reshape init_list");
    auto s_row = unwrap(ops::sum(rs, {1}, true), "sum init_list");
    check(s_row.shape() == std::vector<std::int64_t>({3, 1}), "sum init_list shape");
  }

  // 2. Templated tf::compile() with Tensor + SymScalar + tuple return
  {
    auto compiled = tf::compile(
        [](const tf::Tensor& x, const tf::SymScalar& alpha)
            -> std::expected<std::tuple<tf::Tensor, tf::Tensor>, tf::FrontendError> {
          auto y = ops::silu(x);
          if (!y) return std::unexpected(y.error());
          auto z = ops::mul(*y, alpha.to_scalar_value());
          if (!z) return std::unexpected(z.error());
          auto s = ops::sum(*z);
          if (!s) return std::unexpected(s.error());
          return std::tuple<tf::Tensor, tf::Tensor>{std::move(*z), std::move(*s)};
        });

    auto x = unwrap(tf::Tensor::from_vector(std::vector<float>{0.5f, -0.5f, 1.0f, 2.0f}, {2, 2}),
                    "compile x");
    auto [z1, s1] = unwrap(compiled(x, 2.0), "compile call 1");
    auto [z2, s2] = unwrap(compiled(x, 3.0), "compile call 2");
    check(compiled.compile_count() == 1 && compiled.cache_hit_count() == 1,
          "C++ tf::compile zero recompile across dynamic scalar");
    check(std::abs(unwrap(s2.item_double(), "s2") - 1.5 * unwrap(s1.item_double(), "s1")) < 1e-4,
          "C++ tf::compile tuple output scalar scaling");
  }

  // 3. C++ autograd::checkpoint() parity
  {
    auto x1 = unwrap(tf::Tensor::from_vector(make_random_f32(16, 901, 0.5f), {4, 4}), "ckpt x1");
    auto w1 = unwrap(tf::Tensor::from_vector(make_random_f32(16, 902, 0.5f), {4, 4}), "ckpt w1");
    auto x2 = unwrap(x1.clone(), "ckpt x2");
    auto w2 = unwrap(w1.clone(), "ckpt w2");
    unwrap_void(x1.set_requires_grad_checked(true), "x1 rg");
    unwrap_void(w1.set_requires_grad_checked(true), "w1 rg");
    unwrap_void(x2.set_requires_grad_checked(true), "x2 rg");
    unwrap_void(w2.set_requires_grad_checked(true), "w2 rg");

    auto block = [](const tf::Tensor& a, const tf::Tensor& b)
        -> std::expected<tf::Tensor, tf::FrontendError> {
      auto h = ops::matmul(a, b);
      if (!h) return std::unexpected(h.error());
      auto act = ops::silu(*h);
      if (!act) return std::unexpected(act.error());
      return ops::matmul(*act, b);
    };

    auto y1 = unwrap(block(x1, w1), "ref block");
    unwrap_void(tf::autograd::backward(unwrap(ops::sum(y1), "ref sum")), "ref bwd");

    auto y2 = unwrap(tf::autograd::checkpoint(block, x2, w2), "ckpt block");
    unwrap_void(tf::autograd::backward(unwrap(ops::sum(y2), "ckpt sum")), "ckpt bwd");

    check_close(unwrap(y2.to_vector<float>(), "y2"), unwrap(y1.to_vector<float>(), "y1"), 1e-4f,
                "cpp checkpoint fwd parity");
    check_close(unwrap(x2.grad()->to_vector<float>(), "gx2"),
                unwrap(x1.grad()->to_vector<float>(), "gx1"), 1e-4f, "cpp checkpoint dx parity");
    check_close(unwrap(w2.grad()->to_vector<float>(), "gw2"),
                unwrap(w1.grad()->to_vector<float>(), "gw1"), 1e-4f, "cpp checkpoint dw parity");
  }

  // 4. Checkpoint v2 metadata save/load
  {
    const auto ckpt_path = (std::filesystem::temp_directory_path() / "tf_cpp_meta_v2.tfckpt").string();
    auto w = unwrap(tf::Tensor::zeros({2, 3}, tf::DType::bf16), "meta w");
    std::array<tf::NamedTensor, 1> ts{tf::NamedTensor{"w", w}};
    std::array<tf::MetadataEntry, 2> meta{
        tf::MetadataEntry{"step", "42"},
        tf::MetadataEntry{"preset", "1b_a01b"},
    };
    unwrap_void(ops::save_tensors(ckpt_path, ts, meta), "save v2");
    auto only_meta = unwrap(ops::load_tensor_metadata(ckpt_path), "load meta");
    auto full = unwrap(ops::load_checkpoint_data(ckpt_path, tr::Device::cuda(0)), "load v2");
    std::filesystem::remove(ckpt_path);
    check(only_meta.size() == 2 && only_meta[0].key == "step" && only_meta[0].value == "42" &&
              only_meta[1].key == "preset" && only_meta[1].value == "1b_a01b",
          "checkpoint metadata v2 roundtrip");
    check(full.tensors.size() == 1 && full.tensors[0].name == "w" &&
              full.tensors[0].tensor.dtype() == tf::DType::bf16,
          "checkpoint v2 tensor payload");
  }
}

void test_group10_cache_canonicalization() {
  std::cout << "[Group 10] Cache canonicalization (leaf_grad reallocation, prefix slice, zombie pruning)...\n";

  // 1. LeafGradAliasGuard decoupling: reallocating w.grad with matching shape/dtype reuses compiled graph.
  {
    auto w = unwrap(tf::Tensor::ones({2, 4}, tf::DType::f32), "lg w");
    unwrap_void(w.set_requires_grad_checked(true), "lg w rg");
    unwrap_void(w.set_grad(unwrap(tf::Tensor::zeros({2, 4}, tf::DType::f32), "lg g0")), "lg set_grad0");

    tf::CompiledFunction cf(tf::CompileOptions{.dynamic = tf::DynamicMode::enabled});
    auto body = [&](std::span<const tf::Tensor> args)
        -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
      auto mul_t = ops::mul(args[0], w);
      if (!mul_t) return std::unexpected(mul_t.error());
      auto loss = ops::sum(*mul_t);
      if (!loss) return std::unexpected(loss.error());
      if (auto br = tf::autograd::backward(*loss); !br) return std::unexpected(br.error());
      return std::vector<tf::Tensor>{*loss};
    };

    auto x1 = unwrap(tf::Tensor::ones({2, 4}, tf::DType::f32), "lg x1");
    unwrap(cf.invoke("lg_step", std::array{x1}, {}, body), "lg call1");
    check(w.grad().has_value(), "lg g0 populated");
    check_close(unwrap(w.grad()->to_vector<float>(), "g0 vec"),
                std::vector<float>(8, 1.0f), 1e-5f, "lg call1 grad == 1");

    // Reallocate brand-new TensorImpl for w.grad and verify compile_count stays 1.
    unwrap_void(w.set_grad(unwrap(tf::Tensor::ones({2, 4}, tf::DType::f32), "lg g1")), "lg set_grad1");
    auto x2 = unwrap(ops::mul(x1, 2.0), "lg x2");
    unwrap(cf.invoke("lg_step", std::array{x2}, {}, body), "lg call2");
    check(cf.compile_count() == 1 && cf.cache_hit_count() == 1,
          "leaf_grad reallocation hits existing CompiledEntry without recompile");
    check_close(unwrap(w.grad()->to_vector<float>(), "g1 vec"),
                std::vector<float>(8, 3.0f), 1e-5f, "lg call2 accumulated grad == 1 + 2");
  }

  // 2. Eager prefix slice dynamicity (starts==0, steps==1 keeps dynamic symbol instead of fixed_all).
  {
    auto full = unwrap(tf::Tensor::ones({2, 64, 16}, tf::DType::f32), "prefix slice full");
    tf::clear_eager_cache();
    for (std::int64_t len : {std::int64_t{13}, std::int64_t{27}, std::int64_t{45}}) {
      auto sl = unwrap(ops::slice_axis(full, 1, 0, len), "prefix slice");
      auto res = unwrap(ops::silu(sl), "prefix slice silu");
      check(res.shape() == std::vector<std::int64_t>({2, len, 16}), "prefix slice output shape");
    }
    const auto st = tf::eager_cache_stats();
    check(st.misses == 1 && st.hits == 2,
          "eager prefix slices across varying lengths hit single dynamic entry");
  }

  // 3. Zombie CompiledEntry pruning when captured weight expires.
  {
    tf::CompiledFunction cf(tf::CompileOptions{.dynamic = tf::DynamicMode::enabled});
    auto x = unwrap(tf::Tensor::ones({2, 4}, tf::DType::f32), "zmb x");
    {
      auto w_temp = unwrap(tf::Tensor::ones({2, 4}, tf::DType::f32), "zmb w1");
      unwrap(cf.invoke("zmb", std::array{x}, {},
                       [&](std::span<const tf::Tensor> args)
                           -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
                         auto r = ops::add(args[0], w_temp);
                         if (!r) return std::unexpected(r.error());
                         return std::vector<tf::Tensor>{*r};
                       }),
             "zmb call1");
    }
    auto w_live = unwrap(tf::Tensor::ones({2, 4}, tf::DType::f32), "zmb w2");
    unwrap(cf.invoke("zmb", std::array{x}, {},
                     [&](std::span<const tf::Tensor> args)
                         -> std::expected<std::vector<tf::Tensor>, tf::FrontendError> {
                       auto r = ops::add(args[0], w_live);
                       if (!r) return std::unexpected(r.error());
                       return std::vector<tf::Tensor>{*r};
                     }),
           "zmb call2");
    check(cf.cache_size() == 1, "expired captured-tensor CompiledEntry pruned on next compile");
  }
}

}  // namespace

int main() {
  if (!tr::cuda_is_available() || tr::cuda_device_count() == 0) {
    std::cout << "[SKIP] No CUDA GPU detected; skipping tilefusion_frontend_gpu\n";
    return 0;
  }

  test_group1_eager_ops_and_promotion();
  test_group2_eager_symbolic_cache();
  test_group3_pending_views_and_linear_fusion();
  test_group4_tier2_eager_ops();
  test_group5_compiled_function_and_llama1b();
  test_group6_optimizer_and_aliasing();
  test_group7_unified_autograd();
  test_group8_llm_training_primitives();
  test_group9_cpp_dx_and_ergonomics();
  test_group10_cache_canonicalization();

  if (!g_ok) {
    std::cerr << "[FAIL] One or more frontend GPU tests failed\n";
    return 1;
  }
  std::cout << "[PASS] All tilefusion_frontend_gpu tests passed\n";
  return 0;
}
