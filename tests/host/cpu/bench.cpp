#include "backends/cpu/native.hpp"

using namespace tilefusion;
using namespace tilefusion::host;

namespace {

using std::size_t;
using Half = _Float16;
using Matrix = std::vector<Half>;

constexpr std::string_view kGemmBiasReluPce = R"(
@tile_payload
def dot_step(acc: Tile[BM, BN, f32], a: Tile[BM, BK, f32], b: Tile[BK, BN, f32]) -> Tile[BM, BN, f32]:
    return tile_dot(a, b, acc)

@tile_payload
def bias_relu(acc: Tile[BM, BN, f32], b: Tile[1, BN, f32]) -> Tile[BM, BN, f32]:
    x = acc + b
    return select(ge(x, 0.0), x, 0.0)

@tile_kernel
def gemm_bias_relu(A: Tensor[M, K, f32], B: Tensor[K, N, f32], Bias: Tensor[1, N, f32],
                   C: Tensor[M, N, f32], BM: constexpr, BN: constexpr, BK: constexpr):
    def block(m: Coord, n: Coord):
        acc = tile_reduce(reduce_dim=K, step=BK, init_val=tile_zeros((BM, BN), f32),
                          step_fn=lambda cur, k: dot_step(cur, A.slice((m, k), (BM, BK)),
                                                          B.slice((k, n), (BK, BN))),
                          associative=True, commutative=True)
        C.store((m, n), bias_relu(acc, Bias.slice((0, n), (1, BN))))
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)";

constexpr std::string_view kSwigluProjPce = R"(
@tile_payload
def dual_dot(g: Tile[BM, BN, f32], u: Tile[BM, BN, f32], x: Tile[BM, BK, f32],
             wg: Tile[BK, BN, f32], wu: Tile[BK, BN, f32]) -> (Tile[BM, BN, f32], Tile[BM, BN, f32]):
    return (tile_dot(x, wg, g), tile_dot(x, wu, u))

@tile_payload
def gated_epilogue(g: Tile[BM, BN, f32], u: Tile[BM, BN, f32],
                   bg: Tile[1, BN, f32], bu: Tile[1, BN, f32]) -> Tile[BM, BN, f32]:
    return silu(g + bg) * (u + bu)

@tile_kernel
def swiglu_proj(X: Tensor[M, K, f32], Wg: Tensor[K, N, f32], Bg: Tensor[1, N, f32],
                Wu: Tensor[K, N, f32], Bu: Tensor[1, N, f32], Y: Tensor[M, N, f32],
                BM: constexpr, BN: constexpr, BK: constexpr):
    def block(m: Coord, n: Coord):
        g, u = tile_reduce(
            reduce_dim=K, step=BK,
            init_val=(tile_zeros((BM, BN), f32), tile_zeros((BM, BN), f32)),
            step_fn=lambda cg, cu, k: dual_dot(cg, cu, X.slice((m, k), (BM, BK)),
                                               Wg.slice((k, n), (BK, BN)),
                                               Wu.slice((k, n), (BK, BN))),
            associative=True, commutative=True)
        Y.store((m, n), gated_epilogue(g, u, Bg.slice((0, n), (1, BN)),
                                       Bu.slice((0, n), (1, BN))))
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)";

ScheduledKernel compile_pce_bench(std::string_view src, ProblemShape shape,
                                  const detail::Profile& hw) {
  auto sym = pce::parse_template(src);
  auto prof = analyze_pce(sym);
  auto [schedule, estimate] = select_schedule(prof, shape, hw, DType::f16);
  pce::Options opts;
  opts.split_k = schedule.split_k;
  opts.max_onchip_bytes = hw.onchip_budget_bytes;
  opts.params = sym.tile_params;
  for (const auto& tp : sym.tile_params) {
    const size_t ext = tp.role == pce::Role::reduction ? schedule.bk
                     : tp.axis == "M"                  ? schedule.bm
                                                       : schedule.bn;
    opts.tile_sizes.emplace(tp.name, static_cast<std::int64_t>(ext));
  }
  return {pce::specialize(sym, opts), schedule, estimate, shape};
}

Matrix data(size_t n, int seed) {
  Matrix x(n);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> sample(-0.125f, 0.125f);
  for (auto& value : x) value = static_cast<Half>(sample(rng));
  return x;
}

namespace cpu = detail::cpu;

void measure(detail::Compute& backend, const detail::Profile& profile, bool gated,
             bool check_only) {
  // Exercise complete panels, edge stores, zero-padded rows and the K tail.
  const size_t n = check_only ? 19 : 512, k = check_only ? 13 : 512;
  const size_t m = check_only ? 7 : (gated ? 256 : 512);
  auto x = data(m * k, 1), wg = data(k * n, 2), bg = data(n, 3);
  auto wu = data(k * n, 4), bu = data(n, 5);
  Matrix y(m * n);
  const auto spec = compile_pce_bench(gated ? kSwigluProjPce : kGemmBiasReluPce, {m, n, k}, profile);
  auto kernel = backend.compile(spec, DType::f16);
  std::vector<void*> args{x.data(), wg.data(), bg.data()};
  if (gated) args.insert(args.end(), {wu.data(), bu.data()});
  args.push_back(y.data());
  auto run = [&] { kernel(args, nullptr); };

  // Independent mathematical reference, including both projection biases.
  run();
  double worst = 0;
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      auto reference = [&](const Matrix& w, const Matrix& b) {
        double sum = b[j];
        for (size_t l = 0; l < k; ++l) sum += double(x[i * k + l]) * double(w[l * n + j]);
        return sum;
      };
      const auto a = reference(wg, bg);
      const auto expected = gated ? a / (1 + std::exp(-a)) * reference(wu, bu) : std::max(a, 0.0);
      const auto error = std::abs(double(y[i * n + j]) - expected) / (1 + std::abs(expected));
      if (!(error <= 1e-3)) throw std::runtime_error("CPU benchmark numerical mismatch");
      worst = std::max(worst, error);
    }
  }

  if (check_only) return;
  const int iterations = gated ? 16 : 20;
  const auto flops = (gated ? 4.0 : 2.0) * m * n * k;
  std::cout << (gated ? "SwiGLU" : "GEMM+bias+ReLU") << " f16 " << m << "x512x512"
            << " max_scaled_error=" << worst << " iterations=" << iterations << " GFLOPS:";
  for (int i = 0; i < 4; ++i) run();
  std::array<double, 5> rates;
  for (auto& rate : rates) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) run();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    rate = flops * iterations / std::chrono::duration<double, std::nano>(elapsed).count();
    std::cout << " " << rate;
  }
  std::ranges::sort(rates);
  std::cout << " median=" << rates[2] << std::endl;
}


constexpr std::string_view kGemmNT = R"(
@tile_payload
def dot_nt(acc: Tile[BM, BN, f32], a: Tile[BM, BK, f32], b: Tile[BN, BK, f32]) -> Tile[BM, BN, f32]:
    return tile_dot(a, transpose(b), acc)

@tile_kernel
def gemm_nt(A: Tensor[M, K, f32], B: Tensor[N, K, f32], Y: Tensor[M, N, f32],
            BM: constexpr, BN: constexpr, BK: constexpr):
    def block(m: Coord, n: Coord):
        acc = tile_reduce(reduce_dim=K, step=BK, init_val=tile_zeros((BM, BN), f32),
                          step_fn=lambda cur, k: dot_nt(cur, A.slice((m, k), (BM, BK)),
                                                        B.slice((n, k), (BN, BK))),
                          associative=True, commutative=True)
        Y.store((m, n), acc)
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)";

constexpr std::string_view kGemmTN = R"(
@tile_payload
def dot_tn(acc: Tile[BM, BN, f32], a: Tile[BK, BM, f32], b: Tile[BK, BN, f32]) -> Tile[BM, BN, f32]:
    return tile_dot(transpose(a), b, acc)

@tile_kernel
def gemm_tn(A: Tensor[K, M, f32], B: Tensor[K, N, f32], Y: Tensor[M, N, f32],
            BM: constexpr, BN: constexpr, BK: constexpr):
    def block(m: Coord, n: Coord):
        acc = tile_reduce(reduce_dim=K, step=BK, init_val=tile_zeros((BM, BN), f32),
                          step_fn=lambda cur, k: dot_tn(cur, A.slice((k, m), (BK, BM)),
                                                        B.slice((k, n), (BK, BN))),
                          associative=True, commutative=True)
        Y.store((m, n), acc)
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)";

void check_transposed_packs(detail::Compute& backend, const detail::Profile& hw) {
  constexpr size_t m = 37, n = 53, k = 41;
  auto a_h = data(m * k, 11), b_h = data(n * k, 13);
  std::vector<float> a_f(m * k), b_f(n * k), y_f(m * n);
  for (size_t i = 0; i < m * k; ++i) a_f[i] = float(a_h[i]);
  for (size_t i = 0; i < n * k; ++i) b_f[i] = float(b_h[i]);

  // Verify A @ B^T (f32 and f16) with non-aligned tail extents.
  auto k_nt_f32 = backend.compile(compile_pce_bench(kGemmNT, {m, n, k}, hw), DType::f32);
  void* args_f32[] = {a_f.data(), b_f.data(), y_f.data()};
  k_nt_f32(args_f32, nullptr);
  Matrix y_h(m * n);
  auto k_nt_f16 = backend.compile(compile_pce_bench(kGemmNT, {m, n, k}, hw), DType::f16);
  void* args_f16[] = {a_h.data(), b_h.data(), y_h.data()};
  k_nt_f16(args_f16, nullptr);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      double ref = 0;
      for (size_t p = 0; p < k; ++p) ref += double(a_f[i * k + p]) * double(b_f[j * k + p]);
      if (std::abs(double(y_f[i * n + j]) - ref) > 1e-4)
        throw std::runtime_error("transposed-B f32 pre-pack mismatch");
      if (std::abs(double(y_h[i * n + j]) - ref) / (1 + std::abs(ref)) > 1e-3)
        throw std::runtime_error("transposed-B f16 pre-pack mismatch");
    }
  }

  // Verify A^T @ B (f32 and f16) with non-aligned tail extents.
  auto k_tn_f32 = backend.compile(compile_pce_bench(kGemmTN, {m, n, k}, hw), DType::f32);
  k_tn_f32(args_f32, nullptr);
  auto k_tn_f16 = backend.compile(compile_pce_bench(kGemmTN, {m, n, k}, hw), DType::f16);
  k_tn_f16(args_f16, nullptr);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      double ref = 0;
      for (size_t p = 0; p < k; ++p) ref += double(a_f[p * m + i]) * double(b_f[p * n + j]);
      if (std::abs(double(y_f[i * n + j]) - ref) > 1e-4)
        throw std::runtime_error("transposed-A f32 pre-pack mismatch");
      if (std::abs(double(y_h[i * n + j]) - ref) / (1 + std::abs(ref)) > 1e-3)
        throw std::runtime_error("transposed-A f16 pre-pack mismatch");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view mode = argc > 1 ? argv[1] : "";
  if (argc > 2 || (!mode.empty() && mode != "--check" && mode != "--check-sse2")) {
    throw std::invalid_argument("usage: tilefusion_cpu_bench [--check|--check-sse2]");
  }
  auto backend = detail::make_cpu();
  const auto profile = backend->profile();
  const auto& t = cpu::topology();
  if (mode == "--check-sse2" && profile.simd_vl != 4) {
    throw std::runtime_error("SSE2 override was not applied");
  }
  if (profile.level1 || (t.cores && t.cores != profile.num_units) ||
      (t.l1_data && t.l1_data != profile.onchip_per_unit_bytes) ||
      t.l2 != profile.l2_per_unit_bytes || t.l3 != profile.llc_bytes) {
    throw std::runtime_error("CPU level-0 profile does not match reported topology");
  }
  std::cout << "CPU OS data (0=unknown): cores=" << t.cores << " nominal_MHz=" << t.nominal_mhz
            << " L1d=" << t.l1_data << " L2=" << t.l2 << " L3=" << t.l3 << " line=" << t.line_bytes
            << " workers=" << profile.num_units << " f32_lanes=" << profile.simd_vl << std::endl;
  measure(*backend, profile, false, !mode.empty());
  measure(*backend, profile, true, !mode.empty());
  if (!mode.empty()) check_transposed_packs(*backend, profile);
}
