#include "pce_oracle.hpp"

using namespace tilefusion::pce;

namespace {

// Deliberately share the kernel name. Only the verified program defines the computation.
constexpr std::string_view pointwise = R"pce(
@tile_payload
def combine(x: Tile[BM, BN, f32], z: Tile[BM, BN, f32]) -> Tile[BM, BN, f32]:
    t = x * z
    u = t + x
    return u - z

@tile_kernel
def compute(X: Tensor[M, N, f32], Z: Tensor[M, N, f32], Y: Tensor[M, N, f32],
            BM: constexpr, BN: constexpr):
    def block(m: Coord, n: Coord):
        Y.store((m, n), combine(X.slice((m, n), (BM, BN)), Z.slice((m, n), (BM, BN))))
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)pce";

constexpr std::string_view rows = R"pce(
@tile_payload
def step(acc: Tile[BM, 1, f32], x: Tile[BM, BK, f32]) -> Tile[BM, 1, f32]:
    return acc + tile_row_sum(x) * WEIGHT

@tile_kernel
def compute(X: Tensor[M, K, f32], Y: Tensor[M, 1, f32], BM: constexpr, BK: constexpr,
            WEIGHT: constexpr[f32]):
    def block(m: Coord):
        s = tile_reduce(reduce_dim=K, step=BK, init_val=tile_zeros((BM, 1), f32),
                        step_fn=lambda cur, k: step(cur, X.slice((m, k), (BM, BK), pad=0.0)),
                        associative=True)
        Y.store((m, 0), s)
    tile_map(grid_shape=(M,), tile_shape=(BM,), fn=block)
)pce";

constexpr std::string_view gemm = R"pce(
@tile_payload
def step(acc: Tile[BM, BN, f32], a: Tile[BM, BK, f32], b: Tile[BK, BN, f32]) -> Tile[BM, BN, f32]:
    return tile_dot(a, b, acc)

@tile_kernel
def compute(A: Tensor[M, K, f32], B: Tensor[K, N, f32], C: Tensor[M, N, f32],
            BM: constexpr, BN: constexpr, BK: constexpr):
    def block(m: Coord, n: Coord):
        s = tile_reduce(reduce_dim=K, step=BK, init_val=tile_zeros((BM, BN), f32),
                        step_fn=lambda cur, k: step(cur, A.slice((m, k), (BM, BK), pad=0.0),
                                                        B.slice((k, n), (BK, BN), pad=0.0)),
                        associative=True)
        C.store((m, n), s)
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)pce";

// Small integer cases have exact f32 results. Each mapped and reduced axis has a tail.
constexpr float a[] = {
     1, -2,  3,  0,  4,
    -4,  0,  2, -1, -3,
     2,  1, -3,  5, -2,
};
constexpr float b[] = {
     1,  2,  0, -1,  3,  0,  2,
    -2,  1,  3,  0,  2,  1, -1,
     3, -1,  1,  2,  0, -3,  1,
     0,  2,  4, -3,  1,  2,  0,
    -1,  0,  2,  1,  3,  1, -2,
};
constexpr float product[] = {
    10,  -3,  5,   9,  11,  -7, -1,
     5, -12, -8,   8, -22, -11,  0,
    -7,  18, 16, -25,   7,  18,  4,
};

void check(std::string_view name, const Outputs& results, Input expected) {
  if (results.size() != 1) throw std::runtime_error("expected a single output");
  const auto& actual = results.front();
  if (actual.size() != expected.size()) throw std::runtime_error(std::string(name) + ": wrong size");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (actual[i] != expected[i]) {
      throw std::runtime_error(std::string(name) + "[" + std::to_string(i) + "]: expected " +
                               std::to_string(expected[i]) + ", got " + std::to_string(actual[i]));
    }
  }
}

}  // namespace

int main() try {
  const auto point = parse(pointwise, {
      .params = {{"BM", "M", Role::parallel}, {"BN", "N", Role::parallel}},
      .tile_sizes = {{"BM", 2}, {"BN", 4}},
  });
  const Input xy[] = {a, Input{b}.first(15)};
  constexpr float combined[] = {1, -8, 3, 1, 13, -4, -2, 0, -3, -15, 2, 1, -7, 1, -11};
  check("pointwise", run_oracle(point, {{"M", 3}, {"N", 5}}, xy), combined);

  Options options{
      .params = {{"BM", "M", Role::parallel}, {"BK", "K", Role::reduction}},
      .tile_sizes = {{"BM", 2}, {"BK", 2}},
      .scalars = {{"WEIGHT", 1.0}},
  };
  const auto sum = parse(rows, options);
  options.scalars.at("WEIGHT") = -0.5;
  const auto weighted = parse(rows, options);
  const Input x[] = {a};
  constexpr float sums[] = {6, -6, 3};
  constexpr float scaled[] = {-3, 3, -1.5f};
  check("rows", run_oracle(sum, {{"M", 3}, {"K", 5}}, x), sums);
  check("specialized rows", run_oracle(weighted, {{"M", 3}, {"K", 5}}, x), scaled);
  const Input empty[] = {Input{}};
  constexpr float zeros[] = {0, 0, 0};
  check("empty reduction", run_oracle(sum, {{"M", 3}, {"K", 0}}, empty), zeros);

  const auto dot = parse(gemm, {
      .params = {{"BM", "M", Role::parallel}, {"BN", "N", Role::parallel},
                 {"BK", "K", Role::reduction}},
      .tile_sizes = {{"BM", 2}, {"BN", 4}, {"BK", 2}},
  });
  const Input ab[] = {a, b};
  check("gemm", run_oracle(dot, {{"M", 3}, {"N", 7}, {"K", 5}}, ab), product);

  // Tiled online softmax causal FlashAttention (non-multiple M=7, K=9, BM=3, BK=4, B=2).
  constexpr std::string_view online_attn = R"pce(
@tile_payload
def step(acc: Tile[BM, BN, f32], m: Tile[BM, 1, f32], l: Tile[BM, 1, f32],
         q: Tile[BM, BN, f32], key: Tile[BK, BN, f32], v: Tile[BK, BN, f32],
         i: Tile[BM, 1, f32], j: Tile[1, BK, f32]
         ) -> (Tile[BM, BN, f32], Tile[BM, 1, f32], Tile[BM, 1, f32]):
    s = tile_dot(q, transpose(key)) * SCALE
    valid = ge(i, j) * lt(j, dim_scalar(K))
    masked = select(valid, s, -inf)
    rm = tile_row_max(masked)
    mn = select(ge(m, rm), m, rm)
    sm = select(ge(mn, -1e37), mn, 0.0)
    alpha = exp(m - sm)
    p = exp(masked - sm)
    return (acc * alpha + tile_dot(p, v), mn, l * alpha + tile_row_sum(p))

@tile_payload
def finish_o(acc: Tile[BM, BN, f32], l: Tile[BM, 1, f32]) -> Tile[BM, BN, f32]:
    return acc / l

@tile_payload
def finish_lse(m: Tile[BM, 1, f32], l: Tile[BM, 1, f32]) -> Tile[BM, 1, f32]:
    return m + log(l)

@tile_kernel
def flash_online(Q: Tensor[M, N, f32], Key: Tensor[K, N, f32], V: Tensor[K, N, f32],
                 O: Tensor[M, N, f32], LSE: Tensor[M, 1, f32],
                 BM: constexpr, BN: constexpr, BK: constexpr, SCALE: constexpr[f32]):
    def block(b: Coord, m: Coord):
        q = Q.view_slice((m, 0), (BM, BN))
        i = tile_coord(m, (BM, 1))
        acc, rm, rs = tile_reduce(
            reduce_dim=K, step=BK, upper=min(K, m + BM),
            init_val=(tile_full((BM, BN), 0.0, f32),
                      tile_full((BM, 1), -inf, f32),
                      tile_full((BM, 1), 0.0, f32)),
            step_fn=lambda acc, rm, rs, k: step(
                acc, rm, rs, q, Key.view_slice((k, 0), (BK, BN)),
                V.view_slice((k, 0), (BK, BN)), i, tile_coord(k, (1, BK))),
            associative=True, commutative=True,
        )
        O.batch_store((m, 0), finish_o(acc, rs))
        LSE.batch_store((m, 0), finish_lse(rm, rs))
    tile_map(grid_shape=(B, M), tile_shape=(1, BM), fn=block)
)pce";
  constexpr std::size_t B = 2, M = 7, K = 9, N = 4;
  constexpr double scale = 0.5;
  auto make_buf = [](std::size_t n, int seed) {
    std::vector<float> buf(n);
    for (std::size_t i = 0; i < n; ++i) buf[i] = float(std::sin(0.31 * i + seed));
    return buf;
  };
  const auto qv = make_buf(B * M * N, 1), kv = make_buf(B * K * N, 2), vv = make_buf(B * K * N, 3);
  const auto fa = parse(online_attn, {
      .params = {{"BM", "M", Role::parallel}, {"BN", "N", Role::full_axis}, {"BK", "K", Role::reduction}},
      .tile_sizes = {{"BM", 3}, {"BN", N}, {"BK", 4}},
      .full_axes = {{"N", N}},
      .scalars = {{"SCALE", scale}},
      .views = {{"Q", StridedView::batched(B, M, N)},
                {"Key", StridedView::batched(B, K, N)},
                {"V", StridedView::batched(B, K, N)}},
  });
  const Input qkv[] = {qv, kv, vv};
  const auto outs = run_oracle(fa, {{"B", B}, {"M", M}, {"N", N}, {"K", K}}, qkv);
  std::vector<float> ref_o(B * M * N), ref_lse(B * M);
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t i = 0; i < M; ++i) {
      double mval = -std::numeric_limits<double>::infinity();
      std::vector<double> sc(K);
      for (std::size_t j = 0; j <= i && j < K; ++j) {
        double s = 0;
        for (std::size_t d = 0; d < N; ++d) s += qv[(b * M + i) * N + d] * kv[(b * K + j) * N + d];
        sc[j] = s * scale;
        mval = std::max(mval, sc[j]);
      }
      double sum = 0;
      for (std::size_t j = 0; j <= i && j < K; ++j) sum += std::exp(sc[j] - mval);
      ref_lse[b * M + i] = float(mval + std::log(sum));
      for (std::size_t d = 0; d < N; ++d) {
        double acc = 0;
        for (std::size_t j = 0; j <= i && j < K; ++j) acc += std::exp(sc[j] - mval) / sum * vv[(b * K + j) * N + d];
        ref_o[(b * M + i) * N + d] = float(acc);
      }
    }
  }
  for (std::size_t i = 0; i < ref_o.size(); ++i)
    if (!(std::abs(outs.at(0).at(i) - ref_o[i]) <= 1e-5f * (1 + std::abs(ref_o[i]))))
      throw std::runtime_error("online_attn O mismatch");
  for (std::size_t i = 0; i < ref_lse.size(); ++i)
    if (!(std::abs(outs.at(1).at(i) - ref_lse[i]) <= 1e-5f * (1 + std::abs(ref_lse[i]))))
      throw std::runtime_error("online_attn LSE mismatch");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
