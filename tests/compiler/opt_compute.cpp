#include "pce_oracle.hpp"

import std;
import tilefusion.opt;

using namespace tilefusion;

namespace {

void check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

void assert_close(const pce::Outputs& a, const pce::Outputs& b, double tol = 1e-5) {
  check(a.size() == b.size(), "output count mismatch");
  for (std::size_t k = 0; k < a.size(); ++k) {
    check(a[k].size() == b[k].size(), "output length mismatch");
    for (std::size_t i = 0; i < a[k].size(); ++i) {
      const double err = std::abs(a[k][i] - b[k][i]) / (1.0 + std::abs(b[k][i]));
      if (!(err <= tol)) throw std::runtime_error("numerical mismatch after TileIR opt");
    }
  }
}

void test_l2_simplify() {
  constexpr const char* src = R"(
@tile_payload
def messy(x: Tile[BM, BN, f32], y: Tile[BM, BN, f32]) -> Tile[BM, BN, f32]:
    c1 = 2.0 + 3.0
    c2 = c1 - 4.0
    a = x + 0.0
    b = a * c2
    t = transpose(transpose(b))
    s1 = t + y
    s2 = y + t
    dead = exp(s1)
    return s1 + s2

@tile_kernel
def k(X: Tensor[M, N, f32], Y: Tensor[M, N, f32], Z: Tensor[M, N, f32],
      BM: constexpr, BN: constexpr):
    def block(m: Coord, n: Coord):
        Z.store((m, n), messy(X.slice((m, n), (BM, BN)), Y.slice((m, n), (BM, BN))))
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)";

  auto before = pce::parse_template(src);
  auto after = before;
  OptStats stats;
  const bool changed = simplify_l2(after, &stats);
  check(changed, "simplify_l2 must report changes");
  check(stats.l2_ops_eliminated >= 5, "expected constant folding, identities, CSE, and DCE");
  check(after.payloads[0].ops.size() < before.payloads[0].ops.size(), "op count must shrink");

  pce::Options opts;
  opts.params = before.tile_params;
  opts.tile_sizes = {{"BM", 8}, {"BN", 8}};
  const auto k_before = pce::specialize(before, opts);
  const auto k_after = pce::specialize(after, opts);

  std::vector<float> x(13 * 11), y(13 * 11);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = static_cast<float>(std::sin(0.3 * i));
    y[i] = static_cast<float>(std::cos(0.2 * i));
  }
  const std::vector<pce::Input> ins{x, y};
  const auto r_before = pce::run_oracle(k_before, {{"M", 13}, {"N", 11}}, ins);
  const auto r_after = pce::run_oracle(k_after, {{"M", 13}, {"N", 11}}, ins);
  assert_close(r_after, r_before);
}

void test_l1_licm_and_dedup() {
  constexpr const char* src = R"(
@tile_payload
def step_fn(s: Tile[BM, BN, f32], a: Tile[BM, BK, f32], b: Tile[BK, BN, f32],
            bias: Tile[1, BN, f32], bias2: Tile[1, BN, f32]) -> Tile[BM, BN, f32]:
    return tile_dot(a, b, s) + bias + bias2

@tile_kernel
def k_licm(A: Tensor[M, K, f32], B: Tensor[K, N, f32], BIAS: Tensor[1, N, f32],
           C: Tensor[M, N, f32], BM: constexpr, BN: constexpr, BK: constexpr):
    def block(m: Coord, n: Coord):
        s = tile_reduce(reduce_dim=K, step=BK, init_val=tile_zeros((BM, BN), f32),
                        step_fn=lambda cur, k: step_fn(cur,
                            A.slice((m, k), (BM, BK)),
                            B.slice((k, n), (BK, BN)),
                            BIAS.slice((0, n), (1, BN)),
                            BIAS.slice((0, n), (1, BN))))
        C.store((m, n), s)
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)";

  auto before = pce::parse_template(src);
  auto after = before;
  OptStats stats;
  const bool changed = simplify_l1(after, &stats);
  check(changed, "simplify_l1 must hoist and deduplicate");
  check(stats.l1_hoisted >= 1, "k-invariant BIAS slice must be hoisted to prologue");
  check(stats.l1_deduped >= 1, "duplicate BIAS slice must be deduplicated");
  check(after.prologue.bindings.size() == 1, "prologue should hold single hoisted BIAS slice");
  check(after.reduce->step.bindings.size() == 3, "step should hold only A.slice, B.slice, Call");

  pce::Options opts;
  opts.params = before.tile_params;
  opts.tile_sizes = {{"BM", 8}, {"BN", 8}, {"BK", 8}};
  const auto k_before = pce::specialize(before, opts);
  const auto k_after = pce::specialize(after, opts);

  std::vector<float> a(13 * 19), b(19 * 11), bias(11);
  for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(0.3 * std::sin(i));
  for (std::size_t i = 0; i < b.size(); ++i) b[i] = static_cast<float>(0.2 * std::cos(i));
  for (std::size_t i = 0; i < bias.size(); ++i) bias[i] = static_cast<float>(0.1 * i);
  const std::vector<pce::Input> ins{a, b, bias};
  const auto r_before = pce::run_oracle(k_before, {{"M", 13}, {"N", 11}, {"K", 19}}, ins);
  const auto r_after = pce::run_oracle(k_after, {{"M", 13}, {"N", 11}, {"K", 19}}, ins);
  assert_close(r_after, r_before);
}

}  // namespace

int main() try {
  test_l2_simplify();
  test_l1_licm_and_dedup();
  std::cout << "opt_compute passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
