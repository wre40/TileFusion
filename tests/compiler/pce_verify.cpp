import std;
import tilefusion.pce;

using namespace tilefusion::pce;

static_assert(!std::is_constructible_v<Kernel, Program>);

namespace {

constexpr std::string_view source = R"pce(
@tile_payload
def update(s: Tile[BM, BN, f32], a: Tile[BM, BK, f32], b: Tile[BK, BN, f32]) -> Tile[BM, BN, f32]:
    return tile_dot(a, b, s)

@tile_payload
def post(x: Tile[BM, BN, f32]) -> Tile[BM, BN, f32]:
    t = x + x * x
    return t - x

@tile_kernel
def contraction(A: Tensor[M, K, f32], B: Tensor[K, N, f32], C: Tensor[M, N, f32],
                BM: constexpr, BK: constexpr, BN: constexpr):
    def block(m: Coord, n: Coord):
        accum = tile_reduce(
            reduce_dim=K, step=BK, init_val=tile_zeros((BM, BN), f32),
            step_fn=lambda state, k: update(state, A.slice((m, k), (BM, BK)),
                                                   B.slice((k, n), (BK, BN))),
            associative=True, commutative=True,
        )
        out = post(accum)
        C.store((m, n), out)
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)pce";

const Options config{.params = {{"BM", "M", Role::parallel},
                                {"BK", "K", Role::reduction},
                                {"BN", "N", Role::parallel}},
                     .tile_sizes = {{"BM", 2}, {"BK", 3}, {"BN", 4}}};

std::string change(std::string_view before, std::string_view after, std::string_view text = source) {
  return std::string(text).replace(text.find(before), before.size(), after);
}

void reject(std::string_view code, std::string_view text, const Options& options = config) {
  try {
    (void)parse(text, options);
  } catch (const Diagnostic& error) {
    if (error.code == code) return;
    throw std::runtime_error("expected " + std::string(code) + ", got " + error.what());
  }
  throw std::runtime_error("did not reject " + std::string(code));
}

void structure() {
  const auto kernel = parse(source, config);
  const auto& p = kernel.program();
  if (!p.reduce || p.reduce->axis.step != 3 || p.reduce->inits.at(0).tile.shape != Shape{2, 4} ||
      p.grid.size() != 2 || p.grid[1].step != 4 || p.stores.at(0).value != 1)
    throw std::runtime_error("wrong map, reduction or epilogue");
  const auto& step = p.reduce->step.bindings;
  const auto& read = std::get<Slice>(step.at(1));
  const auto& call = std::get<Call>(step.at(2));
  if (read.tensor != 1 || read.offsets != Offsets{2, 1} || read.type.shape != Shape{3, 4} ||
      call.payload != 0 || call.args != std::vector<std::size_t>{0, 1, 2})
    throw std::runtime_error("broken coordinate or state binding");
  const auto& ops = p.payloads.at(1).ops;
  if (ops.size() != 3 || ops[0].op != Op::mul || ops[1].op != Op::add || ops[2].op != Op::sub ||
      ops[2].args != std::vector<std::size_t>{2, 0} || ops[2].type.shape != Shape{2, 4})
    throw std::runtime_error("broken L2 precedence, SSA or type inference");
}

void scalar_bindings() {
  const auto declared = change("BN: constexpr", "BN: constexpr, ALPHA: constexpr[f32]");
  const auto scaled = change("t - x", "t - ALPHA * x", declared);
  auto options = config;
  options.scalars = {{"ALPHA", -0.25}};
  const auto kernel = parse(scaled, options);
  const auto& post = kernel.program().payloads.at(1);
  const auto& scalar = post.ops.at(2);
  if (post.params.size() != 1 || scalar.op != Op::literal || scalar.literal != -0.25f ||
      scalar.type != Tile{{1, 1}, DType::f32})
    throw std::runtime_error("constexpr[f32] did not specialize to an L2 literal");

  reject("E603", scaled);  // Missing binding.
  reject("E603", source, options);  // Extra binding.
  reject("E603", declared, options);  // Unused binding.
  reject("E603", change("constexpr[f32]", "constexpr[f16]", scaled), options);
  reject("E603", change("BN: constexpr", "BN: constexpr, ALPHA: constexpr[f32]", scaled), options);
  reject("E603", change("t = x", "ALPHA = x", scaled), options);
  reject("E201", change("step=BK", "step=ALPHA", scaled), options);
  reject("E201", change("Tile[BM, BN", "Tile[BM, ALPHA", scaled), options);
  reject("E602", change("constexpr[f32]", "constexpr", scaled), options);
  for (double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::max(), std::numeric_limits<double>::min()}) {
    options.scalars.at("ALPHA") = value;
    reject("E603", scaled, options);
  }
}

void diagnostics() {
  reject("E101", change("post(accum)", "accum + accum"));
  reject("E102", change("out =", "if accum: out ="));
  reject("E103", change("A.slice((m, k), (BM, BK))", "A[m, k]"));
  reject("E104", change("t = x", "t = A.slice((m, k), (BM, BK))"));
  reject("E105", change("return t - x", "return post(t)"));
  reject("E106", change("update(state,", "update(C.store((m, n), state),"));

  reject("E201", change("Tile[BM, BK", "Tile[M, BK"));
  reject("E202", change("A: Tensor[M, K, f32]", "A: Tensor[M, K, f16]"));
  reject("E203", change("b: Tile[BK, BN, f32]", "b: Tile[BK, BN, i4]"));
  reject("E204", change("tile_zeros((BM, BN)", "tile_zeros((BM, 1)"));
  reject("E205", change("b: Tile[BK, BN", "b: Tile[BM, BN"));
  reject("E206", change("C.store((m, n)", "C.store((m, k)"));
  reject("E207", change("A.slice((m, k), (BM, BK))", "A.slice((m, k), (BN, BK))"));

  reject("E301", change("(m, k)", "(m, m)"));
  reject("E302", change("(BM, BK))", "(BM, BK), strides=(M, 1))"));
  reject("E303", change("A.slice((m, k), (BM, BK))",
                        "A.group_slice((m, k), (BM, BK), group_sizes=(1, 7))"));
  reject("E304", change("(BM, BK))", "(BM, BK), strides=(1, 2))"));
  reject("E305", change("C.store", "A.store"));
  reject("E306", change("C.store((m, n)", "C.store((m, 0)"));

  auto options = config;
  options.split_k = 2;
  reject("E401", change("associative=True", "associative=False"), options);
  reject("E402", change("commutative=True", "commutative=True, combine_fn=post"), options);
  reject("E403", change("(m, n), out)", R"pce((m, n), out, reduce_mode="atomic_add"))pce"));
  options = config;
  options.max_onchip_bytes = 60;  // 2*3 + 3*4 f32 input tiles need 72 bytes together.
  reject("E501", source, options);
  options = config;
  options.supports_dot = false;
  reject("E502", source, options);

  reject("E601", change("tile_shape=(BM, BN)", "tile_shape=(2, BN)"));
  reject("E601", change("step=BK", "step=3"));
  reject("E601", change("(BM, BK))", "(BM, 3))"));
  reject("E601", change("tile_zeros((BM, BN)", "tile_zeros((2, BN)"));
  reject("E601", change("Tile[BM, BN", "Tile[BM, 4"));
  options = config;
  options.params.pop_back();
  reject("E602", source, options);  // A chosen size alone is not a constraint declaration.
  options = config;
  options.params[1].role = Role::parallel;
  reject("E602", source, options);
  reject("E602", change("BN: constexpr", "BN: constexpr, Extra: constexpr"));
  options = config;
  options.tile_sizes.erase("BK");
  reject("E602", source, options);
  options = config;
  options.tile_sizes["BM"] = 0;
  reject("E201", source, options);
  reject("E207", change("t = x + x * x", "t = select(x, x)"));
  reject("E207", change("t = x + x * x", "t = x + transpose(x)"));
  reject("E206", change("post(accum)", "tile_coord(m, (BM, BN))"));
  reject("E305", change("C.store((m, n), out)", "B.store((m, n), out) C.store((m, n), out)"));
  options = config;
  options.full_axes.emplace("K", 3);
  reject("E602", source, options);  // A runtime dimension cannot silently become a full axis.
  reject("E000", std::string(source) + "garbage");

  // Multi-state reduction with prologue, upper bound, and dim_scalar(K).
  constexpr std::string_view multi_src = R"pce(
@tile_payload
def step(acc: Tile[BM, BN, f32], m: Tile[BM, 1, f32], l: Tile[BM, 1, f32],
         q: Tile[BM, BN, f32], key: Tile[BK, BN, f32], v: Tile[BK, BN, f32],
         i: Tile[BM, 1, f32], j: Tile[1, BK, f32]
         ) -> (Tile[BM, BN, f32], Tile[BM, 1, f32], Tile[BM, 1, f32]):
    s = tile_dot(q, transpose(key))
    valid = ge(i, j) * lt(j, dim_scalar(K))
    masked = select(valid, s, -inf)
    rm = tile_row_max(masked)
    mn = select(ge(m, rm), m, rm)
    sm = select(ge(mn, -1e37), mn, 0.0)
    a = exp(m - sm)
    p = exp(masked - sm)
    return (acc * a + tile_dot(p, v), mn, l * a + tile_row_sum(p))

@tile_payload
def norm(acc: Tile[BM, BN, f32], l: Tile[BM, 1, f32]) -> Tile[BM, BN, f32]:
    return acc / l

@tile_payload
def lse(m: Tile[BM, 1, f32], l: Tile[BM, 1, f32]) -> Tile[BM, 1, f32]:
    return m + log(l)

@tile_kernel
def online_attn(Q: Tensor[M, N, f32], Key: Tensor[K, N, f32], V: Tensor[K, N, f32],
                O: Tensor[M, N, f32], LSE: Tensor[M, 1, f32],
                BM: constexpr, BN: constexpr, BK: constexpr):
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
        O.batch_store((m, 0), norm(acc, rs))
        LSE.batch_store((m, 0), lse(rm, rs))
    tile_map(grid_shape=(B, M), tile_shape=(1, BM), fn=block)
)pce";
  Options multi_opt{
      .params = {{"BM", "M", Role::parallel}, {"BN", "N", Role::full_axis}, {"BK", "K", Role::reduction}},
      .tile_sizes = {{"BM", 2}, {"BN", 4}, {"BK", 3}},
      .full_axes = {{"N", 4}},
      .views = {{"Q", StridedView::dense_batched()},
                {"Key", StridedView::dense_batched()},
                {"V", StridedView::dense_batched()}},
  };
  const auto multi = parse(multi_src, multi_opt);
  const auto& mp = multi.program();
  if (mp.prologue.bindings.size() != 2 || !mp.reduce || mp.reduce->inits.size() != 3 ||
      !mp.reduce->upper || mp.reduce->upper->coord != 1 || mp.reduce->upper->step_offset != 2 ||
      mp.stores.size() != 2)
    throw std::runtime_error("broken multi-state reduction IR");
  reject("E201", change("dim_scalar(K)", "dim_scalar(Z)", multi_src), multi_opt);
  reject("E204", change("acc, rm, rs = tile_reduce", "acc, rm = tile_reduce", multi_src), multi_opt);
  reject("E206", change("m + BM", "m + BK", multi_src), multi_opt);
}

}  // namespace

int main() {
  try {
    structure();
    scalar_bindings();
    diagnostics();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
