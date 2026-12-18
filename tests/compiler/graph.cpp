import std;
import tilefusion.graph;

using namespace tilefusion;

static_assert(!complete([] {
  auto table = op_table;
  table.back().inputs = 0;
  return table;
}()));
static_assert(!complete(std::span{op_table}.first(op_table.size() - 1)));
static_assert(!complete([] {
  auto table = op_table;
  table.back().name = table.front().name;
  return table;
}()));

void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void rejects(auto build, std::string_view reason) {
  try {
    build();
  } catch (const std::invalid_argument& e) {
    if (std::string_view(e.what()).contains(reason)) return;
    throw;
  }
  throw std::runtime_error("expected error: " + std::string(reason));
}

void dimensions() {
  const auto m = Dim::symbol("M");
  const auto k = Dim::symbol("K");
  check(m * (k + 1) == k * m + m, "equivalent polynomials");
  check(ceildiv(m, 8).eval({{"M", 17}}) == 3, "ceil");
  check(floordiv(m, 8).eval({{"M", 17}}) == 2, "floor");
  check(!m.eval({}), "missing binding");
  check(!(m - 2).eval({{"M", 1}}), "negative extent");
  check(!(m * 2).eval({{"M", std::numeric_limits<Extent>::max()}}), "overflow");
  check(TensorType{DType::f32, {}}.numel().eval({}) == 1, "scalar size");
  rejects([&] { (void)ceildiv(m, 0); }, "positive divisor");
}

void graph() {
  GraphBuilder g;
  const auto m = Dim::symbol("M");
  auto x = g.input("x", {DType::f32, {m, 4}});
  auto w = g.input("w", {DType::f32, {4, 2}});
  auto y = g.emit(Op::gemm, {x, w});
  auto z = g.emit(Op::add, {y, y});
  auto row = g.emit(Op::reduce_sum, {z});
  auto result = std::move(g).finish({y, row});
  check(result.values()[y.index()].type.numel().eval({{"M", 3}}) == 6, "gemm numel");
  check(result.dump() ==
            "%0 = input x : f32[M, 4]\n"
            "%1 = input w : f32[4, 2]\n"
            "%2 = gemm(%0, %1) : f32[M, 2]\n"
            "%3 = add(%2, %2) : f32[M, 2]\n"
            "%4 = reduce_sum(%3) : f32[M]\n"
            "return %2, %4",
        "SSA dump");
  rejects([&] { g.emit(Op::mul, {x, x}); }, "another graph");
  rejects([&] { (void)g.type(x); }, "another graph");
}

void training_shapes() {
  GraphBuilder g;
  const auto m = Dim::symbol("Batch");
  const auto x = g.input("x", {DType::f32, {m, 8}});
  const auto row = g.input("row", {DType::f32, {1, 8}});
  const auto scalar = g.input("scalar", {DType::f32, {1, 1}});
  const auto vector = g.input("vector", {DType::f32, {8}});
  const auto xt = g.emit(Op::transpose, {x});
  check(g.type(xt).shape == Shape{8, m}, "transpose swapped symbolic axes");
  check(std::get<Node>(g.value(xt).definition).operands.front() == x, "tape lost input");
  const auto sums = g.emit(Op::sum_rows, {xt});
  check(g.type(sums).shape == Shape{8, 1}, "sum_rows must preserve rank");
  const auto bias_grad = g.emit(Op::transpose, {sums});
  check(g.type(bias_grad) == g.type(row), "row bias gradient");
  for (auto op : {Op::relu, Op::relu_grad, Op::rsqrt, Op::sigmoid, Op::rmsnorm_no_affine,
                  Op::layernorm_no_affine}) {
    const auto y = g.emit(op, {x});
    check(g.type(y) == g.type(x), "unary shape");
    const auto yv = g.emit(op, {vector});
    check(g.type(yv) == g.type(vector), "unary 1D shape");
  }
  for (auto op : {Op::mul_row, Op::add_row}) {
    const auto y = g.emit(op, {x, row});
    check(g.type(y) == g.type(x), "row broadcast shape");
    rejects([&] { g.emit(op, {x, x}); }, "1D");
    rejects([&] { g.emit(op, {x, scalar}); }, "1D");
  }
  const auto scaled = g.emit(Op::scale, {x, scalar});
  const auto clipped = g.emit(Op::maximum, {scaled, x});
  check(g.type(clipped) == g.type(x), "scaled/clipped shape");
  const auto bcast_max = g.emit(Op::maximum, {x, row});
  check(g.type(bcast_max) == g.type(x), "broadcast maximum shape");
  const auto decoded = g.emit(Op::flash_decode, {row, x, x});
  check(g.type(decoded) == g.type(row), "single query shape");
  rejects([&] { g.emit(Op::relu, {x}, NormParams{}); }, "constexpr");
  rejects([&] { g.emit(Op::rmsnorm_no_affine, {x}, NormParams{0}); }, "positive");
  rejects([&] { g.emit_all(Op::flash_attn_full, {x, x, x}, AttentionParams{std::numeric_limits<double>::quiet_NaN()}); }, "finite");
  auto invalid_adam = [&](AdamWParams p) {
    rejects([&] { g.emit_all(Op::adamw_step, {x, x, x, x}, p); }, "AdamW");
  };
  invalid_adam({.step = 0});
  invalid_adam({.beta1 = 1});
  invalid_adam({.beta2 = -0.1});
  invalid_adam({.weight_decay = -0.5});
  invalid_adam({.lr = std::numeric_limits<double>::infinity()});
  rejects([&] { g.emit(Op::transpose, {vector}); }, "rank");
  const auto vsum = g.emit(Op::sum_rows, {vector});
  check(g.type(vsum).shape == Shape{1}, "sum_rows 1D");
  rejects([&] { g.emit(Op::scale, {x, row}); }, "scalar");
  rejects([&] { g.emit(Op::flash_decode, {x, x, x}); }, "Sq == 1");
  rejects([&] { g.emit(Op::flash_decode, {row, x, row}); }, "expected Q");
}

void adamw_update() {
  GraphBuilder g;
  const auto x = g.input("x", {DType::f32, {Dim::symbol("M"), 8}});
  const auto s = g.input("scalar", {DType::f32, {1, 1}});
  const auto v = g.input("vector", {DType::f32, {4}});
  const auto h = g.input("half", {DType::f16, {1, 1}});
  const std::vector args{x, x, x, x, s, s, s};
  constexpr auto op = Op::adamw_update;
  rejects([&] { g.emit(op, args); }, "emit_all");
  rejects([&] { g.emit_all(op, {x, x, x, x, s, s}); }, "operand count");
  check(g.emit_all(op, {v, v, v, v, s, s, s}).size() == 3, "1D adamw_update");
  rejects([&] { g.emit_all(op, {h, h, h, h, h, h, h}); }, "f32");
  rejects([&] { g.emit_all(op, {x, x, x, x, s, h, s}); }, "dtypes");
  for (std::size_t i = 1; i < args.size(); ++i) {
    auto bad = args;
    bad[i] = i < 4 ? s : v;
    rejects([&] { g.emit_all(op, bad); }, i < 4 ? "different shapes" : "scalar");
  }
  rejects([&] { g.emit_all(op, args, AdamWParams{}); }, "constexpr");
  rejects([&] { g.emit_all(Op::adamw_step, {x, x, x, x}, AdamWOptions{}); }, "constexpr");
  auto invalid = [&](AdamWOptions options) {
    rejects([&] { g.emit_all(op, args, options); }, "AdamW");
  };
  invalid({.beta1 = -0.1});
  invalid({.beta2 = 1.0 - 1e-10});  // Rounds to one in f32.
  invalid({.eps = 0});
  invalid({.eps = 1e-100});
  invalid({.weight_decay = -0.1});
  invalid({.weight_decay = std::numeric_limits<double>::quiet_NaN()});

  const auto out = g.emit_all(op, args, AdamWOptions{0.5, 0.75, 0.125, 0.25});
  check(out.size() == 3, "AdamW result count");
  for (auto id : out) check(g.type(id) == g.type(x), "AdamW result type");
  const auto dump = std::move(g).finish(out).dump();
  check(dump.contains("= adamw_update(%0, %0, %0, %0, %1, %1, %1) "
                      "[beta1=0.5, beta2=0.75, eps=0.125, weight_decay=0.25]"), "AdamW update dump");
}

void invalid_graphs() {
  GraphBuilder g, other;
  auto x = g.input("x", {DType::f32, {3, 4}});
  auto y = g.input("y", {DType::f32, {4}});
  auto z = g.input("z", {DType::i32, {3, 4}});
  rejects([&] { g.emit(Op::gemm_bias, {x, x, y}); }, "contraction");
  rejects([&] { g.emit(Op::layernorm, {x, x, x}); }, "1D");
  rejects([&] { g.emit(Op::rope, {x, x, x}); }, "D/2");
  rejects([&] { g.emit(Op::adamw_step, {x, x, x, x}); }, "emit_all");
  rejects([&] { g.emit_all(Op::adamw_step, {x, x, x, y}); }, "different shapes");
  auto foreign = other.input("w", {DType::f32, {4, 3}});
  rejects([&] { (void)g.value(foreign); }, "another graph");
  rejects([&] { (void)g.type(foreign); }, "another graph");
  rejects([&] { g.input("x", {DType::f32, {}}); }, "duplicate");
  rejects([&] { g.input("bad", {DType::f32, {-1}}); }, "negative");
  rejects([&] { g.emit(Op::add, {x}); }, "operand count");
  rejects([&] { g.emit(Op::add, {x, z}); }, "dtypes");
  auto bad_bcast = g.input("bad_bcast", {DType::f32, {3}});
  rejects([&] { g.emit(Op::mul, {x, bad_bcast}); }, "broadcast");
  rejects([&] { g.emit(Op::gemm, {x, y}); }, "rank");
  rejects([&] { g.emit(Op::gemm, {x, x}); }, "contraction");
  rejects([&] { g.emit(Op::gemm, {x, foreign}); }, "another graph");
  rejects([&] { (void)std::move(g).finish({foreign}); }, "another graph");
  auto p = g.emit(Op::softmax, {x});
  auto q = g.emit(Op::cumsum, {p});
  check(std::move(g).finish({q}).values().size() == 6, "failed emits must not modify SSA");
}

void nd_shapes() {
  GraphBuilder g;
  auto a = g.input("a", {DType::f32, {2, 4, 5, 6}});
  auto b = g.input("b", {DType::f32, {1, 4, 1, 1}});
  auto c = g.emit(Op::mul, {a, b});
  check(g.type(c).shape == Shape{2, 4, 5, 6}, "4D broadcast shape");

  auto r = g.emit(Op::reshape, {c}, ReshapeParams{TensorShape::from({2, 20, 6})});
  check(g.type(r).shape == Shape{2, 20, 6}, "reshape shape");
  auto p = g.emit(Op::permute, {a}, PermuteParams::from({0, 2, 3, 1}));
  check(g.type(p).shape == Shape{2, 5, 6, 4}, "permute NHWC shape");

  auto w = g.input("w", {DType::f32, {6, 8}});
  auto mm = g.emit(Op::gemm, {r, w});
  check(g.type(mm).shape == Shape{2, 20, 8}, "3D x 2D gemm shape");

  auto q = g.input("q", {DType::f32, {2, 4, 8, 16}});
  auto k = g.input("k", {DType::f32, {2, 2, 8, 16}});
  auto v = g.input("v", {DType::f32, {2, 2, 8, 16}});
  auto attn = g.emit_all(Op::flash_attn_causal, {q, k, v}, AttentionParams{0.25}).front();
  check(g.type(attn).shape == Shape{2, 4, 8, 16}, "GQA attention shape");
  (void)std::move(g).finish({mm, p, attn});
}

int main() try {
  dimensions();
  graph();
  training_shapes();
  adamw_update();
  invalid_graphs();
  nd_shapes();
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
