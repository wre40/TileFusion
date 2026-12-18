import std;
import tilefusion.pce;
import tilefusion.cost;

using namespace tilefusion;
using namespace tilefusion::pce;

namespace {

void check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

void test_symbolic_and_lsp_index() {
  constexpr std::string_view rope_src = R"pce(
@tile_payload
def rotate(x: Tile[BM, BN, f32], c: Tile[BM, BH, f32], s: Tile[BM, BH, f32]) -> Tile[BM, BN, f32]:
    a = left_half(x)
    b = right_half(x)
    return concat(a * c - b * s, b * c + a * s)

@tile_kernel
def rope(X: Tensor[M, N, f32], Cos: Tensor[M, H, f32], Sin: Tensor[M, H, f32],
         Y: Tensor[M, N, f32], BM: constexpr, BN: constexpr, BH: constexpr):
    def block(b: Coord, m: Coord):
        x = X.view_slice((m, 0), (BM, BN))
        c = Cos.slice((m, 0), (BM, BH))
        s = Sin.slice((m, 0), (BM, BH))
        Y.batch_store((m, 0), rotate(x, c, s))
    tile_map(grid_shape=(B, M), tile_shape=(1, BM), fn=block)
)pce";

  const auto ast = parse_syntax(rope_src);
  check(ast.diagnostics.empty(), "unexpected syntax diagnostics on rope");
  const auto res = elaborate(ast);
  check(res.diagnostics.empty() && res.program.has_value(), "unexpected elaborate failure on rope");
  const auto& sym = *res.program;

  // Automatic tile_param inference + symbolic BH == BN / 2 constraint.
  check(sym.tile_params.size() == 3, "expected 3 inferred tile params");
  check(sym.view_tensors.size() == 1 && sym.view_tensors[0] == "X", "missing inferred view tensor");
  check(!sym.constraints.empty(), "expected inferred BH == BN/2 constraint");
  check(sym.constraints[0].lhs == SymExtent::symbol("BH") &&
        sym.constraints[0].rhs == SymExtent::symbol("BN", 1, 2),
        "wrong symbolic half-width constraint");

  // LSP SymbolIndex: check hover tile on local `a` and role on `BN` / `BH`.
  auto find_def = [&](std::string_view name, SymbolKind kind) -> const SymbolDef* {
    for (const auto& d : res.symbols.defs) {
      if (d.name == name && d.kind == kind) return &d;
    }
    return nullptr;
  };
  const auto* a_def = find_def("a", SymbolKind::local);
  check(a_def && a_def->tile.has_value(), "missing hover tile for local `a`");
  check(a_def->tile->shape[0] == SymExtent::symbol("BM") &&
        a_def->tile->shape[1] == SymExtent::symbol("BN", 1, 2),
        "wrong symbolic hover shape for left_half(x)");
  check(a_def->span.line == 4 && a_def->span.col == 5 && a_def->span.length == 1,
        "inaccurate span for local `a`");

  const auto* bn_def = find_def("BN", SymbolKind::tile_param);
  const auto* bm_def = find_def("BM", SymbolKind::tile_param);
  check(bn_def && bn_def->role == Role::full_axis, "missing full_axis role on BN");
  check(bm_def && bm_def->role == Role::parallel, "missing parallel role on BM");
  check(!res.symbols.refs.empty(), "expected symbol references for go-to-def");

  // Direct CostProfile from SymbolicProgram (zero probe parsing).
  const auto prof = analyze_pce(sym);
  check(prof.n_full_axis && prof.has_bh && !prof.has_reduce, "wrong CostProfile from SymbolicProgram");

  // Specialize rejects concrete sizes violating BH == BN / 2.
  Options bad_opt{
      .params = sym.tile_params,
      .tile_sizes = {{"BM", 4}, {"BN", 8}, {"BH", 3}},
      .full_axes = {{"N", 8}, {"H", 3}},
      .views = {{"X", StridedView::dense_batched()}},
  };
  bool rejected = false;
  try {
    (void)specialize(sym, bad_opt);
  } catch (const Diagnostic& err) {
    rejected = err.code == "E207";
  }
  check(rejected, "specialize did not enforce inferred BH == BN/2 constraint");
}

void test_multi_error_recovery() {
  // Two independent syntax/semantic errors across two lines/items — LSP must see both without throwing.
  constexpr std::string_view broken = R"pce(
@tile_payload
def f(x: Tile[BM, BN, f32]) -> Tile[BM, BN, f32]:
    y = bad_op(x)
    z = unknown_var + y
    return z

@tile_kernel
def k(A: Tensor[M, N, f32], C: Tensor[M, N, f32],
      BM: constexpr, BN: constexpr, UNUSED: constexpr):
    def block(m: Coord, n: Coord):
        C.store((m, n), f(A.slice((m, n), (BM, BN))))
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)pce";

  const auto ast = parse_syntax(broken);
  check(ast.diagnostics.empty(), "valid syntax should produce 0 syntax errors");
  const auto res = elaborate(ast);
  check(!res.program.has_value(), "broken template must not produce a valid program");
  check(res.diagnostics.size() >= 3, "expected multiple collected semantic diagnostics");
  bool saw_bad_op = false, saw_unknown = false, saw_unused = false;
  for (const auto& d : res.diagnostics) {
    if (d.code == "E104" && d.span.line == 4) saw_bad_op = true;
    if (d.code == "E104" && d.span.line == 5) saw_unknown = true;
    if (d.code == "E602" && d.span.line == 10) saw_unused = true;
  }
  check(saw_bad_op && saw_unknown && saw_unused,
        "multi-error recovery missed expected diagnostics or line spans");
}

void test_pass_mutation_and_reschedule() {
  constexpr std::string_view gemm_src = R"pce(
@tile_payload
def dot_step(s: Tile[BM, BN, f32], a: Tile[BM, BK, f32], b: Tile[BK, BN, f32]) -> Tile[BM, BN, f32]:
    return tile_dot(a, b, s)

@tile_payload
def epilogue(x: Tile[BM, BN, f32]) -> Tile[BM, BN, f32]:
    return x + 0.0

@tile_kernel
def gemm_id(A: Tensor[M, K, f32], B: Tensor[K, N, f32], C: Tensor[M, N, f32],
            BM: constexpr, BN: constexpr, BK: constexpr):
    def block(m: Coord, n: Coord):
        acc = tile_reduce(reduce_dim=K, step=BK, init_val=tile_zeros((BM, BN), f32),
                          step_fn=lambda s, k: dot_step(s, A.slice((m, k), (BM, BK)),
                                                        B.slice((k, n), (BK, BN))),
                          associative=True, commutative=True)
        C.store((m, n), epilogue(acc))
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)pce";

  auto sym = parse_template(gemm_src);
  const auto before = analyze_pce(sym);
  check(before.outer_vec.size() == 1, "expected 1 outer vec op before folding");

  // Simulate an in-place compute-folding pass: fold `x + 0.0` -> `x` directly on SymbolicProgram.
  auto& epi = sym.payloads.at(1);
  epi.ops.clear();
  epi.results = {0};
  verify_symbolic(sym);

  const auto after = analyze_pce(sym);
  check(after.outer_vec.empty(), "CostProfile did not reflect folded SymbolicProgram");

  // Re-specialize the mutated SymbolicProgram into a verified concrete Kernel.
  const Options opts{.params = sym.tile_params, .tile_sizes = {{"BM", 4}, {"BN", 4}, {"BK", 4}}};
  const auto kernel = specialize(sym, opts);
  check(kernel.program().payloads.at(1).ops.empty(), "specialized kernel did not preserve folded payload");
}

void test_mixed_precision_cast() {
  constexpr std::string_view fp16_gemm = R"pce(
@tile_payload
def dot_step(s: Tile[BM, BN, f32], a: Tile[BM, BK, f16], b: Tile[BK, BN, f16]) -> Tile[BM, BN, f32]:
    return tile_dot(a, b, s)

@tile_payload
def to_f16(s: Tile[BM, BN, f32]) -> Tile[BM, BN, f16]:
    return cast(s, f16)

@tile_kernel
def gemm_f16(A: Tensor[M, K, f16], B: Tensor[K, N, f16], C: Tensor[M, N, f16],
             BM: constexpr, BN: constexpr, BK: constexpr):
    def block(m: Coord, n: Coord):
        acc = tile_reduce(reduce_dim=K, step=BK, init_val=tile_zeros((BM, BN), f32),
                          step_fn=lambda s, k: dot_step(s, A.slice((m, k), (BM, BK)),
                                                        B.slice((k, n), (BK, BN))),
                          associative=True, commutative=True)
        C.store((m, n), to_f16(acc))
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)pce";

  const auto sym = parse_template(fp16_gemm);
  Options opts{.params = sym.tile_params, .tile_sizes = {{"BM", 16}, {"BN", 16}, {"BK", 16}}};

  // Default allow_mixed_precision=false still enforces E502.
  bool blocked = false;
  try {
    (void)specialize(sym, opts);
  } catch (const Diagnostic& err) {
    blocked = err.code == "E502";
  }
  check(blocked, "expected E502 when allow_mixed_precision is false");

  opts.allow_mixed_precision = true;
  const auto kernel = specialize(sym, opts);
  const auto& cast_op = kernel.program().payloads.at(1).ops.at(0);
  check(cast_op.op == Op::cast && cast_op.type.dtype == DType::f16,
        "mixed-precision cast did not specialize cleanly");

  // Omitting explicit cast triggers E202 (no implicit narrowing).
  std::string bad(fp16_gemm);
  bad.replace(bad.find("cast(s, f16)"), 12, "s");
  bool rejected_implicit = false;
  try {
    (void)parse_template(bad);
  } catch (const Diagnostic& err) {
    rejected_implicit = err.code == "E202";
  }
  check(rejected_implicit, "missing explicit cast did not trigger E202");
}

}  // namespace

int main() try {
  test_symbolic_and_lsp_index();
  test_multi_error_recovery();
  test_pass_mutation_and_reschedule();
  test_mixed_precision_cast();
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
