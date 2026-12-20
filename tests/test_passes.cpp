import std;
import tileir;

using namespace tileir;

static void check(bool cond, std::string_view msg) {
  if (!cond) {
    std::println("FAIL: {}", msg);
    std::exit(1);
  }
}

static void test_const_fold_and_dce() {
  const std::string src = R"(
kernel @pass_test(%X: f32[8], mut %Y: f32[8]) {
  map<logical> [8] {
    %v0: f32 = load %X strides=[1]
    %v1: f32 = const 2
    %v2: f32 = const 3
    %v3: f32 = elem.add %v1 %v2
    %v4: f32 = elem.mul %v0 %v3
    %v5: f32 = const 99
    %v6: f32 = elem.add %v4 %v5
    %v7: f32 = elem.mul %v6 %v5
    store %Y strides=[1] <- %v4
  }
}
)";

  auto parsed = parse_ir(src);
  check(parsed.has_value(), parsed ? "" : parsed.error().str());
  KernelIR before = *parsed;
  KernelIR after = *parsed;

  std::string trace;
  PassManager pm = PassManager::default_pipeline(PassOptions{true, true, &trace});
  auto pr = pm.run(after);
  check(pr.has_value(), pr ? "" : pr.error().str());

  std::string dumped = dump_ir(after);
  check(dumped.find("const 5") != std::string::npos, "Simplify should fold 2 + 3 -> 5");
  check(dumped.find("const 99") == std::string::npos, "DCE should eliminate dead const 99");
  check(dumped.find("elem.add") == std::string::npos, "DCE+Simplify should leave zero elem.add");

  std::array<float, 8> x{1, -2, 3.5f, 4, -5, 6, 0.25f, 8};
  std::array<float, 8> y_ref{}, y_opt{};
  RefInterpBackend ref_be;
  CpuUjitBackend jit_be(false);
  auto k_before = ref_be.compile(before);
  auto k_after = jit_be.compile(after);
  check(k_before.has_value() && k_after.has_value(), "compile before/after");

  void* b1[2] = {x.data(), y_ref.data()};
  void* b2[2] = {x.data(), y_opt.data()};
  (*k_before)->invoke(b1, nullptr, nullptr);
  (*k_after)->invoke(b2, nullptr, nullptr);
  for (size_t i = 0; i < 8; ++i) {
    check(std::fabs(y_ref[i] - y_opt[i]) < 1e-6f && std::fabs(y_opt[i] - x[i] * 5.0f) < 1e-6f,
          "semantic mismatch after Simplify + DCE");
  }
  std::println("[PASS] PassManager (Simplify + O(N) DCE) from .tir text + semantic oracle");
}

static void test_fma_algebra_cast_cse() {
  const std::string src = R"(
kernel @fma_cse_test(%A: f32[8], %B: f32[8], %C: f32[8], mut %Out: f32[8]) {
  map<logical> [8] {
    %a: f32 = load %A strides=[1]
    %b: f32 = load %B strides=[1]
    %c: f32 = load %C strides=[1]
    %a2: f32 = load %A strides=[1]
    %z: f32 = const 0
    %one: f32 = const 1
    %a_id: f32 = elem.add %a2 %z
    %b_id: f32 = elem.mul %b %one
    %neg1: f32 = elem.neg %b_id
    %neg2: f32 = elem.neg %neg1
    %bc1: i32 = cast.bitcast %a_id
    %bc2: f32 = cast.bitcast %bc1
    %m1: f32 = elem.mul %bc2 %neg2
    %fma1: f32 = elem.add %m1 %c
    %m2: f32 = elem.mul %bc2 %c
    %fms1: f32 = elem.sub %m2 %neg2
    %m3: f32 = elem.mul %neg2 %c
    %fnma1: f32 = elem.sub %bc2 %m3
    %s1: f32 = elem.add %fma1 %fms1
    %s2: f32 = elem.add %s1 %fnma1
    store %Out strides=[1] <- %s2
  }
}
)";

  auto parsed = parse_ir(src);
  check(parsed.has_value(), parsed ? "" : parsed.error().str());
  KernelIR after = *parsed;

  auto pr = PassManager::default_pipeline(PassOptions{true, false, nullptr}).run(after);
  check(pr.has_value(), pr ? "" : pr.error().str());

  std::string dumped = dump_ir(after);
  check(dumped.find("elem.fma") != std::string::npos, "Simplify should contract mul+add -> elem.fma");
  check(dumped.find("elem.fms") != std::string::npos, "Simplify should contract mul-c -> elem.fms");
  check(dumped.find("elem.fnma") != std::string::npos, "Simplify should contract c-mul -> elem.fnma");
  check(dumped.find("elem.mul") == std::string::npos, "All contracted muls should be eliminated");
  check(dumped.find("elem.neg") == std::string::npos, "Double neg should be eliminated");
  check(dumped.find("cast.bitcast") == std::string::npos, "Inverse bitcast should be eliminated");

  auto reparsed = parse_ir(dumped);
  check(reparsed.has_value(), reparsed ? "" : reparsed.error().str());
  std::string d_reparsed = dump_ir(*reparsed);
  auto reparsed2 = parse_ir(d_reparsed);
  check(reparsed2.has_value() && dump_ir(*reparsed2) == d_reparsed,
        "FMA .tir round-trip must be bit-exact");

  std::array<float, 8> a{1.5f, -2.0f, 0.5f, 3.25f, -1.25f, 4.0f, 0.75f, -3.5f};
  std::array<float, 8> b{2.0f, 1.5f, -3.0f, 0.5f, 2.5f, -1.0f, 1.25f, 2.0f};
  std::array<float, 8> c{-0.5f, 3.0f, 1.25f, -2.0f, 0.75f, 5.0f, -1.5f, 0.25f};
  std::array<float, 8> o_ref{}, o_avx{}, o_sse{};
  RefInterpBackend ref_be;
  CpuUjitBackend avx_be(false);
  CpuUjitBackend sse_be(true);
  auto kr = ref_be.compile(after);
  auto ka = avx_be.compile(after);
  auto ks = sse_be.compile(after);
  check(kr && ka && ks, "compile FMA kernel across RefInterp/AVX2/SSE2");

  void* pr_args[4] = {a.data(), b.data(), c.data(), o_ref.data()};
  void* pa_args[4] = {a.data(), b.data(), c.data(), o_avx.data()};
  void* ps_args[4] = {a.data(), b.data(), c.data(), o_sse.data()};
  (*kr)->invoke(pr_args, nullptr, nullptr);
  (*ka)->invoke(pa_args, nullptr, nullptr);
  (*ks)->invoke(ps_args, nullptr, nullptr);

  for (size_t i = 0; i < 8; ++i) {
    float expected = std::fmaf(a[i], b[i], c[i]) +
                     std::fmaf(a[i], c[i], -b[i]) +
                     std::fmaf(-b[i], c[i], a[i]);
    check(std::fabs(o_ref[i] - expected) < 1e-5f, "RefInterp FMA mismatch");
    check(std::fabs(o_avx[i] - expected) < 1e-5f, "AVX2 FMA mismatch");
    check(std::fabs(o_sse[i] - expected) < 1e-5f, "SSE2 FMA mismatch");
  }
  std::println("[PASS] SimplifyPass (FMA/FMS/FNMA contraction + .tir round-trip + Algebra + BitCast + CSE)");
}

static void test_licm_for_loop() {
  KernelIR ir;
  ir.name = "licm_test";
  IRBuilder b(ir);
  uint32_t pX = b.add_param("X", {4, 8}, DType::F32, false);
  uint32_t pY = b.add_param("Y", {4}, DType::F32, true);

  b.begin_map(Shape{4}, Scope::Block);
  ValId init = b.emit_const_f32(0.0f);
  ForHandle fh = b.begin_for(0, 8, 1, {init});
  ValId row = b.emit_index(0);
  ValId col = b.emit_index(1);
  ValId stride = b.emit_const_i32(8);
  ValId row_base = b.emit_int_elem(IntOp::Mul, row, stride);  // loop-invariant!
  ValId off = b.emit_int_elem(IntOp::Add, row_base, col);
  ValId x = b.emit_load_at(pX, off);
  ValId acc = b.emit_elem(ElemOp::Add, fh.iter_args[0], x);
  b.emit_yield({acc});
  b.end_for();
  ValId row_out = b.emit_index(0);
  b.emit_store_at(pY, row_out, fh.outputs[0]);
  b.end_map();

  auto pr = PassManager::default_pipeline(PassOptions{true, false, nullptr}).run(ir);
  check(pr.has_value(), pr ? "" : pr.error().str());

  const MapOp& mop = ir.ops[ir.regions[ir.root_region].ops[0]].as<MapOp>();
  RegionId map_body = mop.body;
  OpId for_oid = kInvalidOp;
  size_t for_pos = 0;
  for (size_t i = 0; i < ir.regions[map_body].ops.size(); ++i) {
    if (ir.ops[ir.regions[map_body].ops[i]].is<ForOp>()) {
      for_oid = ir.regions[map_body].ops[i];
      for_pos = i;
      break;
    }
  }
  check(for_oid != kInvalidOp, "ForOp must exist");
  check(for_pos >= 2, "LICM should hoist invariant ops before ForOp");

  RegionId for_body = ir.ops[for_oid].as<ForOp>().body;
  for (OpId oid : ir.regions[for_body].ops) {
    const Op& op = ir.ops[oid];
    check(!(op.is<IndexOp>() && op.as<IndexOp>().dim_idx == 0), "index(0) must be hoisted out of ForOp");
    check(!(op.is<IntElemOpNode>() && op.as<IntElemOpNode>().op == IntOp::Mul),
          "invariant int.mul must be hoisted out of ForOp");
  }

  std::array<float, 32> x_data{};
  for (size_t i = 0; i < 32; ++i) x_data[i] = static_cast<float>(i + 1);
  std::array<float, 4> y_ref{}, y_jit{};
  RefInterpBackend ref_be;
  CpuUjitBackend jit_be(false);
  auto kr = ref_be.compile(ir);
  auto kj = jit_be.compile(ir);
  check(kr && kj, "compile LICM kernel");
  void* b1[2] = {x_data.data(), y_ref.data()};
  void* b2[2] = {x_data.data(), y_jit.data()};
  (*kr)->invoke(b1, nullptr, nullptr);
  (*kj)->invoke(b2, nullptr, nullptr);
  for (int r = 0; r < 4; ++r) {
    float exp_sum = 0.0f;
    for (int c = 0; c < 8; ++c) exp_sum += x_data[r * 8 + c];
    check(std::fabs(y_ref[r] - exp_sum) < 1e-5f && std::fabs(y_jit[r] - exp_sum) < 1e-5f,
          "LICM semantic mismatch");
  }
  std::println("[PASS] SimplifyPass (ForOp LICM hoisting + semantic oracle)");
}

static void test_bounds_elim() {
  auto make_2d_copy = [](int32_t M, int32_t N, int32_t TM, int32_t TN) {
    KernelIR ir;
    ir.name = "bounds_test";
    IRBuilder b(ir);
    uint32_t pA = b.add_param("A", {M, N}, DType::F32, false);
    uint32_t pB = b.add_param("B", {M, N}, DType::F32, true);
    int32_t gm = (M + TM - 1) / TM;
    int32_t gn = (N + TN - 1) / TN;
    b.begin_map(Shape{gm, gn}, Scope::Block);
    ValId bm = b.emit_index(0);
    ValId bn = b.emit_index(1);
    ValId r0 = b.emit_int_elem(IntOp::Mul, bm, b.emit_const_i32(TM));
    ValId c0 = b.emit_int_elem(IntOp::Mul, bn, b.emit_const_i32(TN));
    ValId off = b.emit_int_elem(IntOp::Add, b.emit_int_elem(IntOp::Mul, r0, b.emit_const_i32(N)), c0);
    ValId br = b.emit_const_i32(M);
    ValId bc = b.emit_const_i32(N);
    ValId pad = b.emit_const_f32(0.0f);
    ValId t = b.emit_load_tile_2d(pA, off, {TM, TN}, {N, 1}, r0, c0, br, bc, pad);
    b.emit_store_tile_2d(pB, off, t, {TM, TN}, {N, 1}, r0, c0, br, bc);
    b.end_map();
    return ir;
  };

  // Case 1: exact multiple (32x32 with 8x8 tiles) -> bounds must be completely eliminated!
  KernelIR exact_ir = make_2d_copy(32, 32, 8, 8);
  auto r1 = PassManager::default_pipeline(PassOptions{true, false, nullptr}).run(exact_ir);
  check(r1.has_value(), r1 ? "" : r1.error().str());
  std::string d1 = dump_ir(exact_ir);
  check(d1.find("bounds=") == std::string::npos, "BoundsElim should remove in-bounds 2D bounds");
  check(d1.find("pad=") == std::string::npos, "BoundsElim should remove unused pad_val");

  // Case 2: non-multiple (30x30 with 8x8 tiles) -> bounds must be preserved!
  KernelIR tail_ir = make_2d_copy(30, 30, 8, 8);
  auto r2 = PassManager::default_pipeline(PassOptions{true, false, nullptr}).run(tail_ir);
  check(r2.has_value(), r2 ? "" : r2.error().str());
  std::string d2 = dump_ir(tail_ir);
  check(d2.find("bounds=") != std::string::npos, "BoundsElim must keep bounds when tail exists");

  std::vector<float> a(30 * 30), b_ref(30 * 30, -1.0f), b_jit(30 * 30, -1.0f);
  for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(i) * 0.25f;
  RefInterpBackend ref_be;
  CpuUjitBackend jit_be(false);
  auto kr = ref_be.compile(tail_ir);
  auto kj = jit_be.compile(tail_ir);
  check(kr && kj, "compile tail bounds kernel");
  void* p1[2] = {a.data(), b_ref.data()};
  void* p2[2] = {a.data(), b_jit.data()};
  (*kr)->invoke(p1, nullptr, nullptr);
  (*kj)->invoke(p2, nullptr, nullptr);
  for (size_t i = 0; i < a.size(); ++i) {
    check(b_ref[i] == a[i] && b_jit[i] == a[i], "tail bounds semantic mismatch");
  }
  std::println("[PASS] BoundsElimPass (static in-bounds elimination + tail preservation)");
}


static void test_graph_fusion() {
  // 1) Rule A (widening + narrowing storage cast absorption)
  {
    GraphBuilder gb;
    TensorId x = gb.add_input("x", Shape{64}, DType::BF16);
    TensorId xf = gb.cast("to_f32", x, DType::F32);
    TensorId yf = nn::relu(gb, "relu", xf);
    TensorId out = gb.add_output("out", Shape{64}, DType::BF16);
    gb.cast("to_bf16", yf, DType::BF16, out);
    check(gb.graph().nodes.size() == 3, "expected 3 nodes before cast fusion");
    Graph fused = fuse_graph(gb.graph());
    check(fused.nodes.size() == 1, "widening + narrowing cast should fuse into 1 kernel");
    auto cg = compile_graph(gb.graph());
    check(cg.has_value() && cg->launches.size() == 1 && cg->memory_plan.temp_arena_bytes == 0,
          "cast-fused graph must have 1 launch and 0 TempArena");
  }

  // 2) Rule B (General 2D-Tiled Epilogue: MatMul -> Bias -> ReLU -> BF16 Cast => 1 kernel)
  {
    GraphBuilder gb;
    TensorId a = gb.add_input("A", Shape{24, 32}, DType::F32);
    TensorId b = gb.add_input("B", Shape{32, 24}, DType::F32);
    TensorId bias = gb.add_input("bias", Shape{24}, DType::F32);
    TensorId out = gb.add_output("out", Shape{24, 24}, DType::BF16);
    TensorId mm = gb.matmul("mm", a, b);
    TensorId ba = gb.elem("bias_add", ElemOp::Add, {mm, bias});
    TensorId rl = nn::relu(gb, "relu", ba);
    gb.cast("to_bf16", rl, DType::BF16, out);
    check(gb.graph().nodes.size() == 4, "expected 4 nodes before tiled epilogue fusion");

    auto cg = compile_graph(gb.graph());
    check(cg.has_value(), cg ? "" : cg.error().str());
    check(cg->launches.size() == 1, "MatMul+Bias+ReLU+Cast(BF16) should fuse into 1 kernel");
    check(cg->memory_plan.temp_arena_bytes == 0, "Fused MatMul epilogue must use 0 TempArena");

    // Cross-backend semantic check (RefInterp vs AVX2 vs SSE2)
    std::vector<float> va(24 * 32), vb(32 * 24), vbias(24);
    for (size_t i = 0; i < va.size(); ++i) va[i] = std::sin(static_cast<float>(i) * 0.13f);
    for (size_t i = 0; i < vb.size(); ++i) vb[i] = std::cos(static_cast<float>(i) * 0.17f);
    for (size_t i = 0; i < vbias.size(); ++i) vbias[i] = static_cast<float>(i) * 0.05f - 0.5f;

    auto run = [&](std::unique_ptr<IBackend> be) {
      auto rt = Runtime::create(*cg, std::move(be), 1);
      check(rt.has_value(), "Runtime::create fused epilogue");
      std::memcpy((*rt)->input_ptr("A", 0), va.data(), va.size() * 4);
      std::memcpy((*rt)->input_ptr("B", 0), vb.data(), vb.size() * 4);
      std::memcpy((*rt)->input_ptr("bias", 0), vbias.data(), vbias.size() * 4);
      (*rt)->run(0, {});
      std::vector<uint16_t> out_bf16(24 * 24);
      std::memcpy(out_bf16.data(), (*rt)->output_ptr("out", 0), out_bf16.size() * 2);
      return out_bf16;
    };
    auto r_ref = run(std::make_unique<RefInterpBackend>());
    auto r_avx = run(std::make_unique<CpuUjitBackend>(false));
    auto r_sse = run(std::make_unique<CpuUjitBackend>(true));
    for (size_t i = 0; i < r_ref.size(); ++i) {
      check(r_ref[i] == r_avx[i], "Fused MatMul+Bias+ReLU+BF16 AVX2 vs Ref mismatch");
      check(r_ref[i] == r_sse[i], "Fused MatMul+Bias+ReLU+BF16 SSE2 vs Ref mismatch");
    }
  }

  // 3) Rule C (Same-Grid Vertical Fusion: Reduce(Sum, axis=1) -> Scale -> Add => 1 kernel)
  {
    GraphBuilder gb;
    TensorId x = gb.add_input("X", Shape{16, 32}, DType::F32);
    TensorId b = gb.add_input("B", Shape{16}, DType::F32);
    TensorId s = gb.reduce("sum", ReduceOp::Sum, x, 1);
    TensorId m = nn::scale(gb, "mean", s, 1.0f / 32.0f);
    TensorId out = gb.elem("shift", ElemOp::Add, {m, b});
    gb.graph().tensors[out].kind = TensorKind::Output;
    gb.graph().tensors[out].name = "out";
    check(gb.graph().nodes.size() == 3, "expected 3 nodes before vertical reduce fusion");

    auto cg = compile_graph(gb.graph());
    check(cg.has_value(), cg ? "" : cg.error().str());
    check(cg->launches.size() == 1, "Reduce(axis=1)+Scale+Add should vertically fuse into 1 kernel");
    check(cg->memory_plan.temp_arena_bytes == 0, "Vertically fused Reduce chain must use 0 TempArena");

    std::vector<float> vx(16 * 32), vb(16);
    for (size_t i = 0; i < vx.size(); ++i) vx[i] = std::sin(static_cast<float>(i) * 0.11f);
    for (size_t i = 0; i < vb.size(); ++i) vb[i] = static_cast<float>(i) * 0.25f;

    auto run = [&](std::unique_ptr<IBackend> be) {
      auto rt = Runtime::create(*cg, std::move(be), 1);
      check(rt.has_value(), "Runtime::create fused reduce");
      std::memcpy((*rt)->input_ptr("X", 0), vx.data(), vx.size() * 4);
      std::memcpy((*rt)->input_ptr("B", 0), vb.data(), vb.size() * 4);
      (*rt)->run(0, {});
      std::vector<float> res(16);
      std::memcpy(res.data(), (*rt)->output_ptr("out", 0), res.size() * 4);
      return res;
    };
    auto r_ref = run(std::make_unique<RefInterpBackend>());
    auto r_avx = run(std::make_unique<CpuUjitBackend>(false));
    auto r_sse = run(std::make_unique<CpuUjitBackend>(true));
    for (size_t i = 0; i < r_ref.size(); ++i) {
      check(std::abs(r_ref[i] - r_avx[i]) < 1e-5f, "Fused Reduce+Scale+Add AVX2 vs Ref mismatch");
      check(std::abs(r_ref[i] - r_sse[i]) < 1e-5f, "Fused Reduce+Scale+Add SSE2 vs Ref mismatch");
    }
  }

  // 4) Prologue + Loop-Fold: Full RMSNorm (sq -> sumsq -> rsqrt -> norm -> scale) => 1 kernel!
  {
    GraphBuilder gb;
    TensorId x = gb.add_input("X", Shape{8, 32}, DType::F32);
    TensorId w = gb.add_input("W", Shape{32}, DType::F32);
    auto rn = nn::rmsnorm(gb, "rn", x, w, 1e-5f);
    TensorId out = gb.add_output("Y", Shape{8, 32}, DType::F32);
    gb.cast("out_copy", rn.y, DType::F32, out);
    auto cg = compile_graph(gb.graph());
    check(cg.has_value(), cg ? "" : cg.error().str());
    // rn_sq + rn_sumsq + rn_rsqrt + rn_norm + rn_scale all fuse into 1 kernel (+1 F32->F32 copy or 2 max)
    // Better: mark rn.y directly as Output to verify 1 kernel & 0 TempArena!
    GraphBuilder gb2;
    TensorId x2 = gb2.add_input("X", Shape{8, 32}, DType::F32);
    TensorId w2 = gb2.add_input("W", Shape{32}, DType::F32);
    auto rn2 = nn::rmsnorm(gb2, "rn", x2, w2, 1e-5f);
    TensorId y_root = resolve_alias_root(gb2.graph(), rn2.y);
    gb2.graph().tensors[y_root].kind = TensorKind::Output;
    gb2.graph().tensors[y_root].name = "Y";
    auto cg2 = compile_graph(gb2.graph());
    check(cg2.has_value(), cg2 ? "" : cg2.error().str());
    if (cg2->launches.size() != 1) std::println("{}", dump_compiled_graph(*cg2));
    check(cg2->launches.size() == 1, "Full RMSNorm forward must fuse into 1 single kernel");
    check(cg2->memory_plan.temp_arena_bytes == 0, "Fused 1-kernel RMSNorm must use 0 TempArena");

    std::vector<float> vx(8 * 32), vw(32);
    for (size_t i = 0; i < vx.size(); ++i) vx[i] = std::sin(static_cast<float>(i) * 0.19f);
    for (size_t i = 0; i < vw.size(); ++i) vw[i] = 0.5f + static_cast<float>(i) * 0.03f;
    auto run = [&](std::unique_ptr<IBackend> be) {
      auto rt = Runtime::create(*cg2, std::move(be), 1);
      check(rt.has_value(), "Runtime::create fused RMSNorm");
      std::memcpy((*rt)->input_ptr("X", 0), vx.data(), vx.size() * 4);
      std::memcpy((*rt)->input_ptr("W", 0), vw.data(), vw.size() * 4);
      (*rt)->run(0, {});
      std::vector<float> res(8 * 32);
      std::memcpy(res.data(), (*rt)->output_ptr("Y", 0), res.size() * 4);
      return res;
    };
    auto r_ref = run(std::make_unique<RefInterpBackend>());
    auto r_avx = run(std::make_unique<CpuUjitBackend>(false));
    auto r_sse = run(std::make_unique<CpuUjitBackend>(true));
    for (size_t i = 0; i < r_ref.size(); ++i) {
      check(std::abs(r_ref[i] - r_avx[i]) < 1e-5f, "1-kernel RMSNorm AVX2 vs Ref mismatch");
      check(std::abs(r_ref[i] - r_sse[i]) < 1e-5f, "1-kernel RMSNorm SSE2 vs Ref mismatch");
    }
  }

  // 5) Multi-Output Tiled Epilogue: MatMul -> fan-out to BOTH ReLU(Z) and Scale(Z) => 1 kernel!
  {
    GraphBuilder gb;
    TensorId a = gb.add_input("A", Shape{16, 24}, DType::F32);
    TensorId b = gb.add_input("B", Shape{24, 16}, DType::F32);
    TensorId z = gb.matmul("mm", a, b);
    TensorId o1 = nn::relu(gb, "relu", z);
    TensorId o2 = nn::scale(gb, "sc", z, 2.5f);
    gb.graph().tensors[o1].kind = TensorKind::Output; gb.graph().tensors[o1].name = "O1";
    gb.graph().tensors[o2].kind = TensorKind::Output; gb.graph().tensors[o2].name = "O2";

    auto cg = compile_graph(gb.graph());
    check(cg.has_value(), cg ? "" : cg.error().str());
    check(cg->launches.size() == 1, "Multi-output MatMul fan-out (ReLU + Scale) must fuse into 1 kernel");
    check(cg->memory_plan.temp_arena_bytes == 0, "Fused multi-output MatMul must use 0 TempArena");

    std::vector<float> va(16 * 24), vb(24 * 16);
    for (size_t i = 0; i < va.size(); ++i) va[i] = std::sin(static_cast<float>(i) * 0.13f);
    for (size_t i = 0; i < vb.size(); ++i) vb[i] = std::cos(static_cast<float>(i) * 0.17f);
    auto run = [&](std::unique_ptr<IBackend> be) {
      auto rt = Runtime::create(*cg, std::move(be), 1);
      check(rt.has_value(), "Runtime::create multi-output MatMul");
      std::memcpy((*rt)->input_ptr("A", 0), va.data(), va.size() * 4);
      std::memcpy((*rt)->input_ptr("B", 0), vb.data(), vb.size() * 4);
      (*rt)->run(0, {});
      std::vector<float> res(16 * 16 * 2);
      std::memcpy(res.data(), (*rt)->output_ptr("O1", 0), 16 * 16 * 4);
      std::memcpy(res.data() + 16 * 16, (*rt)->output_ptr("O2", 0), 16 * 16 * 4);
      return res;
    };
    auto r_ref = run(std::make_unique<RefInterpBackend>());
    auto r_avx = run(std::make_unique<CpuUjitBackend>(false));
    auto r_sse = run(std::make_unique<CpuUjitBackend>(true));
    for (size_t i = 0; i < r_ref.size(); ++i) {
      check(std::abs(r_ref[i] - r_avx[i]) < 1e-4f, "Multi-output MatMul AVX2 vs Ref mismatch");
      check(std::abs(r_ref[i] - r_sse[i]) < 1e-4f, "Multi-output MatMul SSE2 vs Ref mismatch");
    }
  }

  std::println("[PASS] GraphFusionPass (Cast + Prologue/Epilogue + Loop-Fold 1-Kernel RMSNorm + Multi-Output)");
}


static void test_flow_trace_and_cost_model() {
  const HardwareSpec cpu_hw = HardwareSpec::default_cpu();
  const HardwareSpec rtx3090 = HardwareSpec::rtx_3090();
  const HardwareSpec rtx4090 = HardwareSpec::rtx_4090();
  const HardwareSpec rtx5090 = HardwareSpec::rtx_5090();

  // 1) Pure IR FlowTrace on BF16-storage MatMul (widening cast absorbed by Rule A)
  {
    GraphBuilder gb;
    TensorId a_bf16 = gb.add_input("A", Shape{1024, 1024}, DType::BF16);
    TensorId b_bf16 = gb.add_input("B", Shape{1024, 1024}, DType::BF16);
    TensorId a_f32 = gb.cast("a_up", a_bf16, DType::F32);
    TensorId b_f32 = gb.cast("b_up", b_bf16, DType::F32);
    TensorId c = gb.matmul("mm", a_f32, b_f32);
    gb.graph().tensors[c].kind = TensorKind::Output;
    gb.graph().tensors[c].name = "C";

    auto cg = compile_graph(gb.graph(), nullptr, rtx4090);
    check(cg.has_value() && cg->launches.size() == 1, "BF16 MatMul cast fusion -> 1 kernel");
    check(verify_ir(cg->launches[0].ir).has_value(), "Reblocked GPU BF16 MatMul IR must verify");
    FlowTrace ft = trace_compute_flow(cg->launches[0].ir);
    check(cg->launches[0].ir.schedule.has_value(), "GPU BF16 MatMul must carry CostModel schedule");
    check(ft.work_tile_m == cg->launches[0].ir.schedule->tile_m &&
          ft.work_tile_n == cg->launches[0].ir.schedule->tile_n,
          "DotReblockPass must reblock GPU Dot IR (BM, BN) to CostModel ScheduleConfig");
    check(ft.has_dot, "FlowTrace must detect DotOp");
    check(ft.dot_operand_dtype == DType::BF16, "FlowTrace must trace BF16 storage dtype feeding DotOp");
    check(ft.problem_m == 1024 && ft.problem_n == 1024 && ft.problem_k == 1024,
          "FlowTrace must infer 1024x1024x1024 problem geometry");
    check(ft.total_tensor_flops_per_pt * ft.grid_points >= 2ull * 1024ull * 1024ull * 1024ull,
          "FlowTrace total tensor FLOPs must equal 2*M*N*K");
    check(ft.peak_live_tile_elems > 0, "FlowTrace must track O(N) live tile pressure");

    // Hard SMEM overflow check on RTX 4090 (100 KB SMEM)
    ScheduleConfig huge_cfg;
    huge_cfg.tile_m = 256;
    huge_cfg.tile_n = 256;
    huge_cfg.tile_k = 64;
    huge_cfg.num_warps = 8;
    huge_cfg.num_stages = 4;  // (256*64 + 64*256)*2B * 4 = 256 KB > 100 KB
    CostEstimate huge_est = evaluate_cost(ft, rtx4090, huge_cfg);
    check(!huge_est.feasible && huge_est.bottleneck == BottleneckKind::SmemLimit,
          "Oversized SMEM schedule must be rejected with SmemLimit");
  }

  // 2) ScheduleSolver on large BF16 GEMM (4096^3): RTX 5090 < RTX 4090 < RTX 3090
  {
    FlowTrace gemm4096;
    gemm4096.has_dot = true;
    gemm4096.has_2d_tiles = true;
    gemm4096.dot_operand_dtype = DType::BF16;
    gemm4096.problem_m = 4096;
    gemm4096.problem_n = 4096;
    gemm4096.problem_k = 4096;
    gemm4096.work_tile_m = 16;
    gemm4096.work_tile_n = 16;

    auto s3090 = solve_schedule(gemm4096, rtx3090);
    auto s4090 = solve_schedule(gemm4096, rtx4090);
    auto s5090 = solve_schedule(gemm4096, rtx5090);
    check(s3090.cost.feasible && s4090.cost.feasible && s5090.cost.feasible,
          "4096^3 BF16 GEMM must find feasible schedules on all RTX GPUs");
    check(s4090.config.num_stages >= 2, "RTX 4090 GEMM should select multi-stage async pipeline");
    check(s4090.config.split_k == 1, "4096^3 GEMM already saturates SMs and should not Split-K");
    check(s4090.cost.bottleneck == BottleneckKind::Compute,
          "4096^3 BF16 GEMM on RTX 4090 should be Compute-bound");
    check(s5090.cost.est_us < s4090.cost.est_us && s4090.cost.est_us < s3090.cost.est_us,
          "Estimated latency must scale monotonically: RTX 5090 < RTX 4090 < RTX 3090");
  }

  // 3) ScheduleSolver Split-K selection on small-MN, huge-K GEMM (128 x 128 x 8192) on RTX 4090
  {
    FlowTrace thin_k;
    thin_k.has_dot = true;
    thin_k.has_2d_tiles = true;
    thin_k.dot_operand_dtype = DType::BF16;
    thin_k.problem_m = 128;
    thin_k.problem_n = 128;
    thin_k.problem_k = 8192;
    thin_k.work_tile_m = 16;
    thin_k.work_tile_n = 16;

    auto res = solve_schedule(thin_k, rtx4090);
    check(res.cost.feasible, "Split-K GEMM schedule must be feasible");
    check(res.config.split_k > 1,
          "Small-MN large-K GEMM on 128-SM RTX 4090 must enable Split-K");
  }

  // 4) Cost-Gated GraphFusionPass: RMSNorm [2, 65536] vs [256, 128] on CPU vs RTX 4090
  {
    auto build_rmsnorm = [](int32_t R, int32_t D) {
      GraphBuilder gb;
      TensorId x = gb.add_input("X", Shape{R, D}, DType::F32);
      TensorId w = gb.add_input("W", Shape{D}, DType::F32);
      auto rn = nn::rmsnorm(gb, "rn", x, w, 1e-5f);
      TensorId y_root = resolve_alias_root(gb.graph(), rn.y);
      gb.graph().tensors[y_root].kind = TensorKind::Output;
      gb.graph().tensors[y_root].name = "Y";
      return gb.graph();
    };

    // [2, 65536]: CPU (1 CU) accepts Loop-Fold -> 1 kernel; RTX 4090 (128 SMs) rejects Loop-Fold!
    Graph g_skinny = build_rmsnorm(2, 65536);
    auto cg_cpu = compile_graph(g_skinny, nullptr, cpu_hw);
    auto cg_gpu = compile_graph(g_skinny, nullptr, rtx4090);
    check(cg_cpu.has_value() && cg_gpu.has_value(), "compile RMSNorm [2, 65536] CPU & GPU");
    check(cg_cpu->launches.size() == 1,
          "RMSNorm [2, 65536] on CPU must accept Loop-Fold -> 1 kernel");
    check(cg_gpu->launches.size() >= 2,
          "RMSNorm [2, 65536] on RTX 4090 must reject Loop-Fold to preserve 2D SM parallelism");

    // [256, 128]: 256 rows = 2 full waves on 128-SM RTX 4090 -> accepts Loop-Fold -> 1 kernel!
    Graph g_batched = build_rmsnorm(256, 128);
    auto cg_gpu_batched = compile_graph(g_batched, nullptr, rtx4090);
    check(cg_gpu_batched.has_value(), "compile RMSNorm [256, 128] GPU");
    check(cg_gpu_batched->launches.size() == 1,
          "RMSNorm [256, 128] on RTX 4090 must accept Loop-Fold -> 1 kernel");
  }

  // 5) Backend dynamic startup probing & backend-declared legal ScheduleSpace
  {
    CpuUjitBackend ujit_nat(false);
    CpuUjitBackend ujit_sse(true);
    RefInterpBackend ref_be;
    const HardwareSpec& hw_nat = ujit_nat.hardware_spec();
    const HardwareSpec& hw_sse = ujit_sse.hardware_spec();
    const HardwareSpec& hw_ref = ref_be.hardware_spec();

    check(hw_nat.simd_width >= hw_sse.simd_width && hw_sse.simd_width == 4,
          "Native CPU backend must probe >= SSE2 (4-lane) SIMD width");
    check(!hw_nat.schedule_space.dot_tiles.empty() && !hw_sse.schedule_space.dot_tiles.empty(),
          "CPU backends must declare non-empty legal dot tile spaces on startup");
    check(hw_ref.backend == BackendKind::RefInterp && hw_ref.schedule_space.vec_widths == std::vector<uint32_t>{1},
          "RefInterpBackend must declare its own scalar HardwareSpec & ScheduleSpace");

    // Prove ScheduleSolver strictly obeys backend-declared ScheduleSpace (no hardcoded fallback tiles)
    HardwareSpec custom_hw = rtx4090;
    custom_hw.schedule_space.dot_tiles = {DotTileShape{64, 128, 32}};
    custom_hw.schedule_space.num_warps = {4};
    custom_hw.schedule_space.num_stages = {3};
    custom_hw.schedule_space.group_m_values = {4};
    custom_hw.schedule_space.split_k_values = {1};

    FlowTrace dot_ft;
    dot_ft.has_dot = true;
    dot_ft.has_2d_tiles = true;
    dot_ft.dot_operand_dtype = DType::BF16;
    dot_ft.problem_m = 2048;
    dot_ft.problem_n = 2048;
    dot_ft.problem_k = 2048;
    dot_ft.work_tile_m = 16;
    dot_ft.work_tile_n = 16;

    auto custom_res = solve_schedule(dot_ft, custom_hw);
    check(custom_res.cost.feasible &&
          custom_res.config.tile_m == 64 && custom_res.config.tile_n == 128 &&
          custom_res.config.tile_k == 32 && custom_res.config.num_warps == 4 &&
          custom_res.config.num_stages == 3 && custom_res.config.group_m == 4,
          "ScheduleSolver must strictly select from backend-declared HardwareSpec::schedule_space");
  }


  // 6) Op-agnostic RetilePass / retile_kernel on a non-Dot 2D tiled elementwise kernel
  {
    KernelIR ir_retiled;
    ir_retiled.name = "add_2d_tiled";
    IRBuilder b(ir_retiled);
    uint32_t pA = b.add_param("A", Shape{37, 53}, DType::F32, false);
    uint32_t pB = b.add_param("B", Shape{37, 53}, DType::F32, false);
    uint32_t pC = b.add_param("C", Shape{37, 53}, DType::F32, true);
    b.begin_map(Shape{(37 + 15) / 16, (53 + 15) / 16});
    ValId rm = b.emit_index(0, 16);
    ValId cn = b.emit_index(1, 16);
    ValId ta = b.emit_load_tile_coords(pA, rm, cn, Shape{16, 16}, Strides{53, 1}, 37, 53);
    ValId tb = b.emit_load_tile_coords(pB, rm, cn, Shape{16, 16}, Strides{53, 1}, 37, 53);
    ValId tc = b.emit_elem(ElemOp::Add, ta, tb);
    b.emit_store_tile_coords(pC, rm, cn, tc, Shape{16, 16}, Strides{53, 1}, 37, 53);
    b.end_map();
    check(verify_ir(ir_retiled).has_value(), "initial 2D elem must pass verify_ir");
    AnalysisManager am_elem(ir_retiled);
    std::array<int32_t, 2> req_tiles = {8, 32};
    auto ch = retile_kernel(ir_retiled, am_elem, req_tiles);
    check(ch.has_value() && *ch, "retile_kernel must retile non-Dot 2D elementwise kernel");
    check(verify_ir(ir_retiled).has_value(), "retiled non-Dot 2D elementwise kernel must pass verify_ir");

    // Verify grid and tile shapes updated to (ceil(37/8)=5, ceil(53/32)=2) and [8, 32]
    bool saw_map = false, saw_load = false;
    for (const Op& op : ir_retiled.ops) {
      if (op.erased) continue;
      if (op.is<MapOp>()) {
        const auto& m = op.as<MapOp>();
        check(m.grid.size() == 2 && m.grid[0].max_val == 5 && m.grid[1].max_val == 2,
              "retiled 2D elem grid must be (5, 2)");
        saw_map = true;
      } else if (op.is<LoadOp>()) {
        const auto& l = op.as<LoadOp>();
        check(l.tile_shape == Shape({8, 32}) && l.static_bound_r == 37 && l.static_bound_c == 53,
              "retiled 2D elem LoadOp must have [8, 32] tile and (37, 53) bounds");
        saw_load = true;
      }
    }
    check(saw_map && saw_load, "retiled 2D elem must contain MapOp and LoadOp");

    // Execute retiled kernel on both RefInterp and CpuUjit and verify bit-exact result
    std::vector<float> va(37 * 53), vb(37 * 53), out_ref(37 * 53), out_ujit(37 * 53);
    for (size_t i = 0; i < va.size(); ++i) {
      va[i] = static_cast<float>(i) * 0.25f - 10.0f;
      vb[i] = static_cast<float>((i * 7) % 19) * 0.5f;
    }
    RefInterpBackend ref_be;
    CpuUjitBackend ujit_be(false);
    auto k_ref = ref_be.compile(ir_retiled);
    auto k_ujit = ujit_be.compile(ir_retiled);
    check(k_ref.has_value() && k_ujit.has_value(), "compile retiled 2D elem on Ref & UJIT");
    void* bufs_ref[3] = {va.data(), vb.data(), out_ref.data()};
    void* bufs_ujit[3] = {va.data(), vb.data(), out_ujit.data()};
    ref_be.launch(**k_ref, bufs_ref, nullptr);
    ujit_be.launch(**k_ujit, bufs_ujit, nullptr);
    for (size_t i = 0; i < va.size(); ++i) {
      check(out_ref[i] == va[i] + vb[i] && out_ujit[i] == out_ref[i],
            "retiled 2D elem output must be bit-exact across Ref & UJIT");
    }
  }

  // 7) 2D-Tiled Reduction Frontends (RMSNorm / LayerNorm / Softmax):
  // Verify structured coord_addr, first-class Rsqrt, and CostModel-driven multi-loop RetilePass on RTX 4090 vs CPU.
  {
    auto build_rmsnorm2 = [](int32_t R, int32_t D) {
      GraphBuilder gb;
      TensorId x = gb.add_input("X", Shape{R, D}, DType::F32);
      TensorId w = gb.add_input("W", Shape{D}, DType::F32);
      auto rn = nn::rmsnorm(gb, "rn", x, w, 1e-5f);
      TensorId y_root = resolve_alias_root(gb.graph(), rn.y);
      gb.graph().tensors[y_root].kind = TensorKind::Output;
      gb.graph().tensors[y_root].name = "Y";
      return gb.graph();
    };
    auto cg_gpu = compile_graph(build_rmsnorm2(256, 256), nullptr, rtx4090);
    check(cg_gpu.has_value() && cg_gpu->launches.size() == 1,
          "RMSNorm [256, 256] on RTX 4090 must fuse to 1 kernel");
    const KernelIR& rn_ir = cg_gpu->launches[0].ir;
    check(rn_ir.schedule.has_value() && rn_ir.schedule->block_k >= 64,
          "RTX 4090 RMSNorm [256, 256] must select CTA-wide block_k >= 64");
    int for_count = 0, tile_mem_count = 0;
    bool saw_rsqrt = false;
    for (const Op& op : rn_ir.ops) {
      if (op.erased) continue;
      if (op.is<ForOp>()) {
        check(op.as<ForOp>().step == static_cast<int32_t>(rn_ir.schedule->block_k),
              "All sibling ForOps in fused RMSNorm must be retiled to schedule->block_k");
        ++for_count;
      } else if (op.is<LoadOp>() && op.as<LoadOp>().tile_shape.size() == 2) {
        check(op.as<LoadOp>().coord_addr &&
                  op.as<LoadOp>().tile_shape[1] == static_cast<int32_t>(rn_ir.schedule->block_k),
              "RMSNorm 2D tile LoadOp must be structured coord_addr with retiled width");
        ++tile_mem_count;
      } else if (op.is<StoreOp>() && op.as<StoreOp>().tile_shape.size() == 2) {
        check(op.as<StoreOp>().coord_addr &&
                  op.as<StoreOp>().tile_shape[1] == static_cast<int32_t>(rn_ir.schedule->block_k),
              "RMSNorm 2D tile StoreOp must be structured coord_addr with retiled width");
        ++tile_mem_count;
      } else if (op.is<ElemOpNode>() && op.as<ElemOpNode>().op == ElemOp::Rsqrt) {
        saw_rsqrt = true;
      }
    }
    check(for_count == 2 && tile_mem_count >= 3 && saw_rsqrt,
          "Fused RMSNorm must have 2 retiled sibling ForOps, structured 2D tile mem, and Rsqrt");

    // Verify Softmax [128, 128] and LayerNorm [128, 128] on RTX 4090 also retile reduction loops >= 64
    GraphBuilder gb_sm;
    TensorId xs = gb_sm.add_input("X", Shape{128, 128}, DType::F32);
    TensorId ys = nn::softmax(gb_sm, "sm", xs, -1);
    gb_sm.graph().tensors[resolve_alias_root(gb_sm.graph(), ys)].kind = TensorKind::Output;
    gb_sm.graph().tensors[resolve_alias_root(gb_sm.graph(), ys)].name = "Y";
    auto cg_sm = compile_graph(gb_sm.graph(), nullptr, rtx4090);
    check(cg_sm.has_value(), "compile Softmax [128, 128] on RTX 4090");
    bool sm_retiled = false;
    for (const auto& l : cg_sm->launches) {
      for (const Op& op : l.ir.ops) {
        if (!op.erased && op.is<ForOp>() && op.as<ForOp>().step >= 64) sm_retiled = true;
      }
    }
    check(sm_retiled, "Softmax [128, 128] on RTX 4090 must retile reduction ForOp to >= 64");

    GraphBuilder gb_ln;
    TensorId xl = gb_ln.add_input("X", Shape{128, 128}, DType::F32);
    TensorId wl = gb_ln.add_input("W", Shape{128}, DType::F32);
    TensorId bl = gb_ln.add_input("B", Shape{128}, DType::F32);
    auto ln = nn::layernorm(gb_ln, "ln", xl, wl, bl, 1e-5f);
    gb_ln.graph().tensors[resolve_alias_root(gb_ln.graph(), ln.y)].kind = TensorKind::Output;
    gb_ln.graph().tensors[resolve_alias_root(gb_ln.graph(), ln.y)].name = "Y";
    auto cg_ln = compile_graph(gb_ln.graph(), nullptr, rtx4090);
    check(cg_ln.has_value(), "compile LayerNorm [128, 128] on RTX 4090");
    bool ln_retiled = false, ln_rsqrt = false;
    for (const auto& l : cg_ln->launches) {
      for (const Op& op : l.ir.ops) {
        if (!op.erased && op.is<ForOp>() && op.as<ForOp>().step >= 64) ln_retiled = true;
        if (!op.erased && op.is<ElemOpNode>() && op.as<ElemOpNode>().op == ElemOp::Rsqrt) ln_rsqrt = true;
      }
    }
    check(ln_retiled && ln_rsqrt, "LayerNorm [128, 128] on RTX 4090 must retile ForOp >= 64 and use Rsqrt");
  }
  std::println("[PASS] FlowTrace + CostModel + ScheduleSolver + Dynamic Backend Probe (CPU vs RTX 3090/4090/5090)");
}

int main() {
  test_const_fold_and_dce();
  test_fma_algebra_cast_cse();
  test_licm_for_loop();
  test_bounds_elim();
  test_graph_fusion();
  test_flow_trace_and_cost_model();
  return 0;
}
