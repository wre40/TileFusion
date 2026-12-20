import std;
import tileir;

using namespace tileir;

static std::atomic<size_t> g_alloc_count{0};
static std::atomic<bool> g_track_allocs{false};

void* operator new(std::size_t sz) {
  if (g_track_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
  }
  void* p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static void check(bool cond, std::string_view msg) {
  if (!cond) {
    std::println( "FAIL: {}", msg);
    std::exit(1);
  }
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

static void test_cross_backend_gemm_and_nondiv() {
  // Non-divisible 13x19x35 across all 4 transpose combinations: RefInterp vs AVX2 vs SSE2
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const int32_t M = 13, N = 35, K = 19;

  RefInterpBackend ref_be;
  CpuUjitBackend avx_be(false);
  CpuUjitBackend sse_be(true);

  float worst = 0.0f;
  for (bool ta : {false, true}) {
    for (bool tb : {false, true}) {
      Shape sa = ta ? Shape{K, M} : Shape{M, K};
      Shape sb = tb ? Shape{N, K} : Shape{K, N};
      std::vector<float> A(shape_numel(sa)), B(shape_numel(sb));
      for (float& v : A) v = dist(rng);
      for (float& v : B) v = dist(rng);

      KernelIR ir;
      ir.name = "gemm_nondiv";
      IRBuilder b(ir);
      uint32_t pa = b.add_param("A", sa, DType::F32, false);
      uint32_t pb = b.add_param("B", sb, DType::F32, false);
      uint32_t pc = b.add_param("C", Shape{M, N}, DType::F32, true);
      ops::emit_dot_kernel(b, pa, pb, pc, M, N, K, ta, tb, false);

      std::vector<float> c_ref(M * N, 0), c_avx(M * N, 0), c_sse(M * N, 0);
      auto kr = ref_be.compile(ir); check(kr.has_value(), "ref compile");
      auto ka = avx_be.compile(ir); check(ka.has_value(), "avx compile");
      auto ks = sse_be.compile(ir); check(ks.has_value(), "sse compile");

      void* br[3] = {A.data(), B.data(), c_ref.data()};
      void* ba[3] = {A.data(), B.data(), c_avx.data()};
      void* bs[3] = {A.data(), B.data(), c_sse.data()};
      (*kr)->invoke(br, nullptr, nullptr);
      (*ka)->invoke(ba, nullptr, nullptr);
      (*ks)->invoke(bs, nullptr, nullptr);

      worst = std::max(worst, max_abs_diff(c_ref, c_avx));
      worst = std::max(worst, max_abs_diff(c_ref, c_sse));
    }
  }
  check(worst < 1e-5f, "cross-backend GEMM diff too large");
  std::println("[PASS] Cross-backend oracle (RefInterp vs AVX2 vs SSE2) 13x19x35 4-transpose GEMM | max_err={:.2e}", worst);
}

static void test_bf16_f16_tile_cross_backend() {
  const int32_t M = 4, N = 10;
  std::vector<float> src_f32(M * N);
  for (int i = 0; i < M * N; ++i) src_f32[i] = (i - 20) * 0.125f;

  for (DType sdt : {DType::BF16, DType::F16}) {
    std::vector<uint16_t> in_h(M * N);
    for (int i = 0; i < M * N; ++i) {
      in_h[i] = (sdt == DType::BF16) ? f32_to_bf16(src_f32[i]) : f32_to_f16(src_f32[i]);
    }
    KernelIR ir;
    ir.name = "tile_codec";
    IRBuilder b(ir);
    uint32_t pin = b.add_param("in", Shape{M, N}, DType::F32, false, sdt, true);
    uint32_t pout = b.add_param("out", Shape{M, N}, DType::F32, true, sdt, true);
    b.begin_map(Shape{1}, Scope::Block);
    ValId z = b.emit_const_i32(0);
    ValId t = b.emit_load_tile(pin, z, Shape{M, N}, {N, 1});
    ValId t2 = b.emit_elem(ElemOp::Add, t, b.emit_const_f32(0.5f));
    b.emit_store_tile(pout, z, t2, Shape{M, N}, {N, 1});
    b.end_map();

    std::vector<uint16_t> o_ref(M * N), o_avx(M * N), o_sse(M * N);
    RefInterpBackend ref_be;
    CpuUjitBackend avx_be(false), sse_be(true);
    void* br[2] = {in_h.data(), o_ref.data()};
    void* ba[2] = {in_h.data(), o_avx.data()};
    void* bs[2] = {in_h.data(), o_sse.data()};
    (*ref_be.compile(ir))->invoke(br, nullptr, nullptr);
    (*avx_be.compile(ir))->invoke(ba, nullptr, nullptr);
    (*sse_be.compile(ir))->invoke(bs, nullptr, nullptr);
    check(o_ref == o_avx && o_ref == o_sse, "BF16/F16 bit-exact match across RefInterp/AVX2/SSE2");
  }
  std::println("[PASS] Cross-backend BF16 & F16 Tile Load/Store bit-exact (RefInterp == AVX2 == SSE2)");
}

static void test_symbolic_graph_zero_alloc() {
  const int32_t T_MAX = 16, D = 10;
  GraphBuilder gb;
  int32_t sT = gb.add_uniform("T_cur");
  ShapeSpec sp{sym_dim(T_MAX, sT), static_dim(D)};
  TensorId A = gb.add_input("A", sp);
  TensorId B = gb.add_input("B", sp);
  TensorId C = gb.elem("add_sym", ElemOp::Add, {A, B});
  // Copy C -> output via elem(Add, C, zero)? Even simpler: mark via custom or elem
  TensorId O = gb.add_output("O", sp);
  {
    KernelIR ir;
    ir.name = "copy_sym";
    IRBuilder b(ir);
    uint32_t pc = b.add_param("C", Shape{T_MAX, D}, DType::F32, false);
    uint32_t po = b.add_param("O", Shape{T_MAX, D}, DType::F32, true);
    int32_t ls = b.add_scalar("T_cur");
    b.begin_map(ShapeSpec{sym_dim(T_MAX, ls), static_dim(D)});
    b.emit_store(po, b.emit_load(pc, {D, 1}), {D, 1});
    b.end_map();
    gb.add_custom("copy_sym", std::move(ir), {C}, {O}, {}, {sT});
  }

  auto cg = compile_graph(gb.graph());
  check(cg.has_value(), cg ? "" : cg.error().str());

  for (bool force_sse2 : {false, true}) {
    auto rt_res = Runtime::create(*cg, std::make_unique<CpuUjitBackend>(force_sse2), 1);
    check(rt_res.has_value(), "Runtime::create");
    auto& rt = *rt_res;
    float* pA = rt->input_ptr("A", 0);
    float* pB = rt->input_ptr("B", 0);
    for (int i = 0; i < T_MAX * D; ++i) { pA[i] = float(i); pB[i] = 10.0f; }

    for (int t_cur : {0, 5, 13, 16}) {
      float u[1] = {float(t_cur)};
      g_alloc_count.store(0);
      g_track_allocs.store(true);
      rt->run(0, u);
      g_track_allocs.store(false);
      check(g_alloc_count.load() == 0, "symbolic Runtime::run must have 0 heap allocs");

      const float* pO = rt->output_ptr("O", 0);
      for (int r = 0; r < t_cur; ++r) {
        for (int c = 0; c < D; ++c) {
          check(std::fabs(pO[r * D + c] - (float(r * D + c) + 10.0f)) < 1e-6f, "sym output mismatch");
        }
      }
    }
  }
  std::println("[PASS] Symbolic Graph zero-alloc execution (T_cur=0,5,13,16, allocs=0, AVX2 & SSE2)");
}


static void test_expr_online_softmax_and_flash_attn() {
  // 1. Online Softmax via C++23 Expr eDSL: X[19, 53], tile BN=16 (non-divisible tail)
  {
    constexpr int32_t R = 19, N = 53, BN = 16;
    KernelIR ir = ops::make_online_softmax_kernel("online_softmax_dsl", R, N, BN);
    if (auto v = verify_ir(ir); !v) check(false, "online softmax verify: " + v.error().str());

    std::vector<float> X(R * N), ref(R * N);
    for (int i = 0; i < R * N; ++i) X[i] = std::sin(i * 0.37f) * 2.5f;
    for (int row = 0; row < R; ++row) {
      double mx = -1e30;
      for (int c = 0; c < N; ++c) mx = std::max(mx, static_cast<double>(X[row * N + c]));
      double sum = 0.0;
      for (int c = 0; c < N; ++c) sum += std::exp(static_cast<double>(X[row * N + c]) - mx);
      for (int c = 0; c < N; ++c) {
        ref[row * N + c] = static_cast<float>(std::exp(static_cast<double>(X[row * N + c]) - mx) / sum);
      }
    }

    auto run_bk = [&](IBackend& bk) {
      auto ck = bk.compile(ir);
      check(ck.has_value(), "online softmax compile");
      std::vector<float> Y(R * N, 0.0f);
      void* args[2] = {X.data(), Y.data()};
      (*ck)->invoke(args, nullptr, nullptr);
      return Y;
    };
    RefInterpBackend ref_bk;
    CpuUjitBackend avx_bk(false);
    CpuUjitBackend sse_bk(true);
    auto y_ref = run_bk(ref_bk), y_avx = run_bk(avx_bk), y_sse = run_bk(sse_bk);
    float err_avx = 0.0f, err_sse = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
      err_avx = std::max(err_avx, std::fabs(y_avx[i] - ref[i]));
      err_sse = std::max(err_sse, std::fabs(y_sse[i] - ref[i]));
      check(std::fabs(y_avx[i] - y_ref[i]) < 1e-6f, "online softmax avx == ref");
    }
    check(err_avx < 2e-6f && err_sse < 2e-6f, "online softmax accuracy");
    std::println("[PASS] Online Softmax via C++23 Expr eDSL [19x53, BN=16] | AVX2 err={:.2e} | SSE2 err={:.2e}",
                 err_avx, err_sse);
  }

  // 2. Causal FlashAttention-2 Forward via C++23 Expr eDSL + Generalized Affine ConstI32Op
  //    Q, K, V, O: [BH=2, T=37, D=32], BM=16, BN=16 (non-divisible T + causal mask + .tir round-trip)
  {
    constexpr int32_t BH = 2, T = 37, D = 32, BM = 16, BN = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    KernelIR ir = ops::make_flash_attn_causal_kernel("flash_attn2_causal", BH, T, D, scale, BM, BN);
    if (auto v = verify_ir(ir); !v) check(false, "flash attn2 verify: " + v.error().str());

    // Verify .tir text round-trip preserves generalized affine ConstI32Op step=[sr, sc]
    std::string txt1 = dump_ir(ir);
    auto parsed = parse_ir(txt1);
    check(parsed.has_value(), parsed ? "" : ("flash attn2 parse failed: " + parsed.error().str()));
    check(dump_ir(*parsed) == txt1, "flash attn2 .tir round-trip bit-exact");

    // Naive double-precision causal attention reference
    const size_t total = static_cast<size_t>(BH) * T * D;
    std::vector<float> Q(total), K(total), V(total), ref(total, 0.0f);
    for (size_t i = 0; i < total; ++i) {
      Q[i] = std::sin(i * 0.13f) * 0.8f;
      K[i] = std::cos(i * 0.17f) * 0.8f;
      V[i] = std::sin(i * 0.23f + 0.5f);
    }
    for (int h = 0; h < BH; ++h) {
      for (int qi = 0; qi < T; ++qi) {
        std::vector<double> sc(qi + 1);
        double mx = -1e30;
        for (int ki = 0; ki <= qi; ++ki) {
          double acc = 0.0;
          for (int d = 0; d < D; ++d) {
            acc += static_cast<double>(Q[(h * T + qi) * D + d]) * K[(h * T + ki) * D + d];
          }
          sc[ki] = acc * scale;
          mx = std::max(mx, sc[ki]);
        }
        double lsum = 0.0;
        for (int ki = 0; ki <= qi; ++ki) { sc[ki] = std::exp(sc[ki] - mx); lsum += sc[ki]; }
        for (int d = 0; d < D; ++d) {
          double out = 0.0;
          for (int ki = 0; ki <= qi; ++ki) out += (sc[ki] / lsum) * V[(h * T + ki) * D + d];
          ref[(h * T + qi) * D + d] = static_cast<float>(out);
        }
      }
    }

    auto run_bk = [&](IBackend& bk) {
      auto ck = bk.compile(*parsed);
      check(ck.has_value(), "flash attn2 compile");
      std::vector<float> O(total, 0.0f);
      void* args[4] = {Q.data(), K.data(), V.data(), O.data()};
      (*ck)->invoke(args, nullptr, nullptr);
      return O;
    };
    RefInterpBackend ref_bk;
    CpuUjitBackend avx_bk(false);
    CpuUjitBackend sse_bk(true);
    auto o_ref = run_bk(ref_bk), o_avx = run_bk(avx_bk), o_sse = run_bk(sse_bk);
    float err_avx = 0.0f, err_sse = 0.0f, err_vs_ref = 0.0f;
    for (size_t i = 0; i < total; ++i) {
      err_avx = std::max(err_avx, std::fabs(o_avx[i] - ref[i]));
      err_sse = std::max(err_sse, std::fabs(o_sse[i] - ref[i]));
      err_vs_ref = std::max(err_vs_ref, std::fabs(o_avx[i] - o_ref[i]));
    }
    check(err_avx < 2e-5f && err_sse < 2e-5f && err_vs_ref < 2e-6f, "flash attn2 accuracy");
    std::println("[PASS] Causal FlashAttention-2 via C++23 Expr eDSL [BH=2,T=37,D=32, BM=BN=16] | "
                 ".tir round-trip OK | AVX2 err={:.2e} | SSE2 err={:.2e} | vs Ref={:.2e}",
                 err_avx, err_sse, err_vs_ref);
  }
}


static void test_transcendental_ops() {
  // 1) All 9 transcendental ElemOps: .tir round-trip + FlowTrace SFU count + Cross-backend oracle
  constexpr int32_t N = 64;
  struct OpSpec {
    const char* name;
    ElemOp op;
    float lo, hi;
    float tol;
    bool rel_tol;
  };
  const OpSpec specs[] = {
      {"rsqrt", ElemOp::Rsqrt,  0.05f, 100.0f, 1e-6f, true},
      {"exp",   ElemOp::Exp,   -10.0f,  10.0f, 1e-5f, true},
      {"exp2",  ElemOp::Exp2,  -12.0f,  12.0f, 1e-5f, true},
      {"log",   ElemOp::Log,    0.01f, 500.0f, 1e-5f, false},
      {"log2",  ElemOp::Log2,   0.01f, 500.0f, 1e-5f, false},
      {"sin",   ElemOp::Sin,   -50.0f,  50.0f, 2e-5f, false},
      {"cos",   ElemOp::Cos,   -50.0f,  50.0f, 2e-5f, false},
      {"tanh",  ElemOp::Tanh,  -15.0f,  15.0f, 2e-6f, false},
      {"erf",   ElemOp::Erf,    -6.0f,   6.0f, 2e-6f, false},
  };

  RefInterpBackend ref_bk;
  CpuUjitBackend avx_bk(false);
  CpuUjitBackend sse_bk(true);

  float worst_err = 0.0f;
  for (const auto& sp : specs) {
    KernelIR ir;
    ir.name = std::string("tr_") + sp.name;
    IRBuilder b(ir);
    uint32_t px = b.add_param("X", Shape{N}, DType::F32, false);
    uint32_t py = b.add_param("Y", Shape{N}, DType::F32, true);
    b.begin_map(Shape{N});
    ValId x = b.emit_load(px);
    ValId y = b.emit_elem(sp.op, x);
    b.emit_store(py, y);
    b.end_map();

    // Verify compact 1-op .tir round-trip & SFU FlowTrace accounting
    std::string txt = dump_ir(ir);
    auto parsed = parse_ir(txt);
    check(parsed.has_value(), std::string("parse transcendental ") + sp.name);
    check(dump_ir(*parsed) == txt, std::string("round-trip transcendental ") + sp.name);
    FlowTrace ft = trace_compute_flow(*parsed);
    check(ft.total_sfu_ops_per_pt == 1, std::string("FlowTrace SFU count for ") + sp.name);

    std::vector<float> X(N);
    for (int i = 0; i < N; ++i) {
      float t = static_cast<float>(i) / static_cast<float>(N - 1);
      X[i] = sp.lo + t * (sp.hi - sp.lo);
    }
    auto run_bk = [&](IBackend& bk) {
      auto ck = bk.compile(*parsed);
      check(ck.has_value(), std::string("compile ") + sp.name);
      std::vector<float> Y(N, 0.0f);
      void* args[2] = {X.data(), Y.data()};
      (*ck)->invoke(args, nullptr, nullptr);
      return Y;
    };
    auto y_ref = run_bk(ref_bk);
    auto y_avx = run_bk(avx_bk);
    auto y_sse = run_bk(sse_bk);
    for (int i = 0; i < N; ++i) {
      float denom = sp.rel_tol ? std::max(1.0f, std::fabs(y_ref[i])) : 1.0f;
      float e_avx = std::fabs(y_avx[i] - y_ref[i]) / denom;
      float e_sse = std::fabs(y_sse[i] - y_ref[i]) / denom;
      worst_err = std::max({worst_err, e_avx, e_sse});
      check(e_avx < sp.tol && e_sse < sp.tol,
            std::format("{} mismatch at i={} (x={}): ref={} avx={} sse={}",
                        sp.name, i, X[i], y_ref[i], y_avx[i], y_sse[i]));
    }
  }

  // 2) SimplifyPass constant folding on transcendental ops
  {
    KernelIR ir;
    ir.name = "const_fold_tr";
    IRBuilder b(ir);
    uint32_t py = b.add_param("Y", Shape{1}, DType::F32, true);
    b.begin_map(Shape{1});
    Expr v = exp(f32(b, 0.0f)) + exp2(f32(b, 3.0f)) + log(f32(b, 1.0f)) + log2(f32(b, 8.0f)) +
             sin(f32(b, 0.0f)) + cos(f32(b, 0.0f)) + tanh(f32(b, 0.0f)) + erf(f32(b, 0.0f)) +
             rsqrt(f32(b, 4.0f));  // 1 + 8 + 0 + 3 + 0 + 1 + 0 + 0 + 0.5 = 13.5
    b.emit_store(py, v.id);
    b.end_map();
    check(PassManager::default_pipeline().run(ir).has_value(), "const_fold_tr pipeline");
    FlowTrace ft = trace_compute_flow(ir);
    check(ft.total_sfu_ops_per_pt == 0, "all constant transcendentals must fold to 0 SFU ops");
    auto ck = avx_bk.compile(ir);
    check(ck.has_value(), "compile const_fold_tr");
    float out = 0.0f;
    void* args[1] = {&out};
    (*ck)->invoke(args, nullptr, nullptr);
    check(std::fabs(out - 13.5f) < 1e-6f, "const_fold_tr result == 13.5");
  }

  std::println("[PASS] Transcendental ElemOps (9 ops: rsqrt/exp/exp2/log/log2/sin/cos/tanh/erf) | "
               ".tir round-trip + SFU FlowTrace + ConstFold + Ref/AVX2/SSE2 max_err={:.2e}",
               worst_err);
}


static void test_simulated_device_runtime() {
  // Verify IBackend/Runtime discrete-device path (is_host_accessible() == false):
  // isolated device allocations, staged H2D/D2H transfers, device launch, and sync.
  struct DeviceStats {
    uint64_t alloc_count = 0;
    uint64_t free_count = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    uint64_t launches = 0;
    uint64_t syncs = 0;
  };

  class SimulatedDeviceBackend final : public IBackend {
   public:
    explicit SimulatedDeviceBackend(DeviceStats* st) : stats_(st) {}
    TargetProfile profile() const override { return inner_.profile(); }
    const HardwareSpec& hardware_spec() const override { return inner_.hardware_spec(); }
    Result<std::unique_ptr<ICompiledKernel>> compile(const KernelIR& ir) override {
      return inner_.compile(ir);
    }
    void* alloc_device(uint64_t bytes, uint64_t alignment = 64) override {
      if (bytes == 0) return nullptr;
      ++stats_->alloc_count;
      return IBackend::alloc_device(bytes, alignment);
    }
    void free_device(void* ptr, uint64_t alignment = 64) noexcept override {
      if (ptr) ++stats_->free_count;
      IBackend::free_device(ptr, alignment);
    }
    Result<void> copy_h2d(void* dst_dev, const void* src_host, uint64_t bytes) override {
      stats_->h2d_bytes += bytes;
      return IBackend::copy_h2d(dst_dev, src_host, bytes);
    }
    Result<void> copy_d2h(void* dst_host, const void* src_dev, uint64_t bytes) const override {
      stats_->d2h_bytes += bytes;
      return IBackend::copy_d2h(dst_host, src_dev, bytes);
    }
    void launch(const ICompiledKernel& kernel, void** device_bufs,
                const float* host_scalars) override {
      ++stats_->launches;
      IBackend::launch(kernel, device_bufs, host_scalars);
    }
    void sync() const override { ++stats_->syncs; }

   private:
    RefInterpBackend inner_;
    DeviceStats* stats_ = nullptr;
  };

  GraphBuilder gb;
  TensorId x = gb.add_input("X", Shape{16, 24}, DType::F32);
  TensorId w = gb.add_state("W", Shape{24, 16}, DType::F32);
  TensorId b = gb.add_state("B", Shape{16}, DType::F32);
  TensorId y = nn::relu(gb, "relu", nn::bias_add(gb, "ba", gb.matmul("mm", x, w), b));
  gb.graph().tensors[y].kind = TensorKind::Output;
  gb.graph().tensors[y].name = "Y";

  auto cg = compile_graph(gb.graph());
  check(cg.has_value(), "compile_graph for SimulatedDeviceBackend");

  std::vector<float> vx(16 * 24), vw(24 * 16), vb(16);
  for (size_t i = 0; i < vx.size(); ++i) vx[i] = std::sin(static_cast<float>(i) * 0.13f);
  for (size_t i = 0; i < vw.size(); ++i) vw[i] = std::cos(static_cast<float>(i) * 0.09f);
  for (size_t i = 0; i < vb.size(); ++i) vb[i] = static_cast<float>(i) * 0.05f - 0.3f;

  // Reference Host runtime
  auto rt_ref = Runtime::create(*cg, std::make_unique<RefInterpBackend>(), 1);
  check(rt_ref.has_value(), "host runtime create");
  check((*rt_ref)->import_state("W", vw.data()).has_value(), "host import W");
  check((*rt_ref)->import_state("B", vb.data()).has_value(), "host import B");
  std::memcpy((*rt_ref)->input_ptr("X", 0), vx.data(), vx.size() * 4);
  (*rt_ref)->run(0, {});
  std::vector<float> y_ref(16 * 16);
  std::memcpy(y_ref.data(), (*rt_ref)->output_ptr("Y", 0), y_ref.size() * 4);

  // Discrete Device runtime
  DeviceStats stats;
  {
    auto rt_dev = Runtime::create(*cg, std::make_unique<SimulatedDeviceBackend>(&stats), 1);
    check(rt_dev.has_value(), "device runtime create");
    check((*rt_dev)->import_state("W", vw.data()).has_value(), "dev import W");
    check((*rt_dev)->import_state("B", vb.data()).has_value(), "dev import B");
    std::memcpy((*rt_dev)->input_ptr("X", 0), vx.data(), vx.size() * 4);
    (*rt_dev)->run(0, {});
    std::vector<float> y_dev(16 * 16), w_exp(24 * 16);
    std::memcpy(y_dev.data(), (*rt_dev)->output_ptr("Y", 0), y_dev.size() * 4);
    check((*rt_dev)->export_state("W", w_exp.data()).has_value(), "dev export W");
    for (size_t i = 0; i < y_ref.size(); ++i) {
      check(y_dev[i] == y_ref[i], "Discrete device output must match Host bit-exact");
    }
    for (size_t i = 0; i < vw.size(); ++i) {
      check(w_exp[i] == vw[i], "Discrete device export_state must match bit-exact");
    }
  }
  check(stats.alloc_count > 0 && stats.alloc_count == stats.free_count,
        "Discrete device allocations must be cleanly freed");
  check(stats.h2d_bytes > 0 && stats.d2h_bytes > 0 && stats.launches > 0 && stats.syncs > 0,
        "Backend-managed program must execute H2D, launch, D2H, and sync");
  std::println("[PASS] Discrete Device Runtime abstraction (H2D={}B, D2H={}B, launches={}, allocs=frees={})",
               stats.h2d_bytes, stats.d2h_bytes, stats.launches, stats.alloc_count);
}

int main() {
  test_cross_backend_gemm_and_nondiv();
  test_bf16_f16_tile_cross_backend();
  test_symbolic_graph_zero_alloc();
  test_expr_online_softmax_and_flash_attn();
  test_transcendental_ops();
  test_simulated_device_runtime();
  return 0;
}
