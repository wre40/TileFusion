import std;
import tileir;

using namespace tileir;

namespace {

struct FuzzStats {
  uint32_t total = 0;
  uint32_t passed = 0;
  uint32_t skipped = 0;
  std::vector<std::string> failures;

  void pass() { ++total; ++passed; }
  void skip() { ++skipped; }
  void fail(const std::string& tag, const std::string& msg) {
    ++total;
    failures.push_back(std::format("[{}] {}", tag, msg));
    std::println("  [FUZZ FAIL] [{}] {}", tag, msg);
    std::cout << std::flush;
  }
};

constexpr int32_t kOddDims[] = {
    1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 49,
    63, 64, 65, 95, 96, 99, 127, 128, 129, 137, 192, 197, 251, 256, 313, 384
};

int32_t pick_dim(std::mt19937& rng, int32_t max_val = 256) {
  std::vector<int32_t> cands;
  for (int32_t d : kOddDims) if (d <= max_val) cands.push_back(d);
  std::uniform_int_distribution<size_t> sel(0, cands.size() - 1);
  if ((rng() % 10) < 7) return cands[sel(rng)];
  std::uniform_int_distribution<int32_t> uni(1, max_val);
  return uni(rng);
}

int32_t pick_col_dim(std::mt19937& rng) {
  constexpr int32_t kCols[] = {1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                               97, 127, 128, 129, 197, 255, 256, 511, 512, 513, 1024, 1537, 2048};
  std::uniform_int_distribution<size_t> sel(0, std::size(kCols) - 1);
  return kCols[sel(rng)];
}

KernelIR make_gemm_ir(int32_t M, int32_t N, int32_t K, DType dt, bool ta, bool tb) {
  KernelIR ir;
  ir.name = std::format("fuzz_gemm_{}_{}x{}x{}_t{}{}", dtype_name(dt), M, N, K,
                        ta ? 1 : 0, tb ? 1 : 0);
  IRBuilder b(ir);
  Shape sa = ta ? Shape{K, M} : Shape{M, K};
  Shape sb = tb ? Shape{N, K} : Shape{K, N};
  uint32_t pa = b.add_param("A", sa, DType::F32, false, dt, dt != DType::F32);
  uint32_t pb = b.add_param("B", sb, DType::F32, false, dt, dt != DType::F32);
  uint32_t pc = b.add_param("C", Shape{M, N}, DType::F32, true, dt, dt != DType::F32);
  ops::emit_dot_kernel(b, pa, pb, pc, M, N, K, ta, tb, false);
  return ir;
}

float max_abs_diff(const std::vector<float>& ref, const std::vector<float>& got,
                   size_t& worst_idx, float& ref_at, float& got_at) {
  float me = 0.0f;
  worst_idx = 0; ref_at = 0; got_at = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) {
      worst_idx = i; ref_at = ref[i]; got_at = got[i];
      return std::numeric_limits<float>::infinity();
    }
    float e = std::fabs(got[i] - ref[i]);
    if (e > me) { me = e; worst_idx = i; ref_at = ref[i]; got_at = got[i]; }
  }
  return me;
}

float gemm_tol(DType dt, bool allow_tf32, int32_t K, const std::vector<float>& ref) {
  float max_abs = 1.0f;
  for (float v : ref) max_abs = std::max(max_abs, std::fabs(v));
  if (dt == DType::F32 && !allow_tf32) return std::max(1e-4f, max_abs * 1e-4f);
  if (dt == DType::F32 && allow_tf32)  return std::max(5e-3f, max_abs * 3e-3f + 5e-4f * std::sqrt(float(K)));
  if (dt == DType::BF16)               return std::max(2e-2f, max_abs * 2.5e-2f);
  return std::max(1e-2f, max_abs * 8e-3f);
}

void fuzz_gemm(GpuPtxBackend& gpu_tf32, GpuPtxBackend& gpu_ieee, RefInterpBackend& ref_be,
               const HardwareSpec& hw, std::mt19937& rng, uint32_t count, FuzzStats& st) {
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  constexpr uint32_t kStages[] = {1u, 2u, 3u, 4u};
  constexpr uint32_t kWarps[] = {1u, 2u, 4u, 8u};
  constexpr uint32_t kGroups[] = {1u, 2u, 4u, 8u};
  for (uint32_t i = 0; i < count; ++i) {
    int32_t M = pick_dim(rng, 384);
    int32_t N = pick_dim(rng, 384);
    int32_t K = pick_dim(rng, 384);
    bool ta = (rng() & 1u) != 0;
    bool tb = (rng() & 1u) != 0;
    int dt_pick = static_cast<int>(rng() % 4);
    DType dt = (dt_pick == 0 || dt_pick == 1) ? DType::F32 : (dt_pick == 2 ? DType::BF16 : DType::F16);
    bool use_tf32 = (dt_pick == 0);
    uint32_t req_stages = kStages[rng() % 4];
    uint32_t req_warps = kWarps[rng() % 4];
    uint32_t req_group = kGroups[rng() % 4];
    std::string tag = std::format("GEMM#{}:{}_{}x{}x{}_t{}{}_tf32={}_st={}_w={}_gm={}",
                                  i, dtype_name(dt), M, N, K, ta ? 1 : 0, tb ? 1 : 0,
                                  use_tf32 ? 1 : 0, req_stages, req_warps, req_group);

    KernelIR ir = make_gemm_ir(M, N, K, dt, ta, tb);
    auto me = PassManager::middle_end_pipeline(hw);
    if (auto r = me.run(ir); !r) { st.fail(tag, "middle-end: " + r.error().str()); continue; }
    if (ir.schedule.has_value()) {
      ir.schedule->num_stages = req_stages;
      ir.schedule->num_warps = req_warps;
      ir.schedule->group_m = req_group;
    }

    auto& gbe = use_tf32 ? gpu_tf32 : gpu_ieee;
    auto k_ref = ref_be.compile(ir);
    auto k_gpu = gbe.compile(ir);
    if (!k_ref || !k_gpu) {
      st.fail(tag, "compile failed: " + (!k_ref ? k_ref.error().str() : k_gpu.error().str()));
      continue;
    }

    size_t na = static_cast<size_t>(M) * K, nb = static_cast<size_t>(K) * N, nc = static_cast<size_t>(M) * N;
    std::vector<float> af(na), bf(nb), cr(nc, 0.0f), cg(nc, 0.0f);
    for (float& v : af) v = dist(rng);
    for (float& v : bf) v = dist(rng);

    if (dt == DType::F32) {
      void* dA = gbe.alloc_device(na * 4);
      void* dB = gbe.alloc_device(nb * 4);
      void* dC = gbe.alloc_device(nc * 4);
      (void)gbe.copy_h2d(dA, af.data(), na * 4);
      (void)gbe.copy_h2d(dB, bf.data(), nb * 4);
      void* gbufs[3] = {dA, dB, dC};
      gbe.launch(**k_gpu, gbufs, nullptr);
      (void)gbe.copy_d2h(cg.data(), dC, nc * 4);
      gbe.free_device(dA); gbe.free_device(dB); gbe.free_device(dC);
      void* rbufs[3] = {af.data(), bf.data(), cr.data()};
      (*k_ref)->invoke(rbufs, nullptr, nullptr);
    } else {
      std::vector<uint16_t> ah(na), bh(nb), ch_r(nc, 0), ch_g(nc, 0);
      for (size_t k = 0; k < na; ++k) ah[k] = (dt == DType::BF16) ? f32_to_bf16(af[k]) : f32_to_f16(af[k]);
      for (size_t k = 0; k < nb; ++k) bh[k] = (dt == DType::BF16) ? f32_to_bf16(bf[k]) : f32_to_f16(bf[k]);
      void* dA = gbe.alloc_device(na * 2);
      void* dB = gbe.alloc_device(nb * 2);
      void* dC = gbe.alloc_device(nc * 2);
      (void)gbe.copy_h2d(dA, ah.data(), na * 2);
      (void)gbe.copy_h2d(dB, bh.data(), nb * 2);
      void* gbufs[3] = {dA, dB, dC};
      gbe.launch(**k_gpu, gbufs, nullptr);
      (void)gbe.copy_d2h(ch_g.data(), dC, nc * 2);
      gbe.free_device(dA); gbe.free_device(dB); gbe.free_device(dC);
      void* rbufs[3] = {ah.data(), bh.data(), ch_r.data()};
      (*k_ref)->invoke(rbufs, nullptr, nullptr);
      for (size_t k = 0; k < nc; ++k) {
        cr[k] = (dt == DType::BF16) ? bf16_to_f32(ch_r[k]) : f16_to_f32(ch_r[k]);
        cg[k] = (dt == DType::BF16) ? bf16_to_f32(ch_g[k]) : f16_to_f32(ch_g[k]);
      }
    }

    size_t wi = 0; float ra = 0, ga = 0;
    float me_val = max_abs_diff(cr, cg, wi, ra, ga);
    float tol = gemm_tol(dt, use_tf32, K, cr);
    if (me_val > tol) {
      st.fail(tag, std::format("max_err={:.3e} > tol={:.3e} at idx={} ({},{}) ref={:.6f} gpu={:.6f}",
                               me_val, tol, wi, wi / N, wi % N, ra, ga));
    } else {
      st.pass();
    }
  }
}

void run_fuzz_graph(const std::string& tag, GpuPtxBackend& gbe, const HardwareSpec& hw,
                    std::mt19937& rng, auto&& build_fn,
                    const std::vector<std::pair<std::string, Shape>>& inputs,
                    const std::vector<std::pair<std::string, Shape>>& states,
                    const std::string& out_name, const Shape& out_shape,
                    float tol, FuzzStats& st) {
  const char* phase = "build";
  try {
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
    GraphBuilder gb;
    build_fn(gb);
    phase = "compile_graph";
    auto cg = compile_graph(gb.graph(), nullptr, hw);
    if (!cg) { st.fail(tag, "compile_graph: " + cg.error().str()); return; }

    phase = "ref_create";
    auto rr = Runtime::create(*cg, std::make_unique<RefInterpBackend>(), 1);
    if (!rr) { st.fail(tag, "RefInterp Runtime::create: " + rr.error().str()); return; }

    phase = "gpu_create";
    auto gbe_tmp = GpuPtxBackend::create(gbe.options());
    if (!gbe_tmp) { st.fail(tag, "GpuPtxBackend::create: " + gbe_tmp.error().str()); return; }
    auto rg = Runtime::create(*cg, std::move(*gbe_tmp), 1);
    if (!rg) { st.fail(tag, "GPU Runtime::create: " + rg.error().str()); return; }

    phase = "inputs";
    for (const auto& [sn, sh] : states) {
      std::vector<float> buf(shape_numel(sh));
      for (float& v : buf) v = dist(rng);
      (void)(*rr)->import_state(sn, buf.data());
      (void)(*rg)->import_state(sn, buf.data());
    }
    for (const auto& [in, sh] : inputs) {
      size_t n = shape_numel(sh);
      float* pr = (*rr)->input_ptr(in, 0);
      float* pg = (*rg)->input_ptr(in, 0);
      if (!pr || !pg) { st.fail(tag, "null input ptr for " + in); return; }
      for (size_t k = 0; k < n; ++k) pr[k] = pg[k] = dist(rng);
    }
    phase = "run";
    (*rr)->run(0, {});
    (*rg)->run(0, {});
    const float* or_p = (*rr)->output_ptr(out_name, 0);
    const float* og_p = (*rg)->output_ptr(out_name, 0);
    if (!or_p || !og_p) { st.fail(tag, "null output ptr for " + out_name); return; }

    phase = "compare";
    size_t nout = shape_numel(out_shape);
    std::vector<float> vr(or_p, or_p + nout), vg(og_p, og_p + nout);
    size_t wi = 0; float ra = 0, ga = 0;
    float me_val = max_abs_diff(vr, vg, wi, ra, ga);
    float max_abs = 1.0f;
    for (float v : vr) max_abs = std::max(max_abs, std::fabs(v));
    float eff_tol = std::max(tol, max_abs * (tol >= 1e-3f ? 1e-2f : 1e-4f));
    if (me_val > eff_tol) {
      std::string extra;
      if (st.failures.size() < 4 && !cg->launches.empty()) {
        extra += "\n    KernelIR:\n" + dump_ir(cg->launches[0].ir);
      }
      st.fail(tag, std::format("max_err={:.3e} > tol={:.3e} at idx={} ref={:.6f} gpu={:.6f}{}",
                               me_val, eff_tol, wi, ra, ga, extra));
    } else {
      st.pass();
    }
  } catch (const std::exception& e) {
    st.fail(tag, std::format("EXCEPTION at phase={}: {}", phase, e.what()));
  }
}

void fuzz_epilogues_and_bmm(GpuPtxBackend& gpu_tf32, const HardwareSpec& hw,
                            std::mt19937& rng, uint32_t count, FuzzStats& st) {
  for (uint32_t i = 0; i < count; ++i) {
    int kind = static_cast<int>(rng() % 7);
    if (kind < 5) {
      int32_t M = pick_dim(rng, 192);
      int32_t N = pick_dim(rng, 192);
      int32_t K = pick_dim(rng, 192);
      bool ta = (rng() & 1u) != 0, tb = (rng() & 1u) != 0;
      std::string tag = std::format("EPILOGUE#{}:k={} {}x{}x{} t{}{}", i, kind, M, N, K, ta ? 1 : 0, tb ? 1 : 0);
      Shape sa = ta ? Shape{K, M} : Shape{M, K};
      Shape sb = tb ? Shape{N, K} : Shape{K, N};
      if (kind == 0) {
        run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
          TensorId x = gb.add_input("X", sa);
          TensorId w = gb.add_state("W", sb);
          TensorId r = gb.add_state("R", Shape{M, N});
          TensorId y = gb.elem("add", ElemOp::Add, {gb.matmul("mm", x, w, ta, tb), r});
          TensorId root = resolve_alias_root(gb.graph(), y);
          gb.graph().tensors[root].kind = TensorKind::Output;
          gb.graph().tensors[root].name = "Y";
        }, {{"X", sa}}, {{"W", sb}, {"R", Shape{M, N}}}, "Y", Shape{M, N}, 2e-2f, st);
      } else if (kind == 1) {
        run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
          TensorId x = gb.add_input("X", sa);
          TensorId w = gb.add_state("W", sb);
          TensorId b = gb.add_state("B", Shape{1, N});
          TensorId y = gb.elem("addb", ElemOp::Add, {gb.matmul("mm", x, w, ta, tb), b});
          TensorId root = resolve_alias_root(gb.graph(), y);
          gb.graph().tensors[root].kind = TensorKind::Output;
          gb.graph().tensors[root].name = "Y";
        }, {{"X", sa}}, {{"W", sb}, {"B", Shape{1, N}}}, "Y", Shape{M, N}, 2e-2f, st);
      } else if (kind == 2) {
        run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
          TensorId x = gb.add_input("X", sa);
          TensorId w = gb.add_state("W", sb);
          TensorId r = gb.add_state("R", Shape{M, N});
          TensorId y = nn::silu(gb, "silu", gb.elem("add", ElemOp::Add, {gb.matmul("mm", x, w, ta, tb), r}));
          TensorId root = resolve_alias_root(gb.graph(), y);
          gb.graph().tensors[root].kind = TensorKind::Output;
          gb.graph().tensors[root].name = "Y";
        }, {{"X", sa}}, {{"W", sb}, {"R", Shape{M, N}}}, "Y", Shape{M, N}, 2e-2f, st);
      } else if (kind == 3) {
        // dot + residual + bias + tanh
        run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
          TensorId x = gb.add_input("X", sa);
          TensorId w = gb.add_state("W", sb);
          TensorId r = gb.add_state("R", Shape{M, N});
          TensorId b = gb.add_state("B", Shape{1, N});
          TensorId ad1 = gb.elem("add1", ElemOp::Add, {gb.matmul("mm", x, w, ta, tb), r});
          TensorId ad2 = gb.elem("add2", ElemOp::Add, {ad1, b});
          TensorId y = gb.elem("th", ElemOp::Tanh, {ad2});
          TensorId root = resolve_alias_root(gb.graph(), y);
          gb.graph().tensors[root].kind = TensorKind::Output;
          gb.graph().tensors[root].name = "Y";
        }, {{"X", sa}}, {{"W", sb}, {"R", Shape{M, N}}, {"B", Shape{1, N}}}, "Y", Shape{M, N}, 2e-2f, st);
      } else {
        // silu(dot + bias[1, N])
        run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
          TensorId x = gb.add_input("X", sa);
          TensorId w = gb.add_state("W", sb);
          TensorId b = gb.add_state("B", Shape{1, N});
          TensorId y = nn::silu(gb, "silu", gb.elem("addb", ElemOp::Add, {gb.matmul("mm", x, w, ta, tb), b}));
          TensorId root = resolve_alias_root(gb.graph(), y);
          gb.graph().tensors[root].kind = TensorKind::Output;
          gb.graph().tensors[root].name = "Y";
        }, {{"X", sa}}, {{"W", sb}, {"B", Shape{1, N}}}, "Y", Shape{M, N}, 2e-2f, st);
      }
    } else if (kind == 5) {
      // 3D Batched Matmul
      constexpr int32_t kB[] = {1, 2, 3, 5, 8};
      int32_t B = kB[rng() % 5];
      int32_t M = pick_dim(rng, 64);
      int32_t N = pick_dim(rng, 64);
      int32_t K = pick_dim(rng, 64);
      bool ta = (rng() & 1u) != 0, tb = (rng() & 1u) != 0;
      Shape sa = ta ? Shape{B, K, M} : Shape{B, M, K};
      Shape sb = tb ? Shape{B, N, K} : Shape{B, K, N};
      std::string tag = std::format("BMM#{}:{}x{}x{}x{} t{}{}", i, B, M, N, K, ta ? 1 : 0, tb ? 1 : 0);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId x = gb.add_input("X", sa);
        TensorId w = gb.add_state("W", sb);
        TensorId y = gb.matmul("bmm", x, w, ta, tb);
        TensorId root = resolve_alias_root(gb.graph(), y);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", sa}}, {{"W", sb}}, "Y", Shape{B, M, N}, 2e-2f, st);
    } else {
      // Chained MLP: silu(X @ W1 + B1) @ W2 + R
      int32_t M = pick_dim(rng, 64);
      int32_t K = pick_dim(rng, 64);
      int32_t H = pick_dim(rng, 96);
      int32_t N = pick_dim(rng, 64);
      std::string tag = std::format("MLP#{}:{}x{}x{}x{}", i, M, K, H, N);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId x = gb.add_input("X", Shape{M, K});
        TensorId w1 = gb.add_state("W1", Shape{K, H});
        TensorId b1 = gb.add_state("B1", Shape{1, H});
        TensorId w2 = gb.add_state("W2", Shape{H, N});
        TensorId r = gb.add_state("R", Shape{M, N});
        TensorId h = nn::silu(gb, "s", gb.elem("ab", ElemOp::Add, {gb.matmul("m1", x, w1), b1}));
        TensorId y = gb.elem("ar", ElemOp::Add, {gb.matmul("m2", h, w2), r});
        TensorId root = resolve_alias_root(gb.graph(), y);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", Shape{M, K}}}, {{"W1", Shape{K, H}}, {"B1", Shape{1, H}}, {"W2", Shape{H, N}}, {"R", Shape{M, N}}},
         "Y", Shape{M, N}, 4e-2f, st);
    }
  }
}

void fuzz_reductions(GpuPtxBackend& gpu_tf32, const HardwareSpec& hw,
                     std::mt19937& rng, uint32_t count, FuzzStats& st) {
  for (uint32_t i = 0; i < count; ++i) {
    int kind = static_cast<int>(rng() % 7);
    int32_t R = pick_dim(rng, 64);
    int32_t C = pick_col_dim(rng);
    if (kind == 0) {
      std::string tag = std::format("RMSNorm#{}:{}x{}", i, R, C);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId x = gb.add_input("X", Shape{R, C});
        TensorId w = gb.add_state("W", Shape{C});
        auto r = nn::rmsnorm(gb, "rn", x, w, 1e-5f);
        TensorId root = resolve_alias_root(gb.graph(), r.y);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", Shape{R, C}}}, {{"W", Shape{C}}}, "Y", Shape{R, C}, 2e-4f, st);
    } else if (kind == 1) {
      std::string tag = std::format("LayerNorm#{}:{}x{}", i, R, C);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId x = gb.add_input("X", Shape{R, C});
        TensorId w = gb.add_state("W", Shape{C});
        TensorId b = gb.add_state("B", Shape{C});
        auto r = nn::layernorm(gb, "ln", x, w, b, 1e-5f);
        TensorId root = resolve_alias_root(gb.graph(), r.y);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", Shape{R, C}}}, {{"W", Shape{C}}, {"B", Shape{C}}}, "Y", Shape{R, C}, 2e-4f, st);
    } else if (kind == 2) {
      std::string tag = std::format("Softmax#{}:{}x{}", i, R, C);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId x = gb.add_input("X", Shape{R, C});
        TensorId y = nn::softmax(gb, "sm", x, -1);
        TensorId root = resolve_alias_root(gb.graph(), y);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", Shape{R, C}}}, {}, "Y", Shape{R, C}, 1e-4f, st);
    } else if (kind == 3) {
      int32_t B = static_cast<int32_t>(1 + (rng() % 3));
      int32_t H = static_cast<int32_t>(1 + (rng() % 4));
      int32_t T = pick_dim(rng, 48);
      std::string tag = std::format("CausalSM#{}:{}x{}x{}x{}", i, B, H, T, T);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId x = gb.add_input("X", Shape{B, H, T, T});
        TensorId y = nn::causal_softmax(gb, "csm", x, 0.25f);
        TensorId root = resolve_alias_root(gb.graph(), y);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", Shape{B, H, T, T}}}, {}, "Y", Shape{B, H, T, T}, 1e-4f, st);
    } else if (kind == 4) {
      int32_t rr = pick_dim(rng, 64), cc = pick_dim(rng, 64);
      std::string tag = std::format("RedAxis0#{}:{}x{}", i, rr, cc);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId x = gb.add_input("X", Shape{rr, cc});
        TensorId y = gb.reduce("r0", ReduceOp::Sum, x, 0);
        TensorId root = resolve_alias_root(gb.graph(), y);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", Shape{rr, cc}}}, {}, "Y", Shape{cc}, 2e-4f, st);
    } else if (kind == 5) {
      int32_t n = pick_col_dim(rng);
      std::string tag = std::format("RedAll#{}:{}", i, n);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId x = gb.add_input("X", Shape{n});
        TensorId y = gb.reduce("ra", ReduceOp::Sum, x, -1);
        TensorId root = resolve_alias_root(gb.graph(), y);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", Shape{n}}}, {}, "Y", Shape{1}, 5e-4f, st);
    } else {
      // CrossEntropy with odd batch & vocab
      int32_t B = pick_dim(rng, 48), V = pick_col_dim(rng);
      V = std::min(V, 513);
      std::string tag = std::format("CE#{}:{}x{}", i, B, V);
      GraphBuilder gb;
      TensorId l = gb.add_input("logits", Shape{B, V});
      TensorId t = gb.add_input("tgt", Shape{B}, DType::I32);
      TensorId lo = gb.add_output("loss", Shape{1});
      nn::cross_entropy_loss(gb, "ce", l, t, lo);
      auto cg = compile_graph(gb.graph(), nullptr, hw);
      if (!cg) { st.fail(tag, "compile_graph: " + cg.error().str()); continue; }
      auto rr = Runtime::create(*cg, std::make_unique<RefInterpBackend>(), 1);
      auto gbe_tmp = GpuPtxBackend::create(gpu_tf32.options());
      if (!rr || !gbe_tmp) { st.fail(tag, "create failed"); continue; }
      auto rg = Runtime::create(*cg, std::move(*gbe_tmp), 1);
      if (!rg) { st.fail(tag, "gpu runtime create: " + rg.error().str()); continue; }
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      float* lr = (*rr)->input_ptr("logits", 0);
      float* lg = (*rg)->input_ptr("logits", 0);
      int32_t* tr = static_cast<int32_t*>((*rr)->input_data("tgt", 0));
      int32_t* tg = static_cast<int32_t*>((*rg)->input_data("tgt", 0));
      for (int32_t k = 0; k < B * V; ++k) lr[k] = lg[k] = dist(rng);
      for (int32_t k = 0; k < B; ++k) tr[k] = tg[k] = static_cast<int32_t>(rng() % static_cast<uint32_t>(V));
      (*rr)->run(0, {});
      (*rg)->run(0, {});
      float vr = *(*rr)->output_ptr("loss", 0), vg = *(*rg)->output_ptr("loss", 0);
      if (!std::isfinite(vg) || std::fabs(vg - vr) > 2e-4f) {
        st.fail(tag, std::format("ref={:.6f} gpu={:.6f} err={:.3e}", vr, vg, std::fabs(vg - vr)));
      } else {
        st.pass();
      }
    }
  }
}

void fuzz_elem_and_transpose(GpuPtxBackend& gpu_tf32, const HardwareSpec& hw,
                             std::mt19937& rng, uint32_t count, FuzzStats& st) {
  for (uint32_t i = 0; i < count; ++i) {
    int kind = static_cast<int>(rng() % 3);
    if (kind == 0) {
      int32_t d0 = 1 + static_cast<int32_t>(rng() % 4);
      int32_t d1 = 1 + static_cast<int32_t>(rng() % 9);
      int32_t d2 = 1 + static_cast<int32_t>(rng() % 7);
      int32_t d3 = 1 + static_cast<int32_t>(rng() % 11);
      Strides perm{0, 1, 2, 3};
      std::shuffle(perm.begin(), perm.end(), rng);
      Shape in_sh = {d0, d1, d2, d3};
      Shape out_sh = {in_sh[perm[0]], in_sh[perm[1]], in_sh[perm[2]], in_sh[perm[3]]};
      std::string tag = std::format("Tr4D#{}:[{}x{}x{}x{}]->({}{}{}{})",
                                    i, d0, d1, d2, d3, perm[0], perm[1], perm[2], perm[3]);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId x = gb.add_input("X", in_sh);
        TensorId y = gb.transpose("tr", x, perm);
        TensorId root = resolve_alias_root(gb.graph(), y);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", in_sh}}, {}, "Y", out_sh, 1e-6f, st);
    } else if (kind == 1) {
      int32_t R = pick_dim(rng, 64), C = pick_dim(rng, 128);
      int depth = 2 + static_cast<int>(rng() % 5);
      std::string tag = std::format("ElemChain#{}:{}x{}_d={}", i, R, C, depth);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId a = gb.add_input("X", Shape{R, C});
        TensorId b = gb.add_state("W", Shape{R, C});
        TensorId cur = a;
        for (int d = 0; d < depth; ++d) {
          switch (rng() % 7) {
            case 0: cur = gb.elem(std::format("e{}", d), ElemOp::Add, {cur, b}); break;
            case 1: cur = gb.elem(std::format("e{}", d), ElemOp::Mul, {cur, b}); break;
            case 2: cur = gb.elem(std::format("e{}", d), ElemOp::Tanh, {cur}); break;
            case 3: cur = gb.elem(std::format("e{}", d), ElemOp::Sin, {cur}); break;
            case 4: cur = gb.elem(std::format("e{}", d), ElemOp::Cos, {cur}); break;
            case 5: cur = gb.elem(std::format("e{}", d), ElemOp::Max, {cur, b}); break;
            default: cur = gb.elem(std::format("e{}", d), ElemOp::Sub, {cur, b}); break;
          }
        }
        TensorId root = resolve_alias_root(gb.graph(), cur);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", Shape{R, C}}}, {{"W", Shape{R, C}}}, "Y", Shape{R, C}, 5e-5f, st);
    } else {
      int32_t B = 1 + static_cast<int32_t>(rng() % 4);
      int32_t R = pick_dim(rng, 48), C = pick_dim(rng, 64);
      std::string tag = std::format("Bcast3D#{}:{}x{}x{}", i, B, R, C);
      run_fuzz_graph(tag, gpu_tf32, hw, rng, [&](GraphBuilder& gb) {
        TensorId x = gb.add_input("X", Shape{B, R, C});
        TensorId b = gb.add_state("B", Shape{1, 1, C});
        TensorId y = nn::silu(gb, "s", gb.elem("add", ElemOp::Add, {x, b}));
        TensorId root = resolve_alias_root(gb.graph(), y);
        gb.graph().tensors[root].kind = TensorKind::Output;
        gb.graph().tensors[root].name = "Y";
      }, {{"X", Shape{B, R, C}}}, {{"B", Shape{1, 1, C}}}, "Y", Shape{B, R, C}, 5e-5f, st);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  uint32_t seed = 20261219u;
  uint32_t scale = 2u;  // default: ~520 randomized GPU vs RefInterp tests
  if (argc >= 2) seed = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10));
  if (argc >= 3) scale = std::max(1u, static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10)));

  GpuBackendOptions tf32_opts;
  tf32_opts.allow_tf32 = true;
  tf32_opts.verify_each_pass = true;
  auto g_tf32 = GpuPtxBackend::create(tf32_opts);
  if (!g_tf32) {
    std::println("[SKIP] test_cuda_fuzz skipped (no GPU): {}", g_tf32.error().message);
    return 0;
  }
  GpuBackendOptions ieee_opts;
  ieee_opts.allow_tf32 = false;
  ieee_opts.verify_each_pass = true;
  auto g_ieee = GpuPtxBackend::create(ieee_opts);
  if (!g_ieee) {
    std::println("FAIL: failed to create IEEE GPU backend: {}", g_ieee.error().message);
    return 1;
  }

  RefInterpBackend ref_be;
  const HardwareSpec hw = (*g_tf32)->hardware_spec();
  std::mt19937 rng(seed);
  FuzzStats st;

  std::println("=== TileIR CUDA PTX Fuzz Suite | seed={} scale={} GPU='{}' sm_{} ===",
               seed, scale, hw.name, hw.sm_arch);
  std::cout << std::flush;

  fuzz_gemm(**g_tf32, **g_ieee, ref_be, hw, rng, 100u * scale, st);
  fuzz_epilogues_and_bmm(**g_tf32, hw, rng, 60u * scale, st);
  fuzz_reductions(**g_tf32, hw, rng, 50u * scale, st);
  fuzz_elem_and_transpose(**g_tf32, hw, rng, 50u * scale, st);

  std::println("=== Fuzz Summary: {}/{} PASSED, {} FAILED, {} SKIPPED ===",
               st.passed, st.total, st.failures.size(), st.skipped);
  if (!st.failures.empty()) {
    std::println("--- Failure List ({}) ---", st.failures.size());
    for (size_t i = 0; i < std::min<size_t>(st.failures.size(), 25); ++i) {
      std::println("  {}", st.failures[i]);
    }
    return 1;
  }
  return 0;
}
