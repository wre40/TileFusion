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
    std::println("FAIL: {}", msg);
    std::cout << std::flush;
    std::exit(1);
  }
}

static KernelIR make_gemm_ir(int32_t M, int32_t N, int32_t K, DType storage_dt,
                             bool ta = false, bool tb = false) {
  KernelIR ir;
  ir.name = std::format("gemm_{}_{}x{}x{}_t{}{}", dtype_name(storage_dt), M, N, K,
                        ta ? 1 : 0, tb ? 1 : 0);
  IRBuilder b(ir);
  Shape sa = ta ? Shape{K, M} : Shape{M, K};
  Shape sb = tb ? Shape{N, K} : Shape{K, N};
  uint32_t pa = b.add_param("A", sa, DType::F32, false, storage_dt, storage_dt != DType::F32);
  uint32_t pb = b.add_param("B", sb, DType::F32, false, storage_dt, storage_dt != DType::F32);
  uint32_t pc = b.add_param("C", Shape{M, N}, DType::F32, true, storage_dt, storage_dt != DType::F32);
  ops::emit_dot_kernel(b, pa, pb, pc, M, N, K, ta, tb, false);
  return ir;
}

static void check_ptxas_zero_spill(const std::string& label, const GpuCompileOutput& out,
                                   uint32_t sm_arch, bool allow_spill = false) {
  std::string ptxas = cuda::find_ptxas_path();
  if (ptxas.empty()) return;
  auto st = cuda::run_ptxas_check(out.ptx, sm_arch, ptxas);
  if (!st.ok) {
    std::println("PTX DUMP for {}:\n{}", label, out.ptx);
    check(false, std::format("{} ptxas failed: {}", label, st.raw_log));
  }
  if (!allow_spill) {
    check(st.spill_stores == 0 && st.spill_loads == 0,
          std::format("{} has register spill: {}B st / {}B ld (regs={})",
                      label, st.spill_stores, st.spill_loads, st.regs));
  }
  std::println("  [ptxas] {:<28s} regs={:<3} spill={}/{}B smem={}B dyn={}B",
               label, st.regs, st.spill_stores, st.spill_loads,
               st.smem_static_bytes, out.dynamic_smem_bytes);
}

static void test_phase1_and_phase2() {
  auto probed = GpuPtxBackend::probe_gpu(0);
  HardwareSpec hw = probed ? *probed : HardwareSpec::rtx_4090();
  if (probed) {
    std::println(
        "[PASS] Phase 1 live GPU probe: '{}' sm_{} | SMs={} | clk={:.2f} GHz | "
        "SMEM/block={} B | RF/SM={} B | L2={} B | DRAM={:.1f} GB/s",
        hw.name, hw.sm_arch, hw.num_cus, hw.clock_ghz,
        hw.fast_mem_bytes_per_cu, hw.reg_file_bytes_per_cu,
        hw.l2_bytes, hw.dram_bw_gbps);
  } else {
    std::println("[INFO] Offline mode (no GPU): {}", probed.error().message);
  }

  auto run_gpu_ir = [&](const std::string& label, KernelIR ir, bool expect_async, bool expect_tc,
                        bool expect_ldmatrix = false) {
    auto me = PassManager::middle_end_pipeline(hw);
    check(me.run(ir).has_value(), label + " middle-end");
    auto gir = cuda::lower_kernel_to_gpu_ir(ir, hw);
    check(gir.has_value(), label + " lower_to_gpu_ir: " + (gir ? "" : gir.error().str()));
    cuda::GpuPassOptions opts;
    opts.verify_each = true;
    auto pr = cuda::GpuPassManager::default_pipeline(opts).run(
        *gir, hw, cuda::select_arch_desc(hw.sm_arch));
    check(pr.has_value(), label + " GpuPassManager: " + (pr ? "" : pr.error().str()));
    std::string d = gir->dump();
    if (expect_async) {
      check(d.find("cp.async ") != std::string::npos, label + " cp.async");
      check(d.find("cp.async.commit_group") != std::string::npos, label + " commit_group");
      check(d.find("cp.async.wait_group") != std::string::npos, label + " wait_group");
      check(d.find("swz=(") != std::string::npos, label + " swizzled SMEM");
    }
    if (expect_tc) {
      check(gir->uses_tensor_core, label + " Tensor Core");
      check(d.find("mma.tc(") != std::string::npos, label + " mma.tc");
      if (expect_ldmatrix) check(d.find(".ldmatrix") != std::string::npos, label + " ldmatrix");
    }
    std::println("[PASS] Phase 2 GpuIR: {:<22s} stages={} smem={}B tc={}",
                 label, gir->num_stages, gir->dynamic_smem_bytes, gir->uses_tensor_core ? 1 : 0);
  };

  run_gpu_ir("GEMM_F32_1024", make_gemm_ir(1024, 1024, 1024, DType::F32), true, true, false);
  run_gpu_ir("GEMM_BF16_1024", make_gemm_ir(1024, 1024, 1024, DType::BF16), true, true, true);

  auto check_graph_ir = [&](const std::string& label, auto&& fn) {
    GraphBuilder gb;
    fn(gb);
    auto cg = compile_graph(gb.graph(), nullptr, hw);
    check(cg.has_value(), label + " compile_graph");
    for (size_t i = 0; i < cg->launches.size(); ++i) {
      run_gpu_ir(std::format("{}[{}]", label, i), cg->launches[i].ir, false, false);
    }
  };
  check_graph_ir("RMSNorm_128x512", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{128, 512});
    TensorId w = gb.add_state("W", Shape{512});
    auto r = nn::rmsnorm(gb, "rms", x, w, 1e-5f);
    gb.graph().tensors[r.y].kind = TensorKind::Output;
    gb.graph().tensors[r.y].name = "Y";
  });
  check_graph_ir("LayerNorm_128x512", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{128, 512});
    TensorId w = gb.add_state("W", Shape{512});
    TensorId b = gb.add_state("B", Shape{512});
    auto r = nn::layernorm(gb, "ln", x, w, b, 1e-5f);
    gb.graph().tensors[r.y].kind = TensorKind::Output;
    gb.graph().tensors[r.y].name = "Y";
  });
  check_graph_ir("Softmax_128x512", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{128, 512});
    TensorId y = nn::softmax(gb, "sm", x, -1);
    gb.graph().tensors[y].kind = TensorKind::Output;
    gb.graph().tensors[y].name = "Y";
  });
}

static void test_phase3_offline_ptxas() {
  HardwareSpec hw = HardwareSpec::rtx_4090();
  auto off = GpuPtxBackend::create_offline(hw);

  auto check_k = [&](const std::string& label, KernelIR ir, bool expect_tc = false) {
    auto out = off->compile_to_ptx(ir);
    check(out.has_value(), label + " compile_to_ptx: " + (out ? "" : out.error().str()));
    if (expect_tc) check(out->uses_tensor_core, label + " must use TC");
    check_ptxas_zero_spill(label, *out, hw.sm_arch);
  };

  check_k("GEMM_F32_1024", make_gemm_ir(1024, 1024, 1024, DType::F32), true);
  check_k("GEMM_BF16_1024", make_gemm_ir(1024, 1024, 1024, DType::BF16), true);
  check_k("GEMM_F16_1024", make_gemm_ir(1024, 1024, 1024, DType::F16), true);
  check_k("OnlineSoftmax_128x512", ops::make_online_softmax_kernel("online_sm", 128, 512, 16));

  auto check_g = [&](const std::string& label, auto&& fn) {
    GraphBuilder gb;
    fn(gb);
    auto cg = compile_graph(gb.graph(), nullptr, hw);
    check(cg.has_value(), label + " compile_graph");
    for (size_t i = 0; i < cg->launches.size(); ++i) {
      check_k(std::format("{}[{}]", label, i), cg->launches[i].ir);
    }
  };
  check_g("RMSNorm", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{128, 512});
    TensorId w = gb.add_state("W", Shape{512});
    auto r = nn::rmsnorm(gb, "rms", x, w, 1e-5f);
    gb.graph().tensors[r.y].kind = TensorKind::Output;
    gb.graph().tensors[r.y].name = "Y";
  });
  check_g("LayerNorm", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{128, 512});
    TensorId w = gb.add_state("W", Shape{512});
    TensorId b = gb.add_state("B", Shape{512});
    auto r = nn::layernorm(gb, "ln", x, w, b, 1e-5f);
    gb.graph().tensors[r.y].kind = TensorKind::Output;
    gb.graph().tensors[r.y].name = "Y";
  });
  check_g("Softmax", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{128, 512});
    TensorId y = nn::softmax(gb, "sm", x, -1);
    gb.graph().tensors[y].kind = TensorKind::Output;
    gb.graph().tensors[y].name = "Y";
  });
  check_g("CausalSoftmax", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{2, 4, 64, 64});
    TensorId y = nn::causal_softmax(gb, "csm", x, 0.125f);
    gb.graph().tensors[y].kind = TensorKind::Output;
    gb.graph().tensors[y].name = "Y";
  });
  std::println("[PASS] Phase 3 offline PTX + ptxas zero-spill check passed");
}

static void test_phase3_online_accuracy() {
  auto live_res = GpuPtxBackend::create();
  if (!live_res) {
    std::println("[SKIP] Online GPU tests skipped: {}", live_res.error().message);
    return;
  }
  auto& gpu = **live_res;
  RefInterpBackend ref_be;
  const HardwareSpec hw = gpu.hardware_spec();

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // Helper: execute a single KernelIR on both GPU and RefInterp
  auto run_gemm_check = [&](const std::string& label, int32_t M, int32_t N, int32_t K,
                            DType dt, bool ta, bool tb, float tol) {
    KernelIR ir = make_gemm_ir(M, N, K, dt, ta, tb);
    auto me = PassManager::middle_end_pipeline(hw);
    check(me.run(ir).has_value(), label + " middle-end");

    size_t na = static_cast<size_t>(M) * K, nb = static_cast<size_t>(K) * N;
    size_t nc = static_cast<size_t>(M) * N;
    std::vector<float> af(na), bf(nb), cf_ref(nc, 0.0f), cf_gpu(nc, 0.0f);
    for (float& v : af) v = dist(rng) * 0.5f;
    for (float& v : bf) v = dist(rng) * 0.5f;

    auto k_ref = ref_be.compile(ir);
    check(k_ref.has_value(), label + " ref compile");
    auto k_gpu = gpu.compile(ir);
    check(k_gpu.has_value(), label + " gpu compile: " + (k_gpu ? "" : k_gpu.error().str()));

    float max_err = 0.0f;
    if (dt == DType::F32) {
      void* dA = gpu.alloc_device(na * 4);
      void* dB = gpu.alloc_device(nb * 4);
      void* dC = gpu.alloc_device(nc * 4);
      check(gpu.copy_h2d(dA, af.data(), na * 4).has_value(), "h2d A");
      check(gpu.copy_h2d(dB, bf.data(), nb * 4).has_value(), "h2d B");
      void* gbufs[3] = {dA, dB, dC};
      gpu.launch(**k_gpu, gbufs, nullptr);
      check(gpu.copy_d2h(cf_gpu.data(), dC, nc * 4).has_value(), "d2h C");
      gpu.free_device(dA); gpu.free_device(dB); gpu.free_device(dC);

      void* rbufs[3] = {af.data(), bf.data(), cf_ref.data()};
      (*k_ref)->invoke(rbufs, nullptr, nullptr);
    } else {
      std::vector<uint16_t> ah(na), bh(nb), ch_ref(nc, 0), ch_gpu(nc, 0);
      for (size_t i = 0; i < na; ++i) ah[i] = (dt == DType::BF16) ? f32_to_bf16(af[i]) : f32_to_f16(af[i]);
      for (size_t i = 0; i < nb; ++i) bh[i] = (dt == DType::BF16) ? f32_to_bf16(bf[i]) : f32_to_f16(bf[i]);

      void* dA = gpu.alloc_device(na * 2);
      void* dB = gpu.alloc_device(nb * 2);
      void* dC = gpu.alloc_device(nc * 2);
      check(gpu.copy_h2d(dA, ah.data(), na * 2).has_value(), "h2d A");
      check(gpu.copy_h2d(dB, bh.data(), nb * 2).has_value(), "h2d B");
      void* gbufs[3] = {dA, dB, dC};
      gpu.launch(**k_gpu, gbufs, nullptr);
      check(gpu.copy_d2h(ch_gpu.data(), dC, nc * 2).has_value(), "d2h C");
      gpu.free_device(dA); gpu.free_device(dB); gpu.free_device(dC);

      void* rbufs[3] = {ah.data(), bh.data(), ch_ref.data()};
      (*k_ref)->invoke(rbufs, nullptr, nullptr);
      for (size_t i = 0; i < nc; ++i) {
        cf_ref[i] = (dt == DType::BF16) ? bf16_to_f32(ch_ref[i]) : f16_to_f32(ch_ref[i]);
        cf_gpu[i] = (dt == DType::BF16) ? bf16_to_f32(ch_gpu[i]) : f16_to_f32(ch_gpu[i]);
      }
    }

    size_t worst_idx = 0, bad_cnt = 0;
    for (size_t i = 0; i < nc; ++i) {
      float e = std::fabs(cf_gpu[i] - cf_ref[i]);
      if (e > tol) ++bad_cnt;
      if (e > max_err) { max_err = e; worst_idx = i; }
    }
    check(max_err <= tol,
          std::format("{} max_err={:.2e} > tol={:.2e} bad={}/{} worst=({},{}) ref={:.6f} gpu={:.6f}",
                      label, max_err, tol, bad_cnt, nc, worst_idx / N, worst_idx % N,
                      cf_ref[worst_idx], cf_gpu[worst_idx]));
    std::println("[PASS] GPU GEMM {:<26s} max_err={:.2e}", label, max_err);
  };

  // 1. GEMM F32 (default TF32 Tensor Core; regular + irregular + all 4 transpose combos)
  run_gemm_check("F32_256x256x256_NN_TF32", 256, 256, 256, DType::F32, false, false, 1e-2f);
  for (bool ta : {false, true}) {
    for (bool tb : {false, true}) {
      run_gemm_check(std::format("F32_137x251x99_t{}{}", ta ? 1 : 0, tb ? 1 : 0),
                     137, 251, 99, DType::F32, ta, tb, 1e-2f);
    }
  }
  // 2. GEMM BF16 & F16 Tensor Core (regular + irregular + all 4 transpose combos)
  run_gemm_check("BF16_256x256x256_NN", 256, 256, 256, DType::BF16, false, false, 1e-1f);
  run_gemm_check("F16_256x256x256_NN", 256, 256, 256, DType::F16, false, false, 2e-2f);
  for (bool ta : {false, true}) {
    for (bool tb : {false, true}) {
      run_gemm_check(std::format("BF16_137x251x99_t{}{}", ta ? 1 : 0, tb ? 1 : 0),
                     137, 251, 99, DType::BF16, ta, tb, 1e-1f);
    }
  }

  // 3. All 9 Transcendental ElemOps vs RefInterp
  {
    constexpr int32_t N = 256;
    struct Spec { const char* name; ElemOp op; float lo, hi, tol; };
    const Spec specs[] = {
        {"rsqrt", ElemOp::Rsqrt, 0.1f, 50.0f, 1e-5f},
        {"exp",   ElemOp::Exp,  -8.0f,  8.0f, 1e-3f},
        {"exp2",  ElemOp::Exp2, -8.0f,  8.0f, 1e-3f},
        {"log",   ElemOp::Log,   0.05f, 100.0f, 1e-5f},
        {"log2",  ElemOp::Log2,  0.05f, 100.0f, 1e-5f},
        {"sin",   ElemOp::Sin,  -10.0f, 10.0f, 1e-4f},
        {"cos",   ElemOp::Cos,  -10.0f, 10.0f, 1e-4f},
        {"tanh",  ElemOp::Tanh, -10.0f, 10.0f, 1e-4f},
        {"erf",   ElemOp::Erf,   -5.0f,  5.0f, 1e-5f},
    };
    float worst = 0.0f;
    for (const auto& sp : specs) {

      KernelIR ir;
      ir.name = std::string("gpu_tr_") + sp.name;
      IRBuilder b(ir);
      uint32_t px = b.add_param("X", Shape{N}, DType::F32, false);
      uint32_t py = b.add_param("Y", Shape{N}, DType::F32, true);
      b.begin_map(Shape{N});
      b.emit_store(py, b.emit_elem(sp.op, b.emit_load(px)));
      b.end_map();
      std::vector<float> X(N), yr(N), yg(N);
      for (int i = 0; i < N; ++i) X[i] = sp.lo + (sp.hi - sp.lo) * (i / float(N - 1));
      auto kr = ref_be.compile(ir);
      auto kg = gpu.compile(ir);
      check(kg.has_value(), std::string("compile ") + sp.name + ": " + (kg ? "" : kg.error().str()));
      void* rb[2] = {X.data(), yr.data()};
      (*kr)->invoke(rb, nullptr, nullptr);
      void* dX = gpu.alloc_device(N * 4);
      void* dY = gpu.alloc_device(N * 4);
      check(gpu.copy_h2d(dX, X.data(), N * 4).has_value(), "h2d");
      void* gb[2] = {dX, dY};
      gpu.launch(**kg, gb, nullptr);
      check(gpu.copy_d2h(yg.data(), dY, N * 4).has_value(), "d2h");
      gpu.free_device(dX); gpu.free_device(dY);
      for (int i = 0; i < N; ++i) {
        float denom = std::max(1.0f, std::fabs(yr[i]));
        float e = std::fabs(yg[i] - yr[i]) / denom;
        worst = std::max(worst, e);
        check(e <= sp.tol, std::format("tr {} mismatch at {}: ref={} gpu={}", sp.name, i, yr[i], yg[i]));
      }
    }
    std::println("[PASS] GPU 9 Transcendental ElemOps max_rel_err={:.2e}", worst);
    std::cout << std::flush;
  }

  // 4. OnlineSoftmax, RMSNorm, LayerNorm, Softmax, CausalSoftmax graphs via Runtime
  auto run_graph_check = [&](const std::string& label, auto&& build_fn,
                             const std::vector<std::pair<std::string, Shape>>& states,
                             const std::string& in_name, Shape in_sh,
                             const std::string& out_name, Shape out_sh, float tol) {

    GraphBuilder gb;
    build_fn(gb);
    auto cg = compile_graph(gb.graph(), nullptr, hw);
    check(cg.has_value(), label + " compile_graph");

    std::vector<float> vx(shape_numel(in_sh));
    for (float& v : vx) v = dist(rng) * 1.5f;

    auto rt_ref = Runtime::create(*cg, std::make_unique<RefInterpBackend>(), 1);
    auto gpu_be = GpuPtxBackend::create();
    check(gpu_be.has_value(), "gpu create");
    auto rt_gpu = Runtime::create(*cg, std::move(*gpu_be), 1);
    check(rt_gpu.has_value(), label + " GPU Runtime::create: " + (rt_gpu ? "" : rt_gpu.error().str()));

    for (const auto& [sn, ssh] : states) {
      std::vector<float> sv(shape_numel(ssh));
      for (float& v : sv) v = dist(rng) * 0.5f + 0.8f;
      check((*rt_ref)->import_state(sn, sv.data()).has_value(), "ref import " + sn);
      check((*rt_gpu)->import_state(sn, sv.data()).has_value(), "gpu import " + sn);
    }
    std::memcpy((*rt_ref)->input_ptr(in_name, 0), vx.data(), vx.size() * 4);
    std::memcpy((*rt_gpu)->input_ptr(in_name, 0), vx.data(), vx.size() * 4);

    (*rt_ref)->run(0, {});
    (*rt_gpu)->run(0, {});

    const float* o_ref = (*rt_ref)->output_ptr(out_name, 0);
    const float* o_gpu = (*rt_gpu)->output_ptr(out_name, 0);
    check(o_ref != nullptr && o_gpu != nullptr, label + " output_ptr null");
    float max_err = 0.0f;
    const size_t nout = shape_numel(out_sh);
    for (size_t i = 0; i < nout; ++i) {
      max_err = std::max(max_err, std::fabs(o_gpu[i] - o_ref[i]));
    }
    check(max_err <= tol, std::format("{} max_err={:.3e} > tol={:.3e}", label, max_err, tol));
    std::println("[PASS] GPU Graph {:<22s} max_err={:.2e}", label, max_err);
    std::cout << std::flush;
  };

  run_graph_check("RMSNorm_32x197", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{32, 197});
    TensorId w = gb.add_state("W", Shape{197});
    auto r = nn::rmsnorm(gb, "rms", x, w, 1e-5f);
    TensorId root = resolve_alias_root(gb.graph(), r.y);
    gb.graph().tensors[root].kind = TensorKind::Output;
    gb.graph().tensors[root].name = "Y";
  }, {{"W", Shape{197}}}, "X", Shape{32, 197}, "Y", Shape{32, 197}, 1e-5f);

  run_graph_check("LayerNorm_32x197", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{32, 197});
    TensorId w = gb.add_state("W", Shape{197});
    TensorId b = gb.add_state("B", Shape{197});
    auto r = nn::layernorm(gb, "ln", x, w, b, 1e-5f);
    TensorId root = resolve_alias_root(gb.graph(), r.y);
    gb.graph().tensors[root].kind = TensorKind::Output;
    gb.graph().tensors[root].name = "Y";
  }, {{"W", Shape{197}}, {"B", Shape{197}}}, "X", Shape{32, 197}, "Y", Shape{32, 197}, 1e-5f);

  run_graph_check("Softmax_32x197", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{32, 197});
    TensorId y = nn::softmax(gb, "sm", x, -1);
    TensorId root = resolve_alias_root(gb.graph(), y);
    gb.graph().tensors[root].kind = TensorKind::Output;
    gb.graph().tensors[root].name = "Y";
  }, {}, "X", Shape{32, 197}, "Y", Shape{32, 197}, 1e-5f);

  run_graph_check("CausalSoftmax_2x4x37", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{2, 4, 37, 37});
    TensorId y = nn::causal_softmax(gb, "csm", x, 0.25f);
    TensorId root = resolve_alias_root(gb.graph(), y);
    gb.graph().tensors[root].kind = TensorKind::Output;
    gb.graph().tensors[root].name = "Y";
  }, {}, "X", Shape{2, 4, 37, 37}, "Y", Shape{2, 4, 37, 37}, 1e-5f);

  run_graph_check("ReduceAxis0_32x32", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{32, 32});
    TensorId y = gb.reduce("r0", ReduceOp::Sum, x, 0);
    gb.graph().tensors[y].kind = TensorKind::Output;
    gb.graph().tensors[y].name = "Y";
  }, {}, "X", Shape{32, 32}, "Y", Shape{32}, 1e-4f);

  run_graph_check("RoPE_2x16x4x8", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{2, 16, 4, 8});
    auto tbl = nn::rope_sincos_table(gb, "rope", 16, 8, 10000.0f);
    TensorId y = nn::rope(gb, "rp", x, tbl.cos, tbl.sin, -1, -1, false);
    gb.graph().tensors[y].kind = TensorKind::Output;
    gb.graph().tensors[y].name = "Y";
  }, {}, "X", Shape{2, 16, 4, 8}, "Y", Shape{2, 16, 4, 8}, 1e-4f);

  run_graph_check("BMM_8x16x8_x_8x8x16", [](GraphBuilder& gb) {
    TensorId a = gb.add_input("X", Shape{8, 16, 8});
    TensorId w = gb.add_state("W", Shape{8, 8, 16});
    TensorId y = gb.matmul("bmm", a, w, false, false);
    gb.graph().tensors[y].kind = TensorKind::Output;
    gb.graph().tensors[y].name = "Y";
  }, {{"W", Shape{8, 8, 16}}}, "X", Shape{8, 16, 8}, "Y", Shape{8, 16, 16}, 1e-4f);

  run_graph_check("BMM_NT_8x16x8", [](GraphBuilder& gb) {
    TensorId a = gb.add_input("X", Shape{8, 16, 8});
    TensorId w = gb.add_state("W", Shape{8, 16, 8});
    TensorId y = gb.matmul("bmm_nt", a, w, false, true);
    gb.graph().tensors[y].kind = TensorKind::Output;
    gb.graph().tensors[y].name = "Y";
  }, {{"W", Shape{8, 16, 8}}}, "X", Shape{8, 16, 8}, "Y", Shape{8, 16, 16}, 1e-4f);

  run_graph_check("MM_SiLU_32x32x64", [](GraphBuilder& gb) {
    TensorId a = gb.add_input("X", Shape{32, 32});
    TensorId w = gb.add_state("W", Shape{32, 64});
    TensorId y = nn::silu(gb, "silu", gb.matmul("mm", a, w));
    gb.graph().tensors[y].kind = TensorKind::Output;
    gb.graph().tensors[y].name = "Y";
  }, {{"W", Shape{32, 64}}}, "X", Shape{32, 32}, "Y", Shape{32, 64}, 1e-2f);

  run_graph_check("RMSNorm_32x32_small", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{32, 32});
    TensorId w = gb.add_state("W", Shape{32});
    auto r = nn::rmsnorm(gb, "rms", x, w, 1e-5f);
    TensorId root = resolve_alias_root(gb.graph(), r.y);
    gb.graph().tensors[root].kind = TensorKind::Output;
    gb.graph().tensors[root].name = "Y";
  }, {{"W", Shape{32}}}, "X", Shape{32, 32}, "Y", Shape{32, 32}, 1e-5f);

  run_graph_check("ReduceAll_32", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{32});
    TensorId y = gb.reduce("rall", ReduceOp::Sum, x, -1);
    gb.graph().tensors[y].kind = TensorKind::Output;
    gb.graph().tensors[y].name = "Y";
  }, {}, "X", Shape{32}, "Y", Shape{1}, 1e-4f);

  run_graph_check("Transpose4D_2x16x4x8", [](GraphBuilder& gb) {
    TensorId x = gb.add_input("X", Shape{2, 16, 4, 8});
    TensorId y = gb.transpose("tr4", x, {0, 2, 1, 3});
    gb.graph().tensors[y].kind = TensorKind::Output;
    gb.graph().tensors[y].name = "Y";
  }, {}, "X", Shape{2, 16, 4, 8}, "Y", Shape{2, 4, 16, 8}, 1e-6f);

  {
    GraphBuilder gb;
    TensorId l = gb.add_input("logits", Shape{32, 64});
    TensorId t = gb.add_input("tgt", Shape{32}, DType::I32);
    TensorId lo = gb.add_output("loss", Shape{1});
    nn::cross_entropy_loss(gb, "ce", l, t, lo);
    auto cg = compile_graph(gb.graph(), nullptr, hw);
    check(cg.has_value(), "ce compile");
    auto rr = Runtime::create(*cg, std::make_unique<RefInterpBackend>(), 1);
    auto gb_be = GpuPtxBackend::create();
    auto rg = Runtime::create(*cg, std::move(*gb_be), 1);
    float* lr = (*rr)->input_ptr("logits", 0);
    float* lg = (*rg)->input_ptr("logits", 0);
    int32_t* tr = static_cast<int32_t*>((*rr)->input_data("tgt", 0));
    int32_t* tg = static_cast<int32_t*>((*rg)->input_data("tgt", 0));
    for (int i = 0; i < 32 * 64; ++i) lr[i] = lg[i] = dist(rng);
    for (int i = 0; i < 32; ++i) tr[i] = tg[i] = i % 64;
    (*rr)->run(0, {});
    (*rg)->run(0, {});
    float vr = *(*rr)->output_ptr("loss", 0), vg = *(*rg)->output_ptr("loss", 0);
    float e = std::fabs(vg - vr);
    std::println("[{}] GPU Graph CrossEntropy_32x64     ref={:.6f} gpu={:.6f} err={:.2e}",
                 e < 1e-4f ? "PASS" : "FAIL", vr, vg, e);
    std::cout << std::flush;
    check(e < 1e-4f, "CrossEntropy mismatch");
  }

  // 5. Full 2-Layer Mini-GPT Training Step on GPU (fwd + bwd + AdamW, step_allocs == 0, loss converges!)
  {
    constexpr int32_t B = 2, T = 16, D = 32, H = 4, HD = D / H, V = 64, FFN = 64;
    GraphBuilder gb;
    autograd::Tape tape(gb);
    auto u = nn::register_adamw_uniforms(gb);

    TensorId t_tok = gb.add_input("tok", Shape{B, T}, DType::I32);
    TensorId t_tgt = gb.add_input("tgt", Shape{B, T}, DType::I32);
    TensorId t_loss = gb.add_output("loss", Shape{1}, DType::F32);

    struct ParamRec { TensorId tid; autograd::VarId vid; std::string name; };
    std::vector<ParamRec> params;
    auto reg_param = [&](const std::string& nm, Shape sh) -> autograd::VarId {
      TensorId p = gb.add_state(nm, sh);
      auto v = tape.make_var(p, true);
      params.push_back({p, v, nm});
      return v;
    };
    auto tok_emb = reg_param("tok_emb", Shape{V, D});
    auto v_tok = tape.make_var(t_tok, false);
    auto v_tgt = tape.make_var(t_tgt, false);
    auto cos_tbl = nn::rope_sincos_table(gb, "rope", T, HD, 10000.0f);
    auto x = tape.embedding(tok_emb, v_tok, "emb");
    auto x_flat = tape.reshape(x, Shape{B * T, D}, "x0");

    for (int l = 0; l < 2; ++l) {
      std::string pfx = std::format("l{}", l);
      auto rn1_w = reg_param(pfx + "_rn1_w", Shape{D});
      auto h1 = tape.rmsnorm(x_flat, rn1_w, 1e-5f, pfx + "_rn1");
      auto wq = reg_param(pfx + "_wq", Shape{D, D});
      auto wk = reg_param(pfx + "_wk", Shape{D, D});
      auto wv = reg_param(pfx + "_wv", Shape{D, D});
      auto wo = reg_param(pfx + "_wo", Shape{D, D});
      auto q = tape.reshape(tape.matmul(h1, wq, false, false, pfx + "_q"), Shape{B, T, H, HD}, pfx + "_q4");
      auto k = tape.reshape(tape.matmul(h1, wk, false, false, pfx + "_k"), Shape{B, T, H, HD}, pfx + "_k4");
      auto v = tape.reshape(tape.matmul(h1, wv, false, false, pfx + "_v"), Shape{B, T, H, HD}, pfx + "_v4");
      auto qr = tape.rope(q, cos_tbl.cos, cos_tbl.sin, -1, -1, pfx + "_qr");
      auto kr = tape.rope(k, cos_tbl.cos, cos_tbl.sin, -1, -1, pfx + "_kr");
      auto qt = tape.transpose(qr, {0, 2, 1, 3}, pfx + "_qt");
      auto kt = tape.transpose(kr, {0, 2, 1, 3}, pfx + "_kt");
      auto vt = tape.transpose(v, {0, 2, 1, 3}, pfx + "_vt");
      auto sc = tape.matmul(qt, kt, false, true, pfx + "_sc");
      auto pr = tape.causal_softmax(sc, 1.0f / std::sqrt(float(HD)), pfx + "_pr");
      auto av = tape.matmul(pr, vt, false, false, pfx + "_av");
      auto at = tape.transpose(av, {0, 2, 1, 3}, pfx + "_at");
      auto ao = tape.matmul(tape.reshape(at, Shape{B * T, D}, pfx + "_af"), wo, false, false, pfx + "_ao");
      x_flat = tape.add(x_flat, ao, pfx + "_res1");

      auto rn2_w = reg_param(pfx + "_rn2_w", Shape{D});
      auto h2 = tape.rmsnorm(x_flat, rn2_w, 1e-5f, pfx + "_rn2");
      auto w1 = reg_param(pfx + "_w1", Shape{D, FFN});
      auto w2 = reg_param(pfx + "_w2", Shape{FFN, D});
      auto ff = tape.matmul(tape.silu(tape.matmul(h2, w1, false, false, pfx + "_ff1"), pfx + "_silu"),
                            w2, false, false, pfx + "_ff2");
      x_flat = tape.add(x_flat, ff, pfx + "_res2");
    }
    auto ln_f_w = reg_param("ln_f_w", Shape{D});
    auto lm_head = reg_param("lm_head", Shape{D, V});
    auto h_f = tape.rmsnorm(x_flat, ln_f_w, 1e-5f, "ln_f");
    auto logits = tape.matmul(h_f, lm_head, false, false, "logits");
    auto loss_v = tape.cross_entropy_loss(logits, v_tgt, t_loss, "ce");
    tape.backward(loss_v);

    for (const auto& pr : params) {
      TensorId gid = tape.grad(pr.vid);
      if (gid == kInvalidTensor) continue;
      TensorId m = gb.add_state("m_" + pr.name, gb.graph().tensors[pr.tid].shape);
      TensorId vv = gb.add_state("v_" + pr.name, gb.graph().tensors[pr.tid].shape);
      nn::adamw_update(gb, "adamw_" + pr.name, pr.tid, gid, m, vv, u);
    }

    auto cg = compile_graph(gb.graph(), nullptr, hw);
    check(cg.has_value(), "Mini-GPT compile_graph: " + (cg ? "" : cg.error().str()));
    auto gpu_be = GpuPtxBackend::create();
    check(gpu_be.has_value(), "Mini-GPT gpu create");
    auto rt_res = Runtime::create(*cg, std::move(*gpu_be), 1);
    check(rt_res.has_value(), "Mini-GPT GPU Runtime::create: " + (rt_res ? "" : rt_res.error().str()));
    auto& rt = **rt_res;

    for (const auto& pr : params) {
      Shape sh = gb.graph().tensors[pr.tid].shape;
      std::vector<float> init(shape_numel(sh));
      const bool is_norm = (pr.name.find("rn") != std::string::npos || pr.name.find("ln_f") != std::string::npos);
      for (float& val : init) val = is_norm ? 1.0f : dist(rng) * 0.15f;
      check(rt.import_state(pr.name, init.data()).has_value(), "import " + pr.name);
    }
    int32_t* p_tok = static_cast<int32_t*>(rt.input_data("tok", 0));
    int32_t* p_tgt = static_cast<int32_t*>(rt.input_data("tgt", 0));
    for (int i = 0; i < B * T; ++i) {
      p_tok[i] = i % V;
      p_tgt[i] = (i + 1) % V;
    }

    // Verify step-0 GPU forward loss matches RefInterp golden oracle before training
    {
      auto rt_ref_res = Runtime::create(*cg, std::make_unique<RefInterpBackend>(), 1);
      check(rt_ref_res.has_value(), "Mini-GPT RefInterp Runtime::create");
      auto& rt_ref = **rt_ref_res;
      for (const auto& pr : params) {
        std::vector<float> buf(shape_numel(gb.graph().tensors[pr.tid].shape));
        check(rt.export_state(pr.name, buf.data()).has_value(), "export " + pr.name);
        check(rt_ref.import_state(pr.name, buf.data()).has_value(), "ref import " + pr.name);
      }
      std::memcpy(rt_ref.input_data("tok", 0), p_tok, B * T * sizeof(int32_t));
      std::memcpy(rt_ref.input_data("tgt", 0), p_tgt, B * T * sizeof(int32_t));
      float uni0[9] = {0.01f, 0.9f, 0.1f, 0.999f, 0.001f, 1e-8f, 1.0f - 0.01f * 0.01f, 10.0f, 31.6228f};
      rt_ref.run(0, uni0);
      rt.run(0, uni0);
      std::println("  [gpt] step-1 ref_loss={:.6f} gpu_loss={:.6f}",
                   *rt_ref.output_ptr("loss", 0), *rt.output_ptr("loss", 0));
      check(std::fabs(*rt.output_ptr("loss", 0) - *rt_ref.output_ptr("loss", 0)) < 1e-2f,
            "Mini-GPT step-1 loss mismatch vs RefInterp");
    }

    float losses[20]{};
    size_t step_allocs = 0;
    for (int step = 1; step <= 20; ++step) {
      const float lr = 0.01f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.01f;
      const float bc1 = 1.0f / (1.0f - std::pow(b1, float(step)));
      const float bc2 = 1.0f / std::sqrt(1.0f - std::pow(b2, float(step)));
      float uni[9] = {lr, b1, 1.0f - b1, b2, 1.0f - b2, eps, 1.0f - lr * wd, bc1, bc2};
      g_alloc_count.store(0);
      g_track_allocs.store(true);
      rt.run(0, uni);
      g_track_allocs.store(false);
      if (step >= 2) step_allocs = std::max(step_allocs, g_alloc_count.load());
      losses[step - 1] = *rt.output_ptr("loss", 0);
    }
    std::println("  [gpt] losses: {:.4f} -> {:.4f} -> {:.4f} (step_allocs={})",
                 losses[0], losses[9], losses[19], step_allocs);
    std::cout << std::flush;
    check(step_allocs == 0, std::format("Mini-GPT GPU step_allocs={} != 0", step_allocs));
    check(std::isfinite(losses[0]) && std::isfinite(losses[19]), "Mini-GPT losses finite");
    check(losses[19] < losses[0] * 0.5f,
          std::format("Mini-GPT loss did not converge: {:.4f} -> {:.4f}", losses[0], losses[19]));
    std::println("[PASS] GPU 2-Layer RoPE Mini-GPT (fwd+bwd+AdamW, 20 steps) | loss {:.4f} -> {:.4f} | step_allocs={}",
                 losses[0], losses[19], step_allocs);
  }
}

int main() {
  test_phase1_and_phase2();
  test_phase3_offline_ptxas();
  test_phase3_online_accuracy();
  return 0;
}
