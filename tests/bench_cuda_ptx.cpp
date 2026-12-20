import std;
import tileir;

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
using LibHandle = HMODULE;
static LibHandle dyn_open(const char* name) { return LoadLibraryA(name); }
static void* dyn_sym(LibHandle h, const char* sym) {
  return reinterpret_cast<void*>(GetProcAddress(h, sym));
}
static void dyn_close(LibHandle h) { if (h) FreeLibrary(h); }
#else
#include <dlfcn.h>
using LibHandle = void*;
static LibHandle dyn_open(const char* name) { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }
static void* dyn_sym(LibHandle h, const char* sym) { return dlsym(h, sym); }
static void dyn_close(LibHandle h) { if (h) dlclose(h); }
#endif

using namespace tileir;

namespace {

struct BenchCudaTimer {
  LibHandle nvcuda = nullptr;
  int (*ctx_sync)() = nullptr;

  bool init() {
#ifdef _WIN32
    nvcuda = dyn_open("nvcuda.dll");
#else
    nvcuda = dyn_open("libcuda.so.1");
#endif
    if (!nvcuda) return false;
    ctx_sync = reinterpret_cast<decltype(ctx_sync)>(dyn_sym(nvcuda, "cuCtxSynchronize"));
    return ctx_sync != nullptr;
  }

  ~BenchCudaTimer() { dyn_close(nvcuda); }

  template <typename Fn>
  float time_ms(Fn&& fn, int warmup = 3, int iters = 15) const {
    for (int i = 0; i < warmup; ++i) fn();
    ctx_sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    ctx_sync();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<float, std::milli>(t1 - t0).count() / static_cast<float>(iters);
  }
};

struct CublasDyn {
  LibHandle lib = nullptr;
  void* handle = nullptr;
  int (*create)(void**) = nullptr;
  int (*destroy)(void*) = nullptr;
  int (*set_math)(void*, int) = nullptr;
  int (*gemm_ex)(void*, int, int, int, int, int,
                 const void*, const void*, int, int,
                 const void*, int, int,
                 const void*, void*, int, int,
                 int, int) = nullptr;

  bool init() {
    const char* candidates[] = {
#ifdef _WIN32
        ".venv\\Lib\\site-packages\\nvidia\\cu13\\bin\\x86_64\\cublas64_13.dll",
        "cublas64_13.dll",
        "cublas64_12.dll",
#else
        "libcublas.so.13",
        "libcublas.so.12",
        "libcublas.so",
#endif
    };
    for (const char* c : candidates) {
#ifdef _WIN32
      auto abs = std::filesystem::absolute(c).make_preferred().string();
      lib = LoadLibraryExA(abs.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
      if (!lib) lib = dyn_open(c);
#else
      lib = dyn_open(c);
#endif
      if (lib) break;
    }
    if (!lib) return false;
    create = reinterpret_cast<decltype(create)>(dyn_sym(lib, "cublasCreate_v2"));
    destroy = reinterpret_cast<decltype(destroy)>(dyn_sym(lib, "cublasDestroy_v2"));
    set_math = reinterpret_cast<decltype(set_math)>(dyn_sym(lib, "cublasSetMathMode"));
    gemm_ex = reinterpret_cast<decltype(gemm_ex)>(dyn_sym(lib, "cublasGemmEx"));
    if (!create || !destroy || !gemm_ex) return false;
    return create(&handle) == 0;
  }

  ~CublasDyn() {
    if (destroy && handle) destroy(handle);
    dyn_close(lib);
  }

  // Row-major C[M,N] = A[M,K] @ B[K,N] via column-major C^T = B^T @ A^T
  int run_gemm_rm(int M, int N, int K, const void* dA, const void* dB, void* dC,
                  DType dt, bool tf32) const {
    const int CUDA_R_32F = 0, CUDA_R_16BF = 14, CUDA_R_16F = 2;
    const int CUBLAS_COMPUTE_32F = 68, CUBLAS_COMPUTE_32F_FAST_TF32 = 77;
    const int dtype_id = (dt == DType::BF16) ? CUDA_R_16BF : (dt == DType::F16 ? CUDA_R_16F : CUDA_R_32F);
    const int compute = (dt == DType::F32 && tf32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    const float alpha = 1.0f, beta = 0.0f;
    if (set_math) set_math(handle, (dt == DType::F32 && tf32) ? 3 : 0);
    return gemm_ex(handle, 0, 0, N, M, K, &alpha, dB, dtype_id, N, dA, dtype_id, K,
                   &beta, dC, dtype_id, N, compute, -1);
  }
};

KernelIR make_gemm_ir(int32_t M, int32_t N, int32_t K, DType dt) {
  KernelIR ir;
  ir.name = std::format("bench_gemm_{}_{}x{}x{}", dtype_name(dt), M, N, K);
  IRBuilder b(ir);
  uint32_t pa = b.add_param("A", Shape{M, K}, DType::F32, false, dt, dt != DType::F32);
  uint32_t pb = b.add_param("B", Shape{K, N}, DType::F32, false, dt, dt != DType::F32);
  uint32_t pc = b.add_param("C", Shape{M, N}, DType::F32, true, dt, dt != DType::F32);
  ops::emit_dot_kernel(b, pa, pb, pc, M, N, K, false, false, false);
  return ir;
}

}  // namespace

int main() {
  GpuBackendOptions opts;
  opts.allow_tf32 = true;
  opts.run_ptxas = true;
  opts.verify_each_pass = false;
  auto be_res = GpuPtxBackend::create(opts);
  if (!be_res) {
    std::println("[SKIP] No CUDA GPU available: {}", be_res.error().message);
    return 0;
  }
  auto& gpu = **be_res;
  const HardwareSpec hw = gpu.hardware_spec();

  BenchCudaTimer timer;
  if (!timer.init()) {
    std::println("FAIL: failed to load cuEvent* symbols");
    return 1;
  }
  CublasDyn cublas;
  const bool has_cublas = cublas.init();

  std::println("=== TileIR CUDA PTX Benchmark | GPU='{}' sm_{} | SMs={} | DRAM={:.1f} GB/s | cuBLAS={} ===",
               hw.name, hw.sm_arch, hw.num_cus, hw.dram_bw_gbps, has_cublas ? "yes" : "no");

  // 1. GEMM Benchmarks (BF16 & F32-TF32)
  struct GemmCase { const char* name; int32_t M, N, K; DType dt; int iters; };
  constexpr GemmCase kGemmCases[] = {
      {"BF16_1024x1024x1024",  1024, 1024, 1024, DType::BF16, 40},
      {"BF16_2048x2048x2048",  2048, 2048, 2048, DType::BF16, 20},
      {"BF16_4096x4096x4096",  4096, 4096, 4096, DType::BF16, 6},
      {"BF16_4096x11008x4096", 4096, 11008, 4096, DType::BF16, 3},
      {"TF32_1024x1024x1024",  1024, 1024, 1024, DType::F32, 40},
      {"TF32_2048x2048x2048",  2048, 2048, 2048, DType::F32, 15},
      {"TF32_4096x4096x4096",  4096, 4096, 4096, DType::F32, 5},
      {"TF32_4096x11008x4096", 4096, 11008, 4096, DType::F32, 2},
  };

  std::println("\n--- GEMM (BF16 & TF32 Tensor Core) ---");
  std::println("{:<22s} {:>9s} {:>9s} {:>9s} {:>9s} {:>7s} {:>22s}",
               "Case", "TileIR ms", "TFLOPS", "cuBLAS ms", "cuB TFL", "Ratio", "ptxas (reg/sp/st/dyn)");
  for (const auto& gc : kGemmCases) {
    KernelIR ir = make_gemm_ir(gc.M, gc.N, gc.K, gc.dt);
    auto me = PassManager::middle_end_pipeline(hw);
    if (!me.run(ir)) { std::println("{:<22s} MIDDLE-END FAIL", gc.name); continue; }
    auto meta = gpu.compile_to_ptx(ir);
    auto k = gpu.compile(ir);
    if (!meta || !k) {
      std::println("{:<22s} COMPILE FAIL: {}", gc.name, !meta ? meta.error().message : k.error().message);
      continue;
    }

    const size_t eb = dtype_bytes(gc.dt);
    const uint64_t bytes_a = static_cast<uint64_t>(gc.M) * gc.K * eb;
    const uint64_t bytes_b = static_cast<uint64_t>(gc.K) * gc.N * eb;
    const uint64_t bytes_c = static_cast<uint64_t>(gc.M) * gc.N * eb;
    void* dA = gpu.alloc_device(bytes_a);
    void* dB = gpu.alloc_device(bytes_b);
    void* dC = gpu.alloc_device(bytes_c);
    void* bufs[3] = {dA, dB, dC};
    gpu.sync();

    const double flops = 2.0 * double(gc.M) * double(gc.N) * double(gc.K);
    const float tir_ms = timer.time_ms([&] { gpu.launch(**k, bufs, nullptr); }, 3, gc.iters);
    const double tir_tf = flops / (tir_ms * 1e9);

    float cb_ms = 0.0f;
    double cb_tf = 0.0;
    if (has_cublas) {
      if (cublas.run_gemm_rm(gc.M, gc.N, gc.K, dA, dB, dC, gc.dt, true) == 0) {
        gpu.sync();
        cb_ms = timer.time_ms([&] { cublas.run_gemm_rm(gc.M, gc.N, gc.K, dA, dB, dC, gc.dt, true); }, 3, gc.iters);
        cb_tf = flops / (cb_ms * 1e9);
      }
    }
    const double ratio = (cb_tf > 0.0) ? (100.0 * tir_tf / cb_tf) : 0.0;
    std::println("{:<22s} {:>9.3f} {:>9.2f} {:>9.3f} {:>9.2f} {:>6.1f}% {:>3}/{}B/st={}/{}B ({}x{}x{} w={} g={})",
                 gc.name, tir_ms, tir_tf, cb_ms, cb_tf, ratio,
                 meta->ptxas.regs, meta->ptxas.spill_stores, meta->num_stages, meta->dynamic_smem_bytes,
                 ir.schedule->block_m, ir.schedule->block_n, ir.schedule->block_k,
                 ir.schedule->num_warps, ir.schedule->group_m);
    gpu.free_device(dA); gpu.free_device(dB); gpu.free_device(dC);
  }

  // 2. Reduction / Normalization Benchmarks
  std::println("\n--- Fused Reductions (Effective Bandwidth vs {:.1f} GB/s Peak) ---", hw.dram_bw_gbps);
  std::println("{:<22s} {:>9s} {:>10s} {:>7s} {:>16s}", "Case", "ms", "GB/s", "%Peak", "ptxas (reg/sp)");
  auto bench_graph_bw = [&](const char* name, auto&& build_fn, double bytes_moved, int iters = 50) {
    GraphBuilder gb;
    build_fn(gb);
    auto cg = compile_graph(gb.graph(), nullptr, hw);
    if (!cg) { std::println("{:<22s} COMPILE FAIL", name); return; }
    auto meta = gpu.compile_to_ptx(cg->launches[0].ir);
    const auto& mp = cg->memory_plan;
    void* d_st = gpu.alloc_device(mp.state_slab_bytes);
    void* d_tmp = gpu.alloc_device(mp.temp_arena_bytes);
    void* d_in = gpu.alloc_device(mp.input_slot_bytes);
    void* d_out = gpu.alloc_device(mp.output_slot_bytes);
    auto resolve = [&](const BufferRef& r) -> void* {
      switch (r.kind) {
        case TensorKind::Input:  return static_cast<uint8_t*>(d_in) + r.offset_bytes;
        case TensorKind::Output: return static_cast<uint8_t*>(d_out) + r.offset_bytes;
        case TensorKind::State:  return static_cast<uint8_t*>(d_st) + r.offset_bytes;
        case TensorKind::Temp:   return static_cast<uint8_t*>(d_tmp) + r.offset_bytes;
      }
      return nullptr;
    };
    struct LaunchRec { std::unique_ptr<ICompiledKernel> k; std::vector<void*> ptrs; };
    std::vector<LaunchRec> recs;
    for (const auto& l : cg->launches) {
      auto ck = gpu.compile(l.ir);
      if (!ck) { std::println("{:<22s} KFAIL", name); return; }
      LaunchRec lr{std::move(*ck), {}};
      for (const auto& a : l.arg_refs) lr.ptrs.push_back(resolve(a));
      recs.push_back(std::move(lr));
    }
    gpu.sync();
    float ms = timer.time_ms([&] {
      for (auto& lr : recs) gpu.launch(*lr.k, lr.ptrs.data(), nullptr);
    }, 5, iters);
    double gbps = bytes_moved / (ms * 1e6);
    std::println("{:<22s} {:>9.4f} {:>10.1f} {:>6.1f}% {:>3}/{}B",
                 name, ms, gbps, 100.0 * gbps / hw.dram_bw_gbps,
                 meta ? meta->ptxas.regs : 0u, meta ? meta->ptxas.spill_stores : 0u);
    gpu.free_device(d_st); gpu.free_device(d_tmp); gpu.free_device(d_in); gpu.free_device(d_out);
  };

  for (auto [R, C] : std::array<std::pair<int32_t, int32_t>, 2>{{{4096, 1024}, {4096, 4096}}}) {
    const double nbytes = double(R) * double(C) * 4.0;
    bench_graph_bw(std::format("RMSNorm_{}x{}", R, C).c_str(), [&](GraphBuilder& gb) {
      TensorId x = gb.add_input("X", Shape{R, C});
      TensorId w = gb.add_state("W", Shape{C});
      TensorId root = resolve_alias_root(gb.graph(), nn::rmsnorm(gb, "rn", x, w, 1e-5f).y);
      gb.graph().tensors[root].kind = TensorKind::Output;
      gb.graph().tensors[root].name = "Y";
    }, 2.0 * nbytes);
    bench_graph_bw(std::format("LayerNorm_{}x{}", R, C).c_str(), [&](GraphBuilder& gb) {
      TensorId x = gb.add_input("X", Shape{R, C});
      TensorId w = gb.add_state("W", Shape{C});
      TensorId b = gb.add_state("B", Shape{C});
      TensorId root = resolve_alias_root(gb.graph(), nn::layernorm(gb, "ln", x, w, b, 1e-5f).y);
      gb.graph().tensors[root].kind = TensorKind::Output;
      gb.graph().tensors[root].name = "Y";
    }, 2.0 * nbytes);
    bench_graph_bw(std::format("Softmax_{}x{}", R, C).c_str(), [&](GraphBuilder& gb) {
      TensorId x = gb.add_input("X", Shape{R, C});
      TensorId root = resolve_alias_root(gb.graph(), nn::softmax(gb, "sm", x, -1));
      gb.graph().tensors[root].kind = TensorKind::Output;
      gb.graph().tensors[root].name = "Y";
    }, 2.0 * nbytes);
  }

  // 3. 2-Layer RoPE Mini-GPT Training Step (TF32)
  std::println("\n--- 2-Layer RoPE Mini-GPT Training Step (TF32) ---");
  {
    constexpr int32_t B = 8, T = 64, D = 128, H = 4, HD = D / H, V = 256, FFN = 256;
    GraphBuilder gb;
    autograd::Tape tape(gb);
    auto u = nn::register_adamw_uniforms(gb);
    TensorId t_tok = gb.add_input("tok", Shape{B, T}, DType::I32);
    TensorId t_tgt = gb.add_input("tgt", Shape{B, T}, DType::I32);
    TensorId t_loss = gb.add_output("loss", Shape{1}, DType::F32);
    std::vector<std::tuple<TensorId, autograd::VarId, std::string>> params;
    auto reg_p = [&](const std::string& nm, Shape sh) {
      TensorId p = gb.add_state(nm, sh);
      auto v = tape.make_var(p, true);
      params.push_back({p, v, nm});
      return v;
    };
    auto tok_emb = reg_p("tok_emb", Shape{V, D});
    auto v_tok = tape.make_var(t_tok, false);
    auto v_tgt = tape.make_var(t_tgt, false);
    auto cos_tbl = nn::rope_sincos_table(gb, "rope", T, HD, 10000.0f);
    auto x = tape.reshape(tape.embedding(tok_emb, v_tok), Shape{B * T, D}, "x0");
    for (int l = 0; l < 2; ++l) {
      std::string pfx = std::format("l{}", l);
      auto rn1_w = reg_p(pfx + "_rn1_w", Shape{D});
      auto h1 = tape.rmsnorm(x, rn1_w, 1e-5f, pfx + "_rn1");
      auto wq = reg_p(pfx + "_wq", Shape{D, D}), wk = reg_p(pfx + "_wk", Shape{D, D});
      auto wv = reg_p(pfx + "_wv", Shape{D, D}), wo = reg_p(pfx + "_wo", Shape{D, D});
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
      x = tape.add(x, ao, pfx + "_res1");
      auto rn2_w = reg_p(pfx + "_rn2_w", Shape{D});
      auto h2 = tape.rmsnorm(x, rn2_w, 1e-5f, pfx + "_rn2");
      auto w1 = reg_p(pfx + "_w1", Shape{D, FFN}), w2 = reg_p(pfx + "_w2", Shape{FFN, D});
      auto ff = tape.matmul(tape.silu(tape.matmul(h2, w1, false, false, pfx + "_ff1"), pfx + "_silu"), w2, false, false, pfx + "_ff2");
      x = tape.add(x, ff, pfx + "_res2");
    }
    auto ln_f_w = reg_p("ln_f_w", Shape{D});
    auto lm_head = reg_p("lm_head", Shape{D, V});
    auto logits = tape.matmul(tape.rmsnorm(x, ln_f_w, 1e-5f, "ln_f"), lm_head, false, false, "logits");
    auto loss = tape.cross_entropy_loss(logits, v_tgt, t_loss, "ce");
    tape.backward(loss);
    for (const auto& [tid, vid, nm] : params) {
      TensorId gid = tape.grad(vid);
      if (gid == kInvalidTensor) continue;
      TensorId m = gb.add_state("m_" + nm, gb.graph().tensors[tid].shape);
      TensorId vv = gb.add_state("v_" + nm, gb.graph().tensors[tid].shape);
      nn::adamw_update(gb, "adamw_" + nm, tid, gid, m, vv, u);
    }
    auto cg = compile_graph(gb.graph(), nullptr, hw);
    auto be_tmp = GpuPtxBackend::create(opts);
    if (cg && be_tmp) {
      auto rt = Runtime::create(*cg, std::move(*be_tmp), 1);
      if (rt) {
        float uni[9] = {1e-3f, 0.9f, 0.1f, 0.999f, 0.001f, 1e-8f, 0.99999f, 10.0f, 31.6228f};
        float ms = timer.time_ms([&] { (*rt)->run(0, uni); }, 2, 10);
        double toks = double(B * T) / (ms * 1e-3);
        std::println("MiniGPT B={} T={} D={} H={} V={} FFN={} | {:.3f} ms/step | {:.0f} tok/s | launches={}",
                     B, T, D, H, V, FFN, ms, toks, cg->launches.size());
      }
    }
  }
  return 0;
}
