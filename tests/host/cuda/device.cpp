#include "backends/cuda/cuda_driver.hpp"
#include "backends/cuda/ttir_builder.hpp"
#include <stdlib.h>  // _putenv_s or setenv

using namespace tilefusion;
using namespace tilefusion::host::detail;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void check_gemm_cache(Accelerator& gpu) {
  constexpr std::size_t n = 1024, count = n * n, bytes = count * sizeof(std::uint16_t);
  const auto plan = lower_builtin(Op::gemm, {n, n, n}, gpu.profile());
  const auto start = cuda::cache_stats();
  auto cold = gpu.compile(plan, DType::f16);
  auto memory = gpu.compile(plan, DType::f16);
  auto another = make_cuda();  // Fresh in-memory cache, same PTX directory.
  auto disk = another->compile(plan, DType::f16);
  const auto end = cuda::cache_stats();
  check(end.compiled == start.compiled + 1 && end.memory == start.memory + 1 &&
        end.disk == start.disk + 1, "1024^3 f16 GEMM PTX cache counters");

  auto a = gpu.allocate(bytes), b = gpu.allocate(bytes), c = gpu.allocate(bytes);
  auto ha = gpu.pinned(bytes), hb = gpu.pinned(bytes), hc = gpu.pinned(bytes);
  auto* x = static_cast<std::uint16_t*>(ha.get());
  auto* y = static_cast<std::uint16_t*>(hb.get());
  auto* z = static_cast<std::uint16_t*>(hc.get());
  // A is constant per row, B per column. Products and sums are exact in binary16.
  for (std::size_t i = 0; i < count; ++i) {
    x[i] = (i / n) % 3 ? 0x3c00 : 0xbc00;  // +1 or -1
    y[i] = (i % n) % 5 ? 0x3c00 : 0xbc00;
  }
  auto stream = gpu.stream();
  auto s = stream.get();
  gpu.copy(Accelerator::Copy::upload, a.get(), x, bytes, s);
  gpu.copy(Accelerator::Copy::upload, b.get(), y, bytes, s);
  void* args[] = {a.get(), b.get(), c.get()};
  for (const auto* launch : {&cold, &memory, &disk}) {
    // Poison C before each run so a stale result cannot mask an omitted launch.
    gpu.copy(Accelerator::Copy::device, c.get(), a.get(), bytes, s);
    (*launch)(args, s);
    gpu.copy(Accelerator::Copy::download, z, c.get(), bytes, s);
    gpu.synchronize(s);
    for (std::size_t i = 0; i < count; ++i) {
      const auto expected = x[i] == y[i] ? 0x6400 : 0xe400;  // +1024 or -1024
      check(z[i] == expected, "1024^3 f16 GEMM result mismatch");
    }
  }
  std::cout << "1024^3 f16 GEMM PTX: compile=1 memory=1 disk=1; 3 x 1048576 exact outputs\n";
}

void rejects(auto operation, std::string_view reason) {
  try {
    operation();
  } catch (const std::exception& e) {
    if (std::string_view(e.what()).contains(reason)) return;
    throw;
  }
  throw std::runtime_error(std::format("expected rejection: {}", reason));
}

// No driver required. The same probe materializes both synthetic and real profiles.
void check_profiles() {
  using namespace cuda;
  check(select_ordinal(std::nullopt, 2) == 0 && select_ordinal(parse_ordinal("1"), 2) == 1,
        "CUDA visible ordinal selection");
  for (auto bad : {"", "-0", "-1", "+1", " 1", "1 ", "1x", "0x1", "2147483648", "99999999999999999"})
    rejects([&] { parse_ordinal(bad); }, "TILEFUSION_CUDA_DEVICE");
  rejects([] { select_ordinal(2, 2); }, "visible");
  rejects([] { select_ordinal(0, 0); }, "visible");

  std::map<int, int> attributes{
      {CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 40},
      {CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, 1536},
      {CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, 16},
      {CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 1024},
      {CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, 512},
      {CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, 65535},
      {CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, 32768},
      {CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, 16384},
      {CU_DEVICE_ATTRIBUTE_WARP_SIZE, 32},
      {CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, 65536},
      {CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, 65536},
      {CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO, 64},
      {CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, 100 * 1024},
      {CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, 32 * 1024},
      {CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, 96 * 1024},
      {CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, 4 * 1024 * 1024},
      {CU_DEVICE_ATTRIBUTE_CLOCK_RATE, 1500000},
      {CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, 5000000},
      {CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, 256}};
  auto profile = [&](int sm, int driver, std::string_view name = {}, bool tf32 = true) {
    attributes[CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR] = sm / 10;
    attributes[CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR] = sm % 10;
    return probe(1, driver, {}, [&](int key) { return attributes.at(key); }, name, tf32);
  };
  const auto small = profile(86, 11080, "NVIDIA GeForce RTX 3080");
  const auto& hw = small.spec;
  check(hw.cuda && hw.cuda->ordinal == 1 && hw.cuda->compute_capability == 86 &&
        hw.cuda->driver_version == 11080 && hw.cuda->ptx_version == 78 && hw.cuda->tf32 && !hw.level1,
        "Ampere target");
  check(hw.max_blocks_per_unit == 16 && hw.max_warps_per_unit == 48 && hw.max_warps_per_block == 16 &&
        hw.num_units == 40 && hw.mem_bw_bytes_s == 320e9 && hw.clock_hz == 1.5e9 &&
        hw.reg_per_block_bytes == 65536ull * 4 && hw.warp_schedulers_per_unit == 4 &&
        hw.max_pipeline_stages == 3 &&
        small.max_grid == std::array<unsigned, 3>{65535, 32768, 16384} &&
        small.arch && small.arch->family == ArchFamily::ampere && small.arch->has_cp_async &&
        !small.arch->has_tma && hw.dot_flops.f32 == hw.peak_vec_flops_s * 1.0 &&
        hw.dot_flops.f16 == hw.peak_vec_flops_s * 2.0 && hw.peak_dot_flops_s == hw.dot_flops.f16,
        "per-SM, per-block and GeForce Ampere arch-table constraints");
  const auto a40 = profile(86, 12000, "NVIDIA A40");
  check(a40.spec.dot_flops.f32 == a40.spec.peak_vec_flops_s * 2.0 &&
        a40.spec.dot_flops.f16 == a40.spec.peak_vec_flops_s * 4.0,
        "Ampere workstation full-rate FP32-accumulate ratios");
  const auto a100 = profile(80, 12000, "NVIDIA A100");
  check(a100.arch && a100.arch->fp32_lanes_per_sm == 64 && a100.spec.cuda->tf32 &&
        a100.spec.dot_flops.f32 == a100.spec.peak_vec_flops_s * 8.0 &&
        a100.spec.dot_flops.f16 == a100.spec.peak_vec_flops_s * 16.0,
        "Ampere sm_80 arch-table ratios");
  const auto a100_ieee = profile(80, 12000, "NVIDIA A100", false);
  check(!a100_ieee.spec.cuda->tf32 && a100_ieee.spec.dot_flops.f32 == a100_ieee.spec.peak_vec_flops_s,
        "TF32 disable fallback to IEEE f32 rate");
  const auto t4 = profile(75, 12000, "Tesla T4");
  check(!t4.spec.cuda->tf32 && t4.spec.max_pipeline_stages == 1 &&
        t4.spec.dot_flops.f32 == t4.spec.peak_vec_flops_s &&
        t4.spec.dot_flops.f16 == t4.spec.peak_vec_flops_s * 8.0,
        "Turing sm_75 capabilities");
  const auto h100 = profile(90, 12040, "NVIDIA H100");
  check(h100.arch && h100.arch->family == ArchFamily::hopper && h100.arch->has_tma &&
        h100.spec.max_pipeline_stages == 4 &&
        h100.spec.dot_flops.f32 == h100.spec.peak_vec_flops_s * 8.0 &&
        h100.spec.dot_flops.f16 == h100.spec.peak_vec_flops_s * 16.0 &&
        h100.spec.dot_flops.fp8 == h100.spec.peak_vec_flops_s * 32.0,
        "Hopper sm_90 arch-table capabilities");
  const auto b200 = profile(100, 12080, "NVIDIA B200");
  check(b200.spec.dot_flops.f32 == b200.spec.peak_vec_flops_s * 16.0 &&
        b200.spec.dot_flops.f16 == b200.spec.peak_vec_flops_s * 32.0 &&
        b200.spec.dot_flops.fp8 == b200.spec.peak_vec_flops_s * 64.0,
        "Blackwell DC sm_100 arch-table capabilities");
  check(small.block_threads(16) == 512 && !small.needs_optin(1024, 31 * 1024) &&
        small.needs_optin(1024, 32 * 1024), "CUDA dynamic shared memory opt-in");
  rejects([&] { small.block_threads(17); }, "warps");
  rejects([&] { small.needs_optin(1024, 96 * 1024); }, "shared memory");
  rejects([&] { profile(70, 12080); }, "unsupported TTN");
  rejects([&] { profile(99, 13000); }, "unsupported TTN");
  rejects([&] { profile(120, 12060); }, "requires PTX");
  check(profile(89, 12060).spec.cuda->ptx_version == 85, "CUDA 12.6 driver PTX");
  check(profile(90, 13010).spec.cuda->ptx_version == 90, "TTN PTX ceiling");

  attributes[CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT] = 128;
  attributes[CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X] = 1024;
  attributes[CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR] = 2048;
  attributes[CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR] = 32;
  const auto large = profile(120, 12080, "NVIDIA RTX PRO 6000 Blackwell");
  check(large.spec.num_units == 128 && large.spec.max_warps_per_unit == 64 &&
        large.spec.max_warps_per_block == 32 && large.spec.max_blocks_per_unit == 32 &&
        large.spec.cuda->ptx_version == 87 && large.spec.max_pipeline_stages == 4 &&
        large.spec.dot_flops.f32 == large.spec.peak_vec_flops_s * 2.0 &&
        large.spec.dot_flops.f16 == large.spec.peak_vec_flops_s * 4.0 &&
        large.spec.dot_flops.fp8 == large.spec.peak_vec_flops_s * 8.0,
        "Blackwell Workstation target");
  const auto rtx5090 = profile(120, 12080, "NVIDIA GeForce RTX 5090");
  check(rtx5090.spec.dot_flops.f32 == rtx5090.spec.peak_vec_flops_s * 1.0 &&
        rtx5090.spec.dot_flops.f16 == rtx5090.spec.peak_vec_flops_s * 2.0 &&
        rtx5090.spec.dot_flops.fp8 == rtx5090.spec.peak_vec_flops_s * 4.0,
        "Blackwell GeForce half-rate FP32-accumulate ratios");
  attributes[CU_DEVICE_ATTRIBUTE_WARP_SIZE] = 64;
  rejects([&] { profile(90, 12080); }, "warp");

  const Source source{"same TTIR", {1, 2, 3}, 4, 2};
  const auto key = key_for(source, small);
  auto other = small;
  other.uuid.bytes[0] = 1;
  check(key != key_for(source, other), "same-architecture GPU UUID collision");
  other = small;
  other.spec.cuda->driver_version = 12000;
  check(key != key_for(source, other), "CUDA driver cache collision");
  check(key != key_for(source, large), "CUDA target cache collision");
  check(key != key_for(Source{"same TTIR", {1, 3, 2}, 4, 2}, small), "3D grid cache collision");

  // Non-finite float constant encoding (+inf vs -inf in f32 and f16).
  TtirBuilder tb("f32");
  (void)tb.constant(std::numeric_limits<float>::infinity(), {1, 4}, "f32");
  (void)tb.constant(-std::numeric_limits<float>::infinity(), {1, 4}, "f32");
  (void)tb.constant(std::numeric_limits<float>::infinity(), {1, 4}, "f16");
  (void)tb.constant(-std::numeric_limits<float>::infinity(), {1, 4}, "f16");
  check(tb.code.contains("0x7F800000") && tb.code.contains("0xFF800000") &&
        tb.code.contains("0x7C00") && tb.code.contains("0xFC00"),
        "TTIR non-finite float constants");

  // Hardware 3D grid vs swizzled grid emission.
  auto add_plan = lower_builtin(Op::add, {37, 51}, hw);
  const auto add_src = lower(add_plan, DType::f32);
  check(add_src.grid[0] >= 1 && add_src.grid[1] >= 1 && add_src.grid[2] == 1 &&
        add_src.text.contains("tt.get_program_id y") && !add_src.text.contains("arith.divui") &&
        add_src.text.contains("tt.divisibility = 16 : i32"),
        "2D direct hardware grid + 16B divisibility");
  // Exact-divisible tile shape omits redundant load/store masks for full 128-bit vectorization.
  const auto aligned_add = lower(lower_builtin(Op::add, {256, 256}, hw), DType::f32);
  check(!aligned_add.text.contains("arith.cmpi slt") &&
        aligned_add.text.contains("tt.divisibility = 16 : i32"),
        "exact-divisible tile must omit redundant bounds masks");
  auto swz_plan = lower_builtin(Op::gemm, {80, 48, 32}, hw);
  swz_plan.schedule.l2_swizzle_group_m = 4;
  const auto swz_src = lower(swz_plan, DType::f32, true);
  check(swz_src.grid[1] == 1 && swz_src.text.contains("arith.divui") &&
        swz_src.text.contains("inputPrecision = tf32"), "swizzled 2D grid + TF32");
  check(lower(swz_plan, DType::f32, false).text.contains("inputPrecision = ieee"),
        "explicit IEEE f32 precision");

  // Absorbed transpose into f16 GEMM must preserve native f16 tt.trans into tt.dot.
  {
    GraphBuilder g;
    auto a = g.input("a", {DType::f16, {64, 64}});
    auto b = g.input("b", {DType::f16, {64, 64}});
    auto plan = compile(std::move(g).finish({g.emit(Op::gemm, {a, g.emit(Op::transpose, {b})})}), hw);
    check(plan.steps.size() == 1, "expected absorbed transpose into GEMM");
    const auto nt_src = lower(std::get<ScheduledKernel>(plan.steps[0].action), DType::f16);
    check(nt_src.text.contains("tt.trans") && nt_src.text.contains("xf16> -> tensor<"),
          "f16 NT GEMM must transpose B directly in native f16");
  }
}

void check_swizzled_execution(Accelerator& gpu) {
  auto s = gpu.stream();
  const auto hw = gpu.profile();
  auto run_case = [&](std::size_t batch, std::size_t m, std::size_t n, std::size_t k) {
    auto plan = lower_builtin(Op::gemm, {m, n, k, batch}, hw);
    plan.schedule.l2_swizzle_group_m = 4;
    const auto src = cuda::lower(plan, DType::f32);
    check(src.grid[1] == batch && src.grid[2] == 1, "swizzled launch grid dimensions");
    auto fn = gpu.compile(plan, DType::f32);
    std::vector<float> a(batch * m * k), b(batch * k * n), c(batch * m * n, -1.f);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = float((int(i * 7) % 13) - 6) * 0.25f;
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = float((int(i * 5) % 11) - 5) * 0.25f;
    auto da = gpu.allocate(a.size() * 4), db = gpu.allocate(b.size() * 4), dc = gpu.allocate(c.size() * 4);
    gpu.copy(Accelerator::Copy::upload, da.get(), a.data(), a.size() * 4, s.get());
    gpu.copy(Accelerator::Copy::upload, db.get(), b.data(), b.size() * 4, s.get());
    void* args[] = {da.get(), db.get(), dc.get()};
    fn(args, s.get());
    gpu.copy(Accelerator::Copy::download, c.data(), dc.get(), c.size() * 4, s.get());
    gpu.synchronize(s.get());
    for (std::size_t bi = 0; bi < batch; ++bi) {
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          double ref = 0;
          for (std::size_t l = 0; l < k; ++l)
            ref += double(a[(bi * m + i) * k + l]) * double(b[(bi * k + l) * n + j]);
          check(std::abs(c[(bi * m + i) * n + j] - ref) <= 1e-4, "swizzled GEMM/BMM mismatch");
        }
      }
    }
  };
  // Non-divisible grid_m (e.g. 5 tiles with group_m=4) exercises both full and tail groups.
  run_case(1, 80, 48, 32);
  run_case(3, 80, 48, 32);
  std::cout << "CUDA L2 swizzle (2D GEMM + 3D BMM tail-group): exact\n";
}

int main(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--probe") {
    check_profiles();
    return 0;
  }
  auto gpu = make_cuda();
  if (!gpu) return 77;
  auto hw = gpu->profile();
  check(hw.cuda && hw.max_warps_per_block && hw.max_warps_per_unit >= hw.max_warps_per_block,
        "missing CUDA profile metadata");
  const auto& info = *hw.cuda;
  std::cout << std::format("CUDA logical 0 -> visible {}: sm_{}, driver {}, PTX {}, {} SMs\n",
                           info.ordinal, info.compute_capability, info.driver_version, info.ptx_version,
                           hw.num_units);
  check(!hw.level1, "unexpected automatic probe");
  const auto cache = std::filesystem::current_path() / std::format("ptx-{}", std::random_device{}());
#ifdef _WIN32
  _wputenv_s(L"TILEFUSION_CUDA_CACHE_DIR", cache.c_str());
#else
  setenv("TILEFUSION_CUDA_CACHE_DIR", cache.string().c_str(), 1);
#endif
  auto kernel = lower_builtin(Op::add, {3, 7}, hw);
  auto execute = gpu->compile(kernel, DType::f32);
  (void)gpu->compile(kernel, DType::f32);
  auto second = make_cuda();
  auto cached = second->compile(kernel, DType::f32);
  auto stats = cuda::cache_stats();
  check(stats.compiled == 1 && stats.memory == 1 && stats.disk == 1, "PTX cache miss");
  std::cout << "PTX: compile=1 memory=1 disk=1\n";
  check_gemm_cache(*gpu);
  check_swizzled_execution(*gpu);
  constexpr auto bytes = 21 * sizeof(float);
  auto x = gpu->allocate(bytes), y = gpu->allocate(bytes), z = gpu->allocate(bytes);
  auto h = gpu->pinned(bytes);
  auto s = gpu->stream(), upload = gpu->stream();
  auto* data = static_cast<float*>(h.get());
  std::iota(data, data + 21, -7.0f);
  gpu->copy(Accelerator::Copy::upload, x.get(), data, bytes, upload.get());
  auto ready = gpu->record(upload.get());
  gpu->wait(s.get(), ready.get());
  void* a[] = {x.get(), x.get(), y.get()};
  void* b[] = {y.get(), x.get(), z.get()};
  auto first = gpu->capture(s.get(), [&] { execute(a, s.get()); });
  auto last = gpu->capture(s.get(), [&] { cached(b, s.get()); });
  for (int i = 0; i < 2; ++i) {
    gpu->replay(first.get(), s.get());
    gpu->replay(last.get(), s.get());
  }
  gpu->copy(Accelerator::Copy::download, data, z.get(), bytes, s.get());
  gpu->synchronize(s.get());
  check(gpu->ready(ready.get()), "event incomplete");
  for (int i = 0; i < 21; ++i) check(data[i] == 3 * (i - 7), "wrong graph output");
  for (const auto& meta : op_table) {
    if (meta.tier == Tier::external || meta.tier == Tier::alias) continue;
    std::cout << "compile " << meta.name << std::endl;
    if (meta.op == Op::conv2d_winograd_3x3) {
      for (auto tile : {WinogradTile::f2x2, WinogradTile::f4x4}) {
        const auto w = lower_conv2d_winograd({1, 4, 4, 3, 3, 1, 1, 1, 16, 32}, hw, DType::f32, tile);
        for (const auto* stage : {&w.filter, &w.input, &w.bmm, &w.inverse, &w.untile})
          (void)gpu->compile(*stage, DType::f32);
      }
      continue;
    }
    if (is_conv_op(meta.op) || is_pool_op(meta.op) || meta.op == Op::permute) continue;
    const bool k = meta.rule == ShapeRule::matmul || meta.rule == ShapeRule::attention ||
                   meta.rule == ShapeRule::attention_bwd;
    const bool row_sum = meta.rule == ShapeRule::reduce_sum || meta.rule == ShapeRule::sum_rows;
    const ProblemShape shape = row_sum ? ProblemShape{37, 1, 41} :
                               meta.op == Op::flash_decode ? ProblemShape{1, 32, 41} :
                               ProblemShape{37, 32, k ? 41u : 1u};
    (void)gpu->compile(lower_builtin(meta.op, shape, hw), DType::f32);
  }
  (void)gpu->compile(lower_builtin(Op::gemm, {16, 32, 16, 4}, hw), DType::f32);
  const auto limits = gpu->calibrate();
  check(limits.dot_flops_s > 0 && limits.mem_bw_bytes_s > 0 && limits.launch_overhead_s > 0 &&
        limits.dot_flops.f16 > 0 && limits.dot_flops.f32 > 0,
        "invalid calibration");
  std::cout << "Level-1 " << limits.launch_overhead_s << " s, f16=" << limits.dot_flops.f16
            << " FLOP/s, f32=" << limits.dot_flops.f32 << " FLOP/s, "
            << limits.mem_bw_bytes_s << " B/s\n";
  const auto other = std::to_string(info.ordinal ? 0 : 1);
#ifdef _WIN32
  _putenv_s("TILEFUSION_CUDA_DEVICE", other.c_str());
#else
  setenv("TILEFUSION_CUDA_DEVICE", other.c_str(), 1);
#endif
  rejects([] { make_cuda(); }, "cannot change TILEFUSION_CUDA_DEVICE");
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
