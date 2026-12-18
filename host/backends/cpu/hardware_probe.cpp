#include "native.hpp"
#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

namespace tilefusion::host::detail::cpu {

namespace {

asmjit::CpuFeatures select_isa() {
  using Feature = asmjit::CpuFeatures::X86;
  const auto& host = asmjit::CpuInfo::host().features().x86();
  if (!host.has_sse2()) throw std::runtime_error("CPU JIT requires x86-64 with SSE2");
  asmjit::CpuFeatures enabled;
  enabled.add(Feature::kSSE, Feature::kSSE2);
#if defined(_WIN32)
  char value[8];
  const auto count = GetEnvironmentVariableA("TILEFUSION_CPU_ISA", value, sizeof(value));
  if (count >= sizeof(value)) throw std::invalid_argument("TILEFUSION_CPU_ISA must be auto or sse2");
  const std::string_view isa = count ? value : "auto";
#else
  const auto* value = std::getenv("TILEFUSION_CPU_ISA");
  const std::string_view isa = value ? value : "auto";
#endif
  if (isa == "sse2") return enabled;
  if (isa != "auto") throw std::invalid_argument("TILEFUSION_CPU_ISA must be auto or sse2");
  // AsmJit tests OS support for AVX state. FMA and F16C are independent.
  if (host.has_avx()) {
    enabled.add(Feature::kAVX);
    if (host.has_avx2()) enabled.add(Feature::kAVX2);
    if (host.has_fma()) enabled.add(Feature::kFMA);
    if (host.has_f16c()) enabled.add(Feature::kF16C);
  }
  return enabled;
}

Topology probe() {
  Topology t;
#if defined(_WIN32)
  DWORD bytes = 0;
  GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes);
  std::vector<std::byte> buffer(bytes);
  using Record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
  auto* records = reinterpret_cast<Record*>(buffer.data());
  if (bytes && GetLogicalProcessorInformationEx(RelationAll, records, &bytes)) {
    for (DWORD pos = 0; pos < bytes;) {
      const auto& r = *reinterpret_cast<const Record*>(buffer.data() + pos);
      pos += r.Size;
      if (r.Relationship == RelationProcessorCore) ++t.cores;
      if (r.Relationship != RelationCache) continue;
      const auto& cache = r.Cache;
      if (cache.Type != CacheData && cache.Type != CacheUnified) continue;
      // Use the smallest private cache on heterogeneous processors.
      auto record = [&](size_t& current) {
        if (!current || cache.CacheSize < current) current = cache.CacheSize;
      };
      if (cache.Level == 1) {
        record(t.l1_data);
        t.line_bytes = cache.LineSize;
      }
      if (cache.Level == 2) record(t.l2);
      if (cache.Level == 3) t.l3 += cache.CacheSize;
    }
  }
  DWORD mhz = 0;
  bytes = sizeof(mhz);
  if (RegGetValueW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                   L"~MHz", RRF_RT_REG_DWORD, nullptr, &mhz, &bytes) == ERROR_SUCCESS) {
    t.nominal_mhz = mhz;
  }
#elif defined(__linux__)
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
    std::set<std::string> cores;
    for (int id = 0; id < CPU_SETSIZE; ++id) {
      if (!CPU_ISSET(id, &allowed)) continue;
      const auto cpu = "/sys/devices/system/cpu/cpu" + std::to_string(id);
      std::string siblings;
      if (std::ifstream(cpu + "/topology/thread_siblings_list") >> siblings) cores.insert(siblings);
      if (!t.nominal_mhz) {
        unsigned khz;
        if (std::ifstream(cpu + "/cpufreq/base_frequency") >> khz) t.nominal_mhz = khz / 1000;
      }
    }
    t.cores = static_cast<unsigned>(cores.size());
  }
#if defined(_SC_LEVEL1_DCACHE_SIZE)
  auto bytes = [](int field) { return std::max(0L, sysconf(field)); };
  t.l1_data = bytes(_SC_LEVEL1_DCACHE_SIZE);
  t.line_bytes = static_cast<unsigned>(bytes(_SC_LEVEL1_DCACHE_LINESIZE));
  t.l2 = bytes(_SC_LEVEL2_CACHE_SIZE);
  t.l3 = bytes(_SC_LEVEL3_CACHE_SIZE);
#endif
#endif
  return t;
}

}  // namespace

const asmjit::CpuFeatures& target_features() {
  static const auto features = select_isa();
  return features;
}

const Topology& topology() {
  static const auto info = probe();
  return info;
}

Profile base_profile() {
  const auto& x86 = target_features().x86();
  const auto& t = topology();
  const auto cores = t.cores ? t.cores : std::max(1u, std::thread::hardware_concurrency());
  const auto lanes = x86.has_avx2() ? 8u : 4u;
  // Level 0 is an estimate, not a benchmark. Model two vector pipes, a cache
  // hierarchy of decreasing transfer widths and one shared memory channel.
  const double hz = t.nominal_mhz ? t.nominal_mhz * 1e6 : 1e9;
  const double vector_rate = cores * hz * lanes * 2;
  const double dot_rate = vector_rate * (x86.has_fma() ? 2 : 1);
  const double l1_bw = hz * lanes * sizeof(float) * 2;
  const size_t l1 = t.l1_data ? t.l1_data : 32u << 10;
  const auto line = t.line_bytes ? t.line_bytes : 64u;
  return {.target = common::HardwareTarget::cpu,
          .num_units = cores,
          .peak_dot_flops_s = dot_rate,
          .peak_vec_flops_s = vector_rate,
          .dot_flops = {dot_rate * 0.5, dot_rate, dot_rate, dot_rate},
          .fp64_vec_ratio = 0.5,
          .clock_hz = hz,
          .mem_bw_bytes_s = hz * 8,
          .launch_overhead_s = 10e-6,
          .llc_bytes = t.l3,
          .llc_bw_bytes_s = t.l3 ? cores * l1_bw / 4 : 0,
          .onchip_per_unit_bytes = l1,
          .onchip_budget_bytes = std::max(l1, t.l2 / 2),
          .onchip_bw_per_unit_bytes_s = l1_bw,
          .l2_per_unit_bytes = t.l2,
          .l2_bw_per_unit_bytes_s = t.l2 ? l1_bw / 2 : 0,
          .reg_per_unit_bytes = 16 * lanes * sizeof(float),
          .sector_bytes = line,
          .warp_schedulers_per_unit = 1,
          .max_pipeline_stages = 1,
          .simd_vl = lanes,
          .dot_min_m = static_cast<std::uint32_t>(DOT_MR),
          .dot_min_n = 2 * lanes,
          .dot_min_k = std::max(4u, line / static_cast<unsigned>(sizeof(float))),
          .supports_split_k = false};
}

Profile::EffectiveLimits measure(Compute& backend, ThreadPool& pool) {
  auto seconds = [](auto work) {
    using Clock = std::chrono::steady_clock;
    work();
    std::array<double, 5> samples;
    for (auto& s : samples) {
      const auto start = Clock::now();
      work();
      s = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::ranges::sort(samples);
    return samples[2];
  };
  const auto launch = seconds([&] { pool.run(64, [](size_t) {}); });
  constexpr size_t n = 256;
  auto dot = backend.compile(lower_builtin(Op::gemm, {n, n, n}, backend.profile()), DType::f32);
  std::vector<float> a(n * n, 0.125f), b(n * n, 0.5f), c(n * n);
  void* args[] = {a.data(), b.data(), c.data()};
  const auto dot_time = seconds([&] { dot(args, nullptr); });
  constexpr size_t chunk = 1 << 16, blocks = 128;
  std::vector<float> src(chunk * blocks, 1), dst(src.size());
  const auto copy_time = seconds([&] {
    pool.run(blocks, [&](size_t i) {
      std::copy_n(src.data() + i * chunk, chunk, dst.data() + i * chunk);
    });
  });
  if (c[0] != n * 0.0625f || dst.back() != 1 || dot_time <= 0 || copy_time <= 0 || launch <= 0) {
    throw std::runtime_error("CPU calibration failed");
  }
  const double dot_f32 = 2.0 * n * n * n / dot_time;
  return {launch, dot_f32, 2.0 * src.size() * sizeof(float) / copy_time,
          {dot_f32 * 0.5, dot_f32, dot_f32, dot_f32}};
}

}  // namespace tilefusion::host::detail::cpu
