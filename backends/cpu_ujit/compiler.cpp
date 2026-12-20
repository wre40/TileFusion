module;

#include <asmjit/core.h>
#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import tileir.pass;
import :internal;

namespace tileir {

namespace x86 = asmjit::x86;
namespace ujit = asmjit::ujit;

using RawKernelFn = void (*)(void**, const float*, void*, uint32_t, uint32_t);

namespace {

class CpuUjitKernel final : public ICompiledKernel {
 public:
  CpuUjitKernel(asmjit::JitRuntime* rt, RawKernelFn fn, uint32_t blocks,
                int32_t sym_id, uint32_t grain, uint64_t scratch_bytes)
      : rt_(rt),
        fn_(fn),
        block_count_(blocks),
        sym_id_(sym_id),
        grain_(std::max(1u, grain)),
        scratch_bytes_(scratch_bytes) {}
  ~CpuUjitKernel() override {
    if (rt_ && fn_) rt_->release(fn_);
  }
  void invoke(void** buffers, const float* scalars, void* local_scratch) const override {
    const uint32_t n = block_count(scalars);
    if (n > 0) fn_(buffers, scalars, local_scratch, 0u, n);
  }
  uint32_t block_count() const noexcept override { return block_count_; }
  uint32_t block_count(const float* scalars) const noexcept override {
    if (sym_id_ >= 0) {
      if (!scalars) return 0u;
      const int32_t v = static_cast<int32_t>(scalars[sym_id_]);
      const int32_t clamped = std::clamp(v, 0, static_cast<int32_t>(block_count_));
      return static_cast<uint32_t>(clamped);
    }
    return block_count_;
  }
  uint32_t block_grain() const noexcept override { return grain_; }
  uint64_t local_scratch_bytes() const noexcept override { return scratch_bytes_; }
  void invoke_range(void** buffers, const float* scalars, void* local_scratch,
                    uint32_t blk_begin, uint32_t blk_end) const override {
    if (blk_begin < blk_end) fn_(buffers, scalars, local_scratch, blk_begin, blk_end);
  }

 private:
  asmjit::JitRuntime* rt_ = nullptr;
  RawKernelFn fn_ = nullptr;
  uint32_t block_count_ = 1;
  int32_t sym_id_ = -1;
  uint32_t grain_ = 1;
  uint64_t scratch_bytes_ = 0;
};

struct ParallelPlan {
  uint32_t blocks = 1;
  bool flatten_01 = false;
  int32_t parallel_dim = 0;
  int32_t dim1 = 1;
  int32_t sym_id = -1;
  uint32_t grain = 1;
};

ParallelPlan detect_parallel_plan(const KernelIR& ir, const HardwareSpec& hw_spec) {
  const uint32_t num_threads = hw_spec.num_cus;
  const uint32_t vl = hw_spec.simd_width;
  for (const Op& op : ir.ops) {
    if (!op.erased && op.is<AtomicRmwOp>()) return {};
  }
  const MapOp* top_map = nullptr;
  for (OpId oid : ir.regions[ir.root_region].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    if (op.is<MapOp>()) {
      if (top_map) return {};
      top_map = &op.as<MapOp>();
    }
  }
  if (!top_map || top_map->grid.empty()) return {};
  const int32_t n0 = top_map->grid[0].max_val;
  if (n0 <= 0) return {};

  auto has_tile_op = [&]() {
    for (const Op& op : ir.ops) {
      if (op.erased) continue;
      if (op.is<DotOpNode>()) return true;
      bool tile = false;
      for_each_def(op, [&](ValId v) { if (v < ir.values.size() && ir.values[v].type.is_tile()) tile = true; });
      if (tile) return true;
    }
    return false;
  };
  const bool tile_kernel = has_tile_op();

  // Dynamic symbolic grid[0]: parallelize along dim0 with runtime scalar-clamped block count.
  if (top_map->grid[0].is_symbolic()) {
    int64_t total_max = 1;
    for (const DimSpec& d : top_map->grid) total_max *= std::max(1, d.max_val);
    if (n0 <= 1 || total_max < 4) return {};
    const uint32_t grain = (top_map->grid.size() == 1 && !tile_kernel) ? std::max(1u, vl) : 1u;
    return {static_cast<uint32_t>(n0), false, 0, 1, top_map->grid[0].sym_id, grain};
  }

  if (top_map->grid.size() == 1) {
    if (num_threads <= 1 || n0 < static_cast<int32_t>(std::max(4u, num_threads * 2u))) return {};
    FlowTrace ft = trace_compute_flow(ir);
    HardwareSpec hw_1t = hw_spec;
    hw_1t.num_cus = 1;
    HardwareSpec hw_mt = hw_spec;
    hw_mt.launch_overhead_us += 2.5;  // Thread-pool wake/join synchronization overhead
    const double t_1t = solve_schedule(ft, hw_1t).cost.est_us;
    const double t_mt = solve_schedule(ft, hw_mt).cost.est_us;
    if (t_mt >= t_1t) return {};
    const uint32_t grain = tile_kernel ? 1u : std::max(1u, vl);
    return {static_cast<uint32_t>(n0), false, 0, 1, -1, grain};
  }
  int64_t total_blocks = 1;
  for (const DimSpec& d : top_map->grid) total_blocks *= std::max(1, d.max_val);
  if (total_blocks < 4) return {};

  if (top_map->grid.size() == 2 && !top_map->grid[1].is_symbolic() && tile_kernel) {
    const int32_t n1 = top_map->grid[1].max_val;
    // When dim0 is tiny and dim1 has enough parallelism, split dim1 so each thread reuses
    // dim0-invariant operands (e.g., B panels in flat GEMM) across all dim0 blocks.
    if (n0 <= 2 && n1 >= static_cast<int32_t>(std::max(2u, num_threads * 2u))) {
      return {static_cast<uint32_t>(n1), false, 1, n1, -1, 1};
    }
    // Keep dim0 as the parallel axis when it saturates threads so each thread owns full dim1
    // strips and can hoist dim1-invariant operands (e.g., A panels) via loop interchange.
    if (n0 >= static_cast<int32_t>(std::max(4u, num_threads * 2u))) {
      return {static_cast<uint32_t>(n0), false, 0, 1, -1, 1};
    }
  }

  const bool can_flatten =
      top_map->grid.size() >= 2 && !top_map->grid[1].is_symbolic() &&
      top_map->grid[1].max_val > 1 &&
      (top_map->grid.size() >= 3 || tile_kernel) &&
      static_cast<uint32_t>(n0) < std::max(4u, num_threads * 4u);
  if (can_flatten) {
    int32_t n1 = top_map->grid[1].max_val;
    return {static_cast<uint32_t>(n0 * n1), true, 0, n1, -1, 1};
  }
  return {n0 > 1 ? static_cast<uint32_t>(n0) : 1u, false, 0, 1, -1, 1};
}

}  // namespace

namespace {

uint64_t read_sysfs_cache_bytes(const char* path, uint64_t fallback) {
  std::ifstream f(path);
  if (!f.is_open()) return fallback;
  std::string s;
  if (!(f >> s) || s.empty()) return fallback;
  uint64_t mult = 1;
  char last = s.back();
  if (last == 'K' || last == 'k') { mult = 1024ull; s.pop_back(); }
  else if (last == 'M' || last == 'm') { mult = 1024ull * 1024ull; s.pop_back(); }
  uint64_t val = 0;
  auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
  return (ec == std::errc{} && val > 0) ? (val * mult) : fallback;
}

}  // namespace

TargetProfile probe_cpu_target(bool force_sse2) {
  const asmjit::CpuInfo& cpu = asmjit::CpuInfo::host();
  TargetProfile tp;
  tp.backend = BackendKind::CpuUjit;
  tp.arch = "x86_64";
  tp.has_avx2 = !force_sse2 && cpu.has_feature(asmjit::CpuFeatures::X86::kAVX2);
  tp.has_avx512 =
      tp.has_avx2 &&
      cpu.has_feature(asmjit::CpuFeatures::X86::kAVX512_F) &&
      cpu.has_feature(asmjit::CpuFeatures::X86::kAVX512_CD) &&
      cpu.has_feature(asmjit::CpuFeatures::X86::kAVX512_BW) &&
      cpu.has_feature(asmjit::CpuFeatures::X86::kAVX512_DQ) &&
      cpu.has_feature(asmjit::CpuFeatures::X86::kAVX512_VL);
  tp.has_fma = !force_sse2 && cpu.has_feature(asmjit::CpuFeatures::X86::kFMA);
  tp.has_f16c = cpu.has_feature(asmjit::CpuFeatures::X86::kF16C);
  tp.has_gather = tp.has_avx2;
  tp.has_native_bf16 = false;
  tp.unroll_factor = 2;
  tp.force_sse2 = force_sse2;
  tp.vector_lanes_f32 = tp.has_avx512 ? 16u : (tp.has_avx2 ? 8u : 4u);
  tp.num_vec_regs = tp.has_avx512 ? 32u : 16u;
  const uint64_t default_l1d = tp.has_avx512 ? 49152ull : 32768ull;
  tp.l1d_bytes = static_cast<uint32_t>(
      read_sysfs_cache_bytes("/sys/devices/system/cpu/cpu0/cache/index0/size", default_l1d));
  unsigned hw = std::thread::hardware_concurrency();
  tp.num_threads = hw > 0 ? hw : 1u;
  return tp;
}

HardwareSpec probe_cpu_hardware_spec(bool force_sse2) {
  TargetProfile tp = probe_cpu_target(force_sse2);
  HardwareSpec hw = HardwareSpec::from_target(tp);
  hw.l2_bytes = read_sysfs_cache_bytes("/sys/devices/system/cpu/cpu0/cache/index2/size", hw.l2_bytes);
  uint64_t khz = read_sysfs_cache_bytes("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", 0);
  if (khz == 0) khz = read_sysfs_cache_bytes("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", 0);
  if (khz >= 1000000ull && khz <= 8000000ull) {
    hw.clock_ghz = static_cast<double>(khz) / 1e6;
    hw.fast_mem_bw_gbps_per_cu = static_cast<double>(hw.simd_width) * 8.0 * hw.clock_ghz;
  }
  return hw;
}

struct CpuUjitBackend::Impl {
  asmjit::JitRuntime rt;
};

CpuUjitBackend::CpuUjitBackend(bool force_sse2)
    : profile_(probe_cpu_target(force_sse2)),
      hw_spec_(probe_cpu_hardware_spec(force_sse2)),
      impl_(std::make_unique<Impl>()) {}

CpuUjitBackend::~CpuUjitBackend() = default;

Result<std::unique_ptr<ICompiledKernel>> CpuUjitBackend::compile(const KernelIR& raw_ir) {
  if (auto v = verify_ir(raw_ir); !v) return std::unexpected(v.error());

  KernelIR ir = raw_ir;
  if (!ir.passes_applied) {
    if (auto r = PassManager::default_pipeline(PassOptions{.verify_each = false}).run(ir); !r) {
      return std::unexpected(r.error());
    }
  }

  if (!ir.schedule.has_value()) {
    ir.schedule = solve_schedule(ir, hw_spec_).config;
  }
  // Lower transcendental ElemOps (Exp/Exp2/Log/Log2/Sin/Cos/Tanh/Erf/Rsqrt) into
  // SIMD-friendly minimax polynomials for CPU codegen, then contract FMAs & hoist constants.
  {
    AnalysisManager am(ir);
    auto lm = make_lower_math_pass();
    auto lr = lm->run(ir, am);
    if (!lr) return std::unexpected(lr.error());
    if (lr->changed) {
      PassManager post(PassOptions{.verify_each = false});
      post.add_pass(make_simplify_pass());
      post.add_pass(make_dce_pass());
      if (auto pr = post.run(ir); !pr) return std::unexpected(pr.error());
    }
  }
  const ParallelPlan pplan = detect_parallel_plan(ir, hw_spec_);

  asmjit::CodeHolder code;
  code.init(impl_->rt.environment(), impl_->rt.cpu_features());

  x86::Compiler cc(&code);
  asmjit::CpuFeatures feats = impl_->rt.cpu_features();
  if (profile_.force_sse2) {
    feats.remove(asmjit::CpuFeatures::X86::kAVX);
    feats.remove(asmjit::CpuFeatures::X86::kAVX2);
    feats.remove(asmjit::CpuFeatures::X86::kFMA);
    feats.remove(asmjit::CpuFeatures::X86::kAVX512_F);
    feats.remove(asmjit::CpuFeatures::X86::kAVX512_CD);
    feats.remove(asmjit::CpuFeatures::X86::kAVX512_BW);
    feats.remove(asmjit::CpuFeatures::X86::kAVX512_DQ);
    feats.remove(asmjit::CpuFeatures::X86::kAVX512_VL);
  }
  asmjit::CpuHints hints = asmjit::CpuHints::kNone;
  ujit::UniCompiler simd(&cc, feats, hints);
  const ujit::VecWidth vw = profile_.has_avx512
                                ? ujit::VecWidth::k512
                                : (profile_.has_avx2 ? ujit::VecWidth::k256 : ujit::VecWidth::k128);
  simd.init_vec_width(vw);

  asmjit::FuncNode* fn_node =
      cc.add_func(asmjit::FuncSignature::build<void, void**, const float*, void*, uint32_t, uint32_t>());
  if (profile_.has_avx2 || profile_.has_avx512) {
    fn_node->frame().set_avx_enabled();
    fn_node->frame().set_avx_auto_cleanup();
    if (profile_.has_avx512) fn_node->frame().set_avx512_enabled();
  }
  x86::Gp args_ptr = cc.new_gp64("args");
  x86::Gp scalars_ptr = cc.new_gp64("scalars");
  x86::Gp scratch_ptr = cc.new_gp64("scratch");
  x86::Gp blk_begin_32 = cc.new_gp32("blk_begin");
  x86::Gp blk_end_32 = cc.new_gp32("blk_end");
  fn_node->set_arg(0, args_ptr);
  fn_node->set_arg(1, scalars_ptr);
  fn_node->set_arg(2, scratch_ptr);
  fn_node->set_arg(3, blk_begin_32);
  fn_node->set_arg(4, blk_end_32);

  x86::Gp blk_begin = cc.new_gp64("blk_begin64");
  x86::Gp blk_end = cc.new_gp64("blk_end64");
  if (pplan.blocks > 1) {
    cc.mov(blk_begin.r32(), blk_begin_32);
    cc.mov(blk_end.r32(), blk_end_32);
  }

  std::vector<x86::Gp> ptrs(ir.params.size());
  size_t g_idx = 0;
  for (size_t i = 0; i < ir.params.size(); ++i) {
    ptrs[i] = cc.new_gp64();
    if (ir.params[i].space == MemSpace::Global) {
      cc.mov(ptrs[i], x86::qword_ptr(args_ptr, static_cast<int32_t>(g_idx * 8)));
      ++g_idx;
    } else {
      cc.lea(ptrs[i], x86::ptr(scratch_ptr, static_cast<int32_t>(ir.params[i].local_offset)));
    }
  }

  ujit_detail::EmitCtx ctx{cc, simd, ir, profile_, ptrs, scalars_ptr,
                           profile_.has_avx2, profile_.has_avx512, profile_.has_f16c,
                           static_cast<int32_t>(profile_.vector_lanes_f32),
                           pplan.blocks > 1, pplan.flatten_01, pplan.parallel_dim, pplan.dim1,
                           blk_begin, blk_end};

  for (OpId oid : ir.regions[ir.root_region].ops) {
    const Op& op = ir.ops[oid];
    if (op.erased) continue;
    if (op.is<MapOp>()) {
      ujit_detail::emit_map_kernel(ctx, op.as<MapOp>());
    } else if (op.is<AllocOp>() || op.is<BarrierOp>()) {
      continue;
    } else {
      return make_error(ErrorCode::BackendError,
                        "Top-level kernel op must be Map, Alloc, or Barrier",
                        static_cast<int32_t>(oid));
    }
  }

  cc.end_func();
  asmjit::Error err = cc.finalize();
  if (err != asmjit::Error::kOk) {
    return make_error(ErrorCode::BackendError,
                      std::format("asmjit finalize failed: {}",
                                  static_cast<uint32_t>(err)));
  }

  RawKernelFn fn = nullptr;
  err = impl_->rt.add(&fn, &code);
  if (err != asmjit::Error::kOk || !fn) {
    return make_error(ErrorCode::BackendError,
                      std::format("asmjit JitRuntime::add failed: {}",
                                  static_cast<uint32_t>(err)));
  }
  return std::make_unique<CpuUjitKernel>(
      &impl_->rt, fn, pplan.blocks, pplan.sym_id, pplan.grain, ir.local_bytes);
}

}  // namespace tileir
