#include "cuda_driver.hpp"

#include <cstdlib>

namespace tilefusion::host::detail::cuda {
namespace {

CUdeviceptr address(const void* p) { return reinterpret_cast<CUdeviceptr>(p); }

bool use_ptx_backend() {
#ifndef TILEFUSION_CUDA_USE_TTN
  return true;
#else
  if (const char* env = std::getenv("TILEFUSION_CUDA_BACKEND")) {
    return std::string_view(env) == "ptx";
  }
  return false;
#endif
}

class Device final : public Accelerator {
 public:
  explicit Device(std::shared_ptr<Driver> drv) : d(std::move(drv)), cache(d) {}

  Profile profile() const override { return d->target.spec; }
  Profile::EffectiveLimits calibrate() override;

  Kernel compile(const ScheduledKernel& kernel, DType storage) override {
    d->bind();
    const bool use_ptx = use_ptx_backend();
    auto compile_stage1 = [&]() -> Kernel {
      if (use_ptx) return cache.load_ptx(ptx::lower_ptx(kernel, d->target.spec, storage));
#ifdef TILEFUSION_CUDA_USE_TTN
      const bool allow_tf32 = d->target.spec.cuda && d->target.spec.cuda->tf32;
      return cache.compile(lower(kernel, storage, allow_tf32));
#else
      return cache.load_ptx(ptx::lower_ptx(kernel, d->target.spec, storage));
#endif
    };
    if (kernel.schedule.split_k <= 1) return compile_stage1();

    const std::size_t elems = kernel.shape.m * kernel.shape.n;
    auto stage1 = compile_stage1();
    Kernel stage2 = [&]() -> Kernel {
      if (use_ptx) return cache.load_ptx(ptx::lower_split_k_reduce_ptx(kernel.schedule.split_k, elems, d->target.spec, storage));
#ifdef TILEFUSION_CUDA_USE_TTN
      return cache.compile(lower_split_k_reduce(kernel.schedule.split_k, elems, storage));
#else
      return cache.load_ptx(ptx::lower_split_k_reduce_ptx(kernel.schedule.split_k, elems, d->target.spec, storage));
#endif
    }();
    auto partials = allocate(kernel.schedule.split_k * elems * sizeof(float));
    return [partials = std::move(partials), s1 = std::move(stage1), s2 = std::move(stage2)](
               Args args, void* stream) {
      std::vector<void*> a1(args.begin(), args.end());
      a1.back() = partials.get();
      s1(a1, stream);
      std::array<void*, 2> a2{partials.get(), args.back()};
      s2(a2, stream);
    };
  }

  Kernel compile_batched(const BatchedKernelStep& batch, DType storage) override {
    d->bind();
    if (use_ptx_backend()) {
      struct Entry { Kernel fn; std::size_t arity; };
      std::vector<Entry> entries;
      entries.reserve(batch.items.size());
      for (const auto& item : batch.items) {
        ScheduledKernel sk = batch.proto;
        sk.shape = item.shape;
        entries.push_back({compile(sk, storage), item.inputs.size() + item.outputs.size()});
      }
      return [entries = std::move(entries)](Args args, void* stream) {
        std::size_t off = 0;
        for (const auto& e : entries) {
          e.fn(args.subspan(off, e.arity), stream);
          off += e.arity;
        }
      };
    }
#ifdef TILEFUSION_CUDA_USE_TTN
    const bool allow_tf32 = d->target.spec.cuda && d->target.spec.cuda->tf32;
    return cache.compile(lower_batched(batch, storage, allow_tf32));
#else
    return {};
#endif
  }

  Kernel compile_external(const ExternalOp& op) override {
    d->bind();
    Kernel kernel = [&]() -> Kernel {
      if (use_ptx_backend()) return cache.load_ptx(ptx::lower_external_ptx(op, d->target.spec));
#ifdef TILEFUSION_CUDA_USE_TTN
      return cache.compile(lower_external(op));
#else
      return cache.load_ptx(ptx::lower_external_ptx(op, d->target.spec));
#endif
    }();
    if (op.op != Op::scatter_add_rows) return kernel;
    const auto bytes = op.output_shape.first * op.output_shape.second * dtype_byte_width(op.dtype);
    return [drv = d, bytes, kernel = std::move(kernel)](Args args, void* stream) {
      drv->bind();
      drv->check(drv->cuMemsetD8Async(address(args[2]), 0, bytes, static_cast<CUstream>(stream)));
      kernel(args, stream);
    };
  }

  Handle allocate(std::size_t bytes) override {
    d->bind();
    CUdeviceptr data;
    d->check(d->cuMemAlloc_v2(&data, std::max<std::size_t>(1, bytes)));
    return own(reinterpret_cast<void*>(data), [fn = d->cuMemFree_v2](void* p) { fn(address(p)); });
  }

  Handle pinned(std::size_t bytes) override {
    d->bind();
    void* p;
    d->check(d->cuMemHostAlloc(&p, std::max<std::size_t>(1, bytes), 0));
    return own(p, d->cuMemFreeHost);
  }

  Handle stream() override {
    d->bind();
    CUstream s;
    d->check(d->cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
    return own(s, d->cuStreamDestroy_v2);
  }

  std::size_t free_bytes() override {
    d->bind();
    std::size_t available, total;
    d->check(d->cuMemGetInfo_v2(&available, &total));
    return available;
  }

  Handle create_event(bool timed) override {
    d->bind();
    CUevent event;
    d->check(d->cuEventCreate(&event, timed ? 0 : CU_EVENT_DISABLE_TIMING));
    return own(event, d->cuEventDestroy_v2);
  }

  void mark(void* event, void* stream) override {
    d->bind();
    d->check(d->cuEventRecord(static_cast<CUevent>(event), static_cast<CUstream>(stream)));
  }

  double elapsed_ms(void* from, void* until) override {
    d->bind();
    float ms;
    d->check(d->cuEventElapsedTime(&ms, static_cast<CUevent>(from), static_cast<CUevent>(until)));
    return ms;
  }

  bool ready(void* event) override {
    d->bind();
    auto result = d->cuEventQuery(static_cast<CUevent>(event));
    if (result == CUDA_ERROR_NOT_READY) return false;
    d->check(result);
    return true;
  }

  void wait(void* stream, void* event) override {
    d->bind();
    d->check(d->cuStreamWaitEvent(static_cast<CUstream>(stream), static_cast<CUevent>(event), 0));
  }

  void synchronize(void* stream) override {
    d->bind();
    d->check(d->cuStreamSynchronize(static_cast<CUstream>(stream)));
  }

  void copy(Copy kind, void* dst, const void* src, std::size_t bytes, void* stream) override {
    if (!bytes) return;
    d->bind();
    auto s = static_cast<CUstream>(stream);
    switch (kind) {
      case Copy::upload: d->check(d->cuMemcpyHtoDAsync_v2(address(dst), src, bytes, s)); break;
      case Copy::download: d->check(d->cuMemcpyDtoHAsync_v2(dst, address(src), bytes, s)); break;
      case Copy::device: d->check(d->cuMemcpyDtoDAsync_v2(address(dst), address(src), bytes, s)); break;
    }
  }

  Handle capture(void* stream, const std::function<void()>& enqueue, CaptureCost* cost) override {
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    d->bind();
    auto s = static_cast<CUstream>(stream);
    CUgraph graph = nullptr;
    const auto begin = Clock::now();
    d->check(d->cuStreamBeginCapture_v2(s, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    try {
      enqueue();
    } catch (...) {
      d->cuStreamEndCapture(s, &graph);
      if (graph) d->cuGraphDestroy(graph);
      throw;
    }
    d->check(d->cuStreamEndCapture(s, &graph));
    const auto captured = Clock::now();
    auto lifetime = own(graph, d->cuGraphDestroy);
    CUgraphExec exec;
    const auto start = Clock::now();
    d->check(d->cuGraphInstantiateWithFlags(&exec, graph, 0));
    if (cost) *cost = {Milliseconds(captured - begin).count(), Milliseconds(Clock::now() - start).count()};
    return own(exec, d->cuGraphExecDestroy);
  }

  void replay(void* graph, void* stream) override {
    d->bind();
    d->check(d->cuGraphLaunch(static_cast<CUgraphExec>(graph), static_cast<CUstream>(stream)));
  }

 private:
  std::shared_ptr<Driver> d;
  Cache cache;

  template <class T>
  Handle own(T p, auto release) {
    return Handle(p, [driver = d, release](T ptr) {
      driver->cuCtxSetCurrent(driver->context);
      release(ptr);
    });
  }
};

Profile::EffectiveLimits Device::calibrate() {
  auto s = stream();
  const auto p = profile();
  constexpr std::size_t side = 1024, bytes = side * side * sizeof(float);
  const auto span = std::max<std::size_t>(bytes, p.llc_bytes + bytes);
  auto a = allocate(span), b = allocate(span), out = allocate(bytes);
  d->check(d->cuMemsetD8_v2(address(a.get()), 0, span));
  d->check(d->cuMemsetD8_v2(address(b.get()), 0, span));
  void* args[] = {a.get(), b.get(), out.get()};
  auto tiny = compile(lower_builtin(Op::add, {1, 1}, p, {}, DType::f16), DType::f16);
  auto gemm_f16 = compile(lower_builtin(Op::gemm, {side, side, side}, p, {}, DType::f16), DType::f16);
  auto gemm_f32 = compile(lower_builtin(Op::gemm, {side, side, side}, p, {}, DType::f32), DType::f32);
  auto time = [&](auto submit) {
    submit();
    const auto from = record(s.get(), true);
    for (int i = 0; i < 16; ++i) submit();
    const auto until = record(s.get(), true);
    synchronize(s.get());
    const auto ms = elapsed_ms(from.get(), until.get());
    if (!(ms > 0)) throw std::runtime_error("invalid CUDA event timer");
    return ms * 1e-3 / 16;
  };
  const double launch = time([&] { tiny(args, s.get()); });
  const double flops = 2.0 * side * side * side;
  const double dot_f16 = flops / time([&] { gemm_f16(args, s.get()); });
  const double dot_f32 = flops / time([&] { gemm_f32(args, s.get()); });
  const double copy_s = time([&] { copy(Copy::device, a.get(), b.get(), span, s.get()); });
  const double scale = p.dot_flops.f16 > 0 ? (dot_f16 / p.dot_flops.f16) : 1.0;
  return {launch, dot_f16, 2.0 * span / copy_s,
          {p.dot_flops.f64 * scale, dot_f32, dot_f16, p.dot_flops.fp8 * scale}};
}

}  // namespace
}  // namespace tilefusion::host::detail::cuda

namespace tilefusion::host::detail {

std::unique_ptr<Accelerator> make_cuda() {
  const auto request = cuda::requested_device();
  static const auto driver = cuda::open_driver(request);
  if (!driver) {
    if (request) throw std::runtime_error("TILEFUSION_CUDA_DEVICE set but no CUDA device available");
    return {};
  }
  if (request.value_or(0) != driver->target.spec.cuda->ordinal)
    throw std::invalid_argument("cannot change TILEFUSION_CUDA_DEVICE after CUDA initialization");
  return std::make_unique<cuda::Device>(driver);
}

}  // namespace tilefusion::host::detail
