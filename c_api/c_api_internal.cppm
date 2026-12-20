export module tileir.c_api.internal;

import std;
export import tileir;

export {

struct TirGraph { tileir::GraphBuilder gb; };
struct TirCompiledGraph { tileir::CompiledGraph cg; };
struct TirRuntime { std::unique_ptr<tileir::Runtime> rt; };
struct TirKernel {
  tileir::KernelIR ir;
  tileir::IRBuilder builder;
  explicit TirKernel(const std::string& name) : ir(), builder(ir) { ir.name = name; }
  explicit TirKernel(tileir::KernelIR k) : ir(std::move(k)), builder(ir) {}
};
struct TirCompiledKernel {
  std::unique_ptr<tileir::IBackend> backend;
  std::unique_ptr<tileir::ICompiledKernel> kernel;
};
struct TirTape {
  tileir::autograd::Tape tape;
  explicit TirTape(tileir::GraphBuilder& gb) : tape(gb) {}
};

namespace tileir::c_api_detail {

inline thread_local std::string g_last_err;

inline void set_err(const std::string& msg) { g_last_err = msg; }
inline void clear_err() { g_last_err.clear(); }

inline char* dup_str(const std::string& s) {
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (p) std::memcpy(p, s.c_str(), s.size() + 1);
  return p;
}

inline Shape to_shape(const int32_t* dims, int32_t rank) {
  Shape s;
  for (int32_t i = 0; i < rank; ++i) s.push_back(dims[i]);
  return s;
}

inline ShapeSpec to_spec(const int32_t* dims, const int32_t* syms, int32_t rank) {
  ShapeSpec sp;
  for (int32_t i = 0; i < rank; ++i) sp.push_back(DimSpec{dims[i], syms ? syms[i] : -1});
  return sp;
}

inline std::unique_ptr<IBackend> make_backend(int32_t backend_kind) {
  if (backend_kind == 2) return std::make_unique<RefInterpBackend>();
  if (backend_kind == 3) {
    auto gpu = GpuPtxBackend::create();
    if (gpu) return std::move(*gpu);
    set_err(gpu.error().message);
    return nullptr;
  }
  if (backend_kind == 4) {
    return GpuPtxBackend::create_offline();
  }
  if (backend_kind == 1) return std::make_unique<CpuUjitBackend>(true);
  return std::make_unique<CpuUjitBackend>(false);
}

inline HardwareSpec hardware_spec_for_backend(int32_t backend_kind) {
  if (backend_kind == 3) {
    if (auto hw = GpuPtxBackend::probe_gpu(); hw) return std::move(*hw);
    return HardwareSpec::rtx_4090();
  }
  if (backend_kind == 4) return HardwareSpec::rtx_4090();
  if (backend_kind == 2) return RefInterpBackend().hardware_spec();
  return probe_cpu_hardware_spec(backend_kind == 1);
}

}  // namespace tileir::c_api_detail

}
