import std;
import tileir;

using namespace tileir;

namespace {

thread_local std::string g_last_err;

void set_err(const std::string& msg) { g_last_err = msg; }
void clear_err() { g_last_err.clear(); }

struct TirGraph { GraphBuilder gb; };
struct TirCompiledGraph { CompiledGraph cg; };
struct TirRuntime { std::unique_ptr<Runtime> rt; };

struct TirKernel {
  KernelIR ir;
  IRBuilder b;
  TirKernel(const char* name) : b(ir) { ir.name = name ? name : "kernel"; }
};

struct TirCompiledKernel {
  std::unique_ptr<IBackend> backend;
  std::unique_ptr<ICompiledKernel> kernel;
  uint64_t local_bytes = 0;
};

Shape to_shape(const int32_t* dims, int32_t rank) {
  Shape s;
  for (int32_t i = 0; i < rank && i < 4; ++i) s.push_back(dims[i]);
  return s;
}

ShapeSpec to_spec(const int32_t* max_dims, const int32_t* syms, int32_t rank) {
  ShapeSpec sp;
  for (int32_t i = 0; i < rank && i < 4; ++i) {
    sp.push_back(DimSpec{max_dims[i], syms ? syms[i] : -1});
  }
  return sp;
}

std::unique_ptr<IBackend> make_backend(int32_t backend_kind) {
  if (backend_kind == 2) return std::make_unique<RefInterpBackend>();
  return std::make_unique<CpuUjitBackend>(backend_kind == 1);
}

char* dup_str(const std::string& s) {
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (p) std::memcpy(p, s.c_str(), s.size() + 1);
  return p;
}

}  // namespace

#if defined(_WIN32) || defined(__CYGWIN__)
#define TILEIR_API __declspec(dllexport)
#else
#define TILEIR_API __attribute__((visibility("default")))
#endif

extern "C" {

TILEIR_API const char* tir_last_error() { return g_last_err.c_str(); }
TILEIR_API void tir_free_str(char* p) { std::free(p); }

// --- Graph C ABI (generic Buffers + Uniforms, zero algorithm hardcoding) ---

TILEIR_API TirGraph* tir_graph_create() { return new TirGraph(); }
TILEIR_API void tir_graph_destroy(TirGraph* g) { delete g; }

TILEIR_API int32_t tir_graph_add_uniform(TirGraph* g, const char* name) {
  return g->gb.find_or_add_uniform(name ? name : "u");
}

TILEIR_API uint32_t tir_graph_input(TirGraph* g, const char* name, const int32_t* dims,
                                    const int32_t* syms, int32_t rank) {
  return g->gb.add_input(name, to_spec(dims, syms, rank));
}

TILEIR_API uint32_t tir_graph_input_dtype(TirGraph* g, const char* name, const int32_t* dims,
                                          const int32_t* syms, int32_t rank, int32_t dtype) {
  return g->gb.add_input(name, to_spec(dims, syms, rank), static_cast<DType>(dtype));
}

TILEIR_API uint32_t tir_graph_output(TirGraph* g, const char* name, const int32_t* dims,
                                     const int32_t* syms, int32_t rank) {
  return g->gb.add_output(name, to_spec(dims, syms, rank));
}

TILEIR_API uint32_t tir_graph_output_dtype(TirGraph* g, const char* name, const int32_t* dims,
                                           const int32_t* syms, int32_t rank, int32_t dtype) {
  return g->gb.add_output(name, to_spec(dims, syms, rank), static_cast<DType>(dtype));
}

TILEIR_API uint32_t tir_graph_state(TirGraph* g, const char* name, const int32_t* dims, int32_t rank) {
  return g->gb.add_state(name, to_shape(dims, rank));
}

TILEIR_API uint32_t tir_graph_state_dtype(TirGraph* g, const char* name, const int32_t* dims,
                                          int32_t rank, int32_t dtype) {
  return g->gb.add_state(name, to_shape(dims, rank), static_cast<DType>(dtype));
}

TILEIR_API uint32_t tir_graph_temp(TirGraph* g, const char* name, const int32_t* dims,
                                   const int32_t* syms, int32_t rank) {
  return g->gb.add_temp(name, to_spec(dims, syms, rank));
}

TILEIR_API uint32_t tir_graph_temp_dtype(TirGraph* g, const char* name, const int32_t* dims,
                                         const int32_t* syms, int32_t rank, int32_t dtype) {
  return g->gb.add_temp(name, to_spec(dims, syms, rank), static_cast<DType>(dtype));
}

TILEIR_API int32_t tir_graph_tensor_dtype(TirGraph* g, uint32_t tid) {
  if (tid >= g->gb.graph().tensors.size()) return -1;
  return static_cast<int32_t>(g->gb.graph().tensors[tid].dtype);
}

TILEIR_API uint32_t tir_graph_matmul(TirGraph* g, const char* name, uint32_t a, uint32_t b,
                                     int32_t ta, int32_t tb) {
  return g->gb.matmul(name, a, b, ta != 0, tb != 0);
}

TILEIR_API uint32_t tir_graph_elem(TirGraph* g, const char* name, int32_t elem_op,
                                   const uint32_t* inputs, int32_t n_in) {
  std::vector<TensorId> ins(inputs, inputs + n_in);
  return g->gb.elem(name, static_cast<ElemOp>(elem_op), std::move(ins));
}

TILEIR_API uint32_t tir_graph_reduce(TirGraph* g, const char* name, int32_t reduce_op,
                                     uint32_t in, int32_t axis, uint32_t explicit_out) {
  return g->gb.reduce(name, static_cast<ReduceOp>(reduce_op), in, axis, explicit_out);
}

TILEIR_API uint32_t tir_graph_cast(TirGraph* g, const char* name, uint32_t in,
                                   int32_t target_dtype, uint32_t explicit_out) {
  return g->gb.cast(name, in, static_cast<DType>(target_dtype), explicit_out);
}

TILEIR_API uint32_t tir_graph_reshape(TirGraph* g, const char* name, uint32_t src,
                                      const int32_t* dims, int32_t rank) {
  return g->gb.reshape(name, src, to_shape(dims, rank));
}

TILEIR_API uint32_t tir_graph_reshape_spec(TirGraph* g, const char* name, uint32_t src,
                                           const int32_t* dims, const int32_t* syms, int32_t rank) {
  return g->gb.reshape(name, src, to_spec(dims, syms, rank));
}

TILEIR_API uint32_t tir_graph_slice(TirGraph* g, const char* name, uint32_t src,
                                    int32_t dim, int32_t start, int32_t len, int32_t len_sym_id) {
  return g->gb.slice(name, src, dim, start, len, len_sym_id);
}

TILEIR_API uint32_t tir_graph_transpose(TirGraph* g, const char* name, uint32_t in,
                                        const int32_t* perm, int32_t rank) {
  SmallVec<int32_t, 4> p;
  for (int32_t i = 0; i < rank && i < 4; ++i) p.push_back(perm[i]);
  return g->gb.transpose(name, in, p);
}

TILEIR_API uint32_t tir_graph_custom(TirGraph* g, const char* name, TirKernel* k,
                                     const uint32_t* inputs, int32_t n_in,
                                     const uint32_t* outputs, int32_t n_out,
                                     const uint32_t* mutates, int32_t n_mut,
                                     const int32_t* uniform_ids, int32_t n_uni) {
  std::vector<TensorId> ins(inputs, inputs + n_in);
  std::vector<TensorId> outs(outputs, outputs + n_out);
  std::vector<TensorId> muts(mutates, mutates + n_mut);
  std::vector<int32_t> unis(uniform_ids, uniform_ids + n_uni);
  return g->gb.add_custom(name, k->ir, std::move(ins), std::move(outs),
                          std::move(muts), std::move(unis));
}

TILEIR_API TirCompiledGraph* tir_graph_compile(TirGraph* g) {
  clear_err();
  auto res = compile_graph(g->gb.graph());
  if (!res) { set_err(res.error().str()); return nullptr; }
  return new TirCompiledGraph{std::move(*res)};
}

TILEIR_API void tir_compiled_graph_destroy(TirCompiledGraph* cg) { delete cg; }

TILEIR_API char* tir_compiled_graph_dump(TirCompiledGraph* cg, int32_t show_kernels) {
  return dup_str(dump_compiled_graph(cg->cg, show_kernels != 0));
}

TILEIR_API uint64_t tir_compiled_graph_temp_bytes(TirCompiledGraph* cg) {
  return cg->cg.memory_plan.temp_arena_bytes;
}

TILEIR_API uint64_t tir_compiled_graph_state_bytes(TirCompiledGraph* cg) {
  return cg->cg.memory_plan.state_slab_bytes;
}

// --- Backend-agnostic Runtime C ABI ---

TILEIR_API TirRuntime* tir_runtime_create(TirCompiledGraph* cg, int32_t backend_kind, uint32_t io_slots) {
  clear_err();
  auto res = Runtime::create(cg->cg, make_backend(backend_kind), io_slots);
  if (!res) { set_err(res.error().str()); return nullptr; }
  return new TirRuntime{std::move(*res)};
}

TILEIR_API void tir_runtime_destroy(TirRuntime* rt) { delete rt; }

TILEIR_API float* tir_runtime_input_ptr(TirRuntime* rt, const char* name, uint32_t slot) {
  return rt->rt->input_ptr(name, slot);
}

TILEIR_API const float* tir_runtime_output_ptr(TirRuntime* rt, const char* name, uint32_t slot) {
  return rt->rt->output_ptr(name, slot);
}

TILEIR_API void* tir_runtime_input_data(TirRuntime* rt, const char* name, uint32_t slot) {
  return rt->rt->input_data(name, slot);
}

TILEIR_API const void* tir_runtime_output_data(TirRuntime* rt, const char* name, uint32_t slot) {
  return rt->rt->output_data(name, slot);
}

TILEIR_API int32_t tir_runtime_import_state(TirRuntime* rt, const char* name, const float* src) {
  clear_err();
  auto r = rt->rt->import_state(name, src);
  if (!r) { set_err(r.error().str()); return -1; }
  return 0;
}

TILEIR_API int32_t tir_runtime_export_state(TirRuntime* rt, const char* name, float* dst) {
  clear_err();
  auto r = rt->rt->export_state(name, dst);
  if (!r) { set_err(r.error().str()); return -1; }
  return 0;
}

TILEIR_API void tir_runtime_run(TirRuntime* rt, uint32_t slot, const float* uniforms, int32_t n_uniforms) {
  std::span<const float> u = (uniforms && n_uniforms > 0)
                                 ? std::span<const float>(uniforms, static_cast<size_t>(n_uniforms))
                                 : std::span<const float>{};
  rt->rt->run(slot, u);
}

// --- Direct KernelIR Builder + Parser + PassManager + Execution C ABI ---

TILEIR_API TirKernel* tir_kernel_create(const char* name) { return new TirKernel(name); }
TILEIR_API void tir_kernel_destroy(TirKernel* k) { delete k; }

TILEIR_API TirKernel* tir_kernel_parse(const char* text) {
  clear_err();
  auto res = parse_ir(text ? text : "");
  if (!res) { set_err(res.error().str()); return nullptr; }
  auto* k = new TirKernel(res->name.c_str());
  k->ir = std::move(*res);
  return k;
}

TILEIR_API char* tir_kernel_dump(TirKernel* k) { return dup_str(dump_ir(k->ir)); }

TILEIR_API int32_t tir_kernel_run_default_passes(TirKernel* k) {
  clear_err();
  PassManager pm = PassManager::default_pipeline();
  auto r = pm.run(k->ir);
  if (!r) { set_err(r.error().str()); return -1; }
  return 0;
}

TILEIR_API uint32_t tir_kernel_add_param(TirKernel* k, const char* name, const int32_t* dims, int32_t rank,
                                         int32_t dtype, int32_t is_write) {
  return k->b.add_param(name, to_shape(dims, rank), static_cast<DType>(dtype), is_write != 0);
}

TILEIR_API int32_t tir_kernel_add_scalar(TirKernel* k, const char* name) {
  return k->b.add_scalar(name);
}

TILEIR_API void tir_kernel_begin_map(TirKernel* k, const int32_t* max_dims, const int32_t* syms,
                                     int32_t rank, int32_t scope) {
  k->b.begin_map(to_spec(max_dims, syms, rank), static_cast<Scope>(scope));
}
TILEIR_API void tir_kernel_end_map(TirKernel* k) { k->b.end_map(); }

TILEIR_API void tir_kernel_begin_for(TirKernel* k, int32_t lb, int32_t ub, int32_t step,
                                     const uint32_t* init_args, int32_t n_init,
                                     uint32_t* out_iter, uint32_t* out_res) {
  SmallVec<ValId, 4> inits;
  for (int32_t i = 0; i < n_init; ++i) inits.push_back(init_args[i]);
  ForHandle fh = k->b.begin_for(lb, ub, step, inits);
  for (int32_t i = 0; i < n_init; ++i) {
    out_iter[i] = fh.iter_args[i];
    out_res[i] = fh.outputs[i];
  }
}

TILEIR_API void tir_kernel_yield(TirKernel* k, const uint32_t* vals, int32_t n) {
  SmallVec<ValId, 4> vs;
  for (int32_t i = 0; i < n; ++i) vs.push_back(vals[i]);
  k->b.emit_yield(vs);
}
TILEIR_API void tir_kernel_end_for(TirKernel* k) { k->b.end_for(); }
TILEIR_API void tir_kernel_barrier(TirKernel* k, int32_t scope) { k->b.emit_barrier(static_cast<Scope>(scope)); }
TILEIR_API uint32_t tir_kernel_index(TirKernel* k, int32_t dim) { return k->b.emit_index(dim); }
TILEIR_API uint32_t tir_kernel_const_f32(TirKernel* k, float v) { return k->b.emit_const_f32(v); }
TILEIR_API uint32_t tir_kernel_const_f32_tile(TirKernel* k, float v, int32_t tm, int32_t tn) {
  return k->b.emit_const_f32_tile(v, Shape{tm, tn});
}
TILEIR_API uint32_t tir_kernel_scalar_f32(TirKernel* k, int32_t sid) { return k->b.emit_scalar_f32(sid); }
TILEIR_API uint32_t tir_kernel_const_i32(TirKernel* k, int32_t v) { return k->b.emit_const_i32(v); }
TILEIR_API uint32_t tir_kernel_scalar_i32(TirKernel* k, int32_t sid) { return k->b.emit_scalar_i32(sid); }

TILEIR_API uint32_t tir_kernel_load(TirKernel* k, uint32_t pid, const int32_t* strides, int32_t rank) {
  return k->b.emit_load(pid, to_shape(strides, rank));
}
TILEIR_API uint32_t tir_kernel_load_tile(TirKernel* k, uint32_t pid, uint32_t off,
                                         int32_t tm, int32_t tn, int32_t sr, int32_t sc) {
  return k->b.emit_load_tile(pid, off, Shape{tm, tn}, {sr, sc});
}
TILEIR_API uint32_t tir_kernel_load_tile_2d(TirKernel* k, uint32_t pid, uint32_t off,
                                            int32_t tm, int32_t tn, int32_t sr, int32_t sc,
                                            uint32_t cr, uint32_t cc, uint32_t br, uint32_t bc,
                                            uint32_t pad) {
  return k->b.emit_load_tile_2d(pid, off, Shape{tm, tn}, {sr, sc}, cr, cc, br, bc, pad);
}

TILEIR_API void tir_kernel_store(TirKernel* k, uint32_t pid, uint32_t val, const int32_t* strides, int32_t rank) {
  k->b.emit_store(pid, val, to_shape(strides, rank));
}
TILEIR_API void tir_kernel_store_tile(TirKernel* k, uint32_t pid, uint32_t off, uint32_t val,
                                      int32_t tm, int32_t tn, int32_t sr, int32_t sc) {
  k->b.emit_store_tile(pid, off, val, Shape{tm, tn}, {sr, sc});
}
TILEIR_API void tir_kernel_store_tile_2d(TirKernel* k, uint32_t pid, uint32_t off, uint32_t val,
                                         int32_t tm, int32_t tn, int32_t sr, int32_t sc,
                                         uint32_t cr, uint32_t cc, uint32_t br, uint32_t bc) {
  k->b.emit_store_tile_2d(pid, off, val, Shape{tm, tn}, {sr, sc}, cr, cc, br, bc);
}

TILEIR_API uint32_t tir_kernel_elem(TirKernel* k, int32_t op, uint32_t a, uint32_t b, uint32_t c) {
  return k->b.emit_elem(static_cast<ElemOp>(op), a, b, c);
}
TILEIR_API uint32_t tir_kernel_int_elem(TirKernel* k, int32_t op, uint32_t a, uint32_t b) {
  return k->b.emit_int_elem(static_cast<IntOp>(op), a, b);
}
TILEIR_API uint32_t tir_kernel_reduce(TirKernel* k, int32_t op, uint32_t a, int32_t axis) {
  return k->b.emit_tile_reduce(static_cast<ReduceOp>(op), a, axis);
}
TILEIR_API uint32_t tir_kernel_dot(TirKernel* k, uint32_t a, uint32_t b, uint32_t acc,
                                   int32_t ta, int32_t tb) {
  return k->b.emit_tile_dot(a, b, acc, ta != 0, tb != 0);
}
TILEIR_API uint32_t tir_kernel_exp_f32(TirKernel* k, uint32_t x) { return ops::exp_f32(k->b, x); }
TILEIR_API uint32_t tir_kernel_log_f32(TirKernel* k, uint32_t x) { return ops::log_f32(k->b, x); }
TILEIR_API uint32_t tir_kernel_sin_f32(TirKernel* k, uint32_t x) { return ops::sin_f32(k->b, x); }
TILEIR_API uint32_t tir_kernel_cos_f32(TirKernel* k, uint32_t x) { return ops::cos_f32(k->b, x); }
TILEIR_API uint32_t tir_kernel_load_at(TirKernel* k, uint32_t pid, uint32_t off,
                                       uint32_t mask, uint32_t pad) {
  return k->b.emit_load_at(pid, off, mask, pad);
}
TILEIR_API void tir_kernel_store_at(TirKernel* k, uint32_t pid, uint32_t off,
                                    uint32_t val, uint32_t mask) {
  k->b.emit_store_at(pid, off, val, mask);
}
TILEIR_API void tir_kernel_atomic_add(TirKernel* k, uint32_t pid, uint32_t off,
                                      uint32_t val, uint32_t mask) {
  k->b.emit_atomic_add(pid, off, val, mask);
}
TILEIR_API uint32_t tir_kernel_cast(TirKernel* k, int32_t cast_op, uint32_t a) {
  return k->b.emit_cast(static_cast<CastOp>(cast_op), a);
}

TILEIR_API TirCompiledKernel* tir_kernel_compile(TirKernel* k, int32_t backend_kind) {
  clear_err();
  auto be = make_backend(backend_kind);
  auto res = be->compile(k->ir);
  if (!res) { set_err(res.error().str()); return nullptr; }
  return new TirCompiledKernel{std::move(be), std::move(*res), k->ir.local_bytes};
}

TILEIR_API void tir_compiled_kernel_destroy(TirCompiledKernel* ck) { delete ck; }

TILEIR_API void tir_compiled_kernel_run(TirCompiledKernel* ck, void** bufs, const float* scalars) {
  std::vector<uint8_t> scratch(ck->local_bytes);
  ck->kernel->invoke(bufs, scalars, scratch.empty() ? nullptr : scratch.data());
}

}  // extern "C"
