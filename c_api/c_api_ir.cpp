import std;
import tileir.c_api.internal;

using namespace tileir;
using namespace tileir::c_api_detail;

extern "C" {

TirKernel* tir_kernel_create(const char* name) { return new TirKernel(name ? name : "kernel"); }
void tir_kernel_destroy(TirKernel* k) { delete k; }

TirKernel* tir_kernel_parse(const char* text) {
  clear_err();
  auto res = parse_ir(text ? std::string_view(text) : std::string_view{});
  if (!res) {
    set_err(res.error().message);
    return nullptr;
  }
  return new TirKernel(std::move(*res));
}

char* tir_kernel_dump(TirKernel* k) { return dup_str(dump_ir(k->ir)); }

int32_t tir_kernel_run_default_passes(TirKernel* k) {
  clear_err();
  auto res = PassManager::default_pipeline().run(k->ir);
  if (!res) {
    set_err(res.error().message);
    return 1;
  }
  return 0;
}

uint32_t tir_kernel_add_param(TirKernel* k, const char* name, const int32_t* dims,
                              int32_t rank, int32_t dtype, int32_t is_write) {
  DType mem_dt = static_cast<DType>(dtype);
  DType comp_dt = DTypePolicy::compute_dtype(mem_dt);
  return k->builder.add_param(name, to_shape(dims, rank), comp_dt, is_write != 0, mem_dt,
                              comp_dt != mem_dt);
}

int32_t tir_kernel_add_scalar(TirKernel* k, const char* name) {
  return k->builder.add_scalar(name ? name : "");
}

void tir_kernel_begin_map(TirKernel* k, const int32_t* max_dims, const int32_t* syms,
                          int32_t rank, int32_t scope) {
  k->builder.begin_map(to_spec(max_dims, syms, rank), static_cast<Scope>(scope));
}

void tir_kernel_end_map(TirKernel* k) { k->builder.end_map(); }

void tir_kernel_begin_for(TirKernel* k, int32_t lb, int32_t ub, int32_t step,
                          const uint32_t* init_args, int32_t n_init,
                          uint32_t* out_iter, uint32_t* out_res) {
  SmallVec<ValId, 4> inits;
  for (int32_t i = 0; i < n_init; ++i) inits.push_back(init_args[i]);
  ForHandle h = k->builder.begin_for(lb, ub, step, inits);
  for (int32_t i = 0; i < n_init; ++i) {
    if (out_iter) out_iter[i] = h.iter_args[i];
    if (out_res) out_res[i] = h.outputs[i];
  }
}

void tir_kernel_yield(TirKernel* k, const uint32_t* vals, int32_t n) {
  SmallVec<ValId, 4> vs;
  for (int32_t i = 0; i < n; ++i) vs.push_back(vals[i]);
  k->builder.emit_yield(vs);
}

void tir_kernel_end_for(TirKernel* k) { k->builder.end_for(); }
void tir_kernel_barrier(TirKernel* k, int32_t scope) {
  k->builder.emit_barrier(static_cast<Scope>(scope));
}

uint32_t tir_kernel_index(TirKernel* k, int32_t dim) { return k->builder.emit_index(dim); }
uint32_t tir_kernel_const_f32(TirKernel* k, float v) { return k->builder.emit_const_f32(v); }
uint32_t tir_kernel_const_f32_tile(TirKernel* k, float v, int32_t tm, int32_t tn) {
  return k->builder.emit_const_f32_tile(v, Shape{tm, tn});
}
uint32_t tir_kernel_scalar_f32(TirKernel* k, int32_t sid) { return k->builder.emit_scalar_f32(sid); }
uint32_t tir_kernel_const_i32(TirKernel* k, int32_t v) { return k->builder.emit_const_i32(v); }
uint32_t tir_kernel_iota_tile_2d(TirKernel* k, int32_t tm, int32_t tn,
                                 int32_t step_r, int32_t step_c, int32_t base) {
  return k->builder.emit_iota_tile_2d(Shape{tm, tn}, step_r, step_c, base);
}
uint32_t tir_kernel_scalar_i32(TirKernel* k, int32_t sid) { return k->builder.emit_scalar_i32(sid); }

uint32_t tir_kernel_load(TirKernel* k, uint32_t pid, const int32_t* strides, int32_t rank) {
  Strides st;
  for (int32_t i = 0; i < rank; ++i) st.push_back(strides[i]);
  return k->builder.emit_load(pid, st);
}

uint32_t tir_kernel_load_tile(TirKernel* k, uint32_t pid, uint32_t off, int32_t tm, int32_t tn,
                              int32_t sr, int32_t sc) {
  return k->builder.emit_load_tile(pid, off, Shape{tm, tn}, {sr, sc});
}

uint32_t tir_kernel_load_tile_2d(TirKernel* k, uint32_t pid, uint32_t off, int32_t tm, int32_t tn,
                                 int32_t sr, int32_t sc, uint32_t cr, uint32_t cc, uint32_t br,
                                 uint32_t bc, uint32_t pad) {
  return k->builder.emit_load_tile_2d(pid, off, Shape{tm, tn}, {sr, sc}, cr, cc, br, bc, pad);
}

void tir_kernel_store(TirKernel* k, uint32_t pid, uint32_t val, const int32_t* strides, int32_t rank) {
  Strides st;
  for (int32_t i = 0; i < rank; ++i) st.push_back(strides[i]);
  k->builder.emit_store(pid, val, st);
}

void tir_kernel_store_tile(TirKernel* k, uint32_t pid, uint32_t off, uint32_t val, int32_t tm,
                           int32_t tn, int32_t sr, int32_t sc) {
  k->builder.emit_store_tile(pid, off, val, Shape{tm, tn}, {sr, sc});
}

void tir_kernel_store_tile_2d(TirKernel* k, uint32_t pid, uint32_t off, uint32_t val, int32_t tm,
                              int32_t tn, int32_t sr, int32_t sc, uint32_t cr, uint32_t cc,
                              uint32_t br, uint32_t bc) {
  k->builder.emit_store_tile_2d(pid, off, val, Shape{tm, tn}, {sr, sc}, cr, cc, br, bc);
}

uint32_t tir_kernel_elem(TirKernel* k, int32_t op, uint32_t a, uint32_t b, uint32_t c) {
  return k->builder.emit_elem(static_cast<ElemOp>(op), a, b, c);
}
uint32_t tir_kernel_int_elem(TirKernel* k, int32_t op, uint32_t a, uint32_t b) {
  return k->builder.emit_int_elem(static_cast<IntOp>(op), a, b);
}
uint32_t tir_kernel_reduce(TirKernel* k, int32_t op, uint32_t a, int32_t axis) {
  return k->builder.emit_tile_reduce(static_cast<ReduceOp>(op), a, axis);
}
uint32_t tir_kernel_dot(TirKernel* k, uint32_t a, uint32_t b, uint32_t acc, int32_t ta, int32_t tb) {
  return k->builder.emit_tile_dot(a, b, acc, ta != 0, tb != 0);
}
uint32_t tir_kernel_exp_f32(TirKernel* k, uint32_t x) { return ops::exp_f32(k->builder, x); }
uint32_t tir_kernel_log_f32(TirKernel* k, uint32_t x) { return ops::log_f32(k->builder, x); }
uint32_t tir_kernel_sin_f32(TirKernel* k, uint32_t x) { return ops::sin_f32(k->builder, x); }
uint32_t tir_kernel_cos_f32(TirKernel* k, uint32_t x) { return ops::cos_f32(k->builder, x); }
uint32_t tir_kernel_load_at(TirKernel* k, uint32_t pid, uint32_t off, uint32_t mask, uint32_t pad) {
  return k->builder.emit_load_at(pid, off, mask, pad);
}
void tir_kernel_store_at(TirKernel* k, uint32_t pid, uint32_t off, uint32_t val, uint32_t mask) {
  k->builder.emit_store_at(pid, off, val, mask);
}
void tir_kernel_atomic_add(TirKernel* k, uint32_t pid, uint32_t off, uint32_t val, uint32_t mask) {
  k->builder.emit_atomic_add(pid, off, val, mask);
}
uint32_t tir_kernel_cast(TirKernel* k, int32_t cast_op, uint32_t a) {
  return k->builder.emit_cast(static_cast<CastOp>(cast_op), a);
}

TirCompiledKernel* tir_kernel_compile(TirKernel* k, int32_t backend_kind) {
  clear_err();
  auto be = make_backend(backend_kind);
  if (!be) return nullptr;
  auto ck = be->compile(k->ir);
  if (!ck) {
    set_err(ck.error().message);
    return nullptr;
  }
  return new TirCompiledKernel{std::move(be), std::move(*ck)};
}

void tir_compiled_kernel_destroy(TirCompiledKernel* ck) { delete ck; }

void tir_compiled_kernel_run(TirCompiledKernel* ck, void** bufs, const float* scalars) {
  ck->backend->launch(*ck->kernel, bufs, scalars);
}

}  // extern "C"
