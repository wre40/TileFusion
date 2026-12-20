#pragma once

#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(TILEIR_STATIC)
#define TILEIR_API
#elif defined(TILEIR_EXPORTS)
#define TILEIR_API __declspec(dllexport)
#else
#define TILEIR_API __declspec(dllimport)
#endif
#else
#define TILEIR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TirGraph TirGraph;
typedef struct TirCompiledGraph TirCompiledGraph;
typedef struct TirRuntime TirRuntime;
typedef struct TirKernel TirKernel;
typedef struct TirCompiledKernel TirCompiledKernel;
typedef struct TirTape TirTape;

TILEIR_API const char* tir_last_error(void);
TILEIR_API void tir_free_str(char* p);

// Graph C ABI
TILEIR_API TirGraph* tir_graph_create(void);
TILEIR_API void tir_graph_destroy(TirGraph* g);
TILEIR_API int32_t tir_graph_add_uniform(TirGraph* g, const char* name);

TILEIR_API uint32_t tir_graph_input(TirGraph* g, const char* name, const int32_t* dims,
                                    const int32_t* syms, int32_t rank, int32_t dtype);
TILEIR_API uint32_t tir_graph_output(TirGraph* g, const char* name, const int32_t* dims,
                                     const int32_t* syms, int32_t rank, int32_t dtype);
TILEIR_API uint32_t tir_graph_state(TirGraph* g, const char* name, const int32_t* dims,
                                    int32_t rank, int32_t dtype);
TILEIR_API uint32_t tir_graph_temp(TirGraph* g, const char* name, const int32_t* dims,
                                   const int32_t* syms, int32_t rank, int32_t dtype);
TILEIR_API int32_t tir_graph_tensor_dtype(TirGraph* g, uint32_t tid);
TILEIR_API int32_t tir_graph_tensor_shape(TirGraph* g, uint32_t tid, int32_t* out_dims);

TILEIR_API uint32_t tir_graph_matmul(TirGraph* g, const char* name, uint32_t a, uint32_t b,
                                     int32_t ta, int32_t tb);
TILEIR_API uint32_t tir_graph_elem(TirGraph* g, const char* name, int32_t elem_op,
                                   const uint32_t* inputs, int32_t n_in);
TILEIR_API uint32_t tir_graph_reduce(TirGraph* g, const char* name, int32_t reduce_op,
                                     uint32_t in, int32_t axis, uint32_t explicit_out);
TILEIR_API uint32_t tir_graph_cast(TirGraph* g, const char* name, uint32_t in,
                                   int32_t target_dtype, uint32_t explicit_out);
TILEIR_API uint32_t tir_graph_reshape(TirGraph* g, const char* name, uint32_t src,
                                      const int32_t* dims, const int32_t* syms, int32_t rank);
TILEIR_API uint32_t tir_graph_slice(TirGraph* g, const char* name, uint32_t src,
                                    int32_t dim, int32_t start, int32_t len, int32_t len_sym_id);
TILEIR_API uint32_t tir_graph_transpose(TirGraph* g, const char* name, uint32_t in,
                                        const int32_t* perm, int32_t rank);
TILEIR_API uint32_t tir_graph_custom(TirGraph* g, const char* name, TirKernel* k,
                                     const uint32_t* inputs, int32_t n_in,
                                     const uint32_t* outputs, int32_t n_out,
                                     const uint32_t* mutates, int32_t n_mut,
                                     const int32_t* uniform_ids, int32_t n_uni);

TILEIR_API TirCompiledGraph* tir_graph_compile(TirGraph* g);
TILEIR_API TirCompiledGraph* tir_graph_compile_for(TirGraph* g, int32_t backend_kind);
TILEIR_API int32_t tir_cuda_available(void);
TILEIR_API void tir_compiled_graph_destroy(TirCompiledGraph* cg);
TILEIR_API char* tir_compiled_graph_dump(TirCompiledGraph* cg, int32_t show_kernels);
TILEIR_API uint64_t tir_compiled_graph_temp_bytes(TirCompiledGraph* cg);
TILEIR_API uint64_t tir_compiled_graph_state_bytes(TirCompiledGraph* cg);

// NN Ops C ABI (backed by C++ tileir::nn)
TILEIR_API void tir_nn_adamw_uniforms(TirGraph* g, int32_t out_ids[9]);
TILEIR_API void tir_nn_adamw_update(TirGraph* g, const char* name, uint32_t param, uint32_t grad,
                                    uint32_t m, uint32_t v, const int32_t uni_ids[9]);
TILEIR_API uint32_t tir_nn_scale(TirGraph* g, const char* name, uint32_t x, float factor);
TILEIR_API uint32_t tir_nn_exp(TirGraph* g, const char* name, uint32_t x);
TILEIR_API uint32_t tir_nn_bias_add(TirGraph* g, const char* name, uint32_t x, uint32_t bias);
TILEIR_API uint32_t tir_nn_relu(TirGraph* g, const char* name, uint32_t x);
TILEIR_API uint32_t tir_nn_relu_grad(TirGraph* g, const char* name, uint32_t z, uint32_t dy);
TILEIR_API uint32_t tir_nn_silu(TirGraph* g, const char* name, uint32_t x);
TILEIR_API uint32_t tir_nn_silu_grad(TirGraph* g, const char* name, uint32_t x, uint32_t dy);
TILEIR_API uint32_t tir_nn_embedding(TirGraph* g, const char* name, uint32_t table, uint32_t indices);
TILEIR_API uint32_t tir_nn_embedding_grad(TirGraph* g, const char* name, uint32_t dy,
                                          uint32_t indices, int32_t vocab_size);
TILEIR_API void tir_nn_rmsnorm(TirGraph* g, const char* name, uint32_t x, uint32_t weight,
                               float eps, uint32_t* out_y, uint32_t* out_inv_rms);
TILEIR_API void tir_nn_rmsnorm_grad(TirGraph* g, const char* name, uint32_t x, uint32_t weight,
                                    uint32_t inv_rms_2d, uint32_t dy, uint32_t* out_dx,
                                    uint32_t* out_dw);
TILEIR_API uint32_t tir_nn_causal_softmax(TirGraph* g, const char* name, uint32_t scores,
                                          float scale_factor);
TILEIR_API uint32_t tir_nn_causal_softmax_grad(TirGraph* g, const char* name, uint32_t probs,
                                               uint32_t dy, float scale_factor);
TILEIR_API void tir_nn_cross_entropy_loss(TirGraph* g, const char* name, uint32_t logits,
                                          uint32_t targets, uint32_t loss_out,
                                          uint32_t* out_loss, uint32_t* out_probs);
TILEIR_API uint32_t tir_nn_cross_entropy_grad(TirGraph* g, const char* name, uint32_t probs,
                                              uint32_t targets, const int32_t* orig_dims,
                                              int32_t orig_rank);
TILEIR_API uint32_t tir_nn_mse_loss(TirGraph* g, const char* name, uint32_t pred, uint32_t target,
                                    uint32_t loss_out);
TILEIR_API uint32_t tir_nn_mse_grad(TirGraph* g, const char* name, uint32_t pred, uint32_t target);
TILEIR_API void tir_nn_rope_sincos_table(TirGraph* g, const char* name, int32_t max_seq,
                                         int32_t head_dim, float theta, uint32_t* out_cos,
                                         uint32_t* out_sin);
TILEIR_API uint32_t tir_nn_rope(TirGraph* g, const char* name, uint32_t x, uint32_t cos_tbl,
                                uint32_t sin_tbl, int32_t pos_offset_uid, int32_t t_sym_uid,
                                int32_t inverse);

// Autograd Tape C ABI (backed by C++ tileir::autograd::Tape)
TILEIR_API TirTape* tir_tape_create(TirGraph* g);
TILEIR_API void tir_tape_destroy(TirTape* t);
TILEIR_API void tir_tape_set_amp_dtype(TirTape* t, int32_t dtype);
TILEIR_API uint32_t tir_tape_make_var(TirTape* t, uint32_t tid, int32_t requires_grad);
TILEIR_API uint32_t tir_tape_tensor(TirTape* t, uint32_t vid);
TILEIR_API uint32_t tir_tape_grad(TirTape* t, uint32_t vid);
TILEIR_API int32_t tir_tape_requires_grad(TirTape* t, uint32_t vid);
TILEIR_API void tir_tape_backward(TirTape* t, uint32_t root, uint32_t root_grad);
TILEIR_API uint32_t tir_tape_cast(TirTape* t, uint32_t x, int32_t target_dtype, const char* name);
TILEIR_API uint32_t tir_tape_reshape(TirTape* t, uint32_t x, const int32_t* dims, int32_t rank,
                                     const char* name);
TILEIR_API uint32_t tir_tape_transpose(TirTape* t, uint32_t x, const int32_t* perm, int32_t rank,
                                       const char* name);
TILEIR_API uint32_t tir_tape_matmul(TirTape* t, uint32_t a, uint32_t b, int32_t ta, int32_t tb,
                                    const char* name);
TILEIR_API uint32_t tir_tape_bias_add(TirTape* t, uint32_t x, uint32_t bias, const char* name);
TILEIR_API uint32_t tir_tape_add(TirTape* t, uint32_t a, uint32_t b, const char* name);
TILEIR_API uint32_t tir_tape_mul(TirTape* t, uint32_t a, uint32_t b, const char* name);
TILEIR_API uint32_t tir_tape_relu(TirTape* t, uint32_t x, const char* name);
TILEIR_API uint32_t tir_tape_silu(TirTape* t, uint32_t x, const char* name);
TILEIR_API uint32_t tir_tape_embedding(TirTape* t, uint32_t table, uint32_t indices, const char* name);
TILEIR_API uint32_t tir_tape_rmsnorm(TirTape* t, uint32_t x, uint32_t weight, float eps,
                                     const char* name);
TILEIR_API uint32_t tir_tape_causal_softmax(TirTape* t, uint32_t scores, float scale_factor,
                                            const char* name);
TILEIR_API uint32_t tir_tape_cross_entropy_loss(TirTape* t, uint32_t logits, uint32_t targets,
                                                uint32_t loss_out, const char* name);
TILEIR_API uint32_t tir_tape_mse_loss(TirTape* t, uint32_t pred, uint32_t target, uint32_t loss_out,
                                      const char* name);
TILEIR_API uint32_t tir_tape_rope(TirTape* t, uint32_t x, uint32_t cos_tbl, uint32_t sin_tbl,
                                  int32_t pos_offset_uid, int32_t t_sym_uid, const char* name);
TILEIR_API uint32_t tir_tape_slice(TirTape* t, uint32_t x, int32_t axis, int32_t start,
                                   int32_t length, const char* name);
TILEIR_API uint32_t tir_tape_concat(TirTape* t, const uint32_t* inputs, int32_t n_inputs,
                                    int32_t axis, const char* name);
TILEIR_API uint32_t tir_tape_sub(TirTape* t, uint32_t a, uint32_t b, const char* name);
TILEIR_API uint32_t tir_tape_div(TirTape* t, uint32_t a, uint32_t b, const char* name);
TILEIR_API uint32_t tir_tape_neg(TirTape* t, uint32_t x, const char* name);
TILEIR_API uint32_t tir_tape_abs(TirTape* t, uint32_t x, const char* name);
TILEIR_API uint32_t tir_tape_scale(TirTape* t, uint32_t x, float factor, const char* name);
TILEIR_API uint32_t tir_tape_exp(TirTape* t, uint32_t x, const char* name);
TILEIR_API uint32_t tir_tape_log(TirTape* t, uint32_t x, const char* name);
TILEIR_API uint32_t tir_tape_sqrt(TirTape* t, uint32_t x, const char* name);
TILEIR_API uint32_t tir_tape_pow(TirTape* t, uint32_t x, float exponent, const char* name);
TILEIR_API uint32_t tir_tape_clamp(TirTape* t, uint32_t x, float min_val, float max_val,
                                   const char* name);
TILEIR_API uint32_t tir_tape_leaky_relu(TirTape* t, uint32_t x, float negative_slope,
                                        const char* name);
TILEIR_API uint32_t tir_tape_sigmoid(TirTape* t, uint32_t x, const char* name);
TILEIR_API uint32_t tir_tape_tanh(TirTape* t, uint32_t x, const char* name);
TILEIR_API uint32_t tir_tape_gelu(TirTape* t, uint32_t x, const char* name);
TILEIR_API uint32_t tir_tape_sum(TirTape* t, uint32_t x, int32_t axis, int32_t keepdim,
                                 const char* name);
TILEIR_API uint32_t tir_tape_mean(TirTape* t, uint32_t x, int32_t axis, int32_t keepdim,
                                  const char* name);
TILEIR_API uint32_t tir_tape_max(TirTape* t, uint32_t x, int32_t axis, int32_t keepdim,
                                 const char* name);
TILEIR_API uint32_t tir_tape_layernorm(TirTape* t, uint32_t x, uint32_t weight, uint32_t bias,
                                       float eps, const char* name);
TILEIR_API uint32_t tir_tape_softmax(TirTape* t, uint32_t x, int32_t axis, const char* name);
TILEIR_API uint32_t tir_tape_log_softmax(TirTape* t, uint32_t x, int32_t axis, const char* name);
TILEIR_API uint32_t tir_tape_bce_with_logits_loss(TirTape* t, uint32_t logits, uint32_t targets,
                                                  uint32_t loss_out, const char* name);
TILEIR_API uint32_t tir_tape_gather(TirTape* t, uint32_t x, int32_t axis, uint32_t index,
                                    const char* name);
TILEIR_API uint32_t tir_tape_scatter_add(TirTape* t, uint32_t src, int32_t axis, uint32_t index,
                                         uint32_t values, const char* name);
TILEIR_API uint32_t tir_tape_scatter_reduce(TirTape* t, uint32_t src, int32_t axis, uint32_t index,
                                            uint32_t values, int32_t atomic_op, const char* name);
TILEIR_API uint32_t tir_tape_maxpool2d(TirTape* t, uint32_t x, int32_t kh, int32_t kw,
                                       int32_t stride_h, int32_t stride_w,
                                       int32_t pad_h, int32_t pad_w, const char* name);
TILEIR_API uint32_t tir_tape_avgpool2d(TirTape* t, uint32_t x, int32_t kh, int32_t kw,
                                       int32_t stride_h, int32_t stride_w,
                                       int32_t pad_h, int32_t pad_w, int32_t count_include_pad,
                                       const char* name);

// Runtime C ABI
TILEIR_API TirRuntime* tir_runtime_create(TirCompiledGraph* cg, int32_t backend_kind,
                                          uint32_t io_slots);
TILEIR_API void tir_runtime_destroy(TirRuntime* rt);
TILEIR_API void* tir_runtime_input_data(TirRuntime* rt, const char* name, uint32_t slot);
TILEIR_API const void* tir_runtime_output_data(TirRuntime* rt, const char* name, uint32_t slot);
TILEIR_API int32_t tir_runtime_import_state(TirRuntime* rt, const char* name, const float* src);
TILEIR_API int32_t tir_runtime_export_state(TirRuntime* rt, const char* name, float* dst);
TILEIR_API void tir_runtime_run(TirRuntime* rt, uint32_t slot, const float* uniforms,
                                int32_t n_uniforms);

// KernelIR C ABI
TILEIR_API TirKernel* tir_kernel_create(const char* name);
TILEIR_API void tir_kernel_destroy(TirKernel* k);
TILEIR_API TirKernel* tir_kernel_parse(const char* text);
TILEIR_API char* tir_kernel_dump(TirKernel* k);
TILEIR_API int32_t tir_kernel_run_default_passes(TirKernel* k);
TILEIR_API uint32_t tir_kernel_add_param(TirKernel* k, const char* name, const int32_t* dims,
                                         int32_t rank, int32_t dtype, int32_t is_write);
TILEIR_API int32_t tir_kernel_add_scalar(TirKernel* k, const char* name);
TILEIR_API void tir_kernel_begin_map(TirKernel* k, const int32_t* max_dims, const int32_t* syms,
                                     int32_t rank, int32_t scope);
TILEIR_API void tir_kernel_end_map(TirKernel* k);
TILEIR_API void tir_kernel_begin_for(TirKernel* k, int32_t lb, int32_t ub, int32_t step,
                                     const uint32_t* init_args, int32_t n_init,
                                     uint32_t* out_iter, uint32_t* out_res);
TILEIR_API void tir_kernel_yield(TirKernel* k, const uint32_t* vals, int32_t n);
TILEIR_API void tir_kernel_end_for(TirKernel* k);
TILEIR_API void tir_kernel_barrier(TirKernel* k, int32_t scope);
TILEIR_API uint32_t tir_kernel_index(TirKernel* k, int32_t dim);
TILEIR_API uint32_t tir_kernel_const_f32(TirKernel* k, float v);
TILEIR_API uint32_t tir_kernel_const_f32_tile(TirKernel* k, float v, int32_t tm, int32_t tn);
TILEIR_API uint32_t tir_kernel_scalar_f32(TirKernel* k, int32_t sid);
TILEIR_API uint32_t tir_kernel_const_i32(TirKernel* k, int32_t v);
TILEIR_API uint32_t tir_kernel_iota_tile_2d(TirKernel* k, int32_t tm, int32_t tn,
                                            int32_t step_r, int32_t step_c, int32_t base);
TILEIR_API uint32_t tir_kernel_scalar_i32(TirKernel* k, int32_t sid);
TILEIR_API uint32_t tir_kernel_load(TirKernel* k, uint32_t pid, const int32_t* strides,
                                    int32_t rank);
TILEIR_API uint32_t tir_kernel_load_tile(TirKernel* k, uint32_t pid, uint32_t off, int32_t tm,
                                         int32_t tn, int32_t sr, int32_t sc);
TILEIR_API uint32_t tir_kernel_load_tile_2d(TirKernel* k, uint32_t pid, uint32_t off, int32_t tm,
                                            int32_t tn, int32_t sr, int32_t sc, uint32_t cr,
                                            uint32_t cc, uint32_t br, uint32_t bc, uint32_t pad);
TILEIR_API void tir_kernel_store(TirKernel* k, uint32_t pid, uint32_t val, const int32_t* strides,
                                 int32_t rank);
TILEIR_API void tir_kernel_store_tile(TirKernel* k, uint32_t pid, uint32_t off, uint32_t val,
                                      int32_t tm, int32_t tn, int32_t sr, int32_t sc);
TILEIR_API void tir_kernel_store_tile_2d(TirKernel* k, uint32_t pid, uint32_t off, uint32_t val,
                                         int32_t tm, int32_t tn, int32_t sr, int32_t sc,
                                         uint32_t cr, uint32_t cc, uint32_t br, uint32_t bc);
TILEIR_API uint32_t tir_kernel_elem(TirKernel* k, int32_t op, uint32_t a, uint32_t b, uint32_t c);
TILEIR_API uint32_t tir_kernel_int_elem(TirKernel* k, int32_t op, uint32_t a, uint32_t b);
TILEIR_API uint32_t tir_kernel_reduce(TirKernel* k, int32_t op, uint32_t a, int32_t axis);
TILEIR_API uint32_t tir_kernel_dot(TirKernel* k, uint32_t a, uint32_t b, uint32_t acc, int32_t ta,
                                   int32_t tb);
TILEIR_API uint32_t tir_kernel_exp_f32(TirKernel* k, uint32_t x);
TILEIR_API uint32_t tir_kernel_log_f32(TirKernel* k, uint32_t x);
TILEIR_API uint32_t tir_kernel_sin_f32(TirKernel* k, uint32_t x);
TILEIR_API uint32_t tir_kernel_cos_f32(TirKernel* k, uint32_t x);
TILEIR_API uint32_t tir_kernel_load_at(TirKernel* k, uint32_t pid, uint32_t off,
                                       uint32_t mask, uint32_t pad);
TILEIR_API void tir_kernel_store_at(TirKernel* k, uint32_t pid, uint32_t off,
                                    uint32_t val, uint32_t mask);
TILEIR_API void tir_kernel_atomic_add(TirKernel* k, uint32_t pid, uint32_t off,
                                      uint32_t val, uint32_t mask);
TILEIR_API uint32_t tir_kernel_cast(TirKernel* k, int32_t cast_op, uint32_t a);

TILEIR_API TirCompiledKernel* tir_kernel_compile(TirKernel* k, int32_t backend_kind);
TILEIR_API void tir_compiled_kernel_destroy(TirCompiledKernel* ck);
TILEIR_API void tir_compiled_kernel_run(TirCompiledKernel* ck, void** bufs, const float* scalars);

#ifdef __cplusplus
}
#endif
