import std;
import tileir.c_api.internal;

using namespace tileir;
using namespace tileir::c_api_detail;

extern "C" {

const char* tir_last_error(void) { return g_last_err.c_str(); }
void tir_free_str(char* p) { std::free(p); }

TirGraph* tir_graph_create(void) { return new TirGraph(); }
void tir_graph_destroy(TirGraph* g) { delete g; }

int32_t tir_graph_add_uniform(TirGraph* g, const char* name) {
  return g->gb.add_uniform(name ? name : "");
}

uint32_t tir_graph_input(TirGraph* g, const char* name, const int32_t* dims,
                         const int32_t* syms, int32_t rank, int32_t dtype) {
  return g->gb.add_input(name, to_spec(dims, syms, rank), static_cast<DType>(dtype));
}

uint32_t tir_graph_output(TirGraph* g, const char* name, const int32_t* dims,
                          const int32_t* syms, int32_t rank, int32_t dtype) {
  return g->gb.add_output(name, to_spec(dims, syms, rank), static_cast<DType>(dtype));
}

uint32_t tir_graph_state(TirGraph* g, const char* name, const int32_t* dims,
                         int32_t rank, int32_t dtype) {
  return g->gb.add_state(name, to_shape(dims, rank), static_cast<DType>(dtype));
}

uint32_t tir_graph_temp(TirGraph* g, const char* name, const int32_t* dims,
                        const int32_t* syms, int32_t rank, int32_t dtype) {
  return g->gb.add_temp(name, to_spec(dims, syms, rank), static_cast<DType>(dtype));
}

int32_t tir_graph_tensor_dtype(TirGraph* g, uint32_t tid) {
  return static_cast<int32_t>(g->gb.graph().tensors[tid].dtype);
}

int32_t tir_graph_tensor_shape(TirGraph* g, uint32_t tid, int32_t* out_dims) {
  const Shape& sh = g->gb.graph().tensors[tid].shape;
  for (size_t i = 0; i < sh.size(); ++i) out_dims[i] = sh[i];
  return static_cast<int32_t>(sh.size());
}

uint32_t tir_graph_matmul(TirGraph* g, const char* name, uint32_t a, uint32_t b,
                          int32_t ta, int32_t tb) {
  return g->gb.matmul(name, a, b, ta != 0, tb != 0);
}

uint32_t tir_graph_elem(TirGraph* g, const char* name, int32_t elem_op,
                        const uint32_t* inputs, int32_t n_in) {
  std::vector<TensorId> ins(inputs, inputs + n_in);
  return g->gb.elem(name, static_cast<ElemOp>(elem_op), std::move(ins));
}

uint32_t tir_graph_reduce(TirGraph* g, const char* name, int32_t reduce_op,
                          uint32_t in, int32_t axis, uint32_t explicit_out) {
  return g->gb.reduce(name, static_cast<ReduceOp>(reduce_op), in, axis, explicit_out);
}

uint32_t tir_graph_cast(TirGraph* g, const char* name, uint32_t in,
                        int32_t target_dtype, uint32_t explicit_out) {
  return g->gb.cast(name, in, static_cast<DType>(target_dtype), explicit_out);
}

uint32_t tir_graph_reshape(TirGraph* g, const char* name, uint32_t src,
                           const int32_t* dims, const int32_t* syms, int32_t rank) {
  if (syms) return g->gb.reshape(name, src, to_spec(dims, syms, rank));
  return g->gb.reshape(name, src, to_shape(dims, rank));
}

uint32_t tir_graph_slice(TirGraph* g, const char* name, uint32_t src,
                         int32_t dim, int32_t start, int32_t len, int32_t len_sym_id) {
  return g->gb.slice(name, src, dim, start, len, len_sym_id);
}

uint32_t tir_graph_transpose(TirGraph* g, const char* name, uint32_t in,
                             const int32_t* perm, int32_t rank) {
  Strides p;
  for (int32_t i = 0; i < rank; ++i) p.push_back(perm[i]);
  return g->gb.transpose(name, in, p);
}

uint32_t tir_graph_custom(TirGraph* g, const char* name, TirKernel* k,
                          const uint32_t* inputs, int32_t n_in,
                          const uint32_t* outputs, int32_t n_out,
                          const uint32_t* mutates, int32_t n_mut,
                          const int32_t* uniform_ids, int32_t n_uni) {
  return g->gb.add_op(
      name, k->ir,
      inputs ? std::vector<TensorId>(inputs, inputs + n_in) : std::vector<TensorId>{},
      outputs ? std::vector<TensorId>(outputs, outputs + n_out) : std::vector<TensorId>{},
      mutates ? std::vector<TensorId>(mutates, mutates + n_mut) : std::vector<TensorId>{},
      uniform_ids ? std::vector<int32_t>(uniform_ids, uniform_ids + n_uni) : std::vector<int32_t>{});
}

TirCompiledGraph* tir_graph_compile(TirGraph* g) {
  clear_err();
  auto res = compile_graph(g->gb.graph());
  if (!res) {
    set_err(res.error().message);
    return nullptr;
  }
  return new TirCompiledGraph{std::move(*res)};
}

TirCompiledGraph* tir_graph_compile_for(TirGraph* g, int32_t backend_kind) {
  clear_err();
  auto hw = hardware_spec_for_backend(backend_kind);
  auto res = compile_graph(g->gb.graph(), nullptr, hw);
  if (!res) {
    set_err(res.error().message);
    return nullptr;
  }
  return new TirCompiledGraph{std::move(*res)};
}

int32_t tir_cuda_available(void) {
  auto hw = GpuPtxBackend::probe_gpu();
  return hw.has_value() ? 1 : 0;
}

void tir_compiled_graph_destroy(TirCompiledGraph* cg) { delete cg; }

char* tir_compiled_graph_dump(TirCompiledGraph* cg, int32_t show_kernels) {
  return dup_str(dump_compiled_graph(cg->cg, show_kernels != 0));
}

uint64_t tir_compiled_graph_temp_bytes(TirCompiledGraph* cg) { return cg->cg.memory_plan.temp_arena_bytes; }
uint64_t tir_compiled_graph_state_bytes(TirCompiledGraph* cg) { return cg->cg.memory_plan.state_slab_bytes; }

// NN Ops C ABI
void tir_nn_adamw_uniforms(TirGraph* g, int32_t out_ids[9]) {
  auto u = nn::register_adamw_uniforms(g->gb);
  int32_t arr[9] = {u.lr, u.beta1, u.one_minus_b1, u.beta2, u.one_minus_b2,
                    u.eps, u.wd_factor, u.bc1_inv, u.bc2_inv};
  std::memcpy(out_ids, arr, sizeof(arr));
}

void tir_nn_adamw_update(TirGraph* g, const char* name, uint32_t param, uint32_t grad,
                         uint32_t m, uint32_t v, const int32_t uni_ids[9]) {
  nn::AdamWUniforms u{uni_ids[0], uni_ids[1], uni_ids[2], uni_ids[3], uni_ids[4],
                      uni_ids[5], uni_ids[6], uni_ids[7], uni_ids[8]};
  nn::adamw_update(g->gb, name, param, grad, m, v, u);
}

uint32_t tir_nn_scale(TirGraph* g, const char* name, uint32_t x, float factor) {
  return nn::scale(g->gb, name, x, factor);
}
uint32_t tir_nn_exp(TirGraph* g, const char* name, uint32_t x) {
  return nn::exp_tensor(g->gb, name, x);
}
uint32_t tir_nn_bias_add(TirGraph* g, const char* name, uint32_t x, uint32_t bias) {
  return nn::bias_add(g->gb, name, x, bias);
}
uint32_t tir_nn_relu(TirGraph* g, const char* name, uint32_t x) { return nn::relu(g->gb, name, x); }
uint32_t tir_nn_relu_grad(TirGraph* g, const char* name, uint32_t z, uint32_t dy) {
  return nn::relu_grad(g->gb, name, z, dy);
}
uint32_t tir_nn_silu(TirGraph* g, const char* name, uint32_t x) { return nn::silu(g->gb, name, x); }
uint32_t tir_nn_silu_grad(TirGraph* g, const char* name, uint32_t x, uint32_t dy) {
  return nn::silu_grad(g->gb, name, x, dy);
}
uint32_t tir_nn_embedding(TirGraph* g, const char* name, uint32_t table, uint32_t indices) {
  return nn::embedding(g->gb, name, table, indices);
}
uint32_t tir_nn_embedding_grad(TirGraph* g, const char* name, uint32_t dy,
                               uint32_t indices, int32_t vocab_size) {
  return nn::embedding_grad(g->gb, name, dy, indices, vocab_size);
}
void tir_nn_rmsnorm(TirGraph* g, const char* name, uint32_t x, uint32_t weight,
                    float eps, uint32_t* out_y, uint32_t* out_inv_rms) {
  auto r = nn::rmsnorm(g->gb, name, x, weight, eps);
  *out_y = r.y;
  *out_inv_rms = r.inv_rms;
}
void tir_nn_rmsnorm_grad(TirGraph* g, const char* name, uint32_t x, uint32_t weight,
                         uint32_t inv_rms_2d, uint32_t dy, uint32_t* out_dx, uint32_t* out_dw) {
  auto r = nn::rmsnorm_grad(g->gb, name, x, weight, inv_rms_2d, dy);
  *out_dx = r.dx;
  *out_dw = r.dweight;
}
uint32_t tir_nn_causal_softmax(TirGraph* g, const char* name, uint32_t scores, float scale_factor) {
  return nn::causal_softmax(g->gb, name, scores, scale_factor);
}
uint32_t tir_nn_causal_softmax_grad(TirGraph* g, const char* name, uint32_t probs,
                                    uint32_t dy, float scale_factor) {
  return nn::causal_softmax_grad(g->gb, name, probs, dy, scale_factor);
}
void tir_nn_cross_entropy_loss(TirGraph* g, const char* name, uint32_t logits,
                               uint32_t targets, uint32_t loss_out,
                               uint32_t* out_loss, uint32_t* out_probs) {
  auto r = nn::cross_entropy_loss(g->gb, name, logits, targets, loss_out);
  *out_loss = r.loss;
  *out_probs = r.probs;
}
uint32_t tir_nn_cross_entropy_grad(TirGraph* g, const char* name, uint32_t probs,
                                   uint32_t targets, const int32_t* orig_dims, int32_t orig_rank) {
  return nn::cross_entropy_grad(g->gb, name, probs, targets, to_shape(orig_dims, orig_rank));
}
uint32_t tir_nn_mse_loss(TirGraph* g, const char* name, uint32_t pred, uint32_t target,
                         uint32_t loss_out) {
  return nn::mse_loss(g->gb, name, pred, target, loss_out);
}
uint32_t tir_nn_mse_grad(TirGraph* g, const char* name, uint32_t pred, uint32_t target) {
  return nn::mse_grad(g->gb, name, pred, target);
}
void tir_nn_rope_sincos_table(TirGraph* g, const char* name, int32_t max_seq,
                              int32_t head_dim, float theta, uint32_t* out_cos,
                              uint32_t* out_sin) {
  auto r = nn::rope_sincos_table(g->gb, name, max_seq, head_dim, theta);
  *out_cos = r.cos;
  *out_sin = r.sin;
}
uint32_t tir_nn_rope(TirGraph* g, const char* name, uint32_t x, uint32_t cos_tbl,
                     uint32_t sin_tbl, int32_t pos_offset_uid, int32_t t_sym_uid,
                     int32_t inverse) {
  return nn::rope(g->gb, name, x, cos_tbl, sin_tbl, pos_offset_uid, t_sym_uid, inverse != 0);
}

// Runtime C ABI
TirRuntime* tir_runtime_create(TirCompiledGraph* cg, int32_t backend_kind, uint32_t io_slots) {
  clear_err();
  auto be = make_backend(backend_kind);
  if (!be) return nullptr;
  auto res = Runtime::create(cg->cg, std::move(be), io_slots);
  if (!res) {
    set_err(res.error().message);
    return nullptr;
  }
  return new TirRuntime{std::move(*res)};
}
void tir_runtime_destroy(TirRuntime* rt) { delete rt; }
void* tir_runtime_input_data(TirRuntime* rt, const char* name, uint32_t slot) {
  return rt->rt->input_data(name, slot);
}
const void* tir_runtime_output_data(TirRuntime* rt, const char* name, uint32_t slot) {
  return rt->rt->output_data(name, slot);
}
int32_t tir_runtime_import_state(TirRuntime* rt, const char* name, const float* src) {
  return rt->rt->import_state(name, src) ? 1 : 0;
}
int32_t tir_runtime_export_state(TirRuntime* rt, const char* name, float* dst) {
  return rt->rt->export_state(name, dst) ? 1 : 0;
}
void tir_runtime_run(TirRuntime* rt, uint32_t slot, const float* uniforms, int32_t n_uniforms) {
  std::span<const float> uni;
  if (uniforms && n_uniforms > 0) uni = std::span<const float>(uniforms, static_cast<size_t>(n_uniforms));
  rt->rt->run(slot, uni);
}

}  // extern "C"
