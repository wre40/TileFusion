import std;
import tileir.c_api.internal;

using namespace tileir;
using namespace tileir::c_api_detail;

extern "C" {

TirTape* tir_tape_create(TirGraph* g) { return new TirTape(g->gb); }
void tir_tape_destroy(TirTape* t) { delete t; }

void tir_tape_set_amp_dtype(TirTape* t, int32_t dtype) {
  if (dtype < 0) t->tape.set_amp_dtype(std::nullopt);
  else t->tape.set_amp_dtype(static_cast<DType>(dtype));
}

uint32_t tir_tape_make_var(TirTape* t, uint32_t tid, int32_t requires_grad) {
  return t->tape.make_var(tid, requires_grad != 0);
}

uint32_t tir_tape_tensor(TirTape* t, uint32_t vid) { return t->tape.tensor(vid); }
uint32_t tir_tape_grad(TirTape* t, uint32_t vid) { return t->tape.grad(vid); }
int32_t tir_tape_requires_grad(TirTape* t, uint32_t vid) { return t->tape.requires_grad(vid) ? 1 : 0; }

void tir_tape_backward(TirTape* t, uint32_t root, uint32_t root_grad) {
  t->tape.backward(root, root_grad);
}

uint32_t tir_tape_cast(TirTape* t, uint32_t x, int32_t target_dtype, const char* name) {
  return t->tape.cast(x, static_cast<DType>(target_dtype), name ? name : "");
}

uint32_t tir_tape_reshape(TirTape* t, uint32_t x, const int32_t* dims, int32_t rank,
                          const char* name) {
  return t->tape.reshape(x, to_shape(dims, rank), name ? name : "");
}

uint32_t tir_tape_transpose(TirTape* t, uint32_t x, const int32_t* perm, int32_t rank,
                            const char* name) {
  Strides p;
  for (int32_t i = 0; i < rank; ++i) p.push_back(perm[i]);
  return t->tape.transpose(x, p, name ? name : "");
}

uint32_t tir_tape_slice(TirTape* t, uint32_t x, int32_t axis, int32_t start, int32_t length,
                        const char* name) {
  return t->tape.slice(x, axis, start, length, name ? name : "");
}

uint32_t tir_tape_concat(TirTape* t, const uint32_t* inputs, int32_t n_inputs, int32_t axis,
                         const char* name) {
  return t->tape.concat(std::span<const autograd::VarId>(inputs, static_cast<size_t>(n_inputs)),
                        axis, name ? name : "");
}

uint32_t tir_tape_matmul(TirTape* t, uint32_t a, uint32_t b, int32_t ta, int32_t tb,
                         const char* name) {
  return t->tape.matmul(a, b, ta != 0, tb != 0, name ? name : "");
}

uint32_t tir_tape_bias_add(TirTape* t, uint32_t x, uint32_t bias, const char* name) {
  return t->tape.bias_add(x, bias, name ? name : "");
}

uint32_t tir_tape_add(TirTape* t, uint32_t a, uint32_t b, const char* name) {
  return t->tape.add(a, b, name ? name : "");
}

uint32_t tir_tape_sub(TirTape* t, uint32_t a, uint32_t b, const char* name) {
  return t->tape.sub(a, b, name ? name : "");
}

uint32_t tir_tape_mul(TirTape* t, uint32_t a, uint32_t b, const char* name) {
  return t->tape.mul(a, b, name ? name : "");
}

uint32_t tir_tape_div(TirTape* t, uint32_t a, uint32_t b, const char* name) {
  return t->tape.div(a, b, name ? name : "");
}

uint32_t tir_tape_neg(TirTape* t, uint32_t x, const char* name) {
  return t->tape.neg(x, name ? name : "");
}

uint32_t tir_tape_abs(TirTape* t, uint32_t x, const char* name) {
  return t->tape.abs(x, name ? name : "");
}

uint32_t tir_tape_scale(TirTape* t, uint32_t x, float factor, const char* name) {
  return t->tape.scale(x, factor, name ? name : "");
}

uint32_t tir_tape_exp(TirTape* t, uint32_t x, const char* name) {
  return t->tape.exp(x, name ? name : "");
}

uint32_t tir_tape_log(TirTape* t, uint32_t x, const char* name) {
  return t->tape.log(x, name ? name : "");
}

uint32_t tir_tape_sqrt(TirTape* t, uint32_t x, const char* name) {
  return t->tape.sqrt(x, name ? name : "");
}

uint32_t tir_tape_pow(TirTape* t, uint32_t x, float exponent, const char* name) {
  return t->tape.pow(x, exponent, name ? name : "");
}

uint32_t tir_tape_clamp(TirTape* t, uint32_t x, float min_val, float max_val, const char* name) {
  return t->tape.clamp(x, min_val, max_val, name ? name : "");
}

uint32_t tir_tape_relu(TirTape* t, uint32_t x, const char* name) {
  return t->tape.relu(x, name ? name : "");
}

uint32_t tir_tape_leaky_relu(TirTape* t, uint32_t x, float negative_slope, const char* name) {
  return t->tape.leaky_relu(x, negative_slope, name ? name : "");
}

uint32_t tir_tape_sigmoid(TirTape* t, uint32_t x, const char* name) {
  return t->tape.sigmoid(x, name ? name : "");
}

uint32_t tir_tape_tanh(TirTape* t, uint32_t x, const char* name) {
  return t->tape.tanh(x, name ? name : "");
}

uint32_t tir_tape_silu(TirTape* t, uint32_t x, const char* name) {
  return t->tape.silu(x, name ? name : "");
}

uint32_t tir_tape_gelu(TirTape* t, uint32_t x, const char* name) {
  return t->tape.gelu(x, name ? name : "");
}

uint32_t tir_tape_sum(TirTape* t, uint32_t x, int32_t axis, int32_t keepdim, const char* name) {
  return t->tape.sum(x, axis, keepdim != 0, name ? name : "");
}

uint32_t tir_tape_mean(TirTape* t, uint32_t x, int32_t axis, int32_t keepdim, const char* name) {
  return t->tape.mean(x, axis, keepdim != 0, name ? name : "");
}

uint32_t tir_tape_max(TirTape* t, uint32_t x, int32_t axis, int32_t keepdim, const char* name) {
  return t->tape.max(x, axis, keepdim != 0, name ? name : "");
}

uint32_t tir_tape_embedding(TirTape* t, uint32_t table, uint32_t indices, const char* name) {
  return t->tape.embedding(table, indices, name ? name : "");
}

uint32_t tir_tape_rmsnorm(TirTape* t, uint32_t x, uint32_t weight, float eps, const char* name) {
  return t->tape.rmsnorm(x, weight, eps, name ? name : "");
}

uint32_t tir_tape_layernorm(TirTape* t, uint32_t x, uint32_t weight, uint32_t bias, float eps,
                            const char* name) {
  return t->tape.layernorm(x, weight, bias, eps, name ? name : "");
}

uint32_t tir_tape_softmax(TirTape* t, uint32_t x, int32_t axis, const char* name) {
  return t->tape.softmax(x, axis, name ? name : "");
}

uint32_t tir_tape_log_softmax(TirTape* t, uint32_t x, int32_t axis, const char* name) {
  return t->tape.log_softmax(x, axis, name ? name : "");
}

uint32_t tir_tape_causal_softmax(TirTape* t, uint32_t scores, float scale_factor, const char* name) {
  return t->tape.causal_softmax(scores, scale_factor, name ? name : "");
}

uint32_t tir_tape_cross_entropy_loss(TirTape* t, uint32_t logits, uint32_t targets,
                                     uint32_t loss_out, const char* name) {
  return t->tape.cross_entropy_loss(logits, targets, loss_out, name ? name : "ce_loss");
}

uint32_t tir_tape_mse_loss(TirTape* t, uint32_t pred, uint32_t target, uint32_t loss_out,
                           const char* name) {
  return t->tape.mse_loss(pred, target, loss_out, name ? name : "mse_loss");
}

uint32_t tir_tape_bce_with_logits_loss(TirTape* t, uint32_t logits, uint32_t targets,
                                       uint32_t loss_out, const char* name) {
  return t->tape.bce_with_logits_loss(logits, targets, loss_out, name ? name : "bce_loss");
}

uint32_t tir_tape_rope(TirTape* t, uint32_t x, uint32_t cos_tbl, uint32_t sin_tbl,
                       int32_t pos_offset_uid, int32_t t_sym_uid, const char* name) {
  return t->tape.rope(x, cos_tbl, sin_tbl, pos_offset_uid, t_sym_uid, name ? name : "");
}

uint32_t tir_tape_gather(TirTape* t, uint32_t x, int32_t axis, uint32_t index, const char* name) {
  return t->tape.gather(x, axis, index, name ? name : "");
}

uint32_t tir_tape_scatter_add(TirTape* t, uint32_t src, int32_t axis, uint32_t index,
                              uint32_t values, const char* name) {
  return t->tape.scatter_add(src, axis, index, values, name ? name : "");
}

uint32_t tir_tape_scatter_reduce(TirTape* t, uint32_t src, int32_t axis, uint32_t index,
                                 uint32_t values, int32_t atomic_op, const char* name) {
  return t->tape.scatter_reduce(src, axis, index, values,
                                static_cast<tileir::AtomicOp>(atomic_op), name ? name : "");
}

uint32_t tir_tape_maxpool2d(TirTape* t, uint32_t x, int32_t kh, int32_t kw,
                            int32_t stride_h, int32_t stride_w,
                            int32_t pad_h, int32_t pad_w, const char* name) {
  return t->tape.maxpool2d(x, kh, kw, stride_h, stride_w, pad_h, pad_w, name ? name : "");
}

uint32_t tir_tape_avgpool2d(TirTape* t, uint32_t x, int32_t kh, int32_t kw,
                            int32_t stride_h, int32_t stride_w,
                            int32_t pad_h, int32_t pad_w, int32_t count_include_pad,
                            const char* name) {
  return t->tape.avgpool2d(x, kh, kw, stride_h, stride_w, pad_h, pad_w,
                           count_include_pad != 0, name ? name : "");
}

}  // extern "C"
