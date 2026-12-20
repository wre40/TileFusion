#include "bind_common.h"

namespace tileir_py {

namespace {

struct PyTape {
  TirTape* h = nullptr;
  explicit PyTape(PyGraph& g) : h(tir_tape_create(g.h)) {
    if (!h) throw_last_error("tir_tape_create");
  }
  ~PyTape() { if (h) tir_tape_destroy(h); }
  PyTape(const PyTape&) = delete;
  PyTape& operator=(const PyTape&) = delete;
};

}  // namespace

void bind_autograd(nb::module_& m) {
  nb::class_<PyTape>(m, "Tape")
      .def(nb::init<PyGraph&>(), "graph"_a, nb::keep_alive<1, 2>())
      .def("set_amp_dtype", [](PyTape& t, int32_t dt) { tir_tape_set_amp_dtype(t.h, dt); }, "dtype"_a = -1)
      .def("make_var", [](PyTape& t, uint32_t tid, bool req) {
        return tir_tape_make_var(t.h, tid, req ? 1 : 0);
      }, "tid"_a, "requires_grad"_a = false)
      .def("tensor", [](const PyTape& t, uint32_t v) { return tir_tape_tensor(t.h, v); }, "var"_a)
      .def("grad", [](const PyTape& t, uint32_t v) -> std::optional<uint32_t> {
        uint32_t g = tir_tape_grad(t.h, v);
        if (g == UINT32_MAX) return std::nullopt;
        return g;
      }, "var"_a)
      .def("requires_grad", [](const PyTape& t, uint32_t v) {
        return tir_tape_requires_grad(t.h, v) != 0;
      }, "var"_a)
      .def("backward", [](PyTape& t, uint32_t root, uint32_t root_grad) {
        tir_tape_backward(t.h, root, root_grad);
      }, "root"_a, "root_grad"_a = UINT32_MAX)
      .def("cast", [](PyTape& t, uint32_t x, int32_t dt, const std::string& name) {
        return tir_tape_cast(t.h, x, dt, name.c_str());
      }, "x"_a, "target_dtype"_a, "name"_a = "")
      .def("reshape", [](PyTape& t, uint32_t x, const std::vector<int32_t>& dims, const std::string& name) {
        return tir_tape_reshape(t.h, x, dims.data(), static_cast<int32_t>(dims.size()), name.c_str());
      }, "x"_a, "dims"_a, "name"_a = "")
      .def("transpose", [](PyTape& t, uint32_t x, const std::vector<int32_t>& perm, const std::string& name) {
        return tir_tape_transpose(t.h, x, perm.data(), static_cast<int32_t>(perm.size()), name.c_str());
      }, "x"_a, "perm"_a, "name"_a = "")
      .def("slice", [](PyTape& t, uint32_t x, int32_t axis, int32_t start, int32_t length,
                       const std::string& name) {
        return tir_tape_slice(t.h, x, axis, start, length, name.c_str());
      }, "x"_a, "axis"_a, "start"_a, "length"_a, "name"_a = "")
      .def("concat", [](PyTape& t, const std::vector<uint32_t>& ins, int32_t axis,
                        const std::string& name) {
        return tir_tape_concat(t.h, ins.data(), static_cast<int32_t>(ins.size()), axis, name.c_str());
      }, "inputs"_a, "axis"_a = 0, "name"_a = "")
      .def("matmul", [](PyTape& t, uint32_t a, uint32_t b, bool ta, bool tb, const std::string& name) {
        return tir_tape_matmul(t.h, a, b, ta ? 1 : 0, tb ? 1 : 0, name.c_str());
      }, "a"_a, "b"_a, "trans_a"_a = false, "trans_b"_a = false, "name"_a = "")
      .def("bias_add", [](PyTape& t, uint32_t x, uint32_t b, const std::string& name) {
        return tir_tape_bias_add(t.h, x, b, name.c_str());
      }, "x"_a, "bias"_a, "name"_a = "")
      .def("add", [](PyTape& t, uint32_t a, uint32_t b, const std::string& name) {
        return tir_tape_add(t.h, a, b, name.c_str());
      }, "a"_a, "b"_a, "name"_a = "")
      .def("sub", [](PyTape& t, uint32_t a, uint32_t b, const std::string& name) {
        return tir_tape_sub(t.h, a, b, name.c_str());
      }, "a"_a, "b"_a, "name"_a = "")
      .def("mul", [](PyTape& t, uint32_t a, uint32_t b, const std::string& name) {
        return tir_tape_mul(t.h, a, b, name.c_str());
      }, "a"_a, "b"_a, "name"_a = "")
      .def("div", [](PyTape& t, uint32_t a, uint32_t b, const std::string& name) {
        return tir_tape_div(t.h, a, b, name.c_str());
      }, "a"_a, "b"_a, "name"_a = "")
      .def("neg", [](PyTape& t, uint32_t x, const std::string& name) {
        return tir_tape_neg(t.h, x, name.c_str());
      }, "x"_a, "name"_a = "")
      .def("abs", [](PyTape& t, uint32_t x, const std::string& name) {
        return tir_tape_abs(t.h, x, name.c_str());
      }, "x"_a, "name"_a = "")
      .def("scale", [](PyTape& t, uint32_t x, float factor, const std::string& name) {
        return tir_tape_scale(t.h, x, factor, name.c_str());
      }, "x"_a, "factor"_a, "name"_a = "")
      .def("exp", [](PyTape& t, uint32_t x, const std::string& name) {
        return tir_tape_exp(t.h, x, name.c_str());
      }, "x"_a, "name"_a = "")
      .def("log", [](PyTape& t, uint32_t x, const std::string& name) {
        return tir_tape_log(t.h, x, name.c_str());
      }, "x"_a, "name"_a = "")
      .def("sqrt", [](PyTape& t, uint32_t x, const std::string& name) {
        return tir_tape_sqrt(t.h, x, name.c_str());
      }, "x"_a, "name"_a = "")
      .def("pow", [](PyTape& t, uint32_t x, float exponent, const std::string& name) {
        return tir_tape_pow(t.h, x, exponent, name.c_str());
      }, "x"_a, "exponent"_a, "name"_a = "")
      .def("clamp", [](PyTape& t, uint32_t x, float lo, float hi, const std::string& name) {
        return tir_tape_clamp(t.h, x, lo, hi, name.c_str());
      }, "x"_a, "min_val"_a, "max_val"_a, "name"_a = "")
      .def("relu", [](PyTape& t, uint32_t x, const std::string& name) {
        return tir_tape_relu(t.h, x, name.c_str());
      }, "x"_a, "name"_a = "")
      .def("leaky_relu", [](PyTape& t, uint32_t x, float slope, const std::string& name) {
        return tir_tape_leaky_relu(t.h, x, slope, name.c_str());
      }, "x"_a, "negative_slope"_a = 0.01f, "name"_a = "")
      .def("sigmoid", [](PyTape& t, uint32_t x, const std::string& name) {
        return tir_tape_sigmoid(t.h, x, name.c_str());
      }, "x"_a, "name"_a = "")
      .def("tanh", [](PyTape& t, uint32_t x, const std::string& name) {
        return tir_tape_tanh(t.h, x, name.c_str());
      }, "x"_a, "name"_a = "")
      .def("silu", [](PyTape& t, uint32_t x, const std::string& name) {
        return tir_tape_silu(t.h, x, name.c_str());
      }, "x"_a, "name"_a = "")
      .def("gelu", [](PyTape& t, uint32_t x, const std::string& name) {
        return tir_tape_gelu(t.h, x, name.c_str());
      }, "x"_a, "name"_a = "")
      .def("sum", [](PyTape& t, uint32_t x, int32_t axis, bool keepdim, const std::string& name) {
        return tir_tape_sum(t.h, x, axis, keepdim ? 1 : 0, name.c_str());
      }, "x"_a, "axis"_a = INT32_MIN, "keepdim"_a = false, "name"_a = "")
      .def("mean", [](PyTape& t, uint32_t x, int32_t axis, bool keepdim, const std::string& name) {
        return tir_tape_mean(t.h, x, axis, keepdim ? 1 : 0, name.c_str());
      }, "x"_a, "axis"_a = INT32_MIN, "keepdim"_a = false, "name"_a = "")
      .def("max", [](PyTape& t, uint32_t x, int32_t axis, bool keepdim, const std::string& name) {
        return tir_tape_max(t.h, x, axis, keepdim ? 1 : 0, name.c_str());
      }, "x"_a, "axis"_a = INT32_MIN, "keepdim"_a = false, "name"_a = "")
      .def("embedding", [](PyTape& t, uint32_t tbl, uint32_t idx, const std::string& name) {
        return tir_tape_embedding(t.h, tbl, idx, name.c_str());
      }, "table"_a, "indices"_a, "name"_a = "")
      .def("rmsnorm", [](PyTape& t, uint32_t x, uint32_t w, float eps, const std::string& name) {
        return tir_tape_rmsnorm(t.h, x, w, eps, name.c_str());
      }, "x"_a, "weight"_a, "eps"_a = 1e-5f, "name"_a = "")
      .def("layernorm", [](PyTape& t, uint32_t x, uint32_t w, uint32_t b, float eps,
                           const std::string& name) {
        return tir_tape_layernorm(t.h, x, w, b, eps, name.c_str());
      }, "x"_a, "weight"_a = UINT32_MAX, "bias"_a = UINT32_MAX, "eps"_a = 1e-5f, "name"_a = "")
      .def("softmax", [](PyTape& t, uint32_t x, int32_t axis, const std::string& name) {
        return tir_tape_softmax(t.h, x, axis, name.c_str());
      }, "x"_a, "axis"_a = -1, "name"_a = "")
      .def("log_softmax", [](PyTape& t, uint32_t x, int32_t axis, const std::string& name) {
        return tir_tape_log_softmax(t.h, x, axis, name.c_str());
      }, "x"_a, "axis"_a = -1, "name"_a = "")
      .def("causal_softmax", [](PyTape& t, uint32_t s, float sc, const std::string& name) {
        return tir_tape_causal_softmax(t.h, s, sc, name.c_str());
      }, "scores"_a, "scale_factor"_a = 1.0f, "name"_a = "")
      .def("cross_entropy_loss", [](PyTape& t, uint32_t l, uint32_t tg, uint32_t lo, const std::string& name) {
        return tir_tape_cross_entropy_loss(t.h, l, tg, lo, name.c_str());
      }, "logits"_a, "targets"_a, "loss_out"_a, "name"_a = "ce_loss")
      .def("mse_loss", [](PyTape& t, uint32_t p, uint32_t tg, uint32_t lo, const std::string& name) {
        return tir_tape_mse_loss(t.h, p, tg, lo, name.c_str());
      }, "pred"_a, "target"_a, "loss_out"_a, "name"_a = "mse_loss")
      .def("bce_with_logits_loss", [](PyTape& t, uint32_t l, uint32_t tg, uint32_t lo,
                                      const std::string& name) {
        return tir_tape_bce_with_logits_loss(t.h, l, tg, lo, name.c_str());
      }, "logits"_a, "targets"_a, "loss_out"_a, "name"_a = "bce_loss")
      .def("rope", [](PyTape& t, uint32_t x, uint32_t c, uint32_t s, int32_t pos_u, int32_t t_u,
                      const std::string& name) {
        return tir_tape_rope(t.h, x, c, s, pos_u, t_u, name.c_str());
      }, "x"_a, "cos_table"_a, "sin_table"_a, "pos_offset_uid"_a = -1, "t_sym_uid"_a = -1, "name"_a = "")
      .def("gather", [](PyTape& t, uint32_t x, int32_t axis, uint32_t index, const std::string& name) {
        return tir_tape_gather(t.h, x, axis, index, name.c_str());
      }, "x"_a, "axis"_a, "index"_a, "name"_a = "")
      .def("scatter_add", [](PyTape& t, uint32_t src, int32_t axis, uint32_t index, uint32_t values,
                             const std::string& name) {
        return tir_tape_scatter_add(t.h, src, axis, index, values, name.c_str());
      }, "src"_a, "axis"_a, "index"_a, "values"_a, "name"_a = "")
      .def("scatter_reduce", [](PyTape& t, uint32_t src, int32_t axis, uint32_t index, uint32_t values,
                                int32_t op, const std::string& name) {
        return tir_tape_scatter_reduce(t.h, src, axis, index, values, op, name.c_str());
      }, "src"_a, "axis"_a, "index"_a, "values"_a, "op"_a = 0, "name"_a = "")
      .def("maxpool2d", [](PyTape& t, uint32_t x, int32_t kh, int32_t kw,
                           int32_t sh, int32_t sw, int32_t ph, int32_t pw, const std::string& name) {
        return tir_tape_maxpool2d(t.h, x, kh, kw, sh, sw, ph, pw, name.c_str());
      }, "x"_a, "kh"_a, "kw"_a, "stride_h"_a = -1, "stride_w"_a = -1,
         "pad_h"_a = 0, "pad_w"_a = 0, "name"_a = "")
      .def("avgpool2d", [](PyTape& t, uint32_t x, int32_t kh, int32_t kw,
                           int32_t sh, int32_t sw, int32_t ph, int32_t pw,
                           bool count_include_pad, const std::string& name) {
        return tir_tape_avgpool2d(t.h, x, kh, kw, sh, sw, ph, pw, count_include_pad ? 1 : 0, name.c_str());
      }, "x"_a, "kh"_a, "kw"_a, "stride_h"_a = -1, "stride_w"_a = -1,
         "pad_h"_a = 0, "pad_w"_a = 0, "count_include_pad"_a = true, "name"_a = "");
}

}  // namespace tileir_py
