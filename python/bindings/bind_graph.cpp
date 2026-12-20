#include "bind_common.h"

namespace tileir_py {

namespace {

struct PyRuntime {
  TirRuntime* h = nullptr;
  explicit PyRuntime(TirRuntime* ptr) : h(ptr) {}
  ~PyRuntime() { if (h) tir_runtime_destroy(h); }
  PyRuntime(const PyRuntime&) = delete;
  PyRuntime& operator=(const PyRuntime&) = delete;
};

struct PyCompiledGraph {
  TirCompiledGraph* h = nullptr;
  explicit PyCompiledGraph(TirCompiledGraph* ptr) : h(ptr) {}
  ~PyCompiledGraph() { if (h) tir_compiled_graph_destroy(h); }
  PyCompiledGraph(const PyCompiledGraph&) = delete;
  PyCompiledGraph& operator=(const PyCompiledGraph&) = delete;
};

}  // namespace

void bind_graph(nb::module_& m) {
  nb::class_<PyRuntime>(m, "Runtime")
      .def("input_view", [](nb::handle self, const std::string& name,
                            const std::vector<size_t>& shape, int32_t dtype, uint32_t slot) {
        auto* rt = nb::cast<PyRuntime*>(self);
        return make_numpy_view(tir_runtime_input_data(rt->h, name.c_str(), slot), shape, dtype, self);
      }, "name"_a, "shape"_a, "dtype"_a = 0, "slot"_a = 0)
      .def("output_view", [](nb::handle self, const std::string& name,
                             const std::vector<size_t>& shape, int32_t dtype, uint32_t slot) {
        auto* rt = nb::cast<PyRuntime*>(self);
        void* ptr = const_cast<void*>(tir_runtime_output_data(rt->h, name.c_str(), slot));
        return make_numpy_view(ptr, shape, dtype, self);
      }, "name"_a, "shape"_a, "dtype"_a = 0, "slot"_a = 0)
      .def("import_state", [](PyRuntime& rt, const std::string& name,
                              nb::ndarray<const float, nb::c_contig, nb::device::cpu> arr) {
        if (tir_runtime_import_state(rt.h, name.c_str(), arr.data()) == 0)
          throw std::runtime_error("TileIR: unknown state '" + name + "'");
      }, "name"_a, "arr"_a)
      .def("export_state_into", [](PyRuntime& rt, const std::string& name,
                              nb::ndarray<float, nb::c_contig, nb::device::cpu> dst) {
        if (tir_runtime_export_state(rt.h, name.c_str(), dst.data()) == 0)
          throw std::runtime_error("TileIR: unknown state '" + name + "'");
      }, "name"_a, "dst"_a)
      .def("run", [](PyRuntime& rt, uint32_t slot, const std::optional<std::vector<float>>& uni) {
        const float* ptr = (uni && !uni->empty()) ? uni->data() : nullptr;
        int32_t n = uni ? static_cast<int32_t>(uni->size()) : 0;
        nb::gil_scoped_release release;
        tir_runtime_run(rt.h, slot, ptr, n);
      }, "slot"_a = 0, "uniforms"_a = nb::none());

  nb::class_<PyCompiledGraph>(m, "CompiledGraph")
      .def("dump", [](const PyCompiledGraph& cg, bool show_kernels) {
        return take_c_str(tir_compiled_graph_dump(cg.h, show_kernels ? 1 : 0));
      }, "show_kernels"_a = false)
      .def("temp_arena_bytes", [](const PyCompiledGraph& cg) { return tir_compiled_graph_temp_bytes(cg.h); })
      .def("state_slab_bytes", [](const PyCompiledGraph& cg) { return tir_compiled_graph_state_bytes(cg.h); })
      .def("instantiate", [](PyCompiledGraph& cg, int32_t backend_kind, uint32_t io_slots) {
        TirRuntime* rt = tir_runtime_create(cg.h, backend_kind, io_slots);
        if (!rt) throw_last_error("tir_runtime_create");
        return new PyRuntime(rt);
      }, "backend_kind"_a = 1, "io_slots"_a = 2, nb::rv_policy::take_ownership);

  nb::class_<PyGraph>(m, "Graph")
      .def(nb::init<>())
      .def("add_uniform", [](PyGraph& g, const std::string& name) {
        return tir_graph_add_uniform(g.h, name.c_str());
      }, "name"_a)
      .def("add_input", [](PyGraph& g, const std::string& name, const std::vector<int32_t>& dims,
                       const std::optional<std::vector<int32_t>>& syms, int32_t dtype) {
        const int32_t* sp = (syms && !syms->empty()) ? syms->data() : nullptr;
        return tir_graph_input(g.h, name.c_str(), dims.data(), sp, static_cast<int32_t>(dims.size()), dtype);
      }, "name"_a, "dims"_a, "syms"_a = nb::none(), "dtype"_a = 0)
      .def("add_output", [](PyGraph& g, const std::string& name, const std::vector<int32_t>& dims,
                        const std::optional<std::vector<int32_t>>& syms, int32_t dtype) {
        const int32_t* sp = (syms && !syms->empty()) ? syms->data() : nullptr;
        return tir_graph_output(g.h, name.c_str(), dims.data(), sp, static_cast<int32_t>(dims.size()), dtype);
      }, "name"_a, "dims"_a, "syms"_a = nb::none(), "dtype"_a = 0)
      .def("add_state", [](PyGraph& g, const std::string& name, const std::vector<int32_t>& dims, int32_t dtype) {
        return tir_graph_state(g.h, name.c_str(), dims.data(), static_cast<int32_t>(dims.size()), dtype);
      }, "name"_a, "dims"_a, "dtype"_a = 0)
      .def("add_temp", [](PyGraph& g, const std::string& name, const std::vector<int32_t>& dims,
                      const std::optional<std::vector<int32_t>>& syms, int32_t dtype) {
        const int32_t* sp = (syms && !syms->empty()) ? syms->data() : nullptr;
        return tir_graph_temp(g.h, name.c_str(), dims.data(), sp, static_cast<int32_t>(dims.size()), dtype);
      }, "name"_a, "dims"_a, "syms"_a = nb::none(), "dtype"_a = 0)
      .def("tensor_dtype", [](const PyGraph& g, uint32_t tid) { return tir_graph_tensor_dtype(g.h, tid); }, "tid"_a)
      .def("tensor_shape", [](const PyGraph& g, uint32_t tid) {
        int32_t dims[8] = {};
        int32_t r = tir_graph_tensor_shape(g.h, tid, dims);
        return std::vector<int32_t>(dims, dims + r);
      }, "tid"_a)
      .def("matmul", [](PyGraph& g, const std::string& name, uint32_t a, uint32_t b, bool ta, bool tb) {
        return tir_graph_matmul(g.h, name.c_str(), a, b, ta ? 1 : 0, tb ? 1 : 0);
      }, "name"_a, "a"_a, "b"_a, "ta"_a = false, "tb"_a = false)
      .def("elem", [](PyGraph& g, const std::string& name, int32_t op, const std::vector<uint32_t>& ins) {
        return tir_graph_elem(g.h, name.c_str(), op, ins.data(), static_cast<int32_t>(ins.size()));
      }, "name"_a, "op"_a, "inputs"_a)
      .def("reduce", [](PyGraph& g, const std::string& name, int32_t op, uint32_t in,
                        int32_t axis, uint32_t explicit_out) {
        return tir_graph_reduce(g.h, name.c_str(), op, in, axis, explicit_out);
      }, "name"_a, "op"_a, "in_"_a, "axis"_a = -1, "explicit_out"_a = UINT32_MAX)
      .def("cast", [](PyGraph& g, const std::string& name, uint32_t in, int32_t dt, uint32_t out) {
        return tir_graph_cast(g.h, name.c_str(), in, dt, out);
      }, "name"_a, "in_"_a, "target_dtype"_a, "explicit_out"_a = UINT32_MAX)
      .def("reshape", [](PyGraph& g, const std::string& name, uint32_t src,
                         const std::vector<int32_t>& dims,
                         const std::optional<std::vector<int32_t>>& syms) {
        const int32_t* sp = (syms && !syms->empty()) ? syms->data() : nullptr;
        return tir_graph_reshape(g.h, name.c_str(), src, dims.data(), sp, static_cast<int32_t>(dims.size()));
      }, "name"_a, "src"_a, "dims"_a, "syms"_a = nb::none())
      .def("slice", [](PyGraph& g, const std::string& name, uint32_t src, int32_t dim,
                       int32_t start, int32_t length, int32_t len_sym_id) {
        return tir_graph_slice(g.h, name.c_str(), src, dim, start, length, len_sym_id);
      }, "name"_a, "src"_a, "dim"_a, "start"_a, "length"_a, "len_sym_id"_a = -1)
      .def("transpose", [](PyGraph& g, const std::string& name, uint32_t in, const std::vector<int32_t>& perm) {
        return tir_graph_transpose(g.h, name.c_str(), in, perm.data(), static_cast<int32_t>(perm.size()));
      }, "name"_a, "in_"_a, "perm"_a)
      .def("custom", [](PyGraph& g, const std::string& name, const PyKernel& k,
                        const std::vector<uint32_t>& ins, const std::vector<uint32_t>& outs,
                        const std::vector<uint32_t>& muts, const std::vector<int32_t>& unis) {
        return tir_graph_custom(g.h, name.c_str(), k.h,
                                ins.empty() ? nullptr : ins.data(), static_cast<int32_t>(ins.size()),
                                outs.empty() ? nullptr : outs.data(), static_cast<int32_t>(outs.size()),
                                muts.empty() ? nullptr : muts.data(), static_cast<int32_t>(muts.size()),
                                unis.empty() ? nullptr : unis.data(), static_cast<int32_t>(unis.size()));
      }, "name"_a, "kernel"_a, "inputs"_a, "outputs"_a, "mutates"_a = std::vector<uint32_t>{},
         "uniform_ids"_a = std::vector<int32_t>{})
      // C++ Single-Source-of-Truth NN Ops
      .def("nn_adamw_uniforms", [](PyGraph& g) {
        int32_t ids[9] = {};
        tir_nn_adamw_uniforms(g.h, ids);
        return std::vector<int32_t>(ids, ids + 9);
      })
      .def("nn_adamw_update", [](PyGraph& g, const std::string& name, uint32_t p, uint32_t gr,
                                 uint32_t m, uint32_t v, const std::vector<int32_t>& unis) {
        if (unis.size() != 9) throw std::runtime_error("adamw_update expects 9 uniform ids");
        tir_nn_adamw_update(g.h, name.c_str(), p, gr, m, v, unis.data());
      })
      .def("nn_scale", [](PyGraph& g, const std::string& n, uint32_t x, float f) { return tir_nn_scale(g.h, n.c_str(), x, f); })
      .def("nn_exp", [](PyGraph& g, const std::string& n, uint32_t x) { return tir_nn_exp(g.h, n.c_str(), x); })
      .def("nn_bias_add", [](PyGraph& g, const std::string& n, uint32_t x, uint32_t b) { return tir_nn_bias_add(g.h, n.c_str(), x, b); })
      .def("nn_relu", [](PyGraph& g, const std::string& n, uint32_t x) { return tir_nn_relu(g.h, n.c_str(), x); })
      .def("nn_relu_grad", [](PyGraph& g, const std::string& n, uint32_t z, uint32_t dy) { return tir_nn_relu_grad(g.h, n.c_str(), z, dy); })
      .def("nn_silu", [](PyGraph& g, const std::string& n, uint32_t x) { return tir_nn_silu(g.h, n.c_str(), x); })
      .def("nn_silu_grad", [](PyGraph& g, const std::string& n, uint32_t x, uint32_t dy) { return tir_nn_silu_grad(g.h, n.c_str(), x, dy); })
      .def("nn_embedding", [](PyGraph& g, const std::string& n, uint32_t tbl, uint32_t idx) { return tir_nn_embedding(g.h, n.c_str(), tbl, idx); })
      .def("nn_embedding_grad", [](PyGraph& g, const std::string& n, uint32_t dy, uint32_t idx, int32_t vs) { return tir_nn_embedding_grad(g.h, n.c_str(), dy, idx, vs); })
      .def("nn_rmsnorm", [](PyGraph& g, const std::string& n, uint32_t x, uint32_t w, float eps) {
        uint32_t y = 0, inv = 0;
        tir_nn_rmsnorm(g.h, n.c_str(), x, w, eps, &y, &inv);
        return std::pair{y, inv};
      })
      .def("nn_rmsnorm_grad", [](PyGraph& g, const std::string& n, uint32_t x, uint32_t w, uint32_t inv, uint32_t dy) {
        uint32_t dx = 0, dw = 0;
        tir_nn_rmsnorm_grad(g.h, n.c_str(), x, w, inv, dy, &dx, &dw);
        return std::pair{dx, dw};
      })
      .def("nn_causal_softmax", [](PyGraph& g, const std::string& n, uint32_t s, float sc) { return tir_nn_causal_softmax(g.h, n.c_str(), s, sc); })
      .def("nn_causal_softmax_grad", [](PyGraph& g, const std::string& n, uint32_t p, uint32_t dy, float sc) { return tir_nn_causal_softmax_grad(g.h, n.c_str(), p, dy, sc); })
      .def("nn_cross_entropy_loss", [](PyGraph& g, const std::string& n, uint32_t l, uint32_t t, uint32_t lo) {
        uint32_t loss = 0, probs = 0;
        tir_nn_cross_entropy_loss(g.h, n.c_str(), l, t, lo, &loss, &probs);
        return std::pair{loss, probs};
      })
      .def("nn_cross_entropy_grad", [](PyGraph& g, const std::string& n, uint32_t p, uint32_t t, const std::vector<int32_t>& sh) {
        return tir_nn_cross_entropy_grad(g.h, n.c_str(), p, t, sh.data(), static_cast<int32_t>(sh.size()));
      })
      .def("nn_mse_loss", [](PyGraph& g, const std::string& n, uint32_t p, uint32_t t, uint32_t lo) { return tir_nn_mse_loss(g.h, n.c_str(), p, t, lo); })
      .def("nn_mse_grad", [](PyGraph& g, const std::string& n, uint32_t p, uint32_t t) { return tir_nn_mse_grad(g.h, n.c_str(), p, t); })
      .def("nn_rope_sincos_table", [](PyGraph& g, const std::string& n, int32_t ms, int32_t hd, float th) {
        uint32_t c = 0, s = 0;
        tir_nn_rope_sincos_table(g.h, n.c_str(), ms, hd, th, &c, &s);
        return std::pair{c, s};
      })
      .def("nn_rope", [](PyGraph& g, const std::string& n, uint32_t x, uint32_t c, uint32_t s,
                         int32_t pos_u, int32_t t_u, bool inv) {
        return tir_nn_rope(g.h, n.c_str(), x, c, s, pos_u, t_u, inv ? 1 : 0);
      })
      .def("compile", [](PyGraph& g) {
        TirCompiledGraph* cg = tir_graph_compile(g.h);
        if (!cg) throw_last_error("tir_graph_compile");
        return new PyCompiledGraph(cg);
      }, nb::rv_policy::take_ownership)
      .def("compile_for", [](PyGraph& g, int32_t backend_kind) {
        TirCompiledGraph* cg = tir_graph_compile_for(g.h, backend_kind);
        if (!cg) throw_last_error("tir_graph_compile_for");
        return new PyCompiledGraph(cg);
      }, "backend_kind"_a, nb::rv_policy::take_ownership);
  m.def("cuda_available", []() { return tir_cuda_available() != 0; });
}

}  // namespace tileir_py
