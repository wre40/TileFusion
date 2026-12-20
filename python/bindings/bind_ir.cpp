#include "bind_common.h"

namespace tileir_py {

namespace {

struct PyCompiledKernel {
  TirCompiledKernel* h = nullptr;
  explicit PyCompiledKernel(TirCompiledKernel* ptr) : h(ptr) {}
  ~PyCompiledKernel() { if (h) tir_compiled_kernel_destroy(h); }
  PyCompiledKernel(const PyCompiledKernel&) = delete;
  PyCompiledKernel& operator=(const PyCompiledKernel&) = delete;

  void run(const std::vector<nb::ndarray<nb::device::cpu>>& buffers,
           const std::optional<std::vector<float>>& scalars) {
    std::vector<void*> ptrs;
    ptrs.reserve(buffers.size());
    for (const auto& b : buffers) ptrs.push_back(b.data());
    const float* sptr = (scalars && !scalars->empty()) ? scalars->data() : nullptr;
    nb::gil_scoped_release release;
    tir_compiled_kernel_run(h, ptrs.data(), sptr);
  }
};

}  // namespace

void bind_ir(nb::module_& m) {
  nb::class_<PyCompiledKernel>(m, "CompiledKernel")
      .def("run", &PyCompiledKernel::run, "buffers"_a, "scalars"_a = nb::none());

  nb::class_<PyKernel>(m, "Kernel")
      .def(nb::init<const std::string&>(), "name"_a = "kernel")
      .def_static(
          "parse",
          [](const std::string& text) {
            TirKernel* p = tir_kernel_parse(text.c_str());
            if (!p) throw_last_error("tir_kernel_parse");
            return new PyKernel(p);
          },
          "text"_a, nb::rv_policy::take_ownership)
      .def("dump", [](const PyKernel& k) { return take_c_str(tir_kernel_dump(k.h)); })
      .def("run_default_passes", [](PyKernel& k) {
        if (tir_kernel_run_default_passes(k.h) != 0) throw_last_error("tir_kernel_run_default_passes");
      })
      .def("add_param", [](PyKernel& k, const std::string& name, const std::vector<int32_t>& dims,
                           int32_t dtype, bool is_write) {
        return tir_kernel_add_param(k.h, name.c_str(), dims.data(),
                                    static_cast<int32_t>(dims.size()), dtype, is_write ? 1 : 0);
      }, "name"_a, "dims"_a, "dtype"_a = 0, "is_write"_a = false)
      .def("add_scalar", [](PyKernel& k, const std::string& name) {
        return tir_kernel_add_scalar(k.h, name.c_str());
      }, "name"_a)
      .def("begin_map", [](PyKernel& k, const std::vector<int32_t>& grid,
                           const std::optional<std::vector<int32_t>>& syms, int32_t scope) {
        const int32_t* sp = (syms && !syms->empty()) ? syms->data() : nullptr;
        tir_kernel_begin_map(k.h, grid.data(), sp, static_cast<int32_t>(grid.size()), scope);
      }, "grid"_a, "syms"_a = nb::none(), "scope"_a = 1)
      .def("end_map", [](PyKernel& k) { tir_kernel_end_map(k.h); })
      .def("begin_for", [](PyKernel& k, int32_t lb, int32_t ub, int32_t step,
                           const std::vector<uint32_t>& inits) {
        size_t n = inits.size();
        std::vector<uint32_t> out_it(n), out_res(n);
        tir_kernel_begin_for(k.h, lb, ub, step, n ? inits.data() : nullptr,
                             static_cast<int32_t>(n), n ? out_it.data() : nullptr,
                             n ? out_res.data() : nullptr);
        return std::pair{std::move(out_it), std::move(out_res)};
      }, "lb"_a, "ub"_a, "step"_a, "inits"_a = std::vector<uint32_t>{})
      .def("yield_vals", [](PyKernel& k, const std::vector<uint32_t>& vals) {
        tir_kernel_yield(k.h, vals.empty() ? nullptr : vals.data(), static_cast<int32_t>(vals.size()));
      }, "vals"_a)
      .def("end_for", [](PyKernel& k) { tir_kernel_end_for(k.h); })
      .def("barrier", [](PyKernel& k, int32_t scope) { tir_kernel_barrier(k.h, scope); }, "scope"_a = 0)
      .def("index", [](PyKernel& k, int32_t dim) { return tir_kernel_index(k.h, dim); }, "dim"_a)
      .def("const_f32", [](PyKernel& k, float v) { return tir_kernel_const_f32(k.h, v); }, "v"_a)
      .def("const_f32_tile", [](PyKernel& k, float v, int32_t tm, int32_t tn) {
        return tir_kernel_const_f32_tile(k.h, v, tm, tn);
      }, "v"_a, "tm"_a, "tn"_a)
      .def("scalar_f32", [](PyKernel& k, int32_t sid) { return tir_kernel_scalar_f32(k.h, sid); }, "sid"_a)
      .def("const_i32", [](PyKernel& k, int32_t v) { return tir_kernel_const_i32(k.h, v); }, "v"_a)
      .def("iota_tile_2d", [](PyKernel& k, int32_t tm, int32_t tn, int32_t sr, int32_t sc, int32_t base) {
        return tir_kernel_iota_tile_2d(k.h, tm, tn, sr, sc, base);
      }, "tm"_a, "tn"_a, "step_r"_a, "step_c"_a, "base"_a = 0)
      .def("scalar_i32", [](PyKernel& k, int32_t sid) { return tir_kernel_scalar_i32(k.h, sid); }, "sid"_a)
      .def("load", [](PyKernel& k, uint32_t pid, const std::vector<int32_t>& st) {
        return tir_kernel_load(k.h, pid, st.data(), static_cast<int32_t>(st.size()));
      }, "pid"_a, "strides"_a = std::vector<int32_t>{1})
      .def("load_tile", [](PyKernel& k, uint32_t pid, uint32_t off, int32_t tm, int32_t tn,
                           int32_t sr, int32_t sc) {
        return tir_kernel_load_tile(k.h, pid, off, tm, tn, sr, sc);
      }, "pid"_a, "off"_a, "tm"_a, "tn"_a, "sr"_a, "sc"_a)
      .def("load_tile_2d", [](PyKernel& k, uint32_t pid, uint32_t off, int32_t tm, int32_t tn,
                              int32_t sr, int32_t sc, uint32_t cr, uint32_t cc, uint32_t br,
                              uint32_t bc, uint32_t pad) {
        return tir_kernel_load_tile_2d(k.h, pid, off, tm, tn, sr, sc, cr, cc, br, bc, pad);
      }, "pid"_a, "off"_a, "tm"_a, "tn"_a, "sr"_a, "sc"_a, "cr"_a, "cc"_a, "br"_a, "bc"_a,
         "pad"_a = UINT32_MAX)
      .def("store", [](PyKernel& k, uint32_t pid, uint32_t val, const std::vector<int32_t>& st) {
        tir_kernel_store(k.h, pid, val, st.data(), static_cast<int32_t>(st.size()));
      }, "pid"_a, "val"_a, "strides"_a = std::vector<int32_t>{1})
      .def("store_tile", [](PyKernel& k, uint32_t pid, uint32_t off, uint32_t val, int32_t tm,
                            int32_t tn, int32_t sr, int32_t sc) {
        tir_kernel_store_tile(k.h, pid, off, val, tm, tn, sr, sc);
      }, "pid"_a, "off"_a, "val"_a, "tm"_a, "tn"_a, "sr"_a, "sc"_a)
      .def("store_tile_2d", [](PyKernel& k, uint32_t pid, uint32_t off, uint32_t val, int32_t tm,
                               int32_t tn, int32_t sr, int32_t sc, uint32_t cr, uint32_t cc,
                               uint32_t br, uint32_t bc) {
        tir_kernel_store_tile_2d(k.h, pid, off, val, tm, tn, sr, sc, cr, cc, br, bc);
      }, "pid"_a, "off"_a, "val"_a, "tm"_a, "tn"_a, "sr"_a, "sc"_a, "cr"_a, "cc"_a, "br"_a, "bc"_a)
      .def("elem", [](PyKernel& k, int32_t op, uint32_t a, uint32_t b, uint32_t c) {
        return tir_kernel_elem(k.h, op, a, b, c);
      }, "op"_a, "a"_a, "b"_a = UINT32_MAX, "c"_a = UINT32_MAX)
      .def("int_elem", [](PyKernel& k, int32_t op, uint32_t a, uint32_t b) {
        return tir_kernel_int_elem(k.h, op, a, b);
      }, "op"_a, "a"_a, "b"_a = UINT32_MAX)
      .def("reduce", [](PyKernel& k, int32_t op, uint32_t a, int32_t axis) {
        return tir_kernel_reduce(k.h, op, a, axis);
      }, "op"_a, "a"_a, "axis"_a = -1)
      .def("dot", [](PyKernel& k, uint32_t a, uint32_t b, uint32_t acc, bool ta, bool tb) {
        return tir_kernel_dot(k.h, a, b, acc, ta ? 1 : 0, tb ? 1 : 0);
      }, "a"_a, "b"_a, "acc"_a = UINT32_MAX, "ta"_a = false, "tb"_a = false)
      .def("exp_f32", [](PyKernel& k, uint32_t x) { return tir_kernel_exp_f32(k.h, x); }, "x"_a)
      .def("log_f32", [](PyKernel& k, uint32_t x) { return tir_kernel_log_f32(k.h, x); }, "x"_a)
      .def("sin_f32", [](PyKernel& k, uint32_t x) { return tir_kernel_sin_f32(k.h, x); }, "x"_a)
      .def("cos_f32", [](PyKernel& k, uint32_t x) { return tir_kernel_cos_f32(k.h, x); }, "x"_a)
      .def("load_at", [](PyKernel& k, uint32_t pid, uint32_t off, uint32_t mask, uint32_t pad) {
        return tir_kernel_load_at(k.h, pid, off, mask, pad);
      }, "pid"_a, "off"_a, "mask"_a = UINT32_MAX, "pad"_a = UINT32_MAX)
      .def("store_at", [](PyKernel& k, uint32_t pid, uint32_t off, uint32_t val, uint32_t mask) {
        tir_kernel_store_at(k.h, pid, off, val, mask);
      }, "pid"_a, "off"_a, "val"_a, "mask"_a = UINT32_MAX)
      .def("atomic_add", [](PyKernel& k, uint32_t pid, uint32_t off, uint32_t val, uint32_t mask) {
        tir_kernel_atomic_add(k.h, pid, off, val, mask);
      }, "pid"_a, "off"_a, "val"_a, "mask"_a = UINT32_MAX)
      .def("cast", [](PyKernel& k, int32_t cast_op, uint32_t a) {
        return tir_kernel_cast(k.h, cast_op, a);
      }, "cast_op"_a, "a"_a)
      .def("compile", [](PyKernel& k, int32_t backend_kind) {
        TirCompiledKernel* ck = tir_kernel_compile(k.h, backend_kind);
        if (!ck) throw_last_error("tir_kernel_compile");
        return new PyCompiledKernel(ck);
      }, "backend_kind"_a = 1, nb::rv_policy::take_ownership);
}

}  // namespace tileir_py
