#include "bindings.hpp"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.api;

namespace tilefusion::py {
namespace {

namespace nb = nanobind;
using namespace nb::literals;
using api::Tensor;

bool is_sequence(const nb::handle& obj) {
  return nb::isinstance<nb::sequence>(obj) && !nb::isinstance<nb::str>(obj) &&
         !nb::isinstance<nb::bytes>(obj);
}

template <class T>
void collect_nd(const nb::handle& obj, std::size_t depth, std::vector<Extent>& dims,
                std::optional<std::size_t>& leaf_depth, std::vector<T>& flat) {
  if (!is_sequence(obj)) {
    if (!leaf_depth) leaf_depth = depth;
    else if (*leaf_depth != depth) throw nb::value_error("inconsistent nesting depth in tensor data");
    flat.push_back(nb::cast<T>(obj));
    return;
  }
  if (leaf_depth && depth >= *leaf_depth)
    throw nb::value_error("inconsistent nesting depth in tensor data");
  auto seq = nb::borrow<nb::sequence>(obj);
  const auto len = static_cast<Extent>(nb::len(seq));
  if (len == 0) throw nb::value_error("tensor data must not be empty");
  if (depth == dims.size()) {
    if (depth >= TensorShape::kMaxRank)
      throw nb::value_error("tensor rank exceeds maximum supported rank (8)");
    dims.push_back(len);
  } else if (dims[depth] != len) {
    throw nb::value_error("tensor sequence has ragged dimensions");
  }
  for (auto item : seq) collect_nd<T>(item, depth + 1, dims, leaf_depth, flat);
}

Tensor make_tensor(nb::object data, Device device, DType dtype, bool grad) {
  std::vector<Extent> dims;
  std::optional<std::size_t> leaf_depth;
  if (dtype == DType::f32) {
    std::vector<float> flat;
    collect_nd<float>(data, 0, dims, leaf_depth, flat);
    return Tensor(frontend::Tensor::from(TensorShape::from(dims), flat, device), grad);
  }
  if (dtype == DType::i32) {
    std::vector<std::int32_t> flat;
    collect_nd<std::int32_t>(data, 0, dims, leaf_depth, flat);
    return Tensor(frontend::Tensor::from_i32(TensorShape::from(dims), flat, device), grad);
  }
  throw nb::value_error("unsupported tensor dtype");
}

Tensor full(const std::vector<Extent>& shape, float value, Device device, bool grad) {
  const auto dims = TensorShape::from(shape);
  std::vector<float> values(dims.numel(), value);
  return Tensor(frontend::Tensor::from(dims, values, device), grad);
}

template <class T>
nb::object pack_nd(std::span<const T> values, std::span<const Extent> dims) {
  if (dims.empty()) return nb::cast(values[0]);
  if (dims.size() == 1) return nb::cast(std::vector<T>(values.begin(), values.end()));
  const std::size_t outer = static_cast<std::size_t>(dims[0]);
  const std::size_t inner = values.size() / outer;
  nb::list out;
  for (std::size_t i = 0; i < outer; ++i)
    out.append(pack_nd<T>(values.subspan(i * inner, inner), dims.subspan(1)));
  return out;
}

nb::object to_list(const Tensor& x) {
  auto data = x.data();
  const auto dims = data.shape().dims();
  if (data.dtype() == DType::i32) {
    auto vals = data.int_values();
    return pack_nd<std::int32_t>(vals, dims);
  }
  auto vals = data.values();
  return pack_nd<float>(vals, dims);
}

nb::object to_item(const Tensor& x) {
  auto data = x.data();
  if (data.dtype() == DType::i32) {
    if (data.numel() != 1) throw nb::value_error("item() requires a 1-element tensor");
    return nb::cast(data.int_values()[0]);
  }
  return nb::cast(data.item());
}

Tensor squeeze(const Tensor& x, std::optional<std::int64_t> dim) {
  auto s = x.shape();
  if (!dim) {
    std::vector<Extent> out;
    for (auto d : s) if (d != 1) out.push_back(d);
    return x.view(std::move(out));
  }
  const auto ax = normalize_axis(*dim, s.size());
  if (s[ax] != 1) return x;
  s.erase(s.begin() + static_cast<std::ptrdiff_t>(ax));
  return x.view(std::move(s));
}

Tensor unsqueeze(const Tensor& x, std::int64_t dim) {
  auto s = x.shape();
  const auto ax = normalize_axis(dim, s.size() + 1);
  s.insert(s.begin() + static_cast<std::ptrdiff_t>(ax), 1);
  return x.view(std::move(s));
}

struct Parameter : Tensor {
  explicit Parameter(const Tensor& x) : Tensor(x.data(), true) {}
};

}  // namespace

void bind_tensor(nb::module_& m) {
  nb::enum_<DType>(m, "DType")
      .value("float32", DType::f32)
      .value("int32", DType::i32)
      .export_values();
  nb::class_<Tensor>(m, "Tensor")
      .def_prop_ro("id", &Tensor::id)
      .def_prop_ro("shape", [](const Tensor& x) { return nb::tuple(nb::cast(x.shape())); })
      .def_prop_ro("ndim", [](const Tensor& x) { return x.shape().size(); })
      .def_prop_ro("device", &Tensor::device)
      .def_prop_ro("dtype", &Tensor::dtype)
      .def_prop_ro("requires_grad", &Tensor::requires_grad)
      .def_prop_ro("grad", &Tensor::grad)
      .def("numel", [](const Tensor& x) {
        std::size_t n = 1;
        for (auto d : x.shape()) n *= static_cast<std::size_t>(d);
        return n;
      })
      .def("backward", &Tensor::backward)
      .def("zero_grad", &Tensor::zero_grad)
      .def("item", &to_item)
      .def("tolist", &to_list)
      .def("view", &Tensor::view, "shape"_a)
      .def("reshape", &Tensor::reshape, "shape"_a)
      .def("permute", &Tensor::permute, "order"_a)
      .def("transpose", &Tensor::transpose, "dim0"_a, "dim1"_a)
      .def("squeeze", &squeeze, "dim"_a = nb::none())
      .def("unsqueeze", &unsqueeze, "dim"_a)
      .def("copy", [](const Tensor& x, Device d, std::optional<host::Stream> stream) {
        return x.copy(d, stream.value_or(host::Stream{}));
      }, "device"_a, "stream"_a = nb::none())
      .def("cpu", [](const Tensor& x) { return x.copy(Device::cpu()); })
      .def("detach", &Tensor::detach)
      .def("sum", &api::sum)
      .def("mean", [](const Tensor& x) {
        float count = 1;
        for (auto extent : x.shape()) count *= static_cast<float>(extent);
        return api::scale(api::sum(x), 1.0f / count);
      })
      .def_prop_ro("T", [](const Tensor& x) { return api::transpose(x); })
      .def("__add__", &api::add, nb::is_operator())
      .def("__sub__", &api::sub, nb::is_operator())
      .def("__mul__", &api::mul, nb::is_operator())
      .def("__mul__", &api::scale, nb::is_operator())
      .def("__rmul__", &api::scale, nb::is_operator())
      .def("__matmul__", &api::matmul, nb::is_operator());
  nb::class_<Parameter, Tensor>(m, "Parameter").def(nb::init<const Tensor&>(), "tensor"_a);
  m.def("tensor", &make_tensor, "data"_a, nb::kw_only(), "device"_a = Device::cpu(),
        "dtype"_a = DType::f32, "requires_grad"_a = false);
  m.def("full", &full, "shape"_a, "value"_a, "device"_a, "requires_grad"_a);
}

}  // namespace tilefusion::py
