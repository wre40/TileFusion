#pragma once

#include "cuda_driver.hpp"

namespace tilefusion::host::detail::cuda {

inline std::string ttir_type(pce::Shape shape, std::string_view element = "f32") {
  return std::format("tensor<{}x{}x{}>", std::bit_ceil(shape[0]), std::bit_ceil(shape[1]), element);
}

struct TtirValue {
  std::string name;
  pce::Shape shape;
  std::string raw_f16{};
};

struct ViewLoad {
  std::size_t tensor;
  pce::View view;
  pce::Shape tile;
  pce::Shape logical;
  std::string batch_coord;
  std::string row_base;
  std::string col_base;
  std::string k_coord;
  float pad;
};

class TtirBuilder {
 public:
  explicit TtirBuilder(std::string elem) : element(std::move(elem)) {}

  std::string element, code;
  std::size_t counter = 0;

  std::string put(const std::string& expression) {
    auto name = "%v" + std::to_string(counter++);
    code += "    " + name + " = " + expression + "\n";
    return name;
  }

  std::string integer(std::size_t n) {
    if (n > std::numeric_limits<int>::max()) throw std::overflow_error("CUDA dimension exceeds i32");
    return put(std::format("arith.constant {} : i32", n));
  }

  std::string constant(float value, pce::Shape shape, std::string_view dtype = "f32") {
    std::string repr;
    if (std::isfinite(value)) {
      repr = std::format("{:.9e}", value);
    } else if (dtype == "f16") {
      const auto bits = std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
      repr = std::format("0x{:04X}", bits);
    } else {
      repr = std::format("0x{:08X}", std::bit_cast<std::uint32_t>(value));
    }
    return put(std::format("arith.constant dense<{}> : {}", repr, ttir_type(shape, dtype)));
  }

  std::string iconst(std::int64_t value, pce::Shape shape) {
    return put(std::format("arith.constant dense<{}> : {}", value, ttir_type(shape, "i32")));
  }

  std::string binary(std::string_view op, const std::string& a, const std::string& b,
                     const std::string& ty) {
    return put(std::format("{} {}, {} : {}", op, a, b, ty));
  }

  std::string cast(std::string_view op, const std::string& v, const std::string& from,
                   const std::string& to) {
    return put(std::format("{} {} : {} to {}", op, v, from, to));
  }

  std::string splat(const std::string& v, pce::Shape shape, std::string_view dtype = "i32") {
    return put(std::format("tt.splat {} : {} -> {}", v, dtype, ttir_type(shape, dtype)));
  }

  std::string expand(TtirValue v, pce::Shape out, std::string_view dtype = "f32") {
    if (std::bit_ceil(v.shape[0]) == std::bit_ceil(out[0]) &&
        std::bit_ceil(v.shape[1]) == std::bit_ceil(out[1]))
      return v.name;
    return put(std::format("tt.broadcast {} : {} -> {}", v.name, ttir_type(v.shape, dtype),
                           ttir_type(out, dtype)));
  }

  std::string lanes_1d(std::size_t len, std::size_t axis, const std::string& base = {}) {
    const auto n = std::bit_ceil(len);
    const auto range = put(
        std::format("tt.make_range {{end = {} : i32, start = 0 : i32}} : tensor<{}xi32>", n, n));
    pce::Shape vector{1, 1};
    vector[axis] = n;
    auto v = put(std::format("tt.expand_dims {} {{axis = {} : i32}} : tensor<{}xi32> -> {}",
                             range, 1 - axis, n, ttir_type(vector, "i32")));
    if (!base.empty()) v = binary("arith.addi", v, splat(base, vector), ttir_type(vector, "i32"));
    return v;
  }

  std::string lanes(pce::Shape shape, std::size_t axis, const std::string& base = {}) {
    pce::Shape vector{1, 1};
    vector[axis] = std::bit_ceil(shape[axis]);
    return expand({lanes_1d(shape[axis], axis, base), vector}, shape, "i32");
  }

  std::string select(const std::string& cond, const std::string& a, const std::string& b,
                     pce::Shape shape, std::string_view dtype = "f32") {
    return put(std::format("arith.select {}, {}, {} : {}, {}", cond, a, b,
                           ttir_type(shape, "i1"), ttir_type(shape, dtype)));
  }

  std::string pointer_type(pce::Shape shape) const {
    return ttir_type(shape, "!tt.ptr<" + element + ">");
  }
};

TtirValue lower_view_load(TtirBuilder& b, const ViewLoad& req);

}  // namespace tilefusion::host::detail::cuda
