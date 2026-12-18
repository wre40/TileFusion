module;
#include "tilefusion/common/shape.hpp"
#include "tilefusion/common/types.hpp"

export module tilefusion.core;
import std;

export namespace tilefusion {

using tilefusion::DType;
using tilefusion::Extent;
using tilefusion::TensorShape;
using tilefusion::broadcast_shape;
using tilefusion::dtype_name;
using tilefusion::is_floating;
using tilefusion::is_valid_dtype;
using tilefusion::normalize_axis;

using Bindings = std::map<std::string, Extent>;

// A dimension is an expression. Symbol names are local to one shape environment.
class DimExpr {
 public:
  DimExpr(Extent n) : terms_{n} {}
  static DimExpr symbol(std::string name);

  friend DimExpr operator+(DimExpr a, const DimExpr& b);
  friend DimExpr operator-(DimExpr a, const DimExpr& b);
  friend DimExpr operator*(DimExpr a, const DimExpr& b);
  friend DimExpr floordiv(DimExpr a, Extent divisor);
  friend DimExpr ceildiv(DimExpr a, Extent divisor);

  [[nodiscard]] std::expected<Extent, std::string> eval(const Bindings& bindings) const;
  [[nodiscard]] std::string format() const;
  [[nodiscard]] std::optional<Extent> fixed() const;
  bool operator==(const DimExpr& rhs) const;

 private:
  enum class Op { add, sub, mul, floor, ceil };
  using Term = std::variant<Extent, std::string, Op>;
  // Postfix order is established by combine; no user-supplied node indices.
  std::vector<Term> terms_;

  explicit DimExpr(std::string name) : terms_{std::move(name)} {}
  static DimExpr combine(DimExpr a, const DimExpr& b, Op op);
  static Extent calculate(Op op, Extent a, Extent b);
  template <class T, class Leaf, class Binary>
  T fold(Leaf leaf, Binary binary) const;
};

using Dim = DimExpr;
using Shape = std::vector<Dim>;

struct TensorType {
  DType dtype;
  Shape shape;

  [[nodiscard]] DimExpr numel() const {
    DimExpr size = 1;
    for (const Dim& dim : shape) size = std::move(size) * dim;
    return size;
  }
  bool operator==(const TensorType&) const = default;
};

}  // namespace tilefusion
