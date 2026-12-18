module tilefusion.core;
import std;

namespace tilefusion {

DimExpr DimExpr::symbol(std::string name) {
  if (name.empty()) throw std::invalid_argument("unnamed dimension");
  return DimExpr(std::move(name));
}

std::optional<Extent> DimExpr::fixed() const {
  if (terms_.size() == 1) {
    if (auto n = std::get_if<Extent>(&terms_.front())) return *n;
  }
  return std::nullopt;
}

Extent DimExpr::calculate(Op op, Extent a, Extent b) {
  Extent n;
  switch (op) {
    case Op::add:
      if (!__builtin_add_overflow(a, b, &n)) return n;
      break;
    case Op::sub:
      if (!__builtin_sub_overflow(a, b, &n)) return n;
      break;
    case Op::mul:
      if (!__builtin_mul_overflow(a, b, &n)) return n;
      break;
    case Op::floor:
      return a / b - (a % b < 0);
    case Op::ceil:
      return a / b + (a % b > 0);
  }
  throw std::overflow_error("dimension overflow");
}

DimExpr DimExpr::combine(DimExpr a, const DimExpr& b, Op op) {
  const auto lhs = a.fixed(), rhs = b.fixed();
  if (lhs && rhs) return calculate(op, *lhs, *rhs);
  if (op == Op::mul && lhs == 1) return b;
  if (op == Op::mul && rhs == 1) return a;
  if ((op == Op::add || op == Op::sub) && rhs == 0) return a;
  a.terms_.insert(a.terms_.end(), b.terms_.begin(), b.terms_.end());
  a.terms_.push_back(op);
  return a;
}

DimExpr operator+(DimExpr a, const DimExpr& b) {
  return DimExpr::combine(std::move(a), b, DimExpr::Op::add);
}

DimExpr operator-(DimExpr a, const DimExpr& b) {
  return DimExpr::combine(std::move(a), b, DimExpr::Op::sub);
}

DimExpr operator*(DimExpr a, const DimExpr& b) {
  return DimExpr::combine(std::move(a), b, DimExpr::Op::mul);
}

DimExpr floordiv(DimExpr a, Extent divisor) {
  if (divisor <= 0) throw std::invalid_argument("expected a positive divisor");
  return DimExpr::combine(std::move(a), divisor, DimExpr::Op::floor);
}

DimExpr ceildiv(DimExpr a, Extent divisor) {
  if (divisor <= 0) throw std::invalid_argument("expected a positive divisor");
  return DimExpr::combine(std::move(a), divisor, DimExpr::Op::ceil);
}

template <class T, class Leaf, class Binary>
T DimExpr::fold(Leaf leaf, Binary binary) const {
  std::vector<T> stack;
  for (const Term& term : terms_) {
    if (auto op = std::get_if<Op>(&term)) {
      T rhs = std::move(stack.back());
      stack.pop_back();
      stack.back() = binary(*op, std::move(stack.back()), std::move(rhs));
    } else {
      stack.push_back(leaf(term));
    }
  }
  return std::move(stack.back());
}

std::expected<Extent, std::string> DimExpr::eval(const Bindings& bindings) const {
  auto resolve = [&](const Term& term) -> Extent {
    if (auto n = std::get_if<Extent>(&term)) return *n;
    const auto& name = std::get<std::string>(term);
    auto it = bindings.find(name);
    if (it == bindings.end()) throw std::invalid_argument("unbound dimension: " + name);
    if (it->second < 0) throw std::invalid_argument("negative dimension: " + name);
    return it->second;
  };
  try {
    auto n = fold<Extent>(resolve, calculate);
    if (n < 0) return std::unexpected("negative extent");
    return n;
  } catch (const std::invalid_argument& error) {
    return std::unexpected(error.what());
  } catch (const std::overflow_error& error) {
    return std::unexpected(error.what());
  }
}

std::string DimExpr::format() const {
  auto text = [](const Term& term) {
    if (auto n = std::get_if<Extent>(&term)) return std::to_string(*n);
    return std::get<std::string>(term);
  };
  return fold<std::string>(text, [](Op op, std::string a, std::string b) {
    switch (op) {
      case Op::add:
        return "(" + a + " + " + b + ")";
      case Op::sub:
        return "(" + a + " - " + b + ")";
      case Op::mul:
        return "(" + a + " * " + b + ")";
      case Op::floor:
        return "floordiv(" + a + ", " + b + ")";
      case Op::ceil:
        return "ceildiv(" + a + ", " + b + ")";
    }
    std::unreachable();
  });
}

bool DimExpr::operator==(const DimExpr& rhs) const {
  if (terms_ == rhs.terms_) return true;
  // Normalize sums of products only when structural equality is not enough.
  using Monomial = std::vector<std::string>;
  using Poly = std::map<Monomial, Extent>;
  auto polynomial = [](const DimExpr& expr) {
    auto leaf = [](const Term& t) -> Poly {
      if (auto n = std::get_if<Extent>(&t)) return *n ? Poly{{{}, *n}} : Poly{};
      return {{{std::get<std::string>(t)}, 1}};
    };
    return expr.fold<Poly>(leaf, [](Op op, Poly a, const Poly& b) {
      if (op != Op::mul) {
        for (const auto& [key, n] : b) {
          a[key] = calculate(op, a[key], n);
          if (!a[key]) a.erase(key);
        }
        return a;
      }
      Poly product;
      for (const auto& [x, m] : a) {
        for (const auto& [y, n] : b) {
          auto key = x;
          key.insert(key.end(), y.begin(), y.end());
          std::ranges::sort(key);
          product[key] = calculate(Op::add, product[key], calculate(Op::mul, m, n));
          if (!product[key]) product.erase(key);
        }
      }
      return product;
    });
  };
  auto divides = [](const Term& t) {
    auto op = std::get_if<Op>(&t);
    return op && (*op == Op::floor || *op == Op::ceil);
  };
  if (std::ranges::any_of(terms_, divides) || std::ranges::any_of(rhs.terms_, divides))
    return false;
  return polynomial(*this) == polynomial(rhs);
}

}  // namespace tilefusion
