module;
#include <tilefusion/host/execution.hpp>

module tilefusion.frontend;
import std;
import tilefusion.plan;

namespace tilefusion::frontend {

std::vector<ValueId> Tape::vjp(const Node& node, ValueId y, ValueId dy) {
  const auto& [op, a, params] = node;
  const auto x = a[0];
  auto sum_rows = [&](ValueId v) { return emit(Op::sum_rows, {v}); };
  switch (op) {
    case Op::add:
      return {reduce_to_shape(dy, shape(x)), reduce_to_shape(dy, shape(a[1]))};
    case Op::sub:
      return {reduce_to_shape(dy, shape(x)), reduce_to_shape(scale(dy, -1.0f), shape(a[1]))};
    case Op::mul:
      return {reduce_to_shape(mul(dy, a[1]), shape(x)), reduce_to_shape(mul(dy, x), shape(a[1]))};
    case Op::scale:
      return {emit(op, {dy, a[1]}), reduce_to_shape(sum(mul(dy, x)), shape(a[1]))};
    case Op::mul_row:
      return {emit(op, {dy, a[1]}), reduce_to_shape(mul(dy, x), shape(a[1]))};
    case Op::add_row:
      return {dy, reduce_to_shape(dy, shape(a[1]))};
    case Op::mul_col:
      return {emit(Op::mul_col, {dy, a[1]}), sum_rows(mul(dy, x))};
    case Op::sub_col:
      return {dy, scale(sum_rows(dy), -1.0f)};
    case Op::sum_rows:
    case Op::reduce_sum: {
      const auto xs = shape(x);
      if (xs.back() == 1) return {reshape(dy, xs)};
      if (xs.numel() == static_cast<std::size_t>(xs.back())) {
        return {emit(Op::scale, {full(xs, 1.0f), dy})};
      }
      auto col_dims = xs.to_vector();
      col_dims.back() = 1;
      auto dy_col = reshape(dy, TensorShape::from(col_dims));
      return {add(dy_col, full(TensorShape::from({xs.back()}), 0.0f))};
    }
    case Op::reshape:
      return {reshape(dy, shape(x))};
    case Op::transpose:
      return {emit(Op::transpose, {dy})};
    case Op::permute:
      return {permute(dy, std::get<PermuteParams>(params).inverse())};
    case Op::gemm:
    case Op::gemm_bias: {
      const auto xs = shape(x), ws = shape(a[1]);
      auto [dx, dw] = [&]() -> std::pair<ValueId, ValueId> {
        if (ws.rank() == 2) {
          auto gx = matmul(dy, emit(Op::transpose, {a[1]}));
          if (xs.rank() == 2) return {gx, matmul(emit(Op::transpose, {x}), dy)};
          const Extent rows = static_cast<Extent>(xs.numel() / static_cast<std::size_t>(xs.back()));
          auto x2 = reshape(x, TensorShape::from({rows, xs.back()}));
          auto dy2 = reshape(dy, TensorShape::from({rows, ws.back()}));
          return {gx, matmul(emit(Op::transpose, {x2}), dy2)};
        }
        return {reduce_to_shape(matmul(dy, swap_last2(a[1])), xs),
                reduce_to_shape(matmul(swap_last2(x), dy), ws)};
      }();
      std::vector result{dx, dw};
      if (op == Op::gemm_bias) result.push_back(reduce_to_shape(dy, shape(a[2])));
      return result;
    }
    case Op::relu:
      return {mul(dy, emit(Op::relu_grad, {x}))};
    case Op::gelu:
      return {emit(Op::gelu_grad, {x, dy})};
    case Op::sigmoid:
      return {mul(dy, sub(y, mul(y, y)))};
    case Op::rsqrt:
      return {scale(mul(dy, mul(y, mul(y, y))), -0.5f)};
    case Op::swiglu:
      return emit_all(Op::swiglu_bwd, {x, a[1], dy}, {});
    case Op::softmax:
      return {emit(Op::softmax_bwd, {y, dy})};
    case Op::log_softmax:
      return {sub(dy, mul(emit(Op::softmax, {x}), sum_rows(dy)))};
    case Op::row_max:
      return {emit(Op::scatter_cols, {dy, emit(Op::argmax_rows, {x})},
                   ScatterParams{shape(x).back()})};
    case Op::gather_rows:
      return {emit(Op::scatter_add_rows, {dy, a[1]}, ScatterParams{shape(x)[0]}), a[1]};
    case Op::gather_cols:
      return {emit(Op::scatter_cols, {dy, a[1]}, ScatterParams{shape(x).back()}), a[1]};
    default:
      return vjp_nn(node, y, dy);
  }
}

}  // namespace tilefusion::frontend
