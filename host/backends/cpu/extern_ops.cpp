#include "native.hpp"

namespace tilefusion::host::detail::cpu {
namespace {

using std::int32_t;
using std::size_t;

int32_t checked_index(int32_t idx, size_t limit, const char* what) {
  if (idx < 0 || static_cast<size_t>(idx) >= limit)
    throw std::out_of_range(std::format("CPU {}: index {} out of [0, {})", what, idx, limit));
  return idx;
}

}  // namespace

Kernel compile_cpu_external(const ExternalOp& op, std::shared_ptr<ThreadPool> pool) {
  const auto [out_r, out_c] = op.output_shape;
  switch (op.op) {
    case Op::cumsum: {
      if (op.dtype != DType::f32) throw std::invalid_argument("CPU cumsum requires f32");
      return [out_r, out_c](Args args, void*) {
        const auto* in = static_cast<const float*>(args[0]);
        auto* out = static_cast<float*>(args[1]);
        for (size_t r = 0; r < out_r; ++r)
          std::partial_sum(in + r * out_c, in + (r + 1) * out_c, out + r * out_c);
      };
    }
    case Op::argmax_rows: {
      const auto [m, k] = op.input_shapes.at(0);
      return [m, k, pool = std::move(pool)](Args args, void*) {
        const auto* x = static_cast<const float*>(args[0]);
        auto* out = static_cast<int32_t*>(args[1]);
        pool->run(m, [&](size_t r) {
          const auto* row = x + r * k;
          float best = row[0];
          int32_t best_j = 0;
          for (size_t j = 1; j < k; ++j) {
            if (row[j] > best) {
              best = row[j];
              best_j = static_cast<int32_t>(j);
            }
          }
          out[r] = best_j;
        });
      };
    }
    case Op::gather_rows: {
      if (op.dtype != DType::f32) throw std::invalid_argument("CPU gather_rows requires f32");
      const auto [vocab, dim] = op.input_shapes.at(0);
      const auto rows = op.input_shapes.at(1).first * op.input_shapes.at(1).second;
      return [vocab, dim, rows](Args args, void*) {
        const auto* table = static_cast<const float*>(args[0]);
        const auto* idx = static_cast<const int32_t*>(args[1]);
        auto* out = static_cast<float*>(args[2]);
        for (size_t i = 0; i < rows; ++i) {
          const auto src = static_cast<size_t>(checked_index(idx[i], vocab, "gather_rows"));
          std::memcpy(out + i * dim, table + src * dim, dim * sizeof(float));
        }
      };
    }
    case Op::scatter_add_rows: {
      if (op.dtype != DType::f32) throw std::invalid_argument("CPU scatter_add_rows requires f32");
      const auto [rows, dim] = op.input_shapes.at(0);
      const auto vocab = out_r;
      return [rows, dim, vocab](Args args, void*) {
        const auto* src = static_cast<const float*>(args[0]);
        const auto* idx = static_cast<const int32_t*>(args[1]);
        auto* out = static_cast<float*>(args[2]);
        std::fill_n(out, vocab * dim, 0.f);
        for (size_t i = 0; i < rows; ++i) {
          const auto dst = static_cast<size_t>(checked_index(idx[i], vocab, "scatter_add_rows"));
          const auto* s = src + i * dim;
          auto* d = out + dst * dim;
          for (size_t j = 0; j < dim; ++j) d[j] += s[j];
        }
      };
    }
    case Op::gather_cols: {
      if (op.dtype != DType::f32) throw std::invalid_argument("CPU gather_cols requires f32");
      const auto [rows, cols] = op.input_shapes.at(0);
      return [rows, cols](Args args, void*) {
        const auto* x = static_cast<const float*>(args[0]);
        const auto* idx = static_cast<const int32_t*>(args[1]);
        auto* out = static_cast<float*>(args[2]);
        for (size_t r = 0; r < rows; ++r) {
          const auto c = static_cast<size_t>(checked_index(idx[r], cols, "gather_cols"));
          out[r] = x[r * cols + c];
        }
      };
    }
    case Op::scatter_cols: {
      if (op.dtype != DType::f32) throw std::invalid_argument("CPU scatter_cols requires f32");
      const auto rows = out_r, cols = out_c;
      return [rows, cols](Args args, void*) {
        const auto* src = static_cast<const float*>(args[0]);
        const auto* idx = static_cast<const int32_t*>(args[1]);
        auto* out = static_cast<float*>(args[2]);
        std::fill_n(out, rows * cols, 0.f);
        for (size_t r = 0; r < rows; ++r) {
          const auto c = static_cast<size_t>(checked_index(idx[r], cols, "scatter_cols"));
          out[r * cols + c] = src[r];
        }
      };
    }
    default:
      throw std::invalid_argument("CPU: unsupported external op");
  }
}

}  // namespace tilefusion::host::detail::cpu
