#include <tilefusion/host/execution.hpp>

import std;

using namespace tilefusion;
using namespace tilefusion::host;

namespace {

Storage random_storage(HostRuntime& rt, std::size_t n, std::mt19937& rng, DType dtype) {
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
  const auto elem_b = dtype == DType::f16 ? sizeof(_Float16) : sizeof(float);
  auto s = rt.allocate(Device::cpu(), n * elem_b);
  if (dtype == DType::f16) {
    auto* p = static_cast<_Float16*>(s.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<_Float16>(dist(rng));
  } else {
    auto* p = static_cast<float*>(s.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = dist(rng);
  }
  return s;
}

void compare_outputs(HostRuntime& rt, const std::vector<Storage>& opt_out,
                     const std::vector<Storage>& ref_out, int case_id, DType dtype) {
  if (opt_out.size() != ref_out.size()) {
    throw std::runtime_error(std::format("fuzz case {}: output count {} != {}",
                                         case_id, opt_out.size(), ref_out.size()));
  }
  const double tol = dtype == DType::f16 ? 2e-2 : 1e-4;
  for (std::size_t k = 0; k < opt_out.size(); ++k) {
    const auto a = rt.cpu(opt_out[k]);
    const auto b = rt.cpu(ref_out[k]);
    if (a.size() != b.size()) {
      throw std::runtime_error(std::format("fuzz case {} out {}: byte size {} != {}",
                                           case_id, k, a.size(), b.size()));
    }
    const std::size_t n = a.size() / (dtype == DType::f16 ? sizeof(_Float16) : sizeof(float));
    for (std::size_t i = 0; i < n; ++i) {
      const double va = dtype == DType::f16
                            ? static_cast<double>(static_cast<const _Float16*>(a.data())[i])
                            : static_cast<double>(static_cast<const float*>(a.data())[i]);
      const double vb = dtype == DType::f16
                            ? static_cast<double>(static_cast<const _Float16*>(b.data())[i])
                            : static_cast<double>(static_cast<const float*>(b.data())[i]);
      if (va == vb) continue;
      const double err = std::abs(va - vb) / (1.0 + std::abs(vb));
      if (!(err <= tol)) {
        throw std::runtime_error(std::format("fuzz case {} out {}[{}]: opt={} ref={} err={}",
                                             case_id, k, i, va, vb, err));
      }
    }
  }
}

struct FuzzCase {
  Graph graph;
  std::vector<Storage> inputs;
};

FuzzCase generate_random_dag(HostRuntime& rt, std::mt19937& rng, DType dtype) {
  constexpr std::array<std::size_t, 8> dims{5, 8, 13, 16, 23, 31, 32, 41};
  auto pick_dim = [&] { return dims[rng() % dims.size()]; };

  const std::size_t m = pick_dim();
  const std::size_t n = pick_dim();
  const std::size_t k = pick_dim();

  GraphBuilder g;
  std::vector<Storage> ins;
  auto add_in = [&](const std::string& name, std::size_t r, std::size_t c) {
    ins.push_back(random_storage(rt, r * c, rng, dtype));
    return g.input(name, {dtype, {static_cast<Extent>(r), static_cast<Extent>(c)}});
  };

  auto x0 = add_in("x0", m, n);
  auto x1 = add_in("x1", m, n);
  auto row_vec = add_in("row", 1, n);
  auto col_vec = add_in("col", m, 1);
  auto sc_val = add_in("sc", 1, 1);
  auto a_mat = add_in("a", m, k);
  auto b_mat = add_in("b", k, n);
  auto bt_src = add_in("bt_src", n, k);

  std::vector<ValueId> pool{x0, x1};
  auto pick = [&] { return pool[rng() % pool.size()]; };

  const int depth = 3 + static_cast<int>(rng() % 7);
  for (int d = 0; d < depth; ++d) {
    const int kind = static_cast<int>(rng() % 14);
    ValueId v = x0;
    switch (kind) {
      case 0: v = g.emit(Op::add, {pick(), pick()}); break;
      case 1: v = g.emit(Op::sub, {pick(), pick()}); break;
      case 2: v = g.emit(Op::mul, {pick(), pick()}); break;
      case 3: v = g.emit(Op::maximum, {pick(), pick()}); break;
      case 4: v = g.emit(Op::relu, {pick()}); break;
      case 5: v = g.emit(Op::sigmoid, {pick()}); break;
      case 6: v = g.emit(Op::gelu, {pick()}); break;
      case 7: v = g.emit(Op::add_row, {pick(), row_vec}); break;
      case 8: v = g.emit(Op::mul_row, {pick(), row_vec}); break;
      case 9: v = g.emit(Op::mul_col, {pick(), col_vec}); break;
      case 10: v = g.emit(Op::scale, {pick(), sc_val}); break;
      case 11: {
        // Double transpose involution
        auto t = g.emit(Op::transpose, {pick()});
        v = g.emit(Op::transpose, {t});
        break;
      }
      case 12: {
        // GEMM (half of the time with transposed B to stress G3 + F2)
        if (rng() % 2 == 0) {
          v = g.emit(Op::gemm, {a_mat, b_mat});
        } else {
          auto bt = g.emit(Op::transpose, {bt_src});
          v = g.emit(Op::gemm, {a_mat, bt});
        }
        break;
      }
      case 13: {
        // Normalization / softmax
        const int norm_kind = static_cast<int>(rng() % 3);
        if (norm_kind == 0) v = g.emit(Op::softmax, {pick()});
        else if (norm_kind == 1) v = g.emit(Op::rmsnorm_no_affine, {pick()});
        else v = g.emit(Op::layernorm_no_affine, {pick()});
        break;
      }
    }
    pool.push_back(v);

    // Occasionally inject a duplicate expression (CSE) or dead branch (DCE).
    if (rng() % 4 == 0 && pool.size() >= 3) {
      auto u = pick();
      auto w = pick();
      auto d1 = g.emit(Op::add, {u, w});
      auto d2 = g.emit(Op::add, {w, u});
      pool.push_back(g.emit(Op::mul, {d1, d2}));
      (void)g.emit(Op::relu, {u});  // dead
    }
  }

  // Pick 1 to 3 outputs (exercises single-output, multi-output, and sibling fusion).
  const std::size_t n_outs = 1 + (rng() % 3);
  std::vector<ValueId> outs;
  outs.push_back(pool.back());
  for (std::size_t i = 1; i < n_outs && pool.size() > i; ++i) {
    outs.push_back(pool[pool.size() - 1 - i]);
  }

  return {std::move(g).finish(std::move(outs)), std::move(ins)};
}

}  // namespace

int main() try {
  auto& rt = HostRuntime::instance();
  const auto hw = rt.profile(Device::cpu());
  std::mt19937 rng(0x54494C45u);  // Deterministic seed for reproducible CI.

  constexpr int kCases = 110;  // 80 f32 + 30 f16 random DAGs
  OptStats total{};

  for (int tc = 0; tc < kCases; ++tc) {
    const DType dtype = tc < 80 ? DType::f32 : DType::f16;
    auto fc = generate_random_dag(rt, rng, dtype);
    OptStats st{};
    const auto plan_ref = compile(fc.graph, hw, {}, PassFlags::none());
    const auto plan_opt = compile(fc.graph, hw, {}, PassFlags::all(), &st);

    const auto out_ref = Executable(Device::cpu(), plan_ref).run(fc.inputs);
    const auto out_opt = Executable(Device::cpu(), plan_opt).run(fc.inputs);
    compare_outputs(rt, out_opt, out_ref, tc, dtype);

    total.graph_nodes_before += st.graph_nodes_before;
    total.graph_nodes_after += st.graph_nodes_after;
    total.transposes_absorbed += st.transposes_absorbed;
    total.payloads_inlined += st.payloads_inlined;
    total.l2_ops_eliminated += st.l2_ops_eliminated;
    total.l1_hoisted += st.l1_hoisted;
    total.l1_deduped += st.l1_deduped;
    total.fusions_vertical += st.fusions_vertical;
    total.fusions_epilogue += st.fusions_epilogue;
    total.fusions_sibling += st.fusions_sibling;
    total.fusions_multi_consumer += st.fusions_multi_consumer;
    total.steps_before += st.steps_before;
    total.steps_after += st.steps_after;
    total.arena_bytes_before += st.arena_bytes_before;
    total.arena_bytes_after += st.arena_bytes_after;
  }

  if (total.transposes_absorbed == 0 || total.payloads_inlined == 0 ||
      total.fusions_vertical == 0 || total.fusions_epilogue == 0 || total.fusions_sibling == 0) {
    throw std::runtime_error("fuzzer did not exercise all optimization categories");
  }

  std::cout << std::format(
      "opt_fuzz: {} random DAGs (80 f32 + 30 f16) verified! graph_nodes {}->{}, steps {}->{}, "
      "transposes_absorbed={}, inlined={}, fusions(V={}, E={}, S={}, MC={}), l1_dedup={}, arena {}->{}\n",
      kCases, total.graph_nodes_before, total.graph_nodes_after,
      total.steps_before, total.steps_after, total.transposes_absorbed, total.payloads_inlined,
      total.fusions_vertical, total.fusions_epilogue, total.fusions_sibling,
      total.fusions_multi_consumer, total.l1_deduped, total.arena_bytes_before,
      total.arena_bytes_after);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
