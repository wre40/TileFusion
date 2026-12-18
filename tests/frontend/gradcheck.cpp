#include <tilefusion/host/execution.hpp>

import std;
import tilefusion.frontend;

using namespace tilefusion;
using namespace tilefusion::frontend;

namespace {

using Args = std::span<const ValueId>;

TensorShape S(std::initializer_list<Extent> dims) { return TensorShape::from(dims); }

struct Case {
  std::string_view name;
  std::vector<TensorShape> inputs;
  TensorShape output;
  ValueId (*emit)(Tape&, Args);
  std::vector<std::string_view> required;
  std::vector<std::string_view> forbidden = {};
  std::vector<std::string_view> bwd_required = {};
};

std::vector<float> samples(TensorShape shape, unsigned seed) {
  std::minstd_rand rng(seed);
  std::vector<float> data(shape.numel());
  // Dyadic midpoints: both perturbations are exact and neither crosses a ReLU kink.
  for (auto& x : data) x = (float(rng() % 32) - 15.5f) / 16;
  return data;
}

std::vector<ValueId> bind_inputs(Tape& tape, const Case& test) {
  std::vector<ValueId> ids;
  for (auto shape : test.inputs)
    ids.push_back(tape.input(std::format("x{}", ids.size()), shape));
  return ids;
}

std::vector<ValueId> differentiate(Tape& tape, const Case& test, std::span<const float> cotangent) {
  auto x = bind_inputs(tape, test);
  auto y = test.emit(tape, x);
  auto loss = tape.sum(tape.mul(y, tape.constant(test.output, cotangent, "cotangent")));
  return tape.gradients(loss, x);
}

CompiledEntry compile_forward(Device device, const Case& test) {
  Tape tape(device);
  auto y = test.emit(tape, bind_inputs(tape, test));
  if (tape.shape(y) != test.output) throw std::runtime_error("wrong output shape");
  auto forward = std::move(tape).finish({y});
  // A backward decomposition (notably attention) may contain the very ops we want to exclude.
  const auto& graph = forward.last_ir_dump().graph;
  for (auto token : test.required)
    if (!graph.contains(token)) throw std::runtime_error(std::format("missing {} in\n{}", token, graph));
  for (auto token : test.forbidden)
    if (graph.contains(token)) throw std::runtime_error(std::format("unexpected {} in\n{}", token, graph));
  return forward;
}

void gradcheck(Device device, Eager& eager, const Case& test) try {
  std::vector<Tensor> inputs;
  unsigned seed = 1;
  for (auto shape : test.inputs) inputs.push_back(Tensor::from(shape, samples(shape, seed++)));
  const auto cotangent = samples(test.output, 42);
  auto forward = compile_forward(device, test);

  Tape live(eager, inputs);
  std::vector<Tensor> eager_grads;
  for (auto id : differentiate(live, test, cotangent)) eager_grads.push_back(live.read(id));
  Tape trace(device);
  auto gradients = differentiate(trace, test, cotangent);
  auto backward = std::move(trace).finish(std::move(gradients));
  const auto& bwd_graph = backward.last_ir_dump().graph;
  for (auto token : test.bwd_required)
    if (!bwd_graph.contains(token))
      throw std::runtime_error(std::format("missing {} in\n{}", token, bwd_graph));
  auto trace_grads = backward.run(inputs);

  // Contract on the host in double so the reference does not rely on the tested reductions.
  auto evaluate = [&](std::span<const Tensor> args) {
    const auto y = forward.run(args).at(0).values();
    double loss = 0;
    for (std::size_t i = 0; i < y.size(); ++i) loss += double(y[i]) * cotangent[i];
    return loss;
  };
  const auto hw = host::HostRuntime::instance().profile(device);
  const bool tf32 = hw.cuda && hw.cuda->tf32;
  const float h = tf32 ? (1.0f / 64) : (1.0f / 256);
  const double fd_tol = tf32 ? 2e-2 : 1e-3;
  double worst = 0;
  for (std::size_t j = 0; j < inputs.size(); ++j) {
    const auto shape = test.inputs[j];
    if (eager_grads.at(j).shape() != shape || trace_grads.at(j).shape() != shape)
      throw std::runtime_error(std::format("wrong gradient shape for x{}", j));
    const auto a = eager_grads[j].values();
    const auto b = trace_grads[j].values();
    auto perturbed = inputs;
    const auto x = inputs[j].values();
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (!(std::abs(a[i] - b[i]) <= 1e-5 * (1 + std::abs(a[i]))))
        throw std::runtime_error(std::format("x{}[{}] eager {} != trace {}", j, i, a[i], b[i]));
      auto shifted = [&](float delta) {
        auto data = x;
        data[i] += delta;
        perturbed[j] = Tensor::from(shape, data);
        return evaluate(perturbed);
      };
      const double plus = shifted(h), minus = shifted(-h);
      const double ref = (plus - minus) / (2 * h);
      for (double actual : {a[i], b[i]}) {
        const double error = std::abs(actual - ref) / (1 + std::abs(ref));
        if (!(error <= fd_tol))
          throw std::runtime_error(std::format("x{}[{}] eager {}, trace {}, finite difference {}",
                                               j, i, a[i], b[i], ref));
        worst = std::max(worst, error);
      }
    }
  }
  if (forward.compile_count() != 1) throw std::runtime_error("recompiled during finite differences");
  std::cout << test.name << " eager/trace max scaled error " << worst << std::endl;
} catch (const std::exception& e) {
  throw std::runtime_error(std::format("{}: {}", test.name, e.what()));
}

void run(Device device) {
  const auto x = S({2, 4}), row = S({4}), row2d = S({1, 4}), kv = S({3, 4}), w = S({4, 3});
  const Case cases[] = {
      {"linear", {x, w}, S({2, 3}),
       [](Tape& t, Args a) { return t.linear(a[0], a[1]); }, {"gemm("}},
      {"linear+bias 1D", {x, w, S({3})}, S({2, 3}),
       [](Tape& t, Args a) { return t.linear(a[0], a[1], a[2]); }, {"gemm_bias("}},
      {"linear 3D+bias", {S({2, 3, 4}), w, S({3})}, S({2, 3, 3}),
       [](Tape& t, Args a) { return t.linear(a[0], a[1], a[2]); }, {"gemm_bias("}},
      {"batched matmul 3D", {S({2, 3, 4}), S({2, 4, 3})}, S({2, 3, 3}),
       [](Tape& t, Args a) { return t.matmul(a[0], a[1]); }, {"gemm("}},
      {"4D broadcast mul+add", {S({2, 3, 2, 2}), S({1, 3, 1, 1}), S({1, 3, 1, 1})}, S({2, 3, 2, 2}),
       [](Tape& t, Args a) { return t.add(t.mul(a[0], a[1]), a[2]); }, {"mul(", "add("}},
      {"reshape+permute", {S({2, 3, 4})}, S({2, 2, 3, 2}),
       [](Tape& t, Args a) {
         return t.permute(t.reshape(a[0], S({2, 3, 2, 2})), PermuteParams::from({0, 2, 1, 3}));
       }, {"reshape(", "permute("}},

      {"causal", {kv, kv, kv}, kv,
       [](Tape& t, Args a) { return t.attention(a[0], a[1], a[2], true); }, {"flash_attn_causal("}},
      {"full", {x, kv, kv}, x,
       [](Tape& t, Args a) { return t.attention(a[0], a[1], a[2]); }, {"flash_attn_full("}},
      {"decode", {row2d, kv, kv}, row2d,
       [](Tape& t, Args a) { return t.attention(a[0], a[1], a[2]); }, {"flash_decode("}},
      {"additive mask", {x, kv, kv, S({2, 3})}, x,
       [](Tape& t, Args a) { return t.attention(a[0], a[1], a[2], false, a[3]); },
       {"gemm(", "add(", "softmax("}, {"flash_"}},

      {"RMSNorm", {x, row}, x,
       [](Tape& t, Args a) { return t.norm(a[0], false, a[1]); }, {"rmsnorm("}},
      {"RMSNorm plain", {x}, x,
       [](Tape& t, Args a) { return t.norm(a[0], false); }, {"rmsnorm_no_affine("}},
      {"LayerNorm", {x, row, row}, x,
       [](Tape& t, Args a) { return t.norm(a[0], true, a[1], a[2]); }, {"layernorm("}},
      {"LayerNorm plain", {x}, x,
       [](Tape& t, Args a) { return t.norm(a[0], true); }, {"layernorm_no_affine("}},
      {"LayerNorm weight only", {x, row}, x,
       [](Tape& t, Args a) { return t.norm(a[0], true, a[1]); }, {"layernorm_no_affine(", "mul_row("}},

      {"conv 1x1 NCHW", {S({1, 2, 2, 3}), S({3, 2, 1, 1})}, S({1, 3, 2, 3}),
       [](Tape& t, Args a) { return t.conv2d(a[0], a[1], Conv2d{1, 0, 1}); },
       {"gemm("}, {"conv2d_"}},
      {"conv overlapping im2col NCHW", {S({1, 2, 2, 3}), S({3, 2, 2, 2})}, S({1, 3, 1, 2}),
       [](Tape& t, Args a) { return t.conv2d(a[0], a[1], Conv2d{1, 0, 1}); },
       {"conv2d_im2col("}, {"winograd", "depthwise"}},
      {"conv 3x3 winograd NCHW", {S({1, 2, 3, 4}), S({3, 2, 3, 3})}, S({1, 3, 3, 4}),
       [](Tape& t, Args a) { return t.conv2d(a[0], a[1], Conv2d{1, 1, 1}); },
       {"conv2d_winograd_3x3("}, {"conv2d_im2col("}},
      {"conv 3x3 strided im2col NCHW", {S({1, 2, 3, 4}), S({3, 2, 3, 3})}, S({1, 3, 2, 2}),
       [](Tape& t, Args a) { return t.conv2d(a[0], a[1], Conv2d{2, 1, 1}); },
       {"conv2d_im2col("}, {"winograd"}},
      {"conv depthwise NCHW", {S({1, 2, 3, 3}), S({2, 1, 2, 2})}, S({1, 2, 2, 2}),
       [](Tape& t, Args a) { return t.conv2d(a[0], a[1], Conv2d{2, 1, 2}); },
       {"conv2d_depthwise("}, {"conv2d_im2col("}},

      {"scaled attention", {x, kv, kv}, x,
       [](Tape& t, Args a) { return t.attention(a[0], a[1], a[2], false, {}, AttentionParams{-0.25}); },
       {"flash_attn_full(", "scale=-0.25"}},
      {"scaled masked", {x, kv, kv, S({2, 3})}, x,
       [](Tape& t, Args a) { return t.attention(a[0], a[1], a[2], true, a[3], AttentionParams{0.25}); },
       {"softmax(", "scale("}, {"flash_"}},
      {"RMSNorm eps", {x, row}, x,
       [](Tape& t, Args a) { return t.norm(a[0], false, a[1], {}, NormParams{0.2}); },
       {"rmsnorm(", "eps=0.2"}},
      {"LayerNorm eps", {x}, x,
       [](Tape& t, Args a) { return t.norm(a[0], true, {}, {}, NormParams{0.125}); },
       {"layernorm_no_affine(", "eps=0.125"}},
      {"softmax", {x}, x,
       [](Tape& t, Args a) { return t.softmax(a[0]); }, {"softmax("}},
      {"SwiGLU", {x, x}, x,
       [](Tape& t, Args a) { return t.swiglu(a[0], a[1]); }, {"swiglu("}},
      {"SiLU", {x}, x, [](Tape& t, Args a) { return t.silu(a[0]); }, {"sigmoid(", "mul("}},
      {"GELU", {x}, x, [](Tape& t, Args a) { return t.gelu(a[0]); }, {"gelu("}},
      {"ReLU", {x}, x, [](Tape& t, Args a) { return t.relu(a[0]); }, {"relu("}},
      {"sub", {x, x}, x, [](Tape& t, Args a) { return t.sub(a[0], a[1]); }, {"sub("}},
      {"mul_col", {x, S({2, 1})}, x, [](Tape& t, Args a) { return t.mul_col(a[0], a[1]); }, {"mul_col("}},
      {"sub_col", {x, S({2, 1})}, x, [](Tape& t, Args a) { return t.sub_col(a[0], a[1]); }, {"sub_col("}},
      {"sum rows", {x}, S({2, 1}),
       [](Tape& t, Args a) { return t.emit(Op::sum_rows, {a[0]}); }, {"sum_rows("}},
      {"reduce_sum 2D->1D", {x}, S({2}),
       [](Tape& t, Args a) { return t.emit(Op::reduce_sum, {a[0]}); }, {"reduce_sum("}},
      {"sum columns", {x}, row,
       [](Tape& t, Args a) { return t.sum_cols(a[0]); }, {"transpose(", "reduce_sum("}},
      {"log_softmax", {x}, x,
       [](Tape& t, Args a) { return t.log_softmax(a[0]); }, {"log_softmax("}},
      {"RoPE single", {x}, x,
       [](Tape& t, Args a) {
         auto c = t.constant(S({2, 2}), std::array{1.f, 0.5f, 0.8f, -0.6f}, "cos");
         auto s = t.constant(S({2, 2}), std::array{0.f, 0.866f, 0.6f, 0.8f}, "sin");
         return t.rope(a[0], c, s);
       }, {"rope("}},
      {"MultiHeadAttn 3D causal+RoPE", {S({2, 3, 8}), S({2, 3, 8}), S({2, 3, 8})}, S({2, 3, 8}),
       [](Tape& t, Args a) {
         auto c = t.constant(S({3, 2}), std::array{1.f, 0.5f, 0.8f, -0.6f, -0.3f, 0.9f}, "cos");
         auto s = t.constant(S({3, 2}), std::array{0.f, 0.866f, 0.6f, 0.8f, 0.95f, 0.4f}, "sin");
         return t.multi_head_attention(a[0], a[1], a[2], 2, true, c, s);
       }, {"permute(", "rope(", "flash_attn_causal("}, {},
       {"flash_attn_bwd_dq_causal(", "flash_attn_bwd_dkv_causal("}},
      {"FlashAttn tiled causal multi-block", {S({19, 8}), S({23, 8}), S({23, 8})}, S({19, 8}),
       [](Tape& t, Args a) { return t.attention(a[0], a[1], a[2], true); },
       {"flash_attn_causal("}, {"softmax("},
       {"flash_attn_bwd_dq_causal(", "flash_attn_bwd_dkv_causal("}},
      {"FlashAttn tiled full multi-block", {S({19, 8}), S({23, 8}), S({23, 8})}, S({19, 8}),
       [](Tape& t, Args a) { return t.attention(a[0], a[1], a[2], false); },
       {"flash_attn_full("}, {"softmax("},
       {"flash_attn_bwd_dq_full(", "flash_attn_bwd_dkv_full("}},
      {"GroupNorm NCHW zero-permute", {S({2, 4, 2, 2}), S({4}), S({4})}, S({2, 4, 2, 2}),
       [](Tape& t, Args a) { return t.group_norm(a[0], 2, a[1], a[2], NormParams{0.05}); },
       {"reshape(", "layernorm_no_affine("}, {"permute("}},
      {"Conv2d batched Winograd+bias NCHW", {S({2, 2, 3, 3}), S({3, 2, 3, 3}), S({3})}, S({2, 3, 3, 3}),
       [](Tape& t, Args a) {
         return t.conv2d(a[0], a[1], Conv2d{1, 1, 1}, a[2]);
       }, {"conv2d_winograd_3x3(", "add_row("}},
      {"AvgPool2d NCHW batched", {S({2, 3, 3, 3})}, S({2, 3, 2, 2}),
       [](Tape& t, Args a) { return t.avg_pool2d(a[0], Pool2d{2, 2, 1, 0}); },
       {"avg_pool2d("}},
      {"MaxPool2d NCHW batched overlapping", {S({2, 3, 3, 3})}, S({2, 3, 2, 2}),
       [](Tape& t, Args a) {
         std::vector<float> ramp(54);
         for (std::size_t i = 0; i < ramp.size(); ++i) ramp[i] = float(i) * 0.03125f;
         return t.max_pool2d(t.add(a[0], t.constant(S({2, 3, 3, 3}), ramp, "ramp")),
                             Pool2d{3, 3, 2, 1});
       },
       {"spatial_unfold(", "row_max("}},
      {"GlobalAvgPool2d NCHW zero-permute", {S({2, 3, 3, 3})}, S({2, 3}),
       [](Tape& t, Args a) { return t.global_avg_pool2d(a[0]); },
       {"reshape(", "reduce_sum("}, {"permute("}},
  };
  Eager eager(device);
  for (const auto& test : cases) gradcheck(device, eager, test);

  // Finite-difference gradcheck for 2D i32-indexed embedding + 3D cross_entropy -> 0-D scalar.
  {
    const std::vector<std::int32_t> tok_ids{2, 0, 2, 3, 1, 0};
    const std::vector<std::int32_t> tgt_ids{1, 3, 0, 2, 2, 1};
    const auto tok = Tensor::from_i32(S({2, 3}), tok_ids, device);
    const auto tgt = Tensor::from_i32(S({2, 3}), tgt_ids, device);
    std::vector<float> emb_data(4 * 5), proj_data(5 * 4);
    for (std::size_t i = 0; i < emb_data.size(); ++i) emb_data[i] = 0.25f * std::sin(float(i) + 1.f);
    for (std::size_t i = 0; i < proj_data.size(); ++i) proj_data[i] = 0.25f * std::cos(float(i) + 2.f);
    auto run_eval = [&](std::span<const float> e, std::span<const float> p) {
      Tape t(device);
      auto te = t.input("e", S({4, 5})), tp = t.input("p", S({5, 4}));
      auto ti = t.input("tok", S({2, 3}), DType::i32), ty = t.input("tgt", S({2, 3}), DType::i32);
      auto loss = t.cross_entropy(t.linear(t.embedding(te, ti), tp), ty);
      if (t.shape(loss).rank() != 0) throw std::runtime_error("cross_entropy must return 0-D scalar");
      auto grads = t.gradients(loss, std::array{te, tp});
      auto entry = std::move(t).finish({loss, grads[0], grads[1]});
      return entry.run(std::array{Tensor::from(S({4, 5}), e, device),
                                  Tensor::from(S({5, 4}), p, device), tok, tgt});
    };
    const auto base = run_eval(emb_data, proj_data);
    const auto ge = base[1].values(), gp = base[2].values();
    const auto hw = host::HostRuntime::instance().profile(device);
    const bool tf32 = hw.cuda && hw.cuda->tf32;
    const float eps = tf32 ? 1e-2f : 1e-3f;
    const double fd_tol = tf32 ? 2e-2 : 1e-3;
    double worst = 0;
    auto check_fd = [&](std::vector<float>& buf, const std::vector<float>& analytic, bool is_emb) {
      for (std::size_t i = 0; i < buf.size(); ++i) {
        const float orig = buf[i];
        buf[i] = orig + eps;
        const double hi = run_eval(is_emb ? buf : emb_data, is_emb ? proj_data : buf)[0].item();
        buf[i] = orig - eps;
        const double lo = run_eval(is_emb ? buf : emb_data, is_emb ? proj_data : buf)[0].item();
        buf[i] = orig;
        const double num = (hi - lo) / (2.0 * eps);
        const double err = std::abs(analytic[i] - num) / (1.0 + std::abs(num));
        if (!(err <= fd_tol))
          throw std::runtime_error(std::format("embedding+ce grad mismatch at {}: {} vs {}", i, analytic[i], num));
        worst = std::max(worst, err);
      }
    };
    check_fd(emb_data, ge, true);
    check_fd(proj_data, gp, false);
    std::cout << "embedding+cross_entropy (2D->3D i32) max fd error " << worst << "\n";
  }

  // All-tie MaxPool2d in NCHW [1, 2, 2, 2]: gradient must go exclusively to top-left (0,0) per channel.
  {
    Tape t(device);
    auto x = t.input("x", S({1, 2, 2, 2}));
    auto y = t.max_pool2d(x, Pool2d{2, 2, 2, 0});
    auto loss = t.sum(y);
    auto g = t.gradients(loss, std::array{x}).front();
    auto entry = std::move(t).finish({g});
    auto out = entry.run(std::array{Tensor::from(S({1, 2, 2, 2}), std::vector<float>(8, 1.f), device)})[0].values();
    for (std::size_t c = 0; c < 2; ++c) {
      if (out[c * 4] != 1.f || out[c * 4 + 1] != 0.f || out[c * 4 + 2] != 0.f || out[c * 4 + 3] != 0.f)
        throw std::runtime_error("MaxPool2d tie-breaking double-counted gradient");
    }
    std::cout << "MaxPool2d tie-breaking gradient conservation: exact\n";
  }
}

void invalid_inputs(Device device) {
  auto rejects = [](std::string_view name, auto f) {
    try {
      f();
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error(std::format("accepted {}", name));
  };
  Tape t(device);
  auto x = t.input("x", S({2, 4})), row = t.input("row", S({4}));
  auto img = t.input("img", S({1, 2, 2, 2})), kw = t.input("kw", S({2, 2, 1, 1}));
  rejects("non-scalar loss", [&] { t.gradients(x, std::array{x}); });
  rejects("RMSNorm bias", [&] { t.norm(x, false, row, row); });
  rejects("wrong mask shape", [&] { t.attention(x, x, x, false, row); });
  rejects("zero convolution stride", [&] { t.conv2d(img, kw, Conv2d{0, 0, 1}); });
}

}  // namespace

int main(int argc, char** argv) try {
  const std::string_view backend = argc == 2 ? argv[1] : "";
  if (backend != "cpu" && backend != "cuda") throw std::invalid_argument("expected cpu or cuda");
  const auto device = backend == "cpu" ? Device::cpu() : Device::cuda();
  auto& rt = host::HostRuntime::instance();
  if (!rt.compiled(device.type) || !rt.available(device)) return 77;
  invalid_inputs(device);
  run(device);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
