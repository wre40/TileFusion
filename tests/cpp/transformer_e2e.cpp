#include <tilefusion/optim.hpp>
#include <tilefusion/tilefusion.hpp>

import std;

namespace tf = tilefusion;

namespace {

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

std::size_t count_occurrences(std::string_view text, std::string_view token) {
  std::size_t count = 0, pos = 0;
  while ((pos = text.find(token, pos)) != std::string_view::npos) {
    ++count;
    pos += token.size();
  }
  return count;
}

struct TransformerBlock final : tf::nn::Module {
  tf::nn::RMSNorm norm1, norm2;
  tf::nn::MultiHeadAttention attn;
  tf::nn::Linear gate, up, down;

  TransformerBlock(tf::Extent d_model, tf::Extent heads, tf::Extent d_ff, tf::Device d)
      : norm1(d_model, d),
        norm2(d_model, d),
        attn(d_model, heads, true, false, d),
        gate(d_model, d_ff, d, false),
        up(d_model, d_ff, d, false),
        down(d_ff, d_model, d, false) {}

  tf::Tensor operator()(const tf::Tensor& x) const override { return forward(x, nullptr); }

  tf::Tensor forward(const tf::Tensor& x, const tf::nn::RotaryEmbedding* rotary) const {
    auto h = tf::add(x, attn.forward(norm1(x), rotary));
    auto n = norm2(h);
    return tf::add(h, down(tf::swiglu(gate(n), up(n))));
  }

  std::vector<tf::Tensor> parameters() const override {
    std::vector<tf::Tensor> all;
    for (const tf::nn::Module* m : std::array<const tf::nn::Module*, 6>{&norm1, &attn, &norm2,
                                                                        &gate, &up, &down}) {
      auto p = m->parameters();
      all.insert(all.end(), p.begin(), p.end());
    }
    return tf::nn::deduplicate_parameters(all);
  }
};

struct MiniTransformer final : tf::nn::Module {
  static constexpr tf::Extent kBatch = 2, kSeq = 8, kVocab = 16, kModel = 16, kHeads = 2, kFF = 32;

  tf::nn::Embedding embed;
  tf::nn::RotaryEmbedding rotary;
  TransformerBlock block0, block1;
  tf::nn::RMSNorm final_norm;
  tf::nn::Linear lm_head;
  bool use_checkpoint = false;

  explicit MiniTransformer(tf::Device d, bool ckpt = false)
      : embed(kVocab, kModel, d),
        rotary(kSeq, kModel / kHeads, d),
        block0(kModel, kHeads, kFF, d),
        block1(kModel, kHeads, kFF, d),
        final_norm(kModel, d),
        lm_head(kModel, kVocab, d, false),
        use_checkpoint(ckpt) {}

  tf::Tensor operator()(const tf::Tensor& tokens) const override {
    auto x = embed(tokens);
    x = use_checkpoint ? tf::checkpoint([&](const tf::Tensor& h) { return block0.forward(h, &rotary); }, x)
                       : block0.forward(x, &rotary);
    x = block1.forward(x, &rotary);
    return lm_head(final_norm(x));
  }

  std::vector<tf::Tensor> parameters() const override {
    std::vector<tf::Tensor> all;
    for (const tf::nn::Module* m : std::array<const tf::nn::Module*, 5>{&embed, &block0, &block1,
                                                                        &final_norm, &lm_head}) {
      auto p = m->parameters();
      all.insert(all.end(), p.begin(), p.end());
    }
    return tf::nn::deduplicate_parameters(all);
  }

  MiniTransformer clone() const {
    MiniTransformer copy(*this);
    auto dup = [](tf::Tensor& t) { t = tf::Tensor(t.data().copy(t.device()), true); };
    dup(copy.embed.weight);
    for (auto* b : {&copy.block0, &copy.block1}) {
      dup(b->norm1.weight);
      dup(b->norm2.weight);
      for (auto* l : {&b->attn.q_proj, &b->attn.k_proj, &b->attn.v_proj, &b->attn.o_proj,
                      &b->gate, &b->up, &b->down})
        dup(l->weight);
    }
    dup(copy.final_norm.weight);
    dup(copy.lm_head.weight);
    return copy;
  }
};

void run_transformer_e2e(tf::Device d) {
  const std::array<std::int32_t, 16> tok_vals{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  const std::array<std::int32_t, 16> tgt_vals{1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15, 8};
  auto tokens = tf::tensor_i32({MiniTransformer::kBatch, MiniTransformer::kSeq}, tok_vals, d);
  auto targets = tf::tensor_i32({MiniTransformer::kBatch, MiniTransformer::kSeq}, tgt_vals, d);
  check(tokens.dtype() == tf::DType::i32, "tokens must be i32");

  MiniTransformer eager_model(d);
  MiniTransformer comp_model = eager_model.clone();
  auto eager_params = eager_model.parameters();
  auto comp_params = comp_model.parameters();
  auto eager_opt = tf::optim::AdamW(eager_params, 0.05f);
  auto comp_opt = tf::optim::AdamW(comp_params, 0.05f);

  constexpr int kParitySteps = 3, kTotalSteps = 30;
  auto compiled = tf::compile({tokens, targets}, [&](const auto& in) {
    comp_opt.zero_grad();
    auto loss = tf::cross_entropy_loss(comp_model(in[0]), in[1]);
    loss.backward();
    tf::clip_grad_norm_(comp_params, 1.0f);
    comp_opt.step();
    return std::vector{loss};
  });
  compiled.reserve_results(kTotalSteps);

  std::vector<tf::Tensor> history;
  history.reserve(kTotalSteps);
  for (int i = 0; i < kParitySteps; ++i) {
    eager_opt.zero_grad();
    auto eloss = tf::cross_entropy_loss(eager_model(tokens), targets);
    eloss.backward();
    tf::clip_grad_norm_(eager_params, 1.0f);
    eager_opt.step();
    auto closs = compiled.run({tokens, targets}).at(0);
    const float ev = eloss.data().item(), cv = closs.data().item();
    check(std::isfinite(ev) && std::abs(ev - cv) <= 5e-4f, "eager/compiled transformer mismatch");
    history.push_back(std::move(closs));
  }

  const auto syncs_before = tf::host::HostRuntime::instance().host_syncs();
  for (int i = kParitySteps; i < kTotalSteps; ++i)
    history.push_back(compiled.run({tokens, targets}).at(0));
  check(tf::host::HostRuntime::instance().host_syncs() == syncs_before,
        "steady-state transformer replays synced host");
  check(compiled.compile_count() == 1, "transformer compiled more than once");
  if (d.is_cuda()) {
    const auto st = compiled.stats();
    check(st.captures == 2 && st.replays == std::array<std::size_t, 2>{15, 15},
          "transformer did not use steady double-graph replay");
  }

  const float first_loss = history.front().data().item();
  const float last_loss = history.back().data().item();
  check(std::isfinite(last_loss) && last_loss < first_loss * 0.25f,
        "transformer loss did not converge");
  auto preds = tf::argmax_rows(comp_model(tokens)).data().int_values();
  int correct = 0;
  for (std::size_t i = 0; i < tgt_vals.size(); ++i) correct += (preds[i] == tgt_vals[i]);
  check(correct >= 14, "transformer accuracy too low after training");

  const auto& ir = compiled.last_ir_dump().graph;
  for (std::string_view tok : {"gather_rows(", "scatter_add_rows(", "rope(", "flash_attn_causal(",
                               "swiglu(", "log_softmax(", "gather_cols(", "scatter_cols("})
    check(ir.find(tok) != std::string::npos, "missing expected op in transformer IR");

  // Activation checkpointing over block 0 must recompute attention during backward.
  MiniTransformer ckpt_model(d, true);
  auto ckpt_params = ckpt_model.parameters();
  auto ckpt_opt = tf::optim::AdamW(ckpt_params, 0.05f);
  auto ckpt_step = tf::compile({tokens, targets}, [&](const auto& in) {
    ckpt_opt.zero_grad();
    auto loss = tf::cross_entropy_loss(ckpt_model(in[0]), in[1]);
    loss.backward();
    ckpt_opt.step();
    return std::vector{loss};
  });
  const float ckpt_first = ckpt_step.run({tokens, targets}).at(0).data().item();
  float ckpt_last = ckpt_first;
  for (int i = 0; i < 6; ++i) ckpt_last = ckpt_step.run({tokens, targets}).at(0).data().item();
  check(ckpt_step.compile_count() == 1 && ckpt_last < ckpt_first,
        "checkpointed transformer failed to train");
  check(count_occurrences(ckpt_step.last_ir_dump().graph, "flash_attn_causal(") >= 3,
        "checkpointed transformer did not recompute attention");
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 1;
  auto device = std::string_view(argv[1]) == "cpu" ? tf::Device::cpu() : tf::Device::cuda();
  if (!tf::host::HostRuntime::instance().available(device)) return 77;
  run_transformer_e2e(device);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
