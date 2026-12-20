import std;
import tileir;

using namespace tileir;

static std::atomic<size_t> g_allocs{0};
static std::atomic<bool> g_track{false};

void* operator new(std::size_t sz) {
  if (g_track.load(std::memory_order_relaxed)) g_allocs.fetch_add(1, std::memory_order_relaxed);
  void* p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static void check(bool cond, std::string_view msg) {
  if (!cond) {
    std::println( "FAIL: {}", msg);
    std::exit(1);
  }
}


static void test_bf16_mixed_precision_mlp(uint64_t f32_temp_arena_bytes) {
  const int32_t B = 13, Din = 19, H = 35, Dout = 11;
  GraphBuilder gb;
  auto u_adam = nn::register_adamw_uniforms(gb);

  // Frontend explicitly builds AMP graph: F32 inputs/loss/master-weights + BF16 activations/GEMMs
  TensorId X_f32 = gb.add_input("X", Shape{B, Din}, DType::F32);
  TensorId Y_f32 = gb.add_input("Y", Shape{B, Dout}, DType::F32);
  TensorId loss_out = gb.add_output("loss", Shape{1}, DType::F32);

  // BF16 compute weights + F32 master weights (all frontend-owned)
  TensorId W1 = gb.add_state("layer1.weight.bf16", Shape{Din, H}, DType::BF16);
  TensorId b1 = gb.add_state("layer1.bias.bf16", Shape{H}, DType::BF16);
  TensorId W2 = gb.add_state("layer2.weight.bf16", Shape{H, Dout}, DType::BF16);
  TensorId b2 = gb.add_state("layer2.bias.bf16", Shape{Dout}, DType::BF16);

  TensorId W1_m = gb.add_state("layer1.weight", Shape{Din, H}, DType::F32);
  TensorId b1_m = gb.add_state("layer1.bias", Shape{H}, DType::F32);
  TensorId W2_m = gb.add_state("layer2.weight", Shape{H, Dout}, DType::F32);
  TensorId b2_m = gb.add_state("layer2.bias", Shape{Dout}, DType::F32);

  TensorId mW1 = gb.add_state("adam.m.W1", Shape{Din, H}, DType::F32);
  TensorId vW1 = gb.add_state("adam.v.W1", Shape{Din, H}, DType::F32);
  TensorId mb1 = gb.add_state("adam.m.b1", Shape{H}, DType::F32);
  TensorId vb1 = gb.add_state("adam.v.b1", Shape{H}, DType::F32);
  TensorId mW2 = gb.add_state("adam.m.W2", Shape{H, Dout}, DType::F32);
  TensorId vW2 = gb.add_state("adam.v.W2", Shape{H, Dout}, DType::F32);
  TensorId mb2 = gb.add_state("adam.m.b2", Shape{Dout}, DType::F32);
  TensorId vb2 = gb.add_state("adam.v.b2", Shape{Dout}, DType::F32);

  TensorId X = gb.cast("cast_X_bf16", X_f32, DType::BF16);
  TensorId mm1 = gb.matmul("fwd_mm1", X, W1);
  TensorId z1 = nn::bias_add(gb, "fwd_b1", mm1, b1);
  TensorId h1 = nn::relu(gb, "fwd_relu1", z1);
  TensorId mm2 = gb.matmul("fwd_mm2", h1, W2);
  TensorId pred_bf16 = nn::bias_add(gb, "fwd_b2", mm2, b2);
  TensorId pred_f32 = gb.cast("cast_pred_f32", pred_bf16, DType::F32);
  nn::mse_loss(gb, "fwd_loss", pred_f32, Y_f32, loss_out);

  TensorId dpred_f32 = nn::mse_grad(gb, "bwd_mse", pred_f32, Y_f32);
  TensorId dpred = gb.cast("cast_dpred_bf16", dpred_f32, DType::BF16);
  TensorId dW2 = gb.matmul("bwd_dW2", h1, dpred, true, false);
  TensorId db2 = gb.reduce("bwd_db2", ReduceOp::Sum, dpred, 0);
  TensorId dH1 = gb.matmul("bwd_dH1", dpred, W2, false, true);
  TensorId dZ1 = nn::relu_grad(gb, "bwd_dZ1", z1, dH1);
  TensorId dW1 = gb.matmul("bwd_dW1", X, dZ1, true, false);
  TensorId db1 = gb.reduce("bwd_db1", ReduceOp::Sum, dZ1, 0);

  // Update F32 master weights, then explicitly Cast back to BF16 compute weights
  nn::adamw_update(gb, "adamw_W1", W1_m, dW1, mW1, vW1, u_adam);
  gb.cast("sync_W1_bf16", W1_m, DType::BF16, W1);
  nn::adamw_update(gb, "adamw_b1", b1_m, db1, mb1, vb1, u_adam);
  gb.cast("sync_b1_bf16", b1_m, DType::BF16, b1);
  nn::adamw_update(gb, "adamw_W2", W2_m, dW2, mW2, vW2, u_adam);
  gb.cast("sync_W2_bf16", W2_m, DType::BF16, W2);
  nn::adamw_update(gb, "adamw_b2", b2_m, db2, mb2, vb2, u_adam);
  gb.cast("sync_b2_bf16", b2_m, DType::BF16, b2);

  auto cg_res = compile_graph(gb.graph());
  check(cg_res.has_value(), cg_res ? "" : cg_res.error().str());
  const CompiledGraph& cg = *cg_res;
  check(cg.memory_plan.temp_arena_bytes < f32_temp_arena_bytes,
        "BF16 TempArena should be smaller than F32 TempArena");

  std::mt19937 rng(42);
  std::normal_distribution<float> nw(0.0f, 0.2f), nx(0.0f, 1.0f);
  std::vector<float> W1_0(Din * H), b1_0(H), W2_0(H * Dout), b2_0(Dout);
  for (float& v : W1_0) v = nw(rng);
  for (float& v : b1_0) v = nw(rng) * 0.5f;
  for (float& v : W2_0) v = nw(rng);
  for (float& v : b2_0) v = nw(rng) * 0.5f;

  struct Batch { std::vector<float> x, y; };
  std::vector<Batch> batches(5);
  for (auto& bt : batches) {
    bt.x.resize(B * Din); bt.y.resize(B * Dout);
    for (float& v : bt.x) v = nx(rng);
    for (float& v : bt.y) v = nx(rng);
  }

  auto run_be = [&](std::unique_ptr<IBackend> be, bool check_zero_alloc) {
    auto rt_res = Runtime::create(cg, std::move(be), 2);
    check(rt_res.has_value(), "BF16 Runtime::create");
    auto& rt = *rt_res;
    // Import both F32 master weights and BF16 initial compute weights
    for (auto [nm, ptr] : std::array<std::pair<const char*, const float*>, 8>{{
             {"layer1.weight", W1_0.data()}, {"layer1.weight.bf16", W1_0.data()},
             {"layer1.bias", b1_0.data()},   {"layer1.bias.bf16", b1_0.data()},
             {"layer2.weight", W2_0.data()}, {"layer2.weight.bf16", W2_0.data()},
             {"layer2.bias", b2_0.data()},   {"layer2.bias.bf16", b2_0.data()}}}) {
      check(rt->import_state(nm, ptr).has_value(), nm);
    }

    std::vector<float> uniforms(cg.uniform_names.size(), 0.0f);
    nn::AdamWConfig cfg{};
    size_t allocs = 0;
    float first_loss = 0.0f, last_loss = 0.0f;
    for (uint64_t step = 1; step <= 5; ++step) {
      uint32_t slot = static_cast<uint32_t>((step - 1) % 2);
      std::memcpy(rt->input_ptr("X", slot), batches[step - 1].x.data(), B * Din * sizeof(float));
      std::memcpy(rt->input_ptr("Y", slot), batches[step - 1].y.data(), B * Dout * sizeof(float));
      nn::fill_adamw_uniforms(u_adam, cfg, step, uniforms);
      if (check_zero_alloc) { g_allocs.store(0); g_track.store(true); }
      rt->run(slot, uniforms);
      if (check_zero_alloc) { g_track.store(false); allocs += g_allocs.load(); }
      float loss = rt->output_ptr("loss", slot)[0];
      if (step == 1) first_loss = loss;
      if (step == 5) last_loss = loss;
    }
    if (check_zero_alloc) check(allocs == 0, "BF16 Runtime::run must have 0 allocs");
    std::vector<float> w1(Din * H), w2(H * Dout);
    check(rt->export_state("layer1.weight", w1.data()).has_value(), "export W1");
    check(rt->export_state("layer2.weight", w2.data()).has_value(), "export W2");
    return std::tuple{w1, w2, first_loss, last_loss};
  };

  auto [rw1, rw2, rl1, rl5] = run_be(std::make_unique<RefInterpBackend>(), false);
  auto [aw1, aw2, al1, al5] = run_be(std::make_unique<CpuUjitBackend>(false), true);
  auto [sw1, sw2, sl1, sl5] = run_be(std::make_unique<CpuUjitBackend>(true), true);
  (void)al1; (void)al5; (void)sl1; (void)sl5;

  auto diff = [](const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
  };
  float err_avx = std::max(diff(rw1, aw1), diff(rw2, aw2));
  float err_sse = std::max(diff(rw1, sw1), diff(rw2, sw2));
  check(err_avx < 1e-4f && err_sse < 1e-4f, "BF16 MLP backends diverged");

  std::println("[PASS] BF16 Mixed-Precision MLP (Frontend AMP + Cast + F32 Master) | TempArena={} B (vs F32 {} B) | loss {:.4f}->{:.4f} | AVX2 err={:.2e} | SSE2 err={:.2e} | step_allocs=0",
               cg.memory_plan.temp_arena_bytes, f32_temp_arena_bytes, rl1, rl5, err_avx, err_sse);
}


void test_cpp_autograd_mlp() {
  constexpr int32_t B = 8, Din = 12, H = 16, Dout = 6;
  GraphBuilder gb;
  autograd::Tape tape(gb);
  auto u_adam = nn::register_adamw_uniforms(gb);

  TensorId x_in = gb.add_input("X", Shape{B, Din});
  TensorId y_in = gb.add_input("Y", Shape{B, Dout});
  TensorId loss_out = gb.add_output("loss", Shape{1});

  TensorId w1 = gb.add_state("w1", Shape{Din, H});
  TensorId b1 = gb.add_state("b1", Shape{H});
  TensorId w2 = gb.add_state("w2", Shape{H, Dout});
  TensorId b2 = gb.add_state("b2", Shape{Dout});

  auto vx = tape.make_var(x_in, false);
  auto vy = tape.make_var(y_in, false);
  auto vw1 = tape.make_var(w1, true), vb1 = tape.make_var(b1, true);
  auto vw2 = tape.make_var(w2, true), vb2 = tape.make_var(b2, true);

  auto h = tape.silu(tape.bias_add(tape.matmul(vx, vw1), vb1));
  auto pred = tape.bias_add(tape.matmul(h, vw2), vb2);
  auto loss = tape.mse_loss(pred, vy, loss_out);
  tape.backward(loss);

  for (auto [pid, vid, nm] : std::array<std::tuple<TensorId, autograd::VarId, const char*>, 4>{
           std::tuple{w1, vw1, "w1"}, {b1, vb1, "b1"}, {w2, vw2, "w2"}, {b2, vb2, "b2"}}) {
    TensorId g = tape.grad(vid);
    check(g != kInvalidTensor, "C++ autograd missing grad");
    TensorId m = gb.add_state(std::string("m_") + nm, gb.graph().tensors[pid].shape);
    TensorId v = gb.add_state(std::string("v_") + nm, gb.graph().tensors[pid].shape);
    nn::adamw_update(gb, std::string("adam_") + nm, pid, g, m, v, u_adam);
  }

  auto cg = compile_graph(gb.graph());
  check(cg.has_value(), cg ? "" : ("C++ autograd graph compile failed: " + cg.error().str()));
  auto rt = Runtime::create(*cg, std::make_unique<CpuUjitBackend>(false), 1);
  check(rt.has_value(), "C++ autograd runtime create failed");

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  auto init_s = [&](const char* nm, size_t n) {
    std::vector<float> buf(n);
    for (float& v : buf) v = dist(rng);
    check((*rt)->import_state(nm, buf.data()).has_value(), "import state");
  };
  init_s("w1", Din * H); init_s("b1", H); init_s("w2", H * Dout); init_s("b2", Dout);

  std::vector<float> bx(B * Din), by(B * Dout);
  for (float& v : bx) v = dist(rng);
  for (float& v : by) v = dist(rng);
  std::memcpy((*rt)->input_ptr("X", 0), bx.data(), bx.size() * sizeof(float));
  std::memcpy((*rt)->input_ptr("Y", 0), by.data(), by.size() * sizeof(float));

  nn::AdamWConfig cfg{.lr = 2e-2f};
  std::vector<float> unis(cg->uniform_names.size(), 0.0f);
  float loss0 = 0.0f, loss_last = 0.0f;
  for (uint64_t step = 1; step <= 12; ++step) {
    nn::fill_adamw_uniforms(u_adam, cfg, step, unis);
    (*rt)->run(0, unis);
    float l = (*rt)->output_ptr("loss", 0)[0];
    if (step == 1) loss0 = l;
    loss_last = l;
  }
  check(loss_last < loss0 * 0.6f, "C++ autograd MLP loss did not converge");
  std::println("[PASS] Native C++23 Autograd Tape (SiLU MLP + AdamW) | loss {:.4f}->{:.4f}", loss0, loss_last);
}

int main() {
  const int32_t B = 13, Din = 19, H = 35, Dout = 11;
  GraphBuilder gb;
  auto u_adam = nn::register_adamw_uniforms(gb);

  TensorId X = gb.add_input("X", Shape{B, Din});
  TensorId Y = gb.add_input("Y", Shape{B, Dout});
  TensorId loss_out = gb.add_output("loss", Shape{1});

  TensorId W1 = gb.add_state("layer1.weight", Shape{Din, H});
  TensorId b1 = gb.add_state("layer1.bias", Shape{H});
  TensorId W2 = gb.add_state("layer2.weight", Shape{H, Dout});
  TensorId b2 = gb.add_state("layer2.bias", Shape{Dout});
  TensorId mW1 = gb.add_state("adam.m.W1", Shape{Din, H});
  TensorId vW1 = gb.add_state("adam.v.W1", Shape{Din, H});
  TensorId mb1 = gb.add_state("adam.m.b1", Shape{H});
  TensorId vb1 = gb.add_state("adam.v.b1", Shape{H});
  TensorId mW2 = gb.add_state("adam.m.W2", Shape{H, Dout});
  TensorId vW2 = gb.add_state("adam.v.W2", Shape{H, Dout});
  TensorId mb2 = gb.add_state("adam.m.b2", Shape{Dout});
  TensorId vb2 = gb.add_state("adam.v.b2", Shape{Dout});

  TensorId mm1 = gb.matmul("fwd_mm1", X, W1);
  TensorId z1 = nn::bias_add(gb, "fwd_b1", mm1, b1);
  TensorId h1 = nn::relu(gb, "fwd_relu1", z1);
  TensorId mm2 = gb.matmul("fwd_mm2", h1, W2);
  TensorId pred = nn::bias_add(gb, "fwd_b2", mm2, b2);
  nn::mse_loss(gb, "fwd_loss", pred, Y, loss_out);

  TensorId dpred = nn::mse_grad(gb, "bwd_mse", pred, Y);
  TensorId dW2 = gb.matmul("bwd_dW2", h1, dpred, true, false);
  TensorId db2 = gb.reduce("bwd_db2", ReduceOp::Sum, dpred, 0);
  TensorId dH1 = gb.matmul("bwd_dH1", dpred, W2, false, true);
  TensorId dZ1 = nn::relu_grad(gb, "bwd_dZ1", z1, dH1);
  TensorId dW1 = gb.matmul("bwd_dW1", X, dZ1, true, false);
  TensorId db1 = gb.reduce("bwd_db1", ReduceOp::Sum, dZ1, 0);

  nn::adamw_update(gb, "adamw_W1", W1, dW1, mW1, vW1, u_adam);
  nn::adamw_update(gb, "adamw_b1", b1, db1, mb1, vb1, u_adam);
  nn::adamw_update(gb, "adamw_W2", W2, dW2, mW2, vW2, u_adam);
  nn::adamw_update(gb, "adamw_b2", b2, db2, mb2, vb2, u_adam);

  auto cg_res = compile_graph(gb.graph());
  check(cg_res.has_value(), cg_res ? "" : cg_res.error().str());
  const CompiledGraph& cg = *cg_res;
  std::print("{}", dump_compiled_graph(cg, false));

  // Verify scheduler hoisted adamw_W2 ahead of end
  int adamw_w2_pos = -1;
  for (size_t i = 0; i < cg.launches.size(); ++i) {
    if (cg.launches[i].name == "adamw_W2") adamw_w2_pos = static_cast<int>(i);
  }
  check(adamw_w2_pos >= 0 && adamw_w2_pos < 15, "adamw_W2 should be hoisted");

  // Prepare deterministic weights & 5 batches
  std::mt19937 rng(42);
  std::normal_distribution<float> nw(0.0f, 0.2f), nx(0.0f, 1.0f);
  std::vector<float> W1_0(Din * H), b1_0(H), W2_0(H * Dout), b2_0(Dout);
  for (float& v : W1_0) v = nw(rng);
  for (float& v : b1_0) v = nw(rng) * 0.5f;
  for (float& v : W2_0) v = nw(rng);
  for (float& v : b2_0) v = nw(rng) * 0.5f;

  struct Batch { std::vector<float> x, y; };
  std::vector<Batch> batches(5);
  for (auto& bt : batches) {
    bt.x.resize(B * Din); bt.y.resize(B * Dout);
    for (float& v : bt.x) v = nx(rng);
    for (float& v : bt.y) v = nx(rng);
  }

  auto run_backend = [&](std::unique_ptr<IBackend> be, bool check_zero_alloc) {
    auto rt_res = Runtime::create(cg, std::move(be), 2);
    check(rt_res.has_value(), "Runtime::create failed");
    auto& rt = *rt_res;
    check(rt->import_state("layer1.weight", W1_0.data()).has_value(), "import W1");
    check(rt->import_state("layer1.bias", b1_0.data()).has_value(), "import b1");
    check(rt->import_state("layer2.weight", W2_0.data()).has_value(), "import W2");
    check(rt->import_state("layer2.bias", b2_0.data()).has_value(), "import b2");

    std::vector<float> uniforms(cg.uniform_names.size(), 0.0f);
    nn::AdamWConfig cfg{};
    size_t step_allocs = 0;

    for (uint64_t step = 1; step <= 5; ++step) {
      uint32_t slot = static_cast<uint32_t>((step - 1) % 2);
      std::memcpy(rt->input_ptr("X", slot), batches[step - 1].x.data(), B * Din * sizeof(float));
      std::memcpy(rt->input_ptr("Y", slot), batches[step - 1].y.data(), B * Dout * sizeof(float));
      nn::fill_adamw_uniforms(u_adam, cfg, step, uniforms);

      if (check_zero_alloc) { g_allocs.store(0); g_track.store(true); }
      rt->run(slot, uniforms);
      if (check_zero_alloc) { g_track.store(false); step_allocs += g_allocs.load(); }
    }
    if (check_zero_alloc) check(step_allocs == 0, "Runtime::run must perform 0 heap allocs");

    std::vector<float> out_w1(Din * H), out_w2(H * Dout);
    check(rt->export_state("layer1.weight", out_w1.data()).has_value(), "export W1");
    check(rt->export_state("layer2.weight", out_w2.data()).has_value(), "export W2");
    return std::pair{out_w1, out_w2};
  };

  auto [ref_w1, ref_w2] = run_backend(std::make_unique<RefInterpBackend>(), false);
  auto [avx_w1, avx_w2] = run_backend(std::make_unique<CpuUjitBackend>(false), true);
  auto [sse_w1, sse_w2] = run_backend(std::make_unique<CpuUjitBackend>(true), true);

  auto diff = [](const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
  };
  float err_avx = std::max(diff(ref_w1, avx_w1), diff(ref_w2, avx_w2));
  float err_sse = std::max(diff(ref_w1, sse_w1), diff(ref_w2, sse_w2));
  check(err_avx < 1e-5f && err_sse < 1e-5f, "MLP weights diverged from RefInterp oracle");

  std::println("[PASS] Whole-Step MLP via nn_ops + Generic Uniforms | AVX2 err={:.2e} | SSE2 err={:.2e} | step_allocs=0 | hoisted_adamw_W2={}<15",
               err_avx, err_sse, adamw_w2_pos);
  test_bf16_mixed_precision_mlp(cg.memory_plan.temp_arena_bytes);
  test_cpp_autograd_mlp();
  return 0;
}
