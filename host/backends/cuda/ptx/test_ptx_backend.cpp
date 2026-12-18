#include "ptx_emitter.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace tilefusion;
using namespace tilefusion::host::detail;

namespace {

common::HardwareProfile make_profile(int sm, std::uint64_t smem_bytes, std::uint32_t max_stages, bool tf32) {
  common::HardwareProfile hw{};
  hw.simd_vl = 32;
  hw.max_warps_per_block = 32;
  hw.max_warps_per_unit = (sm == 80) ? 64 : 48;
  hw.warp_schedulers_per_unit = 4;
  hw.max_pipeline_stages = max_stages;
  hw.reg_per_unit_bytes = 262144;
  hw.reg_per_block_bytes = 262144;
  hw.reg_per_thread_bytes = 1020;  // 255 * 4B
  hw.onchip_budget_bytes = smem_bytes;
  hw.dot_min_m = 16;
  hw.dot_min_n = 8;
  hw.dot_min_k = 16;
  hw.sector_bytes = 32;
  hw.cuda = common::HardwareProfile::CudaInfo{0, sm, 12090, 84, tf32};
  return hw;
}

pce::StridedView make_im2col_view(int H, int W, int C, int R, int S) {
  pce::StridedView v{};
  v.n_row = 2; v.n_col = 3;
  v.modes[0] = {H, W * C}; v.modes[1] = {W, C};
  v.modes[2] = {R, W * C}; v.modes[3] = {S, C}; v.modes[4] = {C, 1};
  return v;
}

ScheduledKernel build_rmsnorm(DType dt) {
  pce::Program p; p.name = "rmsnorm_f16";
  p.tensors = {{"x", {"M", "N"}, dt}, {"w", {"1", "N"}, dt}, {"y", {"M", "N"}, dt}};
  p.grid = {{"M", 1}}; p.full_axes = {{"M", 1024}, {"N", 1024}};
  pce::Payload pl; pl.params = {{{1, 1024}, dt}, {{1, 1024}, dt}};
  pl.ops = {
      {pce::Op::mul, {0, 0}, {{1, 1024}, DType::f32}},
      {pce::Op::row_sum, {2}, {{1, 1}, DType::f32}},
      {pce::Op::dim_extent, {}, {{1, 1}, DType::f32}, 0.f, "N"},
      {pce::Op::div, {3, 4}, {{1, 1}, DType::f32}},
      {pce::Op::literal, {}, {{1, 1}, DType::f32}, 1e-6f},
      {pce::Op::add, {5, 6}, {{1, 1}, DType::f32}},
      {pce::Op::rsqrt, {7}, {{1, 1}, DType::f32}},
      {pce::Op::mul, {0, 8}, {{1, 1024}, DType::f32}},
      {pce::Op::mul, {9, 1}, {{1, 1024}, DType::f32}},
  };
  pl.results = {10}; p.payloads = {pl};
  p.body.bindings = {pce::Slice{0, {0, std::nullopt}, {{1, 1024}, dt}},
                     pce::Slice{1, {std::nullopt, std::nullopt}, {{1, 1024}, dt}},
                     pce::Call{0, {0, 1}}};
  p.stores = {{{0, std::nullopt}, 2}};
  return {{p}, {1, 1024, 1, 4, 1, 1, 1}, {1024, 1024, 1, 1, 0}};
}

ScheduledKernel build_swiglu(DType dt) {
  pce::Program p; p.name = "swiglu_f16";
  p.tensors = {{"g", {"M", "N"}, dt}, {"u", {"M", "N"}, dt}, {"y", {"M", "N"}, dt}};
  p.grid = {{"M", 1}, {"N", 1024}}; p.full_axes = {{"M", 1024}, {"N", 4096}};
  pce::Payload pl; pl.params = {{{1, 1024}, dt}, {{1, 1024}, dt}};
  pl.ops = {{pce::Op::silu, {0}, {{1, 1024}, DType::f32}}, {pce::Op::mul, {2, 1}, {{1, 1024}, DType::f32}}};
  pl.results = {3}; p.payloads = {pl};
  p.body.bindings = {pce::Slice{0, {0, 1}, {{1, 1024}, dt}}, pce::Slice{1, {0, 1}, {{1, 1024}, dt}}, pce::Call{0, {0, 1}}};
  p.stores = {{{0, 1}, 2}};
  return {{p}, {1, 1024, 1, 4, 1, 1, 1}, {1024, 4096, 1, 1, 0}};
}

ScheduledKernel build_gemm_bias_silu(DType dt, std::size_t bm, std::size_t bn, std::size_t bk,
                                     std::size_t stages, std::size_t split_k, const std::string& name) {
  pce::Program p; p.name = name;
  p.tensors = {{"a", {"M", "K"}, dt}, {"b", {"K", "N"}, dt}, {"bias", {"1", "N"}, dt}, {"c", {"M", "N"}, dt}};
  p.grid = {{"M", bm}, {"N", bn}}; p.full_axes = {{"M", 2048}, {"N", 2048}, {"K", 2048}};
  pce::Payload step_pl; step_pl.params = {{{bm, bn}, DType::f32}, {{bm, bk}, dt}, {{bk, bn}, dt}};
  step_pl.ops = {{pce::Op::dot, {1, 2}, {{bm, bn}, DType::f32}}, {pce::Op::add, {0, 3}, {{bm, bn}, DType::f32}}};
  step_pl.results = {4};
  pce::Payload ep_pl; ep_pl.params = {{{bm, bn}, DType::f32}, {{1, bn}, dt}};
  ep_pl.ops = {{pce::Op::add, {0, 1}, {{bm, bn}, DType::f32}}, {pce::Op::silu, {2}, {{bm, bn}, DType::f32}}};
  ep_pl.results = {3};
  p.payloads = {step_pl, ep_pl};

  pce::Reduce red; red.axis = {"K", bk}; red.inits = {{{{bm, bn}, DType::f32}, 0.f}};
  red.step.bindings = {pce::Slice{0, {0, 2}, {{bm, bk}, dt}}, pce::Slice{1, {2, 1}, {{bk, bn}, dt}},
                       pce::Call{0, {0, 1, 2}}};
  red.step.results = {3}; p.reduce = red;
  p.body.bindings = {pce::Slice{2, {std::nullopt, 1}, {{1, bn}, dt}}, pce::Call{1, {0, 1}}};
  p.stores = {{{0, 1}, 2}};
  return {{p}, {bm, bn, bk, 4, stages, split_k, 8}, {2048, 2048, 2048, 1, 0}};
}

ScheduledKernel build_flash_attn(DType dt, std::size_t bm, std::size_t bn, std::size_t d, std::size_t stages) {
  pce::Program p; p.name = "flash_attn_causal_f16";
  p.tensors = {{"q", {"M", "D"}, dt}, {"k", {"K", "D"}, dt}, {"v", {"K", "D"}, dt}, {"o", {"M", "D"}, dt}};
  p.grid = {{"M", bm}}; p.full_axes = {{"M", 1024}, {"K", 1024}, {"D", d}};
  p.prologue.bindings = {pce::Slice{0, {0, std::nullopt}, {{bm, d}, dt}}, pce::Coord{0, {{bm, 1}, DType::f32}}};

  pce::Payload step_pl;
  step_pl.params = {{{bm, d}, dt}, {{bm, 1}, DType::f32}, {{bm, d}, DType::f32},
                    {{bm, 1}, DType::f32}, {{bm, 1}, DType::f32},
                    {{bn, d}, dt}, {{bn, d}, dt}, {{1, bn}, DType::f32}};
  step_pl.ops = {
      {pce::Op::transpose, {5}, {{d, bn}, dt}},
      {pce::Op::dot, {0, 8}, {{bm, bn}, DType::f32}},
      {pce::Op::literal, {}, {{1, 1}, DType::f32}, 0.125f},
      {pce::Op::mul, {9, 10}, {{bm, bn}, DType::f32}},
      {pce::Op::ge, {1, 7}, {{bm, bn}, DType::f32}},
      {pce::Op::literal, {}, {{1, 1}, DType::f32}, -1e9f},
      {pce::Op::select, {12, 11, 13}, {{bm, bn}, DType::f32}},
      {pce::Op::row_max, {14}, {{bm, 1}, DType::f32}},
      {pce::Op::ge, {15, 3}, {{bm, 1}, DType::f32}},
      {pce::Op::select, {16, 15, 3}, {{bm, 1}, DType::f32}},  // m_new = 17
      {pce::Op::sub, {3, 17}, {{bm, 1}, DType::f32}},
      {pce::Op::exp, {18}, {{bm, 1}, DType::f32}},            // alpha = 19
      {pce::Op::sub, {14, 17}, {{bm, 1}, DType::f32}},
      {pce::Op::exp, {20}, {{bm, 1}, DType::f32}},            // p = 21
      {pce::Op::row_sum, {21}, {{bm, 1}, DType::f32}},
      {pce::Op::mul, {4, 19}, {{bm, 1}, DType::f32}},
      {pce::Op::add, {23, 22}, {{bm, 1}, DType::f32}},        // l_new = 24
      {pce::Op::mul, {2, 19}, {{bm, d}, DType::f32}},         // acc_s = 25
      {pce::Op::dot, {21, 6}, {{bm, d}, DType::f32}},         // pv = 26
      {pce::Op::add, {25, 26}, {{bm, d}, DType::f32}},        // acc_new = 27
  };
  step_pl.results = {27, 17, 24};
  pce::Payload ep_pl; ep_pl.params = {{{bm, d}, DType::f32}, {{bm, 1}, DType::f32}};
  ep_pl.ops = {{pce::Op::div, {0, 1}, {{bm, d}, DType::f32}}}; ep_pl.results = {2};
  p.payloads = {step_pl, ep_pl};

  pce::Reduce red; red.axis = {"K", bn}; red.upper = pce::Bound{0, bm};
  red.inits = {{{{bm, d}, DType::f32}, 0.f}, {{{bm, 1}, DType::f32}, -1e9f}, {{{bm, 1}, DType::f32}, 0.f}};
  red.step.bindings = {pce::Slice{1, {1, std::nullopt}, {{bn, d}, dt}},
                       pce::Slice{2, {1, std::nullopt}, {{bn, d}, dt}},
                       pce::Coord{1, {{1, bn}, DType::f32}},
                       pce::Call{0, {0, 1, 2, 3, 4, 5, 6, 7}}};
  red.step.results = {8, 9, 10}; p.reduce = red;
  p.body.bindings = {pce::Call{1, {2, 4}}};
  p.stores = {{{0, std::nullopt}, 5}};
  return {{p}, {bm, d, bn, 4, stages, 1, 1}, {1024, d, 1024, 16, 0}};
}

ScheduledKernel build_conv2d_im2col(DType dt) {
  pce::Program p; p.name = "conv2d_im2col_bias_relu_f16";
  p.tensors = {{"x", {"M", "K"}, dt}, {"w", {"K", "N"}, dt}, {"b", {"1", "N"}, dt}, {"y", {"M", "N"}, dt}};
  p.grid = {{"M", 64}, {"N", 64}}; p.full_axes = {{"M", 3136}, {"N", 64}, {"K", 576}};
  pce::Payload s_pl; s_pl.params = {{{64, 64}, DType::f32}, {{64, 32}, dt}, {{32, 64}, dt}};
  s_pl.ops = {{pce::Op::dot, {1, 2}, {{64, 64}, DType::f32}}, {pce::Op::add, {0, 3}, {{64, 64}, DType::f32}}};
  s_pl.results = {4};
  pce::Payload e_pl; e_pl.params = {{{64, 64}, DType::f32}, {{1, 64}, dt}};
  e_pl.ops = {{pce::Op::add, {0, 1}, {{64, 64}, DType::f32}},
              {pce::Op::literal, {}, {{1, 1}, DType::f32}, 0.f},
              {pce::Op::ge, {2, 3}, {{64, 64}, DType::f32}},
              {pce::Op::select, {4, 2, 3}, {{64, 64}, DType::f32}}};
  e_pl.results = {5}; p.payloads = {s_pl, e_pl};

  pce::Slice x_sl{0, {0, 2}, {{64, 32}, dt}, 0.f, make_im2col_view(56, 56, 64, 3, 3), true};
  pce::Reduce red; red.axis = {"K", 32}; red.inits = {{{{64, 64}, DType::f32}, 0.f}};
  red.step.bindings = {x_sl, pce::Slice{1, {2, 1}, {{32, 64}, dt}}, pce::Call{0, {0, 1, 2}}};
  red.step.results = {3}; p.reduce = red;
  p.body.bindings = {pce::Slice{2, {std::nullopt, 1}, {{1, 64}, dt}}, pce::Call{1, {0, 1}}};
  p.stores = {{{0, 1}, 2}};
  return {{p}, {64, 64, 32, 4, 3, 1, 8}, {3136, 64, 576, 1, 0}};
}

ScheduledKernel build_adamw(DType dt) {
  pce::Program p; p.name = "adamw_step_f16";
  p.tensors = {{"p", {"M", "N"}, dt}, {"g", {"M", "N"}, dt}, {"m", {"M", "N"}, dt}, {"v", {"M", "N"}, dt},
               {"p_out", {"M", "N"}, dt}, {"m_out", {"M", "N"}, dt}, {"v_out", {"M", "N"}, dt}};
  p.grid = {{"M", 1}, {"N", 1024}}; p.full_axes = {{"M", 1024}, {"N", 1024}};
  pce::Payload pl; pl.params = {{{1, 1024}, dt}, {{1, 1024}, dt}, {{1, 1024}, dt}, {{1, 1024}, dt}};
  pl.ops = {
      {pce::Op::literal, {}, {{1, 1}, DType::f32}, 0.9f}, {pce::Op::literal, {}, {{1, 1}, DType::f32}, 0.1f},
      {pce::Op::mul, {2, 4}, {{1, 1024}, DType::f32}}, {pce::Op::mul, {1, 5}, {{1, 1024}, DType::f32}},
      {pce::Op::add, {6, 7}, {{1, 1024}, DType::f32}},  // m_new = 8
      {pce::Op::literal, {}, {{1, 1}, DType::f32}, 0.999f}, {pce::Op::literal, {}, {{1, 1}, DType::f32}, 0.001f},
      {pce::Op::mul, {1, 1}, {{1, 1024}, DType::f32}}, {pce::Op::mul, {3, 9}, {{1, 1024}, DType::f32}},
      {pce::Op::mul, {11, 10}, {{1, 1024}, DType::f32}}, {pce::Op::add, {12, 13}, {{1, 1024}, DType::f32}},  // v_new = 14
      {pce::Op::sqrt, {14}, {{1, 1024}, DType::f32}}, {pce::Op::literal, {}, {{1, 1}, DType::f32}, 1e-8f},
      {pce::Op::add, {15, 16}, {{1, 1024}, DType::f32}}, {pce::Op::div, {8, 17}, {{1, 1024}, DType::f32}},
      {pce::Op::literal, {}, {{1, 1}, DType::f32}, 1e-3f}, {pce::Op::mul, {18, 19}, {{1, 1024}, DType::f32}},
      {pce::Op::sub, {0, 20}, {{1, 1024}, DType::f32}},  // p_new = 21
  };
  pl.results = {21, 8, 14}; p.payloads = {pl};
  p.body.bindings = {pce::Slice{0, {0, 1}, {{1, 1024}, dt}}, pce::Slice{1, {0, 1}, {{1, 1024}, dt}},
                     pce::Slice{2, {0, 1}, {{1, 1024}, dt}}, pce::Slice{3, {0, 1}, {{1, 1024}, dt}},
                     pce::Call{0, {0, 1, 2, 3}}};
  p.stores = {{{0, 1}, 4}, {{0, 1}, 5}, {{0, 1}, 6}};
  return {{p}, {1, 1024, 1, 4, 1, 1, 1}, {1024, 1024, 1, 1, 0}};
}

int run_ptxas(const std::string& ptxas_bin, const std::string& name, const cuda::ptx::PtxKernel& k, int sm) {
  const std::string ptx_path = "/tmp/tf_v2_" + name + ".ptx";
  const std::string cubin_path = "/tmp/tf_v2_" + name + ".cubin";
  { std::ofstream f(ptx_path); f << k.ptx; }
  const std::string cmd = ptxas_bin + " -O3 --verbose -arch=sm_" + std::to_string(sm) +
                          " " + ptx_path + " -o " + cubin_path + " 2>&1";
  auto t0 = std::chrono::steady_clock::now();
  FILE* pipe = popen(cmd.c_str(), "r");
  std::string out; char buf[256];
  while (pipe && std::fgets(buf, sizeof(buf), pipe)) out += buf;
  int rc = pipe ? pclose(pipe) : -1;
  double ptxas_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "[" << name << " sm_" << sm << "] warps=" << k.warps << " smem=" << k.shared
            << "B ptx=" << k.ptx.size() << "B ptxas=" << ptxas_ms << "ms rc=" << rc << "\n";
  for (std::size_t pos = 0; pos < out.size();) {
    std::size_t nl = out.find('\n', pos);
    std::string ln = out.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
    if (ln.find("registers") != std::string::npos || ln.find("spill") != std::string::npos || rc != 0)
      std::cout << "  " << ln << "\n";
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }
  return rc;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string ptxas_bin = (argc > 1) ? argv[1] : "ptxas";
  const auto hw89 = make_profile(89, 101376, 4, true);
  const auto hw80 = make_profile(80, 163840, 5, true);

  struct Case { std::string tag; ScheduledKernel sk; common::HardwareProfile hw; DType dt; };
  std::vector<Case> cases = {
      {"rmsnorm_f16", build_rmsnorm(DType::f16), hw89, DType::f16},
      {"swiglu_f16", build_swiglu(DType::f16), hw89, DType::f16},
      {"gemm_bias_silu_f16", build_gemm_bias_silu(DType::f16, 128, 128, 32, 3, 1, "gemm_bias_silu_f16"), hw89, DType::f16},
      {"gemm_tf32_f32", build_gemm_bias_silu(DType::f32, 64, 64, 16, 3, 1, "gemm_tf32_f32"), hw89, DType::f32},
      {"gemm_splitk4_f16", build_gemm_bias_silu(DType::f16, 128, 128, 32, 3, 4, "gemm_splitk4_f16"), hw89, DType::f16},
      {"flash_attn_causal_f16", build_flash_attn(DType::f16, 64, 64, 64, 2), hw89, DType::f16},
      {"conv2d_im2col_bias_relu_f16", build_conv2d_im2col(DType::f16), hw89, DType::f16},
      {"adamw_step_f16", build_adamw(DType::f16), hw89, DType::f16},
      {"gemm_bias_silu_f16_a100", build_gemm_bias_silu(DType::f16, 128, 128, 32, 4, 1, "gemm_bias_silu_f16"), hw80, DType::f16},
      {"flash_attn_causal_f16_a100", build_flash_attn(DType::f16, 64, 64, 64, 3), hw80, DType::f16},
  };

  int fails = 0;
  for (const auto& c : cases) {
    auto t0 = std::chrono::steady_clock::now();
    auto k = cuda::ptx::lower_ptx(c.sk, c.hw, c.dt);
    double emit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "emit=" << emit_ms << "ms ";
    fails += (run_ptxas(ptxas_bin, c.tag, k, c.hw.cuda->compute_capability) != 0);
  }
  auto sk2 = cuda::ptx::lower_split_k_reduce_ptx(4, 2048 * 2048, hw89, DType::f16);
  fails += (run_ptxas(ptxas_bin, "split_k_reduce_f16", sk2, 89) != 0);

  std::cout << "\nTOTAL: " << (cases.size() + 1 - fails) << "/" << (cases.size() + 1) << " passed\n";
  return fails;
}
