import std;
import tilefusion.builtins;

using namespace tilefusion;

void check(bool ok, const char* error) {
  if (!ok) throw std::runtime_error(error);
}

int main() try {
  common::HardwareProfile hw{.target = common::HardwareTarget::cuda, .num_units = 64,
    .peak_dot_flops_s = 20e12, .peak_vec_flops_s = 4e12, .mem_bw_bytes_s = 800e9,
    .launch_overhead_s = 1e-6, .llc_bytes = 4 << 20, .llc_bw_bytes_s = 3e12,
    .onchip_per_unit_bytes = 96 << 10, .onchip_budget_bytes = 64 << 10,
    .reg_per_unit_bytes = 128 << 10, .max_blocks_per_unit = 4, .max_warps_per_unit = 32,
    .simd_vl = 32, .dot_min_m = 16, .dot_min_n = 16, .dot_min_k = 16, .require_pow2 = true};
  const auto& matmul = builtin_profile(Op::gemm);
  const auto big = lower_builtin(Op::gemm, {1024, 1024, 256}, hw);
  auto constrained = hw;
  constrained.max_warps_per_block = 2;
  const auto limited = lower_builtin(Op::gemm, {1024, 1024, 256}, constrained);
  check(limited.schedule.num_warps <= 2 && big.schedule.num_warps > 2, "per-block warp limit ignored");
  try {
    (void)evaluate(matmul, {1024, 1024, 256}, constrained, big.schedule);
    throw std::runtime_error("oversized block accepted");
  } catch (const std::invalid_argument&) {}
  check(!hw.level1 && big.schedule.split_k == 1 && big.estimate.launch_s == hw.launch_overhead_s,
        "dense grid should not split");
  const auto thin = lower_builtin(Op::gemm, {16, 16, 65536}, hw);
  check(thin.schedule.split_k > 1 && thin.estimate.launch_s == 2 * hw.launch_overhead_s,
        "long reduction should repay second launch");
  const auto small = lower_builtin(Op::gemm, {16, 16, 16}, hw);
  check(small.schedule.split_k == 1, "short reduction should not split");
  const auto grid = evaluate(matmul, {1024, 1024, 256}, hw, {32, 32, 16});
  check(grid.schedule.l2_swizzle_group_m == 16, "256 slots need a 16x16 window");
  auto cold = hw;
  cold.llc_bytes = 0;
  check(grid.estimate.dram_bytes < evaluate(matmul, {1024, 1024, 256}, cold,
                                           grid.schedule).estimate.dram_bytes, "LLC reuse");
  auto measured = hw;
  measured.level1 = common::HardwareProfile::EffectiveLimits{1e-3, 10e12, 400e9};
  auto slower = lower_builtin(Op::gemm, {16, 16, 65536}, measured);
  check(slower.schedule.split_k == 1 && slower.estimate.launch_s == 1e-3, "explicit level 1");
  // A single warp-sized tile reads three additional scalars, not three matrices.
  const auto fixed = lower_builtin(Op::adamw_step, {1, 32}, hw);
  const auto update = lower_builtin(Op::adamw_update, {1, 32}, hw);
  check(update.estimate.onchip_bytes == fixed.estimate.onchip_bytes + 3 * sizeof(float) &&
        update.estimate.dram_bytes == fixed.estimate.dram_bytes + 3 * sizeof(float),
        "runtime AdamW scalar input cost");
  for (auto op : {Op::add, Op::mul, Op::reduce_sum}) {
    const auto shape = op == Op::reduce_sum ? ProblemShape{3, 1, 7} : ProblemShape{3, 7};
    const auto k = lower_builtin(op, shape, hw);
    check(k.kernel.program().grid.front().step == k.schedule.bm, "template not specialized");
  }
  auto cpu = hw;
  cpu.target = common::HardwareTarget::cpu;
  cpu.require_pow2 = false;
  cpu.simd_vl = 4;
  for (auto op : {Op::gemm_bias, Op::rmsnorm, Op::layernorm, Op::softmax, Op::flash_attn_causal,
                  Op::flash_attn_full, Op::swiglu, Op::rope, Op::adamw_step}) {
    const bool extra_axis = op == Op::gemm_bias || op == Op::flash_attn_causal || op == Op::flash_attn_full;
    const auto p = lower_builtin(op, {5, 6, extra_axis ? 7u : 1u}, cpu);
    const auto& ir = p.kernel.program();
    const auto expected_stores = op == Op::adamw_step ? 3u
        : (op == Op::flash_attn_causal || op == Op::flash_attn_full) ? 2u : 1u;
    check(ir.stores.size() == expected_stores, "wrong store count");
    check(!ir.payloads.empty() && p.estimate.total_s > 0, "missing payload or cost");
    if (ir.full_axes.contains("N")) check(p.schedule.bn == 6, "full width is not the physical width");
  }
  // Exercise the full-axis specializations on a power-of-two CUDA profile too.
  for (const auto& meta : op_table) {
    if (meta.tier == Tier::external || meta.tier == Tier::alias) continue;
    if (meta.op == Op::conv2d_winograd_3x3) {
      const auto w = lower_conv2d_winograd({1, 4, 4, 3, 3, 1, 1, 1, 16, 32}, hw);
      check(w.bmm.shape.batch == 16 && w.tiles == 4, "invalid Winograd schedule");
      continue;
    }
    if (is_conv_op(meta.op) || is_pool_op(meta.op) || meta.op == Op::permute) continue;
    const bool dot = meta.rule == ShapeRule::matmul || meta.rule == ShapeRule::attention ||
                     meta.rule == ShapeRule::attention_bwd;
    const bool reduce = meta.op == Op::reduce_sum || meta.op == Op::sum_rows || meta.op == Op::row_max;
    const auto rows = meta.op == Op::flash_decode ? 1u : 17u;
    const auto dims = reduce ? ProblemShape{rows, 1, 32}
                             : ProblemShape{rows, 32, dot ? 16u : 1u};
    const auto selected = lower_builtin(meta.op, dims, hw);
    const auto& ir = selected.kernel.program();
    check(ir.stores.size() == meta.outputs && ir.tensors.size() == meta.inputs + meta.outputs,
          "tensor directions disagree with graph metadata");
    if (meta.op == Op::mul || meta.op == Op::add) {
      const auto expected = meta.op == Op::mul ? pce::Op::mul : pce::Op::add;
      check(ir.payloads.at(0).ops.at(0).op == expected, "wrong pointwise template expansion");
    }
  }
  {
    const auto bmm_k = lower_builtin(Op::gemm, {17, 32, 16, 4}, hw);
    check(bmm_k.kernel.program().grid.size() == 3, "batched gemm must use 3D grid");
  }
  auto tiny = hw;
  tiny.onchip_budget_bytes = 1;
  try {
    (void)select_schedule(matmul, {32, 64, 64}, tiny);
    throw std::runtime_error("illegal tile accepted");
  } catch (const std::invalid_argument&) {}

  // IR-driven cost model handles arbitrary fused PCE kernels with zero Workload enum rules.
  constexpr std::string_view fused_gemm_silu_res = R"pce(
@tile_payload
def dot_step(s: Tile[BM, BN, f32], a: Tile[BM, BK, f32], b: Tile[BK, BN, f32]) -> Tile[BM, BN, f32]:
    return tile_dot(a, b, s)

@tile_payload
def epilogue(s: Tile[BM, BN, f32], bias: Tile[1, BN, f32], res: Tile[BM, BN, f32]) -> Tile[BM, BN, f32]:
    return silu(s + bias) + res

@tile_kernel
def fused(A: Tensor[M, K, f32], B: Tensor[K, N, f32], Bias: Tensor[1, N, f32],
          Res: Tensor[M, N, f32], Out: Tensor[M, N, f32],
          BM: constexpr, BN: constexpr, BK: constexpr):
    def block(m: Coord, n: Coord):
        acc = tile_reduce(reduce_dim=K, step=BK, init_val=tile_zeros((BM, BN), f32),
                          step_fn=lambda cur, k: dot_step(cur, A.slice((m, k), (BM, BK)),
                                                          B.slice((k, n), (BK, BN))),
                          associative=True, commutative=True)
        Out.store((m, n), epilogue(acc, Bias.slice((0, n), (1, BN)), Res.slice((m, n), (BM, BN))))
    tile_map(grid_shape=(M, N), tile_shape=(BM, BN), fn=block)
)pce";
  const auto fused_prof = profile_template(fused_gemm_silu_res);
  check(fused_prof.has_dot && fused_prof.allow_l2_swizzle && fused_prof.outer_reads.size() == 2,
        "IR-driven profile did not capture fused epilogue reads");
  const auto fused_dec = select_schedule(fused_prof, {512, 512, 256}, hw);
  const auto plain_dec = select_schedule(matmul, {512, 512, 256}, hw);
  check(fused_dec.estimate.total_s > plain_dec.estimate.total_s &&
        fused_dec.estimate.vec_s > plain_dec.estimate.vec_s,
        "fused epilogue compute/IO was not priced by IR-driven cost model");

  // Causal triangular reduction bound automatically prices ~0.5x compute vs full attention.
  const auto causal_512 = lower_builtin(Op::flash_attn_causal, {512, 64, 512, 4}, hw);
  const auto full_512 = lower_builtin(Op::flash_attn_full, {512, 64, 512, 4}, hw);
  check(causal_512.estimate.dot_s < full_512.estimate.dot_s * 0.75,
        "causal upper bound did not halve attention compute estimate");

  // Precision-aware IO vs accumulator sizing: fp8 < fp16 < fp32 onchip/DRAM traffic.
  const auto p_f32 = evaluate(matmul, {1024, 1024, 256}, hw, {64, 64, 32}, DType::f32);
  const auto p_f16 = evaluate(matmul, {1024, 1024, 256}, hw, {64, 64, 32}, DType::f16);
  const auto p_f8 = evaluate(matmul, {1024, 1024, 256}, hw, {64, 64, 32}, DType::f8e4m3fn);
  check(p_f8.estimate.onchip_bytes < p_f16.estimate.onchip_bytes &&
        p_f16.estimate.onchip_bytes < p_f32.estimate.onchip_bytes &&
        p_f8.estimate.dram_bytes < p_f16.estimate.dram_bytes &&
        p_f16.estimate.dram_bytes < p_f32.estimate.dram_bytes,
        "precision-aware cost did not scale with storage dtype");

  const auto lb_f32 = lower_builtin(Op::gemm, {1024, 1024, 256}, hw);
  const auto lb_f16 = lower_builtin(Op::gemm, {1024, 1024, 256}, hw, {}, DType::f16);
  check(lb_f16.estimate.dram_bytes < lb_f32.estimate.dram_bytes,
        "lower_builtin did not propagate storage dtype to cost model");

  // Hardware-derived tile enumeration allows >128 tiles when on-chip budget permits.
  auto big_smem = hw;
  big_smem.onchip_per_unit_bytes = 228 << 10;
  big_smem.onchip_budget_bytes = 192 << 10;
  big_smem.reg_per_unit_bytes = 256 << 10;
  const auto wide_f16 = select_schedule(matmul, {1024, 1024, 1024}, big_smem, DType::f16);
  check(std::max({wide_f16.schedule.bm, wide_f16.schedule.bn, wide_f16.schedule.bk}) >= 128,
        "hardware-derived GPU tile pool failed to scale with larger on-chip budget");

  // CPU tile_reduce state traffic prevents BK=1 collapse even when dot_min_k=1.
  auto cpu_k1 = cpu;
  cpu_k1.dot_min_m = 6;
  cpu_k1.dot_min_n = 16;
  cpu_k1.dot_min_k = 1;
  cpu_k1.onchip_per_unit_bytes = 32 << 10;
  cpu_k1.onchip_budget_bytes = 1 << 20;
  cpu_k1.onchip_bw_per_unit_bytes_s = 200e9;
  const auto cpu_dec = select_schedule(matmul, {512, 512, 512}, cpu_k1, DType::f16);
  check(cpu_dec.schedule.bk > 1, "CPU cost model still collapsed to BK=1");

  // Ada-like sm_89 profile (48 warps / 24 blocks): warps must not be capped at 2,
  // per-thread register spills must be rejected, and SM register file bounds residency.
  {
    auto ada = hw;
    ada.num_units = 24;
    ada.max_blocks_per_unit = 24;
    ada.max_warps_per_unit = 48;
    ada.max_warps_per_block = 32;
    ada.onchip_per_unit_bytes = 100 << 10;
    ada.onchip_budget_bytes = 99 << 10;
    ada.reg_per_unit_bytes = 256 << 10;
    ada.reg_per_thread_bytes = 255 * 4;
    const auto g1024 = select_schedule(matmul, {1024, 1024, 1024}, ada, DType::f16);
    check(g1024.schedule.num_warps >= 4, "sm_89 GEMM must search beyond 48/24=2 warps");
    // On GPU tiled reductions, 128x128x32 f16 (48 KB SMEM, 64 KB reg accum) must fit 99 KB SMEM.
    const auto ada_big = evaluate(matmul, {2048, 2048, 2048}, ada, {128, 128, 32, 8, 3}, DType::f16);
    check(ada_big.estimate.total_s > 0, "128x128x32 f16 must fit sm_89 SMEM + register file");
    check(!try_select_schedule(matmul, {128, 128, 16}, [&] {
      auto t = ada;
      t.max_warps_per_block = 2;
      t.dot_min_m = 128;
      t.dot_min_n = 128;
      return t;
    }(), DType::f16).has_value(), "128x128 tile at 2 warps must be rejected for register spill");
    const auto add_gpu = select_schedule(builtin_profile(Op::add), {4096, 2048}, ada);
    check(add_gpu.schedule.bm * add_gpu.schedule.bn >= 128, "GPU pointwise must not collapse to 1x32");
    const auto add_cpu = select_schedule(builtin_profile(Op::add), {2048, 1024}, cpu_k1);
    check(add_cpu.schedule.bm * add_cpu.schedule.bn >= 64, "CPU pointwise must not collapse to 1x8");
  }

  // High-end RTX PRO 6000 Blackwell (sm_120): hardware-derived bounds scale num_warps > 8,
  // num_stages up to 4 (TMA), split_k > 8 across 188 SMs, and differentiate precision FLOPs.
  {
    common::HardwareProfile pro6000{
        .target = common::HardwareTarget::cuda, .num_units = 188,
        .peak_dot_flops_s = 504e12, .peak_vec_flops_s = 126e12,
        .dot_flops = {1.97e12, 252e12, 504e12, 1008e12},
        .fp64_vec_ratio = 1.0 / 64.0, .clock_hz = 2.617e9,
        .mem_bw_bytes_s = 1792e9, .launch_overhead_s = 5e-6,
        .llc_bytes = 128 << 20, .llc_bw_bytes_s = 7168e9,
        .onchip_per_unit_bytes = 100 << 10, .onchip_budget_bytes = 99 << 10,
        .reg_per_unit_bytes = 256 << 10, .reg_per_block_bytes = 256 << 10,
        .reg_per_thread_bytes = 255 * 4, .sector_bytes = 32,
        .max_blocks_per_unit = 32, .max_warps_per_unit = 64, .max_warps_per_block = 32,
        .warp_schedulers_per_unit = 4, .max_pipeline_stages = 4,
        .simd_vl = 32, .dot_min_m = 16, .dot_min_n = 16, .dot_min_k = 16,
        .require_pow2 = true, .supports_split_k = true};
    const auto g_f32 = evaluate(matmul, {4096, 4096, 1024}, pro6000, {64, 64, 16, 4, 2}, DType::f32);
    const auto g_f16 = evaluate(matmul, {4096, 4096, 1024}, pro6000, {64, 64, 16, 4, 2}, DType::f16);
    const auto g_fp8 = evaluate(matmul, {4096, 4096, 1024}, pro6000, {64, 64, 16, 4, 2}, DType::f8e4m3fn);
    const auto g_f64 = evaluate(matmul, {4096, 4096, 1024}, pro6000, {64, 64, 16, 4, 2}, DType::f64);
    check(g_fp8.estimate.dot_s < g_f16.estimate.dot_s &&
          g_f16.estimate.dot_s < g_f32.estimate.dot_s &&
          g_f32.estimate.dot_s < g_f64.estimate.dot_s,
          "precision-dependent dot throughput must rank fp8 < f16 < f32(tf32) < f64");
    const auto big_gemm = select_schedule(matmul, {4096, 4096, 2048}, pro6000, DType::f16);
    check(big_gemm.schedule.num_stages >= 3, "TMA GPU must use >2 pipeline stages when SMEM permits");
    const auto thin_pro = select_schedule(matmul, {16, 16, 65536}, pro6000, DType::f16);
    check(thin_pro.schedule.split_k > 8, "188-SM GPU must scale split_k beyond hardcoded 8");
    // Forced 256x256 tile needs >8 warps to stay within per-thread register file ceiling.
    auto wide_tile_hw = pro6000;
    wide_tile_hw.onchip_per_unit_bytes = 384 << 10;
    wide_tile_hw.onchip_budget_bytes = 384 << 10;
    wide_tile_hw.reg_per_unit_bytes = 512 << 10;
    wide_tile_hw.reg_per_block_bytes = 512 << 10;
    wide_tile_hw.dot_min_m = 256;
    wide_tile_hw.dot_min_n = 256;
    const auto w16 = select_schedule(matmul, {256, 256, 64}, wide_tile_hw, DType::f16);
    check(w16.schedule.num_warps > 8, "large tile must scale num_warps above 8 via hardware limits");
    // Turing-like GPU without cp.async (max_pipeline_stages=1) rejects multi-stage schedules.
    auto turing = pro6000;
    turing.max_pipeline_stages = 1;
    check(select_schedule(matmul, {1024, 1024, 512}, turing, DType::f16).schedule.num_stages == 1,
          "max_pipeline_stages=1 must restrict to single-stage");
    // Non-batched viewed slice (conv2d_im2col) disables async pipelining; batched bmm keeps it.
    const auto& im2col_prof = builtin_profile(Op::conv2d_im2col);
    const auto& bmm_prof = builtin_profile(Op::gemm, /*batched_gemm=*/true);
    check(im2col_prof.step_has_index_view && !bmm_prof.step_has_index_view,
          "index-view classification must distinguish spatial views from batched views");
    check(select_schedule(im2col_prof, {3136, 128, 1152}, pro6000, DType::f32).schedule.num_stages <= 2,
          "index-view reduction step must cap pipeline depth at <= 2 stages");
  }

  // Repeat the same comparison in different orders. Predictions, not device timings.
  const ProblemShape shape{768, 512, 256};
  std::array<ScheduleConfig, 5> variants{{{16, 16, 16}, {32, 32, 16}, {32, 64, 32},
                                         {64, 64, 16}, {64, 128, 16}}};
  const auto automatic = select_schedule(matmul, shape, hw);
  using Rank = std::pair<double, std::string>;
  std::vector<Rank> reference;
  for (int round = 0; round < 3; ++round) {
    std::vector<Rank> ranking;
    auto record = [&](ScheduleConfig s, std::string_view label) {
      const auto pred = evaluate(matmul, shape, hw, s);
      ranking.emplace_back(pred.estimate.total_s, std::format("{}{}x{}x{}", label, s.bm, s.bn, s.bk));
    };
    record(automatic.schedule, "auto:");
    for (auto s : variants) {
      s.num_warps = automatic.schedule.num_warps;
      s.num_stages = automatic.schedule.num_stages;
      record(s, "");
    }
    std::ranges::sort(ranking);
    if (round == 0) reference = ranking;
    check(reference == ranking, "order-dependent cost");
    check(automatic.estimate.total_s <= ranking.front().first, "missed cheaper legal tile");
    std::cout << "model only 768x512x256 round " << round + 1 << " (us):";
    for (const auto& [seconds, tile] : ranking) std::cout << " " << tile << "=" << seconds * 1e6;
    std::cout << '\n';
    std::ranges::rotate(variants, variants.begin() + 2);
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
