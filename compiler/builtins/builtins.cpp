module tilefusion.builtins;
import std;

namespace tilefusion {
namespace {

// XClang provides #embed as an extension in C++23. Keep its diagnostic local.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
constexpr char unary[] = {
#embed "ops/unary.pce" suffix(,)
  '\0'
};
constexpr char transpose[] = {
#embed "ops/transpose.pce" suffix(,)
  '\0'
};
constexpr char row_binary[] = {
#embed "ops/row_binary.pce" suffix(,)
  '\0'
};
constexpr char col_binary[] = {
#embed "ops/col_binary.pce" suffix(,)
  '\0'
};
constexpr char scale[] = {
#embed "ops/scale.pce" suffix(,)
  '\0'
};
constexpr char sgd_step[] = {
#embed "ops/sgd_step.pce" suffix(,)
  '\0'
};
constexpr char gelu[] = {
#embed "ops/gelu.pce" suffix(,)
  '\0'
};
constexpr char gelu_grad[] = {
#embed "ops/gelu_grad.pce" suffix(,)
  '\0'
};
constexpr char softmax_bwd[] = {
#embed "ops/softmax_bwd.pce" suffix(,)
  '\0'
};
constexpr char swiglu_bwd[] = {
#embed "ops/swiglu_bwd.pce" suffix(,)
  '\0'
};
constexpr char normalize[] = {
#embed "ops/normalize.pce" suffix(,)
  '\0'
};
constexpr char binary[] = {
#embed "ops/binary.pce" suffix(,)
  '\0'
};
constexpr char row_sum[] = {
#embed "ops/row_sum.pce" suffix(,)
  '\0'
};
constexpr char gemm[] = {
#embed "ops/gemm.pce" suffix(,)
  '\0'
};
constexpr char gemm_bias[] = {
#embed "ops/gemm_bias.pce" suffix(,)
  '\0'
};
constexpr char rmsnorm[] = {
#embed "ops/rmsnorm.pce" suffix(,)
  '\0'
};
constexpr char layernorm[] = {
#embed "ops/layernorm.pce" suffix(,)
  '\0'
};
constexpr char softmax[] = {
#embed "ops/softmax.pce" suffix(,)
  '\0'
};
constexpr char flash_attn_causal[] = {
#embed "ops/flash_attn_causal.pce" suffix(,)
  '\0'
};
constexpr char flash_attn_full[] = {
#embed "ops/flash_attn_full.pce" suffix(,)
  '\0'
};
constexpr char flash_decode[] = {
#embed "ops/flash_decode.pce" suffix(,)
  '\0'
};
constexpr char flash_attn_bwd_dq_causal[] = {
#embed "ops/flash_attn_bwd_dq_causal.pce" suffix(,)
  '\0'
};
constexpr char flash_attn_bwd_dq_full[] = {
#embed "ops/flash_attn_bwd_dq_full.pce" suffix(,)
  '\0'
};
constexpr char flash_attn_bwd_dkv_causal[] = {
#embed "ops/flash_attn_bwd_dkv_causal.pce" suffix(,)
  '\0'
};
constexpr char flash_attn_bwd_dkv_full[] = {
#embed "ops/flash_attn_bwd_dkv_full.pce" suffix(,)
  '\0'
};
constexpr char swiglu[] = {
#embed "ops/swiglu.pce" suffix(,)
  '\0'
};
constexpr char rope[] = {
#embed "ops/rope.pce" suffix(,)
  '\0'
};
constexpr char adamw_step[] = {
#embed "ops/adamw_payloads.pce" suffix(,)
#embed "ops/adamw_step.pce" suffix(,)
  '\0'
};
constexpr char adamw_update[] = {
#embed "ops/adamw_payloads.pce" suffix(,)
#embed "ops/adamw_update.pce" suffix(,)
  '\0'
};
constexpr char bmm[] = {
#embed "ops/bmm.pce" suffix(,)
  '\0'
};
constexpr char conv2d_im2col[] = {
#embed "ops/conv2d_im2col.pce" suffix(,)
  '\0'
};
constexpr char conv2d_bwd_input[] = {
#embed "ops/conv2d_bwd_input.pce" suffix(,)
  '\0'
};
constexpr char conv2d_depthwise[] = {
#embed "ops/conv2d_depthwise.pce" suffix(,)
  '\0'
};
constexpr char view_transform[] = {
#embed "ops/view_transform.pce" suffix(,)
  '\0'
};
constexpr char log_softmax[] = {
#embed "ops/log_softmax.pce" suffix(,)
  '\0'
};
constexpr char row_max[] = {
#embed "ops/row_max.pce" suffix(,)
  '\0'
};
constexpr char spatial_reduce[] = {
#embed "ops/spatial_reduce.pce" suffix(,)
  '\0'
};
constexpr char spatial_unfold[] = {
#embed "ops/spatial_unfold.pce" suffix(,)
  '\0'
};
#pragma clang diagnostic pop

struct Template {
  Op op;
  std::string_view text;
  std::string_view expression = {};
};

constexpr std::array catalog{
    Template{Op::add, binary, "x + y"},
    Template{Op::sub, binary, "x - y"},
    Template{Op::mul, binary, "x * y"},
    Template{Op::maximum, binary, "select(ge(x, y), x, y)"},
    Template{Op::rsqrt, unary, "rsqrt(x)"},
    Template{Op::sigmoid, unary, "1.0 / (1.0 + exp(0.0 - x))"},
    Template{Op::relu, unary, "select(ge(x, 0.0), x, 0.0)"},
    Template{Op::relu_grad, unary, "select(ge(0.0, x), 0.0, 1.0)"},
    Template{Op::transpose, transpose},
    Template{Op::scale, scale},
    Template{Op::mul_row, row_binary, "x * row"},
    Template{Op::add_row, row_binary, "x + row"},
    Template{Op::mul_col, col_binary, "x * col"},
    Template{Op::sub_col, col_binary, "x - col"},
    Template{Op::sgd_step, sgd_step},
    Template{Op::gelu, gelu},
    Template{Op::gelu_grad, gelu_grad},
    Template{Op::reduce_sum, row_sum},
    Template{Op::sum_rows, row_sum},
    Template{Op::gemm, gemm},
    Template{Op::gemm_bias, gemm_bias},
    Template{Op::rmsnorm, rmsnorm},
    Template{Op::layernorm, layernorm},
    Template{Op::rmsnorm_no_affine, normalize, "x"},
    Template{Op::layernorm_no_affine, normalize, "x - tile_row_sum(x) / dim_scalar(N)"},
    Template{Op::softmax, softmax},
    Template{Op::softmax_bwd, softmax_bwd},
    Template{Op::flash_attn_causal, flash_attn_causal},
    Template{Op::flash_attn_full, flash_attn_full},
    Template{Op::flash_decode, flash_decode},
    Template{Op::flash_attn_bwd_dq_causal, flash_attn_bwd_dq_causal},
    Template{Op::flash_attn_bwd_dq_full, flash_attn_bwd_dq_full},
    Template{Op::flash_attn_bwd_dkv_causal, flash_attn_bwd_dkv_causal},
    Template{Op::flash_attn_bwd_dkv_full, flash_attn_bwd_dkv_full},
    Template{Op::swiglu, swiglu},
    Template{Op::swiglu_bwd, swiglu_bwd},
    Template{Op::rope, rope},
    Template{Op::adamw_step, adamw_step},
    Template{Op::adamw_update, adamw_update},
    Template{Op::conv2d_im2col, conv2d_im2col},
    Template{Op::conv2d_bwd_input, conv2d_bwd_input},
    Template{Op::conv2d_bwd_weight, conv2d_im2col},
    Template{Op::conv2d_depthwise, conv2d_depthwise},
    Template{Op::conv2d_depthwise_bwd_input, conv2d_depthwise},
    Template{Op::conv2d_depthwise_bwd_weight, conv2d_depthwise},
    Template{Op::log_softmax, log_softmax},
    Template{Op::row_max, row_max},
    Template{Op::permute, view_transform},
    Template{Op::avg_pool2d, spatial_reduce},
    Template{Op::avg_pool2d_bwd, spatial_reduce},
    Template{Op::spatial_unfold, spatial_unfold},
    Template{Op::spatial_fold, spatial_reduce},
};

static_assert([] {
  for (const auto& meta : op_table) {
    const auto expected = (meta.tier == Tier::external || meta.tier == Tier::alias ||
                           meta.op == Op::conv2d_winograd_3x3)
                              ? 0
                              : 1;
    if (std::ranges::count(catalog, meta.op, &Template::op) != expected) return false;
  }
  for (const auto& entry : catalog) {
    if (entry.op >= Op::count || entry.text.empty()) return false;
    if (entry.expression.empty() == entry.text.contains("$op")) return false;
  }
  return true;
}(), "every graph op needs a matching template, multi-stage lowering or external implementation");

void bind_adamw(pce::Options& options, const AdamWOptions& p) {
  options.scalars = {
      {"EPS", p.eps}, {"WEIGHT_DECAY", p.weight_decay},
      {"BETA1", p.beta1}, {"ONE_MINUS_BETA1", 1.0 - p.beta1},
      {"BETA2", p.beta2}, {"ONE_MINUS_BETA2", 1.0 - p.beta2},
  };
}

void bind_scalars(pce::Options& options, Op op, ProblemShape shape, const OpParams& params) {
  if (op == Op::adamw_update) {
    const auto* custom = std::get_if<AdamWOptions>(&params);
    bind_adamw(options, custom ? *custom : AdamWOptions{});
  } else if (op == Op::adamw_step) {
    const auto* custom = std::get_if<AdamWParams>(&params);
    const auto p = custom ? *custom : AdamWParams{};
    bind_adamw(options, p.options());
    const auto correction = [step = static_cast<double>(p.step)](double beta) {
      return beta == 0 ? 1.0 : -std::expm1(step * std::log(beta));
    };
    options.scalars.emplace("LR", p.lr);
    options.scalars.emplace("CORRECTION1", correction(p.beta1));
    options.scalars.emplace("CORRECTION2", correction(p.beta2));
  } else if (op == Op::rmsnorm || op == Op::layernorm || op == Op::rmsnorm_no_affine ||
             op == Op::layernorm_no_affine) {
    const auto* custom = std::get_if<NormParams>(&params);
    options.scalars = {{"EPS", custom ? custom->eps : NormParams{}.eps}};
  } else if (is_attention_op(op)) {
    options.scalars = {{"SCALE", attention_scale(params, shape.n)}};
  } else if (op == Op::avg_pool2d || op == Op::avg_pool2d_bwd) {
    const auto& p = std::get<Pool2dParams>(params);
    options.scalars = {{"SCALE", 1.0 / static_cast<double>(p.kh * p.kw)}};
  } else if (op == Op::spatial_fold) {
    options.scalars = {{"SCALE", 1.0}};
  }
}

struct CachedBuiltin {
  pce::SymbolicProgram program;
  CostProfile profile;
};

const CachedBuiltin& lookup_batched_gemm() {
  static const CachedBuiltin entry = [] {
    auto prog = pce::parse_template(bmm);
    auto prof = analyze_pce(prog);
    return CachedBuiltin{std::move(prog), std::move(prof)};
  }();
  return entry;
}

const CachedBuiltin& lookup_builtin(Op op, bool batched_gemm = false) {
  if (op == Op::gemm && batched_gemm) return lookup_batched_gemm();
  static std::mutex mu;
  static std::array<std::optional<CachedBuiltin>, std::to_underlying(Op::count)> cache;
  const auto idx = std::to_underlying(op);
  std::scoped_lock lock(mu);
  if (idx >= cache.size()) throw std::invalid_argument("no PCE template for this op");
  if (!cache[idx]) {
    const auto entry = std::ranges::find(catalog, op, &Template::op);
    if (entry == catalog.end()) throw std::invalid_argument("no PCE template for this op");
    std::string src(entry->text);
    if (!entry->expression.empty()) src.replace(src.find("$op"), 3, entry->expression);
    auto prog = pce::parse_template(src);
    auto prof = analyze_pce(prog);
    cache[idx].emplace(CachedBuiltin{std::move(prog), std::move(prof)});
  }
  return *cache[idx];
}

void bind_default_batch_views(pce::Options& options, Op op, ProblemShape shape) {
  const auto b = static_cast<std::int64_t>(shape.batch);
  const auto m = static_cast<std::int64_t>(shape.m);
  const auto n = static_cast<std::int64_t>(shape.n);
  const auto k = static_cast<std::int64_t>(shape.k);
  if (op == Op::gemm && shape.batch > 1) {
    options.views.emplace("A", pce::StridedView::batched(b, m, k));
    options.views.emplace("B", pce::StridedView::batched(b, k, n));
  } else if (op == Op::rope) {
    options.views.emplace("X", pce::StridedView::batched(b, m, n));
  } else if (is_attention_op(op)) {
    const bool is_dkv = op == Op::flash_attn_bwd_dkv_causal || op == Op::flash_attn_bwd_dkv_full;
    const auto q_rows = is_dkv ? k : m;
    const auto k_rows = is_dkv ? m : k;
    options.views.emplace("Q", pce::StridedView::batched(b, q_rows, n));
    options.views.emplace("Key", pce::StridedView::batched(b, k_rows, n));
    options.views.emplace("V", pce::StridedView::batched(b, k_rows, n));
    if (is_attention_bwd_op(op)) {
      options.views.emplace("dO", pce::StridedView::batched(b, q_rows, n));
      options.views.emplace("LSE", pce::StridedView::batched(b, q_rows, 1));
      options.views.emplace("D", pce::StridedView::batched(b, q_rows, 1));
    }
  }
}

}  // namespace

const CostProfile& builtin_profile(Op op, bool batched_gemm) {
  return lookup_builtin(op, batched_gemm).profile;
}

BuiltinLowering builtin_symbolic(Op op, ProblemShape shape, const OpParams& params) {
  validate_params(op, params);
  const auto& entry = lookup_builtin(op, op == Op::gemm && shape.batch > 1);
  pce::Options options;
  bind_scalars(options, op, shape, params);
  bind_default_batch_views(options, op, shape);
  return {entry.program, std::move(options)};
}

namespace {

// Match the CostModel's per-block tile capacity: GPU tiled reductions keep accumulators
// in registers (bounded by reg_per_block_bytes) while staging step tiles in SMEM.
std::size_t specialize_tile_budget(const CostProfile& profile, const common::HardwareProfile& hw) {
  if (hw.target != common::HardwareTarget::cuda || !profile.has_reduce || profile.reduce_unit_step)
    return hw.onchip_budget_bytes;
  std::size_t reg = hw.reg_per_unit_bytes;
  if (hw.reg_per_block_bytes)
    reg = reg ? std::min(reg, hw.reg_per_block_bytes) : hw.reg_per_block_bytes;
  return std::max(hw.onchip_budget_bytes, reg);
}

ScheduledKernel specialize_scheduled(const pce::SymbolicProgram& program,
                                     const CostProfile& profile, const pce::Options& base_options,
                                     ProblemShape shape, const common::HardwareProfile& hw,
                                     DType storage) {
  const auto [schedule, estimate] = select_schedule(profile, shape, hw, storage);
  pce::Options options = base_options;
  options.split_k = schedule.split_k;
  options.max_onchip_bytes = specialize_tile_budget(profile, hw);
  options.params = program.tile_params;
  options.tile_sizes.clear();
  options.full_axes.clear();
  for (const auto& tp : program.tile_params) {
    const std::size_t extent = tp.role == pce::Role::reduction ? schedule.bk
                             : tp.axis == "M"                  ? schedule.bm
                             : tp.axis == "H"                  ? schedule.bn / 2
                                                               : schedule.bn;
    options.tile_sizes.emplace(tp.name, static_cast<std::int64_t>(extent));
    if (tp.role == pce::Role::full_axis) options.full_axes.emplace(tp.axis, extent);
  }
  return {pce::specialize(program, options), schedule, estimate, shape};
}

}  // namespace

ScheduledKernel schedule_and_specialize(const pce::SymbolicProgram& program,
                                        const pce::Options& base_options, ProblemShape shape,
                                        const common::HardwareProfile& hw, DType storage) {
  return specialize_scheduled(program, analyze_pce(program), base_options, shape, hw, storage);
}

ScheduledKernel lower_builtin(Op op, ProblemShape shape, const common::HardwareProfile& hw,
                              const OpParams& params, DType storage) {
  validate_params(op, params);
  const auto& entry = lookup_builtin(op, op == Op::gemm && shape.batch > 1);
  pce::Options options;
  bind_scalars(options, op, shape, params);
  bind_default_batch_views(options, op, shape);
  return specialize_scheduled(entry.program, entry.profile, options, shape, hw, storage);
}

}  // namespace tilefusion
