module tilefusion.builtins;
import std;

namespace tilefusion {
namespace {

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
constexpr char col_binary_src[] = {
#embed "ops/col_binary.pce" suffix(,)
  '\0'
};
constexpr char row_lse_src[] = {
#embed "ops/row_lse.pce" suffix(,)
  '\0'
};
constexpr char row_dot_src[] = {
#embed "ops/row_dot.pce" suffix(,)
  '\0'
};
constexpr char row_rms_inv_src[] = {
#embed "ops/row_rms_inv.pce" suffix(,)
  '\0'
};
constexpr char row_moments_src[] = {
#embed "ops/row_moments.pce" suffix(,)
  '\0'
};
constexpr char softmax_bwd_apply_src[] = {
#embed "ops/softmax_bwd_apply.pce" suffix(,)
  '\0'
};
constexpr char rmsnorm_apply_src[] = {
#embed "ops/rmsnorm_apply.pce" suffix(,)
  '\0'
};
constexpr char layernorm_apply_src[] = {
#embed "ops/layernorm_apply.pce" suffix(,)
  '\0'
};
constexpr char layernorm_affine_apply_src[] = {
#embed "ops/layernorm_affine_apply.pce" suffix(,)
  '\0'
};
#pragma clang diagnostic pop

struct CachedProg {
  pce::SymbolicProgram program;
  CostProfile profile;
};

CachedProg parse_cached(std::string_view src, std::string_view expr = {}) {
  std::string text(src);
  if (!expr.empty()) text.replace(text.find("$op"), 3, expr);
  auto prog = pce::parse_template(text);
  auto prof = analyze_pce(prog);
  return {std::move(prog), std::move(prof)};
}

double norm_eps(const OpParams& params) {
  const auto* custom = std::get_if<NormParams>(&params);
  return custom ? custom->eps : NormParams{}.eps;
}

}  // namespace

std::optional<OnlineDecomposition> online_symbolic(Op op, ProblemShape shape,
                                                   const OpParams& params) {
  static const CachedProg row_lse = parse_cached(row_lse_src);
  static const CachedProg row_dot = parse_cached(row_dot_src);
  static const CachedProg row_rms_inv = parse_cached(row_rms_inv_src);
  static const CachedProg row_moments = parse_cached(row_moments_src);
  static const CachedProg softmax_apply = parse_cached(col_binary_src, "exp(x - col)");
  static const CachedProg log_softmax_apply = parse_cached(col_binary_src, "x - col");
  static const CachedProg rms_no_affine_apply = parse_cached(col_binary_src, "x * col");
  static const CachedProg softmax_bwd_apply = parse_cached(softmax_bwd_apply_src);
  static const CachedProg rmsnorm_apply = parse_cached(rmsnorm_apply_src);
  static const CachedProg layernorm_apply = parse_cached(layernorm_apply_src);
  static const CachedProg layernorm_affine_apply = parse_cached(layernorm_affine_apply_src);

  const ProblemShape reduce_shape{shape.m, 1, shape.n};
  const ProblemShape apply_shape{shape.m, shape.n};

  auto make = [&](const CachedProg& red, const CachedProg& app, std::size_t red_ins,
                  std::size_t stats, pce::Options red_opts = {}) -> OnlineDecomposition {
    return {
        {red.program, std::move(red_opts)}, red.profile, reduce_shape, red_ins, stats,
        {app.program, {}}, app.profile, apply_shape,
    };
  };

  switch (op) {
    case Op::softmax:
      return make(row_lse, softmax_apply, 1, 1);
    case Op::log_softmax:
      return make(row_lse, log_softmax_apply, 1, 1);
    case Op::softmax_bwd:
      return make(row_dot, softmax_bwd_apply, 2, 1);
    case Op::rmsnorm_no_affine: {
      pce::Options opts;
      opts.scalars = {{"EPS", norm_eps(params)}};
      return make(row_rms_inv, rms_no_affine_apply, 1, 1, std::move(opts));
    }
    case Op::rmsnorm: {
      pce::Options opts;
      opts.scalars = {{"EPS", norm_eps(params)}};
      return make(row_rms_inv, rmsnorm_apply, 1, 1, std::move(opts));
    }
    case Op::layernorm_no_affine: {
      pce::Options opts;
      opts.scalars = {{"EPS", norm_eps(params)}};
      return make(row_moments, layernorm_apply, 1, 2, std::move(opts));
    }
    case Op::layernorm: {
      pce::Options opts;
      opts.scalars = {{"EPS", norm_eps(params)}};
      return make(row_moments, layernorm_affine_apply, 1, 2, std::move(opts));
    }
    default:
      return std::nullopt;
  }
}

}  // namespace tilefusion
