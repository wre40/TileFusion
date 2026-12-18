module tilefusion.plan;
import std;

namespace tilefusion::detail {
namespace {

using std::int64_t;
using std::size_t;

size_t prod(std::span<const size_t> dims) {
  size_t p = 1;
  for (auto d : dims) p *= d;
  return p;
}

std::pair<size_t, size_t> flatten_last(std::span<const size_t> shape) {
  if (shape.empty()) return {1, 1};
  if (shape.size() == 1) return {1, shape[0]};
  return {prod(shape.first(shape.size() - 1)), shape.back()};
}

std::vector<int64_t> row_major_strides(std::span<const size_t> shape) {
  std::vector<int64_t> strides(shape.size(), 1);
  for (size_t i = shape.size(); i-- > 1;) {
    strides[i - 1] = strides[i] * static_cast<int64_t>(shape[i]);
  }
  return strides;
}

// Mark tensor `t_idx` as a viewed slice inside a cloned SymbolicProgram and attach its View.
void attach_view(pce::SymbolicProgram& prog, pce::Options& opts, size_t t_idx, pce::View view) {
  const auto& name = prog.tensors[t_idx].name;
  auto mark = [&](pce::SymBlock& blk) {
    for (auto& b : blk.bindings) {
      if (auto* sl = std::get_if<pce::SymSlice>(&b); sl && sl->tensor == t_idx) sl->viewed = true;
    }
  };
  mark(prog.prologue);
  if (prog.reduce) mark(prog.reduce->step);
  mark(prog.body);
  if (!std::ranges::contains(prog.view_tensors, name)) prog.view_tensors.push_back(name);
  opts.views.insert_or_assign(name, std::move(view));
}

pce::StridedView make_broadcast_view(std::span<const size_t> in_shape,
                                     std::span<const size_t> out_shape, size_t out_cols) {
  const auto in_strides = row_major_strides(in_shape);
  const size_t out_rank = out_shape.size();
  const size_t in_rank = in_shape.size();
  std::array<pce::AxisMode, pce::StridedView::kMaxModes> modes{};
  for (size_t i = 0; i < out_rank; ++i) {
    const size_t pad = out_rank - in_rank;
    const bool bcast = i < pad || in_shape[i - pad] == 1;
    modes[i] = {static_cast<int64_t>(out_shape[i]), bcast ? 0 : in_strides[i - pad]};
  }
  return pce::StridedView::from_nd(std::span<const pce::AxisMode>(modes.data(), out_rank),
                                   static_cast<int64_t>(out_cols),
                                   static_cast<int64_t>(prod(in_shape)));
}

pce::StridedView make_batch_broadcast_view(std::span<const size_t> in_batch,
                                           std::span<const size_t> out_batch,
                                           size_t rows, size_t cols) {
  const int64_t plane = static_cast<int64_t>(rows * cols);
  const auto in_strides = row_major_strides(in_batch);
  std::array<pce::AxisMode, pce::StridedView::kMaxModes> raw{};
  std::uint8_t n = 0;
  const size_t pad = out_batch.size() - in_batch.size();
  for (size_t i = 0; i < out_batch.size(); ++i) {
    if (out_batch[i] <= 1) continue;
    const bool bcast = i < pad || in_batch[i - pad] == 1;
    const int64_t stride = bcast ? 0 : in_strides[i - pad] * plane;
    if (n > 0 && raw[n - 1].stride == static_cast<int64_t>(out_batch[i]) * stride) {
      raw[n - 1].size *= static_cast<int64_t>(out_batch[i]);
      raw[n - 1].stride = stride;
    } else {
      raw[n++] = {static_cast<int64_t>(out_batch[i]), stride};
    }
  }
  pce::StridedView v{};
  v.contiguous_plane = true;
  v.source_span = static_cast<int64_t>(prod(in_batch)) * plane;
  if (n == 0) {
    v.modes[0] = {1, 0};
    v.n_batch = 1;
  } else {
    for (std::uint8_t i = 0; i < n; ++i) v.modes[i] = raw[i];
    v.n_batch = n;
  }
  return v;
}

bool is_row_vec(std::span<const size_t> s, size_t cols) {
  if (s.size() == 1 && s[0] == cols) return true;
  if (s.empty() || s.back() != cols) return false;
  for (size_t i = 0; i + 1 < s.size(); ++i)
    if (s[i] != 1) return false;
  return true;
}

bool is_col_vec(std::span<const size_t> s, std::span<const size_t> out) {
  if (s.size() != out.size() || s.empty() || s.back() != 1) return false;
  for (size_t i = 0; i + 1 < s.size(); ++i)
    if (s[i] != out[i]) return false;
  return true;
}

pce::WindowView make_conv_window(pce::WindowLayout layout, bool inverse, const ConvGeometry& g,
                                 size_t channels) {
  const auto [oh, ow] = g.output_hw();
  return pce::WindowView{
      .layout = layout,
      .inverse = inverse,
      .h = g.height,
      .w = g.width,
      .out_h = oh,
      .out_w = ow,
      .kh = g.kh,
      .kw = g.kw,
      .stride = g.stride,
      .pad = g.padding,
      .channels = static_cast<int64_t>(channels),
      .batch = g.batch,
  };
}

pce::WindowView make_pool_window(pce::WindowLayout layout, bool inverse, const Pool2dParams& p,
                                 int64_t batch, int64_t h, int64_t w, int64_t channels,
                                 int64_t tap_stride = 0) {
  const auto [oh, ow] = spatial_output_hw(h, w, p.kh, p.kw, p.stride, p.padding);
  return pce::WindowView{
      .layout = layout,
      .inverse = inverse,
      .h = h,
      .w = w,
      .out_h = oh,
      .out_w = ow,
      .kh = p.kh,
      .kw = p.kw,
      .stride = p.stride,
      .pad = p.padding,
      .channels = channels,
      .batch = batch,
      .tap_stride = tap_stride,
  };
}

}  // namespace

struct CanonicalPce {
  Op lowered_op;
  ProblemShape shape;
  BuiltinLowering lowering;
};

ConvGeometry extract_conv_geometry(Op op, std::span<const size_t> a, std::span<const size_t> b,
                                   const Conv2dParams& p) {
  if (op == Op::conv2d_im2col || op == Op::conv2d_winograd_3x3) {
    return {static_cast<int64_t>(a[0]), static_cast<int64_t>(a[1]), static_cast<int64_t>(a[2]),
            static_cast<int64_t>(b[0]), static_cast<int64_t>(b[1]),
            p.stride, p.padding, p.groups, a[3], b[3]};
  }
  if (op == Op::conv2d_bwd_input) {
    return {static_cast<int64_t>(a[0]), p.out_h, p.out_w,
            static_cast<int64_t>(b[0]), static_cast<int64_t>(b[1]),
            p.stride, p.padding, p.groups, b[2], b[3]};
  }
  if (op == Op::conv2d_bwd_weight) {
    return {static_cast<int64_t>(a[0]), static_cast<int64_t>(a[1]), static_cast<int64_t>(a[2]),
            p.out_h, p.out_w, p.stride, p.padding, p.groups, a[3], b[3]};
  }
  if (op == Op::conv2d_depthwise) {
    return {static_cast<int64_t>(a[0]), static_cast<int64_t>(a[1]), static_cast<int64_t>(a[2]),
            static_cast<int64_t>(b[0]), static_cast<int64_t>(b[1]),
            p.stride, p.padding, p.groups, a[3], a[3]};
  }
  if (op == Op::conv2d_depthwise_bwd_input) {
    return {static_cast<int64_t>(a[0]), p.out_h, p.out_w,
            static_cast<int64_t>(b[0]), static_cast<int64_t>(b[1]),
            p.stride, p.padding, p.groups, a[3], a[3]};
  }
  // conv2d_depthwise_bwd_weight
  return {static_cast<int64_t>(a[0]), static_cast<int64_t>(a[1]), static_cast<int64_t>(a[2]),
          p.out_h, p.out_w, p.stride, p.padding, p.groups, a[3], a[3]};
}

ExternOpStep canonicalize_external(const Node& node, const ArenaPlan& arena, size_t out_idx) {
  ExternOpStep step{node.op, {}, {}};
  const auto& out = arena.buffers[out_idx].shape;
  auto shape_of = [&](size_t i) -> const std::vector<size_t>& {
    return arena.buffers[node.operands[i].index()].shape;
  };
  switch (node.op) {
    case Op::gather_rows: {
      const auto& tbl = shape_of(0);
      const auto len = prod(shape_of(1));
      step.input_shapes = {{tbl[0], tbl[1]}, {len, 1}};
      step.output_shape = {len, tbl[1]};
      break;
    }
    case Op::scatter_add_rows: {
      const auto& src = shape_of(0);
      const auto len = prod(shape_of(1));
      step.input_shapes = {{len, src.back()}, {len, 1}};
      step.output_shape = {out[0], out[1]};
      break;
    }
    case Op::argmax_rows:
    case Op::cumsum:
      step.input_shapes = {flatten_last(shape_of(0))};
      step.output_shape = flatten_last(out);
      break;
    case Op::gather_cols:
    case Op::scatter_cols:
      step.input_shapes = {flatten_last(shape_of(0)), flatten_last(shape_of(1))};
      step.output_shape = flatten_last(out);
      break;
    default:
      throw std::invalid_argument("unsupported external op");
  }
  return step;
}

CanonicalPce canonicalize_pce(const Node& node, const ArenaPlan& arena, size_t out_idx) {
  const Op op = node.op;
  const auto rule = op_table[std::to_underlying(op)].rule;
  const auto& out = arena.buffers[out_idx].shape;
  auto shape_of = [&](size_t i) -> const std::vector<size_t>& {
    return arena.buffers[node.operands[i].index()].shape;
  };
  const auto& a = shape_of(0);

  // 1. N-D broadcast binary (add, sub, mul, maximum).
  if (rule == ShapeRule::broadcast_binary) {
    const auto& b = shape_of(1);
    const auto [m, n] = flatten_last(out);
    if (a == b) {
      ProblemShape ps{m, n};
      return {op, ps, builtin_symbolic(op, ps, node.params)};
    }
    if (a == out && prod(b) == 1 && op == Op::mul) {
      ProblemShape ps{m, n};
      return {Op::scale, ps, builtin_symbolic(Op::scale, ps)};
    }
    if (a == out && is_row_vec(b, n)) {
      if (op == Op::add) return {Op::add_row, {m, n}, builtin_symbolic(Op::add_row, {m, n})};
      if (op == Op::mul) return {Op::mul_row, {m, n}, builtin_symbolic(Op::mul_row, {m, n})};
    }
    if (a == out && is_col_vec(b, out)) {
      if (op == Op::mul) return {Op::mul_col, {m, n}, builtin_symbolic(Op::mul_col, {m, n})};
      if (op == Op::sub) return {Op::sub_col, {m, n}, builtin_symbolic(Op::sub_col, {m, n})};
    }
    ProblemShape ps{m, n};
    auto lowered = builtin_symbolic(op, ps, node.params);
    size_t align = 0;
    if (a != out) {
      auto v = make_broadcast_view(a, out, n);
      align = pce::view_inner_align(v, n);
      attach_view(lowered.program, lowered.options, 0, std::move(v));
    }
    if (b != out) {
      auto v = make_broadcast_view(b, out, n);
      const auto al = pce::view_inner_align(v, n);
      if (al > 0) align = align ? std::min(align, al) : al;
      attach_view(lowered.program, lowered.options, 1, std::move(v));
    }
    ps.view_inner_align = align;
    return {op, ps, std::move(lowered)};
  }

  // 2. N-D matmul (2D gemm, [..., M, K] @ [K, N], or batched/broadcast-batched BMM).
  if (rule == ShapeRule::matmul) {
    const auto& b = shape_of(1);
    const size_t k = a.back(), n = b.back();
    if (b.size() == 2) {
      const size_t m_eff = prod(std::span<const size_t>(a).first(a.size() - 1));
      ProblemShape ps{m_eff, n, k, 1};
      return {op, ps, builtin_symbolic(op, ps, node.params)};
    }
    const size_t m = a[a.size() - 2];
    const std::span<const size_t> out_batch(out.data(), out.size() - 2);
    const std::span<const size_t> a_batch(a.data(), a.size() - 2);
    const std::span<const size_t> b_batch(b.data(), b.size() - 2);
    const size_t batch = prod(out_batch);
    if (batch == 1) {
      ProblemShape ps{m, n, k, 1};
      return {op, ps, builtin_symbolic(op, ps, node.params)};
    }
    ProblemShape ps{m, n, k, batch};
    auto lowered = builtin_symbolic(Op::gemm, ps, node.params);
    lowered.options.views.insert_or_assign("A", make_batch_broadcast_view(a_batch, out_batch, m, k));
    lowered.options.views.insert_or_assign("B", make_batch_broadcast_view(b_batch, out_batch, k, n));
    return {Op::gemm, ps, std::move(lowered)};
  }

  // 3. N-D permute.
  if (rule == ShapeRule::permute) {
    const auto& p = std::get<PermuteParams>(node.params);
    const auto in_strides = row_major_strides(a);
    std::array<pce::AxisMode, pce::StridedView::kMaxModes> out_modes{};
    for (std::uint8_t i = 0; i < p.rank; ++i) {
      out_modes[i] = {static_cast<int64_t>(a[p.order[i]]), in_strides[p.order[i]]};
    }
    const auto [m, n] = flatten_last(out);
    auto sv = pce::StridedView::from_nd(std::span<const pce::AxisMode>(out_modes.data(), p.rank),
                                        static_cast<int64_t>(n), static_cast<int64_t>(prod(a)));
    ProblemShape ps{m, n, 1, 1, pce::view_inner_align(sv, n)};
    auto lowered = builtin_symbolic(op, ps, node.params);
    lowered.options.views.emplace("X", std::move(sv));
    return {op, ps, std::move(lowered)};
  }

  // 4. N-D Attention (supports GQA/MQA via zero-copy StridedView batch grouping).
  if (rule == ShapeRule::attention || rule == ShapeRule::attention_bwd) {
    const auto& k_buf = shape_of(1);
    const size_t b_q = prod(std::span<const size_t>(a).first(a.size() - 2));
    const size_t b_kv = prod(std::span<const size_t>(k_buf).first(k_buf.size() - 2));
    const size_t q_rows = a[a.size() - 2];
    const size_t k_rows = k_buf[k_buf.size() - 2];
    const size_t d = a.back();
    const bool is_dkv = op == Op::flash_attn_bwd_dkv_causal || op == Op::flash_attn_bwd_dkv_full;
    ProblemShape ps = is_dkv ? ProblemShape{k_rows, d, q_rows, b_q}
                             : ProblemShape{q_rows, d, k_rows, b_q};
    auto lowered = builtin_symbolic(op, ps, node.params);
    if (b_q != b_kv) {
      const auto group = static_cast<int64_t>(b_q / b_kv);
      const auto kv_view = pce::StridedView::gqa_batched(
          static_cast<int64_t>(b_kv), group, static_cast<int64_t>(k_rows), static_cast<int64_t>(d));
      lowered.options.views.insert_or_assign("Key", kv_view);
      lowered.options.views.insert_or_assign("V", kv_view);
    }
    return {op, ps, std::move(lowered)};
  }

  // 5. N-D RoPE.
  if (rule == ShapeRule::rotary) {
    const size_t b = prod(std::span<const size_t>(a).first(a.size() - 2));
    ProblemShape ps{a[a.size() - 2], a.back(), 1, b};
    return {op, ps, builtin_symbolic(op, ps, node.params)};
  }

  // 6. 4D NHWC Conv2d (im2col / bwd / depthwise).
  if (is_conv_op(op)) {
    using enum pce::WindowLayout;
    const auto& p = std::get<Conv2dParams>(node.params);
    const auto g = extract_conv_geometry(op, a, shape_of(1), p);
    const auto [oh, ow] = g.output_hw();
    const size_t taps = static_cast<size_t>(g.kh * g.kw);
    const size_t out_pix = static_cast<size_t>(g.batch * oh * ow);
    const size_t in_pix = static_cast<size_t>(g.batch * g.height * g.width);
    ProblemShape ps{};
    switch (op) {
      case Op::conv2d_im2col:
        ps = {out_pix, g.cout, taps * g.cin};
        break;
      case Op::conv2d_bwd_input:
        ps = {in_pix, g.cin, taps * g.cout};
        break;
      case Op::conv2d_bwd_weight:
        ps = {taps * g.cin, g.cout, out_pix};
        break;
      case Op::conv2d_depthwise:
        ps = {out_pix, g.cin, taps};
        break;
      case Op::conv2d_depthwise_bwd_input:
        ps = {in_pix, g.cin, taps};
        break;
      case Op::conv2d_depthwise_bwd_weight:
        ps = {taps, g.cin, out_pix};
        break;
      default:
        throw std::invalid_argument("unexpected conv op in canonicalize_pce");
    }
    auto lowered = builtin_symbolic(op, ps, node.params);
    switch (op) {
      case Op::conv2d_im2col:
        lowered.options.views.emplace("A", make_conv_window(pos_x_tap_ch, false, g, g.cin));
        break;
      case Op::conv2d_bwd_weight:
        lowered.options.views.emplace("A", make_conv_window(tap_ch_x_pos, false, g, g.cin));
        break;
      case Op::conv2d_bwd_input:
        lowered.options.views.emplace("A", make_conv_window(pos_x_tap_ch, true, g, g.cout));
        lowered.options.views.emplace("B", pce::StridedView::transpose_3d(
            static_cast<int64_t>(taps), static_cast<int64_t>(g.cin), static_cast<int64_t>(g.cout)));
        break;
      case Op::conv2d_depthwise:
        lowered.options.views.emplace("A", make_conv_window(pos_x_ch_k_tap, false, g, g.cin));
        break;
      case Op::conv2d_depthwise_bwd_input:
        lowered.options.views.emplace("A", make_conv_window(pos_x_ch_k_tap, true, g, g.cin));
        break;
      case Op::conv2d_depthwise_bwd_weight:
        lowered.options.views.emplace("A", make_conv_window(tap_x_ch_k_pos, false, g, g.cin));
        break;
      default:
        break;
    }
    return {op, ps, std::move(lowered)};
  }

  // 7. 4D NHWC Pool2d / spatial_unfold / spatial_fold.
  if (is_pool_op(op)) {
    using enum pce::WindowLayout;
    const auto& p = std::get<Pool2dParams>(node.params);
    const size_t taps = static_cast<size_t>(p.kh * p.kw);
    const int64_t batch = static_cast<int64_t>(a[0]);
    const int64_t ch = static_cast<int64_t>(a[3]);
    const int64_t in_h = (op == Op::avg_pool2d_bwd || op == Op::spatial_fold)
                             ? p.out_h
                             : static_cast<int64_t>(a[1]);
    const int64_t in_w = (op == Op::avg_pool2d_bwd || op == Op::spatial_fold)
                             ? p.out_w
                             : static_cast<int64_t>(a[2]);
    const auto [m, n] = flatten_last(out);
    ProblemShape ps = (op == Op::spatial_unfold) ? ProblemShape{m, n} : ProblemShape{m, n, taps};
    auto lowered = builtin_symbolic(op, ps, node.params);
    switch (op) {
      case Op::avg_pool2d:
        lowered.options.views.emplace("A", make_pool_window(pos_x_ch_k_tap, false, p, batch, in_h, in_w, ch));
        break;
      case Op::avg_pool2d_bwd:
        lowered.options.views.emplace("A", make_pool_window(pos_x_ch_k_tap, true, p, batch, in_h, in_w, ch));
        break;
      case Op::spatial_unfold:
        lowered.options.views.emplace("X", make_pool_window(pos_ch_x_tap, false, p, batch, in_h, in_w, ch));
        break;
      case Op::spatial_fold:
        lowered.options.views.emplace("A", make_pool_window(pos_x_ch_k_tap, true, p, batch, in_h, in_w, ch, 1));
        break;
      default:
        break;
    }
    return {op, ps, std::move(lowered)};
  }

  // 8. Last-axis reductions & default N-D elementwise/row/col ops.
  if (rule == ShapeRule::reduce_sum || rule == ShapeRule::sum_rows) {
    const auto [m, k] = flatten_last(a);
    ProblemShape ps{m, 1, k};
    return {op, ps, builtin_symbolic(op, ps, node.params)};
  }
  const auto [m, n] = flatten_last(a);
  ProblemShape ps{m, n};
  return {op, ps, builtin_symbolic(op, ps, node.params)};
}

}  // namespace tilefusion::detail
