export module tileir.ops.kernels;

import std;
export import tileir.ir.expr;
export import tileir.ops.math;

export namespace tileir::ops {

// Minimal tensor metadata needed by TileIR standard op kernel emitters.
struct TensorMeta {
  std::string_view name;
  Shape shape;
  ShapeSpec shape_spec;
  DType dtype = DType::F32;
};

struct BuiltOpKernel {
  KernelIR ir;
  std::vector<int32_t> uniform_ids;
};

inline Strides row_major_strides(const Shape& s) {
  Strides st;
  st.len = s.size();
  int32_t cur = 1;
  for (int i = static_cast<int>(s.size()) - 1; i >= 0; --i) {
    st[i] = cur;
    cur *= s[i];
  }
  return st;
}

inline Strides broadcast_strides(const Shape& src, const Shape& dst) {
  Strides src_st = row_major_strides(src);
  Strides out;
  out.len = dst.size();
  const int diff = static_cast<int>(dst.size()) - static_cast<int>(src.size());
  for (size_t i = 0; i < dst.size(); ++i) {
    int si = static_cast<int>(i) - diff;
    out[i] = (si < 0 || src[si] == 1) ? 0 : src_st[si];
  }
  return out;
}

namespace detail {

inline uint32_t add_meta_param(IRBuilder& b, const TensorMeta& m, bool is_write) {
  DType compute_dt = (m.dtype == DType::BF16 || m.dtype == DType::F16) ? DType::F32 : m.dtype;
  return b.add_param(std::string(m.name), m.shape, compute_dt, is_write, m.dtype,
                     compute_dt != m.dtype);
}

inline ShapeSpec bind_shape_spec(IRBuilder& b, const ShapeSpec& sp,
                                 const std::vector<std::string>& uniform_names,
                                 std::vector<int32_t>& out_uniform_ids) {
  auto bind_uid = [&](int32_t g_uid) -> int32_t {
    if (g_uid < 0) return -1;
    for (size_t i = 0; i < out_uniform_ids.size(); ++i) {
      if (out_uniform_ids[i] == g_uid) return static_cast<int32_t>(i);
    }
    int32_t local_idx = b.add_scalar(uniform_names[g_uid]);
    out_uniform_ids.push_back(g_uid);
    return local_idx;
  };
  ShapeSpec out;
  for (const DimSpec& d : sp) out.push_back(DimSpec{d.max_val, bind_uid(d.sym_id)});
  return out;
}

// Emit a structured 2D tile load with optional static bounds and batch base offset.
inline Expr load_tile_struct(IRBuilder& b, uint32_t p, Expr cr, Expr cc, Shape sh, Strides st,
                             bool exact, int32_t br, int32_t bc,
                             ValId base_off = kInvalidVal, float pad_val = 0.0f) {
  ValId pv = (pad_val != 0.0f) ? b.emit_const_f32(pad_val) : kInvalidVal;
  return Expr{&b, b.emit_load_tile_coords(p, cr.id, cc.id, sh, st,
                                          exact ? -1 : br, exact ? -1 : bc, base_off, pv)};
}

// Emit a structured 2D tile store with optional static bounds and batch base offset.
inline void store_tile_struct(IRBuilder& b, uint32_t p, Expr cr, Expr cc, Expr val, Shape sh,
                              Strides st, bool exact, int32_t br, int32_t bc,
                              ValId base_off = kInvalidVal) {
  b.emit_store_tile_coords(p, cr.id, cc.id, val.id, sh, st,
                           exact ? -1 : br, exact ? -1 : bc, base_off);
}

struct DotTileTriplet {
  int32_t bm, bn, bk;
};

inline DotTileTriplet choose_dot_tiles(int32_t M, int32_t N, int32_t K) noexcept {
  auto pick = [](int32_t dim, int32_t hi, int32_t mid, int32_t lo) -> int32_t {
    if (dim >= hi) return hi;
    if (dim >= mid) return mid;
    if (dim >= lo) return lo;
    return dim;
  };
  const int32_t bm = (M >= 512) ? 128 : ((M >= 256) ? 64 : pick(M, 32, 16, 4));
  const int32_t bn = (N >= 192) ? 96 : ((N >= 4 && N < 16) ? 16 : pick(N, 48, 32, 16));
  const int32_t bk = (K >= 256) ? 128 : pick(K, 64, 32, 16);
  return {bm, bn, bk};
}

inline void emit_dot_body(IRBuilder& b, uint32_t param_a, uint32_t param_b, uint32_t param_c,
                          int32_t M, int32_t N, int32_t K, DotTileTriplet t,
                          Expr r0, Expr c0, ValId base_a, ValId base_b, ValId base_c,
                          bool trans_a, bool trans_b, bool accumulate) {
  const bool exact_mn = (M % t.bm == 0) && (N % t.bn == 0);
  const bool exact_mk = (M % t.bm == 0) && (K % t.bk == 0);
  const bool exact_kn = (K % t.bk == 0) && (N % t.bn == 0);

  Expr acc0 = accumulate
                  ? load_tile_struct(b, param_c, r0, c0, {t.bm, t.bn}, {N, 1}, exact_mn, M, N, base_c)
                  : f32_tile(b, 0.0f, {t.bm, t.bn});

  auto [res] = for_loop(b, 0, K, t.bk, std::array{acc0}, [&](Expr k0, std::array<Expr, 1> st) {
    Expr ta = !trans_a
                  ? load_tile_struct(b, param_a, r0, k0, {t.bm, t.bk}, {K, 1}, exact_mk, M, K, base_a)
                  : load_tile_struct(b, param_a, k0, r0, {t.bk, t.bm}, {M, 1}, exact_mk, K, M, base_a);
    Expr tb = !trans_b
                  ? load_tile_struct(b, param_b, k0, c0, {t.bk, t.bn}, {N, 1}, exact_kn, K, N, base_b)
                  : load_tile_struct(b, param_b, c0, k0, {t.bn, t.bk}, {K, 1}, exact_kn, N, K, base_b);
    return std::array{dot(ta, tb, st[0], trans_a, trans_b)};
  });
  store_tile_struct(b, param_c, r0, c0, res, {t.bm, t.bn}, {N, 1}, exact_mn, M, N, base_c);
}

}  // namespace detail

inline void emit_batched_dot_kernel(IRBuilder& b, uint32_t param_a, uint32_t param_b,
                                    uint32_t param_c, int32_t B, int32_t M, int32_t N, int32_t K,
                                    int32_t stride_a, int32_t stride_b, int32_t stride_c,
                                    bool trans_a = false, bool trans_b = false,
                                    bool accumulate = false) {
  const bool batched = (B > 1);
  if (M <= 0 || N <= 0 || K <= 0) {
    b.begin_map(batched ? Shape{B, M, N} : Shape{M, N}, Scope::Block);
    b.end_map();
    return;
  }
  const auto t = detail::choose_dot_tiles(M, N, K);
  const int32_t d0 = b.current_loop_depth();
  const int32_t gm = (M + t.bm - 1) / t.bm;
  const int32_t gn = (N + t.bn - 1) / t.bn;
  b.begin_map(batched ? Shape{B, gm, gn} : Shape{gm, gn}, Scope::Block);

  ValId base_a = (batched && stride_a != 0) ? b.emit_index(d0, stride_a) : kInvalidVal;
  ValId base_b = (batched && stride_b != 0) ? b.emit_index(d0, stride_b) : kInvalidVal;
  ValId base_c = batched ? b.emit_index(d0, stride_c) : kInvalidVal;
  const int32_t dm = batched ? (d0 + 1) : d0;
  detail::emit_dot_body(b, param_a, param_b, param_c, M, N, K, t,
                        idx(b, dm, t.bm), idx(b, dm + 1, t.bn),
                        base_a, base_b, base_c, trans_a, trans_b, accumulate);
  b.end_map();
}

inline void emit_dot_kernel(IRBuilder& b, uint32_t param_a, uint32_t param_b, uint32_t param_c,
                            int32_t M, int32_t N, int32_t K,
                            bool trans_a = false, bool trans_b = false, bool accumulate = false) {
  emit_batched_dot_kernel(b, param_a, param_b, param_c, 1, M, N, K, 0, 0, 0,
                          trans_a, trans_b, accumulate);
}

inline void emit_reduce_kernel(IRBuilder& b, ReduceOp op, uint32_t param_in,
                               uint32_t param_out, int32_t axis) {
  if (param_in >= b.ir().params.size()) return;
  const Shape& in_sh = b.ir().params[param_in].shape;
  const uint64_t total = shape_numel(in_sh);
  if (total == 0) {
    b.begin_map(Shape{0}, Scope::Block);
    b.end_map();
    return;
  }
  const float init_val = (op == ReduceOp::Sum) ? 0.0f : -1e30f;
  auto combine = [&](Expr a, Expr x) -> Expr { return (op == ReduceOp::Sum) ? (a + x) : max(a, x); };
  auto tile_red = [&](Expr t) -> Expr {
    return (op == ReduceOp::Sum) ? reduce_sum(t, -1) : reduce_max(t, -1);
  };
  const int32_t d0 = b.current_loop_depth();

  if (axis < 0) {
    const int32_t N = static_cast<int32_t>(total), BT = std::min(N, 8);
    const bool exact = (N % BT == 0);
    b.begin_map(Shape{1}, Scope::Block);
    Expr v0 = index_c(b, 0);
    auto [acc] = for_loop(b, 0, N, BT, std::array{f32(b, init_val)},
        [&](Expr k0, std::array<Expr, 1> st) {
          Expr t = detail::load_tile_struct(b, param_in, v0, k0, {1, BT}, {N, 1},
                                            exact, 1, N, kInvalidVal, init_val);
          return std::array{combine(st[0], tile_red(t))};
        });
    store_at(b, param_out, v0, acc);
    b.end_map();
    return;
  }

  int32_t outer = 1, red = in_sh[axis], inner = 1;
  for (int32_t i = 0; i < axis; ++i) outer *= in_sh[i];
  for (size_t i = static_cast<size_t>(axis) + 1; i < in_sh.size(); ++i) inner *= in_sh[i];

  if (inner == 1) {
    const int32_t BT = std::min(red, 8);
    const bool exact = (red % BT == 0);
    b.begin_map(Shape{outer}, Scope::Block);
    Expr o = idx(b, d0);
    auto [acc] = for_loop(b, 0, red, BT, std::array{f32(b, init_val)},
        [&](Expr k0, std::array<Expr, 1> st) {
          Expr t = detail::load_tile_struct(b, param_in, o, k0, {1, BT}, {red, 1},
                                            exact, outer, red, kInvalidVal, init_val);
          return std::array{combine(st[0], tile_red(t))};
        });
    store_at(b, param_out, o, acc);
    b.end_map();
    return;
  }

  const int32_t BI = std::min(inner, 8);
  const bool exact = (inner % BI == 0);
  b.begin_map(Shape{outer, (inner + BI - 1) / BI}, Scope::Block);
  Expr o = idx(b, d0), i0 = idx(b, d0 + 1, BI);
  ValId base_o = (outer > 1) ? b.emit_index(d0, red * inner) : kInvalidVal;
  auto [acc] = for_loop(b, 0, red, 1, std::array{f32_tile(b, init_val, {1, BI})},
      [&](Expr r, std::array<Expr, 1> st) {
        Expr t = detail::load_tile_struct(b, param_in, r, i0, {1, BI}, {inner, 1},
                                          exact, red, inner, base_o, init_val);
        return std::array{combine(st[0], t)};
      });
  detail::store_tile_struct(b, param_out, o, i0, acc, {1, BI}, {inner, 1}, exact, outer, inner);
  b.end_map();
}

inline BuiltOpKernel make_matmul_kernel(const std::string& name, const TensorMeta& a,
                                        const TensorMeta& b_meta, const TensorMeta& c,
                                        bool trans_a, bool trans_b) {
  BuiltOpKernel res;
  res.ir.name = name;
  IRBuilder b(res.ir);
  uint32_t pa = detail::add_meta_param(b, a, false);
  uint32_t pb = detail::add_meta_param(b, b_meta, false);
  uint32_t pc = detail::add_meta_param(b, c, true);

  const size_t ra = a.shape.size(), rb = b_meta.shape.size();
  const int32_t M = trans_a ? a.shape[ra - 1] : a.shape[ra - 2];
  const int32_t K = trans_a ? a.shape[ra - 2] : a.shape[ra - 1];
  const int32_t N = trans_b ? b_meta.shape[rb - 2] : b_meta.shape[rb - 1];

  int32_t ba = 1, bb = 1;
  for (size_t i = 0; i + 2 < ra; ++i) ba *= a.shape[i];
  for (size_t i = 0; i + 2 < rb; ++i) bb *= b_meta.shape[i];
  const int32_t B = std::max(ba, bb);

  emit_batched_dot_kernel(b, pa, pb, pc, B, M, N, K,
                          (ba > 1) ? M * K : 0, (bb > 1) ? K * N : 0, M * N,
                          trans_a, trans_b, false);
  return res;
}

inline BuiltOpKernel make_elem_kernel(const std::string& name, ElemOp op,
                                      const std::vector<TensorMeta>& inputs,
                                      const TensorMeta& out,
                                      const std::vector<std::string>& uniform_names) {
  BuiltOpKernel res;
  res.ir.name = name;
  IRBuilder b(res.ir);
  std::vector<uint32_t> pin;
  pin.reserve(inputs.size());
  for (const auto& m : inputs) pin.push_back(detail::add_meta_param(b, m, false));
  uint32_t pout = detail::add_meta_param(b, out, true);

  bool needs_nd = spec_has_syms(out.shape_spec);
  for (const auto& m : inputs) {
    if (m.shape != out.shape) needs_nd = true;
  }

  if (!needs_nd) {
    b.begin_map({static_cast<int32_t>(shape_numel(out.shape))});
  } else {
    b.begin_map(detail::bind_shape_spec(b, out.shape_spec, uniform_names, res.uniform_ids));
  }
  SmallVec<ValId, 3> vals;
  for (size_t i = 0; i < pin.size(); ++i) {
    vals.push_back(b.emit_load(pin[i], needs_nd ? broadcast_strides(inputs[i].shape, out.shape)
                                                : Strides{1}));
  }
  ValId r = b.emit_elem(op, vals[0], vals.size() > 1 ? vals[1] : kInvalidVal,
                        vals.size() > 2 ? vals[2] : kInvalidVal);
  b.emit_store(pout, r, needs_nd ? row_major_strides(out.shape) : Strides{1});
  b.end_map();
  return res;
}

inline BuiltOpKernel make_reduce_kernel(const std::string& name, ReduceOp op,
                                        const TensorMeta& in, const TensorMeta& out,
                                        int32_t axis) {
  BuiltOpKernel res;
  res.ir.name = name;
  IRBuilder b(res.ir);
  emit_reduce_kernel(b, op, detail::add_meta_param(b, in, false),
                     detail::add_meta_param(b, out, true), axis);
  return res;
}

inline BuiltOpKernel make_cast_kernel(const std::string& name, const TensorMeta& in,
                                      const TensorMeta& out,
                                      const std::vector<std::string>& uniform_names) {
  BuiltOpKernel res;
  res.ir.name = name;
  IRBuilder b(res.ir);
  uint32_t pin = detail::add_meta_param(b, in, false);
  uint32_t pout = detail::add_meta_param(b, out, true);
  const bool sym = spec_has_syms(out.shape_spec);
  const Strides st = sym ? row_major_strides(out.shape) : Strides{1};
  if (sym) {
    b.begin_map(detail::bind_shape_spec(b, out.shape_spec, uniform_names, res.uniform_ids));
  } else {
    b.begin_map({static_cast<int32_t>(shape_numel(out.shape))});
  }
  store(b, pout, load(b, pin, st), st);
  b.end_map();
  return res;
}

inline BuiltOpKernel make_transpose_kernel(const std::string& name, const TensorMeta& in,
                                           const TensorMeta& out,
                                           const Strides& perm,
                                           const std::vector<std::string>& uniform_names) {
  BuiltOpKernel res;
  res.ir.name = name;
  IRBuilder b(res.ir);
  uint32_t pin = detail::add_meta_param(b, in, false);
  uint32_t pout = detail::add_meta_param(b, out, true);
  auto in_st = row_major_strides(in.shape);
  Strides perm_st;
  perm_st.len = perm.size();
  for (size_t i = 0; i < perm.size(); ++i) perm_st[i] = in_st[perm[i]];
  auto out_st = row_major_strides(out.shape);
  b.begin_map(detail::bind_shape_spec(b, out.shape_spec, uniform_names, res.uniform_ids));
  store(b, pout, load(b, pin, perm_st), out_st);
  b.end_map();
  return res;
}

// Streaming tiled Online Softmax kernel over X[R, N] -> Y[R, N].
inline KernelIR make_online_softmax_kernel(const std::string& name, int32_t R, int32_t N,
                                           int32_t BN = 16) {
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t pX = b.add_param("X", Shape{R, N}, DType::F32, false);
  uint32_t pY = b.add_param("Y", Shape{R, N}, DType::F32, true);
  const bool exact = (N % BN == 0);

  b.begin_map(Shape{R});
  Expr r = idx(b, 0);
  auto [m_f, l_f] = for_loop(b, 0, N, BN, std::array{f32(b, -1e30f), f32(b, 0.0f)},
      [&](Expr k0, std::array<Expr, 2> st) {
        auto [m, l] = st;
        Expr x = detail::load_tile_struct(b, pX, r, k0, {1, BN}, {N, 1}, exact, R, N, kInvalidVal, -1e30f);
        Expr m_new = max(m, reduce_max(x, -1));
        Expr p = exp(x - m_new);
        return std::array{m_new, l * exp(m - m_new) + reduce_sum(p, -1)};
      });
  for_loop(b, 0, N, BN, [&](Expr k0) {
    Expr x = detail::load_tile_struct(b, pX, r, k0, {1, BN}, {N, 1}, exact, R, N, kInvalidVal, -1e30f);
    detail::store_tile_struct(b, pY, r, k0, exp(x - m_f) / l_f, {1, BN}, {N, 1}, exact, R, N);
  });
  b.end_map();
  return ir;
}

// Fused Causal FlashAttention-2 forward kernel over Q, K, V, O [BH, T, D].
inline KernelIR make_flash_attn_causal_kernel(const std::string& name, int32_t BH, int32_t T,
                                              int32_t D, float scale,
                                              int32_t BM = 16, int32_t BN = 16) {
  KernelIR ir;
  ir.name = name;
  IRBuilder b(ir);
  uint32_t pQ = b.add_param("Q", Shape{BH, T, D}, DType::F32, false);
  uint32_t pK = b.add_param("K", Shape{BH, T, D}, DType::F32, false);
  uint32_t pV = b.add_param("V", Shape{BH, T, D}, DType::F32, false);
  uint32_t pO = b.add_param("O", Shape{BH, T, D}, DType::F32, true);

  b.begin_map(Shape{BH, (T + BM - 1) / BM}, Scope::Block);
  ValId base = b.emit_index(0, T * D);
  Expr q0 = idx(b, 1, BM), zero = index_c(b, 0);
  const bool exact_q = (T % BM == 0), exact_kv = (T % BN == 0);

  Expr q = detail::load_tile_struct(b, pQ, q0, zero, Shape{BM, D}, {D, 1}, exact_q, T, D, base);
  Expr q_rows = to_f32(iota_tile(b, Shape{BM, 1}, 1, 0) + q0);
  Expr k_iota = iota_tile(b, Shape{1, BN}, 0, 1);

  auto [o_f, m_f, l_f] = for_loop(b, 0, min(q0 + BM, T), BN,
      std::array{f32_tile(b, 0.0f, Shape{BM, D}),
                 f32_tile(b, -1e30f, Shape{BM, 1}),
                 f32_tile(b, 0.0f, Shape{BM, 1})},
      [&](Expr k0, std::array<Expr, 3> st) {
        auto [o, m, l] = st;
        Expr k = detail::load_tile_struct(b, pK, k0, zero, Shape{BN, D}, {D, 1}, exact_kv, T, D, base);
        Expr v = detail::load_tile_struct(b, pV, k0, zero, Shape{BN, D}, {D, 1}, exact_kv, T, D, base);

        Expr scores = dot(q, k, false, true) * scale;
        scores = select(q_rows < to_f32(k_iota + k0), -1e30f, scores);

        Expr m_new = max(m, reduce_max(scores, 1));
        Expr alpha = exp(m - m_new);
        Expr p = exp(scores - m_new);
        return std::array{dot(p, v, o * alpha), m_new, l * alpha + reduce_sum(p, 1)};
      });

  detail::store_tile_struct(b, pO, q0, zero, o_f / l_f, Shape{BM, D}, {D, 1}, exact_q, T, D, base);
  b.end_map();
  return ir;
}

}  // namespace tileir::ops
