#include "simd_ops.hpp"

namespace tilefusion::host::detail::cpu {
namespace {

namespace x = asmjit::x86;
using Code = pce::Op;

alignas(32) constexpr std::int32_t kLaneRamp[8] = {0, 1, 2, 3, 4, 5, 6, 7};

struct Node {
  enum class Kind : std::uint8_t { input, coord, expr };
  Kind kind = Kind::expr;
  std::size_t rows = 1, cols = 1;
  int row_axis = -1, col_axis = -1;  // Propagated valid-bound axes for safe tail loops
  // For Kind::input
  std::size_t ptr_slot = 0;
  SlotSpec spec{};
  // For Kind::coord
  int coord_axis = -1;
  // For Kind::expr
  Code op = Code::literal;
  std::vector<std::size_t> args;
  float literal = 0.0f;
  bool cast_half = false;
  // Scratch assignment (in bytes from `scratch` base), or direct outgoing slot.
  std::optional<std::size_t> scratch_off;
  std::size_t scratch_stride_floats = 0;
  std::optional<std::size_t> direct_out_slot;
};

struct BlockDAG {
  std::vector<Node> nodes;
  std::vector<std::size_t> out_nodes;
  std::vector<SlotSpec> out_specs;
  std::size_t in_ptrs = 0;
  std::size_t scratch_bytes = 0;
  std::size_t dot_pack_off = 0;
  std::vector<std::uint8_t> zero_init_state;
  std::vector<std::uint8_t> skip_zero_init;
};

BlockDAG build_dag(const pce::Program& ir, ProblemShape shape, const pce::Block& block,
                   std::span<const SlotSpec> incoming, std::span<const SlotSpec> slice_specs,
                   std::span<const SlotSpec> outgoing, std::span<const std::size_t> out_values,
                   std::span<const std::uint8_t> zero_init_state) {
  BlockDAG dag;
  dag.in_ptrs = incoming.size() + slice_specs.size();
  dag.out_specs.assign(outgoing.begin(), outgoing.end());
  dag.zero_init_state.assign(zero_init_state.begin(), zero_init_state.end());
  dag.skip_zero_init.assign(outgoing.size(), 0);
  const std::size_t vl = static_cast<std::size_t>(simd_lanes());
  const std::size_t nr = static_cast<std::size_t>(dot_nr());

  std::vector<std::size_t> slots;
  for (std::size_t i = 0; i < incoming.size(); ++i) {
    Node n;
    n.kind = Node::Kind::input;
    n.rows = incoming[i].rows;
    n.cols = incoming[i].cols;
    n.row_axis = incoming[i].row_axis;
    n.col_axis = incoming[i].col_axis;
    n.ptr_slot = i;
    n.spec = incoming[i];
    slots.push_back(dag.nodes.size());
    dag.nodes.push_back(std::move(n));
  }

  std::size_t slice_idx = 0;
  for (const auto& b : block.bindings) {
    if (std::holds_alternative<pce::Slice>(b)) {
      const auto& sp = slice_specs[slice_idx];
      Node n;
      n.kind = Node::Kind::input;
      n.rows = sp.rows;
      n.cols = sp.cols;
      n.row_axis = sp.row_axis;
      n.col_axis = sp.col_axis;
      n.ptr_slot = incoming.size() + slice_idx;
      n.spec = sp;
      ++slice_idx;
      slots.push_back(dag.nodes.size());
      dag.nodes.push_back(std::move(n));
    } else if (const auto* coord = std::get_if<pce::Coord>(&b)) {
      Node n;
      n.kind = Node::Kind::coord;
      n.rows = coord->type.shape[0];
      n.cols = coord->type.shape[1];
      n.coord_axis = coord->coord ? static_cast<int>(*coord->coord) : -1;
      slots.push_back(dag.nodes.size());
      dag.nodes.push_back(std::move(n));
    } else {
      const auto& call = std::get<pce::Call>(b);
      const auto& fn = ir.payloads[call.payload];
      std::vector<std::size_t> local;
      for (auto id : call.args) local.push_back(slots[id]);
      for (const auto& inst : fn.ops) {
        Node n;
        n.kind = Node::Kind::expr;
        n.rows = inst.type.shape[0];
        n.cols = inst.type.shape[1];
        n.op = inst.op == Code::dim_extent ? Code::literal : inst.op;
        n.literal = inst.op == Code::dim_extent
                        ? static_cast<float>(tile_dim_extent(ir, shape, inst.dim))
                        : inst.literal;
        n.cast_half = inst.op == Code::cast && inst.type.dtype == DType::f16;
        for (auto arg : inst.args) n.args.push_back(local[arg]);
        // Propagate valid-bound axes so fused pointwise/row-reduce never reads past tail edges.
        if (n.op == Code::transpose) {
          n.row_axis = dag.nodes[n.args[0]].col_axis;
          n.col_axis = dag.nodes[n.args[0]].row_axis;
        } else if (n.op == Code::dot) {
          n.row_axis = dag.nodes[n.args[0]].row_axis;
          n.col_axis = dag.nodes[n.args[1]].col_axis;
        } else if (n.op == Code::concat) {
          const auto& a = dag.nodes[n.args[0]];
          if (a.rows == n.rows && a.row_axis >= 0) n.row_axis = a.row_axis;
        } else {
          for (auto arg : n.args) {
            const auto& a = dag.nodes[arg];
            if (n.row_axis < 0 && a.rows == n.rows && a.row_axis >= 0) n.row_axis = a.row_axis;
            if (n.col_axis < 0 && a.cols == n.cols && a.col_axis >= 0) n.col_axis = a.col_axis;
          }
          if (n.op == Code::row_sum || n.op == Code::row_max) n.col_axis = -1;
        }
        local.push_back(dag.nodes.size());
        dag.nodes.push_back(std::move(n));
      }
      for (auto id : fn.results) slots.push_back(local[id]);
    }
  }
  for (auto id : out_values) dag.out_nodes.push_back(slots[id]);

  // Usage analysis + static 64B scratch coloring.
  const std::size_t count = dag.nodes.size();
  std::vector<std::size_t> uses(count, 0), last(count, 0);
  std::vector<bool> used_by_dot(count, false), used_by_non_dot(count, false),
      used_by_transpose(count, false);

  for (std::size_t i = 0; i < count; ++i) {
    const auto& n = dag.nodes[i];
    if (n.kind != Node::Kind::expr) continue;
    for (std::size_t a_idx = 0; a_idx < n.args.size(); ++a_idx) {
      const auto arg = n.args[a_idx];
      ++uses[arg];
      last[arg] = i;
      if (n.op == Code::dot && a_idx < 2) used_by_dot[arg] = true;
      else used_by_non_dot[arg] = true;
      if (n.op == Code::transpose) used_by_transpose[arg] = true;
    }
  }
  for (std::size_t o = 0; o < dag.out_nodes.size(); ++o) {
    const auto id = dag.out_nodes[o];
    ++uses[id];
    last[id] = count;
    used_by_non_dot[id] = true;
    // Allow single-use dot directly targeting a scratch outgoing slot to write in-place.
    auto& dn = dag.nodes[id];
    if (dn.kind == Node::Kind::expr && dn.op == Code::dot &&
        uses[id] == 1 && outgoing[o].kind == SlotKind::scratch) {
      dn.direct_out_slot = dag.in_ptrs + o;
      if (dn.args.size() == 3) {
        const auto acc_id = dn.args[2];
        const auto& acn = dag.nodes[acc_id];
        const std::size_t state_base = incoming.size() >= outgoing.size()
                                           ? incoming.size() - outgoing.size()
                                           : incoming.size();
        if (acn.kind == Node::Kind::input && acn.ptr_slot == state_base + o &&
            acn.ptr_slot < dag.zero_init_state.size() &&
            dag.zero_init_state[acn.ptr_slot] && uses[acc_id] == 1) {
          dag.skip_zero_init[o] = 1;
        }
      }
    }
  }

  std::vector<bool> need_scratch(count, false);
  std::size_t max_dot_k = 0;
  for (std::size_t i = count; i-- > 0;) {
    const auto& n = dag.nodes[i];
    if (n.kind == Node::Kind::input) {
      const bool direct = n.spec.kind == SlotKind::direct_f32 || n.spec.kind == SlotKind::direct_f16;
      if (direct && (used_by_dot[i] || used_by_transpose[i])) need_scratch[i] = true;
      continue;
    }
    if (n.kind == Node::Kind::coord) continue;
    const bool fused_transpose = n.op == Code::transpose && used_by_dot[i] && !used_by_non_dot[i];
    if (fused_transpose) {
      const auto src = n.args[0];
      used_by_dot[src] = true;
      last[src] = std::max(last[src], last[i]);
      continue;
    }
    if (n.op == Code::dot) {
      const auto& lhs = dag.nodes[n.args[0]];
      max_dot_k = std::max(max_dot_k, lhs.cols);
      if (!n.direct_out_slot) need_scratch[i] = true;
      continue;
    }
    const bool barrier = n.op == Code::row_sum || n.op == Code::row_max ||
                         n.op == Code::transpose || (n.op == Code::concat && last[i] < count);
    const bool view = n.op == Code::left_half || n.op == Code::right_half;
    if (!view && n.op != Code::literal &&
        (barrier || uses[i] > 1 || used_by_dot[i] || used_by_transpose[i])) {
      need_scratch[i] = true;
    } else {
      for (auto arg : n.args) last[arg] = std::max(last[arg], last[i]);
    }
  }

  struct Slot { std::size_t off, bytes, through; };
  std::vector<Slot> pool;
  for (std::size_t i = 0; i < count; ++i) {
    if (!need_scratch[i]) continue;
    auto& n = dag.nodes[i];
    const bool is_row_vec = (n.kind == Node::Kind::expr) &&
                            (n.op == Code::row_sum || n.op == Code::row_max);
    const std::size_t stride = is_row_vec ? 1 : align_up(n.cols, vl);
    const std::size_t bytes = align_up(n.rows * stride * sizeof(float), 64);
    n.scratch_stride_floats = stride;
    auto it = std::ranges::find_if(pool, [&](const Slot& s) {
      return s.through < i && s.bytes >= bytes;
    });
    if (it == pool.end()) {
      n.scratch_off = dag.scratch_bytes;
      pool.push_back({dag.scratch_bytes, bytes, last[i]});
      dag.scratch_bytes += bytes;
    } else {
      n.scratch_off = it->off;
      it->through = last[i];
    }
  }
  if (max_dot_k > 0) {
    dag.dot_pack_off = dag.scratch_bytes;
    dag.scratch_bytes +=
        align_up((align_up(max_dot_k * nr, 16) + align_up(DOT_MR * max_dot_k, 16)) * sizeof(float), 64);
  }
  return dag;
}

class BlockEmitter {
  x::Compiler& c;
  Simd& simd;
  SimdOps ops;
  const BlockDAG& dag;
  std::vector<std::unique_ptr<DotTileDesc>>& dot_descs;
  DotFn dot_fn;
  x::Gp ptrs, ctx, scratch, zero;

  x::Gp load_slot_ptr(std::size_t slot) {
    auto p = c.new_gp_ptr();
    c.mov(p, x::ptr(ptrs, static_cast<int>(slot * sizeof(void*))));
    return p;
  }

  x::Gp load_valid(int axis, std::size_t fallback) {
    auto v = c.new_gp64();
    if (axis >= 0) {
      c.mov(v.r32(), x::dword_ptr(ctx, static_cast<int>(16 + axis * 4)));
    } else {
      c.mov(v, static_cast<std::int64_t>(fallback));
    }
    return v;
  }

  x::Vec splat_ss(x::Vec s) {
    auto v = simd.new_vec();
    if (ops.wide) {
      c.vbroadcastss(v.ymm(), s.xmm());
    } else {
      c.movaps(v.xmm(), s.xmm());
      c.shufps(v.xmm(), v.xmm(), 0);
    }
    return v;
  }

  x::Gp row_ptr(std::size_t id, x::Gp r, bool& is_half) {
    const auto& n = dag.nodes[id];
    is_half = false;
    if (n.scratch_off) {
      auto p = c.new_gp_ptr();
      c.lea(p, x::ptr(scratch, static_cast<int>(*n.scratch_off)));
      if (n.rows > 1) {
        auto off = c.new_gp64();
        c.imul(off, r, static_cast<int>(n.scratch_stride_floats * sizeof(float)));
        c.add(p, off);
      }
      return p;
    }
    is_half = (n.spec.kind == SlotKind::direct_f16);
    auto p = load_slot_ptr(n.ptr_slot);
    if (n.rows > 1) {
      auto off = c.new_gp64();
      c.imul(off, r, static_cast<int>(n.spec.row_stride_bytes));
      c.add(p, off);
    }
    return p;
  }

  x::Vec eval_coord(const Node& n, x::Gp r, x::Gp j, bool vec) {
    auto base = c.new_gp32();
    if (n.coord_axis >= 0) c.mov(base, x::dword_ptr(ctx, n.coord_axis * 4));
    else c.xor_(base, base);
    if (n.cols == 1) {
      c.add(base, r.r32());
      auto s = c.new_xmm_ss();
      simd.s_cvt_int_to_f32(s, base);
      return vec ? splat_ss(s) : s;
    }
    c.add(base, j.r32());
    if (!vec) {
      auto s = c.new_xmm_ss();
      simd.s_cvt_int_to_f32(s, base);
      return s;
    }
    auto b_xmm = c.new_xmm();
    if (ops.wide) c.vmovd(b_xmm, base);
    else c.movd(b_xmm, base);
    auto v = simd.new_vec();
    if (ops.wide) c.vpbroadcastd(v.ymm(), b_xmm);
    else {
      c.movdqa(v.xmm(), b_xmm);
      c.pshufd(v.xmm(), v.xmm(), 0);
    }
    auto ramp_p = c.new_gp_ptr();
    c.mov(ramp_p, std::uintptr_t(kLaneRamp));
    auto ramp = simd.new_vec();
    if (ops.wide) c.vmovdqu(ramp.ymm(), x::ymmword_ptr(ramp_p));
    else c.movdqu(ramp.xmm(), x::xmmword_ptr(ramp_p));
    simd.v_add_i32(v, v, ramp);
    auto f = simd.new_vec();
    simd.v_cvt_i32_to_f32(f, v);
    return f;
  }

  x::Vec eval(std::size_t id, x::Gp r, x::Gp j, bool vec, bool defining = false) {
    const auto& n = dag.nodes[id];
    if (n.rows == 1) r = zero;
    if (n.cols == 1) j = zero;

    if ((n.scratch_off && !defining) || n.kind == Node::Kind::input) {
      bool half = false;
      auto rp = row_ptr(id, r, half);
      if (n.cols == 1) {
        auto s = ops.load_scalar(rp, zero, half);
        return vec ? splat_ss(s) : s;
      }
      return vec ? ops.load_vec(rp, j, half) : ops.load_scalar(rp, j, half);
    }
    if (n.kind == Node::Kind::coord) return eval_coord(n, r, j, vec);

    auto arg = [&](std::size_t k) { return eval(n.args[k], r, j, vec); };
    auto lift_vec = [&](x::Vec s) { return vec ? s : splat_ss(s); };
    auto out = vec ? simd.new_vec() : c.new_xmm_ss();
    switch (n.op) {
      case Code::literal: {
        auto f = ops.fconst(n.literal);
        return vec ? f : f.xmm();
      }
      case Code::add:
        if (vec) simd.v_add_f32(out, arg(0), arg(1));
        else simd.s_add_f32(out, arg(0), arg(1));
        return out;
      case Code::sub:
        if (vec) simd.v_sub_f32(out, arg(0), arg(1));
        else simd.s_sub_f32(out, arg(0), arg(1));
        return out;
      case Code::mul:
        if (vec) simd.v_mul_f32(out, arg(0), arg(1));
        else simd.s_mul_f32(out, arg(0), arg(1));
        return out;
      case Code::div:
        if (vec) simd.v_div_f32(out, arg(0), arg(1));
        else simd.s_div_f32(out, arg(0), arg(1));
        return out;
      case Code::sqrt: return vec ? ops.v_sqrt(arg(0)) : ops.v_sqrt(lift_vec(arg(0))).xmm();
      case Code::rsqrt: return vec ? ops.v_rsqrt(arg(0)) : ops.v_rsqrt(lift_vec(arg(0))).xmm();
      case Code::exp: return vec ? ops.v_exp(arg(0)) : ops.v_exp(lift_vec(arg(0))).xmm();
      case Code::log: return vec ? ops.v_log(arg(0)) : ops.v_log(lift_vec(arg(0))).xmm();
      case Code::silu: return vec ? ops.v_silu(arg(0)) : ops.v_silu(lift_vec(arg(0))).xmm();
      case Code::ge: return vec ? ops.v_ge(arg(0), arg(1)) : ops.v_ge(lift_vec(arg(0)), lift_vec(arg(1))).xmm();
      case Code::lt: return vec ? ops.v_lt(arg(0), arg(1)) : ops.v_lt(lift_vec(arg(0)), lift_vec(arg(1))).xmm();
      case Code::select:
        return vec ? ops.v_select(arg(0), arg(1), arg(2))
                   : ops.v_select(lift_vec(arg(0)), lift_vec(arg(1)), lift_vec(arg(2))).xmm();
      case Code::cast:
        if (!n.cast_half) return arg(0);
        return vec ? ops.v_cast_f16_roundtrip(arg(0)) : ops.v_cast_f16_roundtrip(lift_vec(arg(0))).xmm();
      case Code::left_half: return eval(n.args[0], r, j, vec);
      case Code::right_half: {
        auto col = c.new_gp64();
        c.lea(col, x::ptr(j, static_cast<int>(n.cols)));
        return eval(n.args[0], r, col, vec);
      }
      default: std::unreachable();
    }
  }

  void emit_row_loop(x::Gp r_end, auto body) {
    auto r = c.new_gp64();
    c.xor_(r, r);
    auto top = c.new_label(), done = c.new_label();
    c.cmp(r, r_end);
    c.jae(done);
    c.bind(top);
    body(r);
    c.inc(r);
    c.cmp(r, r_end);
    c.jb(top);
    c.bind(done);
  }

  void emit_col_store(std::size_t val_id, x::Gp r, x::Gp dst_row, x::Gp c_end, bool dst_half,
                      bool defining) {
    const int vl = ops.lanes();
    auto j = c.new_gp64(), vec_end = c.new_gp64();
    c.xor_(j, j);
    c.mov(vec_end, c_end);
    c.and_(vec_end, -vl);
    auto vtop = c.new_label(), vdone = c.new_label();
    c.cmp(j, vec_end);
    c.jae(vdone);
    c.bind(vtop);
    ops.store_vec(dst_row, j, eval(val_id, r, j, true, defining), dst_half);
    c.add(j, vl);
    c.cmp(j, vec_end);
    c.jb(vtop);
    c.bind(vdone);

    auto ttop = c.new_label(), tdone = c.new_label();
    c.cmp(j, c_end);
    c.jae(tdone);
    c.bind(ttop);
    ops.store_scalar(dst_row, j, eval(val_id, r, j, false, defining), dst_half);
    c.inc(j);
    c.cmp(j, c_end);
    c.jb(ttop);
    c.bind(tdone);
  }

  void emit_2d_store(std::size_t val_id, x::Gp dst_base, std::size_t dst_stride_bytes,
                     bool dst_half, int row_axis, int col_axis, bool defining) {
    const auto& n = dag.nodes[val_id];
    auto r_end = load_valid(row_axis, n.rows);
    auto c_end = load_valid(col_axis, n.cols);
    emit_row_loop(r_end, [&](x::Gp r) {
      auto dst_row = c.new_gp_ptr();
      c.mov(dst_row, dst_base);
      if (n.rows > 1) {
        auto off = c.new_gp64();
        c.imul(off, r, static_cast<int>(dst_stride_bytes));
        c.add(dst_row, off);
      }
      if (n.kind == Node::Kind::expr && n.op == Code::concat) {
        const auto split = dag.nodes[n.args[0]].cols;
        auto l_end = c.new_gp64();
        c.mov(l_end, static_cast<std::int64_t>(split));
        emit_col_store(n.args[0], r, dst_row, l_end, dst_half, false);
        auto r_dst = c.new_gp_ptr();
        c.lea(r_dst, x::ptr(dst_row, static_cast<int>(split * (dst_half ? 2 : 4))));
        auto r_cols = c.new_gp64();
        c.mov(r_cols, static_cast<std::int64_t>(dag.nodes[n.args[1]].cols));
        emit_col_store(n.args[1], r, r_dst, r_cols, dst_half, false);
      } else {
        emit_col_store(val_id, r, dst_row, c_end, dst_half, defining);
      }
    });
  }

  void emit_fill_vecs(x::Gp dst_base, std::size_t total_vecs, float pad) {
    auto pad_v = ops.fconst(pad);
    auto fp = c.new_gp_ptr(), k = c.new_gp64();
    c.mov(fp, dst_base);
    c.mov(k, static_cast<std::int64_t>(total_vecs));
    auto ftop = c.new_label(), fdone = c.new_label();
    c.test(k, k);
    c.jz(fdone);
    c.bind(ftop);
    simd.v_storeuvec_f32(x::ptr(fp), pad_v);
    c.add(fp, ops.vec_bytes());
    c.dec(k);
    c.jnz(ftop);
    c.bind(fdone);
  }

  void emit_materialize_slice(std::size_t id) {
    const auto& n = dag.nodes[id];
    auto dst_base = c.new_gp_ptr();
    c.lea(dst_base, x::ptr(scratch, static_cast<int>(*n.scratch_off)));
    const auto stride_b = n.scratch_stride_floats * sizeof(float);

    // Aligned vector fill with pad (uses pointer increment to keep SIB scale legal on x86-64).
    emit_fill_vecs(dst_base, (n.rows * n.scratch_stride_floats) / ops.lanes(), n.spec.pad);

    // Copy valid_r x valid_c from direct tensor into scratch.
    const bool half = n.spec.kind == SlotKind::direct_f16;
    auto src_base = load_slot_ptr(n.ptr_slot);
    auto r_end = load_valid(n.spec.row_axis, n.rows);
    auto c_end = load_valid(n.spec.col_axis, n.cols);
    emit_row_loop(r_end, [&](x::Gp r) {
      auto sr = c.new_gp_ptr(), dr = c.new_gp_ptr();
      c.mov(sr, src_base);
      c.mov(dr, dst_base);
      if (n.rows > 1) {
        auto so = c.new_gp64(), doff = c.new_gp64();
        c.imul(so, r, static_cast<int>(n.spec.row_stride_bytes));
        c.imul(doff, r, static_cast<int>(stride_b));
        c.add(sr, so);
        c.add(dr, doff);
      }
      const int vl = ops.lanes();
      auto j = c.new_gp64(), ve = c.new_gp64();
      c.xor_(j, j);
      c.mov(ve, c_end);
      c.and_(ve, -vl);
      auto vt = c.new_label(), vd = c.new_label();
      c.cmp(j, ve);
      c.jae(vd);
      c.bind(vt);
      ops.store_vec(dr, j, ops.load_vec(sr, j, half), false);
      c.add(j, vl);
      c.cmp(j, ve);
      c.jb(vt);
      c.bind(vd);
      auto tt = c.new_label(), td = c.new_label();
      c.cmp(j, c_end);
      c.jae(td);
      c.bind(tt);
      ops.store_scalar(dr, j, ops.load_scalar(sr, j, half), false);
      c.inc(j);
      c.cmp(j, c_end);
      c.jb(tt);
      c.bind(td);
    });
  }

  void emit_row_reduce(std::size_t id) {
    const auto& n = dag.nodes[id];
    const auto src_id = n.args[0];
    const auto& src = dag.nodes[src_id];
    const bool is_max = n.op == Code::row_max;
    const float init_val = is_max ? -std::numeric_limits<float>::infinity() : 0.0f;
    const int vl = ops.lanes();

    auto dst = c.new_gp_ptr();
    c.lea(dst, x::ptr(scratch, static_cast<int>(*n.scratch_off)));
    auto r_end = load_valid(src.row_axis, n.rows);
    auto c_end = load_valid(src.col_axis, src.cols);

    emit_row_loop(r_end, [&](x::Gp r) {
      auto acc_v = ops.fconst(init_val);
      auto j = c.new_gp64(), ve = c.new_gp64();
      c.xor_(j, j);
      c.mov(ve, c_end);
      c.and_(ve, -vl);
      auto vt = c.new_label(), vd = c.new_label();
      c.cmp(j, ve);
      c.jae(vd);
      c.bind(vt);
      auto x_v = eval(src_id, r, j, true);
      if (is_max) simd.v_max_f32(acc_v, acc_v, x_v);
      else simd.v_add_f32(acc_v, acc_v, x_v);
      c.add(j, vl);
      c.cmp(j, ve);
      c.jb(vt);
      c.bind(vd);

      auto acc_s = ops.v_hreduce(acc_v, is_max);
      auto tt = c.new_label(), td = c.new_label();
      c.cmp(j, c_end);
      c.jae(td);
      c.bind(tt);
      auto x_s = eval(src_id, r, j, false);
      if (is_max) simd.s_max_f32(acc_s, acc_s, x_s);
      else simd.s_add_f32(acc_s, acc_s, x_s);
      c.inc(j);
      c.cmp(j, c_end);
      c.jb(tt);
      c.bind(td);

      simd.v_storeu32_f32(x::dword_ptr(dst, r, 2), acc_s);
    });
  }

  void emit_transpose(std::size_t id) {
    const auto& n = dag.nodes[id];
    const auto src_id = n.args[0];
    const auto& src = dag.nodes[src_id];
    auto dst = c.new_gp_ptr();
    c.lea(dst, x::ptr(scratch, static_cast<int>(*n.scratch_off)));
    auto r_end = load_valid(n.row_axis, n.rows);
    auto c_end = load_valid(n.col_axis, n.cols);

    // Fast path: invoke 8x8 AVX2 / 4x4 SSE2 register transpose when source is materialized f32.
    const bool src_is_f32_buf =
        src.scratch_off.has_value() ||
        (src.kind == Node::Kind::input && src.spec.kind != SlotKind::direct_f16);
    if (src_is_f32_buf) {
      x::Gp src_ptr = c.new_gp_ptr();
      std::size_t src_stride = 0;
      if (src.scratch_off) {
        c.lea(src_ptr, x::ptr(scratch, static_cast<int>(*src.scratch_off)));
        src_stride = src.scratch_stride_floats;
      } else {
        src_ptr = load_slot_ptr(src.ptr_slot);
        src_stride = src.spec.row_stride_bytes / sizeof(float);
      }
      auto s_st = c.new_gp64(), d_st = c.new_gp64();
      c.mov(s_st, static_cast<std::int64_t>(src_stride));
      c.mov(d_st, static_cast<std::int64_t>(n.scratch_stride_floats));
      asmjit::InvokeNode* inv = nullptr;
      check(c.invoke(asmjit::Out(inv), std::uintptr_t(transpose_f32),
                     asmjit::FuncSignature::build<void, const float*, float*, std::size_t,
                                                  std::size_t, std::size_t, std::size_t>()));
      inv->set_arg(0, src_ptr);
      inv->set_arg(1, dst);
      inv->set_arg(2, c_end);
      inv->set_arg(3, r_end);
      inv->set_arg(4, s_st);
      inv->set_arg(5, d_st);
      return;
    }

    const auto stride_b = n.scratch_stride_floats * sizeof(float);
    emit_row_loop(r_end, [&](x::Gp r) {
      auto dr = c.new_gp_ptr(), off = c.new_gp64();
      c.imul(off, r, static_cast<int>(stride_b));
      c.lea(dr, x::ptr(dst, off));
      auto j = c.new_gp64();
      c.xor_(j, j);
      auto top = c.new_label(), done = c.new_label();
      c.cmp(j, c_end);
      c.jae(done);
      c.bind(top);
      ops.store_scalar(dr, j, eval(src_id, j, r, false), false);
      c.inc(j);
      c.cmp(j, c_end);
      c.jb(top);
      c.bind(done);
    });
  }

  void emit_dot_call(std::size_t id) {
    const auto& n = dag.nodes[id];
    auto resolve_buf = [&](std::size_t nid, bool& transposed, std::size_t& stride_f,
                           std::size_t& panel_f, int& r_ax, int& c_ax) -> x::Gp {
      transposed = false;
      if (dag.nodes[nid].kind == Node::Kind::expr && dag.nodes[nid].op == Code::transpose &&
          !dag.nodes[nid].scratch_off) {
        transposed = true;
        nid = dag.nodes[nid].args[0];
      }
      const auto& src = dag.nodes[nid];
      panel_f = 0;
      r_ax = -1;
      c_ax = -1;
      if (src.scratch_off) {
        stride_f = src.scratch_stride_floats;
        r_ax = src.row_axis;
        c_ax = src.col_axis;
        auto p = c.new_gp_ptr();
        c.lea(p, x::ptr(scratch, static_cast<int>(*src.scratch_off)));
        return p;
      }
      stride_f = src.spec.row_stride_bytes / sizeof(float);
      if (src.spec.kind == SlotKind::packed_b) panel_f = src.spec.panel_stride_bytes / sizeof(float);
      if (src.spec.kind == SlotKind::packed_a || src.spec.kind == SlotKind::packed_b) {
        r_ax = src.spec.row_axis;
        c_ax = src.spec.col_axis;
        if (src.spec.pre_transposed && transposed) {
          transposed = false;
          std::swap(r_ax, c_ax);
        }
      }
      return load_slot_ptr(src.ptr_slot);
    };

    auto desc = std::make_unique<DotTileDesc>();
    desc->m = n.rows;
    desc->n = n.cols;
    desc->k = dag.nodes[n.args[0]].cols;
    int ar = -1, ac = -1, br = -1, bc = -1;
    std::size_t a_panel = 0;
    auto a_ptr = resolve_buf(n.args[0], desc->a_transposed, desc->a_stride_floats, a_panel, ar, ac);
    auto b_ptr = resolve_buf(n.args[1], desc->b_transposed, desc->b_stride_floats,
                             desc->b_panel_stride_floats, br, bc);
    const auto& a_raw = dag.nodes[n.args[0]];
    const auto& a_node = (a_raw.kind == Node::Kind::expr && a_raw.op == Code::transpose &&
                          !a_raw.scratch_off)
                             ? dag.nodes[a_raw.args[0]]
                             : a_raw;
    desc->a_packed = !desc->a_transposed && !a_node.scratch_off &&
                     a_node.spec.kind == SlotKind::packed_a && (desc->m % DOT_MR == 0);
    desc->collapse_k = desc->a_packed && (desc->b_panel_stride_floats != 0);
    desc->m_axis = desc->a_transposed ? ac : ar;
    desc->k_axis = desc->a_transposed ? ar : ac;
    if (desc->k_axis < 0) desc->k_axis = desc->b_transposed ? bc : br;
    desc->n_axis = desc->b_transposed ? br : bc;

    x::Gp acc_ptr = c.new_gp_ptr();
    if (n.args.size() == 3) {
      const auto& acn = dag.nodes[n.args[2]];
      if (acn.scratch_off) {
        c.lea(acc_ptr, x::ptr(scratch, static_cast<int>(*acn.scratch_off)));
        desc->acc_stride_floats = acn.scratch_stride_floats;
      } else {
        acc_ptr = load_slot_ptr(acn.ptr_slot);
        desc->acc_stride_floats = acn.spec.row_stride_bytes / sizeof(float);
        if (acn.ptr_slot < dag.zero_init_state.size()) {
          desc->zero_on_first = dag.zero_init_state[acn.ptr_slot] != 0;
        }
      }
    } else {
      c.xor_(acc_ptr, acc_ptr);
    }

    x::Gp out_ptr = c.new_gp_ptr();
    if (n.direct_out_slot) {
      out_ptr = load_slot_ptr(*n.direct_out_slot);
      const auto o_idx = *n.direct_out_slot - dag.in_ptrs;
      desc->out_stride_floats = dag.out_specs[o_idx].row_stride_bytes / sizeof(float);
    } else {
      c.lea(out_ptr, x::ptr(scratch, static_cast<int>(*n.scratch_off)));
      desc->out_stride_floats = n.scratch_stride_floats;
    }

    auto desc_gp = c.new_gp_ptr(), pack_gp = c.new_gp_ptr(), fn_gp = c.new_gp_ptr();
    c.mov(desc_gp, std::uintptr_t(desc.get()));
    c.lea(pack_gp, x::ptr(scratch, static_cast<int>(dag.dot_pack_off)));
    c.mov(fn_gp, std::uintptr_t(dot_fn));
    dot_descs.push_back(std::move(desc));

    asmjit::InvokeNode* inv = nullptr;
    check(c.invoke(asmjit::Out(inv), std::uintptr_t(run_dot_tile),
                   asmjit::FuncSignature::build<void, const float*, const float*, const float*,
                                                float*, const DotTileDesc*, float*, const TileCtx*,
                                                DotFn>()));
    inv->set_arg(0, a_ptr);
    inv->set_arg(1, b_ptr);
    inv->set_arg(2, acc_ptr);
    inv->set_arg(3, out_ptr);
    inv->set_arg(4, desc_gp);
    inv->set_arg(5, pack_gp);
    inv->set_arg(6, ctx);
    inv->set_arg(7, fn_gp);
  }

 public:
  BlockEmitter(x::Compiler& cc, Simd& ujit, const BlockDAG& d,
               std::vector<std::unique_ptr<DotTileDesc>>& descs, DotFn dot)
      : c(cc), simd(ujit), ops(cc, ujit), dag(d), dot_descs(descs), dot_fn(dot) {}

  void build() {
    auto* fn = c.add_func(asmjit::FuncSignature::build<void, void* const*, const TileCtx*, float*>());
    if (simd.has_avx()) {
      fn->frame().set_avx_enabled();
      fn->frame().set_avx_auto_cleanup();
    }
    ptrs = c.new_gp_ptr();
    ctx = c.new_gp_ptr();
    scratch = c.new_gp_ptr();
    zero = c.new_gp64();
    fn->set_arg(0, ptrs);
    fn->set_arg(1, ctx);
    fn->set_arg(2, scratch);
    c.xor_(zero, zero);

    for (std::size_t i = 0; i < dag.nodes.size(); ++i) {
      const auto& n = dag.nodes[i];
      if (n.kind == Node::Kind::expr && n.op == Code::dot) {
        emit_dot_call(i);
        continue;
      }
      if (!n.scratch_off) continue;
      if (n.kind == Node::Kind::input) {
        emit_materialize_slice(i);
      } else if (n.op == Code::row_sum || n.op == Code::row_max) {
        emit_row_reduce(i);
      } else if (n.op == Code::transpose) {
        emit_transpose(i);
      } else {
        auto dst = c.new_gp_ptr();
        c.lea(dst, x::ptr(scratch, static_cast<int>(*n.scratch_off)));
        emit_2d_store(i, dst, n.scratch_stride_floats * sizeof(float), false,
                      n.row_axis, n.col_axis, true);
      }
    }

    for (std::size_t o = 0; o < dag.out_nodes.size(); ++o) {
      const auto id = dag.out_nodes[o];
      const std::size_t slot = dag.in_ptrs + o;
      if (dag.nodes[id].direct_out_slot == slot) continue;
      const auto& n = dag.nodes[id];
      const auto& sp = dag.out_specs[o];
      // Clamp to source valid axes as well so scratch outputs (e.g. prologue) never over-read tail tiles.
      const int r_ax = sp.row_axis >= 0 ? sp.row_axis : n.row_axis;
      const int c_ax = sp.col_axis >= 0 ? sp.col_axis : n.col_axis;
      auto dst = load_slot_ptr(slot);
      if (sp.kind == SlotKind::scratch && (r_ax >= 0 || c_ax >= 0)) {
        const auto stride_f = sp.row_stride_bytes / sizeof(float);
        const float pad = (n.kind == Node::Kind::input) ? n.spec.pad : 0.0f;
        auto do_fill = c.new_label(), skip_fill = c.new_label();
        c.cmp(load_valid(r_ax, n.rows), static_cast<std::int64_t>(n.rows));
        c.jb(do_fill);
        c.cmp(load_valid(c_ax, n.cols), static_cast<std::int64_t>(n.cols));
        c.jae(skip_fill);
        c.bind(do_fill);
        emit_fill_vecs(dst, (n.rows * stride_f) / ops.lanes(), pad);
        c.bind(skip_fill);
      }
      emit_2d_store(id, dst, sp.row_stride_bytes, sp.kind == SlotKind::direct_f16,
                    r_ax, c_ax, false);
    }
    c.end_func();
  }
};

}  // namespace

CompiledBlock compile_block(const pce::Program& ir, ProblemShape shape, const pce::Block& block,
                            std::span<const SlotSpec> incoming,
                            std::span<const SlotSpec> slice_specs,
                            std::span<const SlotSpec> outgoing,
                            std::span<const std::size_t> out_values,
                            std::span<const std::uint8_t> zero_init_state) {
  const auto dag = build_dag(ir, shape, block, incoming, slice_specs, outgoing, out_values,
                             zero_init_state);
  CompiledBlock out;
  out.scratch_bytes = dag.scratch_bytes;
  out.skip_zero_init = dag.skip_zero_init;
  bool all_packed_dot = !dag.out_nodes.empty();
  for (std::size_t o = 0; o < dag.out_nodes.size(); ++o) {
    if (!dag.skip_zero_init[o]) { all_packed_dot = false; break; }
  }
  if (all_packed_dot) {
    for (const auto& dn : dag.nodes) {
      if (dn.kind != Node::Kind::expr) continue;
      if (dn.op == Code::transpose && !dn.scratch_off) continue;
      if (dn.op != Code::dot) { all_packed_dot = false; break; }
      auto unwrap = [&](std::size_t id) -> const Node& {
        const auto& x = dag.nodes[id];
        return (x.kind == Node::Kind::expr && x.op == Code::transpose && !x.scratch_off)
                   ? dag.nodes[x.args[0]]
                   : x;
      };
      const auto& an = unwrap(dn.args[0]);
      const auto& bn = unwrap(dn.args[1]);
      if (an.spec.kind != SlotKind::packed_a || bn.spec.kind != SlotKind::packed_b ||
          (dn.rows % DOT_MR != 0)) {
        all_packed_dot = false;
        break;
      }
    }
  }
  out.dot_only_step = all_packed_dot;
  out.dot_kernel = compile_dot_microkernel();
  out.fn = std::make_shared<Native<TileFunc>>([&](auto& c, Simd& simd) {
    BlockEmitter(c, simd, dag, out.dot_descs, out.dot_kernel->entry).build();
  });
  return out;
}

}  // namespace tilefusion::host::detail::cpu
