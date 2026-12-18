#include "native.hpp"

namespace tilefusion::host::detail::cpu {
namespace {

using std::size_t;

struct SliceBind {
  size_t tensor = 0;
  pce::Offsets offsets{};
  pce::View view{};
  float pad = 0.0f;
  size_t rows = 1, cols = 1;
  size_t scratch_off = 0;
  size_t scratch_stride = 0;
  int pack_idx = -1;
  bool needs_view_mat = false;
};

struct StoreBind {
  size_t tensor = 0;
  pce::Offsets offsets{};
  bool batched = false;
  size_t rows = 1, cols = 1;
};

struct BlockPlan {
  CompiledBlock compiled;
  std::vector<SliceBind> slices;
  std::vector<StoreBind> stores;
  size_t n_incoming = 0;
};

struct KernelPlan {
  pce::Program ir;
  ProblemShape pshape{};
  bool half = false;
  size_t vl = 8, nr = 16;
  size_t elem_bytes = 4;
  size_t batch_axis = 0;
  bool has_batch_grid = false;
  size_t group_m = 1;
  std::vector<pce::Shape> tensor_shapes;
  std::vector<size_t> grid_counts;
  size_t total_tasks = 1;

  PackPlan packs;
  std::shared_ptr<Native<PackHalfFn>> pack_half;

  // Thread-local scratch layout (in floats, 64B aligned).
  std::vector<size_t> pro_offs, pro_strides;
  std::vector<size_t> state_a_offs, state_b_offs, state_strides;
  std::vector<std::uint8_t> state_in_place;
  size_t view_scratch_off = 0;
  size_t temp_scratch_off = 0;
  size_t total_scratch_floats = 0;

  BlockPlan prologue, step, body;
  bool has_prologue = false, has_reduce = false, has_body = false;
  size_t reduce_k_axis = 0;
};

void build_block_plan(KernelPlan& plan, const pce::Block& blk, BlockPlan& bp,
                      std::span<const SlotSpec> incoming,
                      std::span<const SlotSpec> outgoing,
                      std::span<const size_t> out_values,
                      std::span<const std::uint8_t> zero_init_state,
                      bool allow_packs) {
  bp.n_incoming = incoming.size();
  std::vector<SlotSpec> slice_specs;
  size_t view_off = plan.view_scratch_off;

  for (const auto& b : blk.bindings) {
    const auto* s = std::get_if<pce::Slice>(&b);
    if (!s) continue;
    SliceBind sb;
    sb.tensor = s->tensor;
    sb.offsets = s->offsets;
    sb.view = s->view;
    sb.pad = s->pad;
    sb.rows = s->type.shape[0];
    sb.cols = s->type.shape[1];

    SlotSpec sp;
    sp.rows = sb.rows;
    sp.cols = sb.cols;
    sp.pad = sb.pad;
    sp.row_axis = s->offsets[0] ? static_cast<int>(*s->offsets[0]) : -1;
    sp.col_axis = s->offsets[1] ? static_cast<int>(*s->offsets[1]) : -1;

    if (allow_packs) {
      for (size_t pi = 0; pi < plan.packs.specs.size(); ++pi) {
        const auto& pk = plan.packs.specs[pi];
        if (pk.tensor != s->tensor) continue;
        const bool match_b = pk.is_b && (pk.transposed
            ? (s->offsets[1] && *s->offsets[1] == plan.reduce_k_axis && (s->type.shape[0] % plan.nr == 0))
            : (s->offsets[0] && *s->offsets[0] == plan.reduce_k_axis && (s->type.shape[1] % plan.nr == 0)));
        const bool match_a = !pk.is_b && (pk.transposed
            ? (s->offsets[0] && *s->offsets[0] == plan.reduce_k_axis)
            : (s->offsets[1] && *s->offsets[1] == plan.reduce_k_axis));
        if (!match_a && !match_b) continue;
        sb.pack_idx = static_cast<int>(pi);
        sp.kind = pk.is_b ? SlotKind::packed_b : SlotKind::packed_a;
        sp.pre_transposed = pk.transposed;
        sp.row_stride_bytes = (pk.is_b ? plan.nr : pk.cols) * sizeof(float);
        sp.panel_stride_bytes = pk.is_b ? pk.rows * plan.nr * sizeof(float) : 0;
        break;
      }
    }

    if (sb.pack_idx < 0) {
      const bool complex_view = !pce::is_simple_plane(s->view);
      if (complex_view) {
        sb.needs_view_mat = true;
        sb.scratch_stride = align_up(sb.cols, plan.vl);
        sb.scratch_off = view_off;
        view_off += align_up(sb.rows * sb.scratch_stride, 16);
        sp.kind = SlotKind::scratch;
        sp.row_stride_bytes = sb.scratch_stride * sizeof(float);
        sp.row_axis = -1;
        sp.col_axis = -1;
      } else {
        sp.kind = plan.half ? SlotKind::direct_f16 : SlotKind::direct_f32;
        sp.row_stride_bytes = plan.tensor_shapes[s->tensor][1] * plan.elem_bytes;
      }
    }
    bp.slices.push_back(sb);
    slice_specs.push_back(sp);
  }
  plan.temp_scratch_off = std::max(plan.temp_scratch_off, view_off);
  bp.compiled = compile_block(plan.ir, plan.pshape, blk, incoming, slice_specs, outgoing,
                              out_values, zero_init_state);
}

void bind_slices(const KernelPlan& plan, const BlockPlan& bp, Args args,
                 const float* pack_mem, const TileCtx& ctx, float* scratch_base,
                 void** ptrs, size_t pack_m0 = 0, size_t pack_n0 = 0) {
  const size_t bi = plan.has_batch_grid ? ctx.coord[plan.batch_axis] : 0;
  const size_t k_coord = plan.has_reduce ? ctx.coord[plan.reduce_k_axis] : 0;
  for (size_t i = 0; i < bp.slices.size(); ++i) {
    const auto& sb = bp.slices[i];
    void*& dst_ptr = ptrs[bp.n_incoming + i];
    const size_t r0 = sb.offsets[0] ? ctx.coord[*sb.offsets[0]] : 0;
    const size_t c0 = sb.offsets[1] ? ctx.coord[*sb.offsets[1]] : 0;
    if (sb.pack_idx >= 0) {
      const auto& pk = plan.packs.specs[sb.pack_idx];
      const float* base = pack_mem + pk.buf_offset_floats +
                          (!plan.packs.tiled && pk.batched ? bi * pk.plane_floats : 0);
      if (pk.is_b) {
        const size_t k0 = pk.transposed ? c0 : r0;
        const size_t n0 = pk.transposed ? r0 : c0;
        dst_ptr = const_cast<float*>(base + ((n0 - pack_n0) / plan.nr) * pk.rows * plan.nr +
                                     k0 * plan.nr);
      } else {
        const size_t m0 = pk.transposed ? c0 : r0;
        const size_t k0 = pk.transposed ? r0 : c0;
        dst_ptr = const_cast<float*>(base + (m0 - pack_m0) * pk.cols + k0);
      }
    } else if (sb.needs_view_mat) {
      float* buf = scratch_base + sb.scratch_off;
      const auto [tr, tc] = plan.tensor_shapes[sb.tensor];
      const size_t vr = r0 < tr ? std::min(sb.rows, tr - r0) : 0;
      const size_t vc = c0 < tc ? std::min(sb.cols, tc - c0) : 0;
      materialize_view(args[sb.tensor], plan.half, sb.view, tr, tc, bi, r0, c0, k_coord,
                       vr, vc, sb.scratch_stride, sb.pad, buf);
      if (vr < sb.rows) {
        std::fill(buf + vr * sb.scratch_stride, buf + sb.rows * sb.scratch_stride, sb.pad);
      }
      dst_ptr = buf;
    } else {
      const auto [tr, tc] = plan.tensor_shapes[sb.tensor];
      const auto* sv = std::get_if<pce::StridedView>(&sb.view);
      const size_t b_off = sv && sv->has_batch()
                               ? static_cast<size_t>(pce::eval_batch_offset(
                                     *sv, static_cast<std::int64_t>(bi),
                                     static_cast<std::int64_t>(tr * tc)))
                               : 0;
      const size_t elem_off = b_off + r0 * tc + c0;
      dst_ptr = static_cast<std::byte*>(args[sb.tensor]) + elem_off * plan.elem_bytes;
    }
  }
}

void exec_tile(const KernelPlan& plan, Args args, const float* pack_mem,
               TileCtx& ctx, float* mem, float* tmp, size_t pack_m0, size_t pack_n0) {
  std::array<void*, 48> ptrs{};
  const size_t n_pro = plan.pro_offs.size();
  const size_t n_state = plan.state_a_offs.size();

  if (plan.has_prologue) {
    bind_slices(plan, plan.prologue, args, pack_mem, ctx, mem, ptrs.data(), pack_m0, pack_n0);
    const size_t out_base = plan.prologue.slices.size();
    for (size_t i = 0; i < n_pro; ++i) ptrs[out_base + i] = mem + plan.pro_offs[i];
    plan.prologue.compiled.fn->entry(ptrs.data(), &ctx, tmp);
  }

  bool flip = false;
  if (plan.has_reduce) {
    const auto& ir = plan.ir;
    const auto& r = *ir.reduce;
    for (size_t i = 0; i < n_state; ++i) {
      if (plan.state_in_place[i]) continue;
      const auto sh = r.inits[i].tile.shape;
      std::fill_n(mem + plan.state_a_offs[i], sh[0] * plan.state_strides[i], r.inits[i].value);
    }
    const size_t lo = r.lower ? ctx.coord[r.lower->coord] + r.lower->step_offset : 0;
    size_t end = tile_dim_extent(ir, plan.pshape, r.axis.dim);
    if (r.upper) end = std::min<size_t>(end, ctx.coord[r.upper->coord] + r.upper->step_offset);

    if (lo >= end) {
      for (size_t i = 0; i < n_state; ++i) {
        if (!plan.state_in_place[i]) continue;
        const auto sh = r.inits[i].tile.shape;
        std::fill_n(mem + plan.state_a_offs[i], sh[0] * plan.state_strides[i], 0.0f);
      }
    }

    const size_t l1 = topology().l1_data ? topology().l1_data : (32u << 10);
    const size_t k_l1 = std::max<size_t>(plan.nr, l1 / (plan.nr * sizeof(float)));
    const size_t k_step =
        plan.step.compiled.dot_only_step ? std::max(r.axis.step, k_l1) : r.axis.step;
    const size_t out_base = plan.step.n_incoming + plan.step.slices.size();
    for (size_t k = lo; k < end; k += k_step) {
      ctx.coord[plan.reduce_k_axis] = static_cast<std::uint32_t>(k);
      ctx.valid[plan.reduce_k_axis] = static_cast<std::uint32_t>(std::min(k_step, end - k));
      ctx.flags = (k == lo) ? 1u : 0u;

      for (size_t i = 0; i < n_pro; ++i) ptrs[i] = mem + plan.pro_offs[i];
      const auto& cur_off = flip ? plan.state_b_offs : plan.state_a_offs;
      const auto& nxt_off = flip ? plan.state_a_offs : plan.state_b_offs;
      for (size_t i = 0; i < n_state; ++i) {
        ptrs[n_pro + i] = mem + cur_off[i];
        ptrs[out_base + i] = mem + nxt_off[i];
      }
      bind_slices(plan, plan.step, args, pack_mem, ctx, mem, ptrs.data(), pack_m0, pack_n0);
      plan.step.compiled.fn->entry(ptrs.data(), &ctx, tmp);
      flip = !flip;
    }
  }

  if (plan.has_body) {
    ctx.flags = 0;
    for (size_t i = 0; i < n_pro; ++i) ptrs[i] = mem + plan.pro_offs[i];
    const auto& fin_off = flip ? plan.state_b_offs : plan.state_a_offs;
    for (size_t i = 0; i < n_state; ++i) ptrs[n_pro + i] = mem + fin_off[i];
    bind_slices(plan, plan.body, args, pack_mem, ctx, mem, ptrs.data(), pack_m0, pack_n0);
    const size_t out_base = plan.body.n_incoming + plan.body.slices.size();
    const size_t bi = plan.has_batch_grid ? ctx.coord[plan.batch_axis] : 0;
    for (size_t n = 0; n < plan.body.stores.size(); ++n) {
      const auto& st = plan.body.stores[n];
      const auto [tr, tc] = plan.tensor_shapes[st.tensor];
      const size_t r0 = st.offsets[0] ? ctx.coord[*st.offsets[0]] : 0;
      const size_t c0 = st.offsets[1] ? ctx.coord[*st.offsets[1]] : 0;
      const size_t b_off = st.batched ? bi * tr * tc : 0;
      ptrs[out_base + n] =
          static_cast<std::byte*>(args[st.tensor]) + (b_off + r0 * tc + c0) * plan.elem_bytes;
    }
    plan.body.compiled.fn->entry(ptrs.data(), &ctx, tmp);
  }
}

}  // namespace

Kernel compile_pce_kernel(const ScheduledKernel& scheduled, DType storage,
                          std::shared_ptr<ThreadPool> pool) {
  auto plan = std::make_shared<KernelPlan>();
  plan->ir = scheduled.kernel.program();
  plan->pshape = scheduled.shape;
  plan->half = (storage == DType::f16);
  plan->vl = static_cast<size_t>(simd_lanes());
  plan->nr = static_cast<size_t>(dot_nr());
  plan->elem_bytes = plan->half ? 2 : 4;
  plan->group_m = std::max<size_t>(1, scheduled.schedule.l2_swizzle_group_m);
  if (plan->half && target_features().x86().has_f16c()) plan->pack_half = compile_pack_half();

  const auto& ir = plan->ir;
  plan->tensor_shapes.resize(ir.tensors.size());
  for (size_t i = 0; i < ir.tensors.size(); ++i) {
    plan->tensor_shapes[i] = {tile_dim_extent(ir, plan->pshape, ir.tensors[i].shape[0]),
                              tile_dim_extent(ir, plan->pshape, ir.tensors[i].shape[1])};
  }
  plan->grid_counts.resize(ir.grid.size());
  for (size_t d = 0; d < ir.grid.size(); ++d) {
    if (ir.grid[d].dim == "B") {
      plan->has_batch_grid = true;
      plan->batch_axis = d;
    }
    const size_t ext = tile_dim_extent(ir, plan->pshape, ir.grid[d].dim);
    plan->grid_counts[d] = ext / ir.grid[d].step + (ext % ir.grid[d].step != 0);
    plan->total_tasks *= plan->grid_counts[d];
  }
  plan->has_prologue = !ir.prologue.bindings.empty();
  plan->has_reduce = ir.reduce.has_value();
  plan->reduce_k_axis = ir.grid.size();
  plan->has_body = !ir.stores.empty();

  plan->packs = analyze_packs(ir, plan->pshape, plan->tensor_shapes, plan->grid_counts,
                              plan->has_batch_grid, plan->nr);

  size_t off = 0;
  std::vector<SlotSpec> pro_specs;
  std::vector<size_t> pro_vals;
  if (plan->has_prologue) {
    size_t slot = 0;
    for (const auto& b : ir.prologue.bindings) {
      auto add_pro = [&](pce::Shape sh) {
        const size_t st = align_up(sh[1], plan->vl);
        plan->pro_offs.push_back(off);
        plan->pro_strides.push_back(st);
        off += align_up(sh[0] * st, 16);
        pro_specs.push_back({SlotKind::scratch, sh[0], sh[1], st * sizeof(float), 0, -1, -1, 0.f});
        pro_vals.push_back(slot++);
      };
      if (const auto* s = std::get_if<pce::Slice>(&b)) add_pro(s->type.shape);
      else if (const auto* c = std::get_if<pce::Coord>(&b)) add_pro(c->type.shape);
      else {
        const auto& fn = ir.payloads[std::get<pce::Call>(b).payload];
        for (const auto& rt : fn.result_types) add_pro(rt.shape);
      }
    }
  }

  std::vector<SlotSpec> state_specs;
  std::vector<std::uint8_t> zero_init_flags(pro_specs.size(), false);
  if (plan->has_reduce) {
    for (const auto& init : ir.reduce->inits) {
      const auto sh = init.tile.shape;
      const size_t st = align_up(sh[1], plan->vl);
      const size_t sz = align_up(sh[0] * st, 16);
      plan->state_a_offs.push_back(off);
      off += sz;
      plan->state_b_offs.push_back(off);
      off += sz;
      plan->state_strides.push_back(st);
      state_specs.push_back({SlotKind::scratch, sh[0], sh[1], st * sizeof(float), 0, -1, -1, 0.f});
      zero_init_flags.push_back(init.value == 0.0f);
    }
  }
  plan->view_scratch_off = off;
  plan->temp_scratch_off = off;

  if (plan->has_prologue) {
    build_block_plan(*plan, ir.prologue, plan->prologue, {}, pro_specs, pro_vals, {}, false);
  }
  std::vector<SlotSpec> step_in = pro_specs;
  step_in.insert(step_in.end(), state_specs.begin(), state_specs.end());
  if (plan->has_reduce) {
    build_block_plan(*plan, ir.reduce->step, plan->step, step_in, state_specs,
                     ir.reduce->step.results, zero_init_flags, true);
    plan->state_in_place = plan->step.compiled.skip_zero_init;
    for (size_t i = 0; i < plan->state_in_place.size(); ++i) {
      if (plan->state_in_place[i]) plan->state_b_offs[i] = plan->state_a_offs[i];
    }
  }
  if (plan->has_body) {
    const size_t out0 = ir.tensors.size() - ir.stores.size();
    std::vector<SlotSpec> store_specs;
    std::vector<size_t> store_vals;
    for (size_t n = 0; n < ir.stores.size(); ++n) {
      const auto& st = ir.stores[n];
      const size_t tid = out0 + n;
      const auto [tr, tc] = plan->tensor_shapes[tid];
      const size_t r_step = st.offsets[0] ? ir.grid[*st.offsets[0]].step : tr;
      const size_t c_step = st.offsets[1] ? ir.grid[*st.offsets[1]].step : tc;
      plan->body.stores.push_back({tid, st.offsets, st.batched, r_step, c_step});
      store_specs.push_back({plan->half ? SlotKind::direct_f16 : SlotKind::direct_f32,
                             r_step, c_step, tc * plan->elem_bytes, 0,
                             st.offsets[0] ? static_cast<int>(*st.offsets[0]) : -1,
                             st.offsets[1] ? static_cast<int>(*st.offsets[1]) : -1, 0.0f});
      store_vals.push_back(st.value);
    }
    build_block_plan(*plan, ir.body, plan->body, step_in, store_specs, store_vals, {}, false);
  }

  size_t max_temp = 0;
  if (plan->has_prologue) max_temp = std::max(max_temp, plan->prologue.compiled.scratch_bytes);
  if (plan->has_reduce) max_temp = std::max(max_temp, plan->step.compiled.scratch_bytes);
  if (plan->has_body) max_temp = std::max(max_temp, plan->body.compiled.scratch_bytes);
  plan->total_scratch_floats = plan->temp_scratch_off + align_up(max_temp / sizeof(float), 16);

  return [plan = std::move(plan), pool = std::move(pool)](Args args, void*) {
    if (!plan->total_tasks) return;
    thread_local std::vector<float> pack_buf;
    if (plan->packs.total_floats > 0 && pack_buf.size() < plan->packs.total_floats) {
      pack_buf.resize(plan->packs.total_floats);
    }
    const auto& ir = plan->ir;
    const size_t n_grid = ir.grid.size();
    const size_t spatial_0 = plan->has_batch_grid ? 1 : 0;
    const bool is_2d = (n_grid - spatial_0 == 2);
    const size_t gm_cnt = is_2d ? plan->grid_counts[spatial_0] : 0;
    const size_t gn_cnt = is_2d ? plan->grid_counts[spatial_0 + 1] : 0;
    const auto pack_half = plan->pack_half ? plan->pack_half->entry : nullptr;

    // Guided range dispatch over a 2D box in N-major (ni, mi) order so consecutive tiles
    // reuse hot packed B panels while tapering to single tiles at the tail for P/E balance.
    auto dispatch_2d_box = [&](size_t b0, size_t b1, size_t mt0, size_t mt1, size_t nt0, size_t nt1,
                               size_t pack_m0, size_t pack_n0, const float* pack_mem) {
      const size_t bm = ir.grid[spatial_0].step, bn = ir.grid[spatial_0 + 1].step;
      const size_t m_ext = tile_dim_extent(ir, plan->pshape, ir.grid[spatial_0].dim);
      const size_t n_ext = tile_dim_extent(ir, plan->pshape, ir.grid[spatial_0 + 1].dim);
      const size_t box_m = mt1 - mt0, box_n = nt1 - nt0, plane = box_m * box_n;
      const size_t total = (b1 - b0) * plane;
      const size_t cap = std::max<size_t>(1, (4 * DOT_MR + bm - 1) / bm);
      pool->run_range(total, [&](size_t begin, size_t end) {
        thread_local std::vector<float> tl_scratch;
        if (tl_scratch.size() < plan->total_scratch_floats)
          tl_scratch.resize(plan->total_scratch_floats);
        float* const mem = tl_scratch.data();
        float* const tmp = mem + plan->temp_scratch_off;
        for (size_t id = begin; id < end; ++id) {
          const size_t bi = b0 + id / plane;
          const size_t rem = id % plane;
          const size_t mi = mt0 + (rem % box_m);
          const size_t ni = nt0 + (rem / box_m);
          TileCtx ctx{};
          if (plan->has_batch_grid) {
            ctx.coord[0] = static_cast<std::uint32_t>(bi);
            ctx.valid[0] = 1;
          }
          const size_t m0 = mi * bm, n0 = ni * bn;
          ctx.coord[spatial_0] = static_cast<std::uint32_t>(m0);
          ctx.valid[spatial_0] = static_cast<std::uint32_t>(std::min(bm, m_ext - m0));
          ctx.coord[spatial_0 + 1] = static_cast<std::uint32_t>(n0);
          ctx.valid[spatial_0 + 1] = static_cast<std::uint32_t>(std::min(bn, n_ext - n0));
          exec_tile(*plan, args, pack_mem, ctx, mem, tmp, pack_m0, pack_n0);
        }
      }, cap);
    };

    if (plan->packs.tiled) {
      const size_t batches = plan->has_batch_grid ? plan->grid_counts[0] : 1;
      const size_t bm = ir.grid[spatial_0].step, bn = ir.grid[spatial_0 + 1].step;
      const size_t m_ext = tile_dim_extent(ir, plan->pshape, ir.grid[spatial_0].dim);
      const size_t n_ext = tile_dim_extent(ir, plan->pshape, ir.grid[spatial_0 + 1].dim);
      for (size_t bi = 0; bi < batches; ++bi) {
        for (size_t nt0 = 0; nt0 < gn_cnt; nt0 += plan->packs.n_band_tiles) {
          const size_t nt1 = std::min(gn_cnt, nt0 + plan->packs.n_band_tiles);
          const size_t n_col0 = nt0 * bn, n_col1 = std::min(n_ext, nt1 * bn);
          run_pack_band(plan->packs, args, plan->half, plan->nr, pack_half, pack_buf.data(),
                        *pool, bi, true, n_col0 / plan->nr, (n_col1 + plan->nr - 1) / plan->nr);
          for (size_t mt0 = 0; mt0 < gm_cnt; mt0 += plan->packs.m_band_tiles) {
            const size_t mt1 = std::min(gm_cnt, mt0 + plan->packs.m_band_tiles);
            const size_t m_row0 = mt0 * bm, m_row1 = std::min(m_ext, mt1 * bm);
            run_pack_band(plan->packs, args, plan->half, plan->nr, pack_half, pack_buf.data(),
                          *pool, bi, false, m_row0 / DOT_MR, (m_row1 + DOT_MR - 1) / DOT_MR);
            dispatch_2d_box(bi, bi + 1, mt0, mt1, nt0, nt1, m_row0, n_col0, pack_buf.data());
          }
        }
      }
      return;
    }

    if (plan->packs.total_floats > 0) {
      run_pack_shared(plan->packs, args, plan->half, plan->nr, pack_half, pack_buf.data(), *pool);
    }
    const float* pack_mem = plan->packs.total_floats ? pack_buf.data() : nullptr;

    if (is_2d && std::ranges::any_of(plan->packs.specs, &PackSpec::is_b)) {
      const size_t batches = plan->has_batch_grid ? plan->grid_counts[0] : 1;
      dispatch_2d_box(0, batches, 0, gm_cnt, 0, gn_cnt, 0, 0, pack_mem);
      return;
    }

    const bool swizzle_2d = is_2d && plan->group_m > 1;
    pool->run_range(plan->total_tasks, [&](size_t begin, size_t end) {
      thread_local std::vector<float> tl_scratch;
      if (tl_scratch.size() < plan->total_scratch_floats)
        tl_scratch.resize(plan->total_scratch_floats);
      float* const mem = tl_scratch.data();
      float* const tmp = mem + plan->temp_scratch_off;
      for (size_t task = begin; task < end; ++task) {
        TileCtx ctx{};
        if (swizzle_2d) {
          const size_t plane = gm_cnt * gn_cnt, rem = task % plane;
          if (plan->has_batch_grid) {
            ctx.coord[0] = static_cast<std::uint32_t>(task / plane);
            ctx.valid[0] = 1;
          }
          const size_t group_tiles = plan->group_m * gn_cnt;
          const size_t gid = rem / group_tiles, first_m = gid * plan->group_m;
          const size_t g_rows = std::min(plan->group_m, gm_cnt - first_m);
          const size_t in_g = rem % group_tiles;
          const size_t mi = first_m + (in_g % g_rows), ni = in_g / g_rows;
          const size_t bm = ir.grid[spatial_0].step, bn = ir.grid[spatial_0 + 1].step;
          const size_t m_ext = tile_dim_extent(ir, plan->pshape, ir.grid[spatial_0].dim);
          const size_t n_ext = tile_dim_extent(ir, plan->pshape, ir.grid[spatial_0 + 1].dim);
          const size_t m0 = mi * bm, n0 = ni * bn;
          ctx.coord[spatial_0] = static_cast<std::uint32_t>(m0);
          ctx.valid[spatial_0] = static_cast<std::uint32_t>(std::min(bm, m_ext - m0));
          ctx.coord[spatial_0 + 1] = static_cast<std::uint32_t>(n0);
          ctx.valid[spatial_0 + 1] = static_cast<std::uint32_t>(std::min(bn, n_ext - n0));
        } else {
          size_t rem = task;
          for (size_t d = n_grid; d-- > 0;) {
            const size_t idx = rem % plan->grid_counts[d];
            rem /= plan->grid_counts[d];
            const size_t c0 = idx * ir.grid[d].step;
            const size_t ext = tile_dim_extent(ir, plan->pshape, ir.grid[d].dim);
            ctx.coord[d] = static_cast<std::uint32_t>(c0);
            ctx.valid[d] = static_cast<std::uint32_t>(std::min(ir.grid[d].step, ext - c0));
          }
        }
        exec_tile(*plan, args, pack_mem, ctx, mem, tmp, 0, 0);
      }
    });
  };
}

}  // namespace tilefusion::host::detail::cpu
