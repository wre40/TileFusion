#include "native.hpp"

namespace tilefusion::host::detail::cpu {
namespace {

using std::size_t;

void copy_pack_row(bool half, PackHalfFn pack_half, const void* src, size_t count, float* dst) {
  if (half) {
    if (pack_half) {
      pack_half(src, count, dst);
    } else {
      const auto* h = static_cast<const _Float16*>(src);
      for (size_t i = 0; i < count; ++i) dst[i] = static_cast<float>(h[i]);
    }
  } else {
    std::copy_n(static_cast<const float*>(src), count, dst);
  }
}

void pack_one_block(const PackSpec& p, bool half, size_t nr, PackHalfFn pack_half,
                    const std::byte* raw, float* base, size_t global_blk, size_t local_blk) {
  const size_t elem_b = half ? 2 : 4;
  thread_local std::vector<float> tmp;

  if (p.is_b) {
    const size_t col0 = global_blk * nr;
    const size_t nc = std::min(p.cols - col0, nr);
    float* panel = base + local_blk * p.rows * nr;
    if (p.transposed) {
      // Raw [N, K] -> panel [K, nr] (source rows [col0..col0+nc), cols [0..K)).
      const size_t k_dim = p.rows;
      if (!half && !pce::has_view(p.view)) {
        transpose_f32(reinterpret_cast<const float*>(raw) + col0 * p.src_cols,
                      panel, nc, k_dim, p.src_cols, nr);
      } else {
        if (tmp.size() < nc * k_dim) tmp.resize(nc * k_dim);
        if (pce::has_view(p.view)) {
          materialize_view(raw, half, p.view, p.src_rows, p.src_cols, 0, col0, 0, 0, nc, k_dim,
                           k_dim, p.pad, tmp.data());
        } else {
          copy_pack_row(half, pack_half, raw + col0 * p.src_cols * elem_b, nc * k_dim, tmp.data());
        }
        transpose_f32(tmp.data(), panel, nc, k_dim, k_dim, nr);
      }
      if (nc < nr) {
        for (size_t k = 0; k < k_dim; ++k) std::fill(panel + k * nr + nc, panel + k * nr + nr, 0.0f);
      }
    } else if (pce::has_view(p.view)) {
      materialize_view(raw, half, p.view, p.src_rows, p.src_cols, 0, 0, col0, 0, p.rows, nc, nr,
                       p.pad, panel);
    } else {
      for (size_t k = 0; k < p.rows; ++k) {
        float* dst = panel + k * nr;
        copy_pack_row(half, pack_half, raw + (k * p.src_cols + col0) * elem_b, nc, dst);
        std::fill(dst + nc, dst + nr, 0.0f);
      }
    }
    return;
  }

  const size_t row0 = global_blk * DOT_MR;
  const size_t mr = std::min(p.rows - row0, size_t{DOT_MR});
  float* panel = base + local_blk * DOT_MR * p.cols;
  if (p.transposed) {
    // Raw [K, M] -> panel [DOT_MR, K] (source rows [0..K), cols [row0..row0+mr)).
    const size_t k_dim = p.cols;
    if (!half && !pce::has_view(p.view)) {
      transpose_f32(reinterpret_cast<const float*>(raw) + row0,
                    panel, k_dim, mr, p.src_cols, k_dim);
    } else {
      if (tmp.size() < k_dim * mr) tmp.resize(k_dim * mr);
      if (pce::has_view(p.view)) {
        materialize_view(raw, half, p.view, p.src_rows, p.src_cols, 0, 0, row0, 0, k_dim, mr, mr,
                         p.pad, tmp.data());
      } else {
        for (size_t k = 0; k < k_dim; ++k) {
          copy_pack_row(half, pack_half, raw + (k * p.src_cols + row0) * elem_b, mr,
                        tmp.data() + k * mr);
        }
      }
      transpose_f32(tmp.data(), panel, k_dim, mr, mr, k_dim);
    }
  } else if (pce::has_view(p.view)) {
    materialize_view(raw, half, p.view, p.src_rows, p.src_cols, 0, row0, 0, 0, mr, p.cols, p.cols,
                     p.pad, panel);
  } else {
    copy_pack_row(half, pack_half, raw + row0 * p.src_cols * elem_b, mr * p.cols, panel);
  }
  std::fill(panel + mr * p.cols, panel + DOT_MR * p.cols, 0.0f);
}

}  // namespace

PackPlan analyze_packs(const pce::Program& ir, ProblemShape pshape,
                       std::span<const pce::Shape> tensor_shapes,
                       std::span<const size_t> grid_counts,
                       bool has_batch_grid, size_t nr) {
  PackPlan out;
  if (!ir.reduce) return out;
  const size_t spatial_0 = has_batch_grid ? 1 : 0;
  const size_t spatial_grid = ir.grid.size() - spatial_0;
  if (spatial_grid < 2) return out;

  const auto& step = ir.reduce->step;
  const size_t n_pro = ir.prologue.bindings.size();
  const size_t n_state = ir.reduce->inits.size();

  std::vector<int> slot_to_slice(n_pro + n_state, -1);
  std::vector<const pce::Slice*> step_slices;
  for (const auto& b : step.bindings) {
    if (const auto* s = std::get_if<pce::Slice>(&b)) {
      slot_to_slice.push_back(static_cast<int>(step_slices.size()));
      step_slices.push_back(s);
    } else if (std::holds_alternative<pce::Coord>(b)) {
      slot_to_slice.push_back(-1);
    } else {
      const auto& fn = ir.payloads[std::get<pce::Call>(b).payload];
      for (size_t i = 0; i < fn.results.size(); ++i) slot_to_slice.push_back(-1);
    }
  }

  // Track every slice's dot role; disqualify slices also read by non-dot ops or conflicting roles.
  struct RoleInfo {
    int role = 0;  // 0: none, 1: A, 2: B, -1: conflict/disqualified
    bool transposed = false;
  };
  std::vector<RoleInfo> roles(step_slices.size());
  auto record = [&](int si, int role, bool trans) {
    if (si < 0) return;
    auto& r = roles[si];
    if (r.role == 0) { r = {role, trans}; }
    else if (r.role != role || r.transposed != trans) { r.role = -1; }
  };

  for (const auto& b : step.bindings) {
    const auto* call = std::get_if<pce::Call>(&b);
    if (!call) continue;
    const auto& fn = ir.payloads[call->payload];
    struct Ref { int si = -1; bool trans = false; };
    std::vector<Ref> refs;
    refs.reserve(call->args.size() + fn.ops.size());
    for (auto arg : call->args) refs.push_back({slot_to_slice[arg], false});
    for (const auto& op : fn.ops) {
      if (op.op == pce::Op::transpose) {
        const auto src = refs[op.args[0]];
        refs.push_back({src.si, !src.trans});
      } else if (op.op == pce::Op::dot) {
        record(refs[op.args[0]].si, 1, refs[op.args[0]].trans);
        record(refs[op.args[1]].si, 2, refs[op.args[1]].trans);
        if (op.args.size() > 2) record(refs[op.args[2]].si, -1, false);
        refs.push_back({-1, false});
      } else {
        for (auto a : op.args) record(refs[a].si, -1, false);
        refs.push_back({-1, false});
      }
    }
  }

  std::vector<PackSpec> cands;
  size_t full_total = 0;
  for (size_t si = 0; si < step_slices.size(); ++si) {
    if (roles[si].role <= 0) continue;
    const auto* s = step_slices[si];
    if (pce::view_binds_reduce_k(s->view)) continue;
    if (pce::is_batched_view(s->view) && !pce::is_simple_plane(s->view)) continue;
    const bool is_b = (roles[si].role == 2);
    const bool trans = roles[si].transposed;
    auto dup = std::ranges::find_if(cands, [&](const PackSpec& p) {
      return p.tensor == s->tensor && p.is_b == is_b && p.transposed == trans;
    });
    if (dup != cands.end()) continue;

    const auto [sr, sc] = tensor_shapes[s->tensor];
    const size_t tr = trans ? sc : sr;
    const size_t tc = trans ? sr : sc;
    const bool batched = pce::is_batched_view(s->view);
    const size_t batches = batched ? std::max<size_t>(1, pshape.batch) : 1;
    const size_t blocks = is_b ? (tc + nr - 1) / nr : (tr + DOT_MR - 1) / DOT_MR;
    const size_t plane = is_b ? blocks * tr * nr : blocks * DOT_MR * tc;

    PackSpec ps;
    ps.tensor = s->tensor;
    ps.is_b = is_b;
    ps.transposed = trans;
    ps.batched = batched;
    if (batched) ps.batch_view = std::get<pce::StridedView>(s->view);
    else ps.view = s->view;
    ps.pad = s->pad;
    ps.src_rows = sr;
    ps.src_cols = sc;
    ps.rows = tr;
    ps.cols = tc;
    ps.batches = batches;
    ps.blocks = blocks;
    ps.plane_floats = plane;
    cands.push_back(ps);
    full_total += align_up(batches * plane, 16);
  }
  if (cands.empty()) return out;

  const size_t l3_bytes = topology().l3 ? topology().l3 : (16u << 20);
  const size_t budget_floats = std::max<size_t>(l3_bytes / sizeof(float), 4u << 20);

  if (full_total <= budget_floats) {
    for (auto& ps : cands) {
      ps.buf_offset_floats = out.total_floats;
      out.total_floats += align_up(ps.batches * ps.plane_floats, 16);
      out.specs.push_back(ps);
    }
    return out;
  }

  // Large-matrix path: tile packing into L3-sized (MC, NC) bands along the 2D spatial grid.
  if (spatial_grid != 2) return out;
  const size_t bm = ir.grid[spatial_0].step;
  const size_t bn = ir.grid[spatial_0 + 1].step;
  const size_t m_ext = tile_dim_extent(ir, pshape, ir.grid[spatial_0].dim);
  const size_t n_ext = tile_dim_extent(ir, pshape, ir.grid[spatial_0 + 1].dim);
  if (bm % DOT_MR != 0 || bn % nr != 0) return out;

  size_t a_per_tile = 0, b_per_tile = 0;
  for (const auto& ps : cands) {
    if (ps.is_b && ps.cols != n_ext) return out;
    if (!ps.is_b && ps.rows != m_ext) return out;
    if (ps.is_b) b_per_tile += (bn / nr) * ps.rows * nr;
    else a_per_tile += bm * ps.cols;
  }
  const size_t half_budget = budget_floats / 2;
  const size_t gm_cnt = grid_counts[spatial_0];
  const size_t gn_cnt = grid_counts[spatial_0 + 1];
  out.m_band_tiles = a_per_tile ? std::clamp<size_t>(half_budget / a_per_tile, 1, gm_cnt) : gm_cnt;
  out.n_band_tiles = b_per_tile ? std::clamp<size_t>(half_budget / b_per_tile, 1, gn_cnt) : gn_cnt;
  out.tiled = true;

  for (auto& ps : cands) {
    const size_t band_floats = ps.is_b
                                   ? (out.n_band_tiles * bn / nr) * ps.rows * nr
                                   : (out.m_band_tiles * bm) * ps.cols;
    ps.buf_offset_floats = out.total_floats;
    out.total_floats += align_up(band_floats, 16);
    out.specs.push_back(ps);
  }
  return out;
}

void run_pack_shared(const PackPlan& packs, Args args, bool half, size_t nr,
                     PackHalfFn pack_half, float* pack_mem, ThreadPool& pool) {
  size_t total_jobs = 0;
  for (const auto& p : packs.specs) total_jobs += p.batches * p.blocks;
  if (!total_jobs) return;
  const size_t elem_b = half ? 2 : 4;

  pool.run_range(total_jobs, [&](size_t begin, size_t end) {
    for (size_t job = begin; job < end; ++job) {
      size_t rem = job;
      for (const auto& p : packs.specs) {
        const size_t n_jobs = p.batches * p.blocks;
        if (rem >= n_jobs) { rem -= n_jobs; continue; }
        const size_t bi = rem / p.blocks;
        const size_t blk = rem % p.blocks;
        const auto b_off = p.batched
                               ? static_cast<size_t>(pce::eval_batch_offset(
                                     p.batch_view, static_cast<std::int64_t>(bi),
                                     static_cast<std::int64_t>(p.src_rows * p.src_cols)))
                               : 0;
        const auto* raw = static_cast<const std::byte*>(args[p.tensor]) + b_off * elem_b;
        float* base = pack_mem + p.buf_offset_floats + bi * p.plane_floats;
        pack_one_block(p, half, nr, pack_half, raw, base, blk, blk);
        break;
      }
    }
  });
}

void run_pack_band(const PackPlan& packs, Args args, bool half, size_t nr,
                   PackHalfFn pack_half, float* pack_mem, ThreadPool& pool,
                   size_t bi, bool pack_b, size_t blk0, size_t blk1) {
  const size_t count = blk1 > blk0 ? blk1 - blk0 : 0;
  if (!count) return;
  size_t n_matching = 0;
  for (const auto& p : packs.specs) {
    if (p.is_b == pack_b) ++n_matching;
  }
  if (!n_matching) return;
  const size_t elem_b = half ? 2 : 4;

  pool.run_range(n_matching * count, [&](size_t begin, size_t end) {
    for (size_t job = begin; job < end; ++job) {
      size_t rem = job;
      for (const auto& p : packs.specs) {
        if (p.is_b != pack_b) continue;
        if (rem >= count) { rem -= count; continue; }
        const auto b_off = p.batched
                               ? static_cast<size_t>(pce::eval_batch_offset(
                                     p.batch_view, static_cast<std::int64_t>(bi),
                                     static_cast<std::int64_t>(p.src_rows * p.src_cols)))
                               : 0;
        const auto* raw = static_cast<const std::byte*>(args[p.tensor]) + b_off * elem_b;
        float* base = pack_mem + p.buf_offset_floats;
        pack_one_block(p, half, nr, pack_half, raw, base, blk0 + rem, rem);
        break;
      }
    }
  });
}

}  // namespace tilefusion::host::detail::cpu
