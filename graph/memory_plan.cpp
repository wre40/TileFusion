module tileir.graph.memory_plan;

import std;

namespace tileir {

namespace {

std::pair<Shape, DType> compute_physical_layout(const Shape& logical_sh,
                                                DType logical_dt,
                                                const std::vector<TransformStep>& steps) {
  Shape sh = logical_sh;
  DType dt = logical_dt;
  for (const auto& s : steps) {
    if (s.kind == TransformKind::Transpose2D && sh.size() == 2) {
      sh = Shape{sh[1], sh[0]};
    } else if (s.kind == TransformKind::PackPanel && sh.size() == 2) {
      int32_t M = sh[0], N = sh[1];
      int32_t bm = std::max(1, s.block_m), bn = std::max(1, s.block_n);
      int32_t pm = ((M + bm - 1) / bm) * bm;
      int32_t pn = ((N + bn - 1) / bn) * bn;
      sh = Shape{pm, pn};
    } else if (s.kind == TransformKind::CastDType) {
      dt = s.target_dtype;
    }
  }
  return {sh, dt};
}

}  // namespace

MemoryPlan build_memory_plan(const Graph& g, const std::vector<NodeId>& schedule) {
  MemoryPlan mp;
  const size_t T = g.tensors.size();
  mp.tensor_refs.resize(T);

  auto root = [&](TensorId tid) { return resolve_alias_root(g, tid); };

  for (const auto& td : g.tensors) {
    if (td.alias_of != kInvalidTensor) continue;
    if (td.kind == TensorKind::Input) {
      uint64_t sz = shape_numel(td.shape) * dtype_bytes(td.dtype);
      uint64_t off = mp.input_slot_bytes;
      mp.input_slot_bytes += align_up(sz, 64);
      mp.tensor_refs[td.id] = BufferRef{TensorKind::Input, off, sz};
      mp.input_offsets[td.name] = off;
    } else if (td.kind == TensorKind::Output) {
      uint64_t sz = shape_numel(td.shape) * dtype_bytes(td.dtype);
      uint64_t off = mp.output_slot_bytes;
      mp.output_slot_bytes += align_up(sz, 64);
      mp.tensor_refs[td.id] = BufferRef{TensorKind::Output, off, sz};
      mp.output_offsets[td.name] = off;
    } else if (td.kind == TensorKind::State) {
      auto [psh, pdt] = compute_physical_layout(td.shape, td.dtype, td.transforms);
      uint64_t sz = shape_numel(psh) * dtype_bytes(pdt);
      uint64_t off = mp.state_slab_bytes;
      mp.state_slab_bytes += align_up(sz, 64);
      mp.tensor_refs[td.id] = BufferRef{TensorKind::State, off, sz};
      mp.state_manifest.push_back(
          StateEntry{td.id, td.name, td.shape, psh, td.dtype, pdt, off, sz, td.transforms});
    }
  }

  // Compute liveness intervals [birth, death] for root Temp tensors (merging alias views)
  std::vector<int> birth(T, -1), death(T, -1);
  for (int step = 0; step < static_cast<int>(schedule.size()); ++step) {
    const auto& nd = g.nodes[schedule[step]];
    for (TensorId raw_out : nd.outputs) {
      TensorId out = root(raw_out);
      if (g.tensors[out].kind == TensorKind::Temp) {
        if (birth[out] < 0) birth[out] = step;
        death[out] = std::max(death[out], step);
      }
    }
    for (TensorId raw_in : nd.inputs) {
      TensorId in = root(raw_in);
      if (g.tensors[in].kind == TensorKind::Temp) {
        death[in] = std::max(death[in], step);
      }
    }
    for (TensorId raw_mut : nd.mutates) {
      TensorId mut = root(raw_mut);
      if (g.tensors[mut].kind == TensorKind::Temp) {
        if (birth[mut] < 0) birth[mut] = step;
        death[mut] = std::max(death[mut], step);
      }
    }
  }

  struct Interval { TensorId tid; int b; int d; uint64_t sz; };
  std::vector<Interval> ivs;
  for (size_t t = 0; t < T; ++t) {
    if (g.tensors[t].kind == TensorKind::Temp && birth[t] >= 0) {
      uint64_t sz = align_up(shape_numel(g.tensors[t].shape) * dtype_bytes(g.tensors[t].dtype), 64);
      mp.naive_no_reuse_bytes += sz;
      ivs.push_back(Interval{static_cast<TensorId>(t), birth[t], death[t], sz});
    }
  }
  std::sort(ivs.begin(), ivs.end(), [](const Interval& a, const Interval& b) {
    if (a.sz != b.sz) return a.sz > b.sz;
    return a.b < b.b;
  });

  struct Placed { int b; int d; uint64_t off; uint64_t sz; };
  std::vector<Placed> placed;
  for (const auto& iv : ivs) {
    std::vector<std::pair<uint64_t, uint64_t>> busy;
    for (const auto& p : placed) {
      if (!(p.d < iv.b || p.b > iv.d)) {
        busy.push_back({p.off, p.off + p.sz});
      }
    }
    std::sort(busy.begin(), busy.end());
    uint64_t cand = 0;
    for (const auto& [lo, hi] : busy) {
      if (cand + iv.sz <= lo) break;
      cand = std::max(cand, hi);
    }
    placed.push_back(Placed{iv.b, iv.d, cand, iv.sz});
    mp.temp_arena_bytes = std::max(mp.temp_arena_bytes, cand + iv.sz);
    uint64_t raw_sz = shape_numel(g.tensors[iv.tid].shape) * dtype_bytes(g.tensors[iv.tid].dtype);
    mp.tensor_refs[iv.tid] = BufferRef{TensorKind::Temp, cand, raw_sz};
  }

  // Propagate root BufferRefs + accumulated byte offsets to zero-copy alias views
  for (size_t t = 0; t < T; ++t) {
    if (g.tensors[t].alias_of != kInvalidTensor) {
      auto [r, byte_off] = resolve_alias_root_and_offset(g, static_cast<TensorId>(t));
      BufferRef ref = mp.tensor_refs[r];
      ref.offset_bytes += byte_off;
      ref.size_bytes = shape_numel(g.tensors[t].shape) * dtype_bytes(g.tensors[t].dtype);
      mp.tensor_refs[t] = ref;
    }
  }

  return mp;
}

void transform_logical_to_physical(const StateEntry& e, const float* logical_src,
                                   uint8_t* phys_dst) {
  std::vector<float> cur(logical_src, logical_src + shape_numel(e.logical_shape));
  Shape sh = e.logical_shape;
  for (const auto& s : e.transforms) {
    if (s.kind == TransformKind::Transpose2D && sh.size() == 2) {
      int32_t M = sh[0], N = sh[1];
      std::vector<float> nxt(static_cast<size_t>(M) * N);
      for (int32_t r = 0; r < M; ++r)
        for (int32_t c = 0; c < N; ++c)
          nxt[static_cast<size_t>(c) * M + r] = cur[static_cast<size_t>(r) * N + c];
      cur = std::move(nxt);
      sh = Shape{N, M};
    } else if (s.kind == TransformKind::PackPanel && sh.size() == 2) {
      int32_t M = sh[0], N = sh[1];
      int32_t bm = std::max(1, s.block_m), bn = std::max(1, s.block_n);
      int32_t pm = ((M + bm - 1) / bm) * bm;
      int32_t pn = ((N + bn - 1) / bn) * bn;
      std::vector<float> nxt(static_cast<size_t>(pm) * pn, 0.0f);
      size_t idx = 0;
      for (int32_t r0 = 0; r0 < pm; r0 += bm)
        for (int32_t c0 = 0; c0 < pn; c0 += bn)
          for (int32_t r = 0; r < bm; ++r)
            for (int32_t c = 0; c < bn; ++c)
              nxt[idx++] = (r0 + r < M && c0 + c < N)
                               ? cur[static_cast<size_t>(r0 + r) * N + (c0 + c)] : 0.0f;
      cur = std::move(nxt);
      sh = Shape{pm, pn};
    }
  }

  if (e.physical_dtype == DType::F32) {
    std::memcpy(phys_dst, cur.data(), cur.size() * sizeof(float));
  } else if (e.physical_dtype == DType::BF16) {
    auto* dst = reinterpret_cast<uint16_t*>(phys_dst);
    for (size_t i = 0; i < cur.size(); ++i) dst[i] = f32_to_bf16(cur[i]);
  } else if (e.physical_dtype == DType::F16) {
    auto* dst = reinterpret_cast<uint16_t*>(phys_dst);
    for (size_t i = 0; i < cur.size(); ++i) dst[i] = f32_to_f16(cur[i]);
  }
}

void transform_physical_to_logical(const StateEntry& e, const uint8_t* phys_src,
                                   float* logical_dst) {
  const size_t n = static_cast<size_t>(shape_numel(e.physical_shape));
  std::vector<float> cur(n);
  if (e.physical_dtype == DType::F32) {
    std::memcpy(cur.data(), phys_src, n * sizeof(float));
  } else if (e.physical_dtype == DType::BF16) {
    const auto* src = reinterpret_cast<const uint16_t*>(phys_src);
    for (size_t i = 0; i < n; ++i) cur[i] = bf16_to_f32(src[i]);
  } else if (e.physical_dtype == DType::F16) {
    const auto* src = reinterpret_cast<const uint16_t*>(phys_src);
    for (size_t i = 0; i < n; ++i) cur[i] = f16_to_f32(src[i]);
  }

  // Track intermediate shapes forward so we can invert cleanly in reverse
  std::vector<Shape> shapes{e.logical_shape};
  for (const auto& s : e.transforms) {
    Shape sh = shapes.back();
    if (s.kind == TransformKind::Transpose2D && sh.size() == 2) sh = Shape{sh[1], sh[0]};
    else if (s.kind == TransformKind::PackPanel && sh.size() == 2) {
      int32_t bm = std::max(1, s.block_m), bn = std::max(1, s.block_n);
      sh = Shape{((sh[0] + bm - 1) / bm) * bm, ((sh[1] + bn - 1) / bn) * bn};
    }
    shapes.push_back(sh);
  }

  for (int i = static_cast<int>(e.transforms.size()) - 1; i >= 0; --i) {
    const auto& s = e.transforms[i];
    const Shape& prev_sh = shapes[i];
    const Shape& next_sh = shapes[i + 1];
    if (s.kind == TransformKind::Transpose2D && prev_sh.size() == 2) {
      int32_t M = prev_sh[0], N = prev_sh[1];
      std::vector<float> inv(static_cast<size_t>(M) * N);
      for (int32_t r = 0; r < M; ++r)
        for (int32_t c = 0; c < N; ++c)
          inv[static_cast<size_t>(r) * N + c] = cur[static_cast<size_t>(c) * M + r];
      cur = std::move(inv);
    } else if (s.kind == TransformKind::PackPanel && prev_sh.size() == 2) {
      int32_t M = prev_sh[0], N = prev_sh[1];
      int32_t bm = std::max(1, s.block_m), bn = std::max(1, s.block_n);
      int32_t pm = next_sh[0], pn = next_sh[1];
      std::vector<float> inv(static_cast<size_t>(M) * N, 0.0f);
      size_t idx = 0;
      for (int32_t r0 = 0; r0 < pm; r0 += bm)
        for (int32_t c0 = 0; c0 < pn; c0 += bn)
          for (int32_t r = 0; r < bm; ++r)
            for (int32_t c = 0; c < bn; ++c) {
              float v = cur[idx++];
              if (r0 + r < M && c0 + c < N) inv[static_cast<size_t>(r0 + r) * N + (c0 + c)] = v;
            }
      cur = std::move(inv);
    }
  }
  std::memcpy(logical_dst, cur.data(), cur.size() * sizeof(float));
}

}  // namespace tileir
