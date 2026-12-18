#include "internal/artifact_cache.hpp"

namespace tilefusion::host::detail {

namespace {

void hash_mix(std::uint64_t& h, std::uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
}

void hash_str(std::uint64_t& h, std::string_view s) {
  hash_mix(h, s.size());
  for (unsigned char c : s) hash_mix(h, c);
}

void hash_view(std::uint64_t& h, const pce::View& v) {
  hash_mix(h, v.index());
  if (const auto* sv = std::get_if<pce::StridedView>(&v)) {
    hash_mix(h, sv->n_batch);
    hash_mix(h, sv->n_row);
    hash_mix(h, sv->n_col);
    hash_mix(h, static_cast<std::uint64_t>(sv->coupled_rc));
    hash_mix(h, static_cast<std::uint64_t>(sv->contiguous_plane));
    hash_mix(h, static_cast<std::uint64_t>(sv->dense_batch));
    hash_mix(h, static_cast<std::uint64_t>(sv->source_span));
    const std::size_t total = sv->n_batch + sv->n_row + sv->n_col;
    for (std::size_t i = 0; i < total; ++i) {
      hash_mix(h, static_cast<std::uint64_t>(sv->modes[i].size));
      hash_mix(h, static_cast<std::uint64_t>(sv->modes[i].stride));
    }
  } else if (const auto* wv = std::get_if<pce::WindowView>(&v)) {
    hash_mix(h, static_cast<std::uint64_t>(wv->layout));
    hash_mix(h, static_cast<std::uint64_t>(wv->inverse));
    for (auto x : {wv->h, wv->w, wv->out_h, wv->out_w, wv->kh, wv->kw,
                   wv->stride, wv->pad, wv->channels, wv->batch, wv->tap_stride}) {
      hash_mix(h, static_cast<std::uint64_t>(x));
    }
  } else if (const auto* uv = std::get_if<pce::Untile2dView>(&v)) {
    for (auto x : {uv->oh, uv->ow, uv->th, uv->tw, uv->m, uv->cout, uv->batch}) {
      hash_mix(h, static_cast<std::uint64_t>(x));
    }
  }
}

void hash_block(std::uint64_t& h, const pce::Block& blk) {
  hash_mix(h, blk.bindings.size());
  for (const auto& b : blk.bindings) {
    hash_mix(h, b.index());
    if (const auto* s = std::get_if<pce::Slice>(&b)) {
      hash_mix(h, s->tensor);
      hash_mix(h, s->offsets[0].value_or(0xffff));
      hash_mix(h, s->offsets[1].value_or(0xffff));
      hash_mix(h, s->type.shape[0]);
      hash_mix(h, s->type.shape[1]);
      hash_mix(h, static_cast<std::uint64_t>(s->type.dtype));
      hash_mix(h, std::bit_cast<std::uint32_t>(s->pad));
      hash_mix(h, static_cast<std::uint64_t>(s->viewed));
      hash_view(h, s->view);
    } else if (const auto* c = std::get_if<pce::Coord>(&b)) {
      hash_mix(h, c->coord.value_or(0xffff));
      hash_mix(h, c->type.shape[0]);
      hash_mix(h, c->type.shape[1]);
    } else {
      const auto& call = std::get<pce::Call>(b);
      hash_mix(h, call.payload);
      hash_mix(h, call.args.size());
      for (auto a : call.args) hash_mix(h, a);
    }
  }
  hash_mix(h, blk.results.size());
  for (auto r : blk.results) hash_mix(h, r);
}

std::uint64_t hash_program(const pce::Program& p) {
  std::uint64_t h = 0xcbf29ce484222325ULL;
  hash_str(h, p.name);
  hash_mix(h, p.tensors.size());
  for (const auto& t : p.tensors) {
    hash_str(h, t.shape[0]);
    hash_str(h, t.shape[1]);
    hash_mix(h, static_cast<std::uint64_t>(t.dtype));
  }
  hash_mix(h, p.grid.size());
  for (const auto& ax : p.grid) {
    hash_str(h, ax.dim);
    hash_mix(h, ax.step);
  }
  hash_mix(h, p.payloads.size());
  for (const auto& fn : p.payloads) {
    hash_mix(h, fn.params.size());
    for (const auto& pt : fn.params) {
      hash_mix(h, pt.shape[0]);
      hash_mix(h, pt.shape[1]);
      hash_mix(h, static_cast<std::uint64_t>(pt.dtype));
    }
    hash_mix(h, fn.ops.size());
    for (const auto& op : fn.ops) {
      hash_mix(h, static_cast<std::uint64_t>(op.op));
      hash_mix(h, op.args.size());
      for (auto a : op.args) hash_mix(h, a);
      hash_mix(h, std::bit_cast<std::uint32_t>(op.literal));
      hash_str(h, op.dim);
      hash_mix(h, static_cast<std::uint64_t>(op.type.dtype));
    }
    for (auto r : fn.results) hash_mix(h, r);
  }
  hash_block(h, p.prologue);
  hash_mix(h, static_cast<std::uint64_t>(p.reduce.has_value()));
  if (p.reduce) {
    hash_str(h, p.reduce->axis.dim);
    hash_mix(h, p.reduce->axis.step);
    hash_mix(h, p.reduce->inits.size());
    for (const auto& in : p.reduce->inits) {
      hash_mix(h, in.tile.shape[0]);
      hash_mix(h, in.tile.shape[1]);
      hash_mix(h, std::bit_cast<std::uint32_t>(in.value));
    }
    hash_block(h, p.reduce->step);
  }
  hash_block(h, p.body);
  hash_mix(h, p.stores.size());
  for (const auto& st : p.stores) {
    hash_mix(h, st.offsets[0].value_or(0xffff));
    hash_mix(h, st.offsets[1].value_or(0xffff));
    hash_mix(h, st.value);
    hash_mix(h, static_cast<std::uint64_t>(st.batched));
  }
  return h;
}

}  // namespace

Artifact artifact(Device device, const CompiledPlan& plan, const PlanStep& step) {
  const auto& value = plan.graph.values()[step.output];
  const auto& node = std::get<Node>(value.definition);
  const auto op = node.op;
  const auto storage = value.type.dtype;
  if (const auto* ext = std::get_if<ExternOpStep>(&step.action)) {
    const auto& in_shapes = ext->input_shapes;
    const auto out_shape = ext->output_shape;
    const auto ext_key = std::tuple{device.type, device.index, op, storage,
                                    in_shapes, out_shape, node.params};
    static std::mutex ext_mutex;
    static std::map<decltype(ext_key), std::weak_ptr<const Kernel>> ext_cache;
    std::scoped_lock lock(ext_mutex);
    if (auto it = ext_cache.find(ext_key); it != ext_cache.end()) {
      if (auto hit = it->second.lock()) return hit;
    }
    std::erase_if(ext_cache, [](const auto& entry) { return entry.second.expired(); });
    ExternalOp spec{op, storage, in_shapes, out_shape, node.params};
    auto result = std::make_shared<Kernel>(compute(device).compile_external(spec));
    ext_cache.insert_or_assign(ext_key, result);
    return result;
  }

  if (const auto* batch = std::get_if<BatchedKernelStep>(&step.action)) {
    const auto& k = batch->proto;
    const auto& s = k.schedule;
    const auto prog_hash = hash_program(k.kernel.program());
    std::uint64_t items_hash = 0xcbf29ce484222325ULL;
    for (const auto& it : batch->items) {
      hash_mix(items_hash, it.shape.m);
      hash_mix(items_hash, it.shape.n);
      hash_mix(items_hash, it.shape.k);
    }
    const auto key = std::tuple{device.type, device.index, batch->storage, prog_hash,
                                batch->items.size(), items_hash, s.bm, s.bn, s.bk,
                                s.num_warps, s.num_stages};
    static std::mutex bmutex;
    static std::map<decltype(key), std::weak_ptr<const Kernel>> bcache;
    std::scoped_lock lock(bmutex);
    if (auto it = bcache.find(key); it != bcache.end()) {
      if (auto hit = it->second.lock()) return hit;
    }
    std::erase_if(bcache, [](const auto& entry) { return entry.second.expired(); });
    auto result = std::make_shared<Kernel>(compute(device).compile_batched(*batch, batch->storage));
    bcache.insert_or_assign(key, result);
    return result;
  }

  const auto& k = std::get<ScheduledKernel>(step.action);
  const auto& s = k.schedule;
  const auto prog_hash = hash_program(k.kernel.program());
  const auto key = std::tuple{device.type, device.index, op, step.stage, node.params, storage,
                              prog_hash, k.shape.m, k.shape.n, k.shape.k, k.shape.batch,
                              s.bm, s.bn, s.bk, s.num_warps, s.num_stages, s.split_k,
                              s.l2_swizzle_group_m};
  static std::mutex mutex;
  static std::map<decltype(key), std::weak_ptr<const Kernel>> cache;
  std::scoped_lock lock(mutex);
  if (auto it = cache.find(key); it != cache.end()) {
    if (auto hit = it->second.lock()) return hit;
  }
  std::erase_if(cache, [](const auto& entry) { return entry.second.expired(); });
  auto result = std::make_shared<Kernel>(compute(device).compile(k, storage));
  cache.insert_or_assign(key, result);
  return result;
}

}  // namespace tilefusion::host::detail
