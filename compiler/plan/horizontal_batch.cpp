module tilefusion.plan;
import std;

namespace tilefusion::detail {
namespace {

using std::size_t;

bool block_has_view(const pce::Block& blk) {
  for (const auto& b : blk.bindings) {
    if (const auto* sl = std::get_if<pce::Slice>(&b)) {
      if (sl->viewed || pce::has_view(sl->view)) return true;
    }
  }
  return false;
}

bool is_known_dim(std::string_view d) { return d == "M" || d == "N" || d == "K" || d == "1"; }

bool fits_i32_shape(ProblemShape s) {
  constexpr auto lim = static_cast<size_t>(std::numeric_limits<int>::max());
  auto ok = [&](size_t a, size_t b) { return a <= lim && b <= lim && (!a || b <= lim / a); };
  return ok(s.m, s.n) && ok(s.m, s.k) && ok(s.k, s.n);
}

bool is_batch_eligible(const PlanStep& step) {
  const auto* sk = std::get_if<ScheduledKernel>(&step.action);
  if (!sk) return false;
  const auto& p = sk->kernel.program();
  const auto& s = sk->schedule;
  if (s.split_k != 1 || sk->shape.batch != 1 || !p.full_axes.empty()) return false;
  if (p.grid.empty() || p.grid.size() > 2 || p.grid[0].dim != "M") return false;
  if (p.grid.size() == 2 && p.grid[1].dim != "N") return false;
  if (!fits_i32_shape(sk->shape)) return false;
  for (const auto& t : p.tensors) {
    if (!is_known_dim(t.shape[0]) || !is_known_dim(t.shape[1])) return false;
  }
  for (const auto& st : p.stores) {
    if (st.batched) return false;
  }
  if (block_has_view(p.prologue) || block_has_view(p.body)) return false;
  if (p.reduce) {
    if (p.reduce->lower || p.reduce->upper || block_has_view(p.reduce->step)) return false;
    if (!is_known_dim(p.reduce->axis.dim)) return false;
  }
  return true;
}

void append_u64(std::vector<std::uint64_t>& out, std::uint64_t v) { out.push_back(v); }
void append_str(std::vector<std::uint64_t>& out, std::string_view s) {
  out.push_back(s.size());
  for (unsigned char c : s) out.push_back(c);
}
void append_block(std::vector<std::uint64_t>& out, const pce::Block& blk) {
  append_u64(out, blk.bindings.size());
  for (const auto& b : blk.bindings) {
    append_u64(out, b.index());
    if (const auto* sl = std::get_if<pce::Slice>(&b)) {
      append_u64(out, sl->tensor);
      append_u64(out, sl->offsets[0].value_or(0xffff));
      append_u64(out, sl->offsets[1].value_or(0xffff));
      append_u64(out, sl->type.shape[0]);
      append_u64(out, sl->type.shape[1]);
      append_u64(out, static_cast<std::uint64_t>(sl->type.dtype));
      append_u64(out, std::bit_cast<std::uint32_t>(sl->pad));
    } else if (const auto* c = std::get_if<pce::Coord>(&b)) {
      append_u64(out, c->coord.value_or(0xffff));
      append_u64(out, c->type.shape[0]);
      append_u64(out, c->type.shape[1]);
    } else {
      const auto& call = std::get<pce::Call>(b);
      append_u64(out, call.payload);
      append_u64(out, call.args.size());
      for (auto a : call.args) append_u64(out, a);
    }
  }
  append_u64(out, blk.results.size());
  for (auto r : blk.results) append_u64(out, r);
}

// Exact structural signature (no hash collisions) for isomorphic PCE kernels.
std::vector<std::uint64_t> structural_key(const ScheduledKernel& sk, DType storage) {
  const auto& p = sk.kernel.program();
  const auto& s = sk.schedule;
  std::vector<std::uint64_t> k;
  k.reserve(128);
  append_u64(k, static_cast<std::uint64_t>(storage));
  append_u64(k, s.bm);
  append_u64(k, s.bn);
  append_u64(k, s.bk);
  append_u64(k, s.num_warps);
  append_u64(k, s.num_stages);
  append_u64(k, p.tensors.size());
  for (const auto& t : p.tensors) {
    append_str(k, t.shape[0]);
    append_str(k, t.shape[1]);
    append_u64(k, static_cast<std::uint64_t>(t.dtype));
  }
  append_u64(k, p.grid.size());
  for (const auto& g : p.grid) {
    append_str(k, g.dim);
    append_u64(k, g.step);
  }
  append_u64(k, p.payloads.size());
  for (const auto& fn : p.payloads) {
    append_u64(k, fn.params.size());
    for (const auto& pt : fn.params) {
      append_u64(k, pt.shape[0]);
      append_u64(k, pt.shape[1]);
    }
    append_u64(k, fn.ops.size());
    for (const auto& op : fn.ops) {
      append_u64(k, static_cast<std::uint64_t>(op.op));
      append_u64(k, op.args.size());
      for (auto a : op.args) append_u64(k, a);
      append_u64(k, std::bit_cast<std::uint32_t>(op.literal));
      append_str(k, op.dim);
      append_u64(k, op.type.shape[0]);
      append_u64(k, op.type.shape[1]);
    }
    append_u64(k, fn.results.size());
    for (auto r : fn.results) append_u64(k, r);
  }
  append_block(k, p.prologue);
  append_u64(k, p.reduce.has_value());
  if (p.reduce) {
    append_str(k, p.reduce->axis.dim);
    append_u64(k, p.reduce->axis.step);
    append_u64(k, p.reduce->inits.size());
    for (const auto& in : p.reduce->inits) {
      append_u64(k, in.tile.shape[0]);
      append_u64(k, in.tile.shape[1]);
      append_u64(k, std::bit_cast<std::uint32_t>(in.value));
    }
    append_block(k, p.reduce->step);
  }
  append_block(k, p.body);
  append_u64(k, p.stores.size());
  for (const auto& st : p.stores) {
    append_u64(k, st.offsets[0].value_or(0xffff));
    append_u64(k, st.offsets[1].value_or(0xffff));
    append_u64(k, st.value);
  }
  return k;
}

size_t item_blocks(const ScheduledKernel& sk) {
  const auto& p = sk.kernel.program();
  size_t total = 1;
  for (const auto& ax : p.grid) {
    const size_t ext = ax.dim == "M" ? sk.shape.m : ax.dim == "N" ? sk.shape.n : 1;
    total *= (ext + ax.step - 1) / ax.step;
  }
  return total;
}

}  // namespace

bool batch_horizontal_steps(std::vector<PlanStep>& steps, const Graph& graph,
                            const common::HardwareProfile& hw) {
  if (steps.size() < 2) return false;
  const auto values = graph.values();

  // Assign topological level so every pair within a level is strictly data-independent.
  std::unordered_map<size_t, size_t> def_level;
  std::vector<size_t> level(steps.size(), 0);
  size_t max_level = 0;
  for (size_t i = 0; i < steps.size(); ++i) {
    size_t lv = 0;
    for (auto in : steps[i].inputs) {
      if (auto it = def_level.find(in); it != def_level.end()) lv = std::max(lv, it->second + 1);
    }
    level[i] = lv;
    max_level = std::max(max_level, lv);
    for (auto out : steps[i].outputs) def_level[out] = lv;
  }

  // Group steps by level while preserving topological order.
  std::vector<std::vector<size_t>> by_level(max_level + 1);
  for (size_t i = 0; i < steps.size(); ++i) by_level[level[i]].push_back(i);

  // Cost-guided threshold: merge small/underfilled kernels whose saved launches outweigh dispatch.
  const size_t max_avg_blocks =
      hw.target == common::HardwareTarget::cuda ? 4 * hw.num_units : hw.num_units;
  constexpr size_t kMaxBatchItems = 64;

  struct LevelPlan {
    std::vector<bool> in_bucket;
    std::unordered_map<size_t, std::vector<size_t>> batch_at;
  };
  std::vector<LevelPlan> plans(by_level.size());
  bool batched_any = false;

  // Phase 1: read-only batch planning so `steps` is never mutated when nothing batches.
  for (size_t lv = 0; lv < by_level.size(); ++lv) {
    const auto& group = by_level[lv];
    if (group.size() < 2) continue;

    std::map<std::vector<std::uint64_t>, std::vector<size_t>> buckets;
    for (size_t pos = 0; pos < group.size(); ++pos) {
      const size_t si = group[pos];
      if (!is_batch_eligible(steps[si])) continue;
      const auto& sk = std::get<ScheduledKernel>(steps[si].action);
      if (item_blocks(sk) > max_avg_blocks) continue;
      const DType dt = values[steps[si].output].type.dtype;
      buckets[structural_key(sk, dt)].push_back(pos);
    }

    auto& plan = plans[lv];
    plan.in_bucket.assign(group.size(), false);
    for (auto& [key, members] : buckets) {
      if (members.size() < 2) continue;
      for (size_t off = 0; off < members.size(); off += kMaxBatchItems) {
        const size_t end = std::min(members.size(), off + kMaxBatchItems);
        if (end - off < 2) continue;
        std::vector<size_t> chunk(members.begin() + off, members.begin() + end);
        for (size_t p : chunk) plan.in_bucket[p] = true;
        plan.batch_at[chunk.front()] = std::move(chunk);
        batched_any = true;
      }
    }
  }

  if (!batched_any) return false;

  // Phase 2: materialize batched steps in deterministic level order.
  std::vector<PlanStep> result;
  result.reserve(steps.size());
  for (size_t lv = 0; lv < by_level.size(); ++lv) {
    const auto& group = by_level[lv];
    const auto& plan = plans[lv];
    for (size_t pos = 0; pos < group.size(); ++pos) {
      if (auto it = plan.batch_at.find(pos); it != plan.batch_at.end()) {
        const auto& chunk = it->second;
        const size_t first_si = group[chunk.front()];
        const auto& first_sk = std::get<ScheduledKernel>(steps[first_si].action);
        const DType dt = values[steps[first_si].output].type.dtype;
        BatchedKernelStep batch{first_sk, dt, {}};
        batch.proto.schedule.l2_swizzle_group_m = 1;
        batch.items.reserve(chunk.size());

        std::vector<size_t> m_in, m_out;
        for (size_t p : chunk) {
          auto& st = steps[group[p]];
          const auto& sk = std::get<ScheduledKernel>(st.action);
          for (auto id : st.inputs) m_in.push_back(id);
          for (auto id : st.outputs) m_out.push_back(id);
          batch.items.push_back({sk.shape, std::move(st.inputs), std::move(st.outputs)});
        }
        result.push_back(PlanStep{steps[first_si].output, steps[first_si].output_count,
                                  std::move(batch), std::move(m_in), std::move(m_out),
                                  steps[first_si].stage});
      } else if (plan.in_bucket.empty() || !plan.in_bucket[pos]) {
        result.push_back(std::move(steps[group[pos]]));
      }
    }
  }

  steps = std::move(result);
  return true;
}

void shrink_arena_for_steps(ArenaPlan& arena, const Graph& graph,
                            const std::vector<PlanStep>& steps,
                            const std::vector<size_t>& constant_buffers, size_t alignment) {
  const size_t nb = arena.buffers.size();
  const auto values = graph.values();
  std::vector<bool> skip(nb, false);
  for (size_t i = 0; i < nb; ++i) {
    if (arena.buffers[i].alias_of) skip[i] = true;
    else if (i < values.size() && std::holds_alternative<Input>(values[i].definition)) skip[i] = true;
  }
  for (auto cb : constant_buffers) {
    if (cb < nb) skip[cb] = true;
  }

  constexpr size_t none = std::numeric_limits<size_t>::max();
  std::vector<size_t> first_step(nb, none), last_step(nb, 0);
  std::vector<bool> used(nb, false);
  for (size_t s = 0; s < steps.size(); ++s) {
    for (auto b : steps[s].outputs) {
      if (b >= nb || skip[b]) continue;
      used[b] = true;
      first_step[b] = std::min(first_step[b], s);
      last_step[b] = std::max(last_step[b], s);
    }
    for (auto b : steps[s].inputs) {
      if (b >= nb || skip[b]) continue;
      used[b] = true;
      first_step[b] = std::min(first_step[b], s);
      last_step[b] = std::max(last_step[b], s);
    }
  }
  for (auto out : graph.outputs()) {
    size_t b = out.index();
    while (b < nb && arena.buffers[b].alias_of) b = *arena.buffers[b].alias_of;
    if (b >= nb || skip[b]) continue;
    used[b] = true;
    if (first_step[b] == none) first_step[b] = steps.size();
    last_step[b] = steps.size();
  }

  std::vector<std::vector<size_t>> defs_at(steps.size() + 1);
  for (size_t b = 0; b < nb; ++b) {
    arena.buffers[b].offset = std::nullopt;
    if (used[b] && first_step[b] != none) defs_at[first_step[b]].push_back(b);
  }

  struct Interval { size_t off, end; };
  std::vector<Interval> live;
  std::vector<size_t> live_last;
  size_t total = 0;

  for (size_t s = 0; s <= steps.size(); ++s) {
    for (size_t k = 0; k < live.size();) {
      if (live_last[k] < s) {
        live[k] = live.back(); live.pop_back();
        live_last[k] = live_last.back(); live_last.pop_back();
      } else {
        ++k;
      }
    }
    for (auto b : defs_at[s]) {
      const size_t sz = arena.buffers[b].bytes;
      size_t cand = 0;
      for (;;) {
        cand = (cand + alignment - 1) / alignment * alignment;
        bool conflict = false;
        for (const auto& iv : live) {
          if (cand < iv.end && iv.off < cand + sz) {
            cand = iv.end;
            conflict = true;
            break;
          }
        }
        if (!conflict) break;
      }
      arena.buffers[b].offset = cand;
      total = std::max(total, cand + sz);
      live.push_back({cand, cand + sz});
      live_last.push_back(last_step[b]);
    }
  }
  arena.total_bytes = total;
}

}  // namespace tilefusion::detail
