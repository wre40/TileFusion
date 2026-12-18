#include <tilefusion/host/execution.hpp>
#include "internal/artifact_cache.hpp"

namespace tilefusion::host {
namespace {

using namespace detail;
using Values = std::vector<Storage>;

struct Slot {
  Values inputs;
  Handle graph, copied, exec_done;
};

// Only slot events can be re-recorded while work is in flight. Each result,
// view and outstanding transfer keeps its frame leased via the ready event.
struct Frame {
  Handle ready;
  Values outputs;
  std::optional<Storage> staging;

  bool available() const { return ready.use_count() == 1; }
};

struct Markers {
  Handle copy_begin, copy_end, replay_begin, replay_end, snapshot_end;
};

struct Call {
  Artifact kernel;
  std::vector<std::size_t> arguments;
};

struct Binding {
  std::size_t id, bytes;
};

struct Move {
  std::size_t src, dst, bytes;
};

// Verify that aliasing input `dst` directly with output `src` inside step `sk` is
// race-free: no tiled reduction, and every load of `dst` reads the exact same unviewed
// tile coordinates that `src` writes back to at the end of the block.
bool pce_inplace_safe(const ScheduledKernel& sk, std::span<const std::size_t> step_inputs,
                      std::size_t dst, std::size_t store_idx) {
  const auto& prog = sk.kernel.program();
  if (prog.reduce.has_value() || store_idx >= prog.stores.size()) return false;
  const auto& st = prog.stores[store_idx];
  if (st.batched) return false;
  const auto check_block = [&](const pce::Block& blk) {
    for (const auto& b : blk.bindings) {
      const auto* sl = std::get_if<pce::Slice>(&b);
      if (!sl || sl->tensor >= step_inputs.size() || step_inputs[sl->tensor] != dst) continue;
      if (sl->viewed || sl->offsets != st.offsets) return false;
    }
    return true;
  };
  return check_block(prog.prologue) && check_block(prog.body);
}

}  // namespace

struct Executable::State {
  HostRuntime& rt = HostRuntime::instance();
  Device device;
  Stream compute, copy;
  Storage arena;
  std::vector<void*> pointers;
  std::vector<FixedInput> fixed;
  Values preserved;
  std::vector<Move> updates;
  std::vector<Binding> inputs, outputs;
  std::vector<Call> calls;
  std::array<Slot, 2> slots;
  std::vector<Frame> frames;
  std::vector<Markers> markers;
  std::mutex mutex;
  RunStats stats;
  std::size_t next = 0, measured = 0, input_bytes = 0;

  State(Device dev, const CompiledPlan& plan, ExecutionMode mode, std::span<const FixedInput> stable)
      : device(dev), compute(rt.create_stream(dev)), arena(rt.allocate(dev, plan.arena.total_bytes)),
        pointers(plan.arena.buffers.size()) {
    stats.device_bytes = arena.size();
    configure(plan, stable);
    build_calls(plan);
    if (dev.is_cpu() || mode == ExecutionMode::direct_launch) return;
    auto& gpu = detail::accelerator();
    stats.free_before = gpu.free_bytes();
    copy = rt.create_stream(dev);
    const std::size_t count = mode == ExecutionMode::single_graph ? 1 : 2;
    for (std::size_t i = 0; i < count; ++i) {
      auto& slot = slots[i];
      slot.copied = gpu.create_event(false);
      slot.exec_done = gpu.create_event(false);
      for (const auto& input : inputs) slot.inputs.push_back(rt.allocate(dev, input.bytes));
      stats.device_bytes += input_bytes;
      bind(slot.inputs);
      CaptureCost cost;
      slot.graph = gpu.capture(Access::raw(compute), [this] { launch(); }, &cost);
      stats.capture_ms += cost.capture_ms;
      stats.instantiate_ms += cost.instantiate_ms;
      ++stats.captures;
    }
    stats.free_after = gpu.free_bytes();
  }

  void configure(const CompiledPlan& plan, std::span<const FixedInput> stable) {
    const auto& buffers = plan.arena.buffers;
    const auto values = plan.graph.values();
    std::vector<std::size_t> params, ids;
    for (std::size_t i = 0; i < buffers.size(); ++i) {
      if (i < values.size() && std::holds_alternative<Input>(values[i].definition)) params.push_back(i);
      else if (buffers[i].offset)
        pointers[i] = static_cast<std::byte*>(arena.data()) + *buffers[i].offset;
    }
    for (const auto& c : plan.constants) {
      const bool half = buffers[c.buffer].bytes == c.values.size() * sizeof(_Float16);
      auto host_buf = rt.allocate(Device::cpu(), buffers[c.buffer].bytes);
      if (half) {
        auto* dst = static_cast<_Float16*>(host_buf.data());
        for (std::size_t k = 0; k < c.values.size(); ++k) dst[k] = static_cast<_Float16>(c.values[k]);
      } else {
        std::memcpy(host_buf.data(), c.values.data(), host_buf.size());
      }
      preserved.push_back(device.is_cpu() ? std::move(host_buf) : rt.copy_async(host_buf, device, compute));
      stats.device_bytes += preserved.back().size();
      pointers[c.buffer] = preserved.back().data();
    }
    auto resolve_root = [&](std::size_t id) {
      while (id < buffers.size() && buffers[id].alias_of) id = *buffers[id].alias_of;
      return id;
    };
    const auto graph_outs = plan.graph.outputs();
    for (auto output : graph_outs) ids.push_back(resolve_root(output.index()));
    std::vector<bool> bound(params.size()), consumed(ids.size());
    for (const auto& [index, x, writeback] : stable) {
      if (index >= params.size() || bound[index] || x.size() != buffers[params[index]].bytes ||
          (x.device() != device && x.device() != Device::cpu()))
        throw std::invalid_argument("invalid fixed input");
      bound[index] = true;
      if (!writeback) continue;
      const auto dst = params[index], out = *writeback;
      if (out >= ids.size() || consumed[out] ||
          buffers[dst].shape != buffers[graph_outs[out].index()].shape ||
          values[dst].type.dtype != values[graph_outs[out].index()].type.dtype)
        throw std::invalid_argument("invalid fixed input writeback");
      consumed[out] = true;
    }
    for (const auto& [index, x, writeback] : stable) {
      auto& param = fixed.emplace_back(index, rt.copy_async(x, device, compute), writeback);
      const auto id = params[index];
      pointers[id] = param.storage.data();
      stats.device_bytes += x.size();
      if (!writeback || !std::ranges::contains(ids, id)) continue;
      // A returned input denotes its pre-update value. Preserve exactly these
      // aliases before writing anything, including simultaneous swaps.
      preserved.push_back(rt.allocate(device, x.size()));
      stats.device_bytes += x.size();
      const auto saved = pointers.size();
      pointers.push_back(preserved.back().data());
      updates.push_back({id, saved, x.size()});
      std::ranges::replace(ids, id, saved);
    }
    // The caller may overwrite the originals as soon as construction returns.
    if (!fixed.empty() || !plan.constants.empty()) rt.synchronize(compute);
    // Compute producer and last-reader step indices for static safe in-place writeback.
    constexpr auto kNone = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> prod_step(buffers.size(), kNone);
    std::vector<std::size_t> prod_out_idx(buffers.size(), kNone);
    std::vector<std::size_t> prod_item_idx(buffers.size(), kNone);
    std::vector<std::size_t> last_read(buffers.size(), 0);
    std::vector<bool> has_read(buffers.size(), false);
    for (std::size_t si = 0; si < plan.steps.size(); ++si) {
      const auto& step = plan.steps[si];
      for (auto in_id : step.inputs) {
        if (in_id < buffers.size()) {
          has_read[in_id] = true;
          last_read[in_id] = si;
        }
      }
      if (const auto* batch = std::get_if<BatchedKernelStep>(&step.action)) {
        for (std::size_t bi = 0; bi < batch->items.size(); ++bi) {
          const auto& item = batch->items[bi];
          for (std::size_t oi = 0; oi < item.outputs.size(); ++oi) {
            const auto out_id = item.outputs[oi];
            if (out_id < buffers.size()) {
              prod_step[out_id] = (prod_step[out_id] == kNone) ? si : buffers.size();
              prod_out_idx[out_id] = oi;
              prod_item_idx[out_id] = bi;
            }
          }
        }
      } else {
        for (std::size_t oi = 0; oi < step.outputs.size(); ++oi) {
          const auto out_id = step.outputs[oi];
          if (out_id < buffers.size()) {
            prod_step[out_id] = (prod_step[out_id] == kNone) ? si : buffers.size();
            prod_out_idx[out_id] = oi;
          }
        }
      }
    }
    std::vector<std::size_t> id_uses(pointers.size(), 0);
    for (auto id : ids) ++id_uses[id];
    const auto can_alias_inplace = [&](std::size_t src, std::size_t dst) {
      if (src == dst || src >= buffers.size() || id_uses[src] != 1) return false;
      if (std::ranges::any_of(updates, [&](const Move& m) { return m.src == dst; })) return false;
      const auto si = prod_step[src];
      if (si >= plan.steps.size()) return false;
      if (has_read[dst] && last_read[dst] > si) return false;
      if (const auto* sk = std::get_if<ScheduledKernel>(&plan.steps[si].action)) {
        if (std::ranges::contains(plan.steps[si].inputs, dst) &&
            !pce_inplace_safe(*sk, plan.steps[si].inputs, dst, prod_out_idx[src])) {
          return false;
        }
        return true;
      }
      if (const auto* batch = std::get_if<BatchedKernelStep>(&plan.steps[si].action)) {
        const auto bi = prod_item_idx[src];
        if (bi >= batch->items.size()) return false;
        // No other item in the same batch may read `dst` while item `bi` overwrites it.
        for (std::size_t j = 0; j < batch->items.size(); ++j) {
          if (j != bi && std::ranges::contains(batch->items[j].inputs, dst)) return false;
        }
        const auto& item = batch->items[bi];
        if (std::ranges::contains(item.inputs, dst) &&
            !pce_inplace_safe(batch->proto, item.inputs, dst, prod_out_idx[src])) {
          return false;
        }
        return true;
      }
      return false;
    };
    for (const auto& param : fixed) {
      if (!param.writeback) continue;
      const auto src = ids[*param.writeback];
      const auto dst = params[param.index];
      if (can_alias_inplace(src, dst)) pointers[src] = pointers[dst];
      else updates.push_back({src, dst, param.storage.size()});
    }
    for (auto id : params) {
      if (pointers[id]) continue;
      inputs.push_back({id, buffers[id].bytes});
      input_bytes += buffers[id].bytes;
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (!consumed[i]) outputs.push_back({ids[i], buffers[plan.graph.outputs()[i].index()].bytes});
    }
  }

  void build_calls(const CompiledPlan& plan) {
    bool uploaded_desc = false;
    for (const auto& step : plan.steps) {
      if (const auto* batch = std::get_if<BatchedKernelStep>(&step.action)) {
        if (device.is_cpu()) {
          auto& call = calls.emplace_back(detail::artifact(device, plan, step));
          for (const auto& item : batch->items) {
            for (auto id : item.inputs) call.arguments.push_back(id);
            for (auto id : item.outputs) call.arguments.push_back(id);
          }
          continue;
        }
        bool has_dynamic = false;
        for (const auto& item : batch->items) {
          for (auto id : item.inputs) if (!pointers[id]) has_dynamic = true;
          for (auto id : item.outputs) if (!pointers[id]) has_dynamic = true;
        }
        if (has_dynamic) {
          for (const auto& item : batch->items) {
            PlanStep single{step.output, step.output_count, batch->proto, item.inputs, item.outputs, step.stage};
            std::get<ScheduledKernel>(single.action).shape = item.shape;
            auto& call = calls.emplace_back(detail::artifact(device, plan, single));
            for (auto id : item.inputs) call.arguments.push_back(id);
            for (auto id : item.outputs) call.arguments.push_back(id);
          }
          continue;
        }
        const auto& grid = batch->proto.kernel.program().grid;
        const std::size_t G = batch->items.size();
        const std::size_t T = batch->proto.kernel.program().tensors.size();
        const std::size_t S = T + 4;
        const std::size_t P = std::bit_ceil(std::max<std::size_t>(2, G));
        auto host_desc = rt.allocate(Device::cpu(), G * S * sizeof(std::uint64_t));
        auto host_pref = rt.allocate(Device::cpu(), P * sizeof(std::int32_t));
        auto* d = static_cast<std::uint64_t*>(host_desc.data());
        auto* pr = static_cast<std::int32_t*>(host_pref.data());
        std::size_t prefix = 0;
        for (std::size_t bi = 0; bi < G; ++bi) {
          const auto& item = batch->items[bi];
          pr[bi] = static_cast<std::int32_t>(prefix);
          auto* row = d + bi * S;
          std::size_t t = 0;
          for (auto id : item.inputs) row[t++] = reinterpret_cast<std::uint64_t>(pointers[id]);
          for (auto id : item.outputs) row[t++] = reinterpret_cast<std::uint64_t>(pointers[id]);
          row[T + 0] = item.shape.m;
          row[T + 1] = item.shape.n;
          row[T + 2] = item.shape.k;
          row[T + 3] = prefix;
          std::size_t blks = 1;
          for (const auto& ax : grid) {
            const std::size_t ext = ax.dim == "M" ? item.shape.m : ax.dim == "N" ? item.shape.n : 1;
            blks *= (ext + ax.step - 1) / ax.step;
          }
          prefix += blks;
        }
        for (std::size_t bi = G; bi < P; ++bi) pr[bi] = std::numeric_limits<std::int32_t>::max();
        preserved.push_back(rt.copy_async(host_desc, device, compute));
        const auto desc_slot = pointers.size();
        pointers.push_back(preserved.back().data());
        stats.device_bytes += preserved.back().size();
        preserved.push_back(rt.copy_async(host_pref, device, compute));
        const auto pref_slot = pointers.size();
        pointers.push_back(preserved.back().data());
        stats.device_bytes += preserved.back().size();
        uploaded_desc = true;
        auto& call = calls.emplace_back(detail::artifact(device, plan, step));
        call.arguments = {desc_slot, pref_slot};
        continue;
      }
      auto& call = calls.emplace_back(detail::artifact(device, plan, step));
      for (auto id : step.inputs) call.arguments.push_back(id);
      for (auto id : step.outputs) call.arguments.push_back(id);
    }
    if (uploaded_desc) rt.synchronize(compute);
  }

  void bind(std::span<const Storage> values) {
    for (std::size_t i = 0; i < inputs.size(); ++i) pointers[inputs[i].id] = values[i].data();
  }

  void move_value(void* dst, const void* src, std::size_t bytes) {
    if (device.is_cpu()) std::memcpy(dst, src, bytes);
    else detail::accelerator().copy(Accelerator::Copy::device, dst, src, bytes, Access::raw(compute));
  }

  void launch() {
    std::vector<void*> args;
    for (const auto& call : calls) {
      args.clear();
      for (auto id : call.arguments) args.push_back(pointers[id]);
      (*call.kernel)(args, Access::raw(compute));
    }
    // Captured along with the kernels. No host readback or returned weight copy.
    for (auto [src, dst, bytes] : updates) move_value(pointers[dst], pointers[src], bytes);
  }

  Values allocate_outputs() {
    Values results;
    for (auto out : outputs) results.push_back(rt.allocate(device, out.bytes));
    return results;
  }

  void snapshot(Values& results) {
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      const auto [id, bytes] = outputs[i];
      move_value(results[i].data(), pointers[id], bytes);
    }
  }

  Frame& new_frame() {
    auto& f = frames.emplace_back(detail::accelerator().create_event(false), allocate_outputs());
    stats.frames = frames.size();
    return f;
  }

  Frame& acquire() {
    auto it = std::ranges::find_if(frames, &Frame::available);
    return it == frames.end() ? new_frame() : *it;
  }

  void replay(Values& sources, Frame& frame, Markers* stamps) {
    auto& gpu = detail::accelerator();
    auto& slot = slots[next];
    auto* queue = Access::raw(compute);
    auto* staging = Access::raw(copy);
    if (stats.replays[next]) gpu.wait(staging, slot.exec_done.get());
    std::size_t offset = 0;
    for (auto& x : sources) {
      if (x.device().is_cpu() && !Access::pinned(x)) {
        if (!frame.staging) frame.staging = rt.allocate_pinned(input_bytes);
        auto part = frame.staging->view(offset, x.size());
        std::memcpy(part.data(), x.data(), x.size());
        offset += x.size();
        x = std::move(part);
      }
      if (auto* e = Access::event(x)) gpu.wait(staging, e);
    }
    if (stamps) gpu.mark(stamps->copy_begin.get(), staging);
    for (std::size_t i = 0; i < sources.size(); ++i) {
      const auto& x = sources[i];
      const auto kind = x.device().is_cpu() ? Accelerator::Copy::upload : Accelerator::Copy::device;
      gpu.copy(kind, slot.inputs[i].data(), x.data(), x.size(), staging);
    }
    if (stamps) gpu.mark(stamps->copy_end.get(), staging);
    gpu.mark(slot.copied.get(), staging);
    gpu.wait(queue, slot.copied.get());
    if (stamps) gpu.mark(stamps->replay_begin.get(), queue);
    gpu.replay(slot.graph.get(), queue);
    if (stamps) gpu.mark(stamps->replay_end.get(), queue);
    bind(slot.inputs);  // A graph may return a dynamic input directly.
  }

  void direct(Values& sources) {
    for (auto& x : sources) {
      if (x.device().is_cpu()) x = rt.copy_async(x, device, compute);
      if (auto* e = Access::event(x)) detail::accelerator().wait(Access::raw(compute), e);
    }
    bind(sources);
    launch();
  }
};

Executable::Executable(Device dev, const CompiledPlan& plan, ExecutionMode mode,
                       std::span<const FixedInput> fixed) {
  (void)detail::compute(dev);  // Disabled compute must fail before any allocation.
  state_ = std::make_shared<State>(dev, plan, mode, fixed);
}

std::vector<Storage> Executable::run(std::span<const Storage> inputs) {
  auto& s = *state_;
  std::scoped_lock lock(s.mutex);
  if (inputs.size() != s.inputs.size()) throw std::invalid_argument("wrong input count");
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].size() != s.inputs[i].bytes ||
        (inputs[i].device() != s.device && inputs[i].device() != Device::cpu()))
      throw std::invalid_argument("wrong input device or size");
  }
  if (s.device.is_cpu()) {
    for (const auto& x : inputs) s.rt.synchronize(x);
    auto results = s.allocate_outputs();
    s.bind(inputs);
    s.launch();
    s.snapshot(results);
    return results;
  }

  auto& gpu = detail::accelerator();
  auto* queue = Access::raw(s.compute);
  auto& frame = s.acquire();
  auto results = frame.outputs;
  Values sources(inputs.begin(), inputs.end());
  auto* stamps = s.measured < s.markers.size() ? &s.markers[s.measured] : nullptr;
  try {
    if (s.stats.captures) s.replay(sources, frame, stamps);
    else s.direct(sources);
    s.snapshot(results);
    if (stamps) gpu.mark(stamps->snapshot_end.get(), queue);
    if (s.stats.captures) {
      // A passthrough result still reads its input slot during the snapshot.
      gpu.mark(s.slots[s.next].exec_done.get(), queue);
      ++s.stats.replays[s.next];
      s.next = (s.next + 1) % s.stats.captures;
    }
    gpu.mark(frame.ready.get(), queue);
    for (auto& result : results) Access::publish(result, frame.ready);
    // The state owns the frame allocations. Flight holds the state and the
    // lease even if all results and the executable are immediately dropped.
    detail::retain({s.compute, std::move(sources), state_, frame.ready});
    if (stamps) ++s.measured;
  } catch (...) {
    s.rt.synchronize(s.copy);
    s.rt.synchronize(s.compute);
    throw;
  }
  return results;
}

Storage Executable::parameter(std::size_t input_index) const {
  auto& s = *state_;
  std::scoped_lock lock(s.mutex);
  auto it = std::ranges::find(s.fixed, input_index, &FixedInput::index);
  if (it == s.fixed.end()) throw std::invalid_argument("not a fixed input");
  return s.rt.copy_async(it->storage, s.device, s.compute);
}

RunStats Executable::stats() const {
  std::scoped_lock lock(state_->mutex);
  return state_->stats;
}

void Executable::reserve_results(std::size_t count) {
  auto& s = *state_;
  std::scoped_lock lock(s.mutex);
  if (s.device.is_cpu()) return;
  std::size_t reserved = 0;
  for (std::size_t i = 0; reserved < count; ++i) {
    auto& f = i < s.frames.size() ? s.frames[i] : s.new_frame();
    if (!f.available()) continue;
    if (s.stats.captures && s.input_bytes && !f.staging)
      f.staging = s.rt.allocate_pinned(s.input_bytes);
    ++reserved;
  }
}

void Executable::start_timing(std::size_t steps) {
  auto& s = *state_;
  std::scoped_lock lock(s.mutex);
  if (!s.stats.captures) throw std::invalid_argument("timing requires graph capture");
  auto& gpu = detail::accelerator();
  std::vector<Markers> events;
  events.reserve(steps);
  for (std::size_t i = 0; i < steps; ++i) {
    events.push_back({gpu.create_event(true), gpu.create_event(true), gpu.create_event(true),
                      gpu.create_event(true), gpu.create_event(true)});
  }
  s.markers = std::move(events);
  s.measured = 0;
}

std::vector<StepTiming> Executable::timeline() const {
  auto& s = *state_;
  std::scoped_lock lock(s.mutex);
  if (!s.measured) return {};
  s.rt.synchronize(s.compute);  // Every replay already waits on its corresponding upload.
  auto& gpu = detail::accelerator();
  auto* origin = s.markers.front().copy_begin.get();
  auto time = [&](const Handle& e) { return gpu.elapsed_ms(origin, e.get()); };
  std::vector<StepTiming> result;
  result.reserve(s.measured);
  for (std::size_t i = 0; i < s.measured; ++i) {
    const auto& m = s.markers[i];
    result.push_back({time(m.copy_begin), time(m.copy_end), time(m.replay_begin),
                      time(m.replay_end), time(m.snapshot_end)});
  }
  return result;
}

}  // namespace tilefusion::host
