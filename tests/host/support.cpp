#include <tilefusion/host/sparse_table.hpp>
#include <tilefusion/host/staging_ring.hpp>

#include "internal/backend_iface.hpp"
#include "internal/runtime.hpp"

using namespace tilefusion;
using namespace tilefusion::host;

namespace {

using Ids = std::vector<std::int64_t>;
using Floats = std::vector<float>;

void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

template <class Error = std::invalid_argument>
void rejects(auto fn) {
  try {
    fn();
  } catch (const Error&) {
    return;
  }
  throw std::runtime_error("missing expected rejection");
}

void dedup() {
  const Ids ids{5, 10, 5, 2, 10, 5, 7, 2, -1};
  auto plan = dedup_indices(ids, 8);
  check(plan.unique_ids == Ids{5, 2, 7} && plan.is_hot.empty(), "stable dedup");
  check(plan.inverse_map == std::vector<std::int32_t>{0, 1, 0, 1, 1, 0, 2, 1, 2}, "inverse");
  auto split = dedup_indices(ids, 8, 3);
  check(split.num_hot == 4 && split.unique_ids == Ids{2, 4}, "cold-local IDs");
  for (std::size_t i = 0; i < ids.size(); ++i) {
    auto id = split.is_hot[i] ? split.hot_indices[i] : 3 + split.unique_ids[split.inverse_map[i]];
    check(id == plan.unique_ids[plan.inverse_map[i]], "hot reconstruction");
  }
  check(dedup_indices({}, 4).unique_ids.empty(), "empty dedup");
  rejects([&] { (void)dedup_indices(ids, 0); });
  rejects([&] { (void)dedup_indices(ids, 3, 4); });

  const Ids bigram{1, 4}, unigram{1}, lut{0, 1, 2, 3}, docs{4, 4, 5, -1};
  const NGramHead heads[]{{bigram, 0, 17, 1}, {unigram, 0, 5, 18}};
  auto hashed = host_hash_dedup(Ids{1, 2, 3, 0}, 4, lut, heads, 23, docs, Ids{3});
  Ids restored;
  for (auto index : hashed.inverse_map) restored.push_back(hashed.unique_ids.at(index));
  check(restored == Ids{2, 20, 12, 21, 1, 22, 6, 19}, "n-gram history, document mask, padding");
  rejects([&] { (void)host_hash_dedup(lut, 4, lut, heads, 23, docs, Ids{1, 2}); });
  rejects([&] { (void)host_hash_dedup(lut, 4, lut, heads, 22); });
}

void sparse() {
  const Floats initial{1, 2, 3, 4, 5, 6};
  for (auto type : {DType::f32, DType::f16, DType::bf16}) {
    HostSparseTable table(3, 2, initial, type);
    Floats rows(8);
    table.gather_rows(Ids{4, -1, 0, 1}, rows);
    check(rows == Floats{3, 4, 0, 0, 1, 2, 3, 4}, "gather padding and wrapping");
    check(table.weights().size() == 6 * dtype_byte_width(type), "packed weights");
    rejects([&] { table.gather_rows(Ids{1}, rows); });
    rejects([&] { table.accumulate(Ids{1}, rows); });
    table.accumulate(Ids{1, -1, 4}, initial);
    table.accumulate(Ids{0, 1}, Floats{8, 9, -1, -2});
    auto batch = table.pop_pending_sparse_grads(10);
    check(batch.ids == Ids{11, 10} && batch.values == Floats{5, 6, 8, 9}, "coalesced gradients");
    check(table.step_accumulated(1) == 0, "pop must clear pending rows");
  }
  rejects([] { HostSparseTable table(0, 1); });
  rejects([] { HostSparseTable table(1, 2, Floats{1}); });
  rejects([] { HostSparseTable table(1, 1, {}, DType::i32); });
  rejects<std::length_error>([] { HostSparseTable table(3, std::numeric_limits<std::size_t>::max()); });
}

void optimizer() {
  for (auto state : {DType::f32, DType::bf16, DType::i8}) {
    SparseHostOptimConfig cfg{.state_dtype = state, .lr = .25, .beta1 = .5, .beta2 = .5,
                              .weight_decay = .5};
    HostSparseTable table(2, 1, Floats{1, 4}, DType::f32, cfg);
    table.accumulate(Ids{0, 2}, Floats{-.5f, 1.5f});
    check(table.step_accumulated(1) == 1, "AdamW touched rows");
    table.accumulate(Ids{0}, Floats{-1});
    rejects([&] { table.step_accumulated(1); });
    check(table.step_accumulated(3) == 1, "step rejected without losing gradients");
    Floats rows(2);
    table.gather_rows(Ids{0, 1}, rows);
    const double ref = .625 * .875 * .875 + .25 * (.375 / .875) / std::sqrt(.625 / .875);
    check(std::abs(rows[0] - ref) < 1e-6 && rows[1] == 4, "lazy decay and bias correction");

    cfg.kind = SparseOptimKind::adagrad;
    cfg.weight_decay = 0;
    HostSparseTable ada(1, 1, Floats{1}, DType::f32, cfg);
    ada.accumulate(Ids{0}, Floats{3});
    ada.step_accumulated(1);
    ada.accumulate(Ids{0}, Floats{4});
    ada.step_accumulated(2);
    ada.gather_rows(Ids{0}, std::span(rows).first(1));
    check(std::abs(rows[0] - .55f) < 1e-6f, "Adagrad accumulator");
  }
  auto rounded = [](bool stochastic) {
    Floats row(128, 1);
    HostSparseTable table(1, row.size(), row, DType::bf16, {.stochastic_rounding = stochastic});
    table.accumulate(Ids{0}, row);
    table.step_accumulated(1);
    table.gather_rows(Ids{0}, row);
    return row;
  };
  check(rounded(false) == Floats(128, 1), "bf16 nearest");
  const auto result = rounded(true);
  check(result == rounded(true) && std::ranges::min(result) < 1, "seeded stochastic rounding");
}

void routing() {
  DeviceTopology links;
  auto a = Device::cuda(), b = Device::cuda(1);
  check(links.classify_link(a, a) == ExchangeLinkKind::same_device, "same device");
  check(links.classify_link(a, b) == ExchangeLinkKind::host_bridge, "bridge");
  links.add_p2p_connect(a, b);
  check(links.classify_link(b, a) == ExchangeLinkKind::p2p_direct, "symmetric direct");
  links.add_uma_domain(b, a);
  check(links.classify_link(a, b) == ExchangeLinkKind::uma_zero_copy, "UMA precedence");
  rejects([] { PinnedStagingRing ring(Device::meta()); });
}

void staging(Device target) {
  auto& rt = HostRuntime::instance();
  PinnedStagingRing ring(target, 1);
  check(ring.num_slots() == 2, "minimum slot count");
  ring.preallocate(36);
  auto stream = rt.create_stream(target);
  HostSparseTable table(3, 1, Floats{5, 6, 7});
  const auto plan = dedup_indices(Ids{1, 1, 2}, 3);
  const auto saved = table.prefetch(plan, ring, stream);
  void* direct = nullptr;
  std::vector<Storage> copies;
  for (int i = 0; i < 7; ++i) {
    copies.push_back(ring.stage(sizeof(float), [&](std::span<std::byte> bytes) {
      direct = bytes.data();
      const float value = float(i);
      std::memcpy(direct, &value, sizeof(value));
    }, stream));
    if (target.is_cpu()) check(copies.back().data() == direct, "no host bounce copy");
  }
  const auto allocations = target.is_cpu() ? 0u : 2u;
  check(ring.alloc_count() == allocations && ring.staging_realloc_count() == 0, "steady state");
  for (int i = 0; i < 6; ++i) {
    (void)ring.stage(64, [](auto dst) { std::ranges::fill(dst, std::byte{}); }, stream);
  }
  check(ring.staging_realloc_count() == allocations, "growth once per window");
  ring.reset();
  for (int i = 0; i < 7; ++i) check(rt.item(copies[i]) == i, "overwritten result");
  auto ids = rt.cpu(saved.unique_ids), inverse = rt.cpu(saved.inverse_map);
  check(ids.size() == 16 && !std::memcmp(ids.data(), plan.unique_ids.data(), 16), "packed IDs");
  check(inverse.size() == 12 && !std::memcmp(inverse.data(), plan.inverse_map.data(), 12),
        "packed inverse");
  check(rt.item(saved.rows.view(0, 4)) == 6 && rt.item(saved.rows.view(4, 4)) == 7, "rows");
  check(table.prefetch({}, ring).rows.size() == 0, "empty prefetch");
}

void external_scan() {
  using namespace tilefusion::host::detail;
  auto scan = compute(Device::cpu()).compile_external(
      {Op::cumsum, DType::f32, {{2, 3}}, {2, 3}, {}});
  float input[]{1, 2, -4, 5, -1, 3}, result[6]{};
  void* args[]{input, result};
  scan(args, nullptr);
  check(std::ranges::equal(result, Floats{1, 3, -1, 5, 4, 7}), "inclusive per-row scan");
  rejects([] {
    (void)compute(Device::cpu()).compile_external({Op::add, DType::f32, {{1, 2}}, {1, 2}, {}});
  });
}

}  // namespace

int main() try {
  dedup();
  sparse();
  optimizer();
  routing();
  staging(Device::cpu());
  if (HostRuntime::instance().available(Device::cuda())) staging(Device::cuda());
  if (HostRuntime::instance().available(Device::cpu())) external_scan();
  return 0;
} catch (const std::exception& e) {
  std::cerr << "host support: " << e.what() << "\n";
  return 1;
}
