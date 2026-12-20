module tileir.graph.scheduler;

import std;

namespace tileir {

std::vector<NodeId> schedule_min_peak_memory(const Graph& g) {
  const size_t N = g.nodes.size();
  const size_t T = g.tensors.size();
  if (N == 0) return {};

  auto root = [&](TensorId tid) { return resolve_alias_root(g, tid); };

  std::vector<NodeId> producer(T, static_cast<NodeId>(N));
  std::vector<std::vector<NodeId>> consumers(T);
  for (const auto& nd : g.nodes) {
    for (TensorId out : nd.outputs) producer[root(out)] = nd.id;
    for (TensorId in : nd.inputs) consumers[root(in)].push_back(nd.id);
  }

  std::vector<std::vector<NodeId>> adj(N);
  std::vector<int> indeg(N, 0);
  auto add_edge = [&](NodeId u, NodeId v) {
    if (u == v || u >= N || v >= N) return;
    if (std::find(adj[u].begin(), adj[u].end(), v) == adj[u].end()) {
      adj[u].push_back(v);
      indeg[v]++;
    }
  };

  std::vector<NodeId> last_mutator(T, static_cast<NodeId>(N));
  std::vector<std::vector<NodeId>> readers_since_mut(T);
  for (const auto& nd : g.nodes) {
    for (TensorId raw_in : nd.inputs) {
      TensorId in = root(raw_in);
      if (producer[in] < N) add_edge(producer[in], nd.id);
      if (last_mutator[in] < N) add_edge(last_mutator[in], nd.id);
      readers_since_mut[in].push_back(nd.id);
    }
    for (TensorId raw_mut : nd.mutates) {
      TensorId mut = root(raw_mut);
      if (producer[mut] < N) add_edge(producer[mut], nd.id);
      if (last_mutator[mut] < N) add_edge(last_mutator[mut], nd.id);
      for (NodeId r : readers_since_mut[mut]) {
        if (r != nd.id) add_edge(r, nd.id);
      }
      readers_since_mut[mut].clear();
      last_mutator[mut] = nd.id;
    }
  }

  std::vector<uint64_t> tbytes(T, 0);
  for (size_t i = 0; i < T; ++i) {
    if (g.tensors[i].kind == TensorKind::Temp && g.tensors[i].alias_of == kInvalidTensor) {
      tbytes[i] = align_up(shape_numel(g.tensors[i].shape) * dtype_bytes(g.tensors[i].dtype), 64);
    }
  }

  std::vector<int> rem_uses(T, 0);
  for (size_t t = 0; t < T; ++t) rem_uses[t] = static_cast<int>(consumers[t].size());

  std::vector<NodeId> ready;
  for (size_t i = 0; i < N; ++i) {
    if (indeg[i] == 0) ready.push_back(static_cast<NodeId>(i));
  }

  std::vector<NodeId> order;
  order.reserve(N);

  while (!ready.empty()) {
    auto score = [&](NodeId id) -> int64_t {
      const auto& nd = g.nodes[id];
      int64_t alloc = 0;
      for (TensorId out : nd.outputs) alloc += static_cast<int64_t>(tbytes[root(out)]);
      int64_t freed = 0;
      for (TensorId in : nd.inputs) {
        if (rem_uses[root(in)] == 1) freed += static_cast<int64_t>(tbytes[root(in)]);
      }
      int64_t delta = alloc - freed;
      if (!nd.mutates.empty()) delta -= 1024;
      return delta;
    };

    auto best_it = std::min_element(ready.begin(), ready.end(), [&](NodeId a, NodeId b) {
      int64_t sa = score(a), sb = score(b);
      if (sa != sb) return sa < sb;
      return a < b;
    });
    NodeId cur = *best_it;
    ready.erase(best_it);
    order.push_back(cur);

    for (TensorId in : g.nodes[cur].inputs) rem_uses[root(in)]--;
    for (NodeId nxt : adj[cur]) {
      if (--indeg[nxt] == 0) ready.push_back(nxt);
    }
  }

  return order;
}

}  // namespace tileir
