export module tileir.graph.scheduler;

import std;
export import tileir.graph.core;

export namespace tileir {

// Computes a peak-memory-minimizing topological order (hoisting state updates early).
std::vector<NodeId> schedule_min_peak_memory(const Graph& g);

}  // namespace tileir
