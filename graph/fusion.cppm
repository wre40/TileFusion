export module tileir.graph.fusion;

import std;
export import tileir.graph.core;

export namespace tileir {

// General-purpose, op-agnostic Graph fusion pass with Phase-Ordered CostModel gating:
//   Phase 1 (unconditional canonicalization):
//     Primitive 1: Storage-dtype cast absorption (widening forward, narrowing backward)
//   Phase 2 (fusion with FlowTrace + CostModel gating on trade-off transforms):
//     Primitive 2: Bidirectional pointwise site inlining (Epilogue + Prologue)
//     Primitive 3: Outer-grid aligned merge + cost-gated Row-to-2D Loop-Fold & Multi-Output
Graph fuse_graph(const Graph& g, const HardwareSpec& hw = HardwareSpec::default_cpu());

}  // namespace tileir
