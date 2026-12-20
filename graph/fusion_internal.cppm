export module tileir.graph.fusion_internal;

import std;
export import tileir.core;
export import tileir.ir;
export import tileir.graph.core;

export namespace tileir::fusion_detail {

inline constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

enum class BcastKind : uint8_t {
  Invalid = 0,
  SameShape,
  BroadcastLastDim,  // [0, ..., 0, 1] -> [1, TN]
  BroadcastRowDim,   // [1, 0] -> [TM, 1] or scalar at row idx(0)
  BroadcastScalar,   // [0, ..., 0] -> {1}
};

struct GlobalParamInfo {
  std::vector<uint32_t> in_params;
  std::vector<uint32_t> out_params;
  std::vector<uint32_t> mut_params;
  std::vector<uint32_t> local_params;
};

struct PointwiseInfo {
  bool valid = false;
  OpId map_oid = kInvalidOp;
  OpId store_oid = kInvalidOp;
  std::vector<BcastKind> param_bcast;  // per ir.params
};

struct OpSite {
  OpId oid = kInvalidOp;
  RegionId region = kInvalidRegion;
};

// Shared IR/Graph utilities (implemented in graph/fusion.cpp)
GlobalParamInfo map_node_params(const GraphNode& nd);
void remap_param_indices(KernelIR& ir, const std::vector<uint32_t>& old_to_new);
int32_t merge_uniform(GraphNode& dst, const Graph& g, int32_t global_uid);
OpId get_single_top_map(const KernelIR& ir);
bool grids_match(const GraphNode& p, const MapOp& pm, const GraphNode& c, const MapOp& cm);
bool param_has_load_or_atomic(const KernelIR& ir, uint32_t pidx);
bool is_pure_storage_cast(const GraphNode& nd);
BcastKind classify_load_bcast(const Strides& ld_st, const Strides& st_st);
PointwiseInfo analyze_pointwise_kernel(const GraphNode& nd);
std::vector<OpSite> find_stores_to_param(const KernelIR& ir, uint32_t out_param);
std::vector<OpSite> find_loads_from_param(const KernelIR& ir, uint32_t in_param);
Shape broadcast_tile_shape(const Shape& a, const Shape& b);
bool creates_cycle_on_merge(const Graph& g, const std::vector<uint8_t>& alive,
                            NodeId prod_id, NodeId cons_id);
bool consumer_reads_other_p_output(const Graph& g, const GraphNode& p, const GraphNode& c,
                                   TensorId fused_root);
bool is_1d_grid_identity_offset(const KernelIR& ir, const MapOp& m, ValId off_val);
bool scalar_store_is_grid_identity(const KernelIR& ir, const MapOp& pm,
                                   const StoreOp& pst, Strides& out_equiv_strides);
void replace_val_uses_in_ir(KernelIR& ir, ValId old_v, ValId new_v);

// Merge consumer C's interface into producer P (supporting single- or multi-output P & C).
// If `keep_p_out` is false, P's output at `p_out_slot` is replaced by C.outputs[0] (and extra
// outputs of C are appended). If `keep_p_out` is true, P's output at `p_out_slot` is preserved
// and all of C.outputs are appended to P.outputs.
std::vector<uint32_t> merge_consumer_into_producer(GraphNode& p, const GraphNode& c,
                                                   const Graph& g, uint32_t consumed_c_param,
                                                   size_t p_out_slot, bool keep_p_out,
                                                   std::span<const uint8_t> skip_inputs = {});

// Merge producer P's inputs into consumer C, removing `consumed_c_param` from C.
// Returns p_to_c_param[p_param] -> c_param.
std::vector<uint32_t> merge_producer_into_consumer(GraphNode& c, const GraphNode& p,
                                                   const Graph& g, uint32_t consumed_c_param);

void clone_region_ops(KernelIR& p_ir, const KernelIR& c_ir,
                      GraphNode& p_node, const GraphNode& c_node, const Graph& g,
                      RegionId src_reg, RegionId dst_reg,
                      const std::vector<uint32_t>& c_to_p_param,
                      uint32_t consumed_c_param, ValId consumed_replacement,
                      std::vector<ValId>& val_map,
                      std::vector<OpId>& out_ops);

// Primitive 2 (graph/fusion_inline.cpp): Bidirectional Pointwise Site Inlining
bool try_inline_pointwise_epilogue(Graph& g, GraphNode& p, const GraphNode& c,
                                   uint32_t consumed_c_param, size_t p_out_slot,
                                   TensorId root_tid, bool keep_p_out);
bool try_inline_pointwise_prologue(Graph& g, const GraphNode& p, GraphNode& c,
                                   uint32_t consumed_c_param, TensorId root_tid);

// Primitive 3 (graph/fusion_grid.cpp): Outer-Grid Aligned & Loop-Folded Merging
bool try_merge_same_grid(Graph& g, GraphNode& p, const GraphNode& c,
                         uint32_t consumed_c_param, size_t p_out_slot, bool keep_p_out);
bool try_merge_row_to_2d_fold(Graph& g, GraphNode& p, const GraphNode& c,
                              uint32_t consumed_c_param, size_t p_out_slot, bool keep_p_out);

// Primitive 4 (graph/fusion_loop_fuse.cpp + graph/fusion_online_reduce.cpp):
// Generic same-domain row-loop fusion, neutral-pad abstract evaluation & online (Max, Sum) fusion.
bool same_coord_origin(const KernelIR& ir, ValId a, ValId b) noexcept;
bool try_merge_row_reduces(Graph& g, GraphNode& p, const GraphNode& c,
                           uint32_t consumed_c_param, size_t p_out_slot, bool keep_p_out);
bool try_merge_same_row_map_kernels(Graph& g, GraphNode& p, const GraphNode& c,
                                    uint32_t consumed_c_param, size_t p_out_slot, bool keep_p_out);
bool try_merge_online_max_sum_in_kernel(KernelIR& ir);
bool consumer_reads_other_p_output_only_row_bcast(const Graph& g, const GraphNode& p,
                                                  const GraphNode& c, TensorId fused_root);

}  // namespace tileir::fusion_detail
