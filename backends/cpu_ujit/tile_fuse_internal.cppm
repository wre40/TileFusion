module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

export module tileir.backend.cpu_ujit:tile_fuse_internal;

import std;
import :internal;

namespace x86 = asmjit::x86;
namespace ujit = asmjit::ujit;

export namespace tileir::ujit_detail {

inline std::pair<int32_t, int32_t> fuse_tile_dims(const Shape& sh) {
  if (sh.size() >= 2) return {sh[0], sh[1]};
  return {1, static_cast<int32_t>(shape_numel(sh))};
}

inline void fuse_comb_v_f32(ujit::UniCompiler& simd, ReduceOp rop, ujit::Vec d,
                            const ujit::Vec& a, const ujit::Vec& b) {
  if (rop == ReduceOp::Sum) simd.v_add_f32(d, a, b);
  else simd.v_max_f32(d, a, b);
}

inline void fuse_comb_s_f32(ujit::UniCompiler& simd, ReduceOp rop, ujit::Vec d,
                            const ujit::Vec& a, const ujit::Vec& b) {
  if (rop == ReduceOp::Sum) simd.s_add_f32(d, a, b);
  else simd.s_max_f32(d, a, b);
}

inline float fuse_reduce_identity_f32(ReduceOp rop) {
  return (rop == ReduceOp::Sum) ? 0.0f : -std::numeric_limits<float>::infinity();
}

inline void fuse_fold_vaccs(ujit::UniCompiler& simd, ReduceOp rop, SmallVec<ujit::Vec, 4>& vaccs) {
  if (vaccs.size() >= 4) {
    fuse_comb_v_f32(simd, rop, vaccs[0], vaccs[0], vaccs[2]);
    fuse_comb_v_f32(simd, rop, vaccs[1], vaccs[1], vaccs[3]);
    fuse_comb_v_f32(simd, rop, vaccs[0], vaccs[0], vaccs[1]);
  } else if (vaccs.size() == 3) {
    fuse_comb_v_f32(simd, rop, vaccs[0], vaccs[0], vaccs[2]);
    fuse_comb_v_f32(simd, rop, vaccs[0], vaccs[0], vaccs[1]);
  } else if (vaccs.size() == 2) {
    fuse_comb_v_f32(simd, rop, vaccs[0], vaccs[0], vaccs[1]);
  }
}

struct VerticalRedPromo {
  size_t iter_idx = 0;
  ValId iter_val = kInvalidVal;
  ValId init_val = kInvalidVal;
  OpId reduce_oid = kInvalidOp;
  OpId combine_oid = kInvalidOp;
  ReduceOp rop = ReduceOp::Sum;
  int32_t tn = 0;
  int32_t acc_ways = 1;
  bool has_scalar_tail = false;
  SmallVec<ujit::Vec, 4> vaccs{};
  ujit::Vec sacc{};
};

struct StaticTailMask {
  bool active = false;
  int32_t rem = 0;
  x86::KReg k_rem{};
  ujit::Vec ymm_mask{};
};

struct TileCluster {
  int32_t TM = 0;
  int32_t TN = 0;
  std::vector<OpId> pre_scalar_ops;
  std::vector<OpId> tile_ops;
  std::vector<ValId> escaping_tiles;
  bool has_promoted_reduce = false;
};

struct PlanItem {
  bool is_cluster = false;
  OpId single_oid = kInvalidOp;
  size_t cluster_idx = 0;
};

struct RegionTilePlan {
  std::vector<TileCluster> clusters;
  std::vector<PlanItem> items;
  bool has_any_cluster = false;
};

struct MemOpState {
  OpId oid = kInvalidOp;
  bool is_load = true;
  bool has_bounds = false;
  bool nonneg_coords = false;
  uint32_t param_idx = 0;
  int32_t sr = 0;
  DType sdt = DType::F32;
  x86::Gp base{};
  x86::Gp off0{};
  x86::Gp row_off{};
  x86::Gp cr{}, cc_g{}, br{}, bc{};
  ujit::Vec pad_v{};
  ujit::Vec pad_s{};
};

// tile_fuse_plan.cpp
int32_t fuse_estimate_cluster_peak_live(const KernelIR& ir, const TileCluster& cl);
int32_t fuse_choose_acc_ways(const EmitCtx& ctx, int32_t tn, int32_t peak_live);
RegionTilePlan fuse_analyze_region_tile_clusters(
    const EmitCtx& ctx, RegionId rid, const std::vector<VerticalRedPromo>* promos);
std::vector<VerticalRedPromo> fuse_analyze_for_vertical_reductions(
    const EmitCtx& ctx, const ForOp& op);
std::pair<std::vector<ujit::Vec>, int32_t> fuse_hoist_for_tile_consts(
    EmitCtx& ctx, const ForOp& op, const RegionTilePlan& plan,
    const std::vector<ujit::Vec>& vregs);

// tile_fuse_mem.cpp
StaticTailMask fuse_make_static_tail_mask(EmitCtx& ctx, int32_t rem);
ujit::Vec fuse_mask_reduce_lanes(EmitCtx& ctx, ReduceOp rop, const ujit::Vec& v,
                                 const StaticTailMask& tm);
ujit::Vec fuse_emit_boundary_chunk_load(EmitCtx& ctx, const MemOpState& ms,
                                        x86::Gp r_gp, x86::Gp c_gp, int32_t c_const,
                                        bool is_vec, x86::Gp scratch_ptr);
void fuse_emit_boundary_chunk_store(EmitCtx& ctx, const MemOpState& ms, const ujit::Vec& val,
                                    x86::Gp r_gp, x86::Gp c_gp, int32_t c_const,
                                    bool is_vec, x86::Gp scratch_ptr);

}  // namespace tileir::ujit_detail
