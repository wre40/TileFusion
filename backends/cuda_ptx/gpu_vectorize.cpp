module tileir.backend.cuda_ptx.ir;

import std;

namespace tileir::cuda {
namespace {

bool is_row_aligned_f32_tile_mem(const GpuIR& ir, uint32_t param_idx, DType val_dt,
                                 const Shape& tile_sh, const Strides& strides,
                                 GpuValId offset_v, GpuValId mask_v,
                                 int32_t sbr, int32_t sbc) noexcept {
  if (mask_v != kInvalidGpuVal || offset_v != kInvalidGpuVal) return false;
  if (tile_sh.size() != 2 || tile_sh[0] != 1) return false;
  if (param_idx >= ir.params.size() || ir.params[param_idx].storage_dtype != DType::F32 ||
      val_dt != DType::F32) {
    return false;
  }
  const int32_t sr = strides.size() > 0 ? strides[0] : 0;
  const int32_t sc = strides.size() > 1 ? strides[1] : 1;
  if (sc != 1 || (sr != 0 && (sr < 0 || (sr % 4) != 0))) return false;
  return sbr < 0 && sbc < 0;
}

bool can_vectorize_coop_loop(const GpuIR& ir, const GpuForOp& f) noexcept {
  if (!f.coop_stride || f.lb != 0 || f.ub_val != kInvalidGpuVal || f.ub <= 0 || (f.ub % 4) != 0) {
    return false;
  }
  if (f.iter_args.size() > 2) return false;
  bool saw_vec_mem = false;
  for (GpuOpId boid : ir.regions[f.body].ops) {
    const GpuOp& bop = ir.ops[boid];
    if (bop.erased) continue;
    if (bop.is<GpuForOp>() || bop.is<GpuIfOp>() || bop.is<GpuBlockIdOp>() ||
        bop.is<GpuThreadIdOp>() || bop.is<GpuIntElemOp>() || bop.is<GpuCastOp>()) {
      return false;
    }
    if (bop.is<GpuGlobalLoadOp>()) {
      const auto& gl = bop.as<GpuGlobalLoadOp>();
      if (gl.mask_val != kInvalidGpuVal || gl.offset_val != kInvalidGpuVal) return false;
      if (gl.tile_shape.size() == 2 && gl.tile_shape[0] == 1) {
        if (!is_row_aligned_f32_tile_mem(ir, gl.param_idx, ir.values[gl.output].dtype,
                                         gl.tile_shape, gl.strides, gl.offset_val,
                                         gl.mask_val, gl.static_bound_r, gl.static_bound_c)) {
          return false;
        }
        saw_vec_mem = true;
      }
    } else if (bop.is<GpuGlobalStoreOp>()) {
      const auto& gs = bop.as<GpuGlobalStoreOp>();
      if (!is_row_aligned_f32_tile_mem(ir, gs.param_idx, ir.values[gs.value].dtype,
                                       gs.tile_shape, gs.strides, gs.offset_val,
                                       gs.mask_val, gs.static_bound_r, gs.static_bound_c)) {
        return false;
      }
      saw_vec_mem = true;
    }
  }
  return saw_vec_mem;
}

bool can_vectorize_per_thread_flat_f32(const GpuIR& ir) noexcept {
  if (ir.launch_grid.empty() || spec_has_syms(ir.launch_grid)) return false;
  uint64_t total_pts = 1;
  Strides contig;
  contig.len = ir.launch_grid.size();
  int64_t prod = 1;
  for (int32_t d = static_cast<int32_t>(ir.launch_grid.size()) - 1; d >= 0; --d) {
    contig[d] = static_cast<int32_t>(prod);
    const int32_t ext = std::max<int32_t>(1, ir.launch_grid[d].max_val);
    prod *= ext;
    total_pts *= static_cast<uint64_t>(ext);
  }
  if (total_pts < 4) return false;

  bool saw_mem = false;
  for (GpuOpId oid : ir.regions[ir.root_region].ops) {
    const GpuOp& op = ir.ops[oid];
    if (op.erased) continue;
    if (op.is<GpuConstF32Op>()) {
      continue;
    } else if (op.is<GpuElemOp>()) {
      if (ir.values[op.as<GpuElemOp>().output].dtype != DType::F32) return false;
    } else if (op.is<GpuGlobalLoadOp>()) {
      const auto& gl = op.as<GpuGlobalLoadOp>();
      if (gl.mask_val != kInvalidGpuVal || gl.offset_val != kInvalidGpuVal ||
          gl.coord_r != kInvalidGpuVal || gl.coord_c != kInvalidGpuVal) return false;
      if (!gl.tile_shape.empty() && shape_numel(gl.tile_shape) != 1) return false;
      if (ir.params[gl.param_idx].storage_dtype != DType::F32 ||
          ir.values[gl.output].dtype != DType::F32 || gl.strides != contig) return false;
      saw_mem = true;
    } else if (op.is<GpuGlobalStoreOp>()) {
      const auto& gs = op.as<GpuGlobalStoreOp>();
      if (gs.mask_val != kInvalidGpuVal || gs.offset_val != kInvalidGpuVal ||
          gs.coord_r != kInvalidGpuVal || gs.coord_c != kInvalidGpuVal) return false;
      if (!gs.tile_shape.empty() && shape_numel(gs.tile_shape) != 1) return false;
      if (ir.params[gs.param_idx].storage_dtype != DType::F32 ||
          ir.values[gs.value].dtype != DType::F32 || gs.strides != contig) return false;
      saw_mem = true;
    } else {
      return false;
    }
  }
  return saw_mem;
}

class GpuVectorizePass final : public IGpuPass {
 public:
  std::string_view name() const noexcept override { return "gpu-vectorize"; }

  Result<bool> run(GpuIR& ir, const HardwareSpec& /*hw*/, const GpuArchDesc& /*arch*/) override {
    bool changed = false;
    bool uses_coop = false;
    for (GpuOp& op : ir.ops) {
      if (op.erased || !op.is<GpuForOp>()) continue;
      auto& f = op.as<GpuForOp>();
      if (f.coop_stride) {
        uses_coop = true;
        const uint32_t vw = can_vectorize_coop_loop(ir, f) ? 4u : 1u;
        if (f.vec_width != vw) { f.vec_width = vw; changed = true; }
      }
    }

    const GpuExecMode mode = (ir.has_dot) ? GpuExecMode::TileMma
                             : ((ir.has_reduce || uses_coop) ? GpuExecMode::CoopBlock
                                                             : GpuExecMode::PerThreadGrid);
    if (ir.exec_mode != mode) { ir.exec_mode = mode; changed = true; }

    const uint32_t flat_vw =
        (mode == GpuExecMode::PerThreadGrid && can_vectorize_per_thread_flat_f32(ir)) ? 4u : 1u;
    if (ir.flat_vec_width != flat_vw) { ir.flat_vec_width = flat_vw; changed = true; }

    return changed;
  }
};

}  // namespace

std::unique_ptr<IGpuPass> make_gpu_vectorize_pass() {
  return std::make_unique<GpuVectorizePass>();
}

}  // namespace tileir::cuda
