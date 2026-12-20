module tileir.backend.cuda_ptx.ir;

import std;

namespace tileir::cuda {
namespace {

class SmemAllocPass final : public IGpuPass {
 public:
  std::string_view name() const noexcept override { return "gpu-smem-alloc"; }

  Result<bool> run(GpuIR& ir, const HardwareSpec& /*hw*/, const GpuArchDesc& arch) override {
    struct LiveRange {
      GpuOpId alloc_oid = kInvalidGpuOp;
      GpuValId alloc_val = kInvalidGpuVal;
      uint32_t first_use = std::numeric_limits<uint32_t>::max();
      uint32_t last_use = 0;
      uint64_t total_bytes = 0;
      uint32_t alignment = 128;
      uint64_t assigned_offset = 0;
    };

    std::vector<LiveRange> allocs;
    std::vector<int32_t> val_to_alloc(ir.values.size(), -1);
    std::vector<int32_t> view_to_alloc(ir.values.size(), -1);

    for (GpuOpId oid = 0; oid < ir.ops.size(); ++oid) {
      const GpuOp& op = ir.ops[oid];
      if (op.erased || !op.is<GpuSmemAllocOp>()) continue;
      auto& sa = ir.ops[oid].as<GpuSmemAllocOp>();
      sa.alignment = std::max(16u, sa.alignment);
      const uint32_t rows = sa.tile_shape.size() >= 1 ? static_cast<uint32_t>(std::max(1, sa.tile_shape[0])) : 1u;
      const uint64_t raw_stage = static_cast<uint64_t>(rows) * sa.layout.row_stride_elems * sa.layout.elem_bytes;
      sa.bytes_per_stage = align_up(raw_stage, sa.alignment);
      const uint64_t total = sa.bytes_per_stage * std::max(1u, sa.stage_count);
      const int32_t idx = static_cast<int32_t>(allocs.size());
      allocs.push_back(LiveRange{oid, sa.output, std::numeric_limits<uint32_t>::max(), 0,
                                 total, sa.alignment, 0});
      if (sa.output < val_to_alloc.size()) val_to_alloc[sa.output] = idx;
    }

    if (allocs.empty()) {
      // Reserve minimal scratch for block-level warp-shuffle reductions if needed.
      uint32_t red_smem = ir.has_reduce ? (ir.num_warps * 4u * 4u) : 0u;
      red_smem = static_cast<uint32_t>(align_up(red_smem, 16));
      bool changed = (ir.dynamic_smem_bytes != red_smem);
      ir.dynamic_smem_bytes = red_smem;
      ir.needs_extended_smem = (red_smem > arch.max_default_smem_bytes);
      return changed;
    }

    // Walk execution order and compute conservative liveness intervals.
    uint32_t seq = 0;
    auto mark = [&](int32_t aidx, uint32_t pos) {
      if (aidx < 0) return;
      allocs[aidx].first_use = std::min(allocs[aidx].first_use, pos);
      allocs[aidx].last_use = std::max(allocs[aidx].last_use, pos);
    };

    auto scan = [&](auto& self, GpuRegId rid) -> void {
      for (GpuOpId oid : ir.regions[rid].ops) {
        const GpuOp& op = ir.ops[oid];
        if (op.erased) continue;
        const uint32_t cur = ++seq;
        if (op.is<GpuSmemViewOp>()) {
          const auto& vw = op.as<GpuSmemViewOp>();
          int32_t aidx = (vw.alloc < val_to_alloc.size()) ? val_to_alloc[vw.alloc] : -1;
          if (vw.output < view_to_alloc.size()) view_to_alloc[vw.output] = aidx;
          mark(aidx, cur);
        } else if (op.is<GpuSmemLoadOp>()) {
          const GpuValId v = op.as<GpuSmemLoadOp>().view;
          mark(v < view_to_alloc.size() ? view_to_alloc[v] : -1, cur);
        } else if (op.is<GpuSmemStoreOp>()) {
          const GpuValId v = op.as<GpuSmemStoreOp>().view;
          mark(v < view_to_alloc.size() ? view_to_alloc[v] : -1, cur);
        } else if (op.is<GpuAsyncCopyOp>()) {
          const GpuValId v = op.as<GpuAsyncCopyOp>().smem_view;
          mark(v < view_to_alloc.size() ? view_to_alloc[v] : -1, cur);
        } else if (op.is<GpuForOp>()) {
          const uint32_t loop_begin = cur;
          self(self, op.as<GpuForOp>().body);
          const uint32_t loop_end = seq;
          for (auto& lr : allocs) {
            if (lr.first_use >= loop_begin && lr.first_use <= loop_end) {
              lr.last_use = std::max(lr.last_use, loop_end);
            }
          }
        } else if (op.is<GpuIfOp>()) {
          self(self, op.as<GpuIfOp>().then_body);
          if (op.as<GpuIfOp>().else_body != kInvalidGpuReg) {
            self(self, op.as<GpuIfOp>().else_body);
          }
        }
      }
    };
    scan(scan, ir.root_region);

    // Greedy first-fit interval coloring (128B aligned).
    std::vector<size_t> order(allocs.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return allocs[a].first_use < allocs[b].first_use;
    });

    struct Placed { uint64_t begin, end, last_use; };
    std::vector<Placed> placed;
    uint64_t peak = 0;

    for (size_t idx : order) {
      LiveRange& lr = allocs[idx];
      if (lr.last_use < lr.first_use) {
        lr.assigned_offset = 0;
        continue;
      }
      uint64_t off = 0;
      bool fit = false;
      while (!fit) {
        off = align_up(off, lr.alignment);
        fit = true;
        for (const auto& p : placed) {
          // p.begin/p.end store byte range; p.last_use stores interval end time.
          // Since sorted by first_use, overlap iff p.last_use >= lr.first_use.
          if (p.last_use >= lr.first_use) {
            const uint64_t my_end = off + lr.total_bytes;
            if (off < p.end && my_end > p.begin) {
              off = p.end;
              fit = false;
              break;
            }
          }
        }
      }
      lr.assigned_offset = off;
      placed.push_back(Placed{off, off + lr.total_bytes, lr.last_use});
      peak = std::max(peak, off + lr.total_bytes);
    }

    if (ir.has_reduce) {
      peak = align_up(peak, 16) + static_cast<uint64_t>(ir.num_warps) * 16ull;
    }
    peak = align_up(peak, 16);

    if (peak > arch.max_optin_smem_bytes) {
      return make_error(
          ErrorCode::BackendError,
          std::format("Kernel '{}' requires {} B SMEM, exceeding {} limit ({} B)",
                      ir.name, peak, arch.target_str, arch.max_optin_smem_bytes));
    }

    bool changed = (ir.dynamic_smem_bytes != peak);
    for (const auto& lr : allocs) {
      auto& sa = ir.ops[lr.alloc_oid].as<GpuSmemAllocOp>();
      if (sa.offset_bytes != lr.assigned_offset) {
        sa.offset_bytes = lr.assigned_offset;
        changed = true;
      }
    }
    ir.dynamic_smem_bytes = static_cast<uint32_t>(peak);
    ir.needs_extended_smem = (peak > arch.max_default_smem_bytes);
    return changed;
  }
};

}  // namespace

std::unique_ptr<IGpuPass> make_gpu_smem_alloc_pass() {
  return std::make_unique<SmemAllocPass>();
}

}  // namespace tileir::cuda
