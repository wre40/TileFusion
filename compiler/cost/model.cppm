module;
#include "tilefusion/common/hardware_profile.hpp"
#include "tilefusion/common/types.hpp"

export module tilefusion.cost;
import std;
import tilefusion.pce;

export namespace tilefusion::common {
using tilefusion::common::HardwareProfile;
using tilefusion::common::HardwareTarget;
using tilefusion::common::PrecisionFlops;
}

export namespace tilefusion {
using tilefusion::DType;
using tilefusion::dtype_bit_width;

struct ProblemShape {
  std::size_t m, n, k = 1, batch = 1, view_inner_align = 0;
};

enum class DimTag : std::uint8_t { one, bm, bn, bk };

struct SymDim {
  DimTag tag = DimTag::one;
  double scale = 1.0;

  constexpr double eval(double bm, double bn, double bk) const {
    switch (tag) {
      case DimTag::one: return scale;
      case DimTag::bm: return bm * scale;
      case DimTag::bn: return bn * scale;
      case DimTag::bk: return bk * scale;
    }
    std::unreachable();
  }
};

struct SymTile {
  SymDim rows, cols;
  double weight = 1.0;

  constexpr double count(double bm, double bn, double bk) const {
    return weight * rows.eval(bm, bn, bk) * cols.eval(bm, bn, bk);
  }
};

struct SymDot {
  SymDim m, k, n;
  bool in_reduce = false;
};

// Schedule-independent cost summary extracted directly from any PCE kernel.
struct CostProfile {
  std::vector<pce::TileParam> params;
  bool has_n_grid = false;
  bool n_full_axis = false;
  bool n_singleton = false;
  bool has_bh = false;
  bool has_reduce = false;
  bool reduce_unit_step = false;
  bool associative = false;
  bool triangular_reduce = false;
  bool has_dot = false;
  bool step_has_index_view = false;
  bool allow_l2_swizzle = false;
  bool allow_split_k = false;
  std::uint32_t outer_row_reduces = 0;
  std::uint32_t step_row_reduces = 0;

  std::vector<SymTile> outer_reads;
  std::vector<SymTile> step_reads;
  std::vector<SymTile> writes;
  std::vector<SymTile> state_tiles;
  std::vector<SymTile> scratch_tiles;
  std::vector<SymTile> outer_vec;
  std::vector<SymTile> step_vec;
  std::vector<SymDot> dots;
};

struct ScheduleConfig {
  std::size_t bm, bn, bk;
  std::size_t num_warps = 1, num_stages = 1, split_k = 1, l2_swizzle_group_m = 1;
  bool operator==(const ScheduleConfig&) const = default;
};

struct PerfEstimate {
  double total_s = 0, launch_s = 0, dot_s = 0, vec_s = 0, mem_s = 0, llc_s = 0, onchip_s = 0;
  double onchip_bytes = 0, dram_bytes = 0, waves = 0;
};

struct Decision {
  ScheduleConfig schedule;
  PerfEstimate estimate;
};

// Extract a symbolic cost profile directly from a SymbolicProgram or template source.
[[nodiscard]] CostProfile analyze_pce(const pce::SymbolicProgram& program);
[[nodiscard]] CostProfile profile_template(std::string_view source);

// Manual comparisons and automatic selection use the same feasibility and timing rules.
[[nodiscard]] Decision evaluate(const CostProfile& profile, ProblemShape shape,
                                const common::HardwareProfile& hw, ScheduleConfig candidate,
                                DType storage = DType::f32);
[[nodiscard]] std::optional<Decision> try_select_schedule(const CostProfile& profile,
                                                          ProblemShape shape,
                                                          const common::HardwareProfile& hw,
                                                          DType storage = DType::f32);
[[nodiscard]] Decision select_schedule(const CostProfile& profile, ProblemShape shape,
                                       const common::HardwareProfile& hw,
                                       DType storage = DType::f32);

}  // namespace tilefusion
