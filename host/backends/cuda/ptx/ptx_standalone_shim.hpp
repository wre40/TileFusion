#pragma once

// Offline standalone shim ONLY for g++ + ptxas verification without C++23 modules.
// Never included in CMake tilefusion_host builds (which include internal/backend_iface.hpp).
#include "../../../../common/include/tilefusion/common/hardware_profile.hpp"
#include "../../../../common/include/tilefusion/common/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace tilefusion::pce {

using tilefusion::DType;
struct AxisMode { std::int64_t size = 1; std::int64_t stride = 0; };
struct StridedView {
  static constexpr std::size_t kMaxModes = 8;
  std::array<AxisMode, kMaxModes> modes{};
  std::uint8_t n_batch = 0, n_row = 0, n_col = 0;
  bool coupled_rc = false, contiguous_plane = false, dense_batch = false;
  std::int64_t source_span = 0;
  [[nodiscard]] std::span<const AxisMode> batch_modes() const noexcept { return {modes.data(), n_batch}; }
  [[nodiscard]] std::span<const AxisMode> row_modes() const noexcept { return {modes.data() + n_batch, n_row}; }
  [[nodiscard]] std::span<const AxisMode> col_modes() const noexcept { return {modes.data() + n_batch + n_row, n_col}; }
  [[nodiscard]] bool has_batch() const noexcept { return dense_batch || n_batch > 0; }
};
struct WindowView {};
struct Untile2dView {};
using View = std::variant<std::monostate, StridedView, WindowView, Untile2dView>;

using Shape = std::array<std::size_t, 2>;
using Offsets = std::array<std::optional<std::size_t>, 2>;
struct Tile { Shape shape{1, 1}; DType dtype = DType::f32; };
enum class Op {
  add, sub, mul, div, row_sum, dot, literal, dim_extent, scalar_param, cast,
  exp, log, sqrt, rsqrt, silu, row_max, transpose, left_half, right_half, concat, ge, lt, select
};
struct Instruction { Op op; std::vector<std::size_t> args; Tile type; float literal = 0; std::string dim; };
struct Payload {
  std::string name; std::vector<Tile> params; std::vector<Instruction> ops;
  std::vector<std::size_t> results; std::vector<Tile> result_types;
};
struct Tensor { std::string name; std::array<std::string, 2> shape; DType dtype = DType::f16; };
struct Slice { std::size_t tensor = 0; Offsets offsets{}; Tile type; float pad = 0; View view{}; bool viewed = false; };
struct Coord { std::optional<std::size_t> coord; Tile type; };
struct Call { std::size_t payload = 0; std::vector<std::size_t> args; };
struct Block { std::vector<std::variant<Slice, Call, Coord>> bindings; std::vector<std::size_t> results; };
struct Axis { std::string dim; std::size_t step = 1; };
struct InitTile { Tile tile; float value = 0; };
struct Bound { std::size_t coord = 0; std::size_t step_offset = 0; };
struct Reduce {
  Axis axis; std::vector<InitTile> inits; Block step;
  bool associative = false, commutative = false;
  std::optional<std::size_t> combine;
  std::optional<Bound> lower, upper;
};
struct Store { Offsets offsets{}; std::size_t value = 0; bool batched = false; };
struct Program {
  std::string name; std::vector<Tensor> tensors; std::vector<Payload> payloads;
  std::vector<Axis> grid; Block prologue; std::optional<Reduce> reduce;
  Block body; std::vector<Store> stores; std::map<std::string, std::size_t> full_axes;
};
struct Kernel {
  Program program_;
  const Program& program() const& { return program_; }
};

}  // namespace tilefusion::pce

namespace tilefusion {

struct ProblemShape { std::size_t m = 1, n = 1, k = 1, batch = 1, view_inner_align = 0; };
struct ScheduleConfig {
  std::size_t bm = 1, bn = 1, bk = 1;
  std::size_t num_warps = 4, num_stages = 1, split_k = 1, l2_swizzle_group_m = 1;
};
struct ScheduledKernel { pce::Kernel kernel; ScheduleConfig schedule; ProblemShape shape; };

}  // namespace tilefusion
