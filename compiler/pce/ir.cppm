module;
#include "tilefusion/common/types.hpp"

export module tilefusion.pce.ir;
import std;
export import tilefusion.pce.view;

export namespace tilefusion::pce {

using tilefusion::DType;

struct Span {
  std::size_t offset = 0;
  std::size_t length = 0;
  std::size_t line = 1;
  std::size_t col = 1;
  bool operator==(const Span&) const = default;
};

struct Issue {
  std::string code;
  std::string message;
  Span span{};
  bool operator==(const Issue&) const = default;
};

struct Diagnostic : std::invalid_argument {
  std::string code;
  Span span{};
  Diagnostic(std::string id, const std::string& message, Span loc = {})
      : std::invalid_argument(id + ": " + message), code(std::move(id)), span(loc) {}
};

enum class Role { parallel, reduction, full_axis };

struct TileParam {
  std::string name;
  std::string axis;
  Role role;
  bool operator==(const TileParam&) const = default;
};

// Declarations and chosen sizes are independent inputs. Neither substitutes for the other.
struct Options {
  std::vector<TileParam> params;
  std::map<std::string, std::int64_t> tile_sizes;
  std::size_t split_k = 1;
  std::optional<std::size_t> max_onchip_bytes;
  bool supports_dot = true;
  bool allow_mixed_precision = false;
  std::map<std::string, std::size_t> full_axes;  // Specializations of whole tensor axes.
  std::map<std::string, double> scalars;         // constexpr[f32] values, narrowed when bound in L2.
  std::map<std::string, View> views;             // Structured virtual tensor views bound by tensor name.
};

// Symbolic tile extent: constant `num` when `param` is empty, otherwise `param * num / den`.
struct SymExtent {
  std::string param;
  std::size_t num = 1;
  std::size_t den = 1;

  bool operator==(const SymExtent&) const = default;
  bool is_one() const { return param.empty() && num == 1 && den == 1; }
  bool is_const() const { return param.empty() && den == 1; }

  static SymExtent literal(std::size_t n) { return {"", n, 1}; }
  static SymExtent symbol(std::string name, std::size_t num = 1, std::size_t den = 1) {
    const auto g = std::gcd(num, den);
    return {std::move(name), num / g, den / g};
  }
  SymExtent half() const {
    if (param.empty()) return {"", num, den * 2};
    const auto g = std::gcd(num, den * 2);
    return {param, num / g, (den * 2) / g};
  }
  std::optional<SymExtent> sum(const SymExtent& other) const {
    if (param != other.param) return std::nullopt;
    const auto l = std::lcm(den, other.den);
    const auto n = num * (l / den) + other.num * (l / other.den);
    const auto g = std::gcd(n, l);
    return SymExtent{param, n / g, l / g};
  }
};

// Symbolic equality constraint inferred from payload ops (e.g. BH == BN / 2) and checked at specialize.
struct SymEq {
  SymExtent lhs;
  SymExtent rhs;
  bool operator==(const SymEq&) const = default;
};

template <class Extent>
using ShapeT = std::array<Extent, 2>;

template <class Extent>
struct TileT {
  ShapeT<Extent> shape;
  DType dtype;
  bool operator==(const TileT&) const = default;
};

// L2: local SSA numbers start with parameters, then one result per operation.
// `scalar_param` exists only in SymbolicProgram and is folded to `literal` by specialize().
enum class Op {
  add, sub, mul, div, row_sum, dot, literal, dim_extent, scalar_param, cast,
  exp, log, sqrt, rsqrt, silu, row_max, transpose, left_half, right_half, concat, ge, lt, select
};

template <class Extent>
struct InstructionT {
  Op op;
  std::vector<std::size_t> args;
  TileT<Extent> type;
  float literal = 0;
  std::string dim;  // Axis name for Op::dim_extent, or scalar name for Op::scalar_param.
};

template <class Extent>
struct PayloadT {
  std::string name;
  std::vector<TileT<Extent>> params;
  std::vector<InstructionT<Extent>> ops;
  std::vector<std::size_t> results;
  std::vector<TileT<Extent>> result_types;
};

// L1: map coordinates in grid order, followed by the reduction coordinate inside
// the step only. A missing coordinate denotes the literal offset zero.
using Offsets = std::array<std::optional<std::size_t>, 2>;

struct Tensor {
  std::string name;
  std::array<std::string, 2> shape;  // Symbolic axes or the singleton "1".
  DType dtype;
};

template <class Extent>
struct SliceT {
  std::size_t tensor;
  Offsets offsets;
  TileT<Extent> type;
  float pad = 0;
  View view{};
  bool viewed = false;
};

template <class Extent>
struct CoordT {
  std::optional<std::size_t> coord;  // Absolute start, or zero on a full axis.
  TileT<Extent> type;
};

struct Call {
  std::size_t payload;
  std::vector<std::size_t> args;
};

// Block-local SSA:
// - prologue starts at slot 0 (producing P slots).
// - reduce->step starts with prologue slots [0..P-1] then state slots [P..P+S-1].
// - body starts with prologue slots [0..P-1] then final reduced state slots [P..P+S-1].
template <class Extent>
struct BlockT {
  std::vector<std::variant<SliceT<Extent>, Call, CoordT<Extent>>> bindings;
  std::vector<std::size_t> results;
};

template <class Extent>
struct AxisT {
  std::string dim;
  Extent step;
};

template <class Extent>
struct InitTileT {
  TileT<Extent> tile;
  float value = 0.0f;
};

template <class Extent>
struct BoundT {
  std::size_t coord;   // Grid coordinate index.
  Extent step_offset;  // 0 for lower=m, grid[m].step for upper=min(K, m + BM).
};

template <class Extent>
struct ReduceT {
  AxisT<Extent> axis;
  std::vector<InitTileT<Extent>> inits;
  BlockT<Extent> step;
  bool associative = false;
  bool commutative = false;
  std::optional<std::size_t> combine;
  std::optional<BoundT<Extent>> lower;
  std::optional<BoundT<Extent>> upper;
};

struct Store {
  Offsets offsets;
  std::size_t value;
  bool batched = false;
};

template <class Extent>
struct ProgramT {
  std::string name;
  std::vector<Tensor> tensors;  // Inputs, then one output per store in declaration order.
  std::vector<PayloadT<Extent>> payloads;
  std::vector<AxisT<Extent>> grid;
  BlockT<Extent> prologue;
  std::optional<ReduceT<Extent>> reduce;
  BlockT<Extent> body;
  std::vector<Store> stores;
  std::map<std::string, std::size_t> full_axes;
  // Symbolic metadata (populated on SymbolicProgram; drives CostModel, passes, and specialize).
  std::vector<TileParam> tile_params;
  std::vector<std::string> scalar_params;
  std::vector<std::string> view_tensors;
  std::vector<SymEq> constraints;
};

using Shape = ShapeT<std::size_t>;
using Tile = TileT<std::size_t>;
using Instruction = InstructionT<std::size_t>;
using Payload = PayloadT<std::size_t>;
using Slice = SliceT<std::size_t>;
using Coord = CoordT<std::size_t>;
using Block = BlockT<std::size_t>;
using Axis = AxisT<std::size_t>;
using InitTile = InitTileT<std::size_t>;
using Bound = BoundT<std::size_t>;
using Reduce = ReduceT<std::size_t>;
using Program = ProgramT<std::size_t>;

using SymShape = ShapeT<SymExtent>;
using SymTile = TileT<SymExtent>;
using SymInstruction = InstructionT<SymExtent>;
using SymPayload = PayloadT<SymExtent>;
using SymSlice = SliceT<SymExtent>;
using SymCoord = CoordT<SymExtent>;
using SymBlock = BlockT<SymExtent>;
using SymAxis = AxisT<SymExtent>;
using SymInitTile = InitTileT<SymExtent>;
using SymBound = BoundT<SymExtent>;
using SymReduce = ReduceT<SymExtent>;
using SymbolicProgram = ProgramT<SymExtent>;

class Kernel {
 public:
  [[nodiscard]] const Program& program() const & { return program_; }

 private:
  friend Kernel specialize(const SymbolicProgram&, const Options&);
  explicit Kernel(Program program) : program_(std::move(program)) {}
  Program program_;
};

// Re-verify symbolic invariants (e.g. after compute-folding or fusion passes).
void verify_symbolic(SymbolicProgram& program);
// Bind concrete tile sizes, scalars, and views onto a verified SymbolicProgram.
[[nodiscard]] Kernel specialize(const SymbolicProgram& program, const Options& options);

}  // namespace tilefusion::pce
