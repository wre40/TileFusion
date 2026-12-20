export module tileir.ir.op;

import std;
export import tileir.core;

export namespace tileir {

using ValId = uint32_t;
using OpId = uint32_t;
using RegionId = uint32_t;
inline constexpr ValId kInvalidVal = std::numeric_limits<uint32_t>::max();
inline constexpr OpId kInvalidOp = std::numeric_limits<uint32_t>::max();
inline constexpr RegionId kInvalidRegion = std::numeric_limits<uint32_t>::max();

struct TileType {
  Shape shape;
  DType dtype = DType::F32;
  DType storage_dtype = DType::F32;
  MemSpace space = MemSpace::Reg;
  LayoutTag layout = LayoutTag::Logical;

  constexpr bool is_tile() const noexcept {
    return shape.size() == 2;
  }
  constexpr bool operator==(const TileType&) const noexcept = default;
};

enum class ElemOp : uint8_t {
  Add = 0, Sub, Mul, Div, Max, Min, Neg, Abs, Sqrt, Floor, CmpGt, CmpLt, CmpEq, Select,
  Fma, Fms, Fnma,
  // Transcendental / SFU primitives (GPU -> hardware SFU, CPU -> LowerMathPass SIMD approx)
  Rsqrt, Exp, Exp2, Log, Log2, Sin, Cos, Tanh, Erf
};

constexpr bool is_transcendental_elem_op(ElemOp op) noexcept {
  switch (op) {
    case ElemOp::Rsqrt:
    case ElemOp::Exp:
    case ElemOp::Exp2:
    case ElemOp::Log:
    case ElemOp::Log2:
    case ElemOp::Sin:
    case ElemOp::Cos:
    case ElemOp::Tanh:
    case ElemOp::Erf:
      return true;
    default:
      return false;
  }
}

constexpr bool is_unary_elem_op(ElemOp op) noexcept {
  return op == ElemOp::Neg || op == ElemOp::Abs || op == ElemOp::Sqrt || op == ElemOp::Floor ||
         is_transcendental_elem_op(op);
}

constexpr bool is_ternary_elem_op(ElemOp op) noexcept {
  return op == ElemOp::Select || op == ElemOp::Fma || op == ElemOp::Fms || op == ElemOp::Fnma;
}

enum class IntOp : uint8_t {
  Add = 0, Sub, Mul, Div, Mod, Shl, Shr, And, Or, Xor, Min, Max,
  CmpLt, CmpLe, CmpGt, CmpGe, CmpEq, Select
};

enum class CastOp : uint8_t {
  FpToSi = 0, FpToSiRound, SiToFp, BitCast
};

enum class ReduceOp : uint8_t { Sum = 0, Max };

enum class AtomicOp : uint8_t { Add = 0, Max, Min, Exch };

enum class OpKind : uint8_t {
  Map = 0, For, Yield, Alloc, Barrier, Index, Load, Store, AtomicRmw,
  ConstF32, ConstI32, Elem, IntElem, Cast, Reduce, Dot
};

// --- Type-safe per-op payload structs (no 30-field god struct) ---

struct MapOp {
  Scope scope = Scope::Logical;
  ShapeSpec grid;
  RegionId body = kInvalidRegion;
};

struct ForOp {
  int32_t lb = 0;
  int32_t ub = 0;
  int32_t step = 1;
  ValId ub_val = kInvalidVal;
  SmallVec<ValId, 4> init_args;
  SmallVec<ValId, 4> iter_args;
  SmallVec<ValId, 4> outputs;
  RegionId body = kInvalidRegion;
};

struct YieldOp {
  SmallVec<ValId, 4> values;
};

struct AllocOp {
  uint32_t param_idx = 0;
};

struct BarrierOp {
  Scope scope = Scope::Block;
};

struct IndexOp {
  int32_t dim_idx = 0;
  ValId output = kInvalidVal;
  int32_t scale = 1;
};

struct LoadOp {
  uint32_t param_idx = 0;
  Shape tile_shape;
  Strides strides;
  ValId offset_val = kInvalidVal;
  ValId coord_r = kInvalidVal;
  ValId coord_c = kInvalidVal;
  ValId bound_r = kInvalidVal;
  ValId bound_c = kInvalidVal;
  ValId mask_val = kInvalidVal;
  ValId pad_val = kInvalidVal;
  ValId output = kInvalidVal;
  bool coord_addr = false;
  int32_t static_bound_r = -1;
  int32_t static_bound_c = -1;
};

struct StoreOp {
  uint32_t param_idx = 0;
  ValId value = kInvalidVal;
  Shape tile_shape;
  Strides strides;
  ValId offset_val = kInvalidVal;
  ValId coord_r = kInvalidVal;
  ValId coord_c = kInvalidVal;
  ValId bound_r = kInvalidVal;
  ValId bound_c = kInvalidVal;
  ValId mask_val = kInvalidVal;
  bool coord_addr = false;
  int32_t static_bound_r = -1;
  int32_t static_bound_c = -1;
};

struct AtomicRmwOp {
  AtomicOp op = AtomicOp::Add;
  uint32_t param_idx = 0;
  ValId offset_val = kInvalidVal;
  ValId value = kInvalidVal;
  ValId mask_val = kInvalidVal;
};

struct ConstF32Op {
  float value = 0.0f;
  int32_t scalar_idx = -1;
  Shape tile_shape;
  ValId output = kInvalidVal;
};

struct ConstI32Op {
  int32_t value = 0;
  int32_t scalar_idx = -1;
  Shape tile_shape;
  ValId output = kInvalidVal;
  int32_t step_r = 0;
  int32_t step_c = 0;
};

struct ElemOpNode {
  ElemOp op = ElemOp::Add;
  SmallVec<ValId, 3> inputs;
  ValId output = kInvalidVal;
};

struct IntElemOpNode {
  IntOp op = IntOp::Add;
  SmallVec<ValId, 3> inputs;
  ValId output = kInvalidVal;
};

struct CastOpNode {
  CastOp op = CastOp::FpToSi;
  ValId input = kInvalidVal;
  ValId output = kInvalidVal;
};

struct ReduceOpNode {
  ReduceOp op = ReduceOp::Sum;
  ValId input = kInvalidVal;
  int32_t axis = -1;  // -1: all, 0: reduce rows -> [1, N], 1: reduce cols -> [M, 1]
  ValId output = kInvalidVal;
};

struct DotOpNode {
  ValId lhs = kInvalidVal;
  ValId rhs = kInvalidVal;
  ValId acc = kInvalidVal;
  bool trans_a = false;
  bool trans_b = false;
  ValId output = kInvalidVal;
};

using OpPayload = std::variant<
    MapOp, ForOp, YieldOp, AllocOp, BarrierOp, IndexOp,
    LoadOp, StoreOp, AtomicRmwOp, ConstF32Op, ConstI32Op,
    ElemOpNode, IntElemOpNode, CastOpNode, ReduceOpNode, DotOpNode>;

struct Op {
  OpId id = kInvalidOp;
  RegionId parent_region = kInvalidRegion;
  bool erased = false;
  OpPayload payload = ConstF32Op{};

  constexpr OpKind kind() const noexcept {
    return static_cast<OpKind>(payload.index());
  }

  template <typename T>
  bool is() const noexcept {
    return std::holds_alternative<T>(payload);
  }

  template <typename T>
  T& as() {
    return std::get<T>(payload);
  }

  template <typename T>
  const T& as() const {
    return std::get<T>(payload);
  }
};

// Generic operand & result visitors (powering DefUse, Rewriter, Verifier, Passes)
template <typename Fn>
void for_each_use_mut(Op& op, Fn&& fn) {
  auto visit_val = [&](ValId& v) {
    if (v != kInvalidVal) fn(v);
  };
  std::visit([&](auto& p) {
    using T = std::decay_t<decltype(p)>;
    if constexpr (std::is_same_v<T, ForOp>) {
      visit_val(p.ub_val);
      for (ValId& v : p.init_args) visit_val(v);
    } else if constexpr (std::is_same_v<T, YieldOp>) {
      for (ValId& v : p.values) visit_val(v);
    } else if constexpr (std::is_same_v<T, LoadOp>) {
      visit_val(p.offset_val);
      visit_val(p.coord_r);
      visit_val(p.coord_c);
      visit_val(p.bound_r);
      visit_val(p.bound_c);
      visit_val(p.mask_val);
      visit_val(p.pad_val);
    } else if constexpr (std::is_same_v<T, StoreOp>) {
      visit_val(p.value);
      visit_val(p.offset_val);
      visit_val(p.coord_r);
      visit_val(p.coord_c);
      visit_val(p.bound_r);
      visit_val(p.bound_c);
      visit_val(p.mask_val);
    } else if constexpr (std::is_same_v<T, AtomicRmwOp>) {
      visit_val(p.offset_val);
      visit_val(p.value);
      visit_val(p.mask_val);
    } else if constexpr (std::is_same_v<T, ElemOpNode>) {
      for (ValId& v : p.inputs) visit_val(v);
    } else if constexpr (std::is_same_v<T, IntElemOpNode>) {
      for (ValId& v : p.inputs) visit_val(v);
    } else if constexpr (std::is_same_v<T, CastOpNode>) {
      visit_val(p.input);
    } else if constexpr (std::is_same_v<T, ReduceOpNode>) {
      visit_val(p.input);
    } else if constexpr (std::is_same_v<T, DotOpNode>) {
      visit_val(p.lhs);
      visit_val(p.rhs);
      visit_val(p.acc);
    }
  }, op.payload);
}

template <typename Fn>
void for_each_use(const Op& op, Fn&& fn) {
  auto visit_val = [&](ValId v) {
    if (v != kInvalidVal) fn(v);
  };
  std::visit([&](const auto& p) {
    using T = std::decay_t<decltype(p)>;
    if constexpr (std::is_same_v<T, ForOp>) {
      visit_val(p.ub_val);
      for (ValId v : p.init_args) visit_val(v);
    } else if constexpr (std::is_same_v<T, YieldOp>) {
      for (ValId v : p.values) visit_val(v);
    } else if constexpr (std::is_same_v<T, LoadOp>) {
      visit_val(p.offset_val);
      visit_val(p.coord_r);
      visit_val(p.coord_c);
      visit_val(p.bound_r);
      visit_val(p.bound_c);
      visit_val(p.mask_val);
      visit_val(p.pad_val);
    } else if constexpr (std::is_same_v<T, StoreOp>) {
      visit_val(p.value);
      visit_val(p.offset_val);
      visit_val(p.coord_r);
      visit_val(p.coord_c);
      visit_val(p.bound_r);
      visit_val(p.bound_c);
      visit_val(p.mask_val);
    } else if constexpr (std::is_same_v<T, AtomicRmwOp>) {
      visit_val(p.offset_val);
      visit_val(p.value);
      visit_val(p.mask_val);
    } else if constexpr (std::is_same_v<T, ElemOpNode>) {
      for (ValId v : p.inputs) visit_val(v);
    } else if constexpr (std::is_same_v<T, IntElemOpNode>) {
      for (ValId v : p.inputs) visit_val(v);
    } else if constexpr (std::is_same_v<T, CastOpNode>) {
      visit_val(p.input);
    } else if constexpr (std::is_same_v<T, ReduceOpNode>) {
      visit_val(p.input);
    } else if constexpr (std::is_same_v<T, DotOpNode>) {
      visit_val(p.lhs);
      visit_val(p.rhs);
      visit_val(p.acc);
    }
  }, op.payload);
}

template <typename Fn>
void for_each_def(const Op& op, Fn&& fn) {
  auto visit_val = [&](ValId v) {
    if (v != kInvalidVal) fn(v);
  };
  std::visit([&](const auto& p) {
    using T = std::decay_t<decltype(p)>;
    if constexpr (std::is_same_v<T, ForOp>) {
      for (ValId v : p.iter_args) visit_val(v);
      for (ValId v : p.outputs) visit_val(v);
    } else if constexpr (std::is_same_v<T, IndexOp> || std::is_same_v<T, LoadOp> ||
                         std::is_same_v<T, ConstF32Op> || std::is_same_v<T, ConstI32Op> ||
                         std::is_same_v<T, ElemOpNode> || std::is_same_v<T, IntElemOpNode> ||
                         std::is_same_v<T, CastOpNode> || std::is_same_v<T, ReduceOpNode> ||
                         std::is_same_v<T, DotOpNode>) {
      visit_val(p.output);
    }
  }, op.payload);
}

constexpr bool is_pure_op(const Op& op) noexcept {
  switch (op.kind()) {
    case OpKind::Index:
    case OpKind::Load:
    case OpKind::ConstF32:
    case OpKind::ConstI32:
    case OpKind::Elem:
    case OpKind::IntElem:
    case OpKind::Cast:
    case OpKind::Reduce:
    case OpKind::Dot:
      return true;
    default:
      return false;
  }
}

inline RegionId op_body_region(const Op& op) noexcept {
  if (op.is<MapOp>()) return op.as<MapOp>().body;
  if (op.is<ForOp>()) return op.as<ForOp>().body;
  return kInvalidRegion;
}

}  // namespace tileir
