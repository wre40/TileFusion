export module tileir.core.types;

import std;

export namespace tileir {

using std::int32_t;
using std::int64_t;
using std::size_t;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;

enum class DType : uint8_t {
  F32 = 0, I32 = 1, BF16 = 2, F16 = 3, I64 = 4, U16 = 5, U8 = 6, Index = 7
};

constexpr size_t dtype_bytes(DType dt) noexcept {
  switch (dt) {
    case DType::F32:
    case DType::I32:
    case DType::Index:
      return 4;
    case DType::BF16:
    case DType::F16:
    case DType::U16:
      return 2;
    case DType::I64:
      return 8;
    case DType::U8:
      return 1;
  }
  return 4;
}

constexpr std::string_view dtype_name(DType dt) noexcept {
  switch (dt) {
    case DType::F32: return "f32";
    case DType::I32: return "i32";
    case DType::BF16: return "bf16";
    case DType::F16: return "f16";
    case DType::I64: return "i64";
    case DType::U16: return "u16";
    case DType::U8: return "u8";
    case DType::Index: return "index";
  }
  return "f32";
}

constexpr bool dtype_is_float(DType dt) noexcept {
  return dt == DType::F32 || dt == DType::BF16 || dt == DType::F16;
}

constexpr bool dtype_is_int(DType dt) noexcept {
  return dt == DType::I32 || dt == DType::I64 || dt == DType::U16 ||
         dt == DType::U8 || dt == DType::Index;
}

// Capacity-driven index dtype selection for compact index buffers (e.g. MaxPool local argmax).
constexpr DType select_index_dtype(uint64_t capacity) noexcept {
  if (capacity <= 256ull) return DType::U8;
  if (capacity <= 65536ull) return DType::U16;
  if (capacity <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return DType::I32;
  return DType::I64;
}

// Capacity-driven addressing offset dtype selection during lowering.
constexpr DType select_offset_dtype(uint64_t max_numel) noexcept {
  return max_numel <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())
             ? DType::I32
             : DType::I64;
}

// Unified precision policy: keeps public op signatures type-agnostic while specializing
// internal compute/accumulator/grad dtypes cleanly in one place.
struct DTypePolicy {
  static constexpr DType compute_dtype(DType storage) noexcept {
    if (storage == DType::BF16 || storage == DType::F16) return DType::F32;
    if (storage == DType::U8 || storage == DType::U16 ||
        storage == DType::I64 || storage == DType::Index) {
      return DType::I32;
    }
    return storage;
  }

  static constexpr DType accum_dtype(DType storage) noexcept {
    if (dtype_is_float(storage)) return DType::F32;
    return DType::I32;
  }

  static constexpr DType grad_dtype(DType storage) noexcept {
    if (dtype_is_float(storage)) return DType::F32;
    return storage;
  }
};

template <typename T, size_t N>
struct SmallVec {
  std::array<T, N> data{};
  size_t len = 0;

  constexpr SmallVec() = default;
  constexpr SmallVec(std::initializer_list<T> init) {
    for (const T& v : init) {
      if (len < N) data[len++] = v;
    }
  }

  constexpr void push_back(const T& v) {
    if (len < N) data[len++] = v;
  }
  constexpr void clear() noexcept { len = 0; }
  constexpr size_t size() const noexcept { return len; }
  constexpr bool empty() const noexcept { return len == 0; }
  constexpr T& operator[](size_t i) noexcept { return data[i]; }
  constexpr const T& operator[](size_t i) const noexcept { return data[i]; }
  constexpr T* begin() noexcept { return data.data(); }
  constexpr T* end() noexcept { return data.data() + len; }
  constexpr const T* begin() const noexcept { return data.data(); }
  constexpr const T* end() const noexcept { return data.data() + len; }
  constexpr T& back() noexcept { return data[len - 1]; }
  constexpr const T& back() const noexcept { return data[len - 1]; }

  constexpr bool operator==(const SmallVec& o) const noexcept {
    if (len != o.len) return false;
    for (size_t i = 0; i < len; ++i) {
      if (!(data[i] == o.data[i])) return false;
    }
    return true;
  }
};

using Shape = SmallVec<int32_t, 8>;
using Strides = SmallVec<int32_t, 8>;

// Bounded symbolic dimension: static compile-time upper bound `max_val`
// (for zero-alloc MemoryPlan) paired with optional runtime uniform `sym_id` (-1 = static).
struct DimSpec {
  int32_t max_val = 1;
  int32_t sym_id = -1;

  constexpr bool is_symbolic() const noexcept { return sym_id >= 0; }
  constexpr bool operator==(const DimSpec& o) const noexcept = default;
};

using ShapeSpec = SmallVec<DimSpec, 8>;

constexpr DimSpec static_dim(int32_t v) noexcept { return DimSpec{v, -1}; }
constexpr DimSpec sym_dim(int32_t max_v, int32_t sym_id) noexcept {
  return DimSpec{max_v, sym_id};
}

constexpr ShapeSpec shape_to_spec(const Shape& s) noexcept {
  ShapeSpec sp;
  for (int32_t d : s) sp.push_back(static_dim(d));
  return sp;
}

constexpr Shape spec_max_shape(const ShapeSpec& sp) noexcept {
  Shape s;
  for (const DimSpec& d : sp) s.push_back(d.max_val);
  return s;
}

constexpr bool spec_has_syms(const ShapeSpec& sp) noexcept {
  for (const DimSpec& d : sp) {
    if (d.is_symbolic()) return true;
  }
  return false;
}

constexpr uint64_t shape_numel(const Shape& s) noexcept {
  if (s.empty()) return 0;
  uint64_t n = 1;
  for (int32_t d : s) {
    if (d <= 0) return 0;
    n *= static_cast<uint64_t>(d);
  }
  return n;
}

constexpr uint64_t align_up(uint64_t v, uint64_t align = 64) noexcept {
  return (v + align - 1) & ~(align - 1);
}

enum class Scope : uint8_t { Logical = 0, Device, Block, Warp, Lane };
enum class MemSpace : uint8_t { Global = 0, Local, Reg };
enum class LayoutTag : uint8_t {
  Logical = 0,
  Strided,
  Swizzled,
  PackedPanel,
  MmaA,
  MmaB,
  MmaAcc
};

enum class TensorKind : uint8_t { Input = 0, Output, State, Temp };

enum class TransformKind : uint8_t {
  Identity = 0,
  Transpose2D,
  PackPanel,
  CastDType
};

struct TransformStep {
  TransformKind kind = TransformKind::Identity;
  int32_t block_m = 1;
  int32_t block_n = 1;
  DType target_dtype = DType::F32;
};

struct BufferRef {
  TensorKind kind = TensorKind::Temp;
  uint64_t offset_bytes = 0;
  uint64_t size_bytes = 0;
};

// Software BF16 / IEEE-754 F16 conversion helpers (shared by runtime & backends)
inline uint16_t f32_to_bf16(float x) noexcept {
  uint32_t bits = std::bit_cast<uint32_t>(x);
  uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32(uint16_t h) noexcept {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  return std::bit_cast<float>(bits);
}

inline uint16_t f32_to_f16(float x) noexcept {
  uint32_t bits = std::bit_cast<uint32_t>(x);
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exp) << 10) +
                                       ((mant + 0x00001000u) >> 13)));
}

inline float f16_to_f32(uint16_t h) noexcept {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int32_t e = -14;
      while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
      mant &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(bits);
}

}  // namespace tileir
