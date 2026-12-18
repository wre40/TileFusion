#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace tilefusion {

// ---------------------------------------------------------------------------
// Unified DType (single authoritative definition across compiler, runtime, frontend)
// ---------------------------------------------------------------------------

enum class DType : std::uint8_t {
  bool_ = 0,
  i8 = 1,
  i16 = 2,
  i32 = 3,
  i64 = 4,
  u8 = 5,
  u16 = 6,
  u32 = 7,
  u64 = 8,
  f16 = 9,
  bf16 = 10,
  f32 = 11,
  f64 = 12,
  f8e4m3fn = 13,
  f8e5m2 = 14,
};

[[nodiscard]] constexpr bool is_valid_dtype(DType dt) noexcept {
  switch (dt) {
    case DType::bool_:
    case DType::i8:
    case DType::i16:
    case DType::i32:
    case DType::i64:
    case DType::u8:
    case DType::u16:
    case DType::u32:
    case DType::u64:
    case DType::f16:
    case DType::bf16:
    case DType::f32:
    case DType::f64:
    case DType::f8e4m3fn:
    case DType::f8e5m2:
      return true;
  }
  return false;
}

[[nodiscard]] constexpr std::size_t dtype_bit_width(DType dt) noexcept {
  switch (dt) {
    case DType::bool_:
      return 1;
    case DType::i8:
    case DType::u8:
    case DType::f8e4m3fn:
    case DType::f8e5m2:
      return 8;
    case DType::i16:
    case DType::u16:
    case DType::f16:
    case DType::bf16:
      return 16;
    case DType::i32:
    case DType::u32:
    case DType::f32:
      return 32;
    case DType::i64:
    case DType::u64:
    case DType::f64:
      return 64;
  }
  return 0;
}

[[nodiscard]] constexpr std::size_t dtype_byte_width(DType dt) noexcept {
  switch (dt) {
    case DType::bool_:
    case DType::i8:
    case DType::u8:
    case DType::f8e4m3fn:
    case DType::f8e5m2:
      return 1;
    case DType::i16:
    case DType::u16:
    case DType::f16:
    case DType::bf16:
      return 2;
    case DType::i32:
    case DType::u32:
    case DType::f32:
      return 4;
    case DType::i64:
    case DType::u64:
    case DType::f64:
      return 8;
  }
  return 0;
}

[[nodiscard]] constexpr bool is_fp8(DType dt) noexcept {
  return dt == DType::f8e4m3fn || dt == DType::f8e5m2;
}

[[nodiscard]] constexpr bool is_floating(DType dt) noexcept {
  return dt == DType::f16 || dt == DType::bf16 || dt == DType::f32 || dt == DType::f64 ||
         is_fp8(dt);
}

[[nodiscard]] constexpr bool is_signed_int(DType dt) noexcept {
  return dt == DType::i8 || dt == DType::i16 || dt == DType::i32 || dt == DType::i64;
}

[[nodiscard]] constexpr bool is_unsigned_int(DType dt) noexcept {
  return dt == DType::u8 || dt == DType::u16 || dt == DType::u32 || dt == DType::u64;
}

[[nodiscard]] constexpr bool is_integer(DType dt) noexcept {
  return is_signed_int(dt) || is_unsigned_int(dt);
}

[[nodiscard]] constexpr bool is_numeric(DType dt) noexcept {
  return is_floating(dt) || is_integer(dt);
}

[[nodiscard]] constexpr std::string_view dtype_name(DType dt) noexcept {
  switch (dt) {
    case DType::bool_:
      return "bool";
    case DType::i8:
      return "i8";
    case DType::i16:
      return "i16";
    case DType::i32:
      return "i32";
    case DType::i64:
      return "i64";
    case DType::u8:
      return "u8";
    case DType::u16:
      return "u16";
    case DType::u32:
      return "u32";
    case DType::u64:
      return "u64";
    case DType::f16:
      return "f16";
    case DType::bf16:
      return "bf16";
    case DType::f32:
      return "f32";
    case DType::f64:
      return "f64";
    case DType::f8e4m3fn:
      return "f8e4m3fn";
    case DType::f8e5m2:
      return "f8e5m2";
  }
  return {};
}

// ---------------------------------------------------------------------------
// Device / MemoryKind / RuntimeError
// ---------------------------------------------------------------------------

enum class DeviceType : std::uint8_t { cpu, cuda, meta };

enum class MemoryKind : std::uint8_t {
  device = 0,
  host_pageable = 1,
  host_pinned = 2,
  external_view = 3,
};

struct Device {
  DeviceType type = DeviceType::cuda;
  std::int32_t index = 0;

  [[nodiscard]] static constexpr Device cpu() noexcept { return {DeviceType::cpu, 0}; }
  [[nodiscard]] static constexpr Device cuda(std::int32_t idx = 0) noexcept {
    return {DeviceType::cuda, idx};
  }
  [[nodiscard]] static constexpr Device meta() noexcept { return {DeviceType::meta, 0}; }
  [[nodiscard]] constexpr bool is_cpu() const noexcept { return type == DeviceType::cpu; }
  [[nodiscard]] constexpr bool is_cuda() const noexcept { return type == DeviceType::cuda; }
  [[nodiscard]] constexpr bool is_meta() const noexcept { return type == DeviceType::meta; }
  constexpr bool operator==(const Device&) const noexcept = default;
};

struct RuntimeError {
  std::string message;
  std::uint16_t error_code = 0;  // Optional structured code (matches tilefusion::ErrorCode; 0 = unspecified).
};

enum class ExecutionMode : std::uint8_t {
  direct_launch,
  captured_graph,
  single_graph,
};

}  // namespace tilefusion
