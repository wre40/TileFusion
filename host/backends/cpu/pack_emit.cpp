#include "native.hpp"

namespace tilefusion::host::detail::cpu {
namespace {

namespace x = asmjit::x86;

using TransposeBlockFn = void (*)(const float* src, float* dst,
                                  std::size_t src_stride_bytes, std::size_t dst_stride_bytes);

void emit_pack_half(x::Compiler& c) {
  auto* fn = c.add_func(asmjit::FuncSignature::build<void, const void*, std::size_t, float*>());
  fn->frame().set_avx_enabled();
  fn->frame().set_avx_auto_cleanup();
  auto src = c.new_gp_ptr(), count = c.new_gp64(), dst = c.new_gp_ptr();
  fn->set_arg(0, src);
  fn->set_arg(1, count);
  fn->set_arg(2, dst);

  auto v = c.new_ymm();
  auto tail = c.new_label(), loop8 = c.new_label();
  c.cmp(count, 8);
  c.jb(tail);
  c.bind(loop8);
  c.vcvtph2ps(v, x::xmmword_ptr(src));
  c.vmovups(x::ymmword_ptr(dst), v);
  c.add(src, 16);
  c.add(dst, 32);
  c.sub(count, 8);
  c.cmp(count, 8);
  c.jae(loop8);

  c.bind(tail);
  auto done = c.new_label(), loop1 = c.new_label();
  c.test(count, count);
  c.jz(done);
  auto bits = c.new_gp32();
  auto s = c.new_xmm();
  c.bind(loop1);
  c.movzx(bits, x::word_ptr(src));
  c.vmovd(s, bits);
  c.vcvtph2ps(s, s);
  c.vmovss(x::dword_ptr(dst), s);
  c.add(src, 2);
  c.add(dst, 4);
  c.dec(count);
  c.jnz(loop1);

  c.bind(done);
  c.end_func();
}

// In-register 8x8 (AVX2) or 4x4 (SSE2) f32 transpose microkernel.
void emit_transpose_block(x::Compiler& c, Simd& simd) {
  auto* fn = c.add_func(
      asmjit::FuncSignature::build<void, const float*, float*, std::size_t, std::size_t>());
  if (simd.has_avx()) {
    fn->frame().set_avx_enabled();
    fn->frame().set_avx_auto_cleanup();
  }
  auto src = c.new_gp_ptr(), dst = c.new_gp_ptr();
  auto src_stride = c.new_gp64(), dst_stride = c.new_gp64();
  fn->set_arg(0, src);
  fn->set_arg(1, dst);
  fn->set_arg(2, src_stride);
  fn->set_arg(3, dst_stride);

  if (simd.use_256bit_simd()) {
    std::array<x::Vec, 8> r, t, s;
    for (int i = 0; i < 8; ++i) {
      r[i] = c.new_ymm();
      c.vmovups(r[i], x::ymmword_ptr(src));
      if (i + 1 < 8) c.add(src, src_stride);
    }
    for (int i = 0; i < 4; ++i) {
      t[2 * i] = c.new_ymm();
      t[2 * i + 1] = c.new_ymm();
      c.vunpcklps(t[2 * i], r[2 * i], r[2 * i + 1]);
      c.vunpckhps(t[2 * i + 1], r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        const int base = 4 * i + 2 * j;
        s[base] = c.new_ymm();
        s[base + 1] = c.new_ymm();
        c.vshufps(s[base], t[4 * i + j], t[4 * i + j + 2], 0x44);
        c.vshufps(s[base + 1], t[4 * i + j], t[4 * i + j + 2], 0xEE);
      }
    }
    for (int i = 0; i < 8; ++i) {
      auto o = c.new_ymm();
      c.vperm2f128(o, s[i & 3], s[(i & 3) + 4], i < 4 ? 0x20 : 0x31);
      c.vmovups(x::ymmword_ptr(dst), o);
      if (i + 1 < 8) c.add(dst, dst_stride);
    }
  } else {
    std::array<x::Vec, 4> r, t, o;
    for (int i = 0; i < 4; ++i) {
      r[i] = c.new_xmm();
      c.movups(r[i], x::xmmword_ptr(src));
      if (i + 1 < 4) c.add(src, src_stride);
    }
    for (int i = 0; i < 2; ++i) {
      t[2 * i] = c.new_xmm();
      t[2 * i + 1] = c.new_xmm();
      c.movaps(t[2 * i], r[2 * i]);
      c.unpcklps(t[2 * i], r[2 * i + 1]);
      c.movaps(t[2 * i + 1], r[2 * i]);
      c.unpckhps(t[2 * i + 1], r[2 * i + 1]);
    }
    o[0] = c.new_xmm(); c.movaps(o[0], t[0]); c.movlhps(o[0], t[2]);
    o[1] = c.new_xmm(); c.movaps(o[1], t[2]); c.movhlps(o[1], t[0]);
    o[2] = c.new_xmm(); c.movaps(o[2], t[1]); c.movlhps(o[2], t[3]);
    o[3] = c.new_xmm(); c.movaps(o[3], t[3]); c.movhlps(o[3], t[1]);
    for (int i = 0; i < 4; ++i) {
      c.movups(x::xmmword_ptr(dst), o[i]);
      if (i + 1 < 4) c.add(dst, dst_stride);
    }
  }
  c.end_func();
}

TransposeBlockFn transpose_block_kernel() {
  static const auto cached = std::make_shared<Native<TransposeBlockFn>>(
      [](auto& c, Simd& simd) { emit_transpose_block(c, simd); });
  return cached->entry;
}

}  // namespace

std::shared_ptr<Native<PackHalfFn>> compile_pack_half() {
  static const auto cached =
      std::make_shared<Native<PackHalfFn>>([](auto& c, Simd&) { emit_pack_half(c); });
  return cached;
}

void transpose_f32(const float* src, float* dst, std::size_t rows, std::size_t cols,
                   std::size_t src_stride_floats, std::size_t dst_stride_floats) {
  const std::size_t blk = static_cast<std::size_t>(simd_lanes());
  const std::size_t r_vec = rows / blk * blk;
  const std::size_t c_vec = cols / blk * blk;
  if (r_vec > 0 && c_vec > 0) {
    auto fn = transpose_block_kernel();
    const std::size_t s_bytes = src_stride_floats * sizeof(float);
    const std::size_t d_bytes = dst_stride_floats * sizeof(float);
    for (std::size_t r = 0; r < r_vec; r += blk) {
      for (std::size_t c = 0; c < c_vec; c += blk) {
        fn(src + r * src_stride_floats + c, dst + c * dst_stride_floats + r, s_bytes, d_bytes);
      }
    }
  }
  for (std::size_t r = 0; r < r_vec; ++r) {
    for (std::size_t c = c_vec; c < cols; ++c) {
      dst[c * dst_stride_floats + r] = src[r * src_stride_floats + c];
    }
  }
  for (std::size_t r = r_vec; r < rows; ++r) {
    for (std::size_t c = 0; c < cols; ++c) {
      dst[c * dst_stride_floats + r] = src[r * src_stride_floats + c];
    }
  }
}

}  // namespace tilefusion::host::detail::cpu
