module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

export module tileir.backend.cpu_ujit:internal;

import std;
import tileir.core;
import tileir.ir;

namespace x86 = asmjit::x86;
namespace ujit = asmjit::ujit;

export namespace tileir::ujit_detail {

struct TileBuf {
  x86::Gp ptr{};
  int32_t row_stride = 0;        // >0 when element stride is statically known (TN for dense tiles)
  x86::Gp row_stride_bytes{};    // valid GP64 (stride * 4) when row_stride == 0 (dynamic view/pad)
  int32_t orig_stride_hint = 0;  // static interior element stride hint for cache-aliasing checks
  x86::Gp valid_r{};             // optional GP32: runtime valid rows in [0..TM] (zero-padded beyond)
  x86::Gp valid_c{};             // optional GP32: runtime valid cols in [0..TN] (zero-padded beyond)
  bool is_packed_strips = false; // true when ptr holds k-major strips [D/W][K_cap][W]
  int32_t strip_w = 0;           // strip width W (e.g. MR or NR) when is_packed_strips
  int32_t strip_k_cap = 0;       // K stride per strip in elements when is_packed_strips
  bool is_dynamic_stride() const { return row_stride == 0 && row_stride_bytes.is_valid(); }
};

struct LoopRange {
  bool known = false;
  int32_t min_val = 0;
  int32_t max_val = 0;  // inclusive max index value reached by this loop dim
};

struct EmitCtx {
  x86::Compiler& cc;
  ujit::UniCompiler& simd;
  const KernelIR& ir;
  const TargetProfile& target;
  const std::vector<x86::Gp>& ptrs;
  x86::Gp scalars_ptr;
  bool is_avx2 = false;
  bool is_avx512 = false;
  bool has_f16c = false;
  int32_t vl = 4;
  bool has_blk_range = false;
  bool flatten_blk_01 = false;
  int32_t parallel_dim = 0;  // 0 or 1 when !flatten_blk_01
  int32_t blk_dim1 = 1;
  x86::Gp blk_begin{};
  x86::Gp blk_end{};
  std::vector<LoopRange> loop_ranges{};
};

inline bool is_tile_val(const KernelIR& ir, ValId v) {
  return v != kInvalidVal && v < ir.values.size() && ir.values[v].type.is_tile();
}

inline ujit::Vec emit_const_f32_vec(ujit::UniCompiler& simd, float val, bool is_vec) {
  uint32_t bits = std::bit_cast<uint32_t>(val);
  x86::Gp tmp = simd.new_gp32();
  simd.mov(tmp, bits);
  ujit::Vec r = is_vec ? simd.new_vec() : simd.new_vec128();
  simd.s_mov_u32(r.xmm(), tmp);
  if (is_vec) simd.v_broadcast_f32(r, r.xmm());
  return r;
}

inline ujit::Vec emit_const_i32_vec(ujit::UniCompiler& simd, int32_t val, bool is_vec) {
  x86::Gp tmp = simd.new_gp32();
  simd.mov(tmp, static_cast<uint32_t>(val));
  ujit::Vec r = is_vec ? simd.new_vec() : simd.new_vec128();
  simd.s_mov_u32(r.xmm(), tmp);
  if (is_vec) simd.v_broadcast_u32(r, r.xmm());
  return r;
}

inline ujit::Vec emit_const_pool_f32_vec(EmitCtx& ctx, float val, bool is_vec) {
  if (!is_vec) return emit_const_f32_vec(ctx.simd, val, false);
  alignas(64) float buf[16];
  for (int32_t i = 0; i < ctx.vl; ++i) buf[i] = val;
  x86::Mem m = ctx.cc.new_const(asmjit::ConstPoolScope::kLocal, buf,
                                static_cast<size_t>(ctx.vl) * sizeof(float));
  ujit::Vec r = ctx.simd.new_vec();
  ctx.simd.v_loaduvec_f32(r, m);
  return r;
}

inline ujit::Vec emit_const_pool_i32_vec(EmitCtx& ctx, int32_t val, bool is_vec) {
  if (!is_vec) return emit_const_i32_vec(ctx.simd, val, false);
  alignas(64) int32_t buf[16];
  for (int32_t i = 0; i < ctx.vl; ++i) buf[i] = val;
  x86::Mem m = ctx.cc.new_const(asmjit::ConstPoolScope::kLocal, buf,
                                static_cast<size_t>(ctx.vl) * sizeof(int32_t));
  ujit::Vec r = ctx.simd.new_vec();
  ctx.simd.v_loaduvec_u32(r, m);
  return r;
}

inline x86::Gp alloc_tile_stack(EmitCtx& ctx, const Shape& sh) {
  const uint32_t align = static_cast<uint32_t>(std::max<int32_t>(32, ctx.vl * 4));
  uint32_t bytes = static_cast<uint32_t>(align_up(shape_numel(sh) * 4, align));
  x86::Mem slot = ctx.cc.new_stack(bytes, align);
  x86::Gp ptr = ctx.simd.new_gp64("tile_stk");
  ctx.cc.lea(ptr, slot);
  return ptr;
}

inline x86::Gp alloc_bytes_stack(EmitCtx& ctx, uint32_t bytes) {
  const uint32_t align = static_cast<uint32_t>(std::max<int32_t>(64, ctx.vl * 4));
  x86::Mem slot = ctx.cc.new_stack(static_cast<uint32_t>(align_up(bytes, align)), align);
  x86::Gp ptr = ctx.simd.new_gp64("buf_stk");
  ctx.cc.lea(ptr, slot);
  return ptr;
}

inline TileBuf alloc_dense_tile(EmitCtx& ctx, const Shape& sh) {
  int32_t stride = (sh.size() >= 2) ? sh[1] : static_cast<int32_t>(shape_numel(sh));
  return TileBuf{alloc_tile_stack(ctx, sh), stride};
}

// mem.cpp
void emit_scalar_load_typed(EmitCtx& ctx, ujit::Vec dst, x86::Gp base, x86::Gp off, DType sdt);
void emit_scalar_store_typed(EmitCtx& ctx, x86::Gp base, x86::Gp off, ujit::Vec val, DType sdt);
bool can_vec_load_dtype(DType sdt, bool has_f16c);
bool can_vec_store_dtype(DType sdt, bool has_f16c);
void emit_vec_load_typed(EmitCtx& ctx, ujit::Vec dst, x86::Gp base, x86::Gp off, DType sdt);
void emit_vec_store_typed(EmitCtx& ctx, x86::Gp base, x86::Gp off, ujit::Vec val, DType sdt);

ujit::Vec emit_load_scalar(EmitCtx& ctx, const LoadOp& op, const std::vector<x86::Gp>& indices,
                           const std::vector<ujit::Vec>& vregs, bool is_vec, size_t vec_dim,
                           const std::vector<AffineStride>* val_strides = nullptr,
                           const ujit::Vec* lane_iota = nullptr);
void emit_store_scalar(EmitCtx& ctx, const StoreOp& op, const std::vector<x86::Gp>& indices,
                       const std::vector<ujit::Vec>& vregs, bool is_vec);
void emit_atomic_rmw(EmitCtx& ctx, const AtomicRmwOp& op, const std::vector<ujit::Vec>& vregs);

// reg_ops.cpp
ujit::Vec emit_elem_reg(EmitCtx& ctx, ElemOp elem_op, const ujit::Vec& a,
                        const ujit::Vec& b, const ujit::Vec& c, bool is_vec);
ujit::Vec emit_int_reg(EmitCtx& ctx, const IntElemOpNode& op, const ujit::Vec& a,
                       const ujit::Vec& b, const ujit::Vec& c, bool is_vec);
ujit::Vec emit_cast_reg(EmitCtx& ctx, CastOp cast_op, const ujit::Vec& a, bool is_vec);

// region_emit.cpp
uint32_t count_val_uses_in_region(const KernelIR& ir, RegionId rid, ValId target);
void emit_single_op(EmitCtx& ctx, OpId oid, const std::vector<x86::Gp>& indices,
                    std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs,
                    bool is_vec, size_t vec_dim,
                    const std::vector<AffineStride>* val_strides = nullptr,
                    const ujit::Vec* lane_iota = nullptr,
                    const std::vector<uint8_t>* in_place_ops = nullptr,
                    const std::vector<ujit::Vec>* hoisted_consts = nullptr,
                    const std::vector<ValId>* in_place_dst_vals = nullptr);
void emit_region_body(EmitCtx& ctx, RegionId rid, const std::vector<x86::Gp>& indices,
                      std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs,
                      bool is_vec, size_t vec_dim,
                      const std::vector<AffineStride>* val_strides = nullptr,
                      const ujit::Vec* lane_iota = nullptr,
                      const std::vector<uint8_t>* in_place_ops = nullptr,
                      const std::vector<ujit::Vec>* hoisted_consts = nullptr,
                      const std::vector<ValId>* in_place_dst_vals = nullptr);
void emit_tile_copy(EmitCtx& ctx, const TileBuf& dst, const TileBuf& src, const Shape& sh);
void emit_for_kernel(EmitCtx& ctx, const ForOp& op, const std::vector<x86::Gp>& indices,
                     std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs,
                     bool is_vec = false, size_t vec_dim = 0,
                     const std::vector<AffineStride>* val_strides = nullptr,
                     const ujit::Vec* lane_iota = nullptr);

// grid_interchange.cpp
bool try_emit_interchanged_grid_reduction(EmitCtx& ctx, const MapOp& op,
                                          std::vector<x86::Gp>& indices,
                                          size_t inner_axis, int32_t inner_bound);

// map_loop.cpp
void emit_map_kernel(EmitCtx& ctx, const MapOp& op);

// for_opt.cpp
bool try_emit_fast_reduce_for(EmitCtx& ctx, const ForOp& op, const std::vector<x86::Gp>& indices,
                              std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs);
void try_advance_striped_outer_reduce_2d(EmitCtx& ctx, const MapOp& op,
                                         x86::Gp d0_gp, x86::Gp d1_gp, x86::Gp d1_end);

// tile_fuse.cpp
bool try_emit_fused_tile_for(EmitCtx& ctx, const ForOp& op, const std::vector<x86::Gp>& indices,
                             std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs);
bool try_emit_fused_tile_region(EmitCtx& ctx, RegionId rid, const std::vector<x86::Gp>& indices,
                                std::vector<ujit::Vec>& vregs, std::vector<TileBuf>& tile_bufs,
                                const std::vector<uint8_t>* in_place_ops = nullptr,
                                const std::vector<ValId>* in_place_dst_vals = nullptr);

// tile_mem.cpp
bool dim_statically_nonneg(const EmitCtx& ctx, ValId coord_v);
bool dim_statically_inbounds(const EmitCtx& ctx, ValId coord_v, ValId bound_v, int32_t tile_dim);
TileBuf emit_tile_const_f32(EmitCtx& ctx, const ConstF32Op& op);
TileBuf emit_tile_const_i32(EmitCtx& ctx, const ConstI32Op& op);
TileBuf emit_tile_load(EmitCtx& ctx, const LoadOp& op, const std::vector<ujit::Vec>& vregs);
void emit_tile_store(EmitCtx& ctx, const StoreOp& op, const std::vector<ujit::Vec>& vregs,
                     const std::vector<TileBuf>& tile_bufs);

// tile_elem.cpp
TileBuf emit_tile_elem(EmitCtx& ctx, const ElemOpNode& op, const std::vector<ujit::Vec>& vregs,
                       const std::vector<TileBuf>& tile_bufs,
                       const TileBuf* in_place_dst = nullptr);
TileBuf emit_tile_int_elem(EmitCtx& ctx, const IntElemOpNode& op,
                           const std::vector<ujit::Vec>& vregs,
                           const std::vector<TileBuf>& tile_bufs);
TileBuf emit_tile_cast(EmitCtx& ctx, const CastOpNode& op, const std::vector<TileBuf>& tile_bufs);

// tile_pack.cpp
void emit_pack_k_major_strip(EmitCtx& ctx, x86::Gp dst_strip, const TileBuf& src,
                             x86::Gp src_ptr, int32_t strip_w,
                             int32_t K_static, x86::Gp K_dyn,
                             x86::Gp d_rem_dyn, bool src_is_k_inner);
void emit_pack_all_strips(EmitCtx& ctx, x86::Gp dst_base, const TileBuf& src,
                          int32_t D_static, int32_t strip_w,
                          int32_t K_static, x86::Gp K_dyn,
                          x86::Gp D_dyn, bool src_is_k_inner);

// tile_dot.cpp
TileBuf emit_prepack_dot_operand(EmitCtx& ctx, const DotOpNode& op, bool is_lhs,
                                 const TileBuf& src, x86::Gp dst_buf);
uint32_t dot_operand_pack_bytes(const EmitCtx& ctx, const DotOpNode& op, bool is_lhs);
void emit_tile_dot(EmitCtx& ctx, const DotOpNode& op, std::vector<TileBuf>& tile_bufs,
                   bool in_place_acc = false);

// tile_reduce.cpp
ujit::Vec emit_hreduce_f32(EmitCtx& ctx, ReduceOp rop, const ujit::Vec& v);
ujit::Vec emit_hreduce_ymm_f32(EmitCtx& ctx, ReduceOp rop, const ujit::Vec& v256);
ujit::Vec emit_hreduce_xmm_f32(EmitCtx& ctx, ReduceOp rop, const ujit::Vec& v128);
void emit_tile_reduce(EmitCtx& ctx, const ReduceOpNode& op, std::vector<ujit::Vec>& vregs,
                      std::vector<TileBuf>& tile_bufs);

}  // namespace tileir::ujit_detail
