module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

export module tileir.backend.cpu_ujit:for_opt_internal;

import std;
import :internal;

namespace x86 = asmjit::x86;
namespace ujit = asmjit::ujit;

export namespace tileir::ujit_detail {

inline void for_opt_comb_vec_f32(ujit::UniCompiler& simd, ReduceOp rop, ujit::Vec d,
                                 const ujit::Vec& a, const ujit::Vec& b) {
  if (rop == ReduceOp::Sum) simd.v_add_f32(d, a, b);
  else simd.v_max_f32(d, a, b);
}

inline void for_opt_comb_scalar_f32(ujit::UniCompiler& simd, ReduceOp rop, ujit::Vec d,
                                    const ujit::Vec& a, const ujit::Vec& b) {
  if (rop == ReduceOp::Sum) simd.s_add_f32(d, a, b);
  else simd.s_max_f32(d, a, b);
}

// Shared linear-IV and static-bound analysis helpers (for_opt.cpp)
bool for_opt_eval_static_i32(const KernelIR& ir, ValId v, int32_t& out);
bool for_opt_eval_static_f32(const KernelIR& ir, ValId v, float& out);
bool for_opt_is_for_iv(const KernelIR& ir, ValId v, int32_t for_dim);
bool for_opt_bound_matches_ub(const KernelIR& ir, ValId bound_v, const ForOp& fop);
bool for_opt_pad_is_identity(const KernelIR& ir, ValId pad_v, ReduceOp rop);
bool for_opt_decompose_linear_iv(const KernelIR& ir, ValId v, int32_t for_dim,
                                 const std::vector<uint8_t>& dep_iv,
                                 std::vector<ValId>& const_terms,
                                 ValId& stride_val, bool& has_unit_stride);
bool for_opt_val_ready_outside(const KernelIR& ir, ValId v, const std::vector<ujit::Vec>& vregs);
x86::Gp for_opt_load_i64_outside(EmitCtx& ctx, ValId v, const std::vector<ujit::Vec>& vregs);
x86::Gp for_opt_emit_sum_terms_i64(EmitCtx& ctx, const std::vector<ValId>& terms,
                                   const std::vector<ujit::Vec>& vregs);

// Pattern B: outer-axis 1xBI tile reduction (for_opt_outer.cpp)
bool try_emit_outer_tile_reduce_for(EmitCtx& ctx, const ForOp& op, int32_t for_dim,
                                    const std::vector<uint8_t>& dep_iv,
                                    const std::vector<ujit::Vec>& vregs,
                                    std::vector<TileBuf>& tile_bufs);

}  // namespace tileir::ujit_detail
