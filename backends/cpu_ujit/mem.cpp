module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;

namespace tileir::ujit_detail {

namespace {

x86::Gp emit_affine_offset(ujit::UniCompiler& simd, const std::vector<x86::Gp>& indices,
                           const Strides& strides) {
  x86::Gp off = simd.new_gp64();
  bool has_term = false;
  size_t ndims = std::min<size_t>(indices.size(), strides.size());
  for (size_t d = 0; d < ndims; ++d) {
    int32_t st = strides[d];
    if (st == 0) continue;
    if (!has_term) {
      if (st == 1) simd.mov(off, indices[d]);
      else simd.mul(off, indices[d], st);
      has_term = true;
    } else if (st == 1) {
      simd.add(off, off, indices[d]);
    } else {
      x86::Gp t = simd.new_gp64();
      simd.mul(t, indices[d], st);
      simd.add(off, off, t);
    }
  }
  if (!has_term) simd.mov(off, 0);
  return off;
}

template <typename MemOpT>
x86::Gp emit_offset_gp(EmitCtx& ctx, const MemOpT& op, const std::vector<x86::Gp>& indices,
                       const std::vector<ujit::Vec>& vregs) {
  if (op.offset_val != kInvalidVal) {
    x86::Gp off32 = ctx.simd.new_gp32();
    x86::Gp off64 = ctx.simd.new_gp64();
    ctx.simd.s_mov_u32(off32, vregs[op.offset_val].xmm());
    ctx.cc.movsxd(off64, off32);
    return off64;
  }
  return emit_affine_offset(ctx.simd, indices, op.strides);
}

template <typename MemOpT>
void emit_scalar_guard_check(EmitCtx& ctx, const MemOpT& op,
                             const std::vector<ujit::Vec>& vregs,
                             asmjit::Label l_skip) {
  if (op.bound_r != kInvalidVal) {
    x86::Gp cr = ctx.simd.new_gp32(), br = ctx.simd.new_gp32();
    ctx.simd.s_mov_u32(cr, vregs[op.coord_r].xmm());
    ctx.simd.s_mov_u32(br, vregs[op.bound_r].xmm());
    ctx.cc.cmp(cr, br);
    ctx.cc.jge(l_skip);
  }
  if (op.bound_c != kInvalidVal) {
    x86::Gp cc_g = ctx.simd.new_gp32(), bc = ctx.simd.new_gp32();
    ctx.simd.s_mov_u32(cc_g, vregs[op.coord_c].xmm());
    ctx.simd.s_mov_u32(bc, vregs[op.bound_c].xmm());
    ctx.cc.cmp(cc_g, bc);
    ctx.cc.jge(l_skip);
  }
  if (op.mask_val != kInvalidVal) {
    x86::Gp m_gp = ctx.simd.new_gp32();
    ctx.simd.s_mov_u32(m_gp, vregs[op.mask_val].xmm());
    ctx.cc.test(m_gp, m_gp);
    ctx.cc.jz(l_skip);
  }
}

}  // namespace

void emit_scalar_load_typed(EmitCtx& ctx, ujit::Vec dst, x86::Gp base, x86::Gp off, DType sdt) {
  if (sdt == DType::F32 || sdt == DType::I32 || sdt == DType::Index) {
    ctx.simd.v_loadu32_f32(dst, x86::ptr(base, off, 2));
  } else if (sdt == DType::I64) {
    ctx.simd.v_loadu32_f32(dst, x86::ptr(base, off, 3));
  } else if (sdt == DType::U16) {
    x86::Gp g = ctx.simd.new_gp32();
    ctx.cc.movzx(g, x86::word_ptr(base, off, 1));
    ctx.simd.s_mov_u32(dst.xmm(), g);
  } else if (sdt == DType::U8) {
    x86::Gp g = ctx.simd.new_gp32();
    ctx.cc.movzx(g, x86::byte_ptr(base, off));
    ctx.simd.s_mov_u32(dst.xmm(), g);
  } else if (sdt == DType::BF16) {
    x86::Gp g = ctx.simd.new_gp32();
    ctx.cc.movzx(g, x86::word_ptr(base, off, 1));
    ctx.cc.shl(g, 16);
    ctx.simd.s_mov_u32(dst.xmm(), g);
  } else if (sdt == DType::F16) {
    x86::Gp g = ctx.simd.new_gp32();
    ctx.cc.movzx(g, x86::word_ptr(base, off, 1));
    ujit::Vec h = ctx.simd.new_vec128();
    ctx.simd.s_mov_u32(h.xmm(), g);
    ctx.cc.vcvtph2ps(dst.xmm(), h.xmm());
  }
}

void emit_scalar_store_typed(EmitCtx& ctx, x86::Gp base, x86::Gp off, ujit::Vec val, DType sdt) {
  if (sdt == DType::F32 || sdt == DType::I32 || sdt == DType::Index) {
    ctx.simd.v_storeu32_f32(x86::ptr(base, off, 2), val);
  } else if (sdt == DType::I64) {
    x86::Gp g32 = ctx.simd.new_gp32(), g64 = ctx.simd.new_gp64();
    ctx.simd.s_mov_u32(g32, val.xmm());
    ctx.cc.movsxd(g64, g32);
    ctx.cc.mov(x86::qword_ptr(base, off, 3), g64);
  } else if (sdt == DType::U16) {
    x86::Gp g = ctx.simd.new_gp32();
    ctx.simd.s_mov_u32(g, val.xmm());
    ctx.cc.mov(x86::word_ptr(base, off, 1), g.r16());
  } else if (sdt == DType::U8) {
    x86::Gp g = ctx.simd.new_gp32();
    ctx.simd.s_mov_u32(g, val.xmm());
    ctx.cc.mov(x86::byte_ptr(base, off), g.r8());
  } else if (sdt == DType::BF16) {
    x86::Gp u = ctx.simd.new_gp32();
    x86::Gp lsb = ctx.simd.new_gp32();
    ctx.simd.s_mov_u32(u, val.xmm());
    ctx.cc.mov(lsb, u);
    ctx.cc.shr(lsb, 16);
    ctx.cc.and_(lsb, 1);
    ctx.cc.add(u, 0x7FFF);
    ctx.cc.add(u, lsb);
    ctx.cc.shr(u, 16);
    ctx.cc.mov(x86::word_ptr(base, off, 1), u.r16());
  } else if (sdt == DType::F16) {
    ujit::Vec h = ctx.simd.new_vec128();
    ctx.cc.vcvtps2ph(h.xmm(), val.xmm(), 0);
    x86::Gp g = ctx.simd.new_gp32();
    ctx.simd.s_mov_u32(g, h.xmm());
    ctx.cc.mov(x86::word_ptr(base, off, 1), g.r16());
  }
}

bool can_vec_load_dtype(DType sdt, bool has_f16c) {
  return sdt == DType::F32 || sdt == DType::I32 || sdt == DType::Index || sdt == DType::BF16 ||
         (sdt == DType::F16 && has_f16c);
}

bool can_vec_store_dtype(DType sdt, bool has_f16c) {
  return sdt == DType::F32 || sdt == DType::I32 || sdt == DType::Index ||
         (sdt == DType::F16 && has_f16c);
}

void emit_vec_load_typed(EmitCtx& ctx, ujit::Vec dst, x86::Gp base, x86::Gp off, DType sdt) {
  if (sdt == DType::F32 || sdt == DType::I32 || sdt == DType::Index) {
    ctx.simd.v_loaduvec_f32(dst, x86::ptr(base, off, 2));
  } else if (sdt == DType::BF16) {
    if (ctx.is_avx512) {
      ujit::Vec h = ctx.simd.new_vec256();
      ctx.simd.v_loadu256(h, x86::ptr(base, off, 1));
      ctx.cc.vpmovzxwd(dst.zmm(), h.ymm());
    } else if (ctx.is_avx2) {
      ujit::Vec h = ctx.simd.new_vec128();
      ctx.simd.v_loadu128(h, x86::ptr(base, off, 1));
      ctx.cc.vpmovzxwd(dst.ymm(), h.xmm());
    } else {
      ujit::Vec h = ctx.simd.new_vec128();
      ctx.simd.v_loadu64(h, x86::ptr(base, off, 1));
      ctx.simd.v_cvt_u16_lo_to_u32(dst, h);
    }
    ctx.simd.v_slli_u32(dst, dst, 16);
  } else if (sdt == DType::F16) {
    if (ctx.is_avx512) {
      ujit::Vec h = ctx.simd.new_vec256();
      ctx.simd.v_loadu256(h, x86::ptr(base, off, 1));
      ctx.cc.vcvtph2ps(dst.zmm(), h.ymm());
    } else if (ctx.is_avx2) {
      ujit::Vec h = ctx.simd.new_vec128();
      ctx.simd.v_loadu128(h, x86::ptr(base, off, 1));
      ctx.cc.vcvtph2ps(dst.ymm(), h.xmm());
    } else {
      ujit::Vec h = ctx.simd.new_vec128();
      ctx.simd.v_loadu64(h, x86::ptr(base, off, 1));
      ctx.cc.vcvtph2ps(dst.xmm(), h.xmm());
    }
  }
}

void emit_vec_store_typed(EmitCtx& ctx, x86::Gp base, x86::Gp off, ujit::Vec val, DType sdt) {
  if (sdt == DType::F32 || sdt == DType::I32 || sdt == DType::Index) {
    ctx.simd.v_storeuvec_f32(x86::ptr(base, off, 2), val);
  } else if (sdt == DType::F16 && ctx.has_f16c) {
    if (ctx.is_avx512) {
      ujit::Vec h = ctx.simd.new_vec256();
      ctx.cc.vcvtps2ph(h.ymm(), val.zmm(), 0);
      ctx.simd.v_storeu256(x86::ptr(base, off, 1), h);
    } else if (ctx.is_avx2) {
      ujit::Vec h = ctx.simd.new_vec128();
      ctx.cc.vcvtps2ph(h.xmm(), val.ymm(), 0);
      ctx.simd.v_storeu128(x86::ptr(base, off, 1), h);
    } else {
      ujit::Vec h = ctx.simd.new_vec128();
      ctx.cc.vcvtps2ph(h.xmm(), val.xmm(), 0);
      ctx.simd.v_storeu64(x86::ptr(base, off, 1), h);
    }
  }
}

ujit::Vec emit_load_scalar(EmitCtx& ctx, const LoadOp& op, const std::vector<x86::Gp>& indices,
                           const std::vector<ujit::Vec>& vregs, bool is_vec, size_t vec_dim,
                           const std::vector<AffineStride>* val_strides,
                           const ujit::Vec* lane_iota) {
  const DType sdt = ctx.ir.params[op.param_idx].storage_dtype;
  x86::Gp base = ctx.ptrs[op.param_idx];
  ujit::Vec r = is_vec ? ctx.simd.new_vec() : ctx.simd.new_vec128();

  if (is_vec) {
    const bool has_mask = (op.mask_val != kInvalidVal);
    bool is_uniform_off = false;
    bool is_unit_off = false;
    if (op.offset_val != kInvalidVal) {
      const AffineStride s = (*val_strides)[op.offset_val];
      is_uniform_off = s.is_uniform();
      is_unit_off = s.is_unit();
    } else {
      int32_t st = vec_dim < op.strides.size() ? op.strides[vec_dim] : 0;
      is_uniform_off = (st == 0);
      is_unit_off = (st == 1);
    }

    if (!has_mask && (is_uniform_off || is_unit_off)) {
      x86::Gp off = emit_offset_gp(ctx, op, indices, vregs);
      if (is_uniform_off) {
        emit_scalar_load_typed(ctx, r, base, off, sdt);
        if (dtype_is_int(sdt)) ctx.simd.v_broadcast_u32(r, r.xmm());
        else ctx.simd.v_broadcast_f32(r, r.xmm());
      } else {
        emit_vec_load_typed(ctx, r, base, off, sdt);
      }
      return r;
    }

    // Fast contiguous masked load for unit-stride masked 32-bit loads.
    if (has_mask && is_unit_off && ctx.is_avx512) {
      x86::Gp off = emit_offset_gp(ctx, op, indices, vregs);
      x86::KReg k = ctx.cc.new_k16();
      ctx.cc.vptestmd(k, vregs[op.mask_val].zmm(), vregs[op.mask_val].zmm());
      if (op.pad_val != kInvalidVal) {
        ctx.simd.v_mov(r, vregs[op.pad_val]);
        ctx.cc.k(k).vmovups(r.zmm(), x86::ptr(base, off, 2));
      } else {
        ctx.cc.k(k).z().vmovups(r.zmm(), x86::ptr(base, off, 2));
      }
      return r;
    }
    if (has_mask && is_unit_off && ctx.is_avx2) {
      x86::Gp off = emit_offset_gp(ctx, op, indices, vregs);
      ujit::Vec zero = ctx.simd.new_vec();
      ujit::Vec gmask = ctx.simd.new_vec();
      ctx.simd.v_zero_i(zero);
      ctx.simd.v_cmp_eq_u32(gmask, vregs[op.mask_val], zero);
      ujit::Vec all1 = emit_const_i32_vec(ctx.simd, -1, true);
      ctx.simd.v_xor_u32(gmask, gmask, all1);
      ctx.cc.vmaskmovps(r.ymm(), gmask.ymm(), x86::ptr(base, off, 2));
      if (op.pad_val != kInvalidVal) {
        ctx.cc.vblendvps(r.ymm(), vregs[op.pad_val].ymm(), r.ymm(), gmask.ymm());
      }
      return r;
    }

    // General hardware gather for varying offsets.
    if (op.pad_val != kInvalidVal) ctx.simd.v_mov(r, vregs[op.pad_val]);
    else ctx.simd.v_zero_f(r);

    ujit::Vec idx_v = ctx.simd.new_vec();
    if (op.offset_val != kInvalidVal) {
      ctx.simd.v_mov(idx_v, vregs[op.offset_val]);
    } else {
      x86::Gp off = emit_affine_offset(ctx.simd, indices, op.strides);
      ctx.simd.s_mov_u32(idx_v.xmm(), off.r32());
      ctx.simd.v_broadcast_u32(idx_v, idx_v.xmm());
      if (is_unit_off && lane_iota != nullptr) {
        ctx.simd.v_add_i32(idx_v, idx_v, *lane_iota);
      }
    }

    if (ctx.is_avx512) {
      x86::KReg k = ctx.cc.new_k16();
      if (has_mask) {
        ctx.cc.vptestmd(k, vregs[op.mask_val].zmm(), vregs[op.mask_val].zmm());
      } else {
        ctx.cc.kxnorw(k, k, k);
      }
      ctx.cc.k(k).vgatherdps(r.zmm(), x86::ptr(base, idx_v.zmm(), 2));
      return r;
    }

    ujit::Vec gmask = ctx.simd.new_vec();
    if (has_mask) {
      ujit::Vec zero = ctx.simd.new_vec();
      ctx.simd.v_zero_i(zero);
      ctx.simd.v_cmp_eq_u32(gmask, vregs[op.mask_val], zero);
      ujit::Vec all1 = emit_const_i32_vec(ctx.simd, -1, true);
      ctx.simd.v_xor_u32(gmask, gmask, all1);
    } else {
      gmask = emit_const_i32_vec(ctx.simd, -1, true);
    }
    ctx.cc.vgatherdps(r.ymm(), x86::ptr(base, idx_v.ymm(), 2), gmask.ymm());
    return r;
  }

  const bool guarded = (op.mask_val != kInvalidVal || op.bound_r != kInvalidVal || op.bound_c != kInvalidVal);
  if (guarded) {
    if (op.pad_val != kInvalidVal) ctx.simd.v_mov(r, vregs[op.pad_val]);
    else ctx.simd.v_zero_f(r);
    asmjit::Label l_skip = ctx.cc.new_label();
    emit_scalar_guard_check(ctx, op, vregs, l_skip);
    x86::Gp off = emit_offset_gp(ctx, op, indices, vregs);
    emit_scalar_load_typed(ctx, r, base, off, sdt);
    ctx.cc.bind(l_skip);
    return r;
  }

  x86::Gp off = emit_offset_gp(ctx, op, indices, vregs);
  emit_scalar_load_typed(ctx, r, base, off, sdt);
  return r;
}

void emit_store_scalar(EmitCtx& ctx, const StoreOp& op, const std::vector<x86::Gp>& indices,
                       const std::vector<ujit::Vec>& vregs, bool is_vec) {
  const DType sdt = ctx.ir.params[op.param_idx].storage_dtype;
  x86::Gp base = ctx.ptrs[op.param_idx];
  const ujit::Vec& val = vregs[op.value];

  if (is_vec) {
    x86::Gp off = emit_offset_gp(ctx, op, indices, vregs);
    emit_vec_store_typed(ctx, base, off, val, sdt);
    return;
  }

  const bool guarded = (op.mask_val != kInvalidVal || op.bound_r != kInvalidVal || op.bound_c != kInvalidVal);
  if (guarded) {
    asmjit::Label l_skip = ctx.cc.new_label();
    emit_scalar_guard_check(ctx, op, vregs, l_skip);
    x86::Gp off = emit_offset_gp(ctx, op, indices, vregs);
    emit_scalar_store_typed(ctx, base, off, val, sdt);
    ctx.cc.bind(l_skip);
    return;
  }

  x86::Gp off = emit_offset_gp(ctx, op, indices, vregs);
  emit_scalar_store_typed(ctx, base, off, val, sdt);
}

void emit_atomic_rmw(EmitCtx& ctx, const AtomicRmwOp& op, const std::vector<ujit::Vec>& vregs) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  asmjit::Label l_done = cc.new_label();

  if (op.mask_val != kInvalidVal) {
    x86::Gp mg = simd.new_gp32();
    simd.s_mov_u32(mg, vregs[op.mask_val].xmm());
    cc.test(mg, mg);
    cc.jz(l_done);
  }

  x86::Gp off32 = simd.new_gp32(), off64 = simd.new_gp64();
  simd.s_mov_u32(off32, vregs[op.offset_val].xmm());
  cc.movsxd(off64, off32);
  x86::Gp addr = simd.new_gp64();
  cc.lea(addr, x86::ptr(ctx.ptrs[op.param_idx], off64, 2));

  x86::Gp old_bits = simd.new_gp32();
  x86::Gp new_bits = simd.new_gp32();
  ujit::Vec old_f = simd.new_vec128();
  ujit::Vec res_f = simd.new_vec128();
  const ujit::Vec& val_f = vregs[op.value];

  cc.mov(old_bits, x86::dword_ptr(addr));
  asmjit::Label l_retry = cc.new_label();
  cc.bind(l_retry);
  simd.s_mov_u32(old_f.xmm(), old_bits);
  switch (op.op) {
    case AtomicOp::Add:  simd.s_add_f32(res_f, old_f, val_f); break;
    case AtomicOp::Max:  simd.s_max_f32(res_f, old_f, val_f); break;
    case AtomicOp::Min:  simd.s_min_f32(res_f, old_f, val_f); break;
    case AtomicOp::Exch: simd.v_mov(res_f, val_f); break;
  }
  simd.s_mov_u32(new_bits, res_f.xmm());
  cc.lock().cmpxchg(x86::dword_ptr(addr), new_bits, old_bits);
  cc.jne(l_retry);
  cc.bind(l_done);
}

}  // namespace tileir::ujit_detail
