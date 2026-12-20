module;

#include <asmjit/ujit.h>
#include <asmjit/x86.h>

module tileir.backend.cpu_ujit;

import std;
import :internal;
import :tile_fuse_internal;

namespace tileir::ujit_detail {

namespace {

void emit_kmask_avx512(EmitCtx& ctx, x86::KReg k_out, x86::Gp cc_g, x86::Gp bc,
                       x86::Gp c_gp, int32_t c_const, int32_t chunk_w) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  x86::Gp rem = simd.new_gp32();
  x86::Gp zero = simd.new_gp32();
  x86::Gp cap = simd.new_gp32();
  cc.mov(rem, bc);
  cc.sub(rem, cc_g);
  if (c_gp.is_valid()) cc.sub(rem, c_gp.r32());
  else if (c_const != 0) cc.sub(rem, c_const);
  cc.xor_(zero, zero);
  cc.cmp(rem, zero);
  cc.cmovl(rem, zero);
  simd.mov(cap, chunk_w);
  cc.cmp(rem, cap);
  cc.cmovg(rem, cap);
  x86::Gp rem64 = simd.new_gp64();
  cc.movsxd(rem64, rem);
  alignas(64) static constexpr uint16_t kMasks[32] = {
      0x0000, 0x0001, 0x0003, 0x0007, 0x000F, 0x001F, 0x003F, 0x007F,
      0x00FF, 0x01FF, 0x03FF, 0x07FF, 0x0FFF, 0x1FFF, 0x3FFF, 0x7FFF, 0xFFFF};
  x86::Mem m_tbl = cc.new_const(asmjit::ConstPoolScope::kLocal, kMasks, sizeof(kMasks));
  x86::Gp tbl_p = simd.new_gp64();
  cc.lea(tbl_p, m_tbl);
  cc.kmovw(k_out, x86::word_ptr(tbl_p, rem64, 1));
}

}  // namespace

StaticTailMask fuse_make_static_tail_mask(EmitCtx& ctx, int32_t rem) {
  StaticTailMask tm;
  tm.active = true;
  tm.rem = rem;
  if (ctx.is_avx512) {
    x86::Gp mg = ctx.simd.new_gp32();
    ctx.simd.mov(mg, static_cast<uint32_t>((1u << static_cast<uint32_t>(rem)) - 1u));
    tm.k_rem = ctx.cc.new_kw("st_tail_k");
    ctx.cc.kmovw(tm.k_rem, mg);
  } else {
    alignas(32) int32_t mask_arr[8] = {};
    for (int32_t i = 0; i < rem && i < 8; ++i) mask_arr[i] = -1;
    x86::Mem m = ctx.cc.new_const(asmjit::ConstPoolScope::kLocal, mask_arr, sizeof(mask_arr));
    tm.ymm_mask = ctx.simd.new_vec();
    ctx.simd.v_loaduvec_u32(tm.ymm_mask, m);
  }
  return tm;
}

ujit::Vec fuse_mask_reduce_lanes(EmitCtx& ctx, ReduceOp rop, const ujit::Vec& v,
                                 const StaticTailMask& tm) {
  ujit::Vec id_v = emit_const_pool_f32_vec(ctx, fuse_reduce_identity_f32(rop), true);
  ujit::Vec out = ctx.simd.new_vec();
  if (ctx.is_avx512) {
    ctx.simd.v_mov(out, id_v);
    ctx.cc.k(tm.k_rem).vmovaps(out.zmm(), v.zmm());
  } else {
    ctx.cc.vblendvps(out.ymm(), id_v.ymm(), v.ymm(), tm.ymm_mask.ymm());
  }
  return out;
}

ujit::Vec fuse_emit_boundary_chunk_load(EmitCtx& ctx, const MemOpState& ms,
                                        x86::Gp r_gp, x86::Gp c_gp, int32_t c_const,
                                        bool is_vec, x86::Gp scratch_ptr) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const int32_t chunk_w = is_vec ? ctx.vl : 1;
  const bool raw32 = (ms.sdt == DType::F32 || ms.sdt == DType::I32 || ms.sdt == DType::Index);

  x86::Gp eo = simd.new_gp64();
  if (c_gp.is_valid()) cc.lea(eo, x86::ptr(ms.row_off, c_gp));
  else if (c_const != 0) cc.lea(eo, x86::ptr(ms.row_off, c_const));
  else cc.mov(eo, ms.row_off);

  if (ctx.is_avx512 && is_vec && raw32 && ms.nonneg_coords) {
    ujit::Vec v = simd.new_vec();
    simd.v_mov(v, ms.pad_v);
    x86::Gp rr = simd.new_gp32();
    cc.mov(rr, ms.cr);
    if (r_gp.is_valid()) cc.add(rr, r_gp.r32());
    asmjit::Label l_skip = cc.new_label();
    cc.cmp(rr, ms.br);
    cc.jge(l_skip);
    x86::KReg km = cc.new_kw("cl_km");
    emit_kmask_avx512(ctx, km, ms.cc_g, ms.bc, c_gp, c_const, chunk_w);
    cc.k(km).vmovups(v.zmm(), x86::ptr(ms.base, eo, 2));
    cc.bind(l_skip);
    return v;
  }

  ujit::Vec v = is_vec ? simd.new_vec() : simd.new_vec128();
  asmjit::Label l_slow = cc.new_label();
  asmjit::Label l_done = cc.new_label();

  x86::Gp rr = simd.new_gp32();
  cc.mov(rr, ms.cr);
  if (r_gp.is_valid()) cc.add(rr, r_gp.r32());
  cc.test(rr, rr);
  cc.js(l_slow);
  cc.cmp(rr, ms.br);
  cc.jge(l_slow);

  x86::Gp cs = simd.new_gp32();
  cc.mov(cs, ms.cc_g);
  if (c_gp.is_valid()) cc.add(cs, c_gp.r32());
  else if (c_const != 0) cc.add(cs, c_const);
  cc.test(cs, cs);
  cc.js(l_slow);
  x86::Gp ce = simd.new_gp32();
  cc.lea(ce, x86::ptr(cs, chunk_w));
  cc.cmp(ce, ms.bc);
  cc.jg(l_slow);

  if (is_vec) emit_vec_load_typed(ctx, v, ms.base, eo, ms.sdt);
  else emit_scalar_load_typed(ctx, v, ms.base, eo, ms.sdt);
  cc.jmp(l_done);

  cc.bind(l_slow);
  if (!is_vec) {
    simd.v_mov(v, ms.pad_s);
  } else {
    simd.v_storeuvec_f32(x86::ptr(scratch_ptr, 0), ms.pad_v);
    asmjit::Label l_pad_only = cc.new_label();
    cc.test(rr, rr);
    cc.js(l_pad_only);
    cc.cmp(rr, ms.br);
    cc.jge(l_pad_only);

    x86::Gp l = simd.new_gp64();
    cc.xor_(l, l);
    asmjit::Label l_lane = cc.new_label(), l_lnext = cc.new_label(), l_ldone = cc.new_label();
    cc.bind(l_lane);
    cc.cmp(l, chunk_w);
    cc.jge(l_ldone);
    x86::Gp cl = simd.new_gp32();
    cc.mov(cl, cs);
    cc.add(cl, l.r32());
    cc.test(cl, cl);
    cc.js(l_lnext);
    cc.cmp(cl, ms.bc);
    cc.jge(l_lnext);
    {
      x86::Gp loff = simd.new_gp64();
      cc.lea(loff, x86::ptr(eo, l));
      ujit::Vec sv = simd.new_vec128();
      emit_scalar_load_typed(ctx, sv, ms.base, loff, ms.sdt);
      simd.v_storeu32_f32(x86::ptr(scratch_ptr, l, 2), sv);
    }
    cc.bind(l_lnext);
    cc.add(l, 1);
    cc.jmp(l_lane);
    cc.bind(l_ldone);
    cc.bind(l_pad_only);
    simd.v_loaduvec_f32(v, x86::ptr(scratch_ptr, 0));
  }
  cc.bind(l_done);
  return v;
}

void fuse_emit_boundary_chunk_store(EmitCtx& ctx, const MemOpState& ms, const ujit::Vec& val,
                                    x86::Gp r_gp, x86::Gp c_gp, int32_t c_const,
                                    bool is_vec, x86::Gp scratch_ptr) {
  auto& cc = ctx.cc;
  auto& simd = ctx.simd;
  const int32_t chunk_w = is_vec ? ctx.vl : 1;
  const bool raw32 = (ms.sdt == DType::F32 || ms.sdt == DType::I32 || ms.sdt == DType::Index);

  x86::Gp eo = simd.new_gp64();
  if (c_gp.is_valid()) cc.lea(eo, x86::ptr(ms.row_off, c_gp));
  else if (c_const != 0) cc.lea(eo, x86::ptr(ms.row_off, c_const));
  else cc.mov(eo, ms.row_off);

  if (ctx.is_avx512 && is_vec && raw32 && ms.nonneg_coords) {
    x86::Gp rr = simd.new_gp32();
    cc.mov(rr, ms.cr);
    if (r_gp.is_valid()) cc.add(rr, r_gp.r32());
    asmjit::Label l_skip = cc.new_label();
    cc.cmp(rr, ms.br);
    cc.jge(l_skip);
    x86::KReg km = cc.new_kw("cs_km");
    emit_kmask_avx512(ctx, km, ms.cc_g, ms.bc, c_gp, c_const, chunk_w);
    cc.k(km).vmovups(x86::ptr(ms.base, eo, 2), val.zmm());
    cc.bind(l_skip);
    return;
  }

  asmjit::Label l_slow = cc.new_label();
  asmjit::Label l_done = cc.new_label();
  x86::Gp rr = simd.new_gp32();
  cc.mov(rr, ms.cr);
  if (r_gp.is_valid()) cc.add(rr, r_gp.r32());
  cc.test(rr, rr);
  cc.js(l_done);
  cc.cmp(rr, ms.br);
  cc.jge(l_done);

  x86::Gp cs = simd.new_gp32();
  cc.mov(cs, ms.cc_g);
  if (c_gp.is_valid()) cc.add(cs, c_gp.r32());
  else if (c_const != 0) cc.add(cs, c_const);
  cc.test(cs, cs);
  cc.js(l_slow);
  x86::Gp ce = simd.new_gp32();
  cc.lea(ce, x86::ptr(cs, chunk_w));
  cc.cmp(ce, ms.bc);
  cc.jg(l_slow);

  if (is_vec) emit_vec_store_typed(ctx, ms.base, eo, val, ms.sdt);
  else emit_scalar_store_typed(ctx, ms.base, eo, val, ms.sdt);
  cc.jmp(l_done);

  cc.bind(l_slow);
  if (is_vec) {
    simd.v_storeuvec_f32(x86::ptr(scratch_ptr, 0), val);
    x86::Gp l = simd.new_gp64();
    cc.xor_(l, l);
    asmjit::Label l_lane = cc.new_label(), l_lnext = cc.new_label(), l_ldone = cc.new_label();
    cc.bind(l_lane);
    cc.cmp(l, chunk_w);
    cc.jge(l_ldone);
    x86::Gp cl = simd.new_gp32();
    cc.mov(cl, cs);
    cc.add(cl, l.r32());
    cc.test(cl, cl);
    cc.js(l_lnext);
    cc.cmp(cl, ms.bc);
    cc.jge(l_lnext);
    {
      x86::Gp loff = simd.new_gp64();
      cc.lea(loff, x86::ptr(eo, l));
      ujit::Vec sv = simd.new_vec128();
      simd.v_loadu32_f32(sv, x86::ptr(scratch_ptr, l, 2));
      emit_scalar_store_typed(ctx, ms.base, loff, sv, ms.sdt);
    }
    cc.bind(l_lnext);
    cc.add(l, 1);
    cc.jmp(l_lane);
    cc.bind(l_ldone);
  }
  cc.bind(l_done);
}

}  // namespace tileir::ujit_detail
