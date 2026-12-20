module tileir.backend.cuda_ptx.ptx;

import std;

namespace tileir::cuda {

std::string ptx_param_name_buf(uint32_t param_idx) {
  return std::format("p_buf_{}", param_idx);
}

std::string ptx_param_name_scalar(uint32_t scalar_idx) {
  return std::format("p_sc_{}", scalar_idx);
}

std::string emit_f32_to_bf16_bits(PtxBuilder& b, const std::string& f_reg) {
  // Round-to-nearest-even BF16 conversion (exact match with f32_to_bf16).
  std::string bits = b.new_r();
  std::string lsb = b.new_r();
  std::string bias = b.new_r();
  std::string out = b.new_rs();
  b.emit("mov.b32 {}, {};", bits, f_reg);
  b.emit("bfe.u32 {}, {}, 16, 1;", lsb, bits);
  b.emit("add.u32 {}, {}, 0x7FFF;", bias, lsb);
  b.emit("add.u32 {}, {}, {};", bits, bits, bias);
  b.emit("shr.u32 {}, {}, 16;", bits, bits);
  b.emit("cvt.u16.u32 {}, {};", out, bits);
  return out;
}

std::string emit_bf16_bits_to_f32(PtxBuilder& b, const std::string& b16_reg) {
  std::string u = b.new_r();
  std::string f = b.new_f();
  b.emit("cvt.u32.u16 {}, {};", u, b16_reg);
  b.emit("shl.b32 {}, {}, 16;", u, u);
  b.emit("mov.b32 {}, {};", f, u);
  return f;
}

std::string emit_f32_to_f16_bits(PtxBuilder& b, const std::string& f_reg) {
  std::string h = b.new_rs();
  b.emit("cvt.rn.f16.f32 {}, {};", h, f_reg);
  return h;
}

std::string emit_f16_bits_to_f32(PtxBuilder& b, const std::string& b16_reg) {
  std::string f = b.new_f();
  b.emit("cvt.f32.f16 {}, {};", f, b16_reg);
  return f;
}

std::string emit_load_global_addr(PtxBuilder& b, const std::string& base_rd,
                                  const std::string& elem_idx_r, DType storage_dt) {
  std::string off64 = b.new_rd();
  std::string addr = b.new_rd();
  const uint32_t eb = static_cast<uint32_t>(dtype_bytes(storage_dt));
  b.emit("mul.wide.s32 {}, {}, {};", off64, elem_idx_r, eb);
  b.emit("add.u64 {}, {}, {};", addr, base_rd, off64);
  return addr;
}

std::string emit_global_load_elem(PtxBuilder& b, const std::string& base_rd,
                                  const std::string& elem_idx_r, DType storage_dt,
                                  DType compute_dt, const std::string& pred,
                                  const std::string& pad_reg) {
  std::string addr = emit_load_global_addr(b, base_rd, elem_idx_r, storage_dt);
  std::string pfx = pred.empty() ? "" : std::format("@{} ", pred);

  if (dtype_is_int(compute_dt)) {
    std::string r = b.new_r();
    if (!pred.empty()) {
      b.emit("mov.s32 {}, {};", r, pad_reg.empty() ? "0" : pad_reg);
    }
    switch (storage_dt) {
      case DType::I32:
      case DType::Index:
        b.emit("{}ld.global.s32 {}, [{}];", pfx, r, addr);
        break;
      case DType::I64: {
        std::string rd = b.new_rd();
        b.emit("mov.s64 {}, 0;", rd);
        b.emit("{}ld.global.s64 {}, [{}];", pfx, rd, addr);
        b.emit("cvt.s32.s64 {}, {};", r, rd);
        break;
      }
      case DType::U16: {
        std::string h = b.new_rs();
        b.emit("mov.u16 {}, 0;", h);
        b.emit("{}ld.global.u16 {}, [{}];", pfx, h, addr);
        if (!pred.empty()) b.emit("{}cvt.u32.u16 {}, {};", pfx, r, h);
        else b.emit("cvt.u32.u16 {}, {};", r, h);
        break;
      }
      case DType::U8: {
        std::string u = b.new_rs();
        b.emit("mov.u16 {}, 0;", u);
        b.emit("{}ld.global.u8 {}, [{}];", pfx, u, addr);
        if (!pred.empty()) b.emit("{}cvt.u32.u16 {}, {};", pfx, r, u);
        else b.emit("cvt.u32.u16 {}, {};", r, u);
        break;
      }
      default:
        b.emit("{}ld.global.s32 {}, [{}];", pfx, r, addr);
        break;
    }
    return r;
  }

  // Float compute dtype (F32)
  std::string f = b.new_f();
  if (!pred.empty()) {
    b.emit("mov.f32 {}, {};", f, pad_reg.empty() ? ptx_float_lit(0.0f) : pad_reg);
  }
  switch (storage_dt) {
    case DType::F32:
      b.emit("{}ld.global.f32 {}, [{}];", pfx, f, addr);
      break;
    case DType::BF16: {
      std::string h = b.new_rs();
      b.emit("mov.b16 {}, 0;", h);
      b.emit("{}ld.global.b16 {}, [{}];", pfx, h, addr);
      std::string cv = emit_bf16_bits_to_f32(b, h);
      if (!pred.empty()) b.emit("{}mov.f32 {}, {};", pfx, f, cv);
      else b.emit("mov.f32 {}, {};", f, cv);
      break;
    }
    case DType::F16: {
      std::string h = b.new_rs();
      b.emit("mov.b16 {}, 0;", h);
      b.emit("{}ld.global.b16 {}, [{}];", pfx, h, addr);
      std::string cv = emit_f16_bits_to_f32(b, h);
      if (!pred.empty()) b.emit("{}mov.f32 {}, {};", pfx, f, cv);
      else b.emit("mov.f32 {}, {};", f, cv);
      break;
    }
    case DType::I32:
    case DType::Index: {
      std::string r = b.new_r();
      b.emit("mov.s32 {}, 0;", r);
      b.emit("{}ld.global.s32 {}, [{}];", pfx, r, addr);
      b.emit("{}cvt.rn.f32.s32 {}, {};", pfx, f, r);
      break;
    }
    case DType::U16: {
      std::string h = b.new_rs();
      b.emit("mov.u16 {}, 0;", h);
      b.emit("{}ld.global.u16 {}, [{}];", pfx, h, addr);
      b.emit("{}cvt.rn.f32.u16 {}, {};", pfx, f, h);
      break;
    }
    case DType::U8: {
      std::string h = b.new_rs();
      b.emit("mov.u16 {}, 0;", h);
      b.emit("{}ld.global.u8 {}, [{}];", pfx, h, addr);
      b.emit("{}cvt.rn.f32.u16 {}, {};", pfx, f, h);
      break;
    }
    case DType::I64: {
      std::string rd = b.new_rd();
      b.emit("mov.s64 {}, 0;", rd);
      b.emit("{}ld.global.s64 {}, [{}];", pfx, rd, addr);
      b.emit("{}cvt.rn.f32.s64 {}, {};", pfx, f, rd);
      break;
    }
  }
  return f;
}

void emit_global_store_elem(PtxBuilder& b, const std::string& base_rd,
                            const std::string& elem_idx_r, const std::string& val_reg,
                            DType storage_dt, DType compute_dt,
                            const std::string& pred) {
  std::string addr = emit_load_global_addr(b, base_rd, elem_idx_r, storage_dt);
  std::string pfx = pred.empty() ? "" : std::format("@{} ", pred);

  if (dtype_is_int(compute_dt)) {
    switch (storage_dt) {
      case DType::I32:
      case DType::Index:
        b.emit("{}st.global.s32 [{}], {};", pfx, addr, val_reg);
        break;
      case DType::I64: {
        std::string rd = b.new_rd();
        b.emit("cvt.s64.s32 {}, {};", rd, val_reg);
        b.emit("{}st.global.s64 [{}], {};", pfx, addr, rd);
        break;
      }
      case DType::U16: {
        std::string h = b.new_rs();
        b.emit("cvt.u16.u32 {}, {};", h, val_reg);
        b.emit("{}st.global.u16 [{}], {};", pfx, addr, h);
        break;
      }
      case DType::U8: {
        std::string h = b.new_rs();
        b.emit("cvt.u16.u32 {}, {};", h, val_reg);
        b.emit("{}st.global.u8 [{}], {};", pfx, addr, h);
        break;
      }
      default:
        b.emit("{}st.global.s32 [{}], {};", pfx, addr, val_reg);
        break;
    }
    return;
  }

  switch (storage_dt) {
    case DType::F32:
      b.emit("{}st.global.f32 [{}], {};", pfx, addr, val_reg);
      break;
    case DType::BF16: {
      std::string h = emit_f32_to_bf16_bits(b, val_reg);
      b.emit("{}st.global.b16 [{}], {};", pfx, addr, h);
      break;
    }
    case DType::F16: {
      std::string h = emit_f32_to_f16_bits(b, val_reg);
      b.emit("{}st.global.b16 [{}], {};", pfx, addr, h);
      break;
    }
    case DType::I32:
    case DType::Index: {
      std::string r = b.new_r();
      b.emit("cvt.rzi.s32.f32 {}, {};", r, val_reg);
      b.emit("{}st.global.s32 [{}], {};", pfx, addr, r);
      break;
    }
    case DType::U16: {
      std::string h = b.new_rs();
      b.emit("cvt.rzi.u16.f32 {}, {};", h, val_reg);
      b.emit("{}st.global.u16 [{}], {};", pfx, addr, h);
      break;
    }
    case DType::U8: {
      std::string h = b.new_rs();
      b.emit("cvt.rzi.u16.f32 {}, {};", h, val_reg);
      b.emit("{}st.global.u8 [{}], {};", pfx, addr, h);
      break;
    }
    case DType::I64: {
      std::string rd = b.new_rd();
      b.emit("cvt.rzi.s64.f32 {}, {};", rd, val_reg);
      b.emit("{}st.global.s64 [{}], {};", pfx, addr, rd);
      break;
    }
  }
}

void emit_global_load_f32x4(PtxBuilder& b, const std::string& addr_rd,
                            std::array<std::string, 4>& dst_f,
                            const std::string& pred) {
  for (auto& s : dst_f) s = b.new_f();
  std::string pfx = pred.empty() ? "" : std::format("@{} ", pred);
  b.emit("{}ld.global.v4.f32 {{{}, {}, {}, {}}}, [{}];",
         pfx, dst_f[0], dst_f[1], dst_f[2], dst_f[3], addr_rd);
}

void emit_global_store_f32x4(PtxBuilder& b, const std::string& addr_rd,
                             const std::array<std::string, 4>& src_f,
                             const std::string& pred) {
  std::string pfx = pred.empty() ? "" : std::format("@{} ", pred);
  b.emit("{}st.global.v4.f32 [{}], {{{}, {}, {}, {}}};",
         pfx, addr_rd, src_f[0], src_f[1], src_f[2], src_f[3]);
}

void emit_cp_async_16b(PtxBuilder& b, const std::string& smem_u32,
                       const std::string& gmem_rd, const std::string& src_size_r,
                       bool l2_prefetch_128b) {
  const char* cache = l2_prefetch_128b ? ".L2::128B" : "";
  if (src_size_r.empty()) {
    b.emit("cp.async.cg.shared.global{} [{}], [{}], 16;", cache, smem_u32, gmem_rd);
  } else {
    b.emit("cp.async.cg.shared.global{} [{}], [{}], 16, {};", cache, smem_u32, gmem_rd, src_size_r);
  }
}

void emit_cp_async_commit(PtxBuilder& b) {
  b.line("cp.async.commit_group;");
}

void emit_cp_async_wait(PtxBuilder& b, uint32_t pending_groups) {
  b.emit("cp.async.wait_group {};", pending_groups);
}

void emit_bar_sync(PtxBuilder& b, uint32_t barrier_id) {
  b.emit("bar.sync {};", barrier_id);
}

std::string emit_swizzled_smem_offset(PtxBuilder& b, const std::string& smem_base_u32,
                                      const std::string& row_r, const std::string& col_r,
                                      uint32_t row_stride_elems, uint32_t elem_bytes,
                                      uint32_t swizzle_mask_chunks) {
  const uint32_t chunk_elems = std::max(1u, 16u / elem_bytes);
  std::string c_eff = col_r;
  if (swizzle_mask_chunks > 0) {
    // chunk = col / chunk_elems; chunk ^= (row & mask); col_swz = (chunk * chunk_elems) | (col % chunk_elems)
    std::string chunk = b.new_r();
    std::string r_mask = b.new_r();
    std::string swz_chunk = b.new_r();
    std::string rem = b.new_r();
    std::string shifted = b.new_r();
    b.emit("shr.u32 {}, {}, {};", chunk, col_r, std::countr_zero(chunk_elems));
    b.emit("and.b32 {}, {}, {};", r_mask, row_r, swizzle_mask_chunks);
    b.emit("xor.b32 {}, {}, {};", swz_chunk, chunk, r_mask);
    b.emit("shl.b32 {}, {}, {};", shifted, swz_chunk, std::countr_zero(chunk_elems));
    b.emit("and.b32 {}, {}, {};", rem, col_r, chunk_elems - 1u);
    c_eff = b.new_r();
    b.emit("or.b32 {}, {}, {};", c_eff, shifted, rem);
  }
  std::string row_off = b.new_r();
  std::string elem_off = b.new_r();
  std::string byte_off = b.new_r();
  std::string addr = b.new_r();
  b.emit("mad.lo.u32 {}, {}, {}, {};", row_off, row_r, row_stride_elems, c_eff);
  (void)elem_off;
  b.emit("shl.b32 {}, {}, {};", byte_off, row_off, std::countr_zero(elem_bytes));
  b.emit("add.u32 {}, {}, {};", addr, smem_base_u32, byte_off);
  return addr;
}

std::string emit_swizzled_smem_offset(PtxBuilder& b, const std::string& smem_base_u32,
                                      const std::string& row_r, const std::string& col_r,
                                      const SharedLayout& sl) {
  const uint32_t swz_mask = (sl.swizzle_bits > 0) ? ((1u << sl.swizzle_bits) - 1u) : 0u;
  return emit_swizzled_smem_offset(b, smem_base_u32, row_r, col_r,
                                   sl.row_stride_elems, sl.elem_bytes, swz_mask);
}

void emit_ldmatrix_x4(PtxBuilder& b, const std::array<std::string, 4>& dst,
                      const std::string& smem_u32, bool trans) {
  b.emit("ldmatrix.sync.aligned.m8n8.x4{}.shared.b16 {{{}, {}, {}, {}}}, [{}];",
         trans ? ".trans" : "", dst[0], dst[1], dst[2], dst[3], smem_u32);
}

void emit_ldmatrix_x2(PtxBuilder& b, const std::array<std::string, 2>& dst,
                      const std::string& smem_u32, bool trans) {
  b.emit("ldmatrix.sync.aligned.m8n8.x2{}.shared.b16 {{{}, {}}}, [{}];",
         trans ? ".trans" : "", dst[0], dst[1], smem_u32);
}

}  // namespace tileir::cuda
