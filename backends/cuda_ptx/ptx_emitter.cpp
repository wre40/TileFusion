module tileir.backend.cuda_ptx.ptx;

import std;

namespace tileir::cuda {

std::string PtxBuilder::finish(std::string_view entry_name, const GpuArchDesc& arch,
                               const std::string& params_decl,
                               bool uses_dynamic_smem,
                               uint32_t max_ntid) const {
  std::string out;
  out.reserve(body.size() + 512);
  out += std::format(".version {}\n.target {}\n.address_size 64\n\n",
                     arch.ptx_version, arch.target_str);
  if (uses_dynamic_smem) out += ".extern .shared .align 128 .b8 smem[];\n\n";
  out += std::format(".visible .entry {}({})\n", entry_name, params_decl);
  if (max_ntid > 0) out += std::format(".maxntid {}, 1, 1\n", max_ntid);
  out += "{\n";
  if (n_r_ > 0) out += std::format("  .reg .b32 %r<{}>;\n", n_r_);
  if (n_rd_ > 0) out += std::format("  .reg .b64 %rd<{}>;\n", n_rd_);
  if (n_f_ > 0) out += std::format("  .reg .f32 %f<{}>;\n", n_f_);
  if (n_p_ > 0) out += std::format("  .reg .pred %p<{}>;\n", n_p_);
  if (n_rs_ > 0) out += std::format("  .reg .b16 %rs<{}>;\n", n_rs_);
  out += body;
  out += "}\n";
  return out;
}

namespace {

std::string build_params_decl(const GpuIR& ir) {
  std::string s;
  for (uint32_t i = 0; i < ir.params.size(); ++i) {
    if (ir.params[i].space != MemSpace::Global) continue;
    if (!s.empty()) s += ", ";
    s += std::format(".param .u64 {}", ptx_param_name_buf(i));
  }
  for (uint32_t i = 0; i < ir.scalar_names.size(); ++i) {
    if (!s.empty()) s += ", ";
    s += std::format(".param .f32 {}", ptx_param_name_scalar(i));
  }
  return s;
}

}  // namespace

std::string PtxEmitCtx::to_f32(const std::string& reg, DType dt) {
  if (!dtype_is_int(dt)) return reg;
  std::string f = b.new_f();
  b.emit("cvt.rn.f32.s32 {}, {};", f, reg);
  return f;
}

std::string PtxEmitCtx::compute_spatial_offset(const Strides& strides) {
  std::string off = b.new_r();
  b.emit("mov.s32 {}, 0;", off);
  for (size_t d = 0; d < strides.size() && d < spatial_coords.size(); ++d) {
    if (strides[d] == 0) continue;
    if (strides[d] == 1) b.emit("add.s32 {}, {}, {};", off, off, spatial_coords[d]);
    else b.emit("mad.lo.s32 {}, {}, {}, {};", off, spatial_coords[d], strides[d], off);
  }
  return off;
}

Result<void> PtxEmitCtx::emit_region(GpuRegId rid, bool in_coop_loop,
                                     const std::string& coop_col, uint32_t vec_w) {
  for (GpuOpId oid : ir.regions[rid].ops) {
    const GpuOp& op = ir.ops[oid];
    if (op.erased) continue;

    if (op.is<GpuBlockIdOp>()) {
      const auto& bi = op.as<GpuBlockIdOp>();
      std::string r = b.new_r();
      if (per_thread_grid) {
        const uint32_t rank = static_cast<uint32_t>(ir.launch_grid.size());
        const uint32_t orig_d = (bi.logical_dim >= 0 && static_cast<uint32_t>(bi.logical_dim) < rank)
                                    ? static_cast<uint32_t>(bi.logical_dim)
                                    : ((rank == 1) ? 0u : (rank == 2 ? (bi.dim == 1 ? 0u : 1u)
                                                                     : (bi.dim == 2 ? 0u : (bi.dim == 1 ? 1u : 2u))));
        if (bi.scale == 1) b.emit("mov.s32 {}, {};", r, spatial_coords[orig_d]);
        else b.emit("mul.lo.s32 {}, {}, {};", r, spatial_coords[orig_d], bi.scale);
      } else {
        const char* axis = (bi.dim == 0) ? "x" : (bi.dim == 1 ? "y" : "z");
        b.emit("mov.u32 {}, %ctaid.{};", r, axis);
        if (bi.scale != 1) b.emit("mul.lo.u32 {}, {}, {};", r, r, bi.scale);
      }
      vals[bi.output] = {ValRepr::Kind::Scalar, DType::Index, {1}, ScalarLayout{true}, {r}, {}, {}, false};
    } else if (op.is<GpuThreadIdOp>()) {
      vals[op.as<GpuThreadIdOp>().output] = {ValRepr::Kind::Scalar, DType::Index, {1}, ScalarLayout{false}, {tid_r}, {}, {}, false};
    } else if (op.is<GpuSwizzledBlockIdOp>()) {
      const auto& sw = op.as<GpuSwizzledBlockIdOp>();
      std::string bid = b.new_r(), pid_m = b.new_r(), pid_n = b.new_r();
      b.emit("mov.u32 {}, %ctaid.x;", bid);
      if (sw.group_m <= 1 || sw.grid_m <= 1 || sw.grid_n <= 1) {
        b.emit("div.u32 {}, {}, {};", pid_m, bid, sw.grid_n);
        b.emit("rem.u32 {}, {}, {};", pid_n, bid, sw.grid_n);
      } else {
        const uint32_t npg = sw.group_m * sw.grid_n;
        std::string gid = b.new_r(), fm = b.new_r(), rm = b.new_r(), gsz = b.new_r(), ig = b.new_r(), ro = b.new_r();
        b.emit("div.u32 {}, {}, {};", gid, bid, npg);
        b.emit("mul.lo.u32 {}, {}, {};", fm, gid, sw.group_m);
        b.emit("sub.u32 {}, {}, {};", rm, sw.grid_m, fm);
        b.emit("min.u32 {}, {}, {};", gsz, rm, sw.group_m);
        b.emit("rem.u32 {}, {}, {};", ig, bid, npg);
        b.emit("rem.u32 {}, {}, {};", ro, ig, gsz);
        b.emit("add.u32 {}, {}, {};", pid_m, fm, ro);
        b.emit("div.u32 {}, {}, {};", pid_n, ig, gsz);
      }
      vals[sw.out_pid_m] = {ValRepr::Kind::Scalar, DType::Index, {1}, ScalarLayout{true}, {pid_m}, {}, {}, false};
      vals[sw.out_pid_n] = {ValRepr::Kind::Scalar, DType::Index, {1}, ScalarLayout{true}, {pid_n}, {}, {}, false};
    } else if (op.is<GpuConstF32Op>()) {
      const auto& c = op.as<GpuConstF32Op>();
      const auto& gv = ir.values[c.output];
      std::string f = b.new_f();
      if (c.scalar_idx >= 0) b.emit("mov.f32 {}, {};", f, scalar_vals[c.scalar_idx]);
      else b.emit("mov.f32 {}, {};", f, ptx_float_lit(c.value));
      vals[c.output] = {ValRepr::Kind::Scalar, gv.dtype, gv.shape, gv.layout, {f}, {}, {}, false};
    } else if (op.is<GpuConstI32Op>()) {
      const auto& c = op.as<GpuConstI32Op>();
      const auto& gv = ir.values[c.output];
      std::string r = b.new_r();
      if (c.scalar_idx >= 0) b.emit("cvt.rzi.s32.f32 {}, {};", r, scalar_vals[c.scalar_idx]);
      else b.emit("mov.s32 {}, {};", r, c.value);
      vals[c.output] = {ValRepr::Kind::Scalar, gv.dtype, gv.shape, gv.layout, {r}, {}, {}, false};
    } else if (op.is<GpuSmemAllocOp>()) {
      const auto& sa = op.as<GpuSmemAllocOp>();
      std::string ptr = b.new_r();
      if (sa.offset_bytes == 0) b.emit("mov.u32 {}, {};", ptr, smem_base_r);
      else b.emit("add.u32 {}, {}, {};", ptr, smem_base_r, sa.offset_bytes);
      vals[sa.output] = {ValRepr::Kind::SmemPtr, sa.elem_dtype, sa.tile_shape, sa.layout, {ptr}, ptr, sa.layout, true};
    } else if (op.is<GpuSmemViewOp>()) {
      const auto& sv = op.as<GpuSmemViewOp>();
      const ValRepr& base = vals[sv.alloc];
      const auto& alloc_op = std::get<GpuSmemAllocOp>(ir.ops[ir.values[sv.alloc].def_op].payload);
      std::string ptr = base.scalar();
      if (sv.stage_val != kInvalidGpuVal) {
        if (auto c_st = gpu_const_i32_of(ir, sv.stage_val)) {
          const uint64_t byte_off = static_cast<uint64_t>(*c_st) * alloc_op.bytes_per_stage;
          if (byte_off > 0) { ptr = b.new_r(); b.emit("add.u32 {}, {}, {};", ptr, base.scalar(), byte_off); }
        } else {
          std::string off = b.new_r();
          ptr = b.new_r();
          b.emit("mul.lo.u32 {}, {}, {};", off, vals[sv.stage_val].scalar(), alloc_op.bytes_per_stage);
          b.emit("add.u32 {}, {}, {};", ptr, base.scalar(), off);
        }
      }
      vals[sv.output] = {ValRepr::Kind::SmemPtr, base.dtype, sv.shape, base.smem_layout, {ptr}, ptr, base.smem_layout, true};
    } else if (op.is<GpuSmemLoadOp>()) {
      const auto& sl = op.as<GpuSmemLoadOp>();
      const GpuValue& ov = ir.values[sl.output];
      const ValRepr& vw = vals[sl.view];
      if (std::holds_alternative<MmaLayout>(ov.layout)) {
        const MmaAtomDesc* atom = select_mma_atom(arch, std::get<MmaLayout>(ov.layout).dtype, true);
        if (atom && atom->stream_k_slices) {
          ValRepr r = vw;
          r.kind = ValRepr::Kind::MmaFrag;
          r.layout = ov.layout; r.shape = ov.shape;
          r.smem_backed = true; r.is_transposed = sl.is_transposed; r.use_ldmatrix = sl.use_ldmatrix;
          vals[sl.output] = std::move(r);
        } else {
          auto r = emit_smem_load_mma(b, sl, ov, vw, arch, tid_r, sl.is_transposed);
          if (!r) return std::unexpected(r.error());
          vals[sl.output] = std::move(*r);
        }
      } else {
        ValRepr r = vw; r.layout = ov.layout; r.smem_backed = true;
        vals[sl.output] = std::move(r);
      }
    } else if (op.is<GpuSmemStoreOp>()) {
      emit_smem_store_reg_tile(op.as<GpuSmemStoreOp>());
    } else if (op.is<GpuAsyncCopyOp>()) {
      emit_async_copy(op.as<GpuAsyncCopyOp>());
    } else if (op.is<GpuAsyncCommitOp>()) {
      emit_cp_async_commit(b);
    } else if (op.is<GpuAsyncWaitOp>()) {
      emit_cp_async_wait(b, op.as<GpuAsyncWaitOp>().pending_groups);
    } else if (op.is<GpuBarrierOp>()) {
      emit_bar_sync(b, 0);
    } else if (op.is<GpuConvertLayoutOp>()) {
      const auto& cl = op.as<GpuConvertLayoutOp>();
      const ValRepr& src = vals[cl.input];
      const GpuValue& ov = ir.values[cl.output];
      if (std::holds_alternative<MmaLayout>(cl.target_layout) && src.kind == ValRepr::Kind::Scalar) {
        const auto& ml = std::get<MmaLayout>(cl.target_layout);
        const uint32_t m_a = (static_cast<uint32_t>(ov.shape[0]) / std::max(1u, ml.warps_m)) / ml.mma_m;
        const uint32_t n_a = (static_cast<uint32_t>(ov.shape[1]) / std::max(1u, ml.warps_n)) / ml.mma_n;
        ValRepr out{ValRepr::Kind::MmaFrag, ov.dtype, ov.shape, cl.target_layout, {}, {}, {}, false};
        out.regs.resize(m_a * n_a * 4u);
        for (auto& r : out.regs) { r = b.new_f(); b.emit("mov.f32 {}, {};", r, src.scalar()); }
        vals[cl.output] = std::move(out);
      } else {
        vals[cl.output] = src;
      }
    } else if (op.is<GpuMmaOp>()) {
      const auto& m = op.as<GpuMmaOp>();
      auto r = emit_mma_op(b, m, ir.values[m.output], vals[m.lhs], vals[m.rhs],
                           (m.acc != kInvalidGpuVal) ? &vals[m.acc] : nullptr,
                           arch, tid_r, block_threads);
      if (!r) return std::unexpected(r.error());
      vals[m.output] = std::move(*r);
    } else if (op.is<GpuGlobalLoadOp>()) {
      const auto& gl = op.as<GpuGlobalLoadOp>();
      const auto& bp = ir.params[gl.param_idx];
      const GpuValue& ov = ir.values[gl.output];
      if (gl.tile_shape.size() == 2 && !in_coop_loop && !per_thread_grid && is_mma_layout(ov.layout)) {
        vals[gl.output] = emit_load_mma_accum(gl, ov);
      } else if (gl.tile_shape.size() == 2 && !in_coop_loop && !per_thread_grid && is_blocked_layout(ov.layout)) {
        vals[gl.output] = emit_load_reg_tile(gl, ov);
      } else if (gl.tile_shape.size() == 2 && !in_coop_loop && per_thread_grid) {
        const uint32_t tm = static_cast<uint32_t>(std::max(1, gl.tile_shape[0]));
        const uint32_t tn = static_cast<uint32_t>(std::max(1, gl.tile_shape[1]));
        const int32_t sr = gl.strides.size() > 0 ? gl.strides[0] : static_cast<int32_t>(tn);
        const int32_t sc = gl.strides.size() > 1 ? gl.strides[1] : 1;
        std::string base_ptr = buf_ptrs[gl.param_idx];
        if (gl.offset_val != kInvalidGpuVal) {
          std::string boff = b.new_rd(), nptr = b.new_rd();
          b.emit("mul.wide.s32 {}, {}, {};", boff, vals[gl.offset_val].scalar(), dtype_bytes(bp.storage_dtype));
          b.emit("add.u64 {}, {}, {};", nptr, base_ptr, boff);
          base_ptr = nptr;
        }
        std::string cr0 = (gl.coord_r != kInvalidGpuVal) ? vals[gl.coord_r].scalar() : "0";
        std::string cc0 = (gl.coord_c != kInvalidGpuVal) ? vals[gl.coord_c].scalar() : "0";
        std::string pad_r = (gl.pad_val != kInvalidGpuVal) ? vals[gl.pad_val].scalar() : "";
        ValRepr out{ValRepr::Kind::RegTile, ov.dtype, gl.tile_shape, ov.layout, {}, {}, {}, false};
        out.regs.reserve(static_cast<size_t>(tm) * tn);
        for (uint32_t mi = 0; mi < tm; ++mi) {
          std::string gr = b.new_r(), row_off = b.new_r();
          b.emit("add.s32 {}, {}, {};", gr, cr0, mi);
          b.emit("mul.lo.s32 {}, {}, {};", row_off, gr, sr);
          for (uint32_t ni = 0; ni < tn; ++ni) {
            std::string gc = b.new_r(), idx_r = b.new_r();
            b.emit("add.s32 {}, {}, {};", gc, cc0, ni);
            b.emit("mad.lo.s32 {}, {}, {}, {};", idx_r, gc, sc, row_off);
            std::string pred;
            if (gl.static_bound_r > 0 || gl.static_bound_c > 0) {
              pred = b.new_p();
              b.emit("setp.lt.s32 {}, {}, {};", pred, gr, gl.static_bound_r > 0 ? gl.static_bound_r : 0x7fffffff);
              if (gl.static_bound_c > 0) { std::string pc = b.new_p(); b.emit("setp.lt.s32 {}, {}, {};", pc, gc, gl.static_bound_c); b.emit("and.pred {}, {}, {};", pred, pred, pc); }
            }
            out.regs.push_back(emit_global_load_elem(b, base_ptr, idx_r, bp.storage_dtype, ov.dtype, pred, pad_r));
          }
        }
        vals[gl.output] = std::move(out);
      } else if (vec_w == 4 && ((in_coop_loop && gl.tile_shape.size() == 2 && gl.tile_shape[0] == 1) || (per_thread_grid && !in_coop_loop))) {
        std::string idx_r;
        if (in_coop_loop) {
          std::string cr = (gl.coord_r != kInvalidGpuVal) ? vals[gl.coord_r].scalar() : "0";
          const int32_t sr = gl.strides.size() > 0 ? gl.strides[0] : 0;
          if (sr == 0) idx_r = coop_col;
          else { idx_r = b.new_r(); b.emit("mad.lo.s32 {}, {}, {}, {};", idx_r, cr, sr, coop_col); }
        } else {
          idx_r = (gl.offset_val != kInvalidGpuVal) ? vals[gl.offset_val].scalar() : compute_spatial_offset(gl.strides);
        }
        std::array<std::string, 4> f4;
        emit_global_load_f32x4(b, emit_load_global_addr(b, buf_ptrs[gl.param_idx], idx_r, DType::F32), f4);
        ValRepr out{ValRepr::Kind::RegTile, ov.dtype, ov.shape, ov.layout, {}, {}, {}, false};
        out.regs.assign(f4.begin(), f4.end());
        vals[gl.output] = std::move(out);
      } else {
        std::string idx_r;
        if (gl.tile_shape.size() == 2 && gl.tile_shape[0] == 1 && in_coop_loop) {
          std::string cr = (gl.coord_r != kInvalidGpuVal) ? vals[gl.coord_r].scalar() : "0";
          const int32_t sr = gl.strides.size() > 0 ? gl.strides[0] : 0, sc = gl.strides.size() > 1 ? gl.strides[1] : 1;
          idx_r = b.new_r();
          if (sr == 0) b.emit("mul.lo.s32 {}, {}, {};", idx_r, coop_col, sc);
          else { std::string t = b.new_r(); b.emit("mul.lo.s32 {}, {}, {};", t, cr, sr); b.emit("mad.lo.s32 {}, {}, {}, {};", idx_r, coop_col, sc, t); }
          if (gl.offset_val != kInvalidGpuVal) b.emit("add.s32 {}, {}, {};", idx_r, idx_r, vals[gl.offset_val].scalar());
        } else if (gl.coord_addr && gl.coord_r != kInvalidGpuVal && gl.coord_c != kInvalidGpuVal) {
          idx_r = b.new_r();
          std::string t = b.new_r();
          b.emit("mul.lo.s32 {}, {}, {};", t, vals[gl.coord_r].scalar(), gl.strides.size() > 0 ? gl.strides[0] : 0);
          b.emit("mad.lo.s32 {}, {}, {}, {};", idx_r, vals[gl.coord_c].scalar(), gl.strides.size() > 1 ? gl.strides[1] : 1, t);
          if (gl.offset_val != kInvalidGpuVal) b.emit("add.s32 {}, {}, {};", idx_r, idx_r, vals[gl.offset_val].scalar());
        } else {
          idx_r = (gl.offset_val != kInvalidGpuVal) ? vals[gl.offset_val].scalar() : compute_spatial_offset(gl.strides);
        }
        std::string pred, pad_r;
        if (gl.mask_val != kInvalidGpuVal) { pred = b.new_p(); b.emit("setp.ne.s32 {}, {}, 0;", pred, vals[gl.mask_val].scalar()); }
        if (gl.pad_val != kInvalidGpuVal) pad_r = vals[gl.pad_val].scalar();
        vals[gl.output] = {ValRepr::Kind::Scalar, ov.dtype, ov.shape, ov.layout,
                           {emit_global_load_elem(b, buf_ptrs[gl.param_idx], idx_r, bp.storage_dtype, ov.dtype, pred, pad_r)},
                           {}, {}, false};
      }
    } else if (op.is<GpuGlobalStoreOp>()) {
      const auto& gs = op.as<GpuGlobalStoreOp>();
      const ValRepr& src = vals[gs.value];
      if (src.kind == ValRepr::Kind::MmaFrag) {
        emit_store_mma_accum(gs, src);
      } else if (src.kind == ValRepr::Kind::RegTile && gs.tile_shape.size() == 2 && !in_coop_loop && per_thread_grid) {
        const auto& bp = ir.params[gs.param_idx];
        const uint32_t tm = static_cast<uint32_t>(std::max(1, gs.tile_shape[0])), tn = static_cast<uint32_t>(std::max(1, gs.tile_shape[1]));
        const int32_t sr = gs.strides.size() > 0 ? gs.strides[0] : static_cast<int32_t>(tn), sc = gs.strides.size() > 1 ? gs.strides[1] : 1;
        std::string base_ptr = buf_ptrs[gs.param_idx];
        if (gs.offset_val != kInvalidGpuVal) {
          std::string boff = b.new_rd(), nptr = b.new_rd();
          b.emit("mul.wide.s32 {}, {}, {};", boff, vals[gs.offset_val].scalar(), dtype_bytes(bp.storage_dtype));
          b.emit("add.u64 {}, {}, {};", nptr, base_ptr, boff);
          base_ptr = nptr;
        }
        std::string cr0 = (gs.coord_r != kInvalidGpuVal) ? vals[gs.coord_r].scalar() : "0";
        std::string cc0 = (gs.coord_c != kInvalidGpuVal) ? vals[gs.coord_c].scalar() : "0";
        for (uint32_t mi = 0; mi < tm; ++mi) {
          std::string gr = b.new_r(), row_off = b.new_r();
          b.emit("add.s32 {}, {}, {};", gr, cr0, mi);
          b.emit("mul.lo.s32 {}, {}, {};", row_off, gr, sr);
          for (uint32_t ni = 0; ni < tn; ++ni) {
            std::string gc = b.new_r(), idx_r = b.new_r();
            b.emit("add.s32 {}, {}, {};", gc, cc0, ni);
            b.emit("mad.lo.s32 {}, {}, {}, {};", idx_r, gc, sc, row_off);
            std::string pred;
            if (gs.static_bound_r > 0 || gs.static_bound_c > 0) {
              pred = b.new_p();
              b.emit("setp.lt.s32 {}, {}, {};", pred, gr, gs.static_bound_r > 0 ? gs.static_bound_r : 0x7fffffff);
              if (gs.static_bound_c > 0) { std::string pc = b.new_p(); b.emit("setp.lt.s32 {}, {}, {};", pc, gc, gs.static_bound_c); b.emit("and.pred {}, {}, {};", pred, pred, pc); }
            }
            emit_global_store_elem(b, base_ptr, idx_r, src.regs[src.regs.size() == 1 ? 0 : static_cast<size_t>(mi) * tn + ni], bp.storage_dtype, src.dtype, pred);
          }
        }
      } else if (src.kind == ValRepr::Kind::RegTile && gs.tile_shape.size() == 2 && !in_coop_loop) {
        emit_store_reg_tile(gs, src);
      } else if (vec_w == 4 && ((in_coop_loop && gs.tile_shape.size() == 2 && gs.tile_shape[0] == 1) || (per_thread_grid && !in_coop_loop))) {
        std::string idx_r;
        if (in_coop_loop) {
          std::string cr = (gs.coord_r != kInvalidGpuVal) ? vals[gs.coord_r].scalar() : "0";
          const int32_t sr = gs.strides.size() > 0 ? gs.strides[0] : 0;
          if (sr == 0) idx_r = coop_col;
          else { idx_r = b.new_r(); b.emit("mad.lo.s32 {}, {}, {}, {};", idx_r, cr, sr, coop_col); }
        } else {
          idx_r = (gs.offset_val != kInvalidGpuVal) ? vals[gs.offset_val].scalar() : compute_spatial_offset(gs.strides);
        }
        std::array<std::string, 4> f4{src.regs[src.regs.size() == 1 ? 0 : 0], src.regs[src.regs.size() == 1 ? 0 : 1],
                                      src.regs[src.regs.size() == 1 ? 0 : 2], src.regs[src.regs.size() == 1 ? 0 : 3]};
        emit_global_store_f32x4(b, emit_load_global_addr(b, buf_ptrs[gs.param_idx], idx_r, DType::F32), f4);
      } else {
        const auto& bp = ir.params[gs.param_idx];
        std::string idx_r, pred;
        if (gs.tile_shape.size() == 2 && gs.tile_shape[0] == 1 && in_coop_loop) {
          std::string cr = (gs.coord_r != kInvalidGpuVal) ? vals[gs.coord_r].scalar() : "0";
          const int32_t sr = gs.strides.size() > 0 ? gs.strides[0] : 0, sc = gs.strides.size() > 1 ? gs.strides[1] : 1;
          idx_r = b.new_r();
          if (sr == 0) b.emit("mul.lo.s32 {}, {}, {};", idx_r, coop_col, sc);
          else { std::string t = b.new_r(); b.emit("mul.lo.s32 {}, {}, {};", t, cr, sr); b.emit("mad.lo.s32 {}, {}, {}, {};", idx_r, coop_col, sc, t); }
          if (gs.offset_val != kInvalidGpuVal) b.emit("add.s32 {}, {}, {};", idx_r, idx_r, vals[gs.offset_val].scalar());
        } else {
          idx_r = (gs.offset_val != kInvalidGpuVal) ? vals[gs.offset_val].scalar() : compute_spatial_offset(gs.strides);
          if (!per_thread_grid && block_threads > 1) { pred = b.new_p(); b.emit("setp.eq.u32 {}, {}, 0;", pred, tid_r); }
        }
        if (gs.mask_val != kInvalidGpuVal) {
          std::string pm = b.new_p();
          b.emit("setp.ne.s32 {}, {}, 0;", pm, vals[gs.mask_val].scalar());
          if (!pred.empty()) b.emit("and.pred {}, {}, {};", pm, pm, pred);
          pred = pm;
        }
        emit_global_store_elem(b, buf_ptrs[gs.param_idx], idx_r, src.scalar(), bp.storage_dtype, src.dtype, pred);
      }
    } else if (op.is<GpuAtomicRmwOp>()) {
      const auto& ar = op.as<GpuAtomicRmwOp>();
      std::string addr = emit_load_global_addr(b, buf_ptrs[ar.param_idx], vals[ar.offset_val].scalar(), DType::F32);
      std::string pfx;
      if (ar.mask_val != kInvalidGpuVal) { std::string p = b.new_p(); b.emit("setp.ne.s32 {}, {}, 0;", p, vals[ar.mask_val].scalar()); pfx = std::format("@{} ", p); }
      const char* aop = (ar.op == AtomicOp::Add) ? "add" : (ar.op == AtomicOp::Max ? "max" : "min");
      b.emit("{}red.global.{}.f32 [{}], {};", pfx, aop, addr, vals[ar.value].scalar());
    } else if (op.is<GpuElemOp>()) {
      const auto& e = op.as<GpuElemOp>();
      const GpuValue& ov = ir.values[e.output];
      size_t n_regs = 1;
      ValRepr::Kind out_kind = ValRepr::Kind::Scalar;
      GpuLayout out_lay = ov.layout;
      for (GpuValId iv : e.inputs) {
        const auto& inp = vals[iv];
        if (inp.regs.size() > n_regs ||
            (inp.regs.size() == n_regs && out_kind == ValRepr::Kind::Scalar &&
             (inp.kind == ValRepr::Kind::RegTile || inp.kind == ValRepr::Kind::MmaFrag))) {
          n_regs = inp.regs.size(); out_kind = inp.kind; out_lay = inp.layout;
        }
      }
      for (GpuValId iv : e.inputs) {
        if (vals[iv].regs.size() > 1 && out_kind != ValRepr::Kind::Scalar && vals[iv].kind != out_kind) {
          return make_error(ErrorCode::BackendError, "GpuElemOp layout mismatch between MmaFrag and RegTile operands");
        }
      }
      ValRepr out{out_kind, ov.dtype, ov.shape, out_lay, {}, {}, {}, false};
      out.regs.resize(n_regs);
      for (size_t k = 0; k < n_regs; ++k) {
        auto pick = [&](size_t i) -> std::string {
          if (i >= e.inputs.size() || vals[e.inputs[i]].regs.empty()) return "";
          const ValRepr& v = vals[e.inputs[i]];
          return to_f32(v.regs[v.regs.size() == 1 ? 0 : k], v.dtype);
        };
        out.regs[k] = emit_elem_op(b, e.op, pick(0), pick(1), pick(2), arch.has_tanh_approx);
      }
      vals[e.output] = std::move(out);
    } else if (op.is<GpuIntElemOp>()) {
      const auto& e = op.as<GpuIntElemOp>();
      const GpuValue& ov = ir.values[e.output];
      std::string d = emit_int_op(b, e.op, vals[e.inputs[0]].scalar(),
                                  e.inputs.size() > 1 ? vals[e.inputs[1]].scalar() : "",
                                  e.inputs.size() > 2 ? vals[e.inputs[2]].scalar() : "");
      vals[e.output] = {ValRepr::Kind::Scalar, ov.dtype, ov.shape, ov.layout, {d}, {}, {}, false};
    } else if (op.is<GpuCastOp>()) {
      const auto& c = op.as<GpuCastOp>();
      const ValRepr& src = vals[c.input];
      const GpuValue& ov = ir.values[c.output];
      ValRepr out{src.kind, ov.dtype, ov.shape, ov.layout, {}, {}, {}, false};
      out.regs.resize(src.regs.size());
      for (size_t k = 0; k < src.regs.size(); ++k) out.regs[k] = emit_cast_op(b, c.op, src.regs[k], src.dtype, ov.dtype);
      vals[c.output] = std::move(out);
    } else if (op.is<GpuWarpReduceOp>() || op.is<GpuBlockReduceOp>()) {
      const bool is_block = op.is<GpuBlockReduceOp>();
      const ReduceOp rop = is_block ? op.as<GpuBlockReduceOp>().op : op.as<GpuWarpReduceOp>().op;
      const GpuValId in_v = is_block ? op.as<GpuBlockReduceOp>().input : op.as<GpuWarpReduceOp>().input;
      const GpuValId out_v = is_block ? op.as<GpuBlockReduceOp>().output : op.as<GpuWarpReduceOp>().output;
      const ValRepr& src = vals[in_v];
      std::string local = src.regs[0];
      for (size_t k = 1; k < src.regs.size(); ++k) {
        local = emit_elem_op(b, rop == ReduceOp::Sum ? ElemOp::Add : ElemOp::Max, local, src.regs[k], "", arch.has_tanh_approx);
      }
      std::string reduced = local;
      if (!in_coop_loop) {
        if (is_block && num_warps > 1) {
          std::string rs = b.new_r();
          if (reduce_smem_offset == 0) b.emit("mov.u32 {}, {};", rs, smem_base_r);
          else b.emit("add.u32 {}, {}, {};", rs, smem_base_r, reduce_smem_offset);
          reduced = emit_block_reduce(b, rop, local, rs, num_warps, tid_r);
        } else {
          reduced = emit_warp_reduce(b, rop, local);
        }
      }
      const GpuValue& ov = ir.values[out_v];
      vals[out_v] = {ValRepr::Kind::Scalar, ov.dtype, ov.shape, ov.layout, {reduced}, {}, {}, false};
    } else if (op.is<GpuForOp>()) {
      if (auto r = emit_for_op(op.as<GpuForOp>()); !r) return r;
    } else if (op.is<GpuIfOp>()) {
      const auto& fi = op.as<GpuIfOp>();
      std::string pc = b.new_p();
      b.emit("setp.ne.s32 {}, {}, 0;", pc, vals[fi.cond].scalar());
      std::string l_else = b.new_label("else"), l_end = b.new_label("endif");
      b.emit("@!{} bra {};", pc, (fi.else_body != kInvalidGpuReg) ? l_else : l_end);
      if (auto r = emit_region(fi.then_body, in_coop_loop, coop_col, vec_w); !r) return r;
      if (fi.else_body != kInvalidGpuReg) {
        b.emit("bra {};", l_end);
        b.emit("{}:", l_else);
        if (auto r = emit_region(fi.else_body, in_coop_loop, coop_col, vec_w); !r) return r;
      }
      b.emit("{}:", l_end);
    }
  }
  return {};
}

// Thin 1-to-1 GpuIR -> PTX entry point: consumes Pass-decided exec_mode / flat_vec_width / vec_width.
Result<PtxEmitResult> emit_ptx_for_gpu_ir(const GpuIR& ir, const GpuArchDesc& arch,
                                          const HardwareSpec& /*hw*/, bool /*allow_tf32*/) {
  const std::string entry = sanitize_ptx_ident(ir.name);
  const bool per_thread_grid = (ir.exec_mode == GpuExecMode::PerThreadGrid);
  const bool vec4_flat = per_thread_grid && (ir.flat_vec_width == 4u);

  uint64_t total_pts = 1;
  uint32_t grid_x = ir.grid_x, grid_y = ir.grid_y, grid_z = ir.grid_z, block_x = ir.block_x;
  if (per_thread_grid) {
    for (const auto& d : ir.launch_grid) total_pts *= static_cast<uint64_t>(std::max(1, d.max_val));
    const uint64_t n_threads = vec4_flat ? ((total_pts + 3u) / 4u) : total_pts;
    block_x = std::min(128u, std::max(32u, static_cast<uint32_t>(std::min<uint64_t>(n_threads, 128u))));
    grid_x = static_cast<uint32_t>((n_threads + block_x - 1) / block_x);
    grid_y = 1; grid_z = 1;
  }

  const uint32_t num_warps = std::max(1u, block_x / 32u);
  const uint32_t red_smem_off = static_cast<uint32_t>(
      ir.has_reduce ? (ir.dynamic_smem_bytes >= num_warps * 16u ? ir.dynamic_smem_bytes - num_warps * 16u : 0u) : 0u);
  const bool uses_smem = (ir.dynamic_smem_bytes > 0);

  PtxBuilder b;
  b.emit("// TileIR Generic GpuIR->PTX '{}' grid=({},{},{}) block={} warps={} stages={} smem={}B tc={}",
         entry, grid_x, grid_y, grid_z, block_x, num_warps, ir.num_stages,
         ir.dynamic_smem_bytes, ir.uses_tensor_core ? 1 : 0);

  PtxEmitCtx ctx{ir, arch, b, {}, {}, {}, {}, {}, {}, block_x, num_warps, red_smem_off, per_thread_grid};
  ctx.buf_ptrs.resize(ir.params.size());
  for (uint32_t i = 0; i < ir.params.size(); ++i) {
    if (ir.params[i].space != MemSpace::Global) continue;
    ctx.buf_ptrs[i] = b.new_rd();
    b.emit("ld.param.u64 {}, [{}];", ctx.buf_ptrs[i], ptx_param_name_buf(i));
  }
  ctx.scalar_vals.resize(ir.scalar_names.size());
  for (uint32_t i = 0; i < ir.scalar_names.size(); ++i) {
    ctx.scalar_vals[i] = b.new_f();
    b.emit("ld.param.f32 {}, [{}];", ctx.scalar_vals[i], ptx_param_name_scalar(i));
  }
  ctx.vals.resize(ir.values.size());
  ctx.tid_r = b.new_r();
  b.emit("mov.u32 {}, %tid.x;", ctx.tid_r);
  if (uses_smem) { ctx.smem_base_r = b.new_r(); b.emit("mov.u32 {}, smem;", ctx.smem_base_r); }

  if (vec4_flat) {
    const uint32_t total_u = static_cast<uint32_t>(total_pts), vec_n = total_u & ~3u;
    std::string cta = b.new_r(), gid = b.new_r(), poob = b.new_p();
    b.emit("mov.u32 {}, %ctaid.x;", cta);
    b.emit("mad.lo.u32 {}, {}, {}, {};", gid, cta, block_x, ctx.tid_r);
    b.emit("shl.b32 {}, {}, 2;", gid, gid);
    b.emit("setp.ge.u32 {}, {}, {};", poob, gid, total_u);
    b.emit("@{} bra $L_exit;", poob);
    ctx.spatial_coords.assign(ir.launch_grid.size(), "0");
    ctx.spatial_coords.back() = gid;
    if (vec_n == total_u) {
      if (auto r = ctx.emit_region(ir.root_region, false, {}, 4u); !r) return std::unexpected(r.error());
    } else {
      std::string p_tail = b.new_p();
      b.emit("setp.ge.u32 {}, {}, {};", p_tail, gid, vec_n);
      b.emit("@{} bra $L_tail;", p_tail);
      if (auto r = ctx.emit_region(ir.root_region, false, {}, 4u); !r) return std::unexpected(r.error());
      b.line("bra $L_exit;");
      b.line("$L_tail:");
      std::string t_hd = b.new_label("tl_hd"), p_td = b.new_p();
      b.emit("{}:", t_hd);
      b.emit("setp.ge.u32 {}, {}, {};", p_td, gid, total_u);
      b.emit("@{} bra $L_exit;", p_td);
      if (auto r = ctx.emit_region(ir.root_region, false, {}, 1u); !r) return std::unexpected(r.error());
      b.emit("add.u32 {}, {}, 1;", gid, gid);
      b.emit("bra {};", t_hd);
    }
    b.line("$L_exit:");
  } else {
    if (per_thread_grid) {
      const uint32_t rank = static_cast<uint32_t>(ir.launch_grid.size());
      std::string cta = b.new_r(), gid = b.new_r(), total_dyn = b.new_r();
      b.emit("mov.u32 {}, %ctaid.x;", cta);
      b.emit("mad.lo.u32 {}, {}, {}, {};", gid, cta, block_x, ctx.tid_r);
      std::vector<std::string> db(rank);
      if (spec_has_syms(ir.launch_grid)) {
        b.emit("mov.s32 {}, 1;", total_dyn);
        for (uint32_t d = 0; d < rank; ++d) {
          db[d] = b.new_r();
          if (ir.launch_grid[d].is_symbolic()) {
            b.emit("cvt.rzi.s32.f32 {}, {};", db[d], ctx.scalar_vals[ir.launch_grid[d].sym_id]);
            b.emit("max.s32 {}, {}, 0;", db[d], db[d]);
            b.emit("min.s32 {}, {}, {};", db[d], db[d], ir.launch_grid[d].max_val);
          } else {
            b.emit("mov.s32 {}, {};", db[d], ir.launch_grid[d].max_val);
          }
          b.emit("mul.lo.s32 {}, {}, {};", total_dyn, total_dyn, db[d]);
        }
      } else {
        b.emit("mov.s32 {}, {};", total_dyn, static_cast<uint32_t>(total_pts));
        for (uint32_t d = 0; d < rank; ++d) { db[d] = b.new_r(); b.emit("mov.s32 {}, {};", db[d], ir.launch_grid[d].max_val); }
      }
      std::string poob = b.new_p();
      b.emit("setp.ge.u32 {}, {}, {};", poob, gid, total_dyn);
      b.emit("@{} bra $L_exit;", poob);
      ctx.spatial_coords.resize(rank);
      std::string rem = b.new_r();
      b.emit("mov.s32 {}, {};", rem, gid);
      for (int32_t d = static_cast<int32_t>(rank) - 1; d >= 0; --d) {
        ctx.spatial_coords[d] = b.new_r();
        if (d == 0) b.emit("mov.s32 {}, {};", ctx.spatial_coords[d], rem);
        else { b.emit("rem.s32 {}, {}, {};", ctx.spatial_coords[d], rem, db[d]); b.emit("div.s32 {}, {}, {};", rem, rem, db[d]); }
      }
    } else if (!ir.has_dot && !ir.launch_grid.empty()) {
      const uint32_t rank = static_cast<uint32_t>(ir.launch_grid.size());
      ctx.spatial_coords.resize(rank);
      for (uint32_t d = 0; d < rank; ++d) {
        const uint32_t gpu_dim = (rank == 1) ? 0u : (rank == 2 ? (d == 0 ? 1u : 0u) : (d == 0 ? 2u : (d == 1 ? 1u : 0u)));
        std::string r = b.new_r();
        b.emit("mov.u32 {}, %ctaid.{};", r, (gpu_dim == 0) ? "x" : (gpu_dim == 1 ? "y" : "z"));
        ctx.spatial_coords[d] = std::move(r);
      }
    }
    if (auto r = ctx.emit_region(ir.root_region); !r) return std::unexpected(r.error());
    if (per_thread_grid) b.line("$L_exit:");
  }
  b.line("ret;");

  PtxEmitResult res;
  res.entry_name = entry;
  res.grid_x = grid_x; res.grid_y = grid_y; res.grid_z = grid_z;
  res.block_x = block_x; res.block_y = 1; res.block_z = 1;
  res.dynamic_smem_bytes = ir.dynamic_smem_bytes;
  res.uses_tensor_core = ir.uses_tensor_core;
  res.ptx = b.finish(entry, arch, build_params_decl(ir), uses_smem, block_x);
  return res;
}

}  // namespace tileir::cuda
