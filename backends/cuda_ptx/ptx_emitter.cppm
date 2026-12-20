export module tileir.backend.cuda_ptx.ptx;

import std;
export import tileir.backend.cuda_ptx.arch;
export import tileir.backend.cuda_ptx.ir;

export namespace tileir::cuda {

// Sanitize any kernel name into a valid PTX identifier ([A-Za-z0-9_$]).
inline std::string sanitize_ptx_ident(std::string_view raw) {
  std::string out;
  out.reserve(raw.size() + 4);
  for (char c : raw) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_' || c == '$') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  if (out.empty()) return "tileir_kernel";
  if (out[0] >= '0' && out[0] <= '9') out.insert(out.begin(), 'k');
  return out;
}

// Thin deterministic PTX text builder with virtual register counters.
class PtxBuilder {
 public:
  std::string body;

  void line(std::string_view text) {
    body.append(indent_, ' ');
    body.append(text);
    body.push_back('\n');
  }

  template <typename... Args>
  void emit(std::format_string<Args...> fmt, Args&&... args) {
    body.append(indent_, ' ');
    body += std::format(fmt, std::forward<Args>(args)...);
    body.push_back('\n');
  }

  void push_indent() noexcept { indent_ += 2; }
  void pop_indent() noexcept { indent_ = (indent_ >= 2) ? (indent_ - 2) : 0; }

  std::string new_r() { return std::format("%r{}", n_r_++); }
  std::string new_rd() { return std::format("%rd{}", n_rd_++); }
  std::string new_f() { return std::format("%f{}", n_f_++); }
  std::string new_p() { return std::format("%p{}", n_p_++); }
  std::string new_rs() { return std::format("%rs{}", n_rs_++); }
  std::string new_label(std::string_view prefix) {
    return std::format("$L_{}_{}", prefix, n_lbl_++);
  }

  std::string finish(std::string_view entry_name, const GpuArchDesc& arch,
                     const std::string& params_decl,
                     bool uses_dynamic_smem,
                     uint32_t max_ntid = 0) const;

 private:
  size_t indent_ = 2;
  uint32_t n_r_ = 0;
  uint32_t n_rd_ = 0;
  uint32_t n_f_ = 0;
  uint32_t n_p_ = 0;
  uint32_t n_rs_ = 0;
  uint32_t n_lbl_ = 0;
};

// Runtime representation of a single GpuValue during 1-to-1 PTX emission.
// Sized directly by (GpuValue::shape, GpuValue::layout).
struct ValRepr {
  enum class Kind : uint8_t { Scalar, RegTile, SmemPtr, MmaFrag };
  Kind kind = Kind::Scalar;
  DType dtype = DType::F32;
  Shape shape;
  GpuLayout layout = ScalarLayout{};
  // Scalar: regs[0]
  // SmemPtr: regs[0] = u32 dynamic SMEM base offset (bytes)
  // RegTile: flat [rows * cols] owned by this thread in BlockedLayout
  // MmaFrag: flat [m_atoms/k_atoms, n_atoms/k_atoms, 4 or 2] regs
  std::vector<std::string> regs;
  // For Shared-backed lazy tile values (both TC streaming k-slices and non-TC GpuMma operands)
  std::string smem_base;
  SharedLayout smem_layout;
  bool smem_backed = false;
  bool is_transposed = false;
  bool use_ldmatrix = false;

  const std::string& scalar() const { return regs[0]; }
};

struct PtxEmitResult {
  std::string ptx;
  std::string entry_name;
  uint32_t grid_x = 1, grid_y = 1, grid_z = 1;
  uint32_t block_x = 128, block_y = 1, block_z = 1;
  uint32_t dynamic_smem_bytes = 0;
  bool uses_tensor_core = false;
};

// --- ptx_mem.cpp helpers ---
std::string ptx_param_name_buf(uint32_t param_idx);
std::string ptx_param_name_scalar(uint32_t scalar_idx);
std::string emit_load_global_addr(PtxBuilder& b, const std::string& base_rd,
                                  const std::string& elem_idx_r, DType storage_dt);
std::string emit_global_load_elem(PtxBuilder& b, const std::string& base_rd,
                                  const std::string& elem_idx_r, DType storage_dt,
                                  DType compute_dt, const std::string& pred = {},
                                  const std::string& pad_reg = {});
void emit_global_store_elem(PtxBuilder& b, const std::string& base_rd,
                            const std::string& elem_idx_r, const std::string& val_reg,
                            DType storage_dt, DType compute_dt,
                            const std::string& pred = {});
void emit_global_load_f32x4(PtxBuilder& b, const std::string& addr_rd,
                            std::array<std::string, 4>& dst_f,
                            const std::string& pred = {});
void emit_global_store_f32x4(PtxBuilder& b, const std::string& addr_rd,
                             const std::array<std::string, 4>& src_f,
                             const std::string& pred = {});
void emit_cp_async_16b(PtxBuilder& b, const std::string& smem_u32,
                       const std::string& gmem_rd, const std::string& src_size_r,
                       bool l2_prefetch_128b);
void emit_cp_async_commit(PtxBuilder& b);
void emit_cp_async_wait(PtxBuilder& b, uint32_t pending_groups);
void emit_bar_sync(PtxBuilder& b, uint32_t barrier_id = 0);
std::string emit_swizzled_smem_offset(PtxBuilder& b, const std::string& smem_base_u32,
                                      const std::string& row_r, const std::string& col_r,
                                      uint32_t row_stride_elems, uint32_t elem_bytes,
                                      uint32_t swizzle_mask_chunks);
std::string emit_swizzled_smem_offset(PtxBuilder& b, const std::string& smem_base_u32,
                                      const std::string& row_r, const std::string& col_r,
                                      const SharedLayout& sl);
void emit_ldmatrix_x4(PtxBuilder& b, const std::array<std::string, 4>& dst,
                      const std::string& smem_u32, bool trans);
void emit_ldmatrix_x2(PtxBuilder& b, const std::array<std::string, 2>& dst,
                      const std::string& smem_u32, bool trans);
std::string emit_f32_to_bf16_bits(PtxBuilder& b, const std::string& f_reg);
std::string emit_bf16_bits_to_f32(PtxBuilder& b, const std::string& b16_reg);
std::string emit_f32_to_f16_bits(PtxBuilder& b, const std::string& f_reg);
std::string emit_f16_bits_to_f32(PtxBuilder& b, const std::string& b16_reg);

// --- ptx_ops.cpp helpers ---
std::string emit_elem_op(PtxBuilder& b, ElemOp op,
                         const std::string& a, const std::string& b_reg,
                         const std::string& c_reg, bool has_tanh_approx);
std::string emit_int_op(PtxBuilder& b, IntOp op,
                        const std::string& a, const std::string& b_reg,
                        const std::string& c_reg);
std::string emit_cast_op(PtxBuilder& b, CastOp op, const std::string& src,
                         DType src_dt, DType dst_dt);
std::string emit_warp_reduce(PtxBuilder& b, ReduceOp op, const std::string& val_f);
std::string emit_block_reduce(PtxBuilder& b, ReduceOp op, const std::string& val_f,
                              const std::string& smem_base_u32, uint32_t num_warps,
                              const std::string& tid_r);
std::string ptx_float_lit(float v);

// --- ptx_mma_frag.cpp: shared warp/coalesced/MMA fragment load helpers ---
void emit_warp_coords(PtxBuilder& b, const std::string& tid_r, uint32_t warps_n,
                      std::string& warp_r, std::string& warp_c, std::string& lane);
void emit_coalesced_smem_load_f32(PtxBuilder& b, const std::string& smem_base,
                                  const SharedLayout& sl, const std::string& row_r,
                                  const std::string& col_r, std::span<std::string> dst_regs,
                                  uint32_t spt, uint32_t tile_extent, uint32_t layout_extent,
                                  const std::string& p_act);
Result<ValRepr> emit_smem_load_mma(PtxBuilder& b, const GpuSmemLoadOp& op,
                                   const GpuValue& out_val, const ValRepr& view_repr,
                                   const GpuArchDesc& arch, const std::string& tid_r,
                                   bool is_transposed);

// --- ptx_mma.cpp: single-op MMA / FMA tile emitter ---
Result<ValRepr> emit_mma_op(PtxBuilder& b, const GpuMmaOp& op, const GpuValue& out_val,
                            const ValRepr& lhs, const ValRepr& rhs, const ValRepr* acc,
                            const GpuArchDesc& arch, const std::string& tid_r,
                            uint32_t block_threads);

// Shared per-kernel emission context (used across ptx_emitter / ptx_tile_io / ptx_coop).
struct PtxEmitCtx {
  const GpuIR& ir;
  const GpuArchDesc& arch;
  PtxBuilder& b;
  std::vector<std::string> buf_ptrs;
  std::vector<std::string> scalar_vals;
  std::vector<ValRepr> vals;
  std::vector<std::string> spatial_coords;
  std::string tid_r;
  std::string smem_base_r;
  uint32_t block_threads = 128;
  uint32_t num_warps = 4;
  uint32_t reduce_smem_offset = 0;
  bool per_thread_grid = false;

  std::string to_f32(const std::string& reg, DType dt);
  std::string compute_spatial_offset(const Strides& strides);

  // ptx_tile_io.cpp
  void emit_async_copy(const GpuAsyncCopyOp& ac);
  void emit_store_mma_accum(const GpuGlobalStoreOp& gs, const ValRepr& val);
  ValRepr emit_load_mma_accum(const GpuGlobalLoadOp& gl, const GpuValue& ov);
  ValRepr emit_load_reg_tile(const GpuGlobalLoadOp& gl, const GpuValue& ov);
  void emit_store_reg_tile(const GpuGlobalStoreOp& gs, const ValRepr& val);
  void emit_smem_store_reg_tile(const GpuSmemStoreOp& st);

  // ptx_coop.cpp
  Result<void> emit_for_op(const GpuForOp& f);

  // ptx_emitter.cpp
  Result<void> emit_region(GpuRegId rid, bool in_coop_loop = false,
                           const std::string& coop_col = {}, uint32_t vec_w = 1);
};

// --- ptx_emitter.cpp: ONE unified 1-to-1 GpuIR -> PTX emitter ---
Result<PtxEmitResult> emit_ptx_for_gpu_ir(const GpuIR& ir, const GpuArchDesc& arch,
                                          const HardwareSpec& hw, bool allow_tf32 = false);

}  // namespace tileir::cuda
