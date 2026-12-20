export module tileir.backend.cuda_ptx.arch;

import std;
export import tileir.core;

export namespace tileir::cuda {

struct MmaAtomDesc {
  uint32_t m = 0;
  uint32_t n = 0;
  uint32_t k = 0;
  DType operand_dtype = DType::F32;
  DType accum_dtype = DType::F32;
  std::string_view ptx_op;
  uint32_t a_regs = 0;   // per-thread .b32 regs for A
  uint32_t b_regs = 0;   // per-thread .b32 regs for B
  uint32_t c_regs = 0;   // per-thread .f32 regs for C/D
  bool uses_ldmatrix = true;      // true if hardware ldmatrix loads packed fragment directly
  bool stream_k_slices = false;   // true if streaming 1 k-slice at a time reduces register pressure
  bool valid() const noexcept { return m > 0 && n > 0 && k > 0; }
};

struct GpuArchDesc {
  uint32_t sm_arch = 80;
  std::string_view target_str = "sm_80";
  std::string_view ptx_version = "8.0";
  bool has_cp_async = true;
  bool has_l2_128b_prefetch = true;
  bool has_ldmatrix = true;
  bool has_bf16_mma = true;
  bool has_tf32_mma = true;
  bool has_tanh_approx = true;
  bool has_tma = false;
  uint32_t shared_banks = 32;
  uint32_t max_default_smem_bytes = 49152;
  uint32_t max_optin_smem_bytes = 101376;
  MmaAtomDesc mma_bf16;
  MmaAtomDesc mma_f16;
  MmaAtomDesc mma_tf32;
};

inline constexpr MmaAtomDesc kMmaBf16_16x8x16{
    16, 8, 16, DType::BF16, DType::F32,
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
    4, 2, 4, true, false,
};

inline constexpr MmaAtomDesc kMmaF16_16x8x16{
    16, 8, 16, DType::F16, DType::F32,
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
    4, 2, 4, true, false,
};

inline constexpr MmaAtomDesc kMmaTf32_16x8x8{
    16, 8, 8, DType::F32, DType::F32,
    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32",
    4, 2, 4, false, true,
};

inline constexpr GpuArchDesc kGpuArchTable[] = {
    {80, "sm_80", "8.0", true, true, true, true, true, true, false,
     32, 49152, 167936, kMmaBf16_16x8x16, kMmaF16_16x8x16, kMmaTf32_16x8x8},
    {86, "sm_86", "8.0", true, true, true, true, true, true, false,
     32, 49152, 101376, kMmaBf16_16x8x16, kMmaF16_16x8x16, kMmaTf32_16x8x8},
    {89, "sm_89", "8.0", true, true, true, true, true, true, false,
     32, 49152, 101376, kMmaBf16_16x8x16, kMmaF16_16x8x16, kMmaTf32_16x8x8},
    {90, "sm_90", "8.4", true, true, true, true, true, true, true,
     32, 49152, 232448, kMmaBf16_16x8x16, kMmaF16_16x8x16, kMmaTf32_16x8x8},
    {120, "sm_120", "8.7", true, true, true, true, true, true, true,
     32, 49152, 101376, kMmaBf16_16x8x16, kMmaF16_16x8x16, kMmaTf32_16x8x8},
};

constexpr const GpuArchDesc& select_arch_desc(uint32_t sm_arch) noexcept {
  const GpuArchDesc* best = &kGpuArchTable[0];
  for (const auto& d : kGpuArchTable) {
    if (d.sm_arch == sm_arch) return d;
    if (d.sm_arch <= sm_arch && d.sm_arch >= best->sm_arch) best = &d;
  }
  return *best;
}

constexpr const MmaAtomDesc* select_mma_atom(const GpuArchDesc& arch, DType operand_dt,
                                             bool allow_tf32 = false) noexcept {
  if (operand_dt == DType::BF16 && arch.has_bf16_mma) return &arch.mma_bf16;
  if (operand_dt == DType::F16 && arch.has_bf16_mma) return &arch.mma_f16;
  if (operand_dt == DType::F32 && allow_tf32 && arch.has_tf32_mma) return &arch.mma_tf32;
  return nullptr;
}

}  // namespace tileir::cuda
