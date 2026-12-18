#pragma once

#include "../../gpu/tile_plan.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

namespace tilefusion::host::detail::cuda::ptx {

struct PtxKernel {
  std::string entry;
  std::string ptx;
  std::array<unsigned, 3> grid{};
  int warps = 1;
  int shared = 0;

  [[nodiscard]] bool empty() const noexcept { return !grid[0] || !grid[1] || !grid[2]; }
};

// Streaming PTX emitter: flat virtual registers, zero AST, driven by HardwareProfile::CudaInfo.
class PtxEmitter {
 public:
  void emit_header(const std::string& entry, const common::HardwareProfile::CudaInfo& info,
                   int threads, int min_cta, std::size_t num_ptrs, int smem_bytes) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  ".version %d.%d\n.target sm_%d\n.address_size 64\n\n",
                  info.ptx_version / 10, info.ptx_version % 10, info.compute_capability);
    header_ += buf;
    if (smem_bytes > 0) header_ += ".extern .shared .align 128 .b8 smem[];\n\n";
    std::snprintf(buf, sizeof(buf), ".visible .entry %s(\n", entry.c_str());
    header_ += buf;
    for (std::size_t i = 0; i < num_ptrs; ++i) {
      std::snprintf(buf, sizeof(buf), "    .param .u64 p%zu%s\n", i, (i + 1 < num_ptrs) ? "," : "");
      header_ += buf;
    }
    std::snprintf(buf, sizeof(buf), ")\n.maxntid %d, 1, 1\n", threads);
    header_ += buf;
    if (min_cta > 0) {
      std::snprintf(buf, sizeof(buf), ".minnctapersm %d\n", min_cta);
      header_ += buf;
    }
    header_ += "{\n";
  }

  std::string finalize() const {
    std::string out;
    out.reserve(header_.size() + body_.size() + 256);
    out += header_;
    char decl[128];
    if (n_pred_ > 0) { std::snprintf(decl, sizeof(decl), "    .reg .pred %%p<%d>;\n", n_pred_); out += decl; }
    if (n_u32_ > 0)  { std::snprintf(decl, sizeof(decl), "    .reg .b32 %%r<%d>;\n", n_u32_); out += decl; }
    if (n_u64_ > 0)  { std::snprintf(decl, sizeof(decl), "    .reg .b64 %%rd<%d>;\n", n_u64_); out += decl; }
    if (n_f32_ > 0)  { std::snprintf(decl, sizeof(decl), "    .reg .f32 %%f<%d>;\n", n_f32_); out += decl; }
    out += "\n";
    out += body_;
    out += "    ret;\n}\n";
    return out;
  }

  int alloc_p() { return n_pred_++; }
  int alloc_r() { return n_u32_++; }
  int alloc_rd() { return n_u64_++; }
  int alloc_f() { return n_f32_++; }
  int alloc_label() { return n_lbl_++; }

  static std::string p(int id) { return "%p" + std::to_string(id); }
  static std::string r(int id) { return "%r" + std::to_string(id); }
  static std::string rd(int id) { return "%rd" + std::to_string(id); }
  static std::string f(int id) { return "%f" + std::to_string(id); }

  static std::string f32_hex(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0f%08X", bits);
    return buf;
  }

  static const char* ptx_ty(DType dt) noexcept {
    if (dt == DType::f16) return "f16";
    if (dt == DType::bf16) return "bf16";
    return "f32";
  }

  static std::size_t elem_bytes(DType dt) noexcept {
    return std::max<std::size_t>(1, dtype_bit_width(dt) / 8);
  }

  void line(std::string_view s) { body_ += "    "; body_ += s; body_ += "\n"; }
  void label(int id) { body_ += "L_" + std::to_string(id) + ":\n"; }
  void br(int lbl) { line("bra L_" + std::to_string(lbl) + ";"); }
  void br_if(int pred, int lbl, bool neg = false) { line((neg ? "@!" : "@") + p(pred) + " bra L_" + std::to_string(lbl) + ";"); }

  int load_param_u64(std::size_t idx) {
    int d = alloc_rd();
    line("ld.param.u64 " + rd(d) + ", [p" + std::to_string(idx) + "];");
    return d;
  }

  int mov_sreg(std::string_view sreg) {
    int d = alloc_r();
    line("mov.u32 " + r(d) + ", %" + std::string(sreg) + ";");
    return d;
  }

  int smem_base_u32() {
    int d = alloc_r();
    line("mov.u32 " + r(d) + ", smem;");
    return d;
  }

  void mov_f32(int dst, float val) { line("mov.f32 " + f(dst) + ", " + f32_hex(val) + ";"); }
  void mov_u32(int dst, std::uint32_t val) { line("mov.u32 " + r(dst) + ", " + std::to_string(val) + ";"); }
  void bar_sync() { line("bar.sync 0;"); }

  void cp_async_cg_16b(int smem_r, int gmem_rd, int src_size_r) {
    line("cp.async.cg.shared.global [" + r(smem_r) + "], [" + rd(gmem_rd) + "], 16, " + r(src_size_r) + ";");
  }
  void cp_async_commit() { line("cp.async.commit_group;"); }
  void cp_async_wait(int n) { line("cp.async.wait_group " + std::to_string(n) + ";"); }

  void ldmatrix_x4(int r0, int r1, int r2, int r3, int smem_r, bool trans = false) {
    line(std::string("ldmatrix.sync.aligned.m8n8.x4.") + (trans ? "trans." : "") +
         "shared.b16 {" + r(r0) + ", " + r(r1) + ", " + r(r2) + ", " + r(r3) + "}, [" + r(smem_r) + "];");
  }

  void ldmatrix_x2(int r0, int r1, int smem_r, bool trans = false) {
    line(std::string("ldmatrix.sync.aligned.m8n8.x2.") + (trans ? "trans." : "") +
         "shared.b16 {" + r(r0) + ", " + r(r1) + "}, [" + r(smem_r) + "];");
  }

  // Strictly FP32 accumulate for f16/bf16 (never silently downgrades precision).
  void mma_m16n8k16(int d0, int d1, int d2, int d3, int a0, int a1, int a2, int a3,
                    int b0, int b1, int c0, int c1, int c2, int c3, DType ab_dtype) {
    const char* ty = (ab_dtype == DType::bf16) ? "bf16" : "f16";
    line(std::string("mma.sync.aligned.m16n8k16.row.col.f32.") + ty + "." + ty + ".f32 {" +
         f(d0) + ", " + f(d1) + ", " + f(d2) + ", " + f(d3) + "}, {" +
         r(a0) + ", " + r(a1) + ", " + r(a2) + ", " + r(a3) + "}, {" +
         r(b0) + ", " + r(b1) + "}, {" +
         f(c0) + ", " + f(c1) + ", " + f(c2) + ", " + f(c3) + "};");
  }

  // TF32 Tensor Core MMA (strictly FP32 accumulate) when f32 storage + HardwareProfile::CudaInfo::tf32.
  void mma_m16n8k8_tf32(int d0, int d1, int d2, int d3, int a0, int a1, int a2, int a3,
                        int b0, int b1, int c0, int c1, int c2, int c3) {
    line("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {" +
         f(d0) + ", " + f(d1) + ", " + f(d2) + ", " + f(d3) + "}, {" +
         r(a0) + ", " + r(a1) + ", " + r(a2) + ", " + r(a3) + "}, {" +
         r(b0) + ", " + r(b1) + "}, {" +
         f(c0) + ", " + f(c1) + ", " + f(c2) + ", " + f(c3) + "};");
  }

 private:
  std::string header_;
  std::string body_;
  int n_pred_ = 0, n_u32_ = 0, n_u64_ = 0, n_f32_ = 0, n_lbl_ = 0;
};

PtxKernel lower_ptx(const ScheduledKernel& scheduled, const common::HardwareProfile& hw, DType storage);
PtxKernel lower_split_k_reduce_ptx(std::size_t split_k, std::size_t elems,
                                   const common::HardwareProfile& hw, DType storage);
#ifndef TILEFUSION_PTX_STANDALONE
PtxKernel lower_external_ptx(const ExternalOp& op, const common::HardwareProfile& hw);
#endif

}  // namespace tilefusion::host::detail::cuda::ptx
