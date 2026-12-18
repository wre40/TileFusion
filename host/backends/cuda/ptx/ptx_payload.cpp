#include "ptx_emitter.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace tilefusion::host::detail::cuda::ptx {

gpu::TileReg emit_dot(PtxEmitter& e, const gpu::WarpTiling& wt, const gpu::TileReg& a, const gpu::TileReg& b,
                      gpu::TileReg* acc_inout, int warp_m_base_r, int warp_n_base_r, int lane_r,
                      DType storage, bool allow_tf32);

static int emit_warp_reduce(PtxEmitter& e, int val_f, int width, bool is_max) {
  int cur = e.alloc_f();
  e.line("mov.f32 " + e.f(cur) + ", " + e.f(val_f) + ";");
  for (int off = width / 2; off >= 1; off /= 2) {
    int peer = e.alloc_f();
    e.line("shfl.sync.bfly.b32 " + e.f(peer) + ", " + e.f(cur) + ", " + std::to_string(off) + ", 0x1f, 0xffffffff;");
    e.line(std::string(is_max ? "max.f32 " : "add.f32 ") + e.f(cur) + ", " + e.f(cur) + ", " + e.f(peer) + ";");
  }
  return cur;
}

static int emit_cta_reduce(PtxEmitter& e, const gpu::LowerPlan& plan, int val_f,
                           int lane_r, int warp_id_r, int smem_base_r, bool is_max) {
  int wval = emit_warp_reduce(e, val_f, plan.warp_size, is_max);
  if (plan.num_warps <= 1) return wval;

  int p_l0 = e.alloc_p(), s_off = e.alloc_r(), s_ptr = e.alloc_r();
  e.line("setp.eq.u32 " + e.p(p_l0) + ", " + e.r(lane_r) + ", 0;");
  e.line("shl.b32 " + e.r(s_off) + ", " + e.r(warp_id_r) + ", 2;");
  e.line("add.u32 " + e.r(s_ptr) + ", " + e.r(smem_base_r) + ", " + std::to_string(plan.scratch_smem_offset) + ";");
  e.line("add.u32 " + e.r(s_ptr) + ", " + e.r(s_ptr) + ", " + e.r(s_off) + ";");
  e.line("@" + e.p(p_l0) + " st.shared.f32 [" + e.r(s_ptr) + "], " + e.f(wval) + ";");
  e.bar_sync();

  int acc = e.alloc_f();
  int base = e.alloc_r();
  e.line("add.u32 " + e.r(base) + ", " + e.r(smem_base_r) + ", " + std::to_string(plan.scratch_smem_offset) + ";");
  e.line("ld.shared.f32 " + e.f(acc) + ", [" + e.r(base) + "];");
  for (int w = 1; w < plan.num_warps; ++w) {
    int tmp = e.alloc_f();
    e.line("ld.shared.f32 " + e.f(tmp) + ", [" + e.r(base) + "+" + std::to_string(w * 4) + "];");
    e.line(std::string(is_max ? "max.f32 " : "add.f32 ") + e.f(acc) + ", " + e.f(acc) + ", " + e.f(tmp) + ";");
  }
  e.bar_sync();
  return acc;
}

static int fetch_operand_reg(const gpu::TileReg& src, const gpu::TileReg& dst, std::size_t idx) {
  if (src.layout == gpu::RegLayoutKind::scalar || src.regs.size() == 1) return src.regs[0];
  if (src.regs.size() == dst.regs.size()) return src.regs[idx];
  if (dst.layout == gpu::RegLayoutKind::mma_accum) {
    const std::size_t q = idx & 3;
    const std::size_t tile_id = idx >> 2;
    const std::size_t im = tile_id / static_cast<std::size_t>(dst.wn_tiles);
    const std::size_t in = tile_id % static_cast<std::size_t>(dst.wn_tiles);
    if (src.layout == gpu::RegLayoutKind::mma_row_vec) return src.regs[im * 2 + (q >> 1)];
    if (src.layout == gpu::RegLayoutKind::mma_col_vec) return src.regs[in * 2 + (q & 1)];
  }
  return src.regs[idx % src.regs.size()];
}

static gpu::TileReg pick_template(const gpu::TileReg& a, const gpu::TileReg& b, const pce::Tile& out_ty) {
  if (a.layout == gpu::RegLayoutKind::mma_accum) return {a.layout, out_ty, {}, a.wm_tiles, a.wn_tiles};
  if (b.layout == gpu::RegLayoutKind::mma_accum) return {b.layout, out_ty, {}, b.wm_tiles, b.wn_tiles};
  if (a.regs.size() >= b.regs.size()) return {a.layout, out_ty, {}, a.wm_tiles, a.wn_tiles};
  return {b.layout, out_ty, {}, b.wm_tiles, b.wn_tiles};
}

// Lower a pce::Payload with dynamic warp counts, strict f32 compute, and dot+add fusion.
std::vector<gpu::TileReg> emit_payload(PtxEmitter& e, const gpu::LowerPlan& plan, const pce::Payload& payload,
                                       const std::vector<gpu::TileReg>& args,
                                       const std::map<std::string, std::size_t>& full_axes,
                                       const ProblemShape& shape, int lane_r, int warp_id_r, int smem_base_r,
                                       int warp_m_base_r, int warp_n_base_r, DType storage, bool allow_tf32) {
  std::vector<gpu::TileReg> vals = args;
  vals.reserve(args.size() + payload.ops.size());

  // Detect structural `dot + add(acc, dot)` in-place accumulation to eliminate extra accumulator regs.
  std::vector<int> dot_fused_into_add(payload.ops.size(), -1);
  for (std::size_t i = 0; i < payload.ops.size(); ++i) {
    if (payload.ops[i].op != pce::Op::add || payload.ops[i].args.size() != 2) continue;
    for (int side = 0; side < 2; ++side) {
      const std::size_t a_id = payload.ops[i].args[side];
      const std::size_t b_id = payload.ops[i].args[1 - side];
      if (a_id >= args.size() && payload.ops[a_id - args.size()].op == pce::Op::dot && b_id < args.size() &&
          args[b_id].layout == gpu::RegLayoutKind::mma_accum) {
        dot_fused_into_add[a_id - args.size()] = static_cast<int>(b_id);
      }
    }
  }

  for (std::size_t oi = 0; oi < payload.ops.size(); ++oi) {
    const auto& ins = payload.ops[oi];
    gpu::TileReg res{};
    switch (ins.op) {
      case pce::Op::literal: {
        int r = e.alloc_f();
        e.mov_f32(r, ins.literal);
        res = {gpu::RegLayoutKind::scalar, ins.type, {r}};
        break;
      }
      case pce::Op::dim_extent: {
        std::size_t ext = 1;
        if (auto it = full_axes.find(ins.dim); it != full_axes.end()) ext = it->second;
        else if (ins.dim == "M") ext = shape.m;
        else if (ins.dim == "N") ext = shape.n;
        else if (ins.dim == "K") ext = shape.k;
        int r = e.alloc_f();
        e.mov_f32(r, static_cast<float>(ext));
        res = {gpu::RegLayoutKind::scalar, ins.type, {r}};
        break;
      }
      case pce::Op::transpose: {
        res = vals[ins.args[0]];
        res.transposed = !res.transposed;
        std::swap(res.type.shape[0], res.type.shape[1]);
        break;
      }
      case pce::Op::dot: {
        const auto& a = vals[ins.args[0]];
        const auto& b = vals[ins.args[1]];
        gpu::TileReg* acc = (dot_fused_into_add[oi] >= 0) ? &vals[dot_fused_into_add[oi]] : nullptr;
        res = emit_dot(e, plan.wt, a, b, acc, warp_m_base_r, warp_n_base_r, lane_r, storage, allow_tf32);
        break;
      }
      case pce::Op::add:
      case pce::Op::sub:
      case pce::Op::mul:
      case pce::Op::div: {
        const auto& a = vals[ins.args[0]];
        const auto& b = vals[ins.args[1]];
        if (ins.op == pce::Op::add) {
          for (int side = 0; side < 2; ++side) {
            const std::size_t aid = ins.args[side];
            if (aid >= args.size() && dot_fused_into_add[aid - args.size()] == static_cast<int>(ins.args[1 - side])) {
              res = vals[aid];
              goto next_op;
            }
          }
        }
        res = pick_template(a, b, ins.type);
        const std::size_t n = std::max(a.regs.size(), b.regs.size());
        res.regs.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
          int ra = fetch_operand_reg(a, res, i), rb = fetch_operand_reg(b, res, i), rd = e.alloc_f();
          if (ins.op == pce::Op::add) e.line("add.f32 " + e.f(rd) + ", " + e.f(ra) + ", " + e.f(rb) + ";");
          else if (ins.op == pce::Op::sub) e.line("sub.f32 " + e.f(rd) + ", " + e.f(ra) + ", " + e.f(rb) + ";");
          else if (ins.op == pce::Op::mul) e.line("mul.f32 " + e.f(rd) + ", " + e.f(ra) + ", " + e.f(rb) + ";");
          else e.line("div.approx.f32 " + e.f(rd) + ", " + e.f(ra) + ", " + e.f(rb) + ";");
          res.regs[i] = rd;
        }
        break;
      }
      case pce::Op::exp:
      case pce::Op::log:
      case pce::Op::sqrt:
      case pce::Op::rsqrt:
      case pce::Op::silu:
      case pce::Op::cast: {
        const auto& x = vals[ins.args[0]];
        res = {x.layout, ins.type, {}, x.wm_tiles, x.wn_tiles};
        res.regs.resize(x.regs.size());
        for (std::size_t i = 0; i < x.regs.size(); ++i) {
          int rx = x.regs[i], rd = e.alloc_f();
          if (ins.op == pce::Op::cast) { e.line("mov.f32 " + e.f(rd) + ", " + e.f(rx) + ";"); }
          else if (ins.op == pce::Op::sqrt) { e.line("sqrt.approx.f32 " + e.f(rd) + ", " + e.f(rx) + ";"); }
          else if (ins.op == pce::Op::rsqrt) { e.line("rsqrt.approx.f32 " + e.f(rd) + ", " + e.f(rx) + ";"); }
          else if (ins.op == pce::Op::exp) {
            int t = e.alloc_f();
            e.line("mul.f32 " + e.f(t) + ", " + e.f(rx) + ", " + PtxEmitter::f32_hex(1.4426950408889634f) + ";");
            e.line("ex2.approx.f32 " + e.f(rd) + ", " + e.f(t) + ";");
          } else if (ins.op == pce::Op::log) {
            int t = e.alloc_f();
            e.line("lg2.approx.f32 " + e.f(t) + ", " + e.f(rx) + ";");
            e.line("mul.f32 " + e.f(rd) + ", " + e.f(t) + ", " + PtxEmitter::f32_hex(0.6931471805599453f) + ";");
          } else {  // silu(x) = x / (1 + exp(-x))
            int neg = e.alloc_f(), ex = e.alloc_f(), den = e.alloc_f(), sig = e.alloc_f();
            e.line("mul.f32 " + e.f(neg) + ", " + e.f(rx) + ", " + PtxEmitter::f32_hex(-1.4426950408889634f) + ";");
            e.line("ex2.approx.f32 " + e.f(ex) + ", " + e.f(neg) + ";");
            e.line("add.f32 " + e.f(den) + ", " + e.f(ex) + ", " + PtxEmitter::f32_hex(1.0f) + ";");
            e.line("rcp.approx.f32 " + e.f(sig) + ", " + e.f(den) + ";");
            e.line("mul.f32 " + e.f(rd) + ", " + e.f(rx) + ", " + e.f(sig) + ";");
          }
          res.regs[i] = rd;
        }
        break;
      }
      case pce::Op::row_sum:
      case pce::Op::row_max: {
        const bool is_max = (ins.op == pce::Op::row_max);
        const auto& x = vals[ins.args[0]];
        if (x.layout == gpu::RegLayoutKind::mma_accum) {
          res = {gpu::RegLayoutKind::mma_row_vec, ins.type, {}, x.wm_tiles, 1};
          for (int im = 0; im < x.wm_tiles; ++im) {
            for (int half = 0; half < 2; ++half) {
              int acc = e.alloc_f();
              e.mov_f32(acc, is_max ? -3.402823466e+38f : 0.0f);
              for (int in = 0; in < x.wn_tiles; ++in) {
                const std::size_t b = static_cast<std::size_t>((im * x.wn_tiles + in) * 4 + half * 2);
                e.line(std::string(is_max ? "max.f32 " : "add.f32 ") + e.f(acc) + ", " + e.f(acc) + ", " + e.f(x.regs[b]) + ";");
                e.line(std::string(is_max ? "max.f32 " : "add.f32 ") + e.f(acc) + ", " + e.f(acc) + ", " + e.f(x.regs[b + 1]) + ";");
              }
              res.regs.push_back(emit_warp_reduce(e, acc, 4, is_max));
            }
          }
        } else {
          int acc = e.alloc_f();
          e.mov_f32(acc, is_max ? -3.402823466e+38f : 0.0f);
          for (int rx : x.regs) e.line(std::string(is_max ? "max.f32 " : "add.f32 ") + e.f(acc) + ", " + e.f(acc) + ", " + e.f(rx) + ";");
          res = {gpu::RegLayoutKind::scalar, ins.type, {emit_cta_reduce(e, plan, acc, lane_r, warp_id_r, smem_base_r, is_max)}};
        }
        break;
      }
      case pce::Op::ge:
      case pce::Op::lt: {
        const auto& a = vals[ins.args[0]], &b = vals[ins.args[1]];
        res = pick_template(a, b, ins.type);
        const std::size_t n = std::max(a.regs.size(), b.regs.size());
        res.regs.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
          int p = e.alloc_p(), rd = e.alloc_f();
          e.line(std::string(ins.op == pce::Op::ge ? "setp.ge.f32 " : "setp.lt.f32 ") + e.p(p) + ", " +
                 e.f(fetch_operand_reg(a, res, i)) + ", " + e.f(fetch_operand_reg(b, res, i)) + ";");
          e.line("selp.f32 " + e.f(rd) + ", " + PtxEmitter::f32_hex(1.0f) + ", " + PtxEmitter::f32_hex(0.0f) + ", " + e.p(p) + ";");
          res.regs[i] = rd;
        }
        break;
      }
      case pce::Op::select: {
        const auto& cond = vals[ins.args[0]], &tval = vals[ins.args[1]], &fval = vals[ins.args[2]];
        res = pick_template(tval, fval, ins.type);
        if (cond.layout == gpu::RegLayoutKind::mma_accum) res = {cond.layout, ins.type, {}, cond.wm_tiles, cond.wn_tiles};
        const std::size_t n = std::max({cond.regs.size(), tval.regs.size(), fval.regs.size()});
        res.regs.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
          int p = e.alloc_p(), rd = e.alloc_f();
          e.line("setp.ne.f32 " + e.p(p) + ", " + e.f(fetch_operand_reg(cond, res, i)) + ", " + PtxEmitter::f32_hex(0.0f) + ";");
          e.line("selp.f32 " + e.f(rd) + ", " + e.f(fetch_operand_reg(tval, res, i)) + ", " +
                 e.f(fetch_operand_reg(fval, res, i)) + ", " + e.p(p) + ";");
          res.regs[i] = rd;
        }
        break;
      }
      case pce::Op::left_half:
      case pce::Op::right_half: {
        const auto& x = vals[ins.args[0]];
        const std::size_t half = x.regs.size() / 2;
        const std::size_t beg = (ins.op == pce::Op::right_half) ? half : 0;
        res = {x.layout, ins.type, {x.regs.begin() + beg, x.regs.begin() + beg + half}, x.wm_tiles, std::max(1, x.wn_tiles / 2)};
        break;
      }
      case pce::Op::concat: {
        const auto& a = vals[ins.args[0]], &b = vals[ins.args[1]];
        res = {a.layout, ins.type, a.regs, a.wm_tiles, a.wn_tiles + b.wn_tiles};
        res.regs.insert(res.regs.end(), b.regs.begin(), b.regs.end());
        break;
      }
      default:
        throw std::runtime_error("TileFusion PTX emit_payload: unsupported Op");
    }
  next_op:
    vals.push_back(std::move(res));
  }

  std::vector<gpu::TileReg> outs;
  outs.reserve(payload.results.size());
  for (std::size_t r : payload.results) outs.push_back(vals[r]);
  return outs;
}

}  // namespace tilefusion::host::detail::cuda::ptx
