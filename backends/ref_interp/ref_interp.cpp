module tileir.backend.ref_interp;

import std;

namespace tileir {

namespace {

struct SlotVal {
  Shape shape;
  DType dtype = DType::F32;
  std::vector<float> f;
  std::vector<int32_t> i;

  size_t numel() const noexcept { return static_cast<size_t>(shape_numel(shape)); }
  float f_at(int32_t r, int32_t c) const {
    if (shape.size() < 2) return f[0];
    int32_t rr = (shape[0] == 1) ? 0 : r;
    int32_t cc = (shape[1] == 1) ? 0 : c;
    return f[static_cast<size_t>(rr) * shape[1] + cc];
  }
  int32_t i_at(int32_t r, int32_t c) const {
    if (shape.size() < 2) return i[0];
    int32_t rr = (shape[0] == 1) ? 0 : r;
    int32_t cc = (shape[1] == 1) ? 0 : c;
    return i[static_cast<size_t>(rr) * shape[1] + cc];
  }
};

float read_elem_f32(const void* base, DType storage_dt, int64_t idx) {
  switch (storage_dt) {
    case DType::F32:   return static_cast<const float*>(base)[idx];
    case DType::I32:
    case DType::Index: return static_cast<float>(static_cast<const int32_t*>(base)[idx]);
    case DType::I64:   return static_cast<float>(static_cast<const int64_t*>(base)[idx]);
    case DType::U16:   return static_cast<float>(static_cast<const uint16_t*>(base)[idx]);
    case DType::U8:    return static_cast<float>(static_cast<const uint8_t*>(base)[idx]);
    case DType::BF16:  return bf16_to_f32(static_cast<const uint16_t*>(base)[idx]);
    case DType::F16:   return f16_to_f32(static_cast<const uint16_t*>(base)[idx]);
  }
  return 0.0f;
}

int32_t read_elem_i32(const void* base, DType storage_dt, int64_t idx) {
  switch (storage_dt) {
    case DType::I32:
    case DType::Index: return static_cast<const int32_t*>(base)[idx];
    case DType::I64:   return static_cast<int32_t>(static_cast<const int64_t*>(base)[idx]);
    case DType::U16:   return static_cast<int32_t>(static_cast<const uint16_t*>(base)[idx]);
    case DType::U8:    return static_cast<int32_t>(static_cast<const uint8_t*>(base)[idx]);
    default:           return static_cast<int32_t>(read_elem_f32(base, storage_dt, idx));
  }
}

void write_elem_f32(void* base, DType storage_dt, int64_t idx, float v) {
  switch (storage_dt) {
    case DType::F32:   static_cast<float*>(base)[idx] = v; break;
    case DType::I32:
    case DType::Index: static_cast<int32_t*>(base)[idx] = static_cast<int32_t>(v); break;
    case DType::I64:   static_cast<int64_t*>(base)[idx] = static_cast<int64_t>(v); break;
    case DType::U16:   static_cast<uint16_t*>(base)[idx] = static_cast<uint16_t>(v); break;
    case DType::U8:    static_cast<uint8_t*>(base)[idx] = static_cast<uint8_t>(v); break;
    case DType::BF16:  static_cast<uint16_t*>(base)[idx] = f32_to_bf16(v); break;
    case DType::F16:   static_cast<uint16_t*>(base)[idx] = f32_to_f16(v); break;
  }
}

void write_elem_i32(void* base, DType storage_dt, int64_t idx, int32_t v) {
  switch (storage_dt) {
    case DType::I32:
    case DType::Index: static_cast<int32_t*>(base)[idx] = v; break;
    case DType::I64:   static_cast<int64_t*>(base)[idx] = static_cast<int64_t>(v); break;
    case DType::U16:   static_cast<uint16_t*>(base)[idx] = static_cast<uint16_t>(v); break;
    case DType::U8:    static_cast<uint8_t*>(base)[idx] = static_cast<uint8_t>(v); break;
    default:           write_elem_f32(base, storage_dt, idx, static_cast<float>(v)); break;
  }
}

float eval_elem_scalar(ElemOp op, float a, float b, float c) {
  switch (op) {
    case ElemOp::Add: return a + b;
    case ElemOp::Sub: return a - b;
    case ElemOp::Mul: return a * b;
    case ElemOp::Div: return a / b;
    case ElemOp::Max: return (a > b) ? a : b;
    case ElemOp::Min: return (a < b) ? a : b;
    case ElemOp::Neg: return -a;
    case ElemOp::Abs: return std::fabs(a);
    case ElemOp::Sqrt: return std::sqrt(a);
    case ElemOp::Floor: return std::floor(a);
    case ElemOp::CmpGt: return (a > b) ? 1.0f : 0.0f;
    case ElemOp::CmpLt: return (a < b) ? 1.0f : 0.0f;
    case ElemOp::CmpEq: return (a == b) ? 1.0f : 0.0f;
    case ElemOp::Select: return (a != 0.0f) ? b : c;
    case ElemOp::Fma: return std::fmaf(a, b, c);
    case ElemOp::Fms: return std::fmaf(a, b, -c);
    case ElemOp::Fnma: return std::fmaf(-a, b, c);
    case ElemOp::Rsqrt: return 1.0f / std::sqrt(a);
    case ElemOp::Exp: return std::exp(a);
    case ElemOp::Exp2: return std::exp2(a);
    case ElemOp::Log: return std::log(a);
    case ElemOp::Log2: return std::log2(a);
    case ElemOp::Sin: return std::sin(a);
    case ElemOp::Cos: return std::cos(a);
    case ElemOp::Tanh: return std::tanh(a);
    case ElemOp::Erf: return std::erf(a);
  }
  return 0.0f;
}

int32_t eval_int_scalar(IntOp op, int32_t a, int32_t b, int32_t c) {
  switch (op) {
    case IntOp::Add: return a + b;
    case IntOp::Sub: return a - b;
    case IntOp::Mul: return a * b;
    case IntOp::Div: return (b != 0) ? (a / b) : 0;
    case IntOp::Mod: return (b != 0) ? (a % b) : 0;
    case IntOp::Shl: return a << (b & 31);
    case IntOp::Shr: return a >> (b & 31);
    case IntOp::And: return a & b;
    case IntOp::Or:  return a | b;
    case IntOp::Xor: return a ^ b;
    case IntOp::Min: return std::min(a, b);
    case IntOp::Max: return std::max(a, b);
    case IntOp::CmpLt: return (a < b) ? 1 : 0;
    case IntOp::CmpLe: return (a <= b) ? 1 : 0;
    case IntOp::CmpGt: return (a > b) ? 1 : 0;
    case IntOp::CmpGe: return (a >= b) ? 1 : 0;
    case IntOp::CmpEq: return (a == b) ? 1 : 0;
    case IntOp::Select: return (a != 0) ? b : c;
  }
  return 0;
}

class RefInterpKernel final : public ICompiledKernel {
 public:
  explicit RefInterpKernel(KernelIR ir) : ir_(std::move(ir)) {}

  void invoke(void** buffers, const float* scalars, void* local_scratch) const override {
    std::vector<SlotVal> env(ir_.values.size());
    std::vector<int32_t> loop_idx;
    exec_region(ir_.root_region, buffers, scalars, local_scratch, env, loop_idx, nullptr);
  }

 private:
  void* resolve_buf(uint32_t pid, void** buffers, void* scratch) const {
    const auto& bp = ir_.params[pid];
    if (bp.space == MemSpace::Local) {
      return static_cast<uint8_t*>(scratch) + bp.local_offset;
    }
    size_t gidx = 0;
    for (uint32_t i = 0; i < pid; ++i) {
      if (ir_.params[i].space == MemSpace::Global) ++gidx;
    }
    return buffers[gidx];
  }

  void exec_map(const MapOp& mop, size_t dim, void** buffers, const float* scalars,
                void* scratch, std::vector<SlotVal>& env,
                std::vector<int32_t>& loop_idx) const {
    if (dim == mop.grid.size()) {
      exec_region(mop.body, buffers, scalars, scratch, env, loop_idx, nullptr);
      return;
    }
    int32_t bound = mop.grid[dim].max_val;
    if (mop.grid[dim].is_symbolic() && scalars) {
      int32_t sv = static_cast<int32_t>(scalars[mop.grid[dim].sym_id]);
      bound = std::clamp(sv, 0, bound);
    }
    loop_idx.push_back(0);
    for (int32_t i = 0; i < bound; ++i) {
      loop_idx.back() = i;
      exec_map(mop, dim + 1, buffers, scalars, scratch, env, loop_idx);
    }
    loop_idx.pop_back();
  }

  void exec_region(RegionId rid, void** buffers, const float* scalars, void* scratch,
                   std::vector<SlotVal>& env, std::vector<int32_t>& loop_idx,
                   SmallVec<ValId, 4>* yield_out) const {
    for (OpId oid : ir_.regions[rid].ops) {
      const Op& op = ir_.ops[oid];
      if (op.erased) continue;

      std::visit([&](const auto& p) {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, MapOp>) {
          exec_map(p, 0, buffers, scalars, scratch, env, loop_idx);
        } else if constexpr (std::is_same_v<T, ForOp>) {
          int32_t ub = (p.ub_val != kInvalidVal) ? env[p.ub_val].i[0] : p.ub;
          for (size_t i = 0; i < p.init_args.size(); ++i) env[p.iter_args[i]] = env[p.init_args[i]];
          loop_idx.push_back(p.lb);
          for (int32_t iv = p.lb; iv < ub; iv += p.step) {
            loop_idx.back() = iv;
            SmallVec<ValId, 4> yielded;
            exec_region(p.body, buffers, scalars, scratch, env, loop_idx, &yielded);
            for (size_t i = 0; i < yielded.size(); ++i) env[p.iter_args[i]] = env[yielded[i]];
          }
          loop_idx.pop_back();
          for (size_t i = 0; i < p.outputs.size(); ++i) env[p.outputs[i]] = env[p.iter_args[i]];
        } else if constexpr (std::is_same_v<T, YieldOp>) {
          if (yield_out) *yield_out = p.values;
        } else if constexpr (std::is_same_v<T, AllocOp> || std::is_same_v<T, BarrierOp>) {
          // Local memory already allocated in scratch; single-threaded interpreter barrier is no-op
        } else if constexpr (std::is_same_v<T, IndexOp>) {
          env[p.output] = SlotVal{Shape{1}, DType::Index, {}, {loop_idx[p.dim_idx] * p.scale}};
        } else if constexpr (std::is_same_v<T, ConstF32Op>) {
          float v = (p.scalar_idx >= 0 && scalars) ? scalars[p.scalar_idx] : p.value;
          Shape sh = p.tile_shape.empty() ? Shape{1} : p.tile_shape;
          env[p.output] = SlotVal{sh, DType::F32, std::vector<float>(shape_numel(sh), v), {}};
        } else if constexpr (std::is_same_v<T, ConstI32Op>) {
          int32_t v = (p.scalar_idx >= 0 && scalars) ? static_cast<int32_t>(scalars[p.scalar_idx]) : p.value;
          Shape sh = p.tile_shape.empty() ? Shape{1} : p.tile_shape;
          std::vector<int32_t> data(shape_numel(sh), v);
          if (sh.size() == 2 && (p.step_r != 0 || p.step_c != 0)) {
            int32_t TM = sh[0], TN = sh[1];
            for (int32_t r = 0; r < TM; ++r) {
              for (int32_t c = 0; c < TN; ++c) {
                data[static_cast<size_t>(r) * TN + c] = v + r * p.step_r + c * p.step_c;
              }
            }
          }
          env[p.output] = SlotVal{sh, DType::I32, {}, std::move(data)};
        } else if constexpr (std::is_same_v<T, LoadOp>) {
          const auto& bp = ir_.params[p.param_idx];
          const void* base = resolve_buf(p.param_idx, buffers, scratch);
          bool masked = (p.mask_val != kInvalidVal && env[p.mask_val].i[0] == 0);
          float pad_f = (p.pad_val != kInvalidVal && env[p.pad_val].dtype == DType::F32) ? env[p.pad_val].f[0] : 0.0f;
          int32_t pad_i = (p.pad_val != kInvalidVal && dtype_is_int(env[p.pad_val].dtype)) ? env[p.pad_val].i[0] : 0;

          if (!p.tile_shape.empty()) {
            int32_t TM = p.tile_shape[0], TN = p.tile_shape[1];
            int64_t off0 = (p.offset_val != kInvalidVal) ? env[p.offset_val].i[0] : 0;
            int32_t sr = p.strides.size() > 0 ? p.strides[0] : TN;
            int32_t sc = p.strides.size() > 1 ? p.strides[1] : 1;
            int32_t cr = (p.coord_r != kInvalidVal) ? env[p.coord_r].i[0] : 0;
            int32_t cc = (p.coord_c != kInvalidVal) ? env[p.coord_c].i[0] : 0;
            if (p.coord_addr) {
              off0 += static_cast<int64_t>(cr) * sr + static_cast<int64_t>(cc) * sc;
            }
            bool has_b = (p.bound_r != kInvalidVal) || (p.static_bound_r > 0);
            int32_t br = (p.static_bound_r > 0) ? p.static_bound_r : (has_b ? env[p.bound_r].i[0] : 0);
            int32_t bc = (p.static_bound_c > 0) ? p.static_bound_c : (has_b ? env[p.bound_c].i[0] : 0);

            SlotVal sv{p.tile_shape, bp.dtype, {}, {}};
            if (dtype_is_int(bp.dtype)) sv.i.resize(static_cast<size_t>(TM) * TN, pad_i);
            else sv.f.resize(static_cast<size_t>(TM) * TN, pad_f);

            if (!masked) {
              for (int32_t r = 0; r < TM; ++r) {
                for (int32_t c = 0; c < TN; ++c) {
                  if (has_b && (cr + r >= br || cc + c >= bc || cr + r < 0 || cc + c < 0)) continue;
                  int64_t idx = off0 + static_cast<int64_t>(r) * sr + static_cast<int64_t>(c) * sc;
                  if (dtype_is_int(bp.dtype)) sv.i[static_cast<size_t>(r) * TN + c] = read_elem_i32(base, bp.storage_dtype, idx);
                  else sv.f[static_cast<size_t>(r) * TN + c] = read_elem_f32(base, bp.storage_dtype, idx);
                }
              }
            }
            env[p.output] = std::move(sv);
          } else {
            int64_t idx = 0;
            if (p.offset_val != kInvalidVal) {
              idx = env[p.offset_val].i[0];
            } else {
              for (size_t d = 0; d < p.strides.size() && d < loop_idx.size(); ++d) {
                idx += static_cast<int64_t>(loop_idx[d]) * p.strides[d];
              }
            }
            if (dtype_is_int(bp.dtype)) {
              int32_t v = masked ? pad_i : read_elem_i32(base, bp.storage_dtype, idx);
              env[p.output] = SlotVal{Shape{1}, DType::I32, {}, {v}};
            } else {
              float v = masked ? pad_f : read_elem_f32(base, bp.storage_dtype, idx);
              env[p.output] = SlotVal{Shape{1}, DType::F32, {v}, {}};
            }
          }
        } else if constexpr (std::is_same_v<T, StoreOp>) {
          const auto& bp = ir_.params[p.param_idx];
          void* base = resolve_buf(p.param_idx, buffers, scratch);
          if (p.mask_val != kInvalidVal && env[p.mask_val].i[0] == 0) return;
          const SlotVal& src = env[p.value];

          if (!p.tile_shape.empty()) {
            int32_t TM = p.tile_shape[0], TN = p.tile_shape[1];
            int64_t off0 = (p.offset_val != kInvalidVal) ? env[p.offset_val].i[0] : 0;
            int32_t sr = p.strides.size() > 0 ? p.strides[0] : TN;
            int32_t sc = p.strides.size() > 1 ? p.strides[1] : 1;
            int32_t cr = (p.coord_r != kInvalidVal) ? env[p.coord_r].i[0] : 0;
            int32_t cc = (p.coord_c != kInvalidVal) ? env[p.coord_c].i[0] : 0;
            if (p.coord_addr) {
              off0 += static_cast<int64_t>(cr) * sr + static_cast<int64_t>(cc) * sc;
            }
            bool has_b = (p.bound_r != kInvalidVal) || (p.static_bound_r > 0);
            int32_t br = (p.static_bound_r > 0) ? p.static_bound_r : (has_b ? env[p.bound_r].i[0] : 0);
            int32_t bc = (p.static_bound_c > 0) ? p.static_bound_c : (has_b ? env[p.bound_c].i[0] : 0);

            for (int32_t r = 0; r < TM; ++r) {
              for (int32_t c = 0; c < TN; ++c) {
                if (has_b && (cr + r >= br || cc + c >= bc || cr + r < 0 || cc + c < 0)) continue;
                int64_t idx = off0 + static_cast<int64_t>(r) * sr + static_cast<int64_t>(c) * sc;
                if (dtype_is_int(bp.dtype)) write_elem_i32(base, bp.storage_dtype, idx, src.i_at(r, c));
                else write_elem_f32(base, bp.storage_dtype, idx, src.f_at(r, c));
              }
            }
          } else {
            int64_t idx = 0;
            if (p.offset_val != kInvalidVal) {
              idx = env[p.offset_val].i[0];
            } else {
              for (size_t d = 0; d < p.strides.size() && d < loop_idx.size(); ++d) {
                idx += static_cast<int64_t>(loop_idx[d]) * p.strides[d];
              }
            }
            if (dtype_is_int(bp.dtype)) write_elem_i32(base, bp.storage_dtype, idx, src.i[0]);
            else write_elem_f32(base, bp.storage_dtype, idx, src.f[0]);
          }
        } else if constexpr (std::is_same_v<T, AtomicRmwOp>) {
          if (p.mask_val != kInvalidVal && env[p.mask_val].i[0] == 0) return;
          void* base = resolve_buf(p.param_idx, buffers, scratch);
          float& cell = static_cast<float*>(base)[env[p.offset_val].i[0]];
          const float v = env[p.value].f[0];
          switch (p.op) {
            case AtomicOp::Add:  cell += v; break;
            case AtomicOp::Max:  if (v > cell) cell = v; break;
            case AtomicOp::Min:  if (v < cell) cell = v; break;
            case AtomicOp::Exch: cell = v; break;
          }
        } else if constexpr (std::is_same_v<T, ElemOpNode>) {
          const Shape& osh = ir_.values[p.output].type.shape;
          SlotVal sv{osh, DType::F32, std::vector<float>(shape_numel(osh)), {}};
          int32_t M = (osh.size() == 2) ? osh[0] : 1;
          int32_t N = (osh.size() == 2) ? osh[1] : 1;
          for (int32_t r = 0; r < M; ++r) {
            for (int32_t c = 0; c < N; ++c) {
              float a = env[p.inputs[0]].f_at(r, c);
              float b = (p.inputs.size() > 1) ? env[p.inputs[1]].f_at(r, c) : 0.0f;
              float cc = (p.inputs.size() > 2) ? env[p.inputs[2]].f_at(r, c) : 0.0f;
              sv.f[static_cast<size_t>(r) * N + c] = eval_elem_scalar(p.op, a, b, cc);
            }
          }
          env[p.output] = std::move(sv);
        } else if constexpr (std::is_same_v<T, IntElemOpNode>) {
          const Shape& osh = ir_.values[p.output].type.shape;
          SlotVal sv{osh, DType::I32, {}, std::vector<int32_t>(shape_numel(osh))};
          int32_t M = (osh.size() == 2) ? osh[0] : 1;
          int32_t N = (osh.size() == 2) ? osh[1] : 1;
          for (int32_t r = 0; r < M; ++r) {
            for (int32_t c = 0; c < N; ++c) {
              int32_t a = env[p.inputs[0]].i_at(r, c);
              int32_t b = (p.inputs.size() > 1) ? env[p.inputs[1]].i_at(r, c) : 0;
              int32_t cc = (p.inputs.size() > 2) ? env[p.inputs[2]].i_at(r, c) : 0;
              sv.i[static_cast<size_t>(r) * N + c] = eval_int_scalar(p.op, a, b, cc);
            }
          }
          env[p.output] = std::move(sv);
        } else if constexpr (std::is_same_v<T, CastOpNode>) {
          const auto& ty = ir_.values[p.output].type;
          const SlotVal& src = env[p.input];
          size_t n = static_cast<size_t>(shape_numel(ty.shape));
          SlotVal sv{ty.shape, ty.dtype, {}, {}};
          if (dtype_is_int(ty.dtype)) {
            sv.i.resize(n);
            for (size_t k = 0; k < n; ++k) {
              if (p.op == CastOp::FpToSi) sv.i[k] = static_cast<int32_t>(src.f[k]);
              else if (p.op == CastOp::FpToSiRound) sv.i[k] = static_cast<int32_t>(std::nearbyintf(src.f[k]));
              else sv.i[k] = std::bit_cast<int32_t>(src.f[k]);
            }
          } else {
            sv.f.resize(n);
            for (size_t k = 0; k < n; ++k) {
              if (p.op == CastOp::SiToFp) sv.f[k] = static_cast<float>(src.i[k]);
              else sv.f[k] = std::bit_cast<float>(src.i[k]);
            }
          }
          env[p.output] = std::move(sv);
        } else if constexpr (std::is_same_v<T, ReduceOpNode>) {
          const SlotVal& src = env[p.input];
          const Shape& osh = ir_.values[p.output].type.shape;
          float init = (p.op == ReduceOp::Sum) ? 0.0f : -1e30f;
          auto comb = [&](float acc, float v) {
            return (p.op == ReduceOp::Sum) ? (acc + v) : std::max(acc, v);
          };
          int32_t M = (src.shape.size() == 2) ? src.shape[0] : 1;
          int32_t N = (src.shape.size() == 2) ? src.shape[1] : static_cast<int32_t>(src.numel());
          SlotVal sv{osh, DType::F32, std::vector<float>(shape_numel(osh), init), {}};
          if (p.axis < 0) {
            float acc = init;
            for (float v : src.f) acc = comb(acc, v);
            sv.f[0] = acc;
          } else if (p.axis == 0) {
            for (int32_t c = 0; c < N; ++c) {
              float acc = init;
              for (int32_t r = 0; r < M; ++r) acc = comb(acc, src.f[static_cast<size_t>(r) * N + c]);
              sv.f[c] = acc;
            }
          } else {
            for (int32_t r = 0; r < M; ++r) {
              float acc = init;
              for (int32_t c = 0; c < N; ++c) acc = comb(acc, src.f[static_cast<size_t>(r) * N + c]);
              sv.f[r] = acc;
            }
          }
          env[p.output] = std::move(sv);
        } else if constexpr (std::is_same_v<T, DotOpNode>) {
          const SlotVal& A = env[p.lhs];
          const SlotVal& B = env[p.rhs];
          int32_t M = p.trans_a ? A.shape[1] : A.shape[0];
          int32_t K = p.trans_a ? A.shape[0] : A.shape[1];
          int32_t N = p.trans_b ? B.shape[0] : B.shape[1];
          SlotVal sv{Shape{M, N}, DType::F32, std::vector<float>(static_cast<size_t>(M) * N, 0.0f), {}};
          if (p.acc != kInvalidVal) sv.f = env[p.acc].f;
          for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
              float sum = sv.f[static_cast<size_t>(m) * N + n];
              for (int32_t k = 0; k < K; ++k) {
                float a = p.trans_a ? A.f[static_cast<size_t>(k) * M + m]
                                    : A.f[static_cast<size_t>(m) * K + k];
                float b = p.trans_b ? B.f[static_cast<size_t>(n) * K + k]
                                    : B.f[static_cast<size_t>(k) * N + n];
                sum += a * b;
              }
              sv.f[static_cast<size_t>(m) * N + n] = sum;
            }
          }
          env[p.output] = std::move(sv);
        }
      }, op.payload);
    }
  }

  KernelIR ir_;
};

}  // namespace

RefInterpBackend::RefInterpBackend()
    : hw_spec_(HardwareSpec::from_target(profile())) {}

TargetProfile RefInterpBackend::profile() const {
  TargetProfile tp;
  tp.backend = BackendKind::RefInterp;
  tp.arch = "ref_interp";
  tp.vector_lanes_f32 = 1;
  tp.num_threads = 1;
  return tp;
}

Result<std::unique_ptr<ICompiledKernel>> RefInterpBackend::compile(const KernelIR& ir) {
  if (auto v = verify_ir(ir); !v) return std::unexpected(v.error());
  return std::make_unique<RefInterpKernel>(ir);
}

}  // namespace tileir
