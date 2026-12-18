#include "ttir_builder.hpp"

namespace tilefusion::host::detail::cuda {
namespace {

using pce::Shape;
using std::size_t;
using std::string;
using std::format;
using Value = TtirValue;

class Lowering : private TtirBuilder {
 public:
  Lowering(const ScheduledKernel& kernel, DType storage, bool tf32)
      : TtirBuilder(storage == DType::f16 ? "f16" : "f32"),
        program(kernel.kernel.program()), dims(kernel.shape), schedule(kernel.schedule),
        allow_tf32(tf32) {}

  Lowering(const BatchedKernelStep& batch, DType storage, bool tf32)
      : TtirBuilder(storage == DType::f16 ? "f16" : "f32"),
        program(batch.proto.kernel.program()), dims(batch.proto.shape),
        schedule(batch.proto.schedule), allow_tf32(tf32), batch_items(&batch.items) {}

  Source run() {
    if (batch_items) return run_batched();
    std::vector<size_t> counts;
    counts.reserve(program.grid.size());
    for (const auto& axis : program.grid) {
      const auto n = extent(axis.dim);
      const auto c = n / axis.step + (n % axis.step != 0);
      if (!c) return {};
      if (c > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("CUDA grid too large");
      counts.push_back(c);
    }
    const bool split_k = schedule.split_k > 1;
    const size_t eb = element == "f16" ? 2 : 4;
    code = "module {\n  tt.func public @compute(";
    for (size_t i = 0; i < program.tensors.size(); ++i) {
      if (i) code += ", ";
      const auto& t = program.tensors[i];
      const size_t r = extent(t.shape[0]), c = extent(t.shape[1]);
      const bool split_out = split_k && i + 1 == program.tensors.size();
      const string pelem = split_out ? "f32" : element;
      // cuMemAlloc and ArenaPlan guarantee 256B base alignment; only tiny scalar views (<16B) can be unaligned.
      const bool aligned16 = split_out
                                 ? (r > 0 && c > 0 && (r * c) % 4 == 0)
                                 : ((r > 0 && c > 0) &&
                                    (r >= 16 || c >= 16 || r * c * eb >= 16 || dims.batch > 1));
      code += aligned16 ? format("%arg{}: !tt.ptr<{}> {{tt.divisibility = 16 : i32}}", i, pelem)
                        : format("%arg{}: !tt.ptr<{}>", i, pelem);
    }
    code += ") {\n";
    auto grid = emit_grid(counts);
    if (split_k) {
      grid[2] = static_cast<unsigned>(schedule.split_k);
      pid_k = put("tt.get_program_id z : i32");
    }
    emit_body_and_stores(split_k);
    return {std::move(code), grid, static_cast<int>(schedule.num_warps),
            static_cast<int>(schedule.num_stages)};
  }

  Source run_batched() {
    size_t total_blocks = 0;
    for (const auto& it : *batch_items) {
      size_t blks = 1;
      for (const auto& ax : program.grid) {
        const size_t ext = ax.dim == "M" ? it.shape.m : ax.dim == "N" ? it.shape.n : 1;
        blks *= (ext + ax.step - 1) / ax.step;
      }
      total_blocks += blks;
    }
    if (!total_blocks) return {};
    if (total_blocks > static_cast<size_t>(std::numeric_limits<int>::max()))
      throw std::overflow_error("CUDA batched grid too large");

    const size_t P = std::bit_ceil(std::max<size_t>(2, batch_items->size()));
    const size_t T = program.tensors.size();
    const size_t S = T + 4;
    code = "module {\n  tt.func public @compute("
           "%arg0: !tt.ptr<i64> {tt.divisibility = 16 : i32}, "
           "%arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {\n";

    const auto pid = put("tt.get_program_id x : i32");
    const auto p_ty = format("tensor<{}xi32>", P);
    const auto p_i1 = format("tensor<{}xi1>", P);
    const auto p_ptr = format("tensor<{}x!tt.ptr<i32>>", P);
    const auto idx = put(format("tt.make_range {{end = {} : i32, start = 0 : i32}} : {}", P, p_ty));
    const auto pbase = put(format("tt.splat %arg1 : !tt.ptr<i32> -> {}", p_ptr));
    const auto pptr = put(format("tt.addptr {}, {} : {}, {}", pbase, idx, p_ptr, p_ty));
    const auto pref = put(format("tt.load {} : {}", pptr, p_ptr));
    const auto pids = put(format("tt.splat {} : i32 -> {}", pid, p_ty));
    const auto le = binary("arith.cmpi sle,", pref, pids, p_ty);
    const auto lei = cast("arith.extui", le, p_i1, p_ty);
    const auto cnt = put(format(R"ir("tt.reduce"({}) <{{axis = 0 : i32}}> ({{)ir", lei));
    code += "    ^bb0(%rx: i32, %ry: i32):\n";
    const auto rsum = binary("arith.addi", "%rx", "%ry", "i32");
    code += format("    tt.reduce.return {} : i32\n    }}) : ({}) -> i32\n", rsum, p_ty);
    const auto item = binary("arith.subi", cnt, integer(1), "i32");
    const auto desc_base = binary("arith.muli", item, integer(S), "i32");

    auto load_desc = [&](size_t field) {
      const auto off = field ? binary("arith.addi", desc_base, integer(field), "i32") : desc_base;
      const auto dp = put(format("tt.addptr %arg0, {} : !tt.ptr<i64>, i32", off));
      return put(format("tt.load {} : !tt.ptr<i64>", dp));
    };
    tensor_ptrs.reserve(T);
    for (size_t t = 0; t < T; ++t) {
      const auto raw = load_desc(t);
      tensor_ptrs.push_back(put(format("tt.int_to_ptr {} : i64 -> !tt.ptr<{}>", raw, element)));
    }
    dyn_m = cast("arith.trunci", load_desc(T), "i64", "i32");
    dyn_n = cast("arith.trunci", load_desc(T + 1), "i64", "i32");
    dyn_k = cast("arith.trunci", load_desc(T + 2), "i64", "i32");
    const auto blk0 = cast("arith.trunci", load_desc(T + 3), "i64", "i32");
    const auto local_pid = binary("arith.subi", pid, blk0, "i32");

    auto scale = [&](const string& id, size_t step) {
      return step == 1 ? id : binary("arith.muli", id, integer(step), "i32");
    };
    coords.resize(program.grid.size());
    if (program.grid.size() == 1) {
      coords[0] = scale(local_pid, program.grid[0].step);
    } else {
      const size_t bn = program.grid[1].step;
      const auto grid_n = bn == 1 ? dyn_n
                                  : binary("arith.divui",
                                           binary("arith.addi", dyn_n, integer(bn - 1), "i32"),
                                           integer(bn), "i32");
      const auto pid_m = binary("arith.divui", local_pid, grid_n, "i32");
      const auto pid_n = binary("arith.remui", local_pid, grid_n, "i32");
      coords[0] = scale(pid_m, program.grid[0].step);
      coords[1] = scale(pid_n, bn);
    }

    emit_body_and_stores(false);
    return {std::move(code), {static_cast<unsigned>(total_blocks), 1u, 1u},
            static_cast<int>(schedule.num_warps), static_cast<int>(schedule.num_stages)};
  }

  void emit_body_and_stores(bool split_k) {
    std::vector<Value> values;
    block(program.prologue, values);
    if (program.reduce) {
      auto reduced = reduction(*program.reduce, values);
      for (auto& v : reduced) values.push_back(std::move(v));
    }
    block(program.body, values);
    size_t output = program.tensors.size() - program.stores.size();
    for (auto& store : program.stores) {
      auto v = values[store.value];
      auto [ptr, mask] = address(output++, store.offsets, v.shape, store.batched, split_k);
      const string selem = split_k ? "f32" : element;
      if (selem == "f16") v.name = cast("arith.truncf", v.name, type(v.shape), type(v.shape, selem));
      const string pty = type(v.shape, "!tt.ptr<" + selem + ">");
      if (mask.empty())
        code += format("    tt.store {}, {} : {}\n", ptr, v.name, pty);
      else
        code += format("    tt.store {}, {}, {} : {}\n", ptr, v.name, mask, pty);
    }
    code += "    tt.return\n  }\n}\n";
  }

 private:
  const pce::Program& program;
  ProblemShape dims;
  ScheduleConfig schedule;
  bool allow_tf32 = false;
  const std::vector<BatchItem>* batch_items = nullptr;
  std::vector<string> coords;
  std::vector<string> tensor_ptrs;
  string pid_k, dyn_m, dyn_n, dyn_k;

  std::array<unsigned, 3> emit_grid(const std::vector<size_t>& counts) {
    auto scale = [&](const string& id, size_t step) {
      return step == 1 ? id : binary("arith.muli", id, integer(step), "i32");
    };
    const size_t rank = counts.size();
    coords.resize(rank);
    const bool mn_tail = rank >= 2 && rank <= 3 &&
                         program.grid[rank - 2].dim == "M" && program.grid[rank - 1].dim == "N";
    const size_t gm = mn_tail ? std::min(schedule.l2_swizzle_group_m, counts[rank - 2]) : 1;
    if (mn_tail && gm > 1 && counts[rank - 1] > 1) {
      const size_t m_idx = rank - 2, n_idx = rank - 1;
      const size_t grid_m = counts[m_idx], grid_n = counts[n_idx];
      if (grid_m > static_cast<size_t>(std::numeric_limits<int>::max()) / grid_n)
        throw std::overflow_error("CUDA grid too large");
      auto pid = put("tt.get_program_id x : i32");
      auto group_size = integer(gm * grid_n);
      auto group_id = binary("arith.divui", pid, group_size, "i32");
      auto first_m = binary("arith.muli", group_id, integer(gm), "i32");
      auto gm_val = integer(gm);
      auto group_size_m = (grid_m % gm == 0)
          ? gm_val
          : binary("arith.minui", binary("arith.subi", integer(grid_m), first_m, "i32"), gm_val, "i32");
      auto in_group = binary("arith.remui", pid, group_size, "i32");
      auto pid_m = binary("arith.addi", first_m, binary("arith.remui", in_group, group_size_m, "i32"), "i32");
      auto pid_n = binary("arith.divui", in_group, group_size_m, "i32");
      coords[m_idx] = scale(pid_m, program.grid[m_idx].step);
      coords[n_idx] = scale(pid_n, program.grid[n_idx].step);
      unsigned grid_y = 1;
      if (m_idx == 1) {
        grid_y = static_cast<unsigned>(counts[0]);
        coords[0] = scale(put("tt.get_program_id y : i32"), program.grid[0].step);
      }
      return {static_cast<unsigned>(grid_m * grid_n), grid_y, 1u};
    }
    if (rank <= 3) {
      // Reserve hardware grid.x (2^31-1 limit) for M on 1D/2D/3D, N on y, and batch B on z.
      std::array<unsigned, 3> grid{1, 1, 1};
      auto bind = [&](size_t logical_axis, size_t hw_axis, std::string_view dim_name) {
        grid[hw_axis] = static_cast<unsigned>(counts[logical_axis]);
        coords[logical_axis] = scale(put(format("tt.get_program_id {} : i32", dim_name)),
                                     program.grid[logical_axis].step);
      };
      if (rank == 1) {
        bind(0, 0, "x");
      } else if (rank == 2 && program.grid[0].dim == "B") {
        bind(1, 0, "x");
        bind(0, 1, "y");
      } else if (rank == 2) {
        bind(0, 0, "x");
        bind(1, 1, "y");
      } else if (rank == 3) {
        bind(1, 0, "x");
        bind(2, 1, "y");
        bind(0, 2, "z");
      }
      return grid;
    }
    size_t flat = 1;
    for (auto c : counts) {
      if (c > static_cast<size_t>(std::numeric_limits<int>::max()) / flat)
        throw std::overflow_error("CUDA grid too large");
      flat *= c;
    }
    auto id = put("tt.get_program_id x : i32");
    for (size_t i = rank; i-- > 0;) {
      auto blocks = integer(counts[i]);
      auto index = i ? binary("arith.remui", id, blocks, "i32") : id;
      coords[i] = scale(index, program.grid[i].step);
      if (i) id = binary("arith.divui", id, blocks, "i32");
    }
    return {static_cast<unsigned>(flat), 1u, 1u};
  }

  static string type(Shape shape, std::string_view elem = "f32") { return ttir_type(shape, elem); }

  size_t extent(const string& axis) const {
    if (axis == "B") return dims.batch;
    if (axis == "M") return dims.m;
    if (axis == "N") return dims.n;
    if (axis == "K") return dims.k;
    if (axis == "1") return 1;
    return program.full_axes.at(axis);
  }

  bool axis_exact(size_t axis, size_t dim_ext, const pce::Offsets& offsets, Shape shape) const {
    const size_t tile = shape[axis];
    if (!std::has_single_bit(tile)) return false;
    if (!offsets[axis]) return tile <= dim_ext;
    const size_t cid = *offsets[axis];
    if (cid < program.grid.size()) return program.grid[cid].step == tile && dim_ext % tile == 0;
    return program.reduce && !program.reduce->lower && !program.reduce->upper &&
           program.reduce->axis.step == tile && dim_ext % tile == 0;
  }

  string dyn_dim_i32(const string& axis) {
    if (axis == "M") return dyn_m;
    if (axis == "N") return dyn_n;
    if (axis == "K") return dyn_k;
    return integer(1);
  }

  string emit_scalar_modes(std::span<const pce::AxisMode> modes, string x, bool wide) {
    const char* ty = wide ? "i64" : "i32";
    auto cnst = [&](std::int64_t v) { return put(format("arith.constant {} : {}", v, ty)); };
    string acc;
    auto accum = [&](string term) { acc = acc.empty() ? std::move(term) : binary("arith.addi", acc, term, ty); };
    if (modes.empty()) return cnst(0);
    for (size_t i = modes.size(); --i > 0;) {
      const auto d = cnst(modes[i].size);
      const auto rem = binary("arith.remui", x, d, ty);
      x = binary("arith.divui", x, d, ty);
      if (modes[i].stride != 0) {
        accum(modes[i].stride == 1 ? rem : binary("arith.muli", rem, cnst(modes[i].stride), ty));
      }
    }
    if (modes[0].stride != 0) {
      accum(modes[0].stride == 1 ? x : binary("arith.muli", x, cnst(modes[0].stride), ty));
    }
    return acc.empty() ? cnst(0) : acc;
  }

  std::pair<string, string> address(size_t arg, const pce::Offsets& offsets, Shape shape,
                                    bool batched = false, bool split_store = false,
                                    const pce::StridedView* batch_view = nullptr) {
    const auto& tensor = program.tensors[arg];
    const Shape r1{std::bit_ceil(shape[0]), 1}, c1{1, std::bit_ceil(shape[1])};
    const auto r_idx = lanes_1d(shape[0], 0, offsets[0] ? coords[*offsets[0]] : string{});
    const auto c_idx = lanes_1d(shape[1], 1, offsets[1] ? coords[*offsets[1]] : string{});

    if (batch_items) {
      string mask;
      const auto rows_v = dyn_dim_i32(tensor.shape[0]);
      const auto cols_v = dyn_dim_i32(tensor.shape[1]);
      if (!(tensor.shape[0] == "1" && shape[0] == 1 && !offsets[0])) {
        auto vr = binary("arith.cmpi slt,", r_idx, splat(rows_v, r1), type(r1, "i32"));
        mask = expand({vr, r1}, shape, "i1");
      }
      if (!(tensor.shape[1] == "1" && shape[1] == 1 && !offsets[1])) {
        auto vc = binary("arith.cmpi slt,", c_idx, splat(cols_v, c1), type(c1, "i32"));
        auto bc = expand({vc, c1}, shape, "i1");
        mask = mask.empty() ? std::move(bc) : binary("arith.andi", mask, bc, type(shape, "i1"));
      }
      auto ptr = splat(tensor_ptrs[arg], shape, "!tt.ptr<" + element + ">");
      auto row_off = tensor.shape[1] == "1"
                         ? r_idx
                         : binary("arith.muli", r_idx, splat(cols_v, r1), type(r1, "i32"));
      auto offset = binary("arith.addi", expand({row_off, r1}, shape, "i32"),
                           expand({c_idx, c1}, shape, "i32"), type(shape, "i32"));
      auto result = put(format("tt.addptr {}, {} : {}, {}", ptr, offset, pointer_type(shape),
                               type(shape, "i32")));
      return {result, mask};
    }

    const size_t rows = extent(tensor.shape[0]), cols = extent(tensor.shape[1]);
    string mask;
    if (!axis_exact(0, rows, offsets, shape)) {
      auto valid_r = binary("arith.cmpi slt,", r_idx, iconst(static_cast<std::int64_t>(rows), r1),
                            type(r1, "i32"));
      mask = expand({valid_r, r1}, shape, "i1");
    }
    if (!axis_exact(1, cols, offsets, shape)) {
      auto valid_c = binary("arith.cmpi slt,", c_idx, iconst(static_cast<std::int64_t>(cols), c1),
                            type(c1, "i32"));
      auto bc = expand({valid_c, c1}, shape, "i1");
      mask = mask.empty() ? std::move(bc) : binary("arith.andi", mask, bc, type(shape, "i1"));
    }

    const string pelem = split_store ? "f32" : element;
    const string pty = type(shape, "!tt.ptr<" + pelem + ">");
    auto base = format("%arg{}", arg);
    if (split_store) {
      const size_t plane = rows * cols;
      const bool k_i32 = plane <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                         (!plane || schedule.split_k <= static_cast<size_t>(std::numeric_limits<int>::max()) / plane);
      if (k_i32) {
        auto koff = binary("arith.muli", pid_k, integer(plane), "i32");
        base = put(format("tt.addptr {}, {} : !tt.ptr<f32>, i32", base, koff));
      } else {
        auto k64 = cast("arith.extui", pid_k, "i32", "i64");
        auto koff = binary("arith.muli", k64, put(format("arith.constant {} : i64", plane)), "i64");
        base = put(format("tt.addptr {}, {} : !tt.ptr<f32>, i64", base, koff));
      }
    } else if (batched) {
      if (rows && cols > static_cast<size_t>(std::numeric_limits<std::int64_t>::max()) / rows)
        throw std::overflow_error("CUDA batched tensor exceeds i64");
      const size_t plane = rows * cols;
      const auto span = batch_view && batch_view->source_span > 0
                            ? static_cast<size_t>(batch_view->source_span)
                            : (plane && dims.batch <= std::numeric_limits<size_t>::max() / plane
                                   ? dims.batch * plane
                                   : std::numeric_limits<size_t>::max());
      const bool b_i32 = span <= static_cast<size_t>(std::numeric_limits<int>::max());
      if (batch_view && !batch_view->dense_batch) {
        const auto b_arg = b_i32 ? coords[0] : cast("arith.extui", coords[0], "i32", "i64");
        const auto boff = emit_scalar_modes(batch_view->batch_modes(), b_arg, !b_i32);
        base = put(format("tt.addptr {}, {} : !tt.ptr<{}>, {}", base, boff, pelem, b_i32 ? "i32" : "i64"));
      } else if (b_i32) {
        auto boff = binary("arith.muli", coords[0], integer(plane), "i32");
        base = put(format("tt.addptr {}, {} : !tt.ptr<{}>, i32", base, boff, pelem));
      } else {
        auto b = cast("arith.extui", coords[0], "i32", "i64");
        auto boff = binary("arith.muli", b, put(format("arith.constant {} : i64", plane)), "i64");
        base = put(format("tt.addptr {}, {} : !tt.ptr<{}>, i64", base, boff, pelem));
      }
    }

    const bool use_i32 =
        rows <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        cols <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        (!rows || cols <= static_cast<size_t>(std::numeric_limits<int>::max()) / rows);
    auto ptr = splat(base, shape, "!tt.ptr<" + pelem + ">");
    if (use_i32) {
      // Keep 1D i32 arithmetic before broadcast so Triton AxisInfo preserves 16B contiguity/divisibility.
      auto row_off = cols == 1 ? r_idx : binary("arith.muli", r_idx, iconst(static_cast<std::int64_t>(cols), r1), type(r1, "i32"));
      auto offset = binary("arith.addi", expand({row_off, r1}, shape, "i32"),
                           expand({c_idx, c1}, shape, "i32"), type(shape, "i32"));
      auto result = put(format("tt.addptr {}, {} : {}, {}", ptr, offset, pty, type(shape, "i32")));
      return {result, mask};
    }
    auto wide_r = type(r1, "i64"), wide_c = type(c1, "i64"), wide = type(shape, "i64");
    auto stride = put(format("arith.constant dense<{}> : {}", cols, wide_r));
    auto row = binary("arith.muli", cast("arith.extui", r_idx, type(r1, "i32"), wide_r), stride, wide_r);
    auto col = cast("arith.extui", c_idx, type(c1, "i32"), wide_c);
    auto offset = binary("arith.addi", expand({row, r1}, shape, "i64"),
                         expand({col, c1}, shape, "i64"), wide);
    auto result = put(format("tt.addptr {}, {} : {}, {}", ptr, offset, pty, wide));
    return {result, mask};
  }

  Value load(const pce::Slice& slice) {
    const auto shape = slice.type.shape;
    if (!pce::is_simple_plane(slice.view)) {
      const auto& tensor = program.tensors[slice.tensor];
      const bool has_b = !program.grid.empty() && program.grid[0].dim == "B";
      ViewLoad req{
          slice.tensor,
          slice.view,
          shape,
          {extent(tensor.shape[0]), extent(tensor.shape[1])},
          has_b ? coords[0] : string{},
          slice.offsets[0] ? coords[*slice.offsets[0]] : string{},
          slice.offsets[1] ? coords[*slice.offsets[1]] : string{},
          coords.size() > program.grid.size() ? coords.back() : string{},
          slice.pad,
      };
      return lower_view_load(*this, req);
    }
    const auto* sv = std::get_if<pce::StridedView>(&slice.view);
    auto [ptr, mask] = address(slice.tensor, slice.offsets, shape,
                               sv && sv->has_batch(), false, sv);
    auto raw = mask.empty()
                   ? put(format("tt.load {} : {}", ptr, pointer_type(shape)))
                   : put(format("tt.load {}, {}, {} : {}", ptr, mask,
                                constant(slice.pad, shape, element), pointer_type(shape)));
    if (element == "f16") {
      auto ext = cast("arith.extf", raw, type(shape, element), type(shape));
      return {ext, shape, raw};
    }
    return {raw, shape};
  }

  string masked(Value x, float fill) {
    auto n = x.shape[1];
    if (std::has_single_bit(n)) return x.name;
    auto valid = binary("arith.cmpi slt,", lanes(x.shape, 1), splat(integer(n), x.shape), type(x.shape, "i32"));
    return select(valid, x.name, constant(fill, x.shape), x.shape);
  }

  string row_reduce(Value x, bool maximum) {
    auto v = masked(x, maximum ? -std::numeric_limits<float>::infinity() : 0.0f);
    const auto rows = std::bit_ceil(x.shape[0]);
    const auto vector = format("tensor<{}xf32>", rows);
    auto r = put(format(R"ir("tt.reduce"({}) <{{axis = 1 : i32}}> ({{)ir", v));
    code += "    ^bb0(%x: f32, %y: f32):\n";
    auto combined = binary(maximum ? "arith.maximumf" : "arith.addf", "%x", "%y", "f32");
    code += format("    tt.reduce.return {} : f32\n    }}) : ({}) -> {}\n", combined, type(x.shape), vector);
    return put(format("tt.expand_dims {} {{axis = 1 : i32}} : {} -> {}", r, vector, type({rows, 1})));
  }

  string dot(Value a, Value b, const string& acc, Shape shape) {
    string lhs, rhs;
    if (element == "f16") {
      lhs = (!a.raw_f16.empty() && std::has_single_bit(a.shape[1]))
                ? a.raw_f16
                : cast("arith.truncf", masked(a, 0), type(a.shape), type(a.shape, element));
      rhs = !b.raw_f16.empty()
                ? b.raw_f16
                : cast("arith.truncf", b.name, type(b.shape), type(b.shape, element));
    } else {
      lhs = masked(a, 0);
      rhs = b.name;
    }
    // NVIDIA TF32 MMA (m16n8k8 / Triton MMAv2) requires tile dimensions >= 16; smaller
    // non-tiled full-axis dims (e.g. tiny head_dim=4/8) must stay IEEE FP32.
    const bool tf32_ok = std::bit_ceil(a.shape[0]) >= 16 && std::bit_ceil(a.shape[1]) >= 16 &&
                         std::bit_ceil(b.shape[1]) >= 16;
    const char* prec = (element == "f32" && allow_tf32 && tf32_ok) ? "tf32" : "ieee";
    return put(format("tt.dot {}, {}, {}, inputPrecision = {} : {} * {} -> {}", lhs, rhs, acc,
                      prec, type(a.shape, element), type(b.shape, element), type(shape)));
  }

  string reshape(const string& input, const string& from, const string& to) {
    return put(format("tt.reshape {} : {} -> {}", input, from, to));
  }

  string halves(Value a, bool right) {
    const auto [m, n] = a.shape;
    if (!std::has_single_bit(n)) throw std::invalid_argument("CUDA half split needs a power-of-two width");
    auto parts = format("tensor<{}x2x{}xf32>", std::bit_ceil(m), n / 2);
    auto pairs = format("tensor<{}x{}x2xf32>", std::bit_ceil(m), n / 2);
    auto data = reshape(a.name, type(a.shape), parts);
    auto t = put(format("tt.trans {} {{order = array<i32: 0, 2, 1>}} : {} -> {}", data, parts, pairs));
    auto split = "%v" + std::to_string(counter++);
    code += format("    {}:2 = tt.split {} : {} -> {}\n", split, t, pairs, type({m, n / 2}));
    return split + (right ? "#1" : "#0");
  }

  string concat(Value a, Value b) {
    const auto [m, n] = a.shape;
    const auto parts = format("tensor<{}x2x{}xf32>", std::bit_ceil(m), n);
    const auto pairs = format("tensor<{}x{}x2xf32>", std::bit_ceil(m), n);
    auto data = put(format("tt.join {}, {} : {} -> {}", a.name, b.name, type(a.shape), pairs));
    auto t = put(format("tt.trans {} {{order = array<i32: 0, 2, 1>}} : {} -> {}", data, pairs, parts));
    return reshape(t, parts, type({m, 2 * n}));
  }

  Value instruction(const pce::Instruction& op, const std::vector<Value>& values) {
    using enum pce::Op;
    const auto shape = op.type.shape;
    const auto ty = type(shape);
    auto arg = [&](size_t i) { return values[op.args[i]]; };
    auto x = [&](size_t i) { return expand(arg(i), shape); };
    auto pair = [&](std::string_view name) { return binary(name, x(0), x(1), ty); };
    auto unary = [&](std::string_view name, const string& val) { return put(format("{} {} : {}", name, val, ty)); };
    auto val = [&](string name, string f16 = {}) { return Value{std::move(name), shape, std::move(f16)}; };
    switch (op.op) {
      case literal: return val(constant(op.literal, shape));
      case dim_extent:
        if (batch_items) {
          auto f = this->cast("arith.sitofp", dyn_dim_i32(op.dim), "i32", "f32");
          return val(splat(f, shape, "f32"));
        }
        return val(constant(static_cast<float>(extent(op.dim)), shape));
      case scalar_param: std::unreachable();
      case cast: {
        const auto src = arg(0);
        return val(x(0), src.shape == shape ? src.raw_f16 : string{});
      }
      case add: return val(pair("arith.addf"));
      case sub: return val(pair("arith.subf"));
      case mul: return val(pair("arith.mulf"));
      case div: return val(pair("arith.divf"));
      case exp: return val(unary("math.exp", x(0)));
      case log: return val(unary("math.log", x(0)));
      case sqrt: return val(unary("math.sqrt", x(0)));
      case rsqrt: return val(unary("math.rsqrt", x(0)));
      case silu: {
        auto e = unary("math.exp", unary("arith.negf", x(0)));
        return val(binary("arith.divf", x(0), binary("arith.addf", constant(1, shape), e, ty), ty));
      }
      case ge: return val(this->select(pair("arith.cmpf oge,"), constant(1, shape), constant(0, shape), shape));
      case lt: return val(this->select(pair("arith.cmpf olt,"), constant(1, shape), constant(0, shape), shape));
      case select: return val(this->select(binary("arith.cmpf one,", x(0), constant(0, shape), ty), x(1), x(2), shape));
      case row_sum: return val(row_reduce(arg(0), false));
      case row_max: return val(row_reduce(arg(0), true));
      case dot: return val(this->dot(arg(0), arg(1), op.args.size() == 3 ? x(2) : constant(0, shape), shape));
      case transpose: {
        const auto src = arg(0);
        auto f32_t = put(format("tt.trans {} {{order = array<i32: 1, 0>}} : {} -> {}",
                                src.name, type(src.shape), ty));
        string f16_t;
        if (element == "f16" && !src.raw_f16.empty()) {
          f16_t = put(format("tt.trans {} {{order = array<i32: 1, 0>}} : {} -> {}",
                             src.raw_f16, type(src.shape, element), type(shape, element)));
        }
        return val(std::move(f32_t), std::move(f16_t));
      }
      case left_half: return val(halves(arg(0), false));
      case right_half: return val(halves(arg(0), true));
      case concat: return val(this->concat(arg(0), arg(1)));
    }
    std::unreachable();
  }

  std::vector<Value> call(const pce::Call& op, const std::vector<Value>& scope) {
    const auto& fn = program.payloads[op.payload];
    std::vector<Value> values;
    for (auto id : op.args) values.push_back(scope[id]);
    for (const auto& inst : fn.ops) values.push_back(instruction(inst, values));
    std::vector<Value> out;
    out.reserve(fn.results.size());
    for (auto id : fn.results) out.push_back(values[id]);
    return out;
  }

  void block(const pce::Block& block, std::vector<Value>& scope) {
    for (const auto& binding : block.bindings) {
      if (auto* slice = std::get_if<pce::Slice>(&binding)) {
        scope.push_back(load(*slice));
      } else if (auto* coord = std::get_if<pce::Coord>(&binding)) {
        auto shape = coord->type.shape;
        auto range = lanes(shape, shape[0] == 1, coord->coord ? coords[*coord->coord] : string{});
        scope.push_back({cast("arith.sitofp", range, type(shape, "i32"), type(shape)), shape});
      } else {
        for (auto& v : call(std::get<pce::Call>(binding), scope)) scope.push_back(std::move(v));
      }
    }
  }

  std::vector<Value> reduction(const pce::Reduce& r, const std::vector<Value>& prologue) {
    auto lo = integer(0);
    auto end = batch_items ? dyn_dim_i32(r.axis.dim) : integer(extent(r.axis.dim));
    if (!batch_items && schedule.split_k > 1) {
      const size_t total_k = extent(r.axis.dim);
      const size_t total_steps = (total_k + r.axis.step - 1) / r.axis.step;
      const size_t steps_per_part = (total_steps + schedule.split_k - 1) / schedule.split_k;
      const size_t chunk = steps_per_part * r.axis.step;
      lo = binary("arith.muli", pid_k, integer(chunk), "i32");
      end = binary("arith.minsi", integer(total_k), binary("arith.addi", lo, integer(chunk), "i32"), "i32");
    } else {
      if (r.lower) {
        lo = r.lower->step_offset
                 ? binary("arith.addi", coords[r.lower->coord], integer(r.lower->step_offset), "i32")
                 : coords[r.lower->coord];
      }
      if (r.upper) {
        auto cap = binary("arith.addi", coords[r.upper->coord], integer(r.upper->step_offset), "i32");
        end = binary("arith.minsi", end, cap, "i32");
      }
    }
    auto step = integer(r.axis.step);
    const size_t n = r.inits.size();
    std::vector<string> init_names, state_types;
    init_names.reserve(n);
    state_types.reserve(n);
    for (const auto& init : r.inits) {
      init_names.push_back(constant(init.value, init.tile.shape));
      state_types.push_back(type(init.tile.shape));
    }
    const string base = "%v" + std::to_string(counter++);
    const string lhs = n == 1 ? base : format("{}:{}", base, n);
    string iter_args, ret_types;
    for (size_t i = 0; i < n; ++i) {
      if (i) {
        iter_args += ", ";
        ret_types += ", ";
      }
      iter_args += format("%s{} = {}", i, init_names[i]);
      ret_types += state_types[i];
    }
    code += format("    {} = scf.for %k = {} to {} step {} iter_args({}) -> ({}) : i32 {{\n",
                   lhs, lo, end, step, iter_args, ret_types);
    coords.push_back("%k");
    std::vector<Value> inner = prologue;
    for (size_t i = 0; i < n; ++i) inner.push_back({format("%s{}", i), r.inits[i].tile.shape});
    block(r.step, inner);
    coords.pop_back();
    string yield_vals;
    for (size_t i = 0; i < n; ++i) {
      if (i) yield_vals += ", ";
      yield_vals += inner[r.step.results[i]].name;
    }
    code += format("    scf.yield {} : {}\n    }}\n", yield_vals, ret_types);
    std::vector<Value> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i)
      out.push_back({n == 1 ? base : format("{}#{}", base, i), r.inits[i].tile.shape});
    return out;
  }
};

}  // namespace

Source lower(const ScheduledKernel& kernel, DType storage, bool allow_tf32) {
  if (storage != DType::f32 && storage != DType::f16) throw std::invalid_argument("unsupported CUDA storage");
  return Lowering(kernel, storage, allow_tf32).run();
}

Source lower_split_k_reduce(size_t split_k, size_t elems, DType storage) {
  if (storage != DType::f32 && storage != DType::f16) throw std::invalid_argument("unsupported CUDA storage");
  if (!elems) return {};
  const string elem = storage == DType::f16 ? "f16" : "f32";
  const size_t eb = storage == DType::f16 ? 2 : 4;
  const size_t block = std::clamp<size_t>(std::bit_ceil(elems), 32, 1024);
  const int warps = block >= 256 ? 4 : 1;
  const unsigned gx = static_cast<unsigned>((elems + block - 1) / block);
  const bool exact = (elems % block == 0);
  const bool use_i32 = elems <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                       split_k <= static_cast<size_t>(std::numeric_limits<int>::max()) / elems;

  TtirBuilder b(elem);
  const string v_i32 = format("tensor<{}xi32>", block);
  const string v_i64 = format("tensor<{}xi64>", block);
  const string v_f32 = format("tensor<{}xf32>", block);
  const string v_out = format("tensor<{}x{}>", block, elem);
  const string p_f32 = format("tensor<{}x!tt.ptr<f32>>", block);
  const string p_out = format("tensor<{}x!tt.ptr<{}>>", block, elem);

  b.code = format("module {{\n  tt.func public @compute(%arg0: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}, "
                  "%arg1: !tt.ptr<{}>{}) {{\n",
                  elem, elems * eb >= 16 ? " {tt.divisibility = 16 : i32}" : "");
  const auto pid = b.put("tt.get_program_id x : i32");
  const auto base = b.binary("arith.muli", pid, b.integer(block), "i32");
  const auto range = b.put(format("tt.make_range {{end = {} : i32, start = 0 : i32}} : {}", block, v_i32));
  const auto off = b.binary("arith.addi", range, b.put(format("tt.splat {} : i32 -> {}", base, v_i32)), v_i32);
  string mask;
  if (!exact) {
    mask = b.binary("arith.cmpi slt,", off, b.put(format("arith.constant dense<{}> : {}", elems, v_i32)), v_i32);
  }
  const auto zf = b.put(format("arith.constant dense<0.000000e+00> : {}", v_f32));
  const auto p0 = b.put(format("tt.splat %arg0 : !tt.ptr<f32> -> {}", p_f32));
  const auto lo = b.integer(0), hi = b.integer(split_k), st = b.integer(1);
  const string acc_out = "%v" + std::to_string(b.counter++);
  b.code += format("    {} = scf.for %p = {} to {} step {} iter_args(%acc = {}) -> ({}) : i32 {{\n",
                   acc_out, lo, hi, st, zf, v_f32);
  string ptr;
  if (use_i32) {
    const auto slice_s = b.binary("arith.muli", "%p", b.integer(elems), "i32");
    const auto slice_v = b.put(format("tt.splat {} : i32 -> {}", slice_s, v_i32));
    const auto poff = b.binary("arith.addi", slice_v, off, v_i32);
    ptr = b.put(format("tt.addptr {}, {} : {}, {}", p0, poff, p_f32, v_i32));
  } else {
    const auto p64 = b.cast("arith.extui", "%p", "i32", "i64");
    const auto slice_s = b.binary("arith.muli", p64, b.put(format("arith.constant {} : i64", elems)), "i64");
    const auto slice_v = b.put(format("tt.splat {} : i64 -> {}", slice_s, v_i64));
    const auto poff = b.binary("arith.addi", slice_v, b.cast("arith.extui", off, v_i32, v_i64), v_i64);
    ptr = b.put(format("tt.addptr {}, {} : {}, {}", p0, poff, p_f32, v_i64));
  }
  const auto loaded = exact ? b.put(format("tt.load {} : {}", ptr, p_f32))
                            : b.put(format("tt.load {}, {}, {} : {}", ptr, mask, zf, p_f32));
  const auto nxt = b.binary("arith.addf", "%acc", loaded, v_f32);
  b.code += format("    scf.yield {} : {}\n    }}\n", nxt, v_f32);
  const auto res = storage == DType::f16 ? b.cast("arith.truncf", acc_out, v_f32, v_out) : acc_out;
  const auto out_base = b.put(format("tt.splat %arg1 : !tt.ptr<{}> -> {}", elem, p_out));
  const auto out_ptr = b.put(format("tt.addptr {}, {} : {}, {}", out_base, off, p_out, v_i32));
  if (exact) b.code += format("    tt.store {}, {} : {}\n", out_ptr, res, p_out);
  else b.code += format("    tt.store {}, {}, {} : {}\n", out_ptr, res, mask, p_out);
  b.code += "    tt.return\n  }\n}\n";
  return {std::move(b.code), {gx, 1u, 1u}, warps, 1};
}

Source lower_batched(const BatchedKernelStep& batch, DType storage, bool allow_tf32) {
  if (storage != DType::f32 && storage != DType::f16) throw std::invalid_argument("unsupported CUDA storage");
  return Lowering(batch, storage, allow_tf32).run();
}

}  // namespace tilefusion::host::detail::cuda
