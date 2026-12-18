#include "ttir_builder.hpp"

namespace tilefusion::host::detail::cuda {
namespace {

using std::format;
using std::size_t;
using std::string;

size_t ceil_div(size_t a, size_t b) { return a / b + (a % b != 0); }

string addptr_2d(TtirBuilder& b, const string& arg, std::string_view elem, pce::Shape s,
                 const string& row, const string& col, size_t stride) {
  const auto ints = ttir_type(s, "i32"), wide = ttir_type(s, "i64");
  const auto st = b.put(format("arith.constant dense<{}> : {}", stride, wide));
  const auto off = b.binary("arith.addi",
                            b.binary("arith.muli", b.cast("arith.extui", row, ints, wide), st, wide),
                            b.cast("arith.extui", col, ints, wide), wide);
  const auto ptr = b.splat(arg, s, format("!tt.ptr<{}>", elem));
  return b.put(format("tt.addptr {}, {} : {}, {}", ptr, off, ttir_type(s, format("!tt.ptr<{}>", elem)), wide));
}

Source emit_argmax_rows(size_t m, size_t k) {
  const size_t bk = std::bit_ceil(k);
  const size_t bm = bk >= 1024 ? 1 : bk >= 256 ? 4 : 16;
  const pce::Shape tile{bm, bk};
  TtirBuilder b("f32");
  b.code = "module {\n  tt.func public @compute(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i32>) {\n";
  const auto pid = b.put("tt.get_program_id x : i32");
  const auto rbase = b.binary("arith.muli", pid, b.integer(bm), "i32");
  const auto r = b.lanes(tile, 0, rbase);
  const auto c = b.lanes(tile, 1);
  const auto ints = ttir_type(tile, "i32"), mty = ttir_type(tile, "i1");
  const auto in_r = b.binary("arith.cmpi slt,", r, b.iconst(m, tile), ints);
  const auto in_c = b.binary("arith.cmpi slt,", c, b.iconst(k, tile), ints);
  const auto valid = b.binary("arith.andi", in_r, in_c, mty);
  const auto ptr = addptr_2d(b, "%arg0", "f32", tile, r, c, k);
  const auto x = b.put(format("tt.load {}, {}, {} : {}", ptr, valid,
                              b.constant(-std::numeric_limits<float>::infinity(), tile),
                              ttir_type(tile, "!tt.ptr<f32>")));
  const auto vec_f = format("tensor<{}xf32>", bm);
  const auto rmax = b.put(format(R"ir("tt.reduce"({}) <{{axis = 1 : i32}}> ({{)ir", x));
  b.code += "    ^bb0(%x: f32, %y: f32):\n";
  const auto mcomb = b.binary("arith.maximumf", "%x", "%y", "f32");
  b.code += format("    tt.reduce.return {} : f32\n    }}) : ({}) -> {}\n", mcomb, ttir_type(tile), vec_f);
  const auto mexp = b.put(format("tt.expand_dims {} {{axis = 1 : i32}} : {} -> {}",
                                 rmax, vec_f, ttir_type({bm, 1})));
  const auto mbcast = b.expand({mexp, {bm, 1}}, tile);
  const auto is_max = b.binary("arith.andi", valid,
                               b.binary("arith.cmpf oeq,", x, mbcast, ttir_type(tile)), mty);
  const auto cand = b.select(is_max, c, b.iconst(std::numeric_limits<int>::max(), tile), tile, "i32");
  const auto vec_i = format("tensor<{}xi32>", bm);
  const auto argmin = b.put(format(R"ir("tt.reduce"({}) <{{axis = 1 : i32}}> ({{)ir", cand));
  b.code += "    ^bb0(%x: i32, %y: i32):\n";
  const auto icomb = b.binary("arith.minsi", "%x", "%y", "i32");
  b.code += format("    tt.reduce.return {} : i32\n    }}) : ({}) -> {}\n", icomb, ints, vec_i);
  const auto out = b.put(format("tt.expand_dims {} {{axis = 1 : i32}} : {} -> {}",
                                argmin, vec_i, ttir_type({bm, 1}, "i32")));
  const pce::Shape oshape{bm, 1};
  const auto orow = b.lanes(oshape, 0, rbase);
  const auto omask = b.binary("arith.cmpi slt,", orow, b.iconst(m, oshape), ttir_type(oshape, "i32"));
  const auto optr = addptr_2d(b, "%arg1", "i32", oshape, orow, b.iconst(0, oshape), 1);
  b.code += format("    tt.store {}, {}, {} : {}\n    tt.return\n  }}\n}}\n",
                   optr, out, omask, ttir_type(oshape, "!tt.ptr<i32>"));
  return {std::move(b.code), {static_cast<unsigned>(ceil_div(m, bm)), 1u, 1u}, 4, 1};
}

Source emit_row_indexed(bool scatter, size_t vocab, size_t rows, size_t dim) {
  const size_t bm = std::min<size_t>(std::bit_ceil(rows), 16);
  const size_t bn = std::min<size_t>(std::bit_ceil(dim), 64);
  const pce::Shape tile{bm, bn}, ishape{bm, 1};
  TtirBuilder b("f32");
  b.code = "module {\n  tt.func public @compute(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<f32>) {\n";
  const auto rbase = b.binary("arith.muli", b.put("tt.get_program_id x : i32"), b.integer(bm), "i32");
  const auto cbase = b.binary("arith.muli", b.put("tt.get_program_id y : i32"), b.integer(bn), "i32");
  const auto irow = b.lanes(ishape, 0, rbase);
  const auto imask = b.binary("arith.cmpi slt,", irow, b.iconst(rows, ishape), ttir_type(ishape, "i32"));
  const auto iptr = addptr_2d(b, "%arg1", "i32", ishape, irow, b.iconst(0, ishape), 1);
  const auto idx1 = b.put(format("tt.load {}, {}, {} : {}", iptr, imask, b.iconst(0, ishape),
                                 ttir_type(ishape, "!tt.ptr<i32>")));
  const auto idx = b.expand({idx1, ishape}, tile, "i32");
  const auto r = b.lanes(tile, 0, rbase);
  const auto c = b.lanes(tile, 1, cbase);
  const auto ints = ttir_type(tile, "i32"), mty = ttir_type(tile, "i1");
  const auto in_rc = b.binary("arith.andi",
                              b.binary("arith.cmpi slt,", r, b.iconst(rows, tile), ints),
                              b.binary("arith.cmpi slt,", c, b.iconst(dim, tile), ints), mty);
  const auto in_v = b.binary("arith.andi",
                             b.binary("arith.cmpi sge,", idx, b.iconst(0, tile), ints),
                             b.binary("arith.cmpi slt,", idx, b.iconst(vocab, tile), ints), mty);
  const auto valid = b.binary("arith.andi", in_rc, in_v, mty);
  const auto safe_idx = b.select(valid, idx, b.iconst(0, tile), tile, "i32");
  const auto safe_c = b.select(in_rc, c, b.iconst(0, tile), tile, "i32");
  if (!scatter) {
    const auto src_ptr = addptr_2d(b, "%arg0", "f32", tile, safe_idx, safe_c, dim);
    const auto val = b.put(format("tt.load {}, {}, {} : {}", src_ptr, valid, b.constant(0.f, tile),
                                  ttir_type(tile, "!tt.ptr<f32>")));
    const auto dst_ptr = addptr_2d(b, "%arg2", "f32", tile, r, c, dim);
    b.code += format("    tt.store {}, {}, {} : {}\n", dst_ptr, val, in_rc, ttir_type(tile, "!tt.ptr<f32>"));
  } else {
    const auto src_ptr = addptr_2d(b, "%arg0", "f32", tile, r, c, dim);
    const auto val = b.put(format("tt.load {}, {}, {} : {}", src_ptr, in_rc, b.constant(0.f, tile),
                                  ttir_type(tile, "!tt.ptr<f32>")));
    const auto dst_ptr = addptr_2d(b, "%arg2", "f32", tile, safe_idx, safe_c, dim);
    (void)b.put(format("tt.atomic_rmw fadd, relaxed, gpu, {}, {}, {} : ({}, {}, {}) -> {}",
                       dst_ptr, val, valid, ttir_type(tile, "!tt.ptr<f32>"), ttir_type(tile),
                       mty, ttir_type(tile)));
  }
  b.code += "    tt.return\n  }\n}\n";
  return {std::move(b.code),
          {static_cast<unsigned>(ceil_div(rows, bm)), static_cast<unsigned>(ceil_div(dim, bn)), 1u}, 4, 1};
}

Source emit_gather_cols(size_t rows, size_t cols) {
  const size_t bm = std::min<size_t>(std::bit_ceil(rows), 64);
  const pce::Shape tile{bm, 1};
  TtirBuilder b("f32");
  b.code = "module {\n  tt.func public @compute(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<f32>) {\n";
  const auto rbase = b.binary("arith.muli", b.put("tt.get_program_id x : i32"), b.integer(bm), "i32");
  const auto r = b.lanes(tile, 0, rbase);
  const auto ints = ttir_type(tile, "i32"), mty = ttir_type(tile, "i1");
  const auto in_r = b.binary("arith.cmpi slt,", r, b.iconst(rows, tile), ints);
  const auto iptr = addptr_2d(b, "%arg1", "i32", tile, r, b.iconst(0, tile), 1);
  const auto idx = b.put(format("tt.load {}, {}, {} : {}", iptr, in_r, b.iconst(0, tile),
                                ttir_type(tile, "!tt.ptr<i32>")));
  const auto in_c = b.binary("arith.andi",
                             b.binary("arith.cmpi sge,", idx, b.iconst(0, tile), ints),
                             b.binary("arith.cmpi slt,", idx, b.iconst(cols, tile), ints), mty);
  const auto valid = b.binary("arith.andi", in_r, in_c, mty);
  const auto safe_r = b.select(valid, r, b.iconst(0, tile), tile, "i32");
  const auto safe_c = b.select(valid, idx, b.iconst(0, tile), tile, "i32");
  const auto src_ptr = addptr_2d(b, "%arg0", "f32", tile, safe_r, safe_c, cols);
  const auto val = b.put(format("tt.load {}, {}, {} : {}", src_ptr, valid, b.constant(0.f, tile),
                                ttir_type(tile, "!tt.ptr<f32>")));
  const auto dst_ptr = addptr_2d(b, "%arg2", "f32", tile, r, b.iconst(0, tile), 1);
  b.code += format("    tt.store {}, {}, {} : {}\n    tt.return\n  }}\n}}\n",
                   dst_ptr, val, in_r, ttir_type(tile, "!tt.ptr<f32>"));
  return {std::move(b.code), {static_cast<unsigned>(ceil_div(rows, bm)), 1u, 1u}, 2, 1};
}

Source emit_scatter_cols(size_t rows, size_t cols) {
  const size_t bm = std::min<size_t>(std::bit_ceil(rows), 16);
  const size_t bn = std::min<size_t>(std::bit_ceil(cols), 64);
  const pce::Shape tile{bm, bn}, ishape{bm, 1};
  TtirBuilder b("f32");
  b.code = "module {\n  tt.func public @compute(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<f32>) {\n";
  const auto rbase = b.binary("arith.muli", b.put("tt.get_program_id x : i32"), b.integer(bm), "i32");
  const auto cbase = b.binary("arith.muli", b.put("tt.get_program_id y : i32"), b.integer(bn), "i32");
  const auto irow = b.lanes(ishape, 0, rbase);
  const auto imask = b.binary("arith.cmpi slt,", irow, b.iconst(rows, ishape), ttir_type(ishape, "i32"));
  const auto sptr = addptr_2d(b, "%arg0", "f32", ishape, irow, b.iconst(0, ishape), 1);
  const auto sval = b.put(format("tt.load {}, {}, {} : {}", sptr, imask, b.constant(0.f, ishape),
                                 ttir_type(ishape, "!tt.ptr<f32>")));
  const auto iptr = addptr_2d(b, "%arg1", "i32", ishape, irow, b.iconst(0, ishape), 1);
  const auto ival = b.put(format("tt.load {}, {}, {} : {}", iptr, imask, b.iconst(-1, ishape),
                                 ttir_type(ishape, "!tt.ptr<i32>")));
  const auto r = b.lanes(tile, 0, rbase);
  const auto c = b.lanes(tile, 1, cbase);
  const auto ints = ttir_type(tile, "i32"), mty = ttir_type(tile, "i1");
  const auto in_rc = b.binary("arith.andi",
                              b.binary("arith.cmpi slt,", r, b.iconst(rows, tile), ints),
                              b.binary("arith.cmpi slt,", c, b.iconst(cols, tile), ints), mty);
  const auto match = b.binary("arith.cmpi eq,", c, b.expand({ival, ishape}, tile, "i32"), ints);
  const auto out = b.select(match, b.expand({sval, ishape}, tile), b.constant(0.f, tile), tile);
  const auto dst_ptr = addptr_2d(b, "%arg2", "f32", tile, r, c, cols);
  b.code += format("    tt.store {}, {}, {} : {}\n    tt.return\n  }}\n}}\n",
                   dst_ptr, out, in_rc, ttir_type(tile, "!tt.ptr<f32>"));
  return {std::move(b.code),
          {static_cast<unsigned>(ceil_div(rows, bm)), static_cast<unsigned>(ceil_div(cols, bn)), 1u}, 4, 1};
}

}  // namespace

Source lower_external(const ExternalOp& op) {
  if (op.op != Op::argmax_rows && op.dtype != DType::f32)
    throw std::invalid_argument("CUDA external op requires f32 storage");
  switch (op.op) {
    case Op::argmax_rows:
      return emit_argmax_rows(op.input_shapes.at(0).first, op.input_shapes.at(0).second);
    case Op::gather_rows:
      return emit_row_indexed(false, op.input_shapes.at(0).first,
                              op.input_shapes.at(1).first * op.input_shapes.at(1).second,
                              op.input_shapes.at(0).second);
    case Op::scatter_add_rows:
      return emit_row_indexed(true, op.output_shape.first, op.input_shapes.at(0).first,
                              op.input_shapes.at(0).second);
    case Op::gather_cols:
      return emit_gather_cols(op.input_shapes.at(0).first, op.input_shapes.at(0).second);
    case Op::scatter_cols:
      return emit_scatter_cols(op.output_shape.first, op.output_shape.second);
    default:
      throw std::invalid_argument("CUDA: unsupported external op");
  }
}

}  // namespace tilefusion::host::detail::cuda
