import std;
import tileir;

using namespace tileir;

static void check(bool cond, std::string_view msg) {
  if (!cond) {
    std::println( "FAIL: {}", msg);
    std::exit(1);
  }
}

static void test_verify_zero_dim_rejection() {
  // 1. Empty BufferParam shape
  {
    KernelIR ir;
    IRBuilder b(ir);
    b.add_param("bad", Shape{}, DType::F32, true);
    auto r = verify_ir(ir);
    check(!r.has_value() && r.error().code == ErrorCode::VerifyFailed, "reject empty param shape");
  }
  // 2. Non-positive Map dim
  {
    KernelIR ir;
    IRBuilder b(ir);
    b.begin_map(Shape{0});
    b.end_map();
    auto r = verify_ir(ir);
    check(!r.has_value(), "reject 0-dim map");
  }
  // 3. Empty constant For range
  {
    KernelIR ir;
    IRBuilder b(ir);
    b.begin_map(Shape{4});
    b.begin_for(4, 4, 1);
    b.end_for();
    b.end_map();
    auto r = verify_ir(ir);
    check(!r.has_value(), "reject empty For range");
  }
  // 4. Write to read-only param
  {
    KernelIR ir;
    IRBuilder b(ir);
    uint32_t p = b.add_param("ro", Shape{4}, DType::F32, false);
    b.begin_map(Shape{4});
    b.emit_store(p, b.emit_const_f32(1.0f));
    b.end_map();
    auto r = verify_ir(ir);
    check(!r.has_value(), "reject write to read-only param");
  }
  std::println("[PASS] verify_ir structured std::expected diagnostics (4/4)");
}

static void test_text_ir_round_trip() {
  // Build a non-trivial pure-SSA tiled GEMM kernel, dump -> parse -> dump -> verify identical
  KernelIR orig;
  orig.name = "tiled_gemm_13x19x35";
  IRBuilder b(orig);
  uint32_t pa = b.add_param("A", Shape{13, 19}, DType::F32, false);
  uint32_t pb = b.add_param("B", Shape{19, 35}, DType::F32, false);
  uint32_t pc = b.add_param("C", Shape{13, 35}, DType::F32, true);
  ops::emit_dot_kernel(b, pa, pb, pc, 13, 35, 19, false, false, false);

  check(verify_ir(orig).has_value(), "orig verify");
  std::string text1 = dump_ir(orig);

  auto parsed = parse_ir(text1);
  check(parsed.has_value(), parsed ? "" : ("parse_ir failed: " + parsed.error().str()));
  check(verify_ir(*parsed).has_value(), "parsed verify");

  std::string text2 = dump_ir(*parsed);
  check(text1 == text2, "round-trip dump_ir -> parse_ir -> dump_ir must be identical");
  std::println("[PASS] Text IR round-trip (dump -> parse -> dump bit-exact, {} bytes)", text1.size());
}

static void test_def_use_and_rewriter() {
  KernelIR ir;
  ir.name = "rw_test";
  IRBuilder b(ir);
  uint32_t px = b.add_param("X", Shape{8}, DType::F32, false);
  uint32_t py = b.add_param("Y", Shape{8}, DType::F32, true);
  b.begin_map(Shape{8});
  ValId x = b.emit_load(px);
  ValId c1 = b.emit_const_f32(2.0f);
  ValId c2 = b.emit_const_f32(3.0f);
  ValId y = b.emit_elem(ElemOp::Mul, x, c1);
  b.emit_store(py, y);
  b.end_map();

  auto du = DefUseInfo::build(ir);
  check(du.use_count(c1) == 1, "c1 has 1 use");
  check(du.use_count(c2) == 0, "c2 has 0 uses");

  IRRewriter rw(ir);
  rw.replace_all_uses_with(c1, c2);
  rw.erase_op(ir.values[c1].def_op);
  size_t removed = rw.sweep_erased();
  check(removed == 1, "swept 1 op");
  check(verify_ir(ir).has_value(), "ir valid after rewrite");
  auto du2 = DefUseInfo::build(ir);
  check(du2.use_count(c2) == 1, "c2 now has 1 use");
  std::println("[PASS] DefUseInfo + IRRewriter replace_all_uses_with & sweep");
}


static void test_affine_stride_analysis() {
  // 1. Embedding gather: tok = load_at(idx, i) -> Uniform; off = tok * D + j -> Linear(1)
  KernelIR ir;
  ir.name = "stride_emb";
  IRBuilder b(ir);
  uint32_t ptbl = b.add_param("tbl", Shape{64, 32}, DType::F32, false);
  uint32_t pidx = b.add_param("idx", Shape{8}, DType::I32, false);
  uint32_t po = b.add_param("out", Shape{8, 32}, DType::F32, true);
  b.begin_map(Shape{8, 32});
  ValId i = b.emit_index(0);
  ValId j = b.emit_index(1);
  ValId tok = b.emit_load_at(pidx, i);
  ValId off = b.emit_int_elem(IntOp::Add, b.emit_int_elem(IntOp::Mul, tok, b.emit_const_i32(32)), j);
  ValId off_plus = b.emit_int_elem(IntOp::Add, off, b.emit_const_i32(16));
  ValId stride2 = b.emit_int_elem(IntOp::Mul, b.emit_const_i32(2), j);
  ValId val = b.emit_load_at(ptbl, off);
  b.emit_store(po, val, Strides{32, 1});
  b.end_map();

  const RegionId body = ir.ops[ir.regions[ir.root_region].ops[0]].as<MapOp>().body;
  const auto st = analyze_region_strides(ir, body, 1);
  check(st[i].is_uniform(), "outer index i is uniform");
  check(st[j].is_unit(), "inner index j is Linear(1)");
  check(st[tok].is_uniform(), "broadcast load_at(idx, i) is uniform");
  check(st[off].is_unit(), "tok * D + j is Linear(1)");
  check(st[off_plus].is_unit(), "off + 16 is Linear(1)");
  check(st[stride2] == AffineStride::linear(2), "2 * j is Linear(2)");
  check(!st[val].is_affine, "loaded data from Linear(1) address is Varying");

  // 2. Non-affine 1D gather: tgt = load_at(t, i) -> Varying; i * V + tgt -> Varying
  KernelIR ir2;
  ir2.name = "stride_gather";
  IRBuilder b2(ir2);
  uint32_t pt = b2.add_param("t", Shape{8}, DType::I32, false);
  uint32_t pp = b2.add_param("p", Shape{8, 16}, DType::F32, false);
  uint32_t po2 = b2.add_param("o", Shape{8}, DType::F32, true);
  b2.begin_map(Shape{8});
  ValId i2 = b2.emit_index(0);
  ValId tgt = b2.emit_load_at(pt, i2);
  ValId off2 = b2.emit_int_elem(IntOp::Add, b2.emit_int_elem(IntOp::Mul, i2, b2.emit_const_i32(16)), tgt);
  b2.emit_store(po2, b2.emit_load_at(pp, off2));
  b2.end_map();
  const RegionId body2 = ir2.ops[ir2.regions[ir2.root_region].ops[0]].as<MapOp>().body;
  const auto st2 = analyze_region_strides(ir2, body2, 0);
  check(st2[i2].is_unit(), "1D index is Linear(1)");
  check(!st2[tgt].is_affine, "load_at(t, Linear(1)) is Varying");
  check(!st2[off2].is_affine, "i*V + Varying is Varying");
  std::println("[PASS] General AffineStride analysis (Uniform / Linear(1) / Linear(2) / Varying)");
}

int main() {
  test_verify_zero_dim_rejection();
  test_text_ir_round_trip();
  test_def_use_and_rewriter();
  test_affine_stride_analysis();
  return 0;
}
