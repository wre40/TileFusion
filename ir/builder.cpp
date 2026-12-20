module tileir.ir.builder;

import std;

namespace tileir {

uint32_t IRBuilder::add_param(const std::string& name, Shape shape, DType dt,
                              bool is_write, DType storage_dt,
                              bool explicit_storage) {
  uint32_t idx = static_cast<uint32_t>(ir_.params.size());
  DType st = explicit_storage ? storage_dt : dt;
  ir_.params.push_back(BufferParam{name, shape, dt, st, is_write, MemSpace::Global, 0});
  return idx;
}

int32_t IRBuilder::add_scalar(const std::string& name) {
  int32_t idx = static_cast<int32_t>(ir_.scalar_names.size());
  ir_.scalar_names.push_back(name);
  return idx;
}

void IRBuilder::begin_map(Shape grid, Scope scope) {
  begin_map(shape_to_spec(grid), scope);
}

void IRBuilder::begin_map(ShapeSpec grid, Scope scope) {
  RegionId body = ir_.create_region(cur_region_);
  ir_.append_op(cur_region_, MapOp{scope, grid, body});
  region_stack_.push_back(cur_region_);
  cur_region_ = body;
}

void IRBuilder::end_map() {
  if (!region_stack_.empty()) {
    cur_region_ = region_stack_.back();
    region_stack_.pop_back();
  }
}

ForHandle IRBuilder::begin_for(int32_t lb, int32_t ub, int32_t step,
                               SmallVec<ValId, 4> init_args) {
  RegionId body = ir_.create_region(cur_region_);
  ForOp fop;
  fop.lb = lb;
  fop.ub = ub;
  fop.step = step;
  fop.init_args = init_args;
  fop.body = body;
  OpId oid = ir_.append_op(cur_region_, fop);

  ForHandle h{oid, {}, {}};
  for (ValId init_v : init_args) {
    TileType ty = ir_.values[init_v].type;
    ValId iv = ir_.create_value(ty, oid, body);
    ValId ov = ir_.create_value(ty, oid, cur_region_);
    ir_.ops[oid].as<ForOp>().iter_args.push_back(iv);
    ir_.ops[oid].as<ForOp>().outputs.push_back(ov);
    h.iter_args.push_back(iv);
    h.outputs.push_back(ov);
  }
  region_stack_.push_back(cur_region_);
  cur_region_ = body;
  return h;
}

ForHandle IRBuilder::begin_for(int32_t lb, ValId ub_val, int32_t step,
                               SmallVec<ValId, 4> init_args) {
  ForHandle h = begin_for(lb, lb + 1, step, init_args);
  ir_.ops[h.op_id].as<ForOp>().ub_val = ub_val;
  return h;
}

void IRBuilder::emit_yield(SmallVec<ValId, 4> vals) {
  ir_.append_op(cur_region_, YieldOp{vals});
}

void IRBuilder::end_for() {
  if (!region_stack_.empty()) {
    cur_region_ = region_stack_.back();
    region_stack_.pop_back();
  }
}

uint32_t IRBuilder::emit_alloc(const std::string& name, Shape shape, DType dt) {
  uint32_t idx = static_cast<uint32_t>(ir_.params.size());
  uint64_t bytes = align_up(shape_numel(shape) * dtype_bytes(dt), 64);
  uint64_t off = ir_.local_bytes;
  ir_.local_bytes += bytes;
  ir_.params.push_back(BufferParam{name, shape, dt, dt, true, MemSpace::Local, off});
  ir_.append_op(cur_region_, AllocOp{idx});
  return idx;
}

void IRBuilder::emit_barrier(Scope scope) {
  ir_.append_op(cur_region_, BarrierOp{scope});
}

ValId IRBuilder::emit_index(int32_t dim_idx, int32_t scale) {
  OpId oid = ir_.append_op(cur_region_, IndexOp{dim_idx, kInvalidVal, scale});
  ValId v = ir_.create_value(TileType{{1}, DType::Index, DType::Index}, oid, cur_region_);
  ir_.ops[oid].as<IndexOp>().output = v;
  return v;
}

ValId IRBuilder::emit_load(uint32_t param_idx, Strides strides) {
  LoadOp lop;
  lop.param_idx = param_idx;
  lop.strides = strides;
  OpId oid = ir_.append_op(cur_region_, lop);
  DType dt = (param_idx < ir_.params.size()) ? ir_.params[param_idx].dtype : DType::F32;
  ValId v = ir_.create_value(TileType{{1}, dt, dt}, oid, cur_region_);
  ir_.ops[oid].as<LoadOp>().output = v;
  return v;
}

ValId IRBuilder::emit_load_at(uint32_t param_idx, ValId offset_val,
                              ValId mask_val, ValId pad_val) {
  LoadOp lop;
  lop.param_idx = param_idx;
  lop.offset_val = offset_val;
  lop.mask_val = mask_val;
  lop.pad_val = pad_val;
  OpId oid = ir_.append_op(cur_region_, lop);
  DType dt = (param_idx < ir_.params.size()) ? ir_.params[param_idx].dtype : DType::F32;
  ValId v = ir_.create_value(TileType{{1}, dt, dt}, oid, cur_region_);
  ir_.ops[oid].as<LoadOp>().output = v;
  return v;
}

ValId IRBuilder::emit_load_tile(uint32_t param_idx, ValId offset_val,
                                Shape tile_shape, Strides strides,
                                ValId mask_val, ValId pad_val) {
  LoadOp lop;
  lop.param_idx = param_idx;
  lop.tile_shape = tile_shape;
  lop.strides = strides;
  lop.offset_val = offset_val;
  lop.mask_val = mask_val;
  lop.pad_val = pad_val;
  OpId oid = ir_.append_op(cur_region_, lop);
  DType dt = (param_idx < ir_.params.size()) ? ir_.params[param_idx].dtype : DType::F32;
  ValId v = ir_.create_value(TileType{tile_shape, dt, dt}, oid, cur_region_);
  ir_.ops[oid].as<LoadOp>().output = v;
  return v;
}

ValId IRBuilder::emit_load_tile_2d(uint32_t param_idx, ValId offset_val,
                                   Shape tile_shape, Strides strides,
                                   ValId coord_r, ValId coord_c,
                                   ValId bound_r, ValId bound_c,
                                   ValId pad_val, ValId mask_val) {
  LoadOp lop;
  lop.param_idx = param_idx;
  lop.tile_shape = tile_shape;
  lop.strides = strides;
  lop.offset_val = offset_val;
  lop.coord_r = coord_r;
  lop.coord_c = coord_c;
  lop.bound_r = bound_r;
  lop.bound_c = bound_c;
  lop.pad_val = pad_val;
  lop.mask_val = mask_val;
  OpId oid = ir_.append_op(cur_region_, lop);
  DType dt = (param_idx < ir_.params.size()) ? ir_.params[param_idx].dtype : DType::F32;
  ValId v = ir_.create_value(TileType{tile_shape, dt, dt}, oid, cur_region_);
  ir_.ops[oid].as<LoadOp>().output = v;
  return v;
}

ValId IRBuilder::emit_load_tile_coords(uint32_t param_idx, ValId coord_r, ValId coord_c,
                                       Shape tile_shape, Strides strides,
                                       int32_t static_bound_r, int32_t static_bound_c,
                                       ValId base_offset, ValId pad_val, ValId mask_val) {
  LoadOp lop;
  lop.param_idx = param_idx;
  lop.tile_shape = tile_shape;
  lop.strides = strides;
  lop.offset_val = base_offset;
  lop.coord_r = coord_r;
  lop.coord_c = coord_c;
  lop.coord_addr = true;
  lop.static_bound_r = static_bound_r;
  lop.static_bound_c = static_bound_c;
  lop.pad_val = pad_val;
  lop.mask_val = mask_val;
  OpId oid = ir_.append_op(cur_region_, lop);
  DType dt = (param_idx < ir_.params.size()) ? ir_.params[param_idx].dtype : DType::F32;
  ValId v = ir_.create_value(TileType{tile_shape, dt, dt}, oid, cur_region_);
  ir_.ops[oid].as<LoadOp>().output = v;
  return v;
}

void IRBuilder::emit_store(uint32_t param_idx, ValId val, Strides strides) {
  StoreOp sop;
  sop.param_idx = param_idx;
  sop.value = val;
  sop.strides = strides;
  ir_.append_op(cur_region_, sop);
}

void IRBuilder::emit_store_at(uint32_t param_idx, ValId offset_val, ValId val,
                              ValId mask_val) {
  StoreOp sop;
  sop.param_idx = param_idx;
  sop.value = val;
  sop.offset_val = offset_val;
  sop.mask_val = mask_val;
  ir_.append_op(cur_region_, sop);
}

void IRBuilder::emit_store_tile(uint32_t param_idx, ValId offset_val, ValId val,
                                Shape tile_shape, Strides strides,
                                ValId mask_val) {
  StoreOp sop;
  sop.param_idx = param_idx;
  sop.value = val;
  sop.tile_shape = tile_shape;
  sop.strides = strides;
  sop.offset_val = offset_val;
  sop.mask_val = mask_val;
  ir_.append_op(cur_region_, sop);
}

void IRBuilder::emit_store_tile_2d(uint32_t param_idx, ValId offset_val, ValId val,
                                   Shape tile_shape, Strides strides,
                                   ValId coord_r, ValId coord_c,
                                   ValId bound_r, ValId bound_c,
                                   ValId mask_val) {
  StoreOp sop;
  sop.param_idx = param_idx;
  sop.value = val;
  sop.tile_shape = tile_shape;
  sop.strides = strides;
  sop.offset_val = offset_val;
  sop.coord_r = coord_r;
  sop.coord_c = coord_c;
  sop.bound_r = bound_r;
  sop.bound_c = bound_c;
  sop.mask_val = mask_val;
  ir_.append_op(cur_region_, sop);
}

void IRBuilder::emit_store_tile_coords(uint32_t param_idx, ValId coord_r, ValId coord_c, ValId val,
                                       Shape tile_shape, Strides strides,
                                       int32_t static_bound_r, int32_t static_bound_c,
                                       ValId base_offset, ValId mask_val) {
  StoreOp sop;
  sop.param_idx = param_idx;
  sop.value = val;
  sop.tile_shape = tile_shape;
  sop.strides = strides;
  sop.offset_val = base_offset;
  sop.coord_r = coord_r;
  sop.coord_c = coord_c;
  sop.coord_addr = true;
  sop.static_bound_r = static_bound_r;
  sop.static_bound_c = static_bound_c;
  sop.mask_val = mask_val;
  ir_.append_op(cur_region_, sop);
}

void IRBuilder::emit_atomic_rmw(AtomicOp op, uint32_t param_idx, ValId offset_val, ValId val,
                                ValId mask_val) {
  ir_.append_op(cur_region_, AtomicRmwOp{op, param_idx, offset_val, val, mask_val});
}

ValId IRBuilder::emit_const_f32(float v) {
  OpId oid = ir_.append_op(cur_region_, ConstF32Op{v, -1, {}, kInvalidVal});
  ValId id = ir_.create_value(TileType{{1}, DType::F32, DType::F32}, oid, cur_region_);
  ir_.ops[oid].as<ConstF32Op>().output = id;
  return id;
}

ValId IRBuilder::emit_const_f32_tile(float v, Shape tile_shape) {
  OpId oid = ir_.append_op(cur_region_, ConstF32Op{v, -1, tile_shape, kInvalidVal});
  ValId id = ir_.create_value(TileType{tile_shape, DType::F32, DType::F32}, oid, cur_region_);
  ir_.ops[oid].as<ConstF32Op>().output = id;
  return id;
}

ValId IRBuilder::emit_scalar_f32(int32_t scalar_idx) {
  OpId oid = ir_.append_op(cur_region_, ConstF32Op{0.0f, scalar_idx, {}, kInvalidVal});
  ValId id = ir_.create_value(TileType{{1}, DType::F32, DType::F32}, oid, cur_region_);
  ir_.ops[oid].as<ConstF32Op>().output = id;
  return id;
}

ValId IRBuilder::emit_const_index(int32_t v) {
  OpId oid = ir_.append_op(cur_region_, ConstI32Op{v, -1, {}, kInvalidVal});
  ValId id = ir_.create_value(TileType{{1}, DType::Index, DType::Index}, oid, cur_region_);
  ir_.ops[oid].as<ConstI32Op>().output = id;
  return id;
}

ValId IRBuilder::emit_const_i32(int32_t v) {
  OpId oid = ir_.append_op(cur_region_, ConstI32Op{v, -1, {}, kInvalidVal});
  ValId id = ir_.create_value(TileType{{1}, DType::I32, DType::I32}, oid, cur_region_);
  ir_.ops[oid].as<ConstI32Op>().output = id;
  return id;
}

ValId IRBuilder::emit_const_i32_tile(int32_t v, Shape tile_shape) {
  OpId oid = ir_.append_op(cur_region_, ConstI32Op{v, -1, tile_shape, kInvalidVal});
  ValId id = ir_.create_value(TileType{tile_shape, DType::I32, DType::I32}, oid, cur_region_);
  ir_.ops[oid].as<ConstI32Op>().output = id;
  return id;
}

ValId IRBuilder::emit_iota_tile_2d(Shape tile_shape, int32_t step_r, int32_t step_c, int32_t base) {
  OpId oid = ir_.append_op(cur_region_, ConstI32Op{base, -1, tile_shape, kInvalidVal, step_r, step_c});
  ValId id = ir_.create_value(TileType{tile_shape, DType::I32, DType::I32}, oid, cur_region_);
  ir_.ops[oid].as<ConstI32Op>().output = id;
  return id;
}

ValId IRBuilder::emit_scalar_i32(int32_t scalar_idx) {
  OpId oid = ir_.append_op(cur_region_, ConstI32Op{0, scalar_idx, {}, kInvalidVal});
  ValId id = ir_.create_value(TileType{{1}, DType::I32, DType::I32}, oid, cur_region_);
  ir_.ops[oid].as<ConstI32Op>().output = id;
  return id;
}

TileType IRBuilder::infer_elem_type(ValId a, ValId b, ValId c, DType dt) const {
  int32_t out_m = 1, out_n = 1;
  bool any_2d = false;
  auto merge = [&](ValId v) {
    if (v == kInvalidVal || v >= ir_.values.size()) return;
    const Shape& s = ir_.values[v].type.shape;
    if (s.size() == 2) {
      any_2d = true;
      out_m = std::max(out_m, s[0]);
      out_n = std::max(out_n, s[1]);
    }
  };
  merge(a); merge(b); merge(c);
  Shape sh = any_2d ? Shape{out_m, out_n} : Shape{1};
  return TileType{sh, dt, dt};
}

ValId IRBuilder::emit_elem(ElemOp op, ValId a, ValId b, ValId c) {
  ElemOpNode node;
  node.op = op;
  node.inputs.push_back(a);
  if (b != kInvalidVal) node.inputs.push_back(b);
  if (c != kInvalidVal) node.inputs.push_back(c);
  OpId oid = ir_.append_op(cur_region_, node);
  TileType ty = infer_elem_type(a, b, c, DType::F32);
  ValId id = ir_.create_value(ty, oid, cur_region_);
  ir_.ops[oid].as<ElemOpNode>().output = id;
  return id;
}

ValId IRBuilder::emit_int_elem(IntOp op, ValId a, ValId b, ValId c) {
  IntElemOpNode node;
  node.op = op;
  node.inputs.push_back(a);
  if (b != kInvalidVal) node.inputs.push_back(b);
  if (c != kInvalidVal) node.inputs.push_back(c);
  OpId oid = ir_.append_op(cur_region_, node);
  const bool is_cmp = (op == IntOp::CmpLt || op == IntOp::CmpLe || op == IntOp::CmpGt ||
                       op == IntOp::CmpGe || op == IntOp::CmpEq);
  const bool has_index =
      (a != kInvalidVal && ir_.values[a].type.dtype == DType::Index) ||
      (b != kInvalidVal && ir_.values[b].type.dtype == DType::Index) ||
      (c != kInvalidVal && ir_.values[c].type.dtype == DType::Index);
  TileType ty = infer_elem_type(a, b, c, (!is_cmp && has_index) ? DType::Index : DType::I32);
  ValId id = ir_.create_value(ty, oid, cur_region_);
  ir_.ops[oid].as<IntElemOpNode>().output = id;
  return id;
}

ValId IRBuilder::emit_cast(CastOp op, ValId a, DType dst_dtype) {
  OpId oid = ir_.append_op(cur_region_, CastOpNode{op, a, kInvalidVal});
  DType dst = dst_dtype;
  if (op == CastOp::FpToSi || op == CastOp::FpToSiRound) dst = DType::I32;
  else if (op == CastOp::SiToFp) dst = DType::F32;
  Shape sh = (a < ir_.values.size()) ? ir_.values[a].type.shape : Shape{1};
  ValId id = ir_.create_value(TileType{sh, dst, dst}, oid, cur_region_);
  ir_.ops[oid].as<CastOpNode>().output = id;
  return id;
}

ValId IRBuilder::emit_tile_reduce(ReduceOp op, ValId a, int32_t axis) {
  OpId oid = ir_.append_op(cur_region_, ReduceOpNode{op, a, axis, kInvalidVal});
  Shape in_sh = (a < ir_.values.size()) ? ir_.values[a].type.shape : Shape{1};
  Shape out_sh{1};
  if (in_sh.size() == 2) {
    if (axis == 0) out_sh = Shape{1, in_sh[1]};
    else if (axis == 1) out_sh = Shape{in_sh[0], 1};
    else out_sh = Shape{1};
  }
  ValId id = ir_.create_value(TileType{out_sh, DType::F32, DType::F32}, oid, cur_region_);
  ir_.ops[oid].as<ReduceOpNode>().output = id;
  return id;
}

ValId IRBuilder::emit_tile_dot(ValId a, ValId b, ValId acc,
                               bool trans_a, bool trans_b) {
  OpId oid = ir_.append_op(cur_region_, DotOpNode{a, b, acc, trans_a, trans_b, kInvalidVal});
  int32_t M = 1, N = 1;
  if (a < ir_.values.size() && ir_.values[a].type.shape.size() == 2) {
    M = trans_a ? ir_.values[a].type.shape[1] : ir_.values[a].type.shape[0];
  }
  if (b < ir_.values.size() && ir_.values[b].type.shape.size() == 2) {
    N = trans_b ? ir_.values[b].type.shape[0] : ir_.values[b].type.shape[1];
  }
  ValId id = ir_.create_value(TileType{{M, N}, DType::F32, DType::F32}, oid, cur_region_);
  ir_.ops[oid].as<DotOpNode>().output = id;
  return id;
}

int32_t IRBuilder::current_loop_depth() const {
  int32_t depth = 0;
  RegionId r = cur_region_;
  while (r != kInvalidRegion && r != ir_.root_region) {
    RegionId parent = ir_.regions[r].parent;
    for (OpId oid : ir_.regions[parent].ops) {
      const Op& op = ir_.ops[oid];
      if (op.is<MapOp>() && op.as<MapOp>().body == r) {
        depth += static_cast<int32_t>(op.as<MapOp>().grid.size());
        break;
      }
      if (op.is<ForOp>() && op.as<ForOp>().body == r) {
        depth += 1;
        break;
      }
    }
    r = parent;
  }
  return depth;
}

}  // namespace tileir
