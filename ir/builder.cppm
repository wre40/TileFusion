export module tileir.ir.builder;

import std;
export import tileir.ir.kernel;

export namespace tileir {

struct ForHandle {
  OpId op_id = kInvalidOp;
  SmallVec<ValId, 4> iter_args;
  SmallVec<ValId, 4> outputs;
};

class IRBuilder {
 public:
  explicit IRBuilder(KernelIR& ir) : ir_(ir), cur_region_(ir.root_region) {}

  uint32_t add_param(const std::string& name, Shape shape, DType dt, bool is_write,
                     DType storage_dt = DType::F32, bool explicit_storage = false);
  int32_t add_scalar(const std::string& name);

  void begin_map(Shape grid, Scope scope = Scope::Logical);
  void begin_map(ShapeSpec grid, Scope scope = Scope::Logical);
  void end_map();

  ForHandle begin_for(int32_t lb, int32_t ub, int32_t step = 1,
                      SmallVec<ValId, 4> init_args = {});
  ForHandle begin_for(int32_t lb, ValId ub_val, int32_t step = 1,
                      SmallVec<ValId, 4> init_args = {});
  void emit_yield(SmallVec<ValId, 4> vals);
  void end_for();

  uint32_t emit_alloc(const std::string& name, Shape shape, DType dt = DType::F32);
  void emit_barrier(Scope scope = Scope::Block);

  ValId emit_index(int32_t dim_idx, int32_t scale = 1);

  ValId emit_load(uint32_t param_idx, Strides strides = {1});
  ValId emit_load_at(uint32_t param_idx, ValId offset_val,
                     ValId mask_val = kInvalidVal, ValId pad_val = kInvalidVal);
  ValId emit_load_tile(uint32_t param_idx, ValId offset_val,
                       Shape tile_shape, Strides strides,
                       ValId mask_val = kInvalidVal, ValId pad_val = kInvalidVal);
  ValId emit_load_tile_2d(uint32_t param_idx, ValId offset_val,
                          Shape tile_shape, Strides strides,
                          ValId coord_r, ValId coord_c,
                          ValId bound_r, ValId bound_c,
                          ValId pad_val = kInvalidVal,
                          ValId mask_val = kInvalidVal);
  ValId emit_load_tile_coords(uint32_t param_idx, ValId coord_r, ValId coord_c,
                              Shape tile_shape, Strides strides,
                              int32_t static_bound_r = -1, int32_t static_bound_c = -1,
                              ValId base_offset = kInvalidVal,
                              ValId pad_val = kInvalidVal,
                              ValId mask_val = kInvalidVal);

  void emit_store(uint32_t param_idx, ValId val, Strides strides = {1});
  void emit_store_at(uint32_t param_idx, ValId offset_val, ValId val,
                     ValId mask_val = kInvalidVal);
  void emit_store_tile(uint32_t param_idx, ValId offset_val, ValId val,
                       Shape tile_shape, Strides strides,
                       ValId mask_val = kInvalidVal);
  void emit_store_tile_2d(uint32_t param_idx, ValId offset_val, ValId val,
                          Shape tile_shape, Strides strides,
                          ValId coord_r, ValId coord_c,
                          ValId bound_r, ValId bound_c,
                          ValId mask_val = kInvalidVal);
  void emit_store_tile_coords(uint32_t param_idx, ValId coord_r, ValId coord_c, ValId val,
                              Shape tile_shape, Strides strides,
                              int32_t static_bound_r = -1, int32_t static_bound_c = -1,
                              ValId base_offset = kInvalidVal,
                              ValId mask_val = kInvalidVal);

  void emit_atomic_rmw(AtomicOp op, uint32_t param_idx, ValId offset_val, ValId val,
                       ValId mask_val = kInvalidVal);
  void emit_atomic_add(uint32_t param_idx, ValId offset_val, ValId val,
                       ValId mask_val = kInvalidVal) {
    emit_atomic_rmw(AtomicOp::Add, param_idx, offset_val, val, mask_val);
  }

  ValId emit_const_f32(float v);
  ValId emit_const_f32_tile(float v, Shape tile_shape);
  ValId emit_scalar_f32(int32_t scalar_idx);
  ValId emit_const_index(int32_t v);
  ValId emit_const_i32(int32_t v);
  ValId emit_const_i32_tile(int32_t v, Shape tile_shape);
  ValId emit_iota_tile_2d(Shape tile_shape, int32_t step_r, int32_t step_c, int32_t base = 0);
  ValId emit_scalar_i32(int32_t scalar_idx);

  ValId emit_elem(ElemOp op, ValId a, ValId b = kInvalidVal, ValId c = kInvalidVal);
  ValId emit_int_elem(IntOp op, ValId a, ValId b = kInvalidVal, ValId c = kInvalidVal);
  ValId emit_cast(CastOp op, ValId a, DType dst_dtype = DType::F32);

  ValId emit_tile_reduce(ReduceOp op, ValId a, int32_t axis = -1);
  ValId emit_tile_dot(ValId a, ValId b, ValId acc = kInvalidVal,
                      bool trans_a = false, bool trans_b = false);

  KernelIR& ir() noexcept { return ir_; }
  RegionId current_region() const noexcept { return cur_region_; }
  void set_insertion_region(RegionId rid) noexcept { cur_region_ = rid; }
  int32_t current_loop_depth() const;

 private:
  TileType infer_elem_type(ValId a, ValId b, ValId c, DType dt) const;

  KernelIR& ir_;
  RegionId cur_region_ = 0;
  std::vector<RegionId> region_stack_;
};

}  // namespace tileir
