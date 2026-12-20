export module tileir.ir.kernel;

import std;
export import tileir.ir.op;

export namespace tileir {

struct BufferParam {
  std::string name;
  Shape shape;
  DType dtype = DType::F32;
  DType storage_dtype = DType::F32;
  bool is_write = false;
  MemSpace space = MemSpace::Global;
  uint64_t local_offset = 0;
};

struct Value {
  ValId id = kInvalidVal;
  TileType type;
  OpId def_op = kInvalidOp;
  RegionId parent_region = kInvalidRegion;
};

struct Region {
  RegionId id = 0;
  RegionId parent = kInvalidRegion;
  std::vector<OpId> ops;
};

struct KernelIR {
  std::string name;
  std::vector<BufferParam> params;
  std::vector<std::string> scalar_names;
  std::vector<Value> values;
  std::vector<Op> ops;
  std::vector<Region> regions;
  RegionId root_region = 0;
  uint64_t local_bytes = 0;
  bool passes_applied = false;
  std::optional<ScheduleConfig> schedule;

  KernelIR() { regions.push_back(Region{0, kInvalidRegion, {}}); }

  ValId create_value(TileType ty, OpId def_op, RegionId parent_reg) {
    ValId id = static_cast<ValId>(values.size());
    values.push_back(Value{id, ty, def_op, parent_reg});
    return id;
  }

  RegionId create_region(RegionId parent) {
    RegionId rid = static_cast<RegionId>(regions.size());
    regions.push_back(Region{rid, parent, {}});
    return rid;
  }

  OpId append_op(RegionId reg, OpPayload payload) {
    OpId oid = static_cast<OpId>(ops.size());
    ops.push_back(Op{oid, reg, false, std::move(payload)});
    regions[reg].ops.push_back(oid);
    return oid;
  }
};

}  // namespace tileir
