module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api:optim;
import std;
import tilefusion.frontend;
import :state;

namespace tilefusion::api {

struct ParamGroup {
  std::vector<CellPtr> params;
  CellPtr lr;
};

struct SgdState {};

struct AdamWClockState {
  CellPtr step;
  CellPtr c1;
  CellPtr c2;
};

struct AdamWMomentState {
  CellPtr m;
  CellPtr v;
};

struct AdamWState {
  AdamWOptions options;
  AdamWClockState clock;
  std::vector<AdamWMomentState> moments;
};

using OptimizerAlgorithm = std::variant<SgdState, AdamWState>;

struct RateHolder {
  std::vector<ParamGroup> groups;
  CellPtr packed;
  Device device;

  void replace(const CellPtr& rates);
};

// Collects graph writebacks (trace) or staged new leaf storage (eager).
// Eager writes publish atomically only after every update succeeds.
class UpdateSink {
 public:
  explicit UpdateSink(Record& record) : record_(record) {}
  void record_update(const CellPtr& cell, ValueId next);
  void publish_eager();

 private:
  Record& record_;
  std::vector<std::pair<CellPtr, Value>> pending_;
};

CellPtr zero_leaf(Shape shape, Device device);
Device validate_groups(const std::vector<ParamGroup>& groups);
void init_rates(RateHolder& holder);
std::vector<ValueId> bind_group_rates(Record& record, std::shared_ptr<RateHolder> holder,
                                      const CellPtr& new_lr);

void emit_sgd_updates(Record& record, std::span<const ParamGroup> groups,
                      std::span<const ValueId> rates, UpdateSink& sink);

AdamWState init_adamw_state(AdamWOptions options, std::span<const ParamGroup> groups, Device device);
void emit_adamw_updates(Record& record, AdamWState& state, std::span<const ParamGroup> groups,
                        std::span<const ValueId> rates, UpdateSink& sink);

}  // namespace tilefusion::api
