#pragma once

#include <tilefusion/host/runtime.hpp>

#include <array>
#include <optional>
#include <span>
#include <vector>

import tilefusion.plan;

namespace tilefusion::host {

struct RunStats {
  std::size_t captures = 0;
  std::array<std::size_t, 2> replays{};
  double capture_ms = 0, instantiate_ms = 0;  // Total host time for all slots.
  std::size_t device_bytes = 0;  // Arena, private fixed inputs and input slots.
  std::size_t free_before = 0, free_after = 0;  // Device-wide, around slot creation.
  std::size_t frames = 0;  // Allocated result/ready-event leases, independent of slot count.
};

// Device timestamps in milliseconds relative to the first measured upload.
struct StepTiming {
  double copy_begin, copy_end, replay_begin, replay_end, snapshot_end;
};

// Each executable owns a serialized execution queue and one shared arena.
// Fixed inputs are indexed by graph input order and do not occupy either slot.
struct FixedInput {
  std::size_t index;
  Storage storage;
  // Consume this graph output as the next parameter value instead of returning
  // it from run(). An unbound fixed input is a constant. Both are copied once.
  std::optional<std::size_t> writeback = std::nullopt;
};

class Executable {
 public:
  Executable(Device device, const CompiledPlan& plan,
             ExecutionMode mode = ExecutionMode::direct_launch,
             std::span<const FixedInput> fixed = {});
  [[nodiscard]] std::vector<Storage> run(std::span<const Storage> inputs);
  // Independent snapshot ordered between the preceding and following runs.
  [[nodiscard]] Storage parameter(std::size_t input_index) const;
  [[nodiscard]] RunStats stats() const;
  // Preallocate independent result leases when callers retain a known history.
  void reserve_results(std::size_t count);

  // Captured graphs only. All timing events are reserved up front. Only
  // reading the timeline waits for the device; stats() never waits.
  void start_timing(std::size_t steps);
  [[nodiscard]] std::vector<StepTiming> timeline() const;

 private:
  struct State;
  std::shared_ptr<State> state_;
};

}  // namespace tilefusion::host
