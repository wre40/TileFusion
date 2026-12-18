module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;
import :optim;

namespace tilefusion::api {
namespace {

bool is_scalar_rate(const Spec& s) {
  return s.dtype == DType::f32 && s.shape.rank() <= 1 && s.shape.numel() == 1;
}

}  // namespace

CellPtr zero_leaf(Shape shape, Device device) {
  auto data = Value::from(shape, std::vector<float>(shape.numel()), device);
  Spec spec{shape, device, DType::f32, false};
  return std::make_shared<Cell>(spec, std::move(data));
}

Device validate_groups(const std::vector<ParamGroup>& groups) {
  if (groups.empty()) throw std::invalid_argument("optimizer requires parameter groups");
  std::set<Cell*> seen;
  std::optional<Device> device;
  for (const auto& [params, lr] : groups) {
    if (params.empty()) throw std::invalid_argument("empty parameter group");
    if (!is_scalar_rate(lr->spec))
      throw std::invalid_argument("expected scalar or [1] f32 learning rate");
    for (const auto& cell : params) {
      if (!cell->spec.grad || !is_leaf(*cell) || !seen.insert(cell.get()).second)
        throw std::invalid_argument("optimizer requires distinct trainable leaves");
      if (device && cell->spec.device != *device)
        throw std::invalid_argument("mixed parameter devices");
      device = cell->spec.device;
    }
  }
  return *device;
}

void RateHolder::replace(const CellPtr& rates) {
  auto values = Record::snapshot(*rates);
  packed = rates;
  for (std::size_t i = 0; i < groups.size(); ++i) {
    if (values.numel() == 1) {
      auto v = values.view(groups[i].lr->spec.shape);
      Spec spec{v.shape(), v.storage().device(), DType::f32, false};
      groups[i].lr = std::make_shared<Cell>(spec, std::move(v));
      continue;
    }
    auto slice = values.view(TensorShape::from({1}), i);
    Spec spec{slice.shape(), slice.storage().device(), DType::f32, false};
    groups[i].lr = std::make_shared<Cell>(spec, std::move(slice));
  }
}

void init_rates(RateHolder& holder) {
  if (holder.groups.size() == 1) {
    holder.packed = holder.groups.front().lr;
    return;
  }
  std::vector<host::Storage> rates;
  rates.reserve(holder.groups.size());
  for (const auto& g : holder.groups) rates.push_back(Record::snapshot(*g.lr).storage());
  auto storage = host::HostRuntime::instance().pack_async(rates, holder.device);
  const auto vec_shape = TensorShape::from({static_cast<Extent>(holder.groups.size())});
  auto vec = Value(vec_shape, std::move(storage));
  Spec spec{vec_shape, holder.device, DType::f32, false};
  holder.replace(std::make_shared<Cell>(spec, std::move(vec)));
}

std::vector<ValueId> bind_group_rates(Record& record, std::shared_ptr<RateHolder> holder,
                                      const CellPtr& new_lr) {
  const auto count = holder->groups.size();
  std::vector<ValueId> rates;
  rates.reserve(count);
  if (new_lr) {
    const bool scalar = is_scalar_rate(new_lr->spec);
    const bool per_group = new_lr->spec.dtype == DType::f32 && new_lr->spec.shape.rank() == 1 &&
                           new_lr->spec.shape[0] == static_cast<Extent>(count);
    if (!scalar && !per_group)
      throw std::invalid_argument("lr must be scalar, [1], or [number of groups]");
    const auto input = record.bind(new_lr);
    if (scalar) {
      rates.assign(count, input);
    } else {
      // Select each group on device without scalar readback (exact elementwise mul + sum).
      const auto mask_shape = TensorShape::from({static_cast<Extent>(count)});
      std::vector<float> mask(count);
      for (auto& x : mask) {
        x = 1;
        rates.push_back(record.tape.sum(
            record.tape.mul(input, record.tape.constant(mask_shape, mask))));
        x = 0;
      }
    }
    if (record.trace) {
      auto it = std::ranges::find(record.args, input);
      if (it == record.args.end())
        throw std::invalid_argument("pass the new rate as a train step argument");
      const auto index = std::size_t(it - record.args.begin());
      record.effects.push_back([holder = std::move(holder), index](std::span<const CellPtr> args) {
        holder->replace(args[index]);
      });
    }
    return rates;
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (!record.trace) {
      rates.push_back(record.bind(holder->groups[i].lr));
    } else {
      rates.push_back(record.tape.input(std::format("capture{}", record.implicit.size()),
                                        holder->groups[i].lr->spec.shape));
      record.implicit.push_back([holder, i] { return holder->groups[i].lr; });
    }
  }
  return rates;
}

void UpdateSink::record_update(const CellPtr& cell, ValueId next) {
  if (record_.trace) {
    record_.captures[record_.slots.at(cell.get())].updated = true;
  } else {
    pending_.emplace_back(cell, record_.tape.read(next));
  }
}

void UpdateSink::publish_eager() {
  for (auto& [cell, next] : pending_) {
    cell->source = std::move(next);
    ++cell->version;
  }
}

}  // namespace tilefusion::api
