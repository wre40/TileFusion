#include <tilefusion/common/hardware_profile.hpp>
#include <tilefusion/common/types.hpp>

#include <type_traits>

using namespace tilefusion;

static_assert(dtype_byte_width(DType::f16) == 2);
static_assert(Device::cpu() != Device::cuda());

using common::HardwareProfile;
using common::HardwareTarget;

static_assert(std::is_trivially_copyable_v<HardwareProfile>);

constexpr HardwareProfile cpu{
    .target = HardwareTarget::cpu,
    .num_units = 8,
    .peak_dot_flops_s = 2e12,
    .mem_bw_bytes_s = 80e9,
    .launch_overhead_s = 2e-6,
    .sustained_compute_eff = 0.5,
    .sustained_mem_eff = 0.75,
};
static_assert(!cpu.level1 && cpu.effective_limits().launch_overhead_s == 2e-6);
static_assert(cpu.effective_limits().dot_flops_s == 1e12);
static_assert(cpu.effective_limits().mem_bw_bytes_s == 60e9);

constexpr HardwareProfile gpu{
    .target = HardwareTarget::cuda,
    .num_units = 24,
    .peak_dot_flops_s = 29.1e12,
    .peak_vec_flops_s = 7.275e12,
    .dot_flops = {0.11e12, 14.55e12, 29.1e12, 58.2e12},
    .fp64_vec_ratio = 1.0 / 64.0,
    .mem_bw_bytes_s = 256e9,
    .launch_overhead_s = 5e-6,
    .level1 = HardwareProfile::EffectiveLimits{4e-6, 21e12, 200e9, {0.0, 10.5e12, 21e12, 0.0}},
};
static_assert(gpu.effective_limits().launch_overhead_s == 4e-6);
static_assert(gpu.effective_limits().dot_flops_s == 21e12);
static_assert(gpu.effective_limits().mem_bw_bytes_s == 200e9);
static_assert(gpu.effective_dot_flops(DType::f16) == 21e12);
static_assert(gpu.effective_dot_flops(DType::f32) == 10.5e12);
static_assert(gpu.effective_dot_flops(DType::f8e4m3fn) == 42e12);
static_assert(gpu.effective_vec_flops(DType::f64) < gpu.effective_vec_flops(DType::f32));

constexpr HardwareProfile npu{.target = HardwareTarget::npu, .num_units = 24, .cube_align = 16};
static_assert(npu.cube_align == 16 && !npu.level1);

int main() {
  return dtype_name(DType::f32) == "f32" ? 0 : 1;
}
