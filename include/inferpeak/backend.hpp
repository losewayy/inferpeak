#pragma once

#include "inferpeak/common.hpp"
#include <vector>

namespace inferpeak {

HostInfo probe_host_info();

#ifdef INFERPEAK_HAS_CUDA
std::vector<DeviceInfo> discover_cuda_devices();
void run_cuda_benchmarks(const RunOptions& opts, const NvmlSession& nvml, RunReport& report);
DeviceProfile probe_cuda_profile(const DeviceInfo& device, const HostInfo& host);
void probe_pcie_ceilings(const DeviceInfo& device, DeviceProfile& profile);
#endif

#ifdef INFERPEAK_HAS_VULKAN
std::vector<DeviceInfo> discover_vulkan_devices();
void run_vulkan_benchmarks(const RunOptions& opts, const NvmlSession& nvml, RunReport& report);
DeviceProfile probe_vulkan_profile(int device_index, const HostInfo& host);
#endif

std::vector<DeviceInfo> discover_cpu_devices(const HostInfo& host);
void run_cpu_benchmarks(const RunOptions& opts, const HostInfo& host, RunReport& report);
DeviceProfile probe_cpu_profile(const HostInfo& host);
void probe_cpu_ceilings(const HostInfo& host, DeviceProfile& profile);

} // namespace inferpeak
