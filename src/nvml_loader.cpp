#include "inferpeak/common.hpp"

#include <cctype>
#ifdef _WIN32
#include <windows.h>
#endif

namespace inferpeak {
namespace {

using nvmlReturn_t = int;
using nvmlDevice_t = void*;

struct NvmlApi {
    nvmlReturn_t (*init_v2)() = nullptr;
    nvmlReturn_t (*shutdown)() = nullptr;
    nvmlReturn_t (*device_get_handle_by_pci_bus_id_v2)(const char*, nvmlDevice_t*) = nullptr;
    nvmlReturn_t (*device_get_name)(nvmlDevice_t, char*, unsigned int) = nullptr;
    nvmlReturn_t (*system_get_driver_version)(char*, unsigned int) = nullptr;
    nvmlReturn_t (*device_get_temperature)(nvmlDevice_t, int, unsigned int*) = nullptr;
    nvmlReturn_t (*device_get_clock_info)(nvmlDevice_t, int, unsigned int*) = nullptr;
    nvmlReturn_t (*device_get_power_usage)(nvmlDevice_t, unsigned int*) = nullptr;
};

NvmlApi g_nvml;

} // namespace

NvmlSession::NvmlSession(const std::string& pci_bus_id) : pci_bus_id_(pci_bus_id) {
#ifdef _WIN32
    if (pci_bus_id.empty()) return;
    HMODULE mod = LoadLibraryA("nvml.dll");
    if (!mod) {
        mod = LoadLibraryA("C:\\Windows\\System32\\nvml.dll");
    }
    if (!mod) return;

    g_nvml.init_v2 = reinterpret_cast<decltype(g_nvml.init_v2)>(GetProcAddress(mod, "nvmlInit_v2"));
    g_nvml.shutdown = reinterpret_cast<decltype(g_nvml.shutdown)>(GetProcAddress(mod, "nvmlShutdown"));
    g_nvml.device_get_handle_by_pci_bus_id_v2 = reinterpret_cast<decltype(g_nvml.device_get_handle_by_pci_bus_id_v2)>(
        GetProcAddress(mod, "nvmlDeviceGetHandleByPciBusId_v2"));
    g_nvml.device_get_name = reinterpret_cast<decltype(g_nvml.device_get_name)>(
        GetProcAddress(mod, "nvmlDeviceGetName"));
    g_nvml.system_get_driver_version = reinterpret_cast<decltype(g_nvml.system_get_driver_version)>(
        GetProcAddress(mod, "nvmlSystemGetDriverVersion"));
    g_nvml.device_get_temperature = reinterpret_cast<decltype(g_nvml.device_get_temperature)>(
        GetProcAddress(mod, "nvmlDeviceGetTemperature"));
    g_nvml.device_get_clock_info = reinterpret_cast<decltype(g_nvml.device_get_clock_info)>(
        GetProcAddress(mod, "nvmlDeviceGetClockInfo"));
    g_nvml.device_get_power_usage = reinterpret_cast<decltype(g_nvml.device_get_power_usage)>(
        GetProcAddress(mod, "nvmlDeviceGetPowerUsage"));

    if (!g_nvml.init_v2 || !g_nvml.device_get_handle_by_pci_bus_id_v2) {
        FreeLibrary(mod);
        return;
    }

    if (g_nvml.init_v2() != 0) {
        FreeLibrary(mod);
        return;
    }

    nvmlDevice_t dev = nullptr;
    if (g_nvml.device_get_handle_by_pci_bus_id_v2(pci_bus_id.c_str(), &dev) != 0 || !dev) {
        if (g_nvml.shutdown) g_nvml.shutdown();
        FreeLibrary(mod);
        return;
    }

    lib_ = mod;
    dev_ = dev;
    available_ = true;

    char buf[128] = {};
    if (g_nvml.device_get_name && g_nvml.device_get_name(dev, buf, sizeof(buf)) == 0) {
        gpu_name_ = buf;
    }
    char drv[128] = {};
    if (g_nvml.system_get_driver_version && g_nvml.system_get_driver_version(drv, sizeof(drv)) == 0) {
        driver_version_ = drv;
    }
#endif
}

bool NvmlSession::matches_pci_bus_id(std::string_view pci_bus_id) const {
    if (!available_ || pci_bus_id.empty()) return false;
    auto trim_pci_domain = [](std::string_view id) {
        while (id.size() > 1 && id[0] == '0' && id[1] != ':') id.remove_prefix(1);
        return id;
    };
    const auto selected = trim_pci_domain(pci_bus_id_);
    const auto candidate = trim_pci_domain(pci_bus_id);
    return std::equal(selected.begin(), selected.end(), candidate.begin(), candidate.end(),
                      [](unsigned char a, unsigned char b) { return std::tolower(a) == std::tolower(b); });
}

NvmlSession::~NvmlSession() {
#ifdef _WIN32
    if (available_ && lib_) {
        if (g_nvml.shutdown) g_nvml.shutdown();
        FreeLibrary(static_cast<HMODULE>(lib_));
    }
#endif
}

ClockTempSample NvmlSession::sample(double timestamp_ms) const {
    ClockTempSample s;
    s.timestamp_ms = timestamp_ms;
#ifdef _WIN32
    if (!available_ || !dev_) return s;
    unsigned int val = 0;
    // NVML_TEMPERATURE_GPU = 0
    if (g_nvml.device_get_temperature && g_nvml.device_get_temperature(dev_, 0, &val) == 0) {
        s.temp_c = static_cast<double>(val);
    }
    // NVML_CLOCK_SM = 1, NVML_CLOCK_MEM = 2
    if (g_nvml.device_get_clock_info && g_nvml.device_get_clock_info(dev_, 1, &val) == 0) {
        s.sm_clock_mhz = static_cast<double>(val);
    }
    if (g_nvml.device_get_clock_info && g_nvml.device_get_clock_info(dev_, 2, &val) == 0) {
        s.mem_clock_mhz = static_cast<double>(val);
    }
    if (g_nvml.device_get_power_usage && g_nvml.device_get_power_usage(dev_, &val) == 0) {
        s.power_w = static_cast<double>(val) / 1000.0;
    }
#endif
    return s;
}

} // namespace inferpeak
