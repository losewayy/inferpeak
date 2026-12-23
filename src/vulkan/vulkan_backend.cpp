#include "inferpeak/backend.hpp"
#include "inferpeak/report.hpp"
#include "inferpeak/stats.hpp"
#include "calibration.hpp"
#include "embedded_shaders.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace inferpeak {
namespace {

using Clock = std::chrono::steady_clock;
constexpr uint64_t kMiB = 1024 * 1024;
constexpr uint32_t kCoopWorkgroupSize = 128;

struct CoopTile {
    uint32_t m = 0, n = 0, k = 0;
};

std::string vendor_name_from_id(uint32_t id) {
    switch (id) {
        case 0x10DE: return "NVIDIA";
        case 0x1002: return "AMD";
        case 0x8086: return "Intel";
        case 0x5143: return "Qualcomm";
        case 0x13B5: return "ARM";
        default: return "Unknown";
    }
}

std::string fmt_vk_version(uint32_t v) {
    return std::to_string(VK_API_VERSION_MAJOR(v)) + "." +
           std::to_string(VK_API_VERSION_MINOR(v)) + "." +
           std::to_string(VK_API_VERSION_PATCH(v));
}

std::string format_bytes_label(uint64_t b) {
    if (b >= 1024ULL * 1024ULL) return std::to_string(b / (1024ULL * 1024ULL)) + "MB";
    return std::to_string(b / 1024ULL) + "KB";
}

uint16_t fp32_to_fp16_u16(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    int exp = static_cast<int>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x & 0x7FFFFFu);
    if (exp <= 0) return sign;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
}

struct VkPhysicalCapability {
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    DeviceInfo info;
    uint32_t compute_queue_family = UINT32_MAX;
    uint32_t timestamp_valid_bits = 0;
    float timestamp_period_ns = 1.0f;
    uint64_t max_storage_buffer_range = 128ULL * 1024 * 1024;
    uint64_t device_local_bytes = 0;
    bool has_coop_matrix_ext = false;
    CoopTile coop_fp16;
    CoopTile coop_int8;
    bool has_16bit_storage = false;
    bool has_8bit_storage = false;
    bool has_shader_float16 = false;
    bool has_shader_int8 = false;
    bool has_subgroup_arith = false;
    bool use_int_dot = false;
    bool int_dot_needs_extension = false;
    bool has_vulkan_memory_model = false;
    bool has_vulkan_memory_model_dev_scope = false;
};

VkInstance create_vk_instance(uint32_t& api_version) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "inferpeak";
    app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.pEngineName = "inferpeak";
    app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ci, nullptr, &inst) != VK_SUCCESS) {
        // Retry with Vulkan 1.1 if loader/ICD dislikes 1.3
        app.apiVersion = VK_API_VERSION_1_1;
        if (vkCreateInstance(&ci, nullptr, &inst) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }
    }
    api_version = app.apiVersion;
    return inst;
}

std::vector<VkPhysicalCapability> enumerate_vk_caps(VkInstance inst, uint32_t api_version) {
    std::vector<VkPhysicalCapability> out;
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(inst, &count, nullptr) != VK_SUCCESS || count == 0) {
        return out;
    }
    std::vector<VkPhysicalDevice> phys_devs(count);
    vkEnumeratePhysicalDevices(inst, &count, phys_devs.data());

    auto pfn_coop_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));

    for (uint32_t idx = 0; idx < count; ++idx) {
        VkPhysicalDevice pd = phys_devs[idx];
        VkPhysicalCapability cap;
        cap.phys = pd;

        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceIDProperties id_props{};
        id_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        sg_props.pNext = &id_props;

        VkPhysicalDeviceDriverProperties drv_props{};
        drv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        drv_props.pNext = &sg_props;

        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &drv_props;
        vkGetPhysicalDeviceProperties2(pd, &props2);
        cap.info.device_uuid = format_device_uuid(id_props.deviceUUID);

        const auto& p = props2.properties;
        cap.timestamp_period_ns = p.limits.timestampPeriod;
        cap.max_storage_buffer_range = p.limits.maxStorageBufferRange;

        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, exts.data());
        auto has_ext = [&](const char* name) {
            for (const auto& e : exts) {
                if (std::strcmp(e.extensionName, name) == 0) return true;
            }
            return false;
        };

        if (has_ext(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)) {
            VkPhysicalDevicePCIBusInfoPropertiesEXT pci{};
            pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 pci_props{};
            pci_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            pci_props.pNext = &pci;
            vkGetPhysicalDeviceProperties2(pd, &pci_props);
            std::ostringstream bus_id;
            bus_id << std::hex << std::setfill('0') << std::setw(4) << pci.pciDomain << ':'
                   << std::setw(2) << pci.pciBus << ':' << std::setw(2) << pci.pciDevice << '.' << pci.pciFunction;
            cap.info.pci_bus_id = bus_id.str();
        }

        cap.has_coop_matrix_ext = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        cap.has_16bit_storage = has_ext(VK_KHR_16BIT_STORAGE_EXTENSION_NAME) || (p.apiVersion >= VK_API_VERSION_1_1);
        cap.has_8bit_storage = has_ext(VK_KHR_8BIT_STORAGE_EXTENSION_NAME) || (p.apiVersion >= VK_API_VERSION_1_2);
        const bool has_compute_subgroup = sg_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT;
        cap.has_subgroup_arith = has_compute_subgroup && (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{};
        coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        VkPhysicalDevice16BitStorageFeatures f16s_feat{};
        f16s_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        const bool core_int_dot = std::min(api_version, p.apiVersion) >= VK_API_VERSION_1_3;
        cap.int_dot_needs_extension = !core_int_dot && has_ext(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
        VkPhysicalDeviceShaderIntegerDotProductFeatures dot_feat{};
        dot_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        if (cap.has_coop_matrix_ext) f16s_feat.pNext = &coop_feat;
        if (core_int_dot || cap.int_dot_needs_extension) {
            dot_feat.pNext = f16s_feat.pNext;
            f16s_feat.pNext = &dot_feat;
        }
        VkPhysicalDeviceVulkan12Features vk12_feat{};
        vk12_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12_feat.pNext = &f16s_feat;
        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.pNext = &vk12_feat;
        vkGetPhysicalDeviceFeatures2(pd, &feat2);

        cap.info.vk_supports_int_dot = dot_feat.shaderIntegerDotProduct == VK_TRUE;
        cap.use_int_dot = cap.info.vk_supports_int_dot;
        cap.has_16bit_storage = cap.has_16bit_storage && f16s_feat.storageBuffer16BitAccess;
        cap.has_8bit_storage = cap.has_8bit_storage && vk12_feat.storageBuffer8BitAccess;
        cap.has_shader_float16 = vk12_feat.shaderFloat16;
        cap.has_shader_int8 = vk12_feat.shaderInt8;
        cap.has_vulkan_memory_model = (vk12_feat.vulkanMemoryModel == VK_TRUE);
        cap.has_vulkan_memory_model_dev_scope = (vk12_feat.vulkanMemoryModelDeviceScope == VK_TRUE);

        // The Radeon 610M proprietary driver advertises cooperative matrices but crashes at pipeline creation.
        const bool broken_coop = drv_props.driverID == VK_DRIVER_ID_AMD_PROPRIETARY && p.deviceID == 0x164e;
        std::string coop_summary;
        if (coop_feat.cooperativeMatrix && broken_coop) coop_summary = "Disabled due to a driver crash";
        if (coop_feat.cooperativeMatrix && !broken_coop && pfn_coop_props && cap.has_vulkan_memory_model && has_compute_subgroup &&
            (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) && sg_props.subgroupSize > 0 &&
            kCoopWorkgroupSize % sg_props.subgroupSize == 0) {
            uint32_t cm_count = 0;
            if (pfn_coop_props(pd, &cm_count, nullptr) == VK_SUCCESS && cm_count > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> cms(cm_count);
                for (auto& c : cms) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (pfn_coop_props(pd, &cm_count, cms.data()) == VK_SUCCESS) {
                    std::ostringstream oss;
                    int shown = 0;
                    for (const auto& c : cms) {
                        // The benchmark dimensions are multiples of 128, so every tile must fit without padding.
                        if (c.scope == VK_SCOPE_SUBGROUP_KHR && !c.saturatingAccumulation && c.AType == c.BType &&
                            c.CType == c.ResultType && c.MSize && c.NSize && c.KSize &&
                            128 % c.MSize == 0 && 128 % c.NSize == 0 && 128 % c.KSize == 0) {
                            CoopTile* tile = nullptr;
                            if (c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                cap.has_16bit_storage && cap.has_shader_float16) tile = &cap.coop_fp16;
                            if (c.AType == VK_COMPONENT_TYPE_SINT8_KHR && c.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                                cap.has_8bit_storage && cap.has_shader_int8) tile = &cap.coop_int8;
                            if (tile && c.MSize * c.NSize * c.KSize > tile->m * tile->n * tile->k) {
                                *tile = {c.MSize, c.NSize, c.KSize};
                            }
                        }
                        if (shown < 3) {
                            if (shown++ > 0) oss << ", ";
                            oss << c.MSize << "x" << c.NSize << "x" << c.KSize;
                        }
                    }
                    coop_summary = oss.str();
                }
            }
        }

        // Memory heaps
        VkPhysicalDeviceMemoryProperties mem_props{};
        vkGetPhysicalDeviceMemoryProperties(pd, &mem_props);
        uint64_t dev_local = 0;
        bool rebar = false;
        for (uint32_t hi = 0; hi < mem_props.memoryHeapCount; ++hi) {
            if (mem_props.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                dev_local += mem_props.memoryHeaps[hi].size;
            }
        }
        for (uint32_t ti = 0; ti < mem_props.memoryTypeCount; ++ti) {
            auto fl = mem_props.memoryTypes[ti].propertyFlags;
            if ((fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                if (mem_props.memoryHeaps[mem_props.memoryTypes[ti].heapIndex].size >= 256ULL * 1024 * 1024) {
                    rebar = true;
                }
            }
        }
        cap.device_local_bytes = dev_local;

        // Queue families
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());
        for (uint32_t q = 0; q < qf_count; ++q) {
            if (qfs[q].queueCount > 0 && (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                cap.compute_queue_family = q;
                cap.timestamp_valid_bits = qfs[q].timestampValidBits;
                break;
            }
        }
        cap.info.timestamp_supported = cap.timestamp_valid_bits > 0 && p.limits.timestampPeriod > 0.0f;

        cap.info.index = static_cast<int>(idx);
        cap.info.name = p.deviceName;
        cap.info.backend = BackendKind::Vulkan;
        cap.info.vendor = vendor_name_from_id(p.vendorID);
        cap.info.driver_version = std::string(drv_props.driverInfo[0] ? drv_props.driverInfo : fmt_vk_version(p.driverVersion));
        cap.info.runtime_version = "Vulkan " + fmt_vk_version(p.apiVersion);
        cap.info.compute_capability = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? "Discrete" : "Integrated";
        cap.info.vram_total_mb = static_cast<double>(dev_local) / (1024.0 * 1024.0);
        cap.info.l2_size_heuristic = true;
        cap.info.l2_cache_bytes = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? (32ULL * 1024 * 1024) : (4ULL * 1024 * 1024);
        cap.info.subgroup_size = static_cast<int>(sg_props.subgroupSize);
        cap.info.cooperative_matrix = cap.coop_fp16.m || cap.coop_int8.m;
        cap.info.fp16_storage = cap.has_16bit_storage;
        cap.info.int8_storage = cap.has_8bit_storage;
        cap.info.rebar_host_visible_vram = rebar;
        cap.info.coop_matrix_summary = coop_summary;
        out.push_back(std::move(cap));
    }
    return out;
}

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint64_t size = 0;
    void* mapped = nullptr;
};

class VkContext {
public:
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPhysicalCapability cap;

    ~VkContext() {
        if (dev != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(dev);
            if (desc_pool) vkDestroyDescriptorPool(dev, desc_pool, nullptr);
            if (query_pool) vkDestroyQueryPool(dev, query_pool, nullptr);
            if (cmd_pool) vkDestroyCommandPool(dev, cmd_pool, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
    }

    bool init(const VkPhysicalCapability& c) {
        if (c.compute_queue_family == UINT32_MAX) return false;
        cap = c;
        vkGetPhysicalDeviceMemoryProperties(c.phys, &mem_props);

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = c.compute_queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        std::vector<const char*> exts;
        const bool use_coop = c.info.cooperative_matrix;
        if (use_coop) exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        if (c.use_int_dot && c.int_dot_needs_extension) exts.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{};
        coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        coop_feat.cooperativeMatrix = use_coop ? VK_TRUE : VK_FALSE;

        VkPhysicalDeviceVulkan12Features vk12{};
        vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12.storageBuffer8BitAccess = c.has_8bit_storage ? VK_TRUE : VK_FALSE;
        vk12.shaderFloat16 = c.has_shader_float16 ? VK_TRUE : VK_FALSE;
        vk12.shaderInt8 = c.has_shader_int8 ? VK_TRUE : VK_FALSE;
        vk12.vulkanMemoryModel = c.has_vulkan_memory_model ? VK_TRUE : VK_FALSE;
        vk12.vulkanMemoryModelDeviceScope = c.has_vulkan_memory_model_dev_scope ? VK_TRUE : VK_FALSE;
        vk12.pNext = use_coop ? &coop_feat : nullptr;
        VkPhysicalDeviceShaderIntegerDotProductFeatures dot_feat{};
        dot_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        dot_feat.shaderIntegerDotProduct = c.use_int_dot ? VK_TRUE : VK_FALSE;
        if (c.use_int_dot) {
            dot_feat.pNext = vk12.pNext;
            vk12.pNext = &dot_feat;
        }

        VkPhysicalDevice16BitStorageFeatures f16s{};
        f16s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        f16s.storageBuffer16BitAccess = c.has_16bit_storage ? VK_TRUE : VK_FALSE;
        f16s.pNext = &vk12;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
        dci.pNext = &f16s;

        if (vkCreateDevice(c.phys, &dci, nullptr, &dev) != VK_SUCCESS) {
            // Fallback clean VkDevice without optional feature chains
            dci.enabledExtensionCount = 0;
            dci.ppEnabledExtensionNames = nullptr;
            dci.pNext = nullptr;
            if (vkCreateDevice(c.phys, &dci, nullptr, &dev) != VK_SUCCESS) {
                return false;
            }
            cap.use_int_dot = false;
            cap.coop_fp16 = {};
            cap.coop_int8 = {};
            cap.info.cooperative_matrix = false;
        }
        vkGetDeviceQueue(dev, c.compute_queue_family, 0, &queue);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = c.compute_queue_family;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) return false;

        if (c.info.timestamp_supported) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 4;
            vkCreateQueryPool(dev, &qpci, nullptr, &query_pool);
        }

        VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets = 32;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &psz;
        if (vkCreateDescriptorPool(dev, &dpci, nullptr, &desc_pool) != VK_SUCCESS) return false;
        return true;
    }

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) &&
                ((mem_props.memoryTypes[i].propertyFlags & req) == req) &&
                ((mem_props.memoryTypes[i].propertyFlags & forbid) == 0)) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool alloc_buffer(uint64_t size, VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_flags,
                      VkBuf& out, bool map = false, VkMemoryPropertyFlags forbid = 0) {
        out = {};
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = std::max<uint64_t>(size, 64);
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        uint32_t mt = find_mem_type(mr.memoryTypeBits, mem_flags, forbid);
        if (mt == UINT32_MAX) {
            vkDestroyBuffer(dev, out.buf, nullptr);
            out.buf = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != VK_SUCCESS) {
            vkDestroyBuffer(dev, out.buf, nullptr);
            out.buf = VK_NULL_HANDLE;
            return false;
        }
        if (vkBindBufferMemory(dev, out.buf, out.mem, 0) != VK_SUCCESS ||
            (map && vkMapMemory(dev, out.mem, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS)) {
            free_buffer(out);
            return false;
        }
        out.size = size;
        return true;
    }

    void free_buffer(VkBuf& b) {
        if (b.mapped && b.mem) vkUnmapMemory(dev, b.mem);
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = {};
    }
};

struct VkPipe {
    VkShaderModule mod = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;

    ~VkPipe() { destroy(); }
    void destroy() {
        if (!dev) return;
        if (pipe) vkDestroyPipeline(dev, pipe, nullptr);
        if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        if (mod) vkDestroyShaderModule(dev, mod, nullptr);
        pipe = VK_NULL_HANDLE;
        layout = VK_NULL_HANDLE;
        dsl = VK_NULL_HANDLE;
        mod = VK_NULL_HANDLE;
        dev = VK_NULL_HANDLE;
    }

    bool create(VkContext& ctx, const uint32_t* words, size_t size_bytes, uint32_t num_buffers, uint32_t push_bytes,
                const VkSpecializationInfo* specialization = nullptr) {
        dev = ctx.dev;
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = size_bytes;
        smci.pCode = words;
        if (vkCreateShaderModule(dev, &smci, nullptr, &mod) != VK_SUCCESS) return false;

        std::vector<VkDescriptorSetLayoutBinding> binds(num_buffers);
        for (uint32_t i = 0; i < num_buffers; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = num_buffers;
        dslci.pBindings = binds.data();
        if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        if (push_bytes > 0) {
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges = &pcr;
        }
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &layout) != VK_SUCCESS) return false;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.stage.pSpecializationInfo = specialization;
        cpci.layout = layout;
        if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = ctx.desc_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        if (vkAllocateDescriptorSets(dev, &dsai, &dset) != VK_SUCCESS) {
            destroy();
            return false;
        }
        return true;
    }

    void bind_buffers(const std::vector<VkBuf*>& bufs) {
        std::vector<VkDescriptorBufferInfo> infos(bufs.size());
        std::vector<VkWriteDescriptorSet> writes(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            infos[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
            writes[i] = {};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = dset;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
};

template <typename RecordFn>
double submit_and_time_us(VkContext& ctx, VkCommandBuffer cmd, VkFence fence, RecordFn&& record_fn,
                          bool prefer_timestamp = true, const char** timer_source = nullptr) {
    if (timer_source) *timer_source = nullptr;
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return -1.0;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1.0;

    bool use_ts = prefer_timestamp && (ctx.query_pool != VK_NULL_HANDLE);
    if (use_ts) {
        vkCmdResetQueryPool(cmd, ctx.query_pool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, ctx.query_pool, 0);
    }
    if (prefer_timestamp) {
        VkMemoryBarrier mb_start{
            VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb_start, 0, nullptr, 0, nullptr);
    }
    record_fn(cmd);
    if (use_ts) {
        VkMemoryBarrier mb_end{
            VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 1, &mb_end, 0, nullptr, 0, nullptr);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, ctx.query_pool, 1);
    }
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS || vkResetFences(ctx.dev, 1, &fence) != VK_SUCCESS) return -1.0;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    auto t0 = Clock::now();
    if (vkQueueSubmit(ctx.queue, 1, &si, fence) != VK_SUCCESS ||
        vkWaitForFences(ctx.dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1.0;
    auto t1 = Clock::now();
    double host_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    if (use_ts) {
        uint64_t ts[2] = {};
        if (vkGetQueryPoolResults(ctx.dev, ctx.query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            const uint32_t bits = ctx.cap.timestamp_valid_bits;
            const uint64_t mask = bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1;
            const uint64_t ticks = (ts[1] - ts[0]) & mask;
            if (ticks > 0) {
                double gpu_us = static_cast<double>(ticks) * static_cast<double>(ctx.cap.timestamp_period_ns) * 1e-3;
                if (timer_source) *timer_source = "vulkan_timestamp";
                return gpu_us;
            }
        }
    }
    if (timer_source) *timer_source = "host_fence";
    return host_us;
}

void run_vulkan_calibration(VkContext& ctx, VkCommandBuffer cmd, VkFence fence, RunReport& report) {
    constexpr uint32_t n = kCalibrationWidth, k = kCalibrationWidth, max_m = 16;
    constexpr auto input_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto& device = ctx.cap.info;
    constexpr uint32_t layouts[] = {1, 4, 8};

    struct Buffers {
        VkContext& ctx;
        VkBuf w, scales, x, y, mat_a, mat_b, mat_c;
        ~Buffers() {
            for (auto* b : {&w, &scales, &x, &y, &mat_a, &mat_b, &mat_c}) ctx.free_buffer(*b);
        }
    } buf{ctx, {}, {}, {}, {}, {}, {}, {}};
    auto setup = calibration_entry(device, "setup", "inputs", "Initialize Vulkan calibration inputs", "bytes", 1);
    if (!ctx.cap.has_subgroup_arith) {
        setup.status = "skip";
        setup.expected_skip = true;
        setup.notes = "Calibration requires subgroup arithmetic in compute shaders";
        report.benchmarks.push_back(std::move(setup));
        return;
    }
    const bool ready = ctx.alloc_buffer(n * k / 2, input_usage, local, buf.w) &&
                       ctx.alloc_buffer(n * k / 16, input_usage, local, buf.scales) &&
                       ctx.alloc_buffer(max_m * k, input_usage, local, buf.x) &&
                       ctx.alloc_buffer(max_m * n * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, local, buf.y);
    if (!ready || submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
            vkCmdFillBuffer(c, buf.w.buf, 0, buf.w.size, 0x55555555u);
            vkCmdFillBuffer(c, buf.scales.buf, 0, buf.scales.size, 0x3c003c00u);
            vkCmdFillBuffer(c, buf.x.buf, 0, buf.x.size, 0x07070707u);
        }, false) <= 0.0) {
        setup.status = "fail";
        setup.notes = "Could not initialize Vulkan calibration buffers";
        report.benchmarks.push_back(std::move(setup));
        return;
    }

    const bool int_dot = ctx.cap.use_int_dot;
    const char* gemv_dtype = int_dot ? "q4_0_int_dot" : "q4_0_scalar";
    const auto* shader = int_dot ? spv::gemv_calibration_dot_words : spv::gemv_calibration_words;
    const size_t shader_size = int_dot ? spv::gemv_calibration_dot_size : spv::gemv_calibration_size;
    const auto dispatch = [](VkCommandBuffer c, const VkPipe& pipe, const auto& push, uint32_t x, uint32_t y) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.dset, 0, nullptr);
        vkCmdPushConstants(c, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(c, x, y, 1);
    };
    constexpr VkSpecializationMapEntry layout_map{0, 0, sizeof(uint32_t)};
    std::array<VkPipe, std::size(layouts)> gemv;
    std::vector<BenchmarkEntry> race;
    for (size_t i = 0; i < gemv.size(); ++i) {
        auto e = calibration_entry(device, "gemv_layout", "rows" + std::to_string(layouts[i]),
                                   "Vulkan quantized GEMV row blocking", gemv_dtype, 1);
        e.shape["rows_per_wg"] = layouts[i];
        const VkSpecializationInfo spec{1, &layout_map, sizeof(uint32_t), &layouts[i]};
        if (gemv[i].create(ctx, shader, shader_size, 4, sizeof(uint32_t), &spec)) {
            gemv[i].bind_buffers({&buf.w, &buf.scales, &buf.x, &buf.y});
        } else {
            e.status = "fail";
            e.notes = "Could not create Vulkan calibration GEMV pipeline";
        }
        race.push_back(std::move(e));
    }
    const auto record_gemv = [&](VkCommandBuffer c, size_t i, uint32_t m) {
        dispatch(c, gemv[i], m, n / layouts[i], m / std::min(m, 4u));
    };
    measure_race(race, [&](size_t i) {
        return submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) { record_gemv(c, i, 1); });
    });
    for (auto& e : race) {
        if (has_valid_measurement(e)) {
            const auto bytes = buf.w.size + buf.scales.size + k + n * sizeof(float);
            e.metrics.achieved_bandwidth_gbps = static_cast<double>(bytes) / (e.timing->median * 1000.0);
            e.notes = "Warm buffers, effective packed input and output bandwidth";
        }
        report.benchmarks.push_back(std::move(e));
    }
    const auto* best = select_calibration_winner(report, device, "gemv_layout");
    const bool int8 = ctx.cap.coop_int8.m != 0;
    const CoopTile tile = int8 ? ctx.cap.coop_int8 : ctx.cap.coop_fp16;
    if (!best || !tile.m || k % tile.k != 0 || n % tile.n != 0) return;
    const uint32_t rows = static_cast<uint32_t>(best->shape.at("rows_per_wg"));
    const size_t winner = std::find(std::begin(layouts), std::end(layouts), rows) - std::begin(layouts);

    const uint32_t padded_m = ((max_m + tile.m - 1) / tile.m) * tile.m;
    const uint32_t elem_bytes = int8 ? 1 : 2;
    constexpr VkSpecializationMapEntry tile_map[] = {
        {0, offsetof(CoopTile, m), sizeof(uint32_t)},
        {1, offsetof(CoopTile, n), sizeof(uint32_t)},
        {2, offsetof(CoopTile, k), sizeof(uint32_t)},
    };
    const VkSpecializationInfo spec{3, tile_map, sizeof(tile), &tile};
    VkPipe gemm;
    const bool coop_ready =
        ctx.alloc_buffer(padded_m * k * elem_bytes, input_usage, local, buf.mat_a) &&
        ctx.alloc_buffer(k * n * elem_bytes, input_usage, local, buf.mat_b) &&
        ctx.alloc_buffer(padded_m * n * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, local, buf.mat_c) &&
        gemm.create(ctx, int8 ? spv::gemm_coop_int8_words : spv::gemm_coop_fp16_words,
                    int8 ? spv::gemm_coop_int8_size : spv::gemm_coop_fp16_size, 3, 12, &spec);
    if (!coop_ready || submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
            // Expanded copies of the same synthetic values, laid out for the CoopMat micro-kernel.
            vkCmdFillBuffer(c, buf.mat_a.buf, 0, buf.mat_a.size, int8 ? 0x07070707u : 0x47004700u);
            vkCmdFillBuffer(c, buf.mat_b.buf, 0, buf.mat_b.size, int8 ? 0xfdfdfdfdu : 0xc200c200u);
        }, false) <= 0.0) {
        setup.id += ".coopmat";
        setup.status = "skip";
        setup.expected_skip = true;
        setup.notes = "Could not set up a Vulkan cooperative GEMM crossover";
        report.benchmarks.push_back(std::move(setup));
        return;
    }
    gemm.bind_buffers({&buf.mat_a, &buf.mat_b, &buf.mat_c});
    const uint32_t group_n = tile.n * (kCoopWorkgroupSize / device.subgroup_size);
    for (const uint32_t m : kCrossoverRows) {
        const auto suffix = "m" + std::to_string(m);
        std::array pair{
            calibration_entry(device, "crossover_gemv", suffix, "Vulkan batched Q4 GEMV", gemv_dtype, m),
            calibration_entry(device, "crossover_gemm", suffix, "Vulkan cooperative GEMM",
                              int8 ? "int8_coop" : "fp16_coop", m),
        };
        pair[0].shape["rows_per_wg"] = rows;
        const uint32_t groups_m = (m + tile.m - 1) / tile.m;
        pair[1].shape["padded_m"] = groups_m * tile.m;
        pair[1].notes = "Expanded weights resident on device; includes full cooperative output tiles";
        measure_race(pair, [&](size_t i) {
            return submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                if (i == 0) {
                    record_gemv(c, winner, m);
                } else {
                    const uint32_t push[]{m, n, k};
                    dispatch(c, gemm, push, (n + group_n - 1) / group_n, groups_m);
                }
            });
        });
        for (auto& e : pair) report.benchmarks.push_back(std::move(e));
    }
}

} // namespace

std::vector<DeviceInfo> discover_vulkan_devices() {
    uint32_t api_version = 0;
    VkInstance inst = create_vk_instance(api_version);
    if (!inst) return {};
    auto caps = enumerate_vk_caps(inst, api_version);
    std::vector<DeviceInfo> res;
    res.reserve(caps.size());
    for (const auto& c : caps) res.push_back(c.info);
    vkDestroyInstance(inst, nullptr);
    return res;
}

void run_vulkan_benchmarks(const RunOptions& opts, const NvmlSession& nvml, RunReport& report) {
    uint32_t api_version = 0;
    VkInstance inst = create_vk_instance(api_version);
    if (!inst) return;
    auto caps = enumerate_vk_caps(inst, api_version);

    const int warmup = opts.warmup_iters;
    const int iters = opts.measured_iters;

    for (const auto& cap : caps) {
        if (opts.vulkan_device_filter >= 0 && cap.info.index != opts.vulkan_device_filter) {
            continue;
        }
        const bool profile_probes = opts.calibration_only || !opts.out_profile.empty();
        const bool full_transfer = opts.suite_transfer;
        const bool full_launch = opts.suite_launch;
        const bool full_gemm = opts.suite_gemm;
        VkContext ctx;
        if (!ctx.init(cap)) continue;

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = ctx.cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(ctx.dev, &cbai, &cmd) != VK_SUCCESS) continue;

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        VkFence fence = VK_NULL_HANDLE;
        if (vkCreateFence(ctx.dev, &fci, nullptr, &fence) != VK_SUCCESS) continue;

        // L2 flush buffer (64MB or 1/8th VRAM)
        uint64_t max_safe_alloc = std::min<uint64_t>(cap.max_storage_buffer_range,
                                                     std::max<uint64_t>(16ULL * 1024 * 1024, cap.device_local_bytes / 6));
        uint64_t flush_bytes = std::min<uint64_t>(64ULL * 1024 * 1024, max_safe_alloc);
        VkBuf flush_src, flush_dst;
        VkPipe pipe_copy;
        if (full_gemm || opts.suite_context) {
            ctx.alloc_buffer(flush_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, flush_src);
            ctx.alloc_buffer(flush_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, flush_dst);
            if (flush_src.buf && flush_dst.buf && pipe_copy.create(ctx, spv::copy_vec4_words, spv::copy_vec4_size, 2, 8)) {
                pipe_copy.bind_buffers({&flush_src, &flush_dst});
            }
        }

        auto flush_l2 = [&]() {
            if (!pipe_copy.dset) return;
            submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_copy.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_copy.layout, 0, 1, &pipe_copy.dset, 0, nullptr);
                struct { uint32_t count_vec4; uint32_t pattern; } pc{static_cast<uint32_t>(flush_bytes / 16), 0x12345678u};
                vkCmdPushConstants(c, pipe_copy.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                uint32_t wg = std::min<uint32_t>(4096u, (pc.count_vec4 + 255u) / 256u);
                vkCmdDispatch(c, std::max(1u, wg), 1, 1);
            }, false);
        };

        const std::string dev_prefix = "vk" + std::to_string(cap.info.index);
        auto entry = [&](std::string suite, std::string suffix, std::string name, std::string dtype = {}) {
            BenchmarkEntry e;
            e.id = dev_prefix + "." + suite + "." + suffix;
            e.suite = std::move(suite);
            e.name = std::move(name);
            e.backend = BackendKind::Vulkan;
            e.device_index = cap.info.index;
            e.dtype = std::move(dtype);
            return e;
        };
        auto record_skip = [&](const char* suite, const std::string& suffix, const std::string& name,
                               const char* reason, bool expected) {
            auto e = entry(suite, suffix, name);
            e.status = "skip";
            e.notes = reason;
            e.expected_skip = expected;
            report.benchmarks.push_back(std::move(e));
        };
        const bool matches_nvml = nvml.matches_pci_bus_id(cap.info.pci_bus_id);
        auto run_t0 = Clock::now();
        auto add_nvml_sample = [&](TimingStats& ts) {
            if (matches_nvml) {
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - run_t0).count();
                ts.clock_temp_samples.push_back(nvml.sample(ms));
            }
        };

        if (profile_probes || full_gemm) run_vulkan_calibration(ctx, cmd, fence, report);

        // (a) Staged transfers and device-local copy bandwidth
        if (full_transfer || profile_probes) {
            const uint64_t limit = full_transfer ? (opts.quick ? 256 : 512) * kMiB : kVulkanBulkTransferBytes;
            const uint64_t budget = std::min(limit, max_safe_alloc);
            const uint64_t bulk = std::min(kVulkanBulkTransferBytes, budget / kMiB * kMiB);
            std::vector<uint64_t> sizes = full_transfer
                ? std::vector<uint64_t>{kVulkanSmallTransferBytes, 16 * 1024, 64 * 1024, 256 * 1024,
                                        kMiB, 4 * kMiB, 16 * kMiB, kVulkanBulkTransferBytes, 256 * kMiB}
                : std::vector<uint64_t>{kVulkanSmallTransferBytes, kVulkanBulkTransferBytes};
            if (full_transfer && !opts.quick) sizes.push_back(512 * kMiB);
            if (!full_transfer) sizes.insert(sizes.begin() + 1, 16 * kMiB);
            if (!std::binary_search(sizes.begin(), sizes.end(), bulk) && bulk > kVulkanSmallTransferBytes) {
                sizes.insert(std::lower_bound(sizes.begin(), sizes.end(), bulk), bulk);
            }

            constexpr auto usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            const bool discrete = cap.info.compute_capability == "Discrete";
            VkBuf stage, dev_a, dev_b;
            // Exclude BAR memory on discrete GPUs so only the device endpoint is in VRAM.
            const auto host_memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            const auto forbid = discrete ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : VkMemoryPropertyFlagBits{};
            const bool staging_type = ctx.find_mem_type(UINT32_MAX, host_memory, forbid) != UINT32_MAX;
            const auto capacity = allocate_probe_ladder(sizes, [&](uint64_t bytes) {
                if (bytes > budget) return ProbeAllocation::MemoryLimit;
                if (ctx.alloc_buffer(bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dev_a) &&
                    ctx.alloc_buffer(bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dev_b))
                    return ProbeAllocation::Ready;
                ctx.free_buffer(dev_a);
                ctx.free_buffer(dev_b);
                return ProbeAllocation::MemoryLimit;
            }).bytes;
            const auto staging_capacity = staging_type ? allocate_probe_ladder(sizes, [&](uint64_t bytes) {
                if (bytes <= capacity && ctx.alloc_buffer(bytes, usage, host_memory, stage, true, forbid))
                    return ProbeAllocation::Ready;
                ctx.free_buffer(stage);
                return ProbeAllocation::MemoryLimit;
            }).bytes : 0;
            if (stage.mapped) std::memset(stage.mapped, 0x3C, staging_capacity);
            const bool ready = capacity && submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                vkCmdFillBuffer(c, dev_a.buf, 0, capacity, 0x3C3C3C3Cu);
                vkCmdFillBuffer(c, dev_b.buf, 0, capacity, 0x3C3C3C3Cu);
            }, false) > 0.0;
            if (!staging_type) {
                record_skip("transfer", "stage.unavailable", "Host staging",
                            "No suitable host-coherent system memory for staging", true);
            }

            const int transfer_iters = full_transfer ? iters : opts.probe_iters(3, 5);
            for (const uint64_t bytes : sizes) {
                const auto label = format_bytes_label(bytes);
                const auto unavailable = [&](const char* kind, const char* name, bool optional, const char* reason) {
                    auto e = entry("transfer", std::string(kind) + "." + label, std::string(name) + " " + label, "bytes");
                    e.shape["bytes"] = static_cast<int64_t>(bytes);
                    mark_probe_unavailable(e, optional, reason);
                    report.benchmarks.push_back(std::move(e));
                };
                if (!ready || bytes > capacity) {
                    unavailable("unavailable", "Transfer probes", ready,
                                bytes > capacity ? "Could not allocate device-local transfer buffers" :
                                                   "Could not initialize device-local transfer buffers");
                    continue;
                }
                if (staging_type && bytes > staging_capacity) {
                    unavailable("stage.unavailable", "Host staging", staging_capacity > 0,
                                "Could not allocate or map Vulkan staging memory");
                }
                auto measure_transfer = [&](const char* kind, const char* name, uint64_t traffic, auto&& record) {
                    std::vector<double> samples;
                    const char* source = nullptr;
                    bool mixed_source = false;
                    for (int it = -warmup; it < transfer_iters; ++it) {
                        const char* sample_source = nullptr;
                        const double us = submit_and_time_us(ctx, cmd, fence, record, true, &sample_source);
                        if (it >= 0) {
                            samples.push_back(us);
                            if (us > 0.0 && sample_source) {
                                if (!source) source = sample_source;
                                else if (std::strcmp(source, sample_source) != 0) mixed_source = true;
                            }
                        }
                    }
                    auto e = entry("transfer", std::string(kind) + "." + label, std::string(name) + " " + label, "bytes");
                    e.shape["bytes"] = static_cast<int64_t>(bytes);
                    e.timing = compute_timing_stats(samples, "us");
                    add_nvml_sample(*e.timing);
                    if (has_valid_measurement(e)) {
                        e.metrics.achieved_bandwidth_gbps = traffic / (e.timing->median * 1000.0);
                        if (source) e.metrics.extra_strings["timer_source"] = mixed_source ? "mixed" : source;
                    }
                    e.metrics.bottleneck = bytes < 256 * 1024 ? BottleneckKind::LaunchBound : BottleneckKind::BandwidthBound;
                    report.benchmarks.push_back(std::move(e));
                };
                const VkBufferCopy whole{0, 0, bytes};
                if (bytes <= staging_capacity) {
                    measure_transfer("h2d_stage", "Stage H2D", bytes, [&](VkCommandBuffer c) {
                        vkCmdCopyBuffer(c, stage.buf, dev_a.buf, 1, &whole);
                    });
                    measure_transfer("d2h_stage", "Stage D2H", bytes, [&](VkCommandBuffer c) {
                        vkCmdCopyBuffer(c, dev_a.buf, stage.buf, 1, &whole);
                    });
                }
                if (full_transfer || bytes == capacity) {
                    measure_transfer("vram_d2d", "VRAM D2D", 2 * bytes, [&](VkCommandBuffer c) {
                        vkCmdCopyBuffer(c, dev_a.buf, dev_b.buf, 1, &whole);
                    });
                }
                if (full_transfer && bytes <= staging_capacity) {
                    measure_transfer("bidir", "Bidir H2D+D2H", bytes, [&](VkCommandBuffer c) {
                        const VkBufferCopy first{0, 0, bytes / 2};
                        const VkBufferCopy second{bytes / 2, bytes / 2, bytes / 2};
                        vkCmdCopyBuffer(c, stage.buf, dev_a.buf, 1, &first);
                        vkCmdCopyBuffer(c, dev_b.buf, stage.buf, 1, &second);
                    });
                }
            }
            ctx.free_buffer(stage);
            ctx.free_buffer(dev_a);
            ctx.free_buffer(dev_b);
        }

        // (b) Cache & memory hierarchy ladder
        if (opts.suite_cache) {
            const std::vector<uint64_t> ws_sizes = {
                4 * 1024, 16 * 1024, 64 * 1024, 256 * 1024,
                kMiB, 4 * kMiB, 16 * kMiB, 64 * kMiB, 128 * kMiB, 256 * kMiB
            };
            VkBuf ws_buf, sink_buf;
            const auto max_ws = allocate_probe_ladder(ws_sizes, [&](uint64_t bytes) {
                if (bytes <= max_safe_alloc && ctx.alloc_buffer(bytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, ws_buf)) return ProbeAllocation::Ready;
                ctx.free_buffer(ws_buf);
                return ProbeAllocation::MemoryLimit;
            }).bytes;
            ctx.alloc_buffer(4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, sink_buf);
            VkPipe pipe_cache;
            if (ws_buf.buf && sink_buf.buf && pipe_cache.create(ctx, spv::cache_ladder_words, spv::cache_ladder_size, 2, 8)) {
                pipe_cache.bind_buffers({&ws_buf, &sink_buf});
                const bool initialized = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                    vkCmdFillBuffer(c, ws_buf.buf, 0, VK_WHOLE_SIZE, 0x3C3C3C3Cu);
                }, false) > 0.0;
                for (uint64_t ws : ws_sizes) {
                    if (ws > max_ws || !initialized) {
                        const auto label = format_bytes_label(ws);
                        auto e = entry("cache", "read." + label, "Cache ladder " + label, "uint4");
                        e.shape["working_set_bytes"] = static_cast<int64_t>(ws);
                        mark_probe_unavailable(e, initialized, ws > max_ws ? "Could not allocate this cache working set" :
                                                                           "Could not initialize the cache ladder buffer");
                        report.benchmarks.push_back(std::move(e));
                        continue;
                    }
                    uint32_t ws_vec4 = static_cast<uint32_t>(ws / 16ULL);
                    uint32_t repeats = static_cast<uint32_t>(std::max<uint64_t>(1, (128ULL * 1024 * 1024) / ws));
                    if (ws <= 64ULL * 1024) repeats = 2048u;
                    std::vector<double> samples;
                    for (int it = -warmup; it < iters; ++it) {
                        double us = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cache.pipe);
                            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cache.layout, 0, 1, &pipe_cache.dset, 0, nullptr);
                            struct { uint32_t ws_vec4; uint32_t repeats; } pc{ws_vec4, repeats};
                            vkCmdPushConstants(c, pipe_cache.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                            vkCmdDispatch(c, 512, 1, 1);
                        }, true);
                        if (it >= 0) samples.push_back(us);
                    }
                    auto ts = compute_timing_stats(samples, "us");

                    BenchmarkEntry e;
                    e.id = dev_prefix + ".cache.read." + format_bytes_label(ws);
                    e.suite = "cache";
                    e.name = "Cache ladder " + format_bytes_label(ws);
                    e.backend = BackendKind::Vulkan;
                    e.device_index = cap.info.index;
                    e.dtype = "uint4";
                    e.shape["working_set_bytes"] = static_cast<int64_t>(ws);
                    e.timing = ts;
                    if (has_valid_measurement(e)) {
                        e.metrics.achieved_bandwidth_gbps = static_cast<double>(ws * repeats) / (ts.median * 1000.0);
                        e.metrics.bottleneck = BottleneckKind::BandwidthBound;
                    }
                    report.benchmarks.push_back(std::move(e));
                }
            } else {
                record_skip("cache", "unavailable", "Cache ladder", "Could not set up the cache ladder", false);
            }
            ctx.free_buffer(ws_buf);
            ctx.free_buffer(sink_buf);
        }

        // (c) Launch and submission floor
        if (full_launch || profile_probes) {
            VkBuf noop_buf;
            ctx.alloc_buffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, noop_buf);
            VkPipe pipe_noop;
            if (noop_buf.buf && pipe_noop.create(ctx, spv::noop_words, spv::noop_size, 1, 4)) {
                pipe_noop.bind_buffers({&noop_buf});
                const int launch_iters = full_launch ? iters : opts.probe_iters(3, 5);
                auto measure_launch = [&](int dispatches, bool barriers) {
                    std::vector<double> samples;
                    for (int it = -warmup; it < launch_iters; ++it) {
                        const double us = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_noop.pipe);
                            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_noop.layout,
                                                    0, 1, &pipe_noop.dset, 0, nullptr);
                            uint32_t flag = 0;
                            vkCmdPushConstants(c, pipe_noop.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &flag);
                            const VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                          VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                            for (int d = 0; d < dispatches; ++d) {
                                vkCmdDispatch(c, 1, 1, 1);
                                if (barriers && d + 1 < dispatches) {
                                    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                                         1, &barrier, 0, nullptr, 0, nullptr);
                                }
                            }
                        }, false);
                        if (it >= 0) samples.push_back(us / dispatches);
                    }
                    return compute_timing_stats(samples, "us");
                };
                auto single = entry("launch", "single_submit", "Single QueueSubmit+Fence", "none");
                single.timing = measure_launch(1, false);
                single.metrics.bottleneck = BottleneckKind::LaunchBound;
                if (full_launch) {
                    for (const bool barriers : {false, true}) {
                        auto batched = entry("launch", barriers ? "cmdbuf_500_barrier" : "cmdbuf_500_nobarrier",
                                             barriers ? "SingleCmdBuf 500x + barriers" : "SingleCmdBuf 500x (no barrier)", "none");
                        batched.timing = measure_launch(500, barriers);
                        batched.metrics.speedup_vs_baseline = single.timing->median / std::max(1e-6, batched.timing->median);
                        batched.metrics.baseline_id = single.id;
                        batched.metrics.bottleneck = BottleneckKind::LaunchBound;
                        report.benchmarks.push_back(std::move(batched));
                    }
                }
                report.benchmarks.push_back(std::move(single));
            } else {
                record_skip("launch", "unavailable", "Vulkan launch floor", "Could not set up the no-op dispatch", false);
            }
            ctx.free_buffer(noop_buf);
        }

        // (d) Prefill GEMM
        if (full_gemm || profile_probes) {
            struct GemmShape { uint32_t M, N, K; const char* tag; };
            std::vector<GemmShape> gemms{{512, 2048, 2048, "512x2048x2048"}};
            if (full_gemm) {
                gemms.insert(gemms.begin(), {128, 2048, 2048, "128x2048x2048"});
                gemms.push_back({2048, 2048, 2048, "2048x2048x2048"});
                if (cap.info.compute_capability == "Discrete" && !opts.quick) {
                    gemms.push_back({512, 4096, 4096, "512x4096x4096"});
                    gemms.push_back({2048, 4096, 4096, "2048x4096x4096"});
                }
            }
            const auto fits = [&](const GemmShape& shape) {
                return std::max({shape.M * shape.K, shape.K * shape.N, shape.M * shape.N}) * sizeof(float) <= max_safe_alloc;
            };
            if (full_gemm || ctx.cap.info.cooperative_matrix) {
                uint64_t a_bytes = 0, b_bytes = 0, c_bytes = 0;
                for (const auto& shape : gemms) {
                    if (!fits(shape)) continue;
                    a_bytes = std::max<uint64_t>(a_bytes, sizeof(float) * shape.M * shape.K);
                    b_bytes = std::max<uint64_t>(b_bytes, sizeof(float) * shape.K * shape.N);
                    c_bytes = std::max<uint64_t>(c_bytes, sizeof(float) * shape.M * shape.N);
                }
                VkBuf mat_a, mat_b, mat_c;
                constexpr auto input_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                if (a_bytes > 0) {
                    ctx.alloc_buffer(a_bytes, input_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, mat_a);
                    ctx.alloc_buffer(b_bytes, input_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, mat_b);
                    ctx.alloc_buffer(c_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, mat_c);
                }
                constexpr VkSpecializationMapEntry tile_map[] = {
                    {0, offsetof(CoopTile, m), sizeof(uint32_t)},
                    {1, offsetof(CoopTile, n), sizeof(uint32_t)},
                    {2, offsetof(CoopTile, k), sizeof(uint32_t)},
                };
                const int gemm_iters = full_gemm ? opts.probe_iters(7, 15) : opts.probe_iters(3, 5);
                auto measure_gemm = [&](const char* dtype, const char* label, const uint32_t* shader, size_t shader_size,
                                        uint32_t input_bytes, uint32_t pattern, const CoopTile& tile = {}) {
                    const bool coop = tile.m != 0;
                    VkPipe pipe;
                    const VkSpecializationInfo specialization{3, tile_map, sizeof(tile), &tile};
                    if (!mat_a.buf || !mat_b.buf || !mat_c.buf ||
                        !pipe.create(ctx, shader, shader_size, 3, 12, coop ? &specialization : nullptr)) return false;
                    pipe.bind_buffers({&mat_a, &mat_b, &mat_c});
                    if (submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                        vkCmdFillBuffer(c, mat_a.buf, 0, mat_a.size, pattern);
                        vkCmdFillBuffer(c, mat_b.buf, 0, mat_b.size, pattern);
                    }, false) <= 0.0) return false;

                    const uint32_t group_m = coop ? tile.m : 16;
                    const uint32_t group_n = coop ? tile.n * (kCoopWorkgroupSize / cap.info.subgroup_size) : 16;
                    for (const auto& shape : gemms) {
                        const std::string suffix = std::string(dtype) + "." + shape.tag;
                        const std::string name = std::string(label) + " " + shape.tag;
                        if (!fits(shape)) {
                            record_skip("gemm", suffix, name, "GEMM shape exceeds the device buffer limit", true);
                            continue;
                        }
                        std::vector<double> samples;
                        for (int it = -warmup; it < gemm_iters; ++it) {
                            if (it >= 0) flush_l2();
                            const double us = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
                                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.dset, 0, nullptr);
                                const uint32_t push[]{shape.M, shape.N, shape.K};
                                vkCmdPushConstants(c, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
                                vkCmdDispatch(c, (shape.N + group_n - 1) / group_n, shape.M / group_m, 1);
                            });
                            if (it >= 0) samples.push_back(us);
                        }
                        auto e = entry("gemm", suffix, name, dtype);
                        e.shape = {{"M", shape.M}, {"N", shape.N}, {"K", shape.K}};
                        e.timing = compute_timing_stats(samples, "us");
                        add_nvml_sample(*e.timing);
                        const double ops = 2.0 * shape.M * shape.N * shape.K;
                        const double bytes = input_bytes * (static_cast<double>(shape.M) * shape.K +
                                                            static_cast<double>(shape.K) * shape.N) +
                                             4.0 * shape.M * shape.N;
                        if (has_valid_measurement(e)) e.metrics.achieved_tflops = ops / (e.timing->median * 1e6);
                        e.metrics.arithmetic_intensity_flops_per_byte = ops / bytes;
                        e.metrics.bottleneck = BottleneckKind::ComputeBound;
                        if (coop) {
                            e.metrics.extra_strings["compute_path"] = "tensor_core";
                            e.notes = "VK_KHR_cooperative_matrix " + std::to_string(tile.m) + "x" +
                                      std::to_string(tile.n) + "x" + std::to_string(tile.k);
                        } else if (input_bytes == 2) {
                            e.notes = "Fallback shared-memory FP16 GEMM";
                        }
                        report.benchmarks.push_back(std::move(e));
                    }
                    return true;
                };
                if (full_gemm && !measure_gemm("fp32", "GEMM FP32", spv::gemm_fp32_words, spv::gemm_fp32_size,
                                               4, 0x3F000000u)) {
                    record_skip("gemm", "fp32.unavailable", "GEMM FP32", "Could not set up FP32 GEMM", false);
                }
                const bool fp16_coop = ctx.cap.coop_fp16.m &&
                    measure_gemm("fp16", "GEMM FP16(Coop)", spv::gemm_coop_fp16_words, spv::gemm_coop_fp16_size,
                                 2, 0x38003800u, ctx.cap.coop_fp16);
                if (full_gemm && !fp16_coop &&
                    !measure_gemm("fp16", "GEMM FP16(Fallback)", spv::gemm_fp16_fallback_words,
                                  spv::gemm_fp16_fallback_size, 2, 0x38003800u)) {
                    record_skip("gemm", "fp16.unavailable", "GEMM FP16", "Could not set up FP16 GEMM", false);
                }
                if (ctx.cap.coop_int8.m &&
                    !measure_gemm("int8", "GEMM INT8(Coop)", spv::gemm_coop_int8_words, spv::gemm_coop_int8_size,
                                  1, 0x03030303u, ctx.cap.coop_int8)) {
                    record_skip("gemm", "int8.unavailable", "GEMM INT8(Coop)", "Could not set up INT8 cooperative GEMM", true);
                }
                ctx.free_buffer(mat_a);
                ctx.free_buffer(mat_b);
                ctx.free_buffer(mat_c);
            }
        }

        if (full_gemm) {
            // Decode GEMV (M=1,4 in FP16, Q8_0, Q4_0)
            if (cap.has_subgroup_arith) {
                struct GemvCfg { uint32_t N, K; const char* label; };
                std::vector<GemvCfg> gemvs = {
                    {4096, 4096, "4096x4096"},
                    {12288, 4096, "12288x4096"}
                };
                uint64_t max_w_bytes = 12288ULL * 4096ULL * 2ULL;
                if (max_w_bytes > max_safe_alloc) {
                    gemvs = {{2048, 2048, "2048x2048"}, {4096, 4096, "4096x4096"}};
                    max_w_bytes = 4096ULL * 4096ULL * 2ULL;
                }
                VkBuf w_buf, s_buf, x_buf, y_buf;
                ctx.alloc_buffer(max_w_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, w_buf);
                ctx.alloc_buffer(max_w_bytes / 16ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, s_buf);
                ctx.alloc_buffer(8ULL * 4096ULL * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, x_buf);
                ctx.alloc_buffer(8ULL * 12288ULL * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, y_buf);

                VkPipe pipe_gemv;
                if (w_buf.buf && s_buf.buf && x_buf.buf && y_buf.buf &&
                    pipe_gemv.create(ctx, spv::gemv_q_words, spv::gemv_q_size, 4, 16)) {
                    pipe_gemv.bind_buffers({&w_buf, &s_buf, &x_buf, &y_buf});
                    uint32_t sgs_per_wg = std::max(1u, 128u / std::max(16u, static_cast<uint32_t>(cap.info.subgroup_size)));
                    std::vector<uint32_t> m_list = opts.quick ? std::vector<uint32_t>{1, 4} : std::vector<uint32_t>{1, 2, 4, 8};

                    for (const auto& g : gemvs) {
                        for (uint32_t M : m_list) {
                            std::vector<double> s_fp16, s_q8, s_q4;
                            const int n_it = opts.probe_iters(7, 15);
                            for (int it = -warmup; it < n_it; ++it) {
                                struct { uint32_t M, N, K, fmt; } pc{M, g.N, g.K, 0};
                                uint32_t wg = (g.N + sgs_per_wg - 1u) / sgs_per_wg;

                                if (it >= 0) flush_l2();
                                pc.fmt = 0;
                                double u0 = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemv.pipe);
                                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemv.layout, 0, 1, &pipe_gemv.dset, 0, nullptr);
                                    vkCmdPushConstants(c, pipe_gemv.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
                                    vkCmdDispatch(c, wg, 1, 1);
                                }, true);

                                if (it >= 0) flush_l2();
                                pc.fmt = 1;
                                double u1 = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemv.pipe);
                                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemv.layout, 0, 1, &pipe_gemv.dset, 0, nullptr);
                                    vkCmdPushConstants(c, pipe_gemv.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
                                    vkCmdDispatch(c, wg, 1, 1);
                                }, true);

                                if (it >= 0) flush_l2();
                                pc.fmt = 2;
                                double u2 = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemv.pipe);
                                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemv.layout, 0, 1, &pipe_gemv.dset, 0, nullptr);
                                    vkCmdPushConstants(c, pipe_gemv.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
                                    vkCmdDispatch(c, wg, 1, 1);
                                }, true);

                                if (it >= 0) {
                                    s_fp16.push_back(u0);
                                    s_q8.push_back(u1);
                                    s_q4.push_back(u2);
                                }
                            }
                            auto emit_gemv = [&](const char* dtype_name, const std::vector<double>& smp, double bpw, double model_gb_8b) {
                                auto ts = compute_timing_stats(smp, "us");
                                add_nvml_sample(ts);
                                double bytes = static_cast<double>(g.N) * g.K * bpw + 4.0 * (static_cast<double>(M) * g.K + static_cast<double>(M) * g.N);
                                double flops = 2.0 * M * g.N * g.K;
                                double bw = bytes / (ts.median * 1000.0);
                                double tf = flops / (ts.median * 1e6);
                                double tok_s = (bw / model_gb_8b) * M;
                                BenchmarkEntry e;
                                e.id = dev_prefix + ".gemv." + dtype_name + ".m" + std::to_string(M) + "." + g.label;
                                e.suite = "gemv";
                                e.name = std::string("GEMV ") + dtype_name + " M=" + std::to_string(M) + " " + g.label;
                                e.backend = BackendKind::Vulkan;
                                e.device_index = cap.info.index;
                                e.dtype = dtype_name;
                                e.shape = {{"M", M}, {"N", g.N}, {"K", g.K}};
                                e.timing = ts;
                                e.metrics.achieved_bandwidth_gbps = bw;
                                e.metrics.achieved_tflops = tf;
                                e.metrics.arithmetic_intensity_flops_per_byte = flops / bytes;
                                e.metrics.decode_tok_per_s = tok_s;
                                e.metrics.bottleneck = BottleneckKind::BandwidthBound;
                                report.benchmarks.push_back(std::move(e));
                            };
                            emit_gemv("fp16", s_fp16, 2.0, 16.0);
                            emit_gemv("q8_0", s_q8, 34.0 / 32.0, 8.5);
                            emit_gemv("q4_0", s_q4, 18.0 / 32.0, 4.5);
                        }
                    }
                }
                ctx.free_buffer(w_buf);
                ctx.free_buffer(s_buf);
                ctx.free_buffer(x_buf);
                ctx.free_buffer(y_buf);
            }
        }

        // (e) Context-scaling probe (512 -> 64K)
        if (opts.suite_context && cap.has_subgroup_arith) {
            const uint32_t n_q_heads = 32, n_kv_heads = 8, head_dim = 128, gdn_heads = 16;
            uint32_t max_seq = 65536;
            uint64_t kv_bytes = static_cast<uint64_t>(n_kv_heads) * max_seq * head_dim * 2ULL;
            if (kv_bytes * 2 > max_safe_alloc) max_seq = 32768;
            if (static_cast<uint64_t>(n_kv_heads) * max_seq * head_dim * 4ULL > max_safe_alloc) max_seq = 16384;

            VkBuf q_buf, k_buf, v_buf, o_buf, gdn_s, gdn_qkv, gdn_o;
            ctx.alloc_buffer(static_cast<uint64_t>(n_q_heads) * head_dim * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, q_buf);
            ctx.alloc_buffer(static_cast<uint64_t>(n_kv_heads) * max_seq * head_dim * 2ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, k_buf);
            ctx.alloc_buffer(static_cast<uint64_t>(n_kv_heads) * max_seq * head_dim * 2ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, v_buf);
            ctx.alloc_buffer(static_cast<uint64_t>(n_q_heads) * head_dim * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, o_buf);
            ctx.alloc_buffer(static_cast<uint64_t>(gdn_heads) * head_dim * head_dim * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, gdn_s);
            ctx.alloc_buffer(static_cast<uint64_t>(3ULL * gdn_heads) * head_dim * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, gdn_qkv);
            ctx.alloc_buffer(static_cast<uint64_t>(gdn_heads) * head_dim * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, gdn_o);

            VkPipe pipe_gqa, pipe_gdn;
            bool ok_gqa = pipe_gqa.create(ctx, spv::gqa_decode_words, spv::gqa_decode_size, 4, 16);
            bool ok_gdn = pipe_gdn.create(ctx, spv::gated_deltanet_words, spv::gated_deltanet_size, 3, 16);
            if (ok_gqa && ok_gdn && q_buf.buf && k_buf.buf && v_buf.buf && o_buf.buf &&
                gdn_s.buf && gdn_qkv.buf && gdn_o.buf) {
                pipe_gqa.bind_buffers({&q_buf, &k_buf, &v_buf, &o_buf});
                pipe_gdn.bind_buffers({&gdn_s, &gdn_qkv, &gdn_o});

                std::vector<uint32_t> seqs = opts.quick
                    ? std::vector<uint32_t>{512, 2048, 8192, 32768, 65536}
                    : std::vector<uint32_t>{512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
                for (uint32_t seq : seqs) {
                    if (seq > max_seq) {
                        const auto label = std::to_string(seq);
                        record_skip("context", "unavailable." + label, "Context probes at " + label,
                                    "Context length exceeds the device buffer limit", true);
                        continue;
                    }
                    std::vector<double> s_gqa, s_gdn;
                    const int n_it = opts.probe_iters(7, 13);
                    for (int it = -warmup; it < n_it; ++it) {
                        if (it >= 0) flush_l2();
                        double ug = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gqa.pipe);
                            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gqa.layout, 0, 1, &pipe_gqa.dset, 0, nullptr);
                            struct { uint32_t seq_len, nq, nkv, hd; } pc{seq, n_q_heads, n_kv_heads, head_dim};
                            vkCmdPushConstants(c, pipe_gqa.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
                            vkCmdDispatch(c, n_q_heads, 1, 1);
                        }, true);

                        if (it >= 0) flush_l2();
                        double ud = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gdn.pipe);
                            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gdn.layout, 0, 1, &pipe_gdn.dset, 0, nullptr);
                            struct { uint32_t nh, hd; float decay, beta; } pc{gdn_heads, head_dim, 0.98f, 0.15f};
                            vkCmdPushConstants(c, pipe_gdn.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
                            vkCmdDispatch(c, gdn_heads, 1, 1);
                        }, true);

                        if (it >= 0) {
                            s_gqa.push_back(ug);
                            s_gdn.push_back(ud);
                        }
                    }
                    auto ts_gqa = compute_timing_stats(s_gqa, "us");
                    auto ts_gdn = compute_timing_stats(s_gdn, "us");

                    uint64_t gqa_bytes = 2ULL * n_kv_heads * seq * head_dim * 2ULL;
                    BenchmarkEntry eg;
                    eg.id = dev_prefix + ".context.gqa_kv.seq" + std::to_string(seq);
                    eg.suite = "context";
                    eg.name = "GQA KV scan seq=" + std::to_string(seq);
                    eg.backend = BackendKind::Vulkan;
                    eg.device_index = cap.info.index;
                    eg.dtype = "fp16";
                    eg.shape = {{"seq_len", seq}, {"kv_heads", n_kv_heads}, {"q_heads", n_q_heads}, {"head_dim", head_dim}};
                    eg.timing = ts_gqa;

                    uint64_t gdn_bytes = 2ULL * gdn_heads * head_dim * head_dim * 4ULL;
                    BenchmarkEntry ed;
                    ed.id = dev_prefix + ".context.gated_deltanet.seq" + std::to_string(seq);
                    ed.suite = "context";
                    ed.name = "GatedDeltaNet step seq=" + std::to_string(seq);
                    ed.backend = BackendKind::Vulkan;
                    ed.device_index = cap.info.index;
                    ed.dtype = "fp32";
                    ed.shape = {{"seq_len", seq}, {"heads", gdn_heads}, {"head_dim", head_dim}};
                    ed.timing = ts_gdn;
                    record_context_metrics(eg, gqa_bytes, 4.0 * n_q_heads * seq * head_dim,
                                           ed, gdn_bytes, 6.0 * gdn_heads * head_dim * head_dim);
                    report.benchmarks.push_back(std::move(eg));
                    report.benchmarks.push_back(std::move(ed));
                }
            }
            ctx.free_buffer(q_buf);
            ctx.free_buffer(k_buf);
            ctx.free_buffer(v_buf);
            ctx.free_buffer(o_buf);
            ctx.free_buffer(gdn_s);
            ctx.free_buffer(gdn_qkv);
            ctx.free_buffer(gdn_o);
        }

        for (auto& d : report.devices) {
            if (d.backend == BackendKind::Vulkan && d.index == cap.info.index) {
                d.cooperative_matrix = ctx.cap.info.cooperative_matrix;
            }
        }

        ctx.free_buffer(flush_src);
        ctx.free_buffer(flush_dst);
        vkDestroyFence(ctx.dev, fence, nullptr);
    }

    vkDestroyInstance(inst, nullptr);
}

} // namespace inferpeak
