#include "inferpeak/backend.hpp"
#include "inferpeak/stats.hpp"
#include "embedded_shaders.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace inferpeak {
namespace {

using Clock = std::chrono::steady_clock;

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
    uint32_t compute_queue_family = 0;
    uint32_t transfer_queue_family = 0;
    float timestamp_period_ns = 1.0f;
    uint64_t max_storage_buffer_range = 128ULL * 1024 * 1024;
    uint64_t device_local_bytes = 0;
    bool has_coop_matrix_ext = false;
    bool has_coop_fp16_16x16x16 = false;
    bool has_16bit_storage = false;
    bool has_8bit_storage = false;
    bool has_float16_int8 = false;
    bool has_subgroup_arith = false;
    bool has_vulkan_memory_model = false;
    bool has_vulkan_memory_model_dev_scope = false;
};

VkInstance create_vk_instance() {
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
    return inst;
}

std::vector<VkPhysicalCapability> enumerate_vk_caps(VkInstance inst) {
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
        cap.has_float16_int8 = has_ext(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) || (p.apiVersion >= VK_API_VERSION_1_2);
        cap.has_subgroup_arith = (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{};
        coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        VkPhysicalDevice16BitStorageFeatures f16s_feat{};
        f16s_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        f16s_feat.pNext = cap.has_coop_matrix_ext ? &coop_feat : nullptr;
        VkPhysicalDeviceVulkan12Features vk12_feat{};
        vk12_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12_feat.pNext = &f16s_feat;
        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.pNext = &vk12_feat;
        vkGetPhysicalDeviceFeatures2(pd, &feat2);

        cap.has_16bit_storage = cap.has_16bit_storage && f16s_feat.storageBuffer16BitAccess;
        cap.has_8bit_storage = cap.has_8bit_storage && vk12_feat.storageBuffer8BitAccess;
        cap.has_float16_int8 = cap.has_float16_int8 && vk12_feat.shaderFloat16;
        cap.has_vulkan_memory_model = (vk12_feat.vulkanMemoryModel == VK_TRUE);
        cap.has_vulkan_memory_model_dev_scope = (vk12_feat.vulkanMemoryModelDeviceScope == VK_TRUE);

        std::string coop_summary;
        if (cap.has_coop_matrix_ext && coop_feat.cooperativeMatrix && pfn_coop_props) {
            uint32_t cm_count = 0;
            if (pfn_coop_props(pd, &cm_count, nullptr) == VK_SUCCESS && cm_count > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> cms(cm_count);
                for (auto& c : cms) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (pfn_coop_props(pd, &cm_count, cms.data()) == VK_SUCCESS) {
                    std::ostringstream oss;
                    int shown = 0;
                    for (const auto& c : cms) {
                        if (c.MSize == 16 && c.NSize == 16 && c.KSize == 16 &&
                            c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            (c.CType == VK_COMPONENT_TYPE_FLOAT16_KHR || c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR) &&
                            c.scope == VK_SCOPE_SUBGROUP_KHR) {
                            if (c.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR) {
                                cap.has_coop_fp16_16x16x16 = true;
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
        bool found_compute = false;
        bool found_transfer = false;
        for (uint32_t q = 0; q < qf_count; ++q) {
            if ((qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) && !found_compute) {
                cap.compute_queue_family = q;
                found_compute = true;
                cap.info.timestamp_supported = (qfs[q].timestampValidBits > 0) && (p.limits.timestampPeriod > 0.0f);
            }
            if ((qfs[q].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qfs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                cap.transfer_queue_family = q;
                found_transfer = true;
            }
        }
        if (!found_transfer) cap.transfer_queue_family = cap.compute_queue_family;

        cap.info.index = static_cast<int>(idx);
        cap.info.name = p.deviceName;
        cap.info.backend = BackendKind::Vulkan;
        cap.info.vendor = vendor_name_from_id(p.vendorID);
        cap.info.driver_version = std::string(drv_props.driverInfo[0] ? drv_props.driverInfo : fmt_vk_version(p.driverVersion));
        cap.info.runtime_version = "Vulkan " + fmt_vk_version(p.apiVersion);
        cap.info.compute_capability = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? "Discrete" : "Integrated";
        cap.info.vram_total_mb = static_cast<double>(dev_local) / (1024.0 * 1024.0);
        cap.info.l2_cache_bytes = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? (32ULL * 1024 * 1024) : (4ULL * 1024 * 1024);
        cap.info.subgroup_size = static_cast<int>(sg_props.subgroupSize);
        cap.info.cooperative_matrix = cap.has_coop_matrix_ext && coop_feat.cooperativeMatrix;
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
        cap = c;
        vkGetPhysicalDeviceMemoryProperties(c.phys, &mem_props);

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = c.compute_queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        std::vector<const char*> exts;
        if (c.has_coop_matrix_ext) exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{};
        coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        coop_feat.cooperativeMatrix = c.has_coop_fp16_16x16x16 ? VK_TRUE : VK_FALSE;

        VkPhysicalDeviceVulkan12Features vk12{};
        vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12.storageBuffer8BitAccess = c.has_8bit_storage ? VK_TRUE : VK_FALSE;
        vk12.shaderFloat16 = c.has_float16_int8 ? VK_TRUE : VK_FALSE;
        vk12.vulkanMemoryModel = c.has_vulkan_memory_model ? VK_TRUE : VK_FALSE;
        vk12.vulkanMemoryModelDeviceScope = c.has_vulkan_memory_model_dev_scope ? VK_TRUE : VK_FALSE;
        vk12.pNext = c.has_coop_matrix_ext ? &coop_feat : nullptr;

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
            cap.has_coop_fp16_16x16x16 = false;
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

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid = 0) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) &&
                ((mem_props.memoryTypes[i].propertyFlags & req) == req) &&
                ((mem_props.memoryTypes[i].propertyFlags & avoid) == 0)) {
                return i;
            }
        }
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req)) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool alloc_buffer(uint64_t size, VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_flags, VkBuf& out, bool map = false) {
        out = {};
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = std::max<uint64_t>(size, 64);
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        uint32_t mt = find_mem_type(mr.memoryTypeBits, mem_flags);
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
        vkBindBufferMemory(dev, out.buf, out.mem, 0);
        out.size = size;
        if (map) {
            if (vkMapMemory(dev, out.mem, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS) {
                out.mapped = nullptr;
            }
        }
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

    bool create(VkContext& ctx, const uint32_t* words, size_t size_bytes, uint32_t num_buffers, uint32_t push_bytes) {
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
double submit_and_time_us(VkContext& ctx, VkCommandBuffer cmd, VkFence fence, RecordFn&& record_fn, bool prefer_timestamp = true) {
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return -1.0;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1.0;

    bool use_ts = prefer_timestamp && (ctx.query_pool != VK_NULL_HANDLE);
    if (use_ts) {
        vkCmdResetQueryPool(cmd, ctx.query_pool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, ctx.query_pool, 0);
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
            if (ts[1] > ts[0]) {
                double gpu_us = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx.cap.timestamp_period_ns) * 1e-3;
                return gpu_us;
            }
        }
    }
    return host_us;
}

} // namespace

std::vector<DeviceInfo> discover_vulkan_devices() {
    VkInstance inst = create_vk_instance();
    if (!inst) return {};
    auto caps = enumerate_vk_caps(inst);
    std::vector<DeviceInfo> res;
    res.reserve(caps.size());
    for (const auto& c : caps) res.push_back(c.info);
    vkDestroyInstance(inst, nullptr);
    return res;
}

void run_vulkan_benchmarks(const RunOptions& opts, const NvmlSession& nvml, RunReport& report) {
    VkInstance inst = create_vk_instance();
    if (!inst) return;
    auto caps = enumerate_vk_caps(inst);

    const int warmup = opts.warmup_iters;
    const int iters = opts.measured_iters;

    for (const auto& cap : caps) {
        if (opts.vulkan_device_filter >= 0 && cap.info.index != opts.vulkan_device_filter) {
            continue;
        }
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
        ctx.alloc_buffer(flush_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, flush_src);
        ctx.alloc_buffer(flush_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, flush_dst);
        VkPipe pipe_copy;
        bool has_copy = pipe_copy.create(ctx, spv::copy_vec4_words, spv::copy_vec4_size, 2, 8);
        if (has_copy && flush_src.buf && flush_dst.buf) pipe_copy.bind_buffers({&flush_src, &flush_dst});

        auto flush_l2 = [&]() {
            if (!has_copy || !flush_src.buf || !flush_dst.buf) return;
            submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_copy.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_copy.layout, 0, 1, &pipe_copy.dset, 0, nullptr);
                struct { uint32_t count_vec4; uint32_t pattern; } pc{static_cast<uint32_t>(flush_bytes / 16), 0x12345678u};
                vkCmdPushConstants(c, pipe_copy.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                uint32_t wg = std::min<uint32_t>(4096u, (pc.count_vec4 + 255u) / 256u);
                vkCmdDispatch(c, std::max(1u, wg), 1, 1);
            }, false);
        };

        RooflineDiagnostic roof;
        roof.backend = BackendKind::Vulkan;
        roof.device_index = cap.info.index;
        roof.device_name = cap.info.name;

        double measured_peak_bw = 0.0;
        double measured_peak_fp16 = 0.0;
        double measured_peak_fp32 = 0.0;
        std::string dev_prefix = "vk" + std::to_string(cap.info.index);
        auto record_skip = [&](const char* suite, const std::string& suffix, const std::string& name,
                               const char* reason, bool expected) {
            BenchmarkEntry e;
            e.id = dev_prefix + "." + suite + "." + suffix;
            e.suite = suite;
            e.name = name;
            e.backend = BackendKind::Vulkan;
            e.device_index = cap.info.index;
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

        // (a) Transfer ladder (4KB -> up to 512MB clamped safely)
        if (opts.suite_transfer) {
            uint64_t cap_transfer = std::min<uint64_t>(512ULL * 1024 * 1024, max_safe_alloc);
            if (opts.quick) cap_transfer = std::min<uint64_t>(cap_transfer, 256ULL * 1024 * 1024);
            std::vector<uint64_t> sizes = {
                4ULL * 1024, 16ULL * 1024, 64ULL * 1024, 256ULL * 1024,
                1024ULL * 1024, 4ULL * 1024 * 1024, 16ULL * 1024 * 1024,
                64ULL * 1024 * 1024, 256ULL * 1024 * 1024, 512ULL * 1024 * 1024
            };
            VkBuf stage, dev_a, dev_b;
            ctx.alloc_buffer(cap_transfer,
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             stage, true);
            ctx.alloc_buffer(cap_transfer,
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                             dev_a);
            ctx.alloc_buffer(cap_transfer,
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                             dev_b);
            const bool buffers_ready = stage.mapped && dev_a.buf && dev_b.buf;
            if (buffers_ready) std::memset(stage.mapped, 0x3C, cap_transfer);

            std::vector<std::pair<uint64_t, double>> h2d_fit;
            if (opts.quick) sizes.pop_back();
            for (uint64_t sz : sizes) {
                if (sz > cap_transfer || !buffers_ready) {
                    BenchmarkEntry e;
                    e.id = dev_prefix + ".transfer.unavailable." + format_bytes_label(sz);
                    e.suite = "transfer";
                    e.name = "Transfer probes " + format_bytes_label(sz);
                    e.backend = BackendKind::Vulkan;
                    e.device_index = cap.info.index;
                    e.shape["bytes"] = static_cast<int64_t>(sz);
                    e.status = "skip";
                    e.expected_skip = sz > cap_transfer;
                    e.notes = e.expected_skip ? "Transfer size exceeds the device buffer limit"
                                              : "Could not allocate or map Vulkan transfer buffers";
                    report.benchmarks.push_back(std::move(e));
                    continue;
                }
                std::vector<double> s_h2d, s_d2h, s_d2d, s_bidir;
                for (int it = -warmup; it < iters; ++it) {
                    double us_h2d = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                        VkBufferCopy region{0, 0, sz};
                        vkCmdCopyBuffer(c, stage.buf, dev_a.buf, 1, &region);
                    }, false);
                    double us_d2h = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                        VkBufferCopy region{0, 0, sz};
                        vkCmdCopyBuffer(c, dev_a.buf, stage.buf, 1, &region);
                    }, false);
                    double us_d2d = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                        VkBufferCopy region{0, 0, sz};
                        vkCmdCopyBuffer(c, dev_a.buf, dev_b.buf, 1, &region);
                    }, true);
                    double us_bi = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                        VkBufferCopy r1{0, 0, sz / 2};
                        VkBufferCopy r2{sz / 2, sz / 2, sz / 2};
                        vkCmdCopyBuffer(c, stage.buf, dev_a.buf, 1, &r1);
                        vkCmdCopyBuffer(c, dev_b.buf, stage.buf, 1, &r2);
                    }, false);
                    if (it >= 0) {
                        s_h2d.push_back(us_h2d);
                        s_d2h.push_back(us_d2h);
                        s_d2d.push_back(us_d2d);
                        s_bidir.push_back(us_bi);
                    }
                }
                auto add_xfer = [&](const char* kind, const char* label, const std::vector<double>& smp, uint64_t bytes_traffic, bool record_bw) {
                    auto ts = compute_timing_stats(smp, "us");
                    add_nvml_sample(ts);
                    double bw = ts.median > 0.0 ? static_cast<double>(bytes_traffic) / (ts.median * 1000.0) : 0.0;
                    if (record_bw) measured_peak_bw = std::max(measured_peak_bw, bw);
                    BenchmarkEntry e;
                    e.id = dev_prefix + ".transfer." + kind + "." + format_bytes_label(sz);
                    e.suite = "transfer";
                    e.name = std::string(label) + " " + format_bytes_label(sz);
                    e.backend = BackendKind::Vulkan;
                    e.device_index = cap.info.index;
                    e.dtype = "bytes";
                    e.shape["bytes"] = static_cast<int64_t>(sz);
                    e.timing = ts;
                    e.metrics.achieved_bandwidth_gbps = bw;
                    e.metrics.bottleneck = (sz < 256ULL * 1024) ? BottleneckKind::LaunchBound : BottleneckKind::BandwidthBound;
                    report.benchmarks.push_back(std::move(e));
                    return ts.median;
                };
                double med_h2d = add_xfer("h2d_stage", "Stage H2D", s_h2d, sz, false);
                if (med_h2d > 0.0) h2d_fit.push_back({sz, med_h2d});
                add_xfer("d2h_stage", "Stage D2H", s_d2h, sz, false);
                add_xfer("vram_d2d", "VRAM D2D", s_d2d, sz * 2ULL, sz >= 64ULL * 1024 * 1024 || sz == cap_transfer);
                add_xfer("bidir", "Bidir H2D+D2H", s_bidir, sz, false);
            }
            auto [t0_us, asymp_bw] = fit_transfer_model(h2d_fit);
            roof.dma_startup_latency_us = t0_us;
            roof.dma_asymp_bw_gbps = asymp_bw;

            ctx.free_buffer(stage);
            ctx.free_buffer(dev_a);
            ctx.free_buffer(dev_b);
        }

        // (b) Cache & memory hierarchy ladder
        if (opts.suite_cache) {
            uint64_t max_ws = std::min<uint64_t>(256ULL * 1024 * 1024, max_safe_alloc);
            VkBuf ws_buf, sink_buf;
            ctx.alloc_buffer(max_ws, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, ws_buf);
            ctx.alloc_buffer(4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, sink_buf);
            VkPipe pipe_cache;
            if (ws_buf.buf && sink_buf.buf && pipe_cache.create(ctx, spv::cache_ladder_words, spv::cache_ladder_size, 2, 8)) {
                pipe_cache.bind_buffers({&ws_buf, &sink_buf});
                const std::vector<uint64_t> ws_sizes = {
                    4ULL * 1024, 16ULL * 1024, 64ULL * 1024, 256ULL * 1024,
                    1024ULL * 1024, 4ULL * 1024 * 1024, 16ULL * 1024 * 1024,
                    64ULL * 1024 * 1024, 256ULL * 1024 * 1024
                };
                for (uint64_t ws : ws_sizes) {
                    if (ws > max_ws) {
                        const auto label = format_bytes_label(ws);
                        record_skip("cache", "read." + label, "Cache ladder " + label,
                                    "Working set exceeds the device buffer limit", true);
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
                    double bw = static_cast<double>(ws * repeats) / (ts.median * 1000.0);
                    if (ws >= 128ULL * 1024 * 1024 || (max_ws < 128ULL * 1024 * 1024 && ws >= 64ULL * 1024 * 1024)) {
                        measured_peak_bw = std::max(measured_peak_bw, bw);
                    }

                    BenchmarkEntry e;
                    e.id = dev_prefix + ".cache.read." + format_bytes_label(ws);
                    e.suite = "cache";
                    e.name = "Cache ladder " + format_bytes_label(ws);
                    e.backend = BackendKind::Vulkan;
                    e.device_index = cap.info.index;
                    e.dtype = "uint4";
                    e.shape["working_set_bytes"] = static_cast<int64_t>(ws);
                    e.timing = ts;
                    e.metrics.achieved_bandwidth_gbps = bw;
                    e.metrics.bottleneck = BottleneckKind::BandwidthBound;
                    report.benchmarks.push_back(std::move(e));
                }
            }
            ctx.free_buffer(ws_buf);
            ctx.free_buffer(sink_buf);
        }

        // (c) Launch & submission floor: single submit vs single-cmdbuf 500 dispatches + barriers
        if (opts.suite_launch) {
            VkBuf noop_buf;
            ctx.alloc_buffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, noop_buf);
            VkPipe pipe_noop;
            if (noop_buf.buf && pipe_noop.create(ctx, spv::noop_words, spv::noop_size, 1, 4)) {
                pipe_noop.bind_buffers({&noop_buf});
                const int N_DISPATCH = 500;
                std::vector<double> s_single, s_nobar, s_bar;
                for (int it = -warmup; it < iters; ++it) {
                    double u1 = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_noop.pipe);
                        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_noop.layout, 0, 1, &pipe_noop.dset, 0, nullptr);
                        uint32_t flag = 0;
                        vkCmdPushConstants(c, pipe_noop.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &flag);
                        vkCmdDispatch(c, 1, 1, 1);
                    }, false);

                    // Single command buffer 500 dispatches (host wall-clock per dispatch)
                    vkResetCommandBuffer(cmd, 0);
                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                    vkBeginCommandBuffer(cmd, &bi);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_noop.pipe);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_noop.layout, 0, 1, &pipe_noop.dset, 0, nullptr);
                    uint32_t flag = 0;
                    vkCmdPushConstants(cmd, pipe_noop.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &flag);
                    for (int d = 0; d < N_DISPATCH; ++d) vkCmdDispatch(cmd, 1, 1, 1);
                    vkEndCommandBuffer(cmd);
                    vkResetFences(ctx.dev, 1, &fence);
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr};
                    auto t0 = Clock::now();
                    vkQueueSubmit(ctx.queue, 1, &si, fence);
                    vkWaitForFences(ctx.dev, 1, &fence, VK_TRUE, UINT64_MAX);
                    double u_nobar = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / N_DISPATCH;

                    // Single command buffer 500 dispatches WITH pipeline memory barriers
                    vkResetCommandBuffer(cmd, 0);
                    vkBeginCommandBuffer(cmd, &bi);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_noop.pipe);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_noop.layout, 0, 1, &pipe_noop.dset, 0, nullptr);
                    vkCmdPushConstants(cmd, pipe_noop.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &flag);
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                    for (int d = 0; d < N_DISPATCH; ++d) {
                        vkCmdDispatch(cmd, 1, 1, 1);
                        if (d + 1 < N_DISPATCH) {
                            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 0, 1, &mb, 0, nullptr, 0, nullptr);
                        }
                    }
                    vkEndCommandBuffer(cmd);
                    vkResetFences(ctx.dev, 1, &fence);
                    auto b0 = Clock::now();
                    vkQueueSubmit(ctx.queue, 1, &si, fence);
                    vkWaitForFences(ctx.dev, 1, &fence, VK_TRUE, UINT64_MAX);
                    double u_bar = std::chrono::duration<double, std::micro>(Clock::now() - b0).count() / N_DISPATCH;

                    if (it >= 0) {
                        s_single.push_back(u1);
                        s_nobar.push_back(u_nobar);
                        s_bar.push_back(u_bar);
                    }
                }
                auto ts1 = compute_timing_stats(s_single, "us");
                auto ts_nb = compute_timing_stats(s_nobar, "us");
                auto ts_b = compute_timing_stats(s_bar, "us");
                roof.launch_floor_us = ts1.median;
                roof.graph_replay_us = ts_b.median;

                BenchmarkEntry e1;
                e1.id = dev_prefix + ".launch.single_submit";
                e1.suite = "launch";
                e1.name = "Single QueueSubmit+Fence";
                e1.backend = BackendKind::Vulkan;
                e1.device_index = cap.info.index;
                e1.dtype = "none";
                e1.timing = ts1;
                e1.metrics.bottleneck = BottleneckKind::LaunchBound;
                report.benchmarks.push_back(std::move(e1));

                BenchmarkEntry e2;
                e2.id = dev_prefix + ".launch.cmdbuf_500_nobarrier";
                e2.suite = "launch";
                e2.name = "SingleCmdBuf 500x (no barrier)";
                e2.backend = BackendKind::Vulkan;
                e2.device_index = cap.info.index;
                e2.dtype = "none";
                e2.timing = ts_nb;
                e2.metrics.speedup_vs_baseline = ts1.median / std::max(1e-6, ts_nb.median);
                e2.metrics.baseline_id = dev_prefix + ".launch.single_submit";
                e2.metrics.bottleneck = BottleneckKind::LaunchBound;
                report.benchmarks.push_back(std::move(e2));

                BenchmarkEntry e3;
                e3.id = dev_prefix + ".launch.cmdbuf_500_barrier";
                e3.suite = "launch";
                e3.name = "SingleCmdBuf 500x + barriers";
                e3.backend = BackendKind::Vulkan;
                e3.device_index = cap.info.index;
                e3.dtype = "none";
                e3.timing = ts_b;
                e3.metrics.speedup_vs_baseline = ts1.median / std::max(1e-6, ts_b.median);
                e3.metrics.baseline_id = dev_prefix + ".launch.single_submit";
                e3.metrics.bottleneck = BottleneckKind::LaunchBound;
                report.benchmarks.push_back(std::move(e3));
            }
            ctx.free_buffer(noop_buf);
        }

        // (d) LLM/DiT Matrix suite: Prefill GEMM + Decode GEMV
        if (opts.suite_gemm) {
            struct GemmCfg { uint32_t M, N, K; const char* tag; };
            std::vector<GemmCfg> gemms = {
                {128, 2048, 2048, "128x2048x2048"},
                {512, 2048, 2048, "512x2048x2048"},
                {2048, 2048, 2048, "2048x2048x2048"}
            };
            if (cap.info.compute_capability == "Discrete" && !opts.quick) {
                gemms.push_back({512, 4096, 4096, "512x4096x4096"});
                gemms.push_back({2048, 4096, 4096, "2048x4096x4096"});
            }

            uint32_t maxM = 2048, maxN = 4096, maxK = 4096;
            uint64_t a_bytes = static_cast<uint64_t>(maxM) * maxK * 4;
            uint64_t b_bytes = static_cast<uint64_t>(maxK) * maxN * 4;
            uint64_t c_bytes = static_cast<uint64_t>(maxM) * maxN * 4;
            // Clamp for integrated GPU memory limits
            if (a_bytes + b_bytes + c_bytes > max_safe_alloc * 2) {
                maxN = 2048; maxK = 2048;
                a_bytes = static_cast<uint64_t>(maxM) * maxK * 4;
                b_bytes = static_cast<uint64_t>(maxK) * maxN * 4;
                c_bytes = static_cast<uint64_t>(maxM) * maxN * 4;
            }
            VkBuf matA, matB, matC;
            ctx.alloc_buffer(a_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, matA);
            ctx.alloc_buffer(b_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, matB);
            ctx.alloc_buffer(c_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, matC);

            VkPipe pipe_fp32, pipe_fp16_fb, pipe_fp16_coop;
            const bool matrices_ready = matA.buf && matB.buf && matC.buf;
            bool has_fp32 = matrices_ready && pipe_fp32.create(ctx, spv::gemm_fp32_words, spv::gemm_fp32_size, 3, 12);
            if (has_fp32) pipe_fp32.bind_buffers({&matA, &matB, &matC});

            bool use_coop = false;
            // Cooperative matrix shader targets 32-wide subgroups (4 subgroups per 32x32 CTA) on discrete GPUs.
            if (matrices_ready && cap.has_coop_fp16_16x16x16 && cap.info.subgroup_size == 32 &&
                cap.info.compute_capability == "Discrete") {
                if (pipe_fp16_coop.create(ctx, spv::gemm_coop_fp16_words, spv::gemm_coop_fp16_size, 3, 12)) {
                    pipe_fp16_coop.bind_buffers({&matA, &matB, &matC});
                    use_coop = true;
                }
            }
            bool has_fp16_fb = false;
            if (matrices_ready && !use_coop && cap.has_16bit_storage && cap.has_float16_int8) {
                has_fp16_fb = pipe_fp16_fb.create(ctx, spv::gemm_fp16_fallback_words, spv::gemm_fp16_fallback_size, 3, 12);
                if (has_fp16_fb) pipe_fp16_fb.bind_buffers({&matA, &matB, &matC});
            }

            for (const auto& cfg : gemms) {
                const bool fits = cfg.N <= maxN && cfg.K <= maxK;
                if (!fits || !has_fp32) {
                    record_skip("gemm", std::string("fp32.") + cfg.tag, std::string("GEMM FP32 ") + cfg.tag,
                                !fits ? "GEMM shape exceeds the device buffer limit" :
                                matrices_ready ? "Could not create the FP32 GEMM pipeline" : "Could not allocate GEMM buffers",
                                !fits);
                }
                if (!fits || (!use_coop && !has_fp16_fb)) {
                    const bool unsupported = !cap.has_16bit_storage || !cap.has_float16_int8;
                    record_skip("gemm", std::string("fp16.") + cfg.tag, std::string("GEMM FP16 ") + cfg.tag,
                                !fits ? "GEMM shape exceeds the device buffer limit" :
                                unsupported ? "Device lacks FP16 shader or storage support" :
                                matrices_ready ? "Could not create the FP16 GEMM pipeline" : "Could not allocate GEMM buffers",
                                !fits || unsupported);
                }
                if (!fits) continue;
                const int n_it = opts.probe_iters(7, 15);

                if (has_fp32) {
                    std::vector<double> smp;
                    for (int it = -warmup; it < n_it; ++it) {
                        if (it >= 0) flush_l2();
                        double us = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_fp32.pipe);
                            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_fp32.layout, 0, 1, &pipe_fp32.dset, 0, nullptr);
                            struct { uint32_t M, N, K; } pc{cfg.M, cfg.N, cfg.K};
                            vkCmdPushConstants(c, pipe_fp32.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, &pc);
                            vkCmdDispatch(c, (cfg.N + 15u) / 16u, (cfg.M + 15u) / 16u, 1);
                        }, true);
                        if (it >= 0) smp.push_back(us);
                    }
                    auto ts = compute_timing_stats(smp, "us");
                    add_nvml_sample(ts);
                    double flops = 2.0 * cfg.M * cfg.N * cfg.K;
                    double bytes = 4.0 * (static_cast<double>(cfg.M) * cfg.K + static_cast<double>(cfg.K) * cfg.N + static_cast<double>(cfg.M) * cfg.N);
                    double tf = ts.median > 0.0 ? flops / (ts.median * 1e6) : 0.0;
                    measured_peak_fp32 = std::max(measured_peak_fp32, tf);
                    BenchmarkEntry e;
                    e.id = dev_prefix + ".gemm.fp32." + cfg.tag;
                    e.suite = "gemm";
                    e.name = std::string("GEMM FP32 ") + cfg.tag;
                    e.backend = BackendKind::Vulkan;
                    e.device_index = cap.info.index;
                    e.dtype = "fp32";
                    e.shape = {{"M", cfg.M}, {"N", cfg.N}, {"K", cfg.K}};
                    e.timing = ts;
                    e.metrics.achieved_tflops = tf;
                    e.metrics.arithmetic_intensity_flops_per_byte = flops / bytes;
                    e.metrics.bottleneck = BottleneckKind::ComputeBound;
                    report.benchmarks.push_back(std::move(e));
                }

                if (use_coop || has_fp16_fb) {
                    VkPipe& p16 = use_coop ? pipe_fp16_coop : pipe_fp16_fb;
                    std::vector<double> smp;
                    for (int it = -warmup; it < n_it; ++it) {
                        if (it >= 0) flush_l2();
                        double us = submit_and_time_us(ctx, cmd, fence, [&](VkCommandBuffer c) {
                            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p16.pipe);
                            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, p16.layout, 0, 1, &p16.dset, 0, nullptr);
                            struct { uint32_t M, N, K; } pc{cfg.M, cfg.N, cfg.K};
                            vkCmdPushConstants(c, p16.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, &pc);
                            if (use_coop) {
                                vkCmdDispatch(c, (cfg.N + 31u) / 32u, (cfg.M + 31u) / 32u, 1);
                            } else {
                                vkCmdDispatch(c, (cfg.N + 15u) / 16u, (cfg.M + 15u) / 16u, 1);
                            }
                        }, true);
                        if (it >= 0) smp.push_back(us);
                    }
                    auto ts = compute_timing_stats(smp, "us");
                    add_nvml_sample(ts);
                    double flops = 2.0 * cfg.M * cfg.N * cfg.K;
                    double bytes = 2.0 * (static_cast<double>(cfg.M) * cfg.K + static_cast<double>(cfg.K) * cfg.N + static_cast<double>(cfg.M) * cfg.N);
                    double tf = ts.median > 0.0 ? flops / (ts.median * 1e6) : 0.0;
                    if (use_coop) measured_peak_fp16 = std::max(measured_peak_fp16, tf);
                    BenchmarkEntry e;
                    e.id = dev_prefix + ".gemm.fp16." + cfg.tag;
                    e.suite = "gemm";
                    e.name = std::string(use_coop ? "GEMM FP16(Coop) " : "GEMM FP16(Fallback) ") + cfg.tag;
                    e.backend = BackendKind::Vulkan;
                    e.device_index = cap.info.index;
                    e.dtype = "fp16";
                    if (use_coop) e.metrics.extra_strings["compute_path"] = "tensor_core";
                    e.shape = {{"M", cfg.M}, {"N", cfg.N}, {"K", cfg.K}};
                    e.timing = ts;
                    e.metrics.achieved_tflops = tf;
                    e.metrics.arithmetic_intensity_flops_per_byte = flops / bytes;
                    e.metrics.bottleneck = BottleneckKind::ComputeBound;
                    e.notes = use_coop ? "VK_KHR_cooperative_matrix 16x16x16" : "Fallback shared-mem FP16 GEMM";
                    report.benchmarks.push_back(std::move(e));
                }
            }
            ctx.free_buffer(matA);
            ctx.free_buffer(matB);
            ctx.free_buffer(matC);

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
                                if (measured_peak_bw > 0.0) e.metrics.theoretical_ceiling_pct = 100.0 * bw / measured_peak_bw;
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
                    eg.metrics.achieved_bandwidth_gbps = static_cast<double>(gqa_bytes) / (ts_gqa.median * 1000.0);
                    eg.metrics.arithmetic_intensity_flops_per_byte = (4.0 * n_q_heads * seq * head_dim) / static_cast<double>(gqa_bytes);
                    eg.metrics.bottleneck = BottleneckKind::BandwidthBound;
                    report.benchmarks.push_back(std::move(eg));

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
                    ed.metrics.achieved_bandwidth_gbps = static_cast<double>(gdn_bytes) / (ts_gdn.median * 1000.0);
                    ed.metrics.arithmetic_intensity_flops_per_byte = (6.0 * gdn_heads * head_dim * head_dim) / static_cast<double>(gdn_bytes);
                    ed.metrics.speedup_vs_baseline = ts_gqa.median / std::max(1e-6, ts_gdn.median);
                    ed.metrics.baseline_id = dev_prefix + ".context.gqa_kv.seq" + std::to_string(seq);
                    ed.metrics.bottleneck = BottleneckKind::BandwidthBound;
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

        roof.measured_peak_bw_gbps = measured_peak_bw;
        roof.measured_peak_tflops_fp16 = measured_peak_fp16;
        roof.measured_peak_tflops_fp32 = measured_peak_fp32;
        if (measured_peak_bw > 0.0) {
            roof.ridge_point_fp16 = (measured_peak_fp16 * 1000.0) / measured_peak_bw;
            roof.ridge_point_fp32 = (measured_peak_fp32 * 1000.0) / measured_peak_bw;
        }
        report.rooflines.push_back(std::move(roof));
        for (auto& d : report.devices) {
            if (d.backend == BackendKind::Vulkan && d.index == cap.info.index) {
                d.peak_bandwidth_gbps = measured_peak_bw;
                d.peak_tflops_fp16 = measured_peak_fp16;
                d.peak_tflops_fp32 = measured_peak_fp32;
            }
        }

        ctx.free_buffer(flush_src);
        ctx.free_buffer(flush_dst);
        vkDestroyFence(ctx.dev, fence, nullptr);
    }

    vkDestroyInstance(inst, nullptr);
}

} // namespace inferpeak
