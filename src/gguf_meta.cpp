#include "inferpeak/gguf_meta.hpp"
#include "ggml_geometry.hpp"

#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string_view>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace inferpeak {
namespace {
// GGUF key/value types (strings and arrays are variable-length).
constexpr unsigned value_sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

[[noreturn]] void invalid(const std::string& reason) {
    throw std::runtime_error("GGUF: " + reason);
}

uint64_t multiply(uint64_t a, uint64_t b) {
    if (b && a > UINT64_MAX / b) invalid("size overflow");
    return a * b;
}

class Reader {
public:
    explicit Reader(const std::string& path) {
        // A read-only mapping faults in header pages on demand. Skipping a field only advances the cursor.
#ifdef _WIN32
        const int chars = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, nullptr, 0);
        if (!chars) invalid("invalid UTF-8 path");
        std::wstring wide(static_cast<size_t>(chars), L'\0');
        if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, wide.data(), chars)) {
            invalid("cannot convert UTF-8 path");
        }
        const auto file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                      FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) invalid("cannot open " + path);
        LARGE_INTEGER length{};
        HANDLE mapping = nullptr;
        if (GetFileSizeEx(file, &length) && length.QuadPart >= 24 && static_cast<uint64_t>(length.QuadPart) <= SIZE_MAX) {
            size = static_cast<uint64_t>(length.QuadPart);
            mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        }
        CloseHandle(file);
        if (mapping) {
            data = static_cast<const unsigned char*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
            CloseHandle(mapping);
        }
#else
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) invalid("cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) == 0 && st.st_size >= 24 && static_cast<uint64_t>(st.st_size) <= SIZE_MAX) {
            size = static_cast<uint64_t>(st.st_size);
            void* mapped = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (mapped != MAP_FAILED) data = static_cast<const unsigned char*>(mapped);
        }
        close(fd);
#endif
        if (!data) invalid("cannot map header of " + path);
    }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    ~Reader() {
#ifdef _WIN32
        UnmapViewOfFile(data);
#else
        munmap(const_cast<unsigned char*>(data), size);
#endif
    }

    void read_version() {
        if (std::memcmp(take(4), "GGUF", 4) != 0) invalid("bad magic");
        const auto version = number(4);
        big_endian = version == 0x03000000;
        if (version != 2 && version != 3 && !big_endian) invalid("unsupported version");
    }
    uint64_t number(unsigned bytes) {
        const auto* value = take(bytes);
        uint64_t result = 0;
        for (unsigned i = 0; i < bytes; ++i) {
            result = (result << 8) | value[big_endian ? i : bytes - i - 1];
        }
        return result;
    }
    std::string string() {
        const auto length = number(8);
        if (length > 1024 * 1024) invalid("invalid name or value length");
        return std::string(reinterpret_cast<const char*>(take(length)), static_cast<size_t>(length));
    }
    void value(uint64_t type, std::vector<uint64_t>* integers = nullptr) {
        uint64_t count = 1;
        if (type == 9) {
            type = number(4);
            count = number(8);
        }
        if (type >= std::size(value_sizes) || type == 9) invalid("invalid metadata value type");
        if (type == 8) {
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
            if (!big_endian) {
                for (uint64_t i = 0; i < count; ++i) {
                    uint64_t length;
                    std::memcpy(&length, take(8), 8);
                    take(length);
                }
                return;
            }
#endif
            for (uint64_t i = 0; i < count; ++i) take(number(8));
        } else if (integers && type != 6 && type != 12) {
            if (count > size) invalid("invalid metadata array length");
            for (uint64_t i = 0; i < count; ++i) {
                const auto v = number(value_sizes[type]);
                if ((type == 1 || type == 3 || type == 5 || type == 11) &&
                    (v >> (value_sizes[type] * 8 - 1))) invalid("negative model dimension");
                integers->push_back(v);
            }
        } else {
            take(multiply(count, value_sizes[type]));
        }
    }
    uint64_t size = 0;
    uint64_t position() const { return offset; }
private:
    const unsigned char* take(uint64_t bytes) {
        if (bytes > size - offset) invalid("truncated header");
        const auto* start = data + offset;
        offset += bytes;
        return start;
    }
    const unsigned char* data = nullptr;
    uint64_t offset = 0;
    bool big_endian = false;
};

bool model_parameter(std::string_view key) {
    const auto dot = key.find('.');
    if (dot == std::string_view::npos) return false;
    const auto suffix = key.substr(dot + 1);
    return suffix == "block_count" || suffix == "embedding_length" || suffix == "vocab_size" ||
           suffix == "nextn_predict_layers" || suffix == "attention.shared_kv_layers" ||
           suffix == "num_kv_shared_layers" || suffix == "attention.num_kv_shared_layers" ||
           suffix == "attention.sliding_window" || suffix == "attention.sliding_window_pattern" || suffix == "attention.key_length_swa" ||
           suffix == "attention.value_length_swa" || suffix == "head_dim_swa" ||
           suffix == "attention.head_dim_swa" ||
           suffix == "expert_count" || suffix == "expert_used_count" ||
           suffix == "expert_feed_forward_length" || suffix == "expert_shared_feed_forward_length" ||
           suffix == "full_attention_interval" || suffix == "attention.head_count" ||
           suffix == "attention.head_count_kv" || suffix == "attention.key_length" ||
           suffix == "attention.value_length" || suffix == "attention.recurrent_layers" ||
           suffix == "attention.kv_lora_rank" || suffix == "attention.key_length_mla" ||
           suffix == "attention.value_length_mla" ||
           suffix.substr(0, 4) == "ssm.";
}

} // namespace
GgufMeta load_gguf_meta(const std::string& path) {
    Reader reader(path);
    reader.read_version();
    const auto tensor_count = reader.number(8);
    const auto metadata_count = reader.number(8);
    GgufMeta model;
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < metadata_count; ++i) {
        const auto key = reader.string();
        const auto type = reader.number(4);
        if (key == "general.architecture" && type == 8) {
            model.architecture = reader.string();
        } else if (key == "general.alignment" && type == 4) {
            alignment = reader.number(4);
        } else if (key == "split.count" && type == 2) {
            if (reader.number(2) > 1) invalid("split models require a merged GGUF");
        } else {
            reader.value(type, model_parameter(key) ? &model.parameters[key] : nullptr);
        }
    }
    if (model.architecture.empty() || !tensor_count) invalid("expected a model with tensors");
    if (!alignment || (alignment & (alignment - 1))) invalid("invalid tensor alignment");

    uint64_t data_extent = 0;
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GgufTensor tensor;
        tensor.name = reader.string();
        const auto rank = reader.number(4);
        if (!rank || rank > 4) invalid("invalid tensor rank for " + tensor.name);
        for (uint64_t d = 0; d < rank; ++d) tensor.dimensions.push_back(reader.number(8));
        const auto id = reader.number(4);
        const auto type = ggml_type(id);
        if (!type.name) {
            invalid("unsupported GGML type " + std::to_string(id) + " for " + tensor.name);
        }
        tensor.type = type.name;
        if (tensor.dimensions.front() % type.block) invalid("partial GGML block for " + tensor.name);
        tensor.bytes = multiply(tensor.dimensions.front() / type.block, type.bytes);
        for (size_t d = 1; d < rank; ++d) tensor.bytes = multiply(tensor.bytes, tensor.dimensions[d]);
        const auto offset = reader.number(8);
        if (!tensor.bytes || offset % alignment || tensor.bytes > UINT64_MAX - offset ||
            tensor.bytes > UINT64_MAX - model.weight_bytes) invalid("invalid tensor extent for " + tensor.name);
        const auto end = offset + tensor.bytes;
        if (end > data_extent) data_extent = end;
        model.weight_bytes += tensor.bytes;
        model.bytes_by_type[tensor.type] += tensor.bytes;
        model.tensors.push_back(std::move(tensor));
    }
    const auto table_end = reader.position();
    const auto padding = (alignment - table_end % alignment) % alignment;
    const auto remaining = reader.size - table_end;
    if (padding > remaining || data_extent > remaining - padding) invalid("truncated tensor data");
    return model;
}

} // namespace inferpeak
