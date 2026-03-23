#include "core/SafetensorsParser.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <algorithm>
#include <cstring>

namespace checkstore {

Result<SafetensorsIndex> SafetensorsParser::parse(const std::string& file_path) {
    // 打开文件
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        return Result<SafetensorsIndex>::Err("Cannot open file: " + file_path);
    }

    // 获取文件大小
    ifs.seekg(0, std::ios::end);
    uint64_t file_size = static_cast<uint64_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);

    // Step 1: 读取前 8 字节 → header_size (uint64 little-endian)
    if (file_size < 8) {
        return Result<SafetensorsIndex>::Err("File too small (< 8 bytes): " + file_path);
    }

    uint8_t size_buf[8];
    ifs.read(reinterpret_cast<char*>(size_buf), 8);
    if (!ifs.good()) {
        return Result<SafetensorsIndex>::Err("Failed to read header size from: " + file_path);
    }

    // little-endian → uint64_t
    uint64_t header_size = 0;
    for (int i = 7; i >= 0; --i) {
        header_size = (header_size << 8) | size_buf[i];
    }

    // 合理性检查
    if (header_size == 0) {
        return Result<SafetensorsIndex>::Err("Header size is 0: " + file_path);
    }
    if (8 + header_size > file_size) {
        return Result<SafetensorsIndex>::Err(
            "Header size (" + std::to_string(header_size) +
            ") exceeds file size (" + std::to_string(file_size) + "): " + file_path);
    }

    // Step 2: 读取 header_size 字节 → JSON 字符串
    std::string header_json(header_size, '\0');
    ifs.read(&header_json[0], static_cast<std::streamsize>(header_size));
    if (!ifs.good()) {
        return Result<SafetensorsIndex>::Err("Failed to read header JSON from: " + file_path);
    }

    // Step 3: 解析 JSON
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(header_json);
    } catch (const nlohmann::json::parse_error& e) {
        return Result<SafetensorsIndex>::Err(
            "Invalid JSON in header: " + std::string(e.what()));
    }

    if (!j.is_object()) {
        return Result<SafetensorsIndex>::Err("Header JSON is not an object");
    }

    // Step 4: 提取 tensor 列表
    uint64_t data_region_start = 8 + header_size;
    std::vector<TensorMeta> tensors;

    for (auto it = j.begin(); it != j.end(); ++it) {
        const std::string& key = it.key();

        // 跳过 "__metadata__" 特殊键
        if (key == "__metadata__") {
            continue;
        }

        const auto& val = it.value();
        if (!val.is_object()) {
            return Result<SafetensorsIndex>::Err(
                "Tensor entry '" + key + "' is not an object");
        }

        TensorMeta meta;
        meta.name = key;

        // dtype
        if (!val.contains("dtype") || !val["dtype"].is_string()) {
            return Result<SafetensorsIndex>::Err(
                "Tensor '" + key + "' missing or invalid 'dtype'");
        }
        meta.dtype = val["dtype"].get<std::string>();

        // shape
        if (!val.contains("shape") || !val["shape"].is_array()) {
            return Result<SafetensorsIndex>::Err(
                "Tensor '" + key + "' missing or invalid 'shape'");
        }
        for (const auto& dim : val["shape"]) {
            meta.shape.push_back(dim.get<int64_t>());
        }

        // data_offsets
        if (!val.contains("data_offsets") || !val["data_offsets"].is_array() ||
            val["data_offsets"].size() != 2) {
            return Result<SafetensorsIndex>::Err(
                "Tensor '" + key + "' missing or invalid 'data_offsets'");
        }
        meta.data_offset_start = val["data_offsets"][0].get<uint64_t>();
        meta.data_offset_end = val["data_offsets"][1].get<uint64_t>();

        // 合理性检查
        if (meta.data_offset_end < meta.data_offset_start) {
            return Result<SafetensorsIndex>::Err(
                "Tensor '" + key + "' has invalid data_offsets: end < start");
        }

        tensors.push_back(std::move(meta));
    }

    // Step 5: 按 data_offset_start 排序
    std::sort(tensors.begin(), tensors.end(),
              [](const TensorMeta& a, const TensorMeta& b) {
                  return a.data_offset_start < b.data_offset_start;
              });

    // 构造结果
    SafetensorsIndex index;
    index.header_size = header_size;
    index.data_region_start = data_region_start;
    index.file_size = file_size;
    index.tensors = std::move(tensors);
    index.raw_header_json = std::move(header_json);

    return Result<SafetensorsIndex>::Ok(std::move(index));
}

} // namespace checkstore
