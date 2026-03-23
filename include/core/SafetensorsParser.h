#ifndef CHECKSTORE_SAFETENSORS_PARSER_H
#define CHECKSTORE_SAFETENSORS_PARSER_H

#include "core/Common.h"
#include <string>
#include <vector>
#include <cstdint>

namespace checkstore {

// 单个 tensor 在 safetensors 文件中的元信息
struct TensorMeta {
    std::string name;              // "model.layers.0.self_attn.q_proj.weight"
    std::string dtype;             // "F16", "BF16", "F32"
    std::vector<int64_t> shape;    // [4096, 4096]
    uint64_t data_offset_start;    // 数据区内起始偏移
    uint64_t data_offset_end;      // 数据区内结束偏移
};

// safetensors 文件的解析结果
struct SafetensorsIndex {
    uint64_t header_size;                 // JSON header 的字节数
    uint64_t data_region_start;           // = 8 + header_size
    uint64_t file_size;
    std::vector<TensorMeta> tensors;      // 按 data_offset_start 排序
    std::string raw_header_json;          // 原始 header JSON
};

class SafetensorsParser {
public:
    // 解析 safetensors 文件 header，只读取前 (8 + header_size) 字节
    static Result<SafetensorsIndex> parse(const std::string& file_path);
};

} // namespace checkstore

#endif // CHECKSTORE_SAFETENSORS_PARSER_H
