#ifndef CHECKSTORE_RECIPE_H
#define CHECKSTORE_RECIPE_H

#include "core/Common.h"
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include <cstdint>

namespace checkstore {

// ── Chunk 来源 ─────────────────────────────────────────────
struct ChunkSource {
    enum class Type { BLOB, REF };
    Type type;

    // type == BLOB
    std::string blob_id;              // "sha256:<hex>"

    // type == REF
    std::string ref_model;
    std::string ref_tag;
    std::string ref_relative_path;
    std::string ref_tensor_name;      // 按 tensor 名称定位
    int         ref_sub_index = 0;
};

// ── 单个 Chunk 的描述 ──────────────────────────────────────
struct ChunkInfo {
    std::string chunk_type;           // "header" | "tensor"
    std::string tensor_name;          // tensor 类型时有值，header 类型为空
    std::string dtype;                // tensor 的数据类型（header 无）
    std::vector<int64_t> shape;       // tensor 的维度（header 无）
    int         sub_index = 0;        // 超大 tensor 二级切分的片段序号
    uint64_t    file_offset = 0;      // 在原始文件中的字节偏移
    uint64_t    length = 0;           // 字节长度
    ChunkSource source;
    std::string compression;          // "identity" | "zipnn" | "xor-delta" | ...
};

// ── 单个文件的 Recipe 条目 ─────────────────────────────────
struct FileRecipeEntry {
    std::string              relative_path;
    uint64_t                 original_size = 0;
    std::string              original_md5;
    uint64_t                 header_size = 0;       // safetensors header 大小
    std::vector<ChunkInfo>   chunks;
};

// ── 整个 Checkpoint 的 Recipe ──────────────────────────────
struct Recipe {
    std::string                   model;
    std::string                   tag;
    std::string                   created_at;
    CheckpointStatus              status = CheckpointStatus::UPLOADING;
    uint64_t                      max_chunk_size_bytes = 536870912; // 512 MiB
    uint64_t                      original_size_bytes = 0;
    uint64_t                      stored_size_bytes = 0;
    std::vector<FileRecipeEntry>  files;
};

// ── JSON 序列化 / 反序列化 ─────────────────────────────────
void to_json(nlohmann::json& j, const ChunkSource& s);
void from_json(const nlohmann::json& j, ChunkSource& s);

void to_json(nlohmann::json& j, const ChunkInfo& c);
void from_json(const nlohmann::json& j, ChunkInfo& c);

void to_json(nlohmann::json& j, const FileRecipeEntry& f);
void from_json(const nlohmann::json& j, FileRecipeEntry& f);

void to_json(nlohmann::json& j, const Recipe& r);
void from_json(const nlohmann::json& j, Recipe& r);

// ── 便捷函数：Recipe ↔ JSON 字符串 ────────────────────────
std::string recipe_to_json_string(const Recipe& recipe, int indent = 2);
Result<Recipe> recipe_from_json_string(const std::string& json_str);

} // namespace checkstore

#endif // CHECKSTORE_RECIPE_H
