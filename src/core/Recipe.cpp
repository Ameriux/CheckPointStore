#include "core/Recipe.h"

namespace checkstore {

// ── ChunkSource ────────────────────────────────────────────

void to_json(nlohmann::json& j, const ChunkSource& s) {
    if (s.type == ChunkSource::Type::BLOB) {
        j = {
            {"type", "blob"},
            {"blob_id", s.blob_id}
        };
    } else {
        j = {
            {"type", "ref"},
            {"model", s.ref_model},
            {"tag", s.ref_tag},
            {"relative_path", s.ref_relative_path},
            {"tensor_name", s.ref_tensor_name},
            {"sub_index", s.ref_sub_index}
        };
    }
}

void from_json(const nlohmann::json& j, ChunkSource& s) {
    std::string type_str = j.at("type").get<std::string>();
    if (type_str == "blob") {
        s.type = ChunkSource::Type::BLOB;
        s.blob_id = j.at("blob_id").get<std::string>();
    } else if (type_str == "ref") {
        s.type = ChunkSource::Type::REF;
        s.ref_model = j.at("model").get<std::string>();
        s.ref_tag = j.at("tag").get<std::string>();
        s.ref_relative_path = j.at("relative_path").get<std::string>();
        s.ref_tensor_name = j.at("tensor_name").get<std::string>();
        s.ref_sub_index = j.at("sub_index").get<int>();
    } else {
        throw std::invalid_argument("Unknown ChunkSource type: " + type_str);
    }
}

// ── ChunkInfo ──────────────────────────────────────────────

void to_json(nlohmann::json& j, const ChunkInfo& c) {
    j = {
        {"chunk_type", c.chunk_type},
        {"sub_index", c.sub_index},
        {"file_offset", c.file_offset},
        {"length", c.length},
        {"source", c.source},
        {"compression", c.compression}
    };

    // tensor 类型才有 tensor_name / dtype / shape
    if (c.chunk_type == "tensor") {
        j["tensor_name"] = c.tensor_name;
        j["dtype"] = c.dtype;
        j["shape"] = c.shape;
    } else {
        j["tensor_name"] = nullptr;
    }
}

void from_json(const nlohmann::json& j, ChunkInfo& c) {
    j.at("chunk_type").get_to(c.chunk_type);
    j.at("sub_index").get_to(c.sub_index);
    j.at("file_offset").get_to(c.file_offset);
    j.at("length").get_to(c.length);
    j.at("source").get_to(c.source);
    j.at("compression").get_to(c.compression);

    if (c.chunk_type == "tensor") {
        j.at("tensor_name").get_to(c.tensor_name);
        j.at("dtype").get_to(c.dtype);
        j.at("shape").get_to(c.shape);
    } else {
        c.tensor_name.clear();
        c.dtype.clear();
        c.shape.clear();
    }
}

// ── FileRecipeEntry ────────────────────────────────────────

void to_json(nlohmann::json& j, const FileRecipeEntry& f) {
    j = {
        {"relative_path", f.relative_path},
        {"original_size", f.original_size},
        {"original_md5", f.original_md5},
        {"header_size", f.header_size},
        {"chunks", f.chunks}
    };
}

void from_json(const nlohmann::json& j, FileRecipeEntry& f) {
    j.at("relative_path").get_to(f.relative_path);
    j.at("original_size").get_to(f.original_size);
    j.at("original_md5").get_to(f.original_md5);
    j.at("header_size").get_to(f.header_size);
    j.at("chunks").get_to(f.chunks);
}

// ── Recipe ─────────────────────────────────────────────────

void to_json(nlohmann::json& j, const Recipe& r) {
    j = {
        {"model", r.model},
        {"tag", r.tag},
        {"created_at", r.created_at},
        {"status", to_string(r.status)},
        {"max_chunk_size_bytes", r.max_chunk_size_bytes},
        {"original_size_bytes", r.original_size_bytes},
        {"stored_size_bytes", r.stored_size_bytes},
        {"files", r.files}
    };
}

void from_json(const nlohmann::json& j, Recipe& r) {
    j.at("model").get_to(r.model);
    j.at("tag").get_to(r.tag);
    j.at("created_at").get_to(r.created_at);
    r.status = checkpoint_status_from_string(j.at("status").get<std::string>());
    j.at("max_chunk_size_bytes").get_to(r.max_chunk_size_bytes);
    j.at("original_size_bytes").get_to(r.original_size_bytes);
    j.at("stored_size_bytes").get_to(r.stored_size_bytes);
    j.at("files").get_to(r.files);
}

// ── 便捷函数 ──────────────────────────────────────────────

std::string recipe_to_json_string(const Recipe& recipe, int indent) {
    nlohmann::json j = recipe;
    return j.dump(indent);
}

Result<Recipe> recipe_from_json_string(const std::string& json_str) {
    try {
        nlohmann::json j = nlohmann::json::parse(json_str);
        Recipe r = j.get<Recipe>();
        return Result<Recipe>::Ok(std::move(r));
    } catch (const std::exception& e) {
        return Result<Recipe>::Err(std::string("Failed to parse Recipe JSON: ") + e.what());
    }
}

} // namespace checkstore
