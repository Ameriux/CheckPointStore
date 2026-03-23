#include "core/Recipe.h"
#include <cassert>
#include <iostream>

using namespace checkstore;

// ── 辅助：构造一个完整的测试 Recipe ────────────────────────
static Recipe make_test_recipe() {
    Recipe r;
    r.model = "llama-7b";
    r.tag = "epoch-10";
    r.created_at = "2026-03-12T10:00:00Z";
    r.status = CheckpointStatus::AVAILABLE;
    r.max_chunk_size_bytes = 536870912;
    r.original_size_bytes = 14000000000ULL;
    r.stored_size_bytes = 9800000000ULL;

    FileRecipeEntry file;
    file.relative_path = "model-00001-of-00030.safetensors";
    file.original_size = 2147483648;
    file.original_md5 = "d41d8cd98f00b204e9800998ecf8427e";
    file.header_size = 32768;

    // header chunk (BLOB)
    ChunkInfo header_chunk;
    header_chunk.chunk_type = "header";
    header_chunk.sub_index = 0;
    header_chunk.file_offset = 0;
    header_chunk.length = 32776;
    header_chunk.source.type = ChunkSource::Type::BLOB;
    header_chunk.source.blob_id = "sha256:b1c2d3e4f5";
    header_chunk.compression = "identity";
    file.chunks.push_back(header_chunk);

    // tensor chunk (REF)
    ChunkInfo tensor_ref;
    tensor_ref.chunk_type = "tensor";
    tensor_ref.tensor_name = "model.layers.0.self_attn.q_proj.weight";
    tensor_ref.dtype = "BF16";
    tensor_ref.shape = {4096, 4096};
    tensor_ref.sub_index = 0;
    tensor_ref.file_offset = 32776;
    tensor_ref.length = 33554432;
    tensor_ref.source.type = ChunkSource::Type::REF;
    tensor_ref.source.ref_model = "llama-7b";
    tensor_ref.source.ref_tag = "epoch-9";
    tensor_ref.source.ref_relative_path = "model-00001-of-00030.safetensors";
    tensor_ref.source.ref_tensor_name = "model.layers.0.self_attn.q_proj.weight";
    tensor_ref.source.ref_sub_index = 0;
    tensor_ref.compression = "identity";
    file.chunks.push_back(tensor_ref);

    // tensor chunk (BLOB, 超大 tensor sub_index=1)
    ChunkInfo tensor_blob;
    tensor_blob.chunk_type = "tensor";
    tensor_blob.tensor_name = "model.embed_tokens.weight";
    tensor_blob.dtype = "BF16";
    tensor_blob.shape = {128000, 4096};
    tensor_blob.sub_index = 1;
    tensor_blob.file_offset = 570458120;
    tensor_blob.length = 512000000;
    tensor_blob.source.type = ChunkSource::Type::BLOB;
    tensor_blob.source.blob_id = "sha256:ee02b3c4d5";
    tensor_blob.compression = "identity";
    file.chunks.push_back(tensor_blob);

    r.files.push_back(file);
    return r;
}

// ── 测试：完整 Recipe 往返序列化 ───────────────────────────
void test_recipe_roundtrip() {
    Recipe original = make_test_recipe();
    std::string json_str = recipe_to_json_string(original);

    auto result = recipe_from_json_string(json_str);
    assert(result.success);
    const Recipe& restored = result.getValue();

    // 顶层字段
    assert(restored.model == original.model);
    assert(restored.tag == original.tag);
    assert(restored.created_at == original.created_at);
    assert(restored.status == original.status);
    assert(restored.max_chunk_size_bytes == original.max_chunk_size_bytes);
    assert(restored.original_size_bytes == original.original_size_bytes);
    assert(restored.stored_size_bytes == original.stored_size_bytes);

    // 文件数
    assert(restored.files.size() == 1);
    const auto& f = restored.files[0];
    assert(f.relative_path == "model-00001-of-00030.safetensors");
    assert(f.original_size == 2147483648);
    assert(f.original_md5 == "d41d8cd98f00b204e9800998ecf8427e");
    assert(f.header_size == 32768);

    // chunk 数
    assert(f.chunks.size() == 3);

    std::cout << "  PASS: Recipe roundtrip (full)" << std::endl;
}

// ── 测试：header chunk 的 BLOB source ──────────────────────
void test_header_chunk_blob() {
    Recipe original = make_test_recipe();
    std::string json_str = recipe_to_json_string(original);
    auto result = recipe_from_json_string(json_str);
    const auto& c = result.getValue().files[0].chunks[0];

    assert(c.chunk_type == "header");
    assert(c.tensor_name.empty());  // header 类型无 tensor_name
    assert(c.dtype.empty());
    assert(c.shape.empty());
    assert(c.sub_index == 0);
    assert(c.file_offset == 0);
    assert(c.length == 32776);
    assert(c.source.type == ChunkSource::Type::BLOB);
    assert(c.source.blob_id == "sha256:b1c2d3e4f5");
    assert(c.compression == "identity");

    std::cout << "  PASS: header chunk with BLOB source" << std::endl;
}

// ── 测试：tensor chunk 的 REF source ──────────────────────
void test_tensor_chunk_ref() {
    Recipe original = make_test_recipe();
    std::string json_str = recipe_to_json_string(original);
    auto result = recipe_from_json_string(json_str);
    const auto& c = result.getValue().files[0].chunks[1];

    assert(c.chunk_type == "tensor");
    assert(c.tensor_name == "model.layers.0.self_attn.q_proj.weight");
    assert(c.dtype == "BF16");
    assert(c.shape.size() == 2);
    assert(c.shape[0] == 4096 && c.shape[1] == 4096);
    assert(c.source.type == ChunkSource::Type::REF);
    assert(c.source.ref_model == "llama-7b");
    assert(c.source.ref_tag == "epoch-9");
    assert(c.source.ref_relative_path == "model-00001-of-00030.safetensors");
    assert(c.source.ref_tensor_name == "model.layers.0.self_attn.q_proj.weight");
    assert(c.source.ref_sub_index == 0);

    std::cout << "  PASS: tensor chunk with REF source" << std::endl;
}

// ── 测试：tensor chunk 的 BLOB source (sub_index > 0) ─────
void test_tensor_chunk_blob_subindex() {
    Recipe original = make_test_recipe();
    std::string json_str = recipe_to_json_string(original);
    auto result = recipe_from_json_string(json_str);
    const auto& c = result.getValue().files[0].chunks[2];

    assert(c.chunk_type == "tensor");
    assert(c.tensor_name == "model.embed_tokens.weight");
    assert(c.sub_index == 1);
    assert(c.source.type == ChunkSource::Type::BLOB);
    assert(c.source.blob_id == "sha256:ee02b3c4d5");

    std::cout << "  PASS: tensor chunk with BLOB source (sub_index=1)" << std::endl;
}

// ── 测试：空 files / 空 chunks 边界情况 ───────────────────
void test_empty_recipe() {
    Recipe r;
    r.model = "empty";
    r.tag = "v0";
    r.created_at = "2026-01-01T00:00:00Z";
    r.status = CheckpointStatus::UPLOADING;

    std::string json_str = recipe_to_json_string(r);
    auto result = recipe_from_json_string(json_str);
    assert(result.success);
    assert(result.getValue().files.empty());
    assert(result.getValue().model == "empty");
    assert(result.getValue().status == CheckpointStatus::UPLOADING);

    std::cout << "  PASS: empty Recipe (no files)" << std::endl;
}

void test_empty_chunks() {
    Recipe r;
    r.model = "test";
    r.tag = "v1";
    r.created_at = "2026-01-01T00:00:00Z";
    r.status = CheckpointStatus::AVAILABLE;

    FileRecipeEntry f;
    f.relative_path = "model.safetensors";
    f.original_size = 100;
    f.original_md5 = "abc";
    f.header_size = 50;
    // chunks 为空
    r.files.push_back(f);

    std::string json_str = recipe_to_json_string(r);
    auto result = recipe_from_json_string(json_str);
    assert(result.success);
    assert(result.getValue().files.size() == 1);
    assert(result.getValue().files[0].chunks.empty());

    std::cout << "  PASS: FileRecipeEntry with empty chunks" << std::endl;
}

// ── 测试：所有 CheckpointStatus 值的序列化 ─────────────────
void test_all_status_values() {
    for (auto st : {CheckpointStatus::UPLOADING, CheckpointStatus::AVAILABLE,
                    CheckpointStatus::RESTORING, CheckpointStatus::FAILED}) {
        Recipe r;
        r.model = "m";
        r.tag = "t";
        r.created_at = "2026-01-01T00:00:00Z";
        r.status = st;

        std::string json_str = recipe_to_json_string(r);
        auto result = recipe_from_json_string(json_str);
        assert(result.success);
        assert(result.getValue().status == st);
    }

    std::cout << "  PASS: all CheckpointStatus values roundtrip" << std::endl;
}

// ── 测试：非法 JSON 返回错误 ──────────────────────────────
void test_invalid_json() {
    auto result = recipe_from_json_string("{broken json!!}");
    assert(!result.success);
    assert(result.error.find("Failed to parse") != std::string::npos);

    std::cout << "  PASS: invalid JSON returns error" << std::endl;
}

// ── 测试：缺少必要字段返回错误 ────────────────────────────
void test_missing_fields() {
    auto result = recipe_from_json_string(R"({"model":"m"})");
    assert(!result.success);

    std::cout << "  PASS: missing required fields returns error" << std::endl;
}

// ── 测试：JSON 输出格式验证（与设计文档 Schema 兼容）──────
void test_json_format() {
    Recipe original = make_test_recipe();
    std::string json_str = recipe_to_json_string(original);
    nlohmann::json j = nlohmann::json::parse(json_str);

    // 顶层字段存在
    assert(j.contains("model"));
    assert(j.contains("tag"));
    assert(j.contains("status"));
    assert(j.contains("files"));

    // status 是字符串 "AVAILABLE"，不是数字
    assert(j["status"].is_string());
    assert(j["status"] == "AVAILABLE");

    // files[0].chunks[0] 的 tensor_name 是 null（header chunk）
    assert(j["files"][0]["chunks"][0]["tensor_name"].is_null());

    // files[0].chunks[1] 的 source.type 是 "ref"
    assert(j["files"][0]["chunks"][1]["source"]["type"] == "ref");

    // files[0].chunks[2] 的 source.type 是 "blob"
    assert(j["files"][0]["chunks"][2]["source"]["type"] == "blob");

    std::cout << "  PASS: JSON output format matches design schema" << std::endl;
}

int main() {
    std::cout << "=== test_recipe ===" << std::endl;

    test_recipe_roundtrip();
    test_header_chunk_blob();
    test_tensor_chunk_ref();
    test_tensor_chunk_blob_subindex();
    test_empty_recipe();
    test_empty_chunks();
    test_all_status_values();
    test_invalid_json();
    test_missing_fields();
    test_json_format();

    std::cout << "=== ALL PASSED ===" << std::endl;
    return 0;
}
