#include "core/MetadataStore.h"
#include <cassert>
#include <iostream>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
using namespace checkstore;

static const std::string TEST_ROOT = "/tmp/checkstore_test_metadata";

static void cleanup() {
    fs::remove_all(TEST_ROOT);
}

// 辅助：构造一个简单的 Recipe
static Recipe make_recipe(const std::string& model, const std::string& tag,
                           CheckpointStatus status = CheckpointStatus::AVAILABLE) {
    Recipe r;
    r.model = model;
    r.tag = tag;
    r.created_at = "2026-03-12T10:00:00Z";
    r.status = status;
    r.max_chunk_size_bytes = 536870912;
    r.original_size_bytes = 1000000;
    r.stored_size_bytes = 800000;

    FileRecipeEntry f;
    f.relative_path = "model.safetensors";
    f.original_size = 1000000;
    f.original_md5 = "abc123";
    f.header_size = 256;

    ChunkInfo c;
    c.chunk_type = "header";
    c.sub_index = 0;
    c.file_offset = 0;
    c.length = 264;
    c.source.type = ChunkSource::Type::BLOB;
    c.source.blob_id = "sha256:deadbeef";
    c.compression = "identity";
    f.chunks.push_back(c);

    r.files.push_back(f);
    return r;
}

void test_save_and_get() {
    cleanup();
    LocalMetadataStore store(TEST_ROOT);

    Recipe original = make_recipe("llama-7b", "epoch-1");
    auto w = store.saveRecipe(original);
    assert(w.success);

    // 验证文件存在
    assert(fs::exists(TEST_ROOT + "/recipes/llama-7b/epoch-1/recipe.json"));

    // 读回
    auto r = store.getRecipe("llama-7b", "epoch-1");
    assert(r.success);
    const auto& restored = r.getValue();

    assert(restored.model == "llama-7b");
    assert(restored.tag == "epoch-1");
    assert(restored.status == CheckpointStatus::AVAILABLE);
    assert(restored.original_size_bytes == 1000000);
    assert(restored.stored_size_bytes == 800000);
    assert(restored.files.size() == 1);
    assert(restored.files[0].relative_path == "model.safetensors");
    assert(restored.files[0].chunks.size() == 1);
    assert(restored.files[0].chunks[0].source.blob_id == "sha256:deadbeef");

    std::cout << "  PASS: saveRecipe -> getRecipe roundtrip" << std::endl;
    cleanup();
}

void test_get_nonexistent() {
    cleanup();
    LocalMetadataStore store(TEST_ROOT);

    auto r = store.getRecipe("no-model", "no-tag");
    assert(!r.success);
    assert(r.error.find("not found") != std::string::npos);

    std::cout << "  PASS: getRecipe returns error for nonexistent recipe" << std::endl;
    cleanup();
}

void test_overwrite() {
    cleanup();
    LocalMetadataStore store(TEST_ROOT);

    // 先写 UPLOADING 状态
    Recipe r1 = make_recipe("llama-7b", "epoch-1", CheckpointStatus::UPLOADING);
    store.saveRecipe(r1);

    // 覆盖写为 AVAILABLE
    Recipe r2 = make_recipe("llama-7b", "epoch-1", CheckpointStatus::AVAILABLE);
    r2.stored_size_bytes = 999999;
    store.saveRecipe(r2);

    // 读回应该是新内容
    auto r = store.getRecipe("llama-7b", "epoch-1");
    assert(r.success);
    assert(r.getValue().status == CheckpointStatus::AVAILABLE);
    assert(r.getValue().stored_size_bytes == 999999);

    std::cout << "  PASS: overwrite same model+tag, read back new content" << std::endl;
    cleanup();
}

void test_list_all() {
    cleanup();
    LocalMetadataStore store(TEST_ROOT);

    store.saveRecipe(make_recipe("llama-7b", "epoch-1"));
    store.saveRecipe(make_recipe("llama-7b", "epoch-2"));
    store.saveRecipe(make_recipe("mistral-7b", "v1"));

    auto r = store.listRecipes();
    assert(r.success);
    assert(r.getValue().size() == 3);

    std::cout << "  PASS: listRecipes() returns all 3 recipes" << std::endl;
    cleanup();
}

void test_list_by_model() {
    cleanup();
    LocalMetadataStore store(TEST_ROOT);

    store.saveRecipe(make_recipe("llama-7b", "epoch-1"));
    store.saveRecipe(make_recipe("llama-7b", "epoch-2"));
    store.saveRecipe(make_recipe("mistral-7b", "v1"));

    // 只列出 llama-7b
    auto r = store.listRecipes(std::string("llama-7b"));
    assert(r.success);
    assert(r.getValue().size() == 2);
    for (const auto& recipe : r.getValue()) {
        assert(recipe.model == "llama-7b");
    }

    // 只列出 mistral-7b
    auto r2 = store.listRecipes(std::string("mistral-7b"));
    assert(r2.success);
    assert(r2.getValue().size() == 1);
    assert(r2.getValue()[0].model == "mistral-7b");

    std::cout << "  PASS: listRecipes(model) filters correctly" << std::endl;
    cleanup();
}

void test_list_nonexistent_model() {
    cleanup();
    LocalMetadataStore store(TEST_ROOT);

    store.saveRecipe(make_recipe("llama-7b", "epoch-1"));

    auto r = store.listRecipes(std::string("no-such-model"));
    assert(r.success);
    assert(r.getValue().empty());

    std::cout << "  PASS: listRecipes(nonexistent model) returns empty list" << std::endl;
    cleanup();
}

void test_list_empty() {
    cleanup();
    LocalMetadataStore store(TEST_ROOT);

    auto r = store.listRecipes();
    assert(r.success);
    assert(r.getValue().empty());

    std::cout << "  PASS: listRecipes() on empty store returns empty list" << std::endl;
    cleanup();
}

void test_recipe_json_is_valid() {
    cleanup();
    LocalMetadataStore store(TEST_ROOT);

    store.saveRecipe(make_recipe("llama-7b", "epoch-1"));

    // 直接读取文件内容，验证是合法 JSON
    std::string path = TEST_ROOT + "/recipes/llama-7b/epoch-1/recipe.json";
    std::ifstream ifs(path);
    std::string content((std::istreambuf_iterator<char>(ifs)),
                         std::istreambuf_iterator<char>());

    auto j = nlohmann::json::parse(content, nullptr, false);
    assert(!j.is_discarded());
    assert(j.contains("model"));
    assert(j["model"] == "llama-7b");

    std::cout << "  PASS: recipe.json file contains valid JSON" << std::endl;
    cleanup();
}

void test_no_tmp_files_left() {
    cleanup();
    LocalMetadataStore store(TEST_ROOT);

    store.saveRecipe(make_recipe("llama-7b", "epoch-1"));

    // 遍历目录，不应有 .tmp 文件
    for (auto& entry : fs::recursive_directory_iterator(TEST_ROOT)) {
        std::string name = entry.path().filename().string();
        assert(name.find(".tmp") == std::string::npos);
    }

    std::cout << "  PASS: no .tmp files left after save" << std::endl;
    cleanup();
}

int main() {
    std::cout << "=== test_metadata_store ===" << std::endl;

    test_save_and_get();
    test_get_nonexistent();
    test_overwrite();
    test_list_all();
    test_list_by_model();
    test_list_nonexistent_model();
    test_list_empty();
    test_recipe_json_is_valid();
    test_no_tmp_files_left();

    std::cout << "=== ALL PASSED ===" << std::endl;
    return 0;
}
