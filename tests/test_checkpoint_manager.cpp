#include "core/CheckpointManager.h"
#include <cassert>
#include <iostream>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
using namespace checkstore;

static const std::string TEST_ROOT = "/tmp/checkstore_test_manager";

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "tests/testdata"
#endif

static void cleanup() {
    fs::remove_all(TEST_ROOT);
}

// 辅助：构造 CheckpointManagerImpl 实例
static std::unique_ptr<CheckpointManagerImpl> makeManager(uint64_t max_chunk = 536870912) {
    auto meta = std::make_shared<LocalMetadataStore>(TEST_ROOT);
    auto storage = std::make_shared<LocalStorageEngine>(TEST_ROOT);
    auto comp = std::make_shared<IdentityCompressionEngine>();
    return std::make_unique<CheckpointManagerImpl>(meta, storage, comp, max_chunk);
}

// ── 测试用例 ──────────────────────────────────────────────

void test_save_single_file() {
    cleanup();
    auto mgr = makeManager();

    // 创建临时 checkpoint 目录，复制一个 safetensors 文件进去
    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto result = mgr->save("test-model", "v1", ckpt_dir);
    assert(result.success);

    const auto& recipe = result.getValue();
    assert(recipe.model == "test-model");
    assert(recipe.tag == "v1");
    assert(recipe.status == CheckpointStatus::AVAILABLE);
    assert(recipe.files.size() == 1);
    assert(recipe.files[0].relative_path == "model.safetensors");
    assert(recipe.original_size_bytes > 0);
    assert(recipe.stored_size_bytes > 0);

    // 至少有 1 个 header chunk + N 个 tensor chunks
    assert(recipe.files[0].chunks.size() >= 2);
    assert(recipe.files[0].chunks[0].chunk_type == "header");

    // 所有 chunk source 都应该是 BLOB
    for (const auto& c : recipe.files[0].chunks) {
        assert(c.source.type == ChunkSource::Type::BLOB);
        assert(!c.source.blob_id.empty());
        assert(c.source.blob_id.substr(0, 7) == "sha256:");
    }

    std::cout << "  PASS: save single safetensors file" << std::endl;
    cleanup();
}

void test_save_multiple_files() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model-00001.safetensors");
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_single.safetensors",
                  ckpt_dir + "/model-00002.safetensors");

    auto result = mgr->save("multi-model", "epoch-1", ckpt_dir);
    assert(result.success);

    const auto& recipe = result.getValue();
    assert(recipe.files.size() == 2);
    // 文件按名称排序
    assert(recipe.files[0].relative_path == "model-00001.safetensors");
    assert(recipe.files[1].relative_path == "model-00002.safetensors");

    std::cout << "  PASS: save multiple safetensors files" << std::endl;
    cleanup();
}

void test_save_recipe_persisted() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    mgr->save("persist-model", "v1", ckpt_dir);

    // 用新的 manager 实例读回 recipe，验证持久化
    auto mgr2 = makeManager();
    auto info = mgr2->info("persist-model", "v1");
    assert(info.success);
    assert(info.getValue().model == "persist-model");
    assert(info.getValue().status == CheckpointStatus::AVAILABLE);

    std::cout << "  PASS: saved recipe is persisted and readable" << std::endl;
    cleanup();
}

void test_save_blobs_exist() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto result = mgr->save("blob-model", "v1", ckpt_dir);
    assert(result.success);

    // 验证所有 blob 都已存在
    auto storage = std::make_shared<LocalStorageEngine>(TEST_ROOT);
    for (const auto& f : result.getValue().files) {
        for (const auto& c : f.chunks) {
            assert(storage->blobExists(c.source.blob_id));
        }
    }

    std::cout << "  PASS: all blobs exist in storage after save" << std::endl;
    cleanup();
}

void test_save_blob_content_matches() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    std::string src_file = ckpt_dir + "/model.safetensors";
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors", src_file);

    auto result = mgr->save("content-model", "v1", ckpt_dir);
    assert(result.success);

    auto storage = std::make_shared<LocalStorageEngine>(TEST_ROOT);

    // 读取原始文件全部字节
    std::ifstream ifs(src_file, std::ios::binary);
    std::vector<uint8_t> original((std::istreambuf_iterator<char>(ifs)),
                                   std::istreambuf_iterator<char>());

    // 逐 chunk 验证 blob 内容 == 原文件对应范围
    for (const auto& c : result.getValue().files[0].chunks) {
        auto blob = storage->readBlob(c.source.blob_id);
        assert(blob.success);
        const auto& blob_data = blob.getValue();
        assert(blob_data.size() == c.length);

        // 比较与原文件对应区段
        for (uint64_t i = 0; i < c.length; i++) {
            assert(blob_data[i] == original[c.file_offset + i]);
        }
    }

    std::cout << "  PASS: blob content matches original file ranges" << std::endl;
    cleanup();
}

void test_save_dedup() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    // 复制同一个文件两次，产生相同内容 → blob 去重
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_single.safetensors",
                  ckpt_dir + "/a.safetensors");
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_single.safetensors",
                  ckpt_dir + "/b.safetensors");

    auto result = mgr->save("dedup-model", "v1", ckpt_dir);
    assert(result.success);

    // 两个文件的 chunk blob_id 应该完全相同
    assert(result.getValue().files.size() == 2);
    const auto& chunks_a = result.getValue().files[0].chunks;
    const auto& chunks_b = result.getValue().files[1].chunks;
    assert(chunks_a.size() == chunks_b.size());
    for (size_t i = 0; i < chunks_a.size(); i++) {
        assert(chunks_a[i].source.blob_id == chunks_b[i].source.blob_id);
    }

    // blob 目录中文件数应该等于单个文件的 chunk 数（去重了）
    int blob_count = 0;
    for (auto& entry : fs::recursive_directory_iterator(TEST_ROOT + "/blobs")) {
        if (entry.is_regular_file()) blob_count++;
    }
    assert(static_cast<size_t>(blob_count) == chunks_a.size());

    std::cout << "  PASS: duplicate content deduplication works" << std::endl;
    cleanup();
}

void test_save_empty_dir() {
    cleanup();
    auto mgr = makeManager();

    std::string empty_dir = TEST_ROOT + "/empty";
    fs::create_directories(empty_dir);

    auto result = mgr->save("empty-model", "v1", empty_dir);
    assert(!result.success);
    assert(result.error.find("No .safetensors") != std::string::npos);

    std::cout << "  PASS: save on empty dir returns error" << std::endl;
    cleanup();
}

void test_save_nonexistent_dir() {
    cleanup();
    auto mgr = makeManager();

    auto result = mgr->save("no-model", "v1", "/tmp/no_such_dir_xyz");
    assert(!result.success);

    std::cout << "  PASS: save on nonexistent dir returns error" << std::endl;
    cleanup();
}

void test_save_chunk_structure() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto result = mgr->save("struct-model", "v1", ckpt_dir);
    assert(result.success);

    const auto& chunks = result.getValue().files[0].chunks;

    // 第一个 chunk 必须是 header
    assert(chunks[0].chunk_type == "header");
    assert(chunks[0].file_offset == 0);
    assert(chunks[0].tensor_name.empty());

    // 后续 chunk 都是 tensor
    for (size_t i = 1; i < chunks.size(); i++) {
        assert(chunks[i].chunk_type == "tensor");
        assert(!chunks[i].tensor_name.empty());
        assert(!chunks[i].dtype.empty());
        assert(!chunks[i].shape.empty());
        assert(chunks[i].compression == "identity");
    }

    // file_offset 应该单调不减
    for (size_t i = 1; i < chunks.size(); i++) {
        assert(chunks[i].file_offset >= chunks[i-1].file_offset + chunks[i-1].length);
    }

    std::cout << "  PASS: chunk structure is correct (header first, tensors follow, offsets ordered)" << std::endl;
    cleanup();
}

void test_list_and_info() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    mgr->save("model-a", "v1", ckpt_dir);
    mgr->save("model-a", "v2", ckpt_dir);
    mgr->save("model-b", "v1", ckpt_dir);

    // list all
    auto all = mgr->list();
    assert(all.success);
    assert(all.getValue().size() == 3);

    // list by model
    auto a_only = mgr->list(std::string("model-a"));
    assert(a_only.success);
    assert(a_only.getValue().size() == 2);

    // info
    auto info = mgr->info("model-b", "v1");
    assert(info.success);
    assert(info.getValue().model == "model-b");

    // info nonexistent
    auto no = mgr->info("nope", "nope");
    assert(!no.success);

    std::cout << "  PASS: list and info work correctly" << std::endl;
    cleanup();
}

// ── Step 9: restore 测试 ──────────────────────────────────

// 辅助：读取文件全部字节
static std::vector<uint8_t> readEntireFile(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                 std::istreambuf_iterator<char>());
}

void test_restore_single_file_byte_identical() {
    cleanup();
    auto mgr = makeManager();

    // 准备源目录
    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    std::string src_file = ckpt_dir + "/model.safetensors";
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors", src_file);

    // save
    auto save_result = mgr->save("restore-test", "v1", ckpt_dir);
    assert(save_result.success);

    // restore 到不同目录
    std::string dest_dir = TEST_ROOT + "/ckpt_restored";
    auto restore_result = mgr->restore("restore-test", "v1", dest_dir);
    assert(restore_result.success);
    assert(restore_result.getValue() == true);

    // 逐字节比较
    auto original = readEntireFile(src_file);
    auto restored = readEntireFile(dest_dir + "/model.safetensors");
    assert(original.size() == restored.size());
    assert(original == restored);

    std::cout << "  PASS: restore single file is byte-identical to original" << std::endl;
    cleanup();
}

void test_restore_multiple_files_byte_identical() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model-00001.safetensors");
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_single.safetensors",
                  ckpt_dir + "/model-00002.safetensors");

    auto save_result = mgr->save("restore-multi", "v1", ckpt_dir);
    assert(save_result.success);

    std::string dest_dir = TEST_ROOT + "/ckpt_restored";
    auto restore_result = mgr->restore("restore-multi", "v1", dest_dir);
    assert(restore_result.success);

    // 逐文件逐字节比较
    for (const auto& f : save_result.getValue().files) {
        auto original = readEntireFile(ckpt_dir + "/" + f.relative_path);
        auto restored = readEntireFile(dest_dir + "/" + f.relative_path);
        assert(original.size() == restored.size());
        assert(original == restored);
    }

    std::cout << "  PASS: restore multiple files are all byte-identical" << std::endl;
    cleanup();
}

void test_restore_with_metadata_file() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_with_metadata.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto save_result = mgr->save("restore-meta", "v1", ckpt_dir);
    assert(save_result.success);

    std::string dest_dir = TEST_ROOT + "/ckpt_restored";
    auto restore_result = mgr->restore("restore-meta", "v1", dest_dir);
    assert(restore_result.success);

    auto original = readEntireFile(ckpt_dir + "/model.safetensors");
    auto restored = readEntireFile(dest_dir + "/model.safetensors");
    assert(original.size() == restored.size());
    assert(original == restored);

    std::cout << "  PASS: restore safetensors with __metadata__ is byte-identical" << std::endl;
    cleanup();
}

void test_restore_nonexistent_recipe() {
    cleanup();
    auto mgr = makeManager();

    auto result = mgr->restore("no-model", "no-tag", TEST_ROOT + "/dest");
    assert(!result.success);
    assert(result.error.find("Failed to load recipe") != std::string::npos);

    std::cout << "  PASS: restore nonexistent recipe returns error" << std::endl;
    cleanup();
}

void test_restore_creates_dest_directory() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_single.safetensors",
                  ckpt_dir + "/model.safetensors");

    mgr->save("restore-mkdir", "v1", ckpt_dir);

    // 目标目录不存在，restore 应自动创建
    std::string dest_dir = TEST_ROOT + "/nested/deep/dest";
    assert(!fs::exists(dest_dir));

    auto result = mgr->restore("restore-mkdir", "v1", dest_dir);
    assert(result.success);
    assert(fs::exists(dest_dir + "/model.safetensors"));

    std::cout << "  PASS: restore creates destination directory automatically" << std::endl;
    cleanup();
}

void test_restore_file_size_matches() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto save_result = mgr->save("restore-size", "v1", ckpt_dir);
    assert(save_result.success);

    std::string dest_dir = TEST_ROOT + "/ckpt_restored";
    mgr->restore("restore-size", "v1", dest_dir);

    uint64_t orig_size = fs::file_size(ckpt_dir + "/model.safetensors");
    uint64_t rest_size = fs::file_size(dest_dir + "/model.safetensors");
    assert(orig_size == rest_size);

    std::cout << "  PASS: restored file size matches original" << std::endl;
    cleanup();
}

void test_restore_idempotent() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    mgr->save("restore-idem", "v1", ckpt_dir);

    std::string dest_dir = TEST_ROOT + "/ckpt_restored";

    // 连续 restore 两次，第二次应覆盖并成功
    auto r1 = mgr->restore("restore-idem", "v1", dest_dir);
    assert(r1.success);
    auto r2 = mgr->restore("restore-idem", "v1", dest_dir);
    assert(r2.success);

    auto original = readEntireFile(ckpt_dir + "/model.safetensors");
    auto restored = readEntireFile(dest_dir + "/model.safetensors");
    assert(original == restored);

    std::cout << "  PASS: restore is idempotent (second restore overwrites correctly)" << std::endl;
    cleanup();
}

void test_restore_with_ref_source() {
    cleanup();
    auto mgr = makeManager();

    // Step 1: save 正常 checkpoint
    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto save_result = mgr->save("ref-model", "v1", ckpt_dir);
    assert(save_result.success);

    // Step 2: 手动构造一个包含 REF source 的 Recipe
    // 模拟 "v2" 引用 "v1" 的所有 chunk
    Recipe ref_recipe;
    ref_recipe.model = "ref-model";
    ref_recipe.tag = "v2";
    ref_recipe.created_at = "2026-03-12T00:00:00Z";
    ref_recipe.status = CheckpointStatus::AVAILABLE;
    ref_recipe.max_chunk_size_bytes = 536870912;
    ref_recipe.original_size_bytes = save_result.getValue().original_size_bytes;
    ref_recipe.stored_size_bytes = 0;  // REF 不占新存储

    FileRecipeEntry ref_file_entry;
    ref_file_entry.relative_path = save_result.getValue().files[0].relative_path;
    ref_file_entry.original_size = save_result.getValue().files[0].original_size;
    ref_file_entry.header_size = save_result.getValue().files[0].header_size;

    for (const auto& orig_chunk : save_result.getValue().files[0].chunks) {
        ChunkInfo ref_chunk;
        ref_chunk.chunk_type = orig_chunk.chunk_type;
        ref_chunk.tensor_name = orig_chunk.tensor_name;
        ref_chunk.dtype = orig_chunk.dtype;
        ref_chunk.shape = orig_chunk.shape;
        ref_chunk.sub_index = orig_chunk.sub_index;
        ref_chunk.file_offset = orig_chunk.file_offset;
        ref_chunk.length = orig_chunk.length;
        ref_chunk.compression = orig_chunk.compression;
        // 设为 REF source，指向 v1 的对应 chunk
        ref_chunk.source.type = ChunkSource::Type::REF;
        ref_chunk.source.ref_model = "ref-model";
        ref_chunk.source.ref_tag = "v1";
        ref_chunk.source.ref_relative_path = ref_file_entry.relative_path;
        ref_chunk.source.ref_tensor_name = orig_chunk.tensor_name;
        ref_chunk.source.ref_sub_index = orig_chunk.sub_index;
        ref_file_entry.chunks.push_back(std::move(ref_chunk));
    }
    ref_recipe.files.push_back(std::move(ref_file_entry));

    // 持久化 REF recipe
    auto meta = std::make_shared<LocalMetadataStore>(TEST_ROOT);
    auto save_ref = meta->saveRecipe(ref_recipe);
    assert(save_ref.success);

    // Step 3: restore v2（使用 REF source）
    std::string dest_dir = TEST_ROOT + "/ckpt_restored_ref";
    auto restore_result = mgr->restore("ref-model", "v2", dest_dir);
    assert(restore_result.success);

    // Step 4: 逐字节比较 — 应该与原始文件完全一致
    auto original = readEntireFile(ckpt_dir + "/model.safetensors");
    auto restored = readEntireFile(dest_dir + "/model.safetensors");
    assert(original.size() == restored.size());
    assert(original == restored);

    std::cout << "  PASS: restore with REF source resolves correctly and is byte-identical" << std::endl;
    cleanup();
}

void test_restore_all_test_files() {
    // 对 testdata 中每个 safetensors 文件做 save → restore → 比对
    cleanup();
    auto mgr = makeManager();

    std::vector<std::string> test_files = {
        "test_small.safetensors",
        "test_single.safetensors",
        "test_with_metadata.safetensors"
    };

    for (size_t i = 0; i < test_files.size(); i++) {
        std::string ckpt_dir = TEST_ROOT + "/ckpt_src_" + std::to_string(i);
        fs::create_directories(ckpt_dir);
        fs::copy_file(std::string(TEST_DATA_DIR) + "/" + test_files[i],
                      ckpt_dir + "/model.safetensors");

        std::string tag = "t" + std::to_string(i);
        auto save_r = mgr->save("allfiles", tag, ckpt_dir);
        assert(save_r.success);

        std::string dest_dir = TEST_ROOT + "/restored_" + std::to_string(i);
        auto restore_r = mgr->restore("allfiles", tag, dest_dir);
        assert(restore_r.success);

        auto original = readEntireFile(ckpt_dir + "/model.safetensors");
        auto restored = readEntireFile(dest_dir + "/model.safetensors");
        assert(original.size() == restored.size());
        assert(original == restored);
    }

    std::cout << "  PASS: save→restore→compare for all test files" << std::endl;
    cleanup();
}

// ══════════════════════════════════════════════════════════
// Step 12: 边界情况与端到端测试
// ══════════════════════════════════════════════════════════

// ── 12-1: model / tag 校验 ────────────────────────────────

void test_save_empty_model_name() {
    cleanup();
    auto mgr = makeManager();
    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto result = mgr->save("", "v1", ckpt_dir);
    assert(!result.success);
    assert(result.error.find("empty") != std::string::npos);

    std::cout << "  PASS: save with empty model name returns error" << std::endl;
    cleanup();
}

void test_save_empty_tag() {
    cleanup();
    auto mgr = makeManager();
    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto result = mgr->save("my-model", "", ckpt_dir);
    assert(!result.success);
    assert(result.error.find("empty") != std::string::npos);

    std::cout << "  PASS: save with empty tag returns error" << std::endl;
    cleanup();
}

void test_save_model_with_slash() {
    cleanup();
    auto mgr = makeManager();
    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto result = mgr->save("bad/model", "v1", ckpt_dir);
    assert(!result.success);
    assert(result.error.find("invalid") != std::string::npos);

    std::cout << "  PASS: save with slash in model name returns error" << std::endl;
    cleanup();
}

void test_save_tag_with_backslash() {
    cleanup();
    auto mgr = makeManager();
    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto result = mgr->save("my-model", "bad\\tag", ckpt_dir);
    assert(!result.success);
    assert(result.error.find("invalid") != std::string::npos);

    std::cout << "  PASS: save with backslash in tag returns error" << std::endl;
    cleanup();
}

// ── 12-2: 空 tensor 文件 ─────────────────────────────────

void test_save_restore_empty_tensor() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = std::string(TEST_DATA_DIR) + "/empty_tensor";
    auto save_result = mgr->save("empty-tensor-model", "v1", ckpt_dir);
    assert(save_result.success);

    const auto& recipe = save_result.getValue();
    // empty_tensor 目录有 2 个 safetensors 文件
    assert(recipe.files.size() == 2);

    // 找到 empty.safetensors（只有一个零长度 tensor）
    const FileRecipeEntry* empty_file = nullptr;
    const FileRecipeEntry* model_file = nullptr;
    for (const auto& f : recipe.files) {
        if (f.relative_path == "empty.safetensors") empty_file = &f;
        if (f.relative_path == "model.safetensors") model_file = &f;
    }
    assert(empty_file != nullptr);
    assert(model_file != nullptr);

    // empty.safetensors: 零长度 tensor 被跳过，只剩 header chunk
    assert(empty_file->chunks.size() == 1);
    assert(empty_file->chunks[0].chunk_type == "header");

    // model.safetensors: 1 header + 1 normal tensor（零长度 tensor 被跳过）
    assert(model_file->chunks.size() == 2);
    assert(model_file->chunks[0].chunk_type == "header");
    assert(model_file->chunks[1].chunk_type == "tensor");

    // restore 并逐字节比对所有文件
    std::string dest_dir = TEST_ROOT + "/restored_empty_tensor";
    auto restore_result = mgr->restore("empty-tensor-model", "v1", dest_dir);
    assert(restore_result.success);

    for (const auto& f : recipe.files) {
        auto original = readEntireFile(ckpt_dir + "/" + f.relative_path);
        auto restored = readEntireFile(dest_dir + "/" + f.relative_path);
        assert(original.size() == restored.size());
        assert(original == restored);
    }

    std::cout << "  PASS: save/restore empty tensor files (zero-size tensors skipped)" << std::endl;
    cleanup();
}

// ── 12-3: tensor 大小恰好等于 max_chunk_size ─────────────

void test_save_restore_exact_chunk_size() {
    cleanup();
    // 使用 1024 字节作为 max_chunk_size，boundary_exact_chunk 的 tensor 恰好 1024 字节
    auto mgr = makeManager(1024);

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/boundary_exact_chunk.safetensors",
                  ckpt_dir + "/exact.safetensors");

    auto save_result = mgr->save("exact-chunk", "v1", ckpt_dir);
    assert(save_result.success);

    const auto& recipe = save_result.getValue();
    // 恰好等于 max_chunk_size → 不应触发二级切分 → 1 header + 1 tensor chunk
    assert(recipe.files[0].chunks.size() == 2);
    assert(recipe.files[0].chunks[0].chunk_type == "header");
    assert(recipe.files[0].chunks[1].chunk_type == "tensor");
    assert(recipe.files[0].chunks[1].sub_index == 0);
    assert(recipe.files[0].chunks[1].length == 1024);

    // restore 并比对
    std::string dest_dir = TEST_ROOT + "/restored_exact";
    auto restore_result = mgr->restore("exact-chunk", "v1", dest_dir);
    assert(restore_result.success);

    auto original = readEntireFile(ckpt_dir + "/exact.safetensors");
    auto restored = readEntireFile(dest_dir + "/exact.safetensors");
    assert(original.size() == restored.size());
    assert(original == restored);

    std::cout << "  PASS: tensor exactly equal to max_chunk_size → no secondary split, restore byte-identical" << std::endl;
    cleanup();
}

// ── 12-4: 超大 tensor 二级切分 ───────────────────────────

void test_save_restore_large_tensor_secondary_split() {
    cleanup();
    // max_chunk_size = 1024, tensor = 2560 bytes → 3 sub-chunks (1024 + 1024 + 512)
    auto mgr = makeManager(1024);

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/boundary_large_tensor.safetensors",
                  ckpt_dir + "/large.safetensors");

    auto save_result = mgr->save("large-tensor", "v1", ckpt_dir);
    assert(save_result.success);

    const auto& chunks = save_result.getValue().files[0].chunks;
    // 1 header + 3 tensor sub-chunks
    assert(chunks.size() == 4);
    assert(chunks[0].chunk_type == "header");

    // 验证二级切分 sub_index 和长度
    assert(chunks[1].chunk_type == "tensor");
    assert(chunks[1].tensor_name == "large_tensor");
    assert(chunks[1].sub_index == 0);
    assert(chunks[1].length == 1024);

    assert(chunks[2].chunk_type == "tensor");
    assert(chunks[2].tensor_name == "large_tensor");
    assert(chunks[2].sub_index == 1);
    assert(chunks[2].length == 1024);

    assert(chunks[3].chunk_type == "tensor");
    assert(chunks[3].tensor_name == "large_tensor");
    assert(chunks[3].sub_index == 2);
    assert(chunks[3].length == 512);

    // 偏移连续性
    assert(chunks[2].file_offset == chunks[1].file_offset + chunks[1].length);
    assert(chunks[3].file_offset == chunks[2].file_offset + chunks[2].length);

    // restore 并比对
    std::string dest_dir = TEST_ROOT + "/restored_large";
    auto restore_result = mgr->restore("large-tensor", "v1", dest_dir);
    assert(restore_result.success);

    auto original = readEntireFile(ckpt_dir + "/large.safetensors");
    auto restored = readEntireFile(dest_dir + "/large.safetensors");
    assert(original.size() == restored.size());
    assert(original == restored);

    std::cout << "  PASS: large tensor secondary split (3 sub-chunks), restore byte-identical" << std::endl;
    cleanup();
}

// ── 12-5: 混合目录（含非 safetensors 文件）───────────────

void test_save_restore_mixed_directory() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = std::string(TEST_DATA_DIR) + "/mixed_dir";
    auto save_result = mgr->save("mixed-model", "v1", ckpt_dir);
    assert(save_result.success);

    // 只应该处理 .safetensors 文件，忽略 config.json / README.md / optimizer.bin
    assert(save_result.getValue().files.size() == 1);
    assert(save_result.getValue().files[0].relative_path == "model.safetensors");

    // restore
    std::string dest_dir = TEST_ROOT + "/restored_mixed";
    auto restore_result = mgr->restore("mixed-model", "v1", dest_dir);
    assert(restore_result.success);

    // 只恢复了 safetensors 文件
    assert(fs::exists(dest_dir + "/model.safetensors"));
    assert(!fs::exists(dest_dir + "/config.json"));
    assert(!fs::exists(dest_dir + "/README.md"));
    assert(!fs::exists(dest_dir + "/optimizer.bin"));

    auto original = readEntireFile(ckpt_dir + "/model.safetensors");
    auto restored = readEntireFile(dest_dir + "/model.safetensors");
    assert(original == restored);

    std::cout << "  PASS: mixed directory — only .safetensors processed, non-safetensors ignored" << std::endl;
    cleanup();
}

// ── 12-6: 多 epoch 去重验证 ──────────────────────────────

void test_multi_epoch_dedup() {
    cleanup();
    auto mgr = makeManager();

    std::string epoch1_dir = std::string(TEST_DATA_DIR) + "/epoch1";
    std::string epoch2_dir = std::string(TEST_DATA_DIR) + "/epoch2";

    auto save1 = mgr->save("dedup-test", "epoch-1", epoch1_dir);
    assert(save1.success);

    // 统计 epoch1 写入后 blob 文件数
    int blob_count_after_e1 = 0;
    for (auto& entry : fs::recursive_directory_iterator(TEST_ROOT + "/blobs")) {
        if (entry.is_regular_file()) blob_count_after_e1++;
    }

    auto save2 = mgr->save("dedup-test", "epoch-2", epoch2_dir);
    assert(save2.success);

    // 统计 epoch2 写入后 blob 文件数
    int blob_count_after_e2 = 0;
    for (auto& entry : fs::recursive_directory_iterator(TEST_ROOT + "/blobs")) {
        if (entry.is_regular_file()) blob_count_after_e2++;
    }

    // epoch2 与 epoch1 大部分 tensor 相同（只有 layer1.weight 不同）
    // 新增 blob 数应该很少（只有变化 tensor 的 blob + 因 header 变化的 blob）
    int new_blobs = blob_count_after_e2 - blob_count_after_e1;
    // epoch2 有 3 个文件。model-00002 和 model-00003 完全相同，header + data 全去重。
    // model-00001 只有 layer1.weight 变化 → header 可能也变化（因为数据相同则 header 相同）
    // 生成脚本中 epoch1 和 epoch2 的 model-00001 有相同的 tensor 列表和 dtype/shape，
    // 且 data_offsets 也相同（因为 tensor 大小相同），所以 header 也相同 → header 也去重。
    // 因此新增 blob 只有 1 个（layer1.weight 的新数据）
    assert(new_blobs <= 2);  // 最多 2 个新 blob（保守估计，实际可能 1 个）
    assert(new_blobs >= 1);  // 至少 1 个新 blob（layer1.weight 变化了）

    // restore 两个 epoch 并验证
    std::string dest1 = TEST_ROOT + "/restored_epoch1";
    std::string dest2 = TEST_ROOT + "/restored_epoch2";
    assert(mgr->restore("dedup-test", "epoch-1", dest1).success);
    assert(mgr->restore("dedup-test", "epoch-2", dest2).success);

    // epoch1 所有文件逐字节一致
    for (const auto& f : save1.getValue().files) {
        auto orig = readEntireFile(epoch1_dir + "/" + f.relative_path);
        auto rest = readEntireFile(dest1 + "/" + f.relative_path);
        assert(orig == rest);
    }
    // epoch2 所有文件逐字节一致
    for (const auto& f : save2.getValue().files) {
        auto orig = readEntireFile(epoch2_dir + "/" + f.relative_path);
        auto rest = readEntireFile(dest2 + "/" + f.relative_path);
        assert(orig == rest);
    }

    // 验证去重率：epoch2 的 stored_size_bytes 应远小于 original_size_bytes
    // （因为大部分 tensor 数据被去重了）
    double dedup_ratio = 1.0 - static_cast<double>(new_blobs) / blob_count_after_e2;
    assert(dedup_ratio > 0.5);  // 至少 50% 的 blob 被去重

    std::cout << "  PASS: multi-epoch dedup — new_blobs=" << new_blobs
              << ", total_blobs=" << blob_count_after_e2
              << ", dedup_ratio=" << (dedup_ratio * 100) << "%" << std::endl;
    cleanup();
}

// ── 12-7: 同一数据 save 到两个不同 tag → 完全去重 ────────

void test_save_same_data_two_tags_full_dedup() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto save1 = mgr->save("fulldedup", "tag-a", ckpt_dir);
    assert(save1.success);
    int blob_count_1 = 0;
    for (auto& e : fs::recursive_directory_iterator(TEST_ROOT + "/blobs")) {
        if (e.is_regular_file()) blob_count_1++;
    }

    auto save2 = mgr->save("fulldedup", "tag-b", ckpt_dir);
    assert(save2.success);
    int blob_count_2 = 0;
    for (auto& e : fs::recursive_directory_iterator(TEST_ROOT + "/blobs")) {
        if (e.is_regular_file()) blob_count_2++;
    }

    // 完全相同数据 → 不应增加任何新 blob
    assert(blob_count_2 == blob_count_1);

    std::cout << "  PASS: same data saved to two tags → zero new blobs (full dedup)" << std::endl;
    cleanup();
}

// ── 12-8: restore 到已存在文件的目录 ─────────────────────

void test_restore_overwrites_existing_files() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_small.safetensors",
                  ckpt_dir + "/model.safetensors");

    mgr->save("overwrite-test", "v1", ckpt_dir);

    // 在目标目录预先写入一个同名但内容不同的文件
    std::string dest_dir = TEST_ROOT + "/dest_existing";
    fs::create_directories(dest_dir);
    {
        std::ofstream ofs(dest_dir + "/model.safetensors", std::ios::binary);
        ofs << "garbage data that should be overwritten";
    }

    auto restore_result = mgr->restore("overwrite-test", "v1", dest_dir);
    assert(restore_result.success);

    auto original = readEntireFile(ckpt_dir + "/model.safetensors");
    auto restored = readEntireFile(dest_dir + "/model.safetensors");
    assert(original == restored);

    std::cout << "  PASS: restore overwrites existing files correctly" << std::endl;
    cleanup();
}

// ── 12-9: 单 tensor 文件 ────────────────────────────────

void test_save_restore_single_tensor_file() {
    cleanup();
    auto mgr = makeManager();

    std::string ckpt_dir = TEST_ROOT + "/ckpt_src";
    fs::create_directories(ckpt_dir);
    fs::copy_file(std::string(TEST_DATA_DIR) + "/test_single.safetensors",
                  ckpt_dir + "/model.safetensors");

    auto save_result = mgr->save("single-tensor", "v1", ckpt_dir);
    assert(save_result.success);

    // 1 header + 1 tensor chunk
    assert(save_result.getValue().files[0].chunks.size() == 2);

    std::string dest_dir = TEST_ROOT + "/restored_single";
    auto restore_result = mgr->restore("single-tensor", "v1", dest_dir);
    assert(restore_result.success);

    auto original = readEntireFile(ckpt_dir + "/model.safetensors");
    auto restored = readEntireFile(dest_dir + "/model.safetensors");
    assert(original == restored);

    std::cout << "  PASS: single-tensor file save/restore byte-identical" << std::endl;
    cleanup();
}

// ── 12-10: 多文件 epoch 端到端 (save → restore → diff) ──

void test_e2e_epoch_save_restore_diff() {
    cleanup();
    auto mgr = makeManager();

    // epoch1: 4 个文件
    std::string epoch1_dir = std::string(TEST_DATA_DIR) + "/epoch1";
    auto save1 = mgr->save("e2e-model", "epoch-1", epoch1_dir);
    assert(save1.success);
    assert(save1.getValue().files.size() == 4);
    assert(save1.getValue().status == CheckpointStatus::AVAILABLE);

    // restore epoch1
    std::string dest1 = TEST_ROOT + "/e2e_restored_e1";
    assert(mgr->restore("e2e-model", "epoch-1", dest1).success);

    // 逐文件逐字节比较
    for (const auto& f : save1.getValue().files) {
        auto orig = readEntireFile(epoch1_dir + "/" + f.relative_path);
        auto rest = readEntireFile(dest1 + "/" + f.relative_path);
        assert(orig.size() == rest.size());
        assert(orig == rest);
    }

    // epoch2: 4 个文件，部分 tensor 修改
    std::string epoch2_dir = std::string(TEST_DATA_DIR) + "/epoch2";
    auto save2 = mgr->save("e2e-model", "epoch-2", epoch2_dir);
    assert(save2.success);

    std::string dest2 = TEST_ROOT + "/e2e_restored_e2";
    assert(mgr->restore("e2e-model", "epoch-2", dest2).success);

    for (const auto& f : save2.getValue().files) {
        auto orig = readEntireFile(epoch2_dir + "/" + f.relative_path);
        auto rest = readEntireFile(dest2 + "/" + f.relative_path);
        assert(orig.size() == rest.size());
        assert(orig == rest);
    }

    // list 应该返回 2 个 recipe
    auto list_result = mgr->list(std::string("e2e-model"));
    assert(list_result.success);
    assert(list_result.getValue().size() == 2);

    std::cout << "  PASS: end-to-end multi-epoch save→restore→diff all byte-identical" << std::endl;
    cleanup();
}

int main() {
    std::cout << "=== test_checkpoint_manager ===" << std::endl;

    test_save_single_file();
    test_save_multiple_files();
    test_save_recipe_persisted();
    test_save_blobs_exist();
    test_save_blob_content_matches();
    test_save_dedup();
    test_save_empty_dir();
    test_save_nonexistent_dir();
    test_save_chunk_structure();
    test_list_and_info();

    // Step 9: restore 测试
    test_restore_single_file_byte_identical();
    test_restore_multiple_files_byte_identical();
    test_restore_with_metadata_file();
    test_restore_nonexistent_recipe();
    test_restore_creates_dest_directory();
    test_restore_file_size_matches();
    test_restore_idempotent();
    test_restore_with_ref_source();
    test_restore_all_test_files();

    // Step 12: 边界情况与端到端测试
    std::cout << "\n--- Step 12: Boundary & E2E Tests ---" << std::endl;
    test_save_empty_model_name();
    test_save_empty_tag();
    test_save_model_with_slash();
    test_save_tag_with_backslash();
    test_save_restore_empty_tensor();
    test_save_restore_exact_chunk_size();
    test_save_restore_large_tensor_secondary_split();
    test_save_restore_mixed_directory();
    test_multi_epoch_dedup();
    test_save_same_data_two_tags_full_dedup();
    test_restore_overwrites_existing_files();
    test_save_restore_single_tensor_file();
    test_e2e_epoch_save_restore_diff();

    std::cout << "=== ALL PASSED ===" << std::endl;
    return 0;
}
