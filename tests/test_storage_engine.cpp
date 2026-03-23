#include "core/StorageEngine.h"
#include <cassert>
#include <iostream>
#include <filesystem>
#include <algorithm>

namespace fs = std::filesystem;
using namespace checkstore;

static const std::string TEST_ROOT = "/tmp/checkstore_test_storage";

static void cleanup() {
    fs::remove_all(TEST_ROOT);
}

void test_sha256_known_value() {
    // sha256("") = e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
    std::vector<uint8_t> empty;
    std::string hex = sha256_hex(empty);
    assert(hex == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    std::string blob_id = sha256_blob_id(empty);
    assert(blob_id == "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    std::cout << "  PASS: sha256 of empty data matches known value" << std::endl;
}

void test_sha256_nonempty() {
    // sha256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
    std::vector<uint8_t> abc = {'a', 'b', 'c'};
    std::string hex = sha256_hex(abc);
    assert(hex == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    std::cout << "  PASS: sha256 of 'abc' matches known value" << std::endl;
}

void test_write_and_read() {
    cleanup();
    LocalStorageEngine engine(TEST_ROOT);

    std::vector<uint8_t> data = {0x01, 0x02, 0x03, 0x04, 0xFF};
    std::string blob_id = sha256_blob_id(data);

    // 写入
    auto w = engine.writeBlob(blob_id, data);
    assert(w.success);

    // 存在
    assert(engine.blobExists(blob_id));

    // 读回
    auto r = engine.readBlob(blob_id);
    assert(r.success);
    assert(r.getValue() == data);

    std::cout << "  PASS: writeBlob -> blobExists -> readBlob roundtrip" << std::endl;
    cleanup();
}

void test_write_idempotent() {
    cleanup();
    LocalStorageEngine engine(TEST_ROOT);

    std::vector<uint8_t> data = {0xAA, 0xBB};
    std::string blob_id = sha256_blob_id(data);

    // 写两次，第二次应该幂等成功
    auto w1 = engine.writeBlob(blob_id, data);
    assert(w1.success);
    auto w2 = engine.writeBlob(blob_id, data);
    assert(w2.success);

    // 读回仍然正确
    auto r = engine.readBlob(blob_id);
    assert(r.success);
    assert(r.getValue() == data);

    std::cout << "  PASS: writeBlob is idempotent (write twice, one file)" << std::endl;
    cleanup();
}

void test_blob_not_exists() {
    cleanup();
    LocalStorageEngine engine(TEST_ROOT);

    assert(!engine.blobExists("sha256:0000000000000000000000000000000000000000000000000000000000000000"));

    std::cout << "  PASS: blobExists returns false for nonexistent blob" << std::endl;
    cleanup();
}

void test_read_nonexistent() {
    cleanup();
    LocalStorageEngine engine(TEST_ROOT);

    auto r = engine.readBlob("sha256:0000000000000000000000000000000000000000000000000000000000000000");
    assert(!r.success);
    assert(r.error.find("not found") != std::string::npos);

    std::cout << "  PASS: readBlob returns error for nonexistent blob" << std::endl;
    cleanup();
}

void test_directory_structure() {
    cleanup();
    LocalStorageEngine engine(TEST_ROOT);

    std::vector<uint8_t> data = {'h', 'e', 'l', 'l', 'o'};
    std::string blob_id = sha256_blob_id(data);
    // sha256("hello") = 2cf24dba...
    std::string hex = sha256_hex(data);

    engine.writeBlob(blob_id, data);

    // 验证目录结构: <root>/blobs/<前2位>/<完整hex>
    std::string expected_path = TEST_ROOT + "/blobs/" + hex.substr(0, 2) + "/" + hex;
    assert(fs::exists(expected_path));

    std::cout << "  PASS: blob stored at correct directory path (blobs/" 
              << hex.substr(0, 2) << "/...)" << std::endl;
    cleanup();
}

void test_no_tmp_files_left() {
    cleanup();
    LocalStorageEngine engine(TEST_ROOT);

    std::vector<uint8_t> data = {0x01};
    std::string blob_id = sha256_blob_id(data);
    engine.writeBlob(blob_id, data);

    // 遍历 blobs 目录，不应有 .tmp 文件
    for (auto& entry : fs::recursive_directory_iterator(TEST_ROOT + "/blobs")) {
        std::string name = entry.path().filename().string();
        assert(name.find(".tmp") == std::string::npos);
    }

    std::cout << "  PASS: no .tmp files left after write" << std::endl;
    cleanup();
}

void test_dedup_same_content() {
    cleanup();
    LocalStorageEngine engine(TEST_ROOT);

    std::vector<uint8_t> data = {0x10, 0x20, 0x30};
    std::string blob_id = sha256_blob_id(data);

    engine.writeBlob(blob_id, data);
    engine.writeBlob(blob_id, data);
    engine.writeBlob(blob_id, data);

    // blobs 目录下应只有 1 个文件
    int file_count = 0;
    for (auto& entry : fs::recursive_directory_iterator(TEST_ROOT + "/blobs")) {
        if (entry.is_regular_file()) {
            file_count++;
        }
    }
    assert(file_count == 1);

    std::cout << "  PASS: same data written 3 times produces only 1 blob file" << std::endl;
    cleanup();
}

int main() {
    std::cout << "=== test_storage_engine ===" << std::endl;

    test_sha256_known_value();
    test_sha256_nonempty();
    test_write_and_read();
    test_write_idempotent();
    test_blob_not_exists();
    test_read_nonexistent();
    test_directory_structure();
    test_no_tmp_files_left();
    test_dedup_same_content();

    std::cout << "=== ALL PASSED ===" << std::endl;
    return 0;
}
