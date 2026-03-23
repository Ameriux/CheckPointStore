#include "core/SafetensorsParser.h"
#include <cassert>
#include <iostream>
#include <fstream>
#include <cstring>
#include <vector>
#include <cstdint>

using namespace checkstore;

// 辅助：获取测试数据目录路径（由 CMake 定义宏传入）
#ifndef TEST_DATA_DIR
#error "TEST_DATA_DIR must be defined"
#endif

static std::string testdata(const std::string& filename) {
    return std::string(TEST_DATA_DIR) + "/" + filename;
}

// 辅助：手工构造 safetensors 二进制文件
static void write_safetensors(const std::string& path,
                               const std::string& header_json,
                               const std::vector<uint8_t>& data) {
    std::ofstream ofs(path, std::ios::binary);
    uint64_t header_size = header_json.size();
    // little-endian 8 bytes
    uint8_t buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = static_cast<uint8_t>((header_size >> (i * 8)) & 0xFF);
    }
    ofs.write(reinterpret_cast<char*>(buf), 8);
    ofs.write(header_json.data(), header_json.size());
    ofs.write(reinterpret_cast<const char*>(data.data()), data.size());
}

void test_parse_small() {
    auto result = SafetensorsParser::parse(testdata("test_small.safetensors"));
    assert(result.success);
    const auto& idx = result.getValue();

    // 3 个 tensor
    assert(idx.tensors.size() == 3);
    assert(idx.data_region_start == 8 + idx.header_size);

    // 验证 tensor 按 data_offset_start 排序
    for (size_t i = 1; i < idx.tensors.size(); ++i) {
        assert(idx.tensors[i].data_offset_start >= idx.tensors[i - 1].data_offset_start);
    }

    // 查找各 tensor
    bool found_a = false, found_b = false, found_c = false;
    for (const auto& t : idx.tensors) {
        if (t.name == "weight_a") {
            found_a = true;
            assert(t.dtype == "F16");
            assert(t.shape.size() == 2);
            assert(t.shape[0] == 4 && t.shape[1] == 4);
            assert(t.data_offset_end - t.data_offset_start == 32);
        } else if (t.name == "weight_b") {
            found_b = true;
            assert(t.dtype == "F16");
            assert(t.shape[0] == 8 && t.shape[1] == 8);
            assert(t.data_offset_end - t.data_offset_start == 128);
        } else if (t.name == "weight_c") {
            found_c = true;
            assert(t.dtype == "F32");
            assert(t.shape[0] == 2 && t.shape[1] == 2);
            assert(t.data_offset_end - t.data_offset_start == 16);
        }
    }
    assert(found_a && found_b && found_c);

    // data_region_start 正确
    assert(idx.data_region_start > 8);

    // file_size = 8 + header_size + 总数据大小(32+128+16=176)
    assert(idx.file_size == idx.data_region_start + 176);

    std::cout << "  PASS: parse test_small.safetensors" << std::endl;
}

void test_parse_single() {
    auto result = SafetensorsParser::parse(testdata("test_single.safetensors"));
    assert(result.success);
    const auto& idx = result.getValue();

    assert(idx.tensors.size() == 1);
    assert(idx.tensors[0].name == "only_tensor");
    assert(idx.tensors[0].dtype == "BF16");
    assert(idx.tensors[0].shape.size() == 1);
    assert(idx.tensors[0].shape[0] == 16);
    assert(idx.tensors[0].data_offset_end - idx.tensors[0].data_offset_start == 32);

    std::cout << "  PASS: parse test_single.safetensors" << std::endl;
}

void test_parse_with_metadata() {
    auto result = SafetensorsParser::parse(testdata("test_with_metadata.safetensors"));
    assert(result.success);
    const auto& idx = result.getValue();

    // __metadata__ 应被跳过，只有 1 个 tensor
    assert(idx.tensors.size() == 1);
    assert(idx.tensors[0].name == "layer.weight");
    assert(idx.tensors[0].dtype == "F32");
    assert(idx.tensors[0].shape[0] == 3 && idx.tensors[0].shape[1] == 3);
    assert(idx.tensors[0].data_offset_end - idx.tensors[0].data_offset_start == 36);

    std::cout << "  PASS: parse test_with_metadata.safetensors (skips __metadata__)" << std::endl;
}

void test_parse_nonexistent() {
    auto result = SafetensorsParser::parse("/nonexistent/path.safetensors");
    assert(!result.success);
    assert(result.error.find("Cannot open") != std::string::npos);
    std::cout << "  PASS: parse nonexistent file returns error" << std::endl;
}

void test_parse_too_small() {
    // 创建一个不足 8 字节的文件
    std::string path = testdata("too_small.bin");
    {
        std::ofstream ofs(path, std::ios::binary);
        ofs.write("abc", 3);
    }
    auto result = SafetensorsParser::parse(path);
    assert(!result.success);
    assert(result.error.find("too small") != std::string::npos);
    std::remove(path.c_str());
    std::cout << "  PASS: parse too-small file returns error" << std::endl;
}

void test_parse_header_too_large() {
    // header_size 声明为 99999，但文件只有 16 字节
    std::string path = testdata("bad_header_size.bin");
    {
        std::ofstream ofs(path, std::ios::binary);
        uint64_t fake_size = 99999;
        uint8_t buf[8];
        for (int i = 0; i < 8; ++i)
            buf[i] = static_cast<uint8_t>((fake_size >> (i * 8)) & 0xFF);
        ofs.write(reinterpret_cast<char*>(buf), 8);
        ofs.write("deadbeef", 8);
    }
    auto result = SafetensorsParser::parse(path);
    assert(!result.success);
    assert(result.error.find("exceeds file size") != std::string::npos);
    std::remove(path.c_str());
    std::cout << "  PASS: parse header-too-large returns error" << std::endl;
}

void test_parse_invalid_json() {
    // 有效的 header_size 但 JSON 内容损坏
    std::string path = testdata("bad_json.bin");
    std::string bad_json = "{not valid json!!!}";
    write_safetensors(path, bad_json, {});
    auto result = SafetensorsParser::parse(path);
    assert(!result.success);
    assert(result.error.find("Invalid JSON") != std::string::npos);
    std::remove(path.c_str());
    std::cout << "  PASS: parse invalid JSON returns error" << std::endl;
}

void test_header_size_and_data_region() {
    // 验证 header_size 和 data_region_start 的精确计算
    auto result = SafetensorsParser::parse(testdata("test_small.safetensors"));
    assert(result.success);
    const auto& idx = result.getValue();

    // data_region_start 必须 = 8 + header_size
    assert(idx.data_region_start == 8 + idx.header_size);

    // raw_header_json 的长度必须 = header_size
    assert(idx.raw_header_json.size() == idx.header_size);

    std::cout << "  PASS: header_size and data_region_start are correct" << std::endl;
}

int main() {
    std::cout << "=== test_safetensors_parser ===" << std::endl;

    test_parse_small();
    test_parse_single();
    test_parse_with_metadata();
    test_parse_nonexistent();
    test_parse_too_small();
    test_parse_header_too_large();
    test_parse_invalid_json();
    test_header_size_and_data_region();

    std::cout << "=== ALL PASSED ===" << std::endl;
    return 0;
}
