#include "core/CompressionEngine.h"
#include <cassert>
#include <iostream>
#include <numeric>

using namespace checkstore;

void test_encode_identity() {
    IdentityCompressionEngine engine;
    std::vector<uint8_t> data = {0x01, 0x02, 0x03, 0xFF, 0x00};

    auto r = engine.encode(data, "identity");
    assert(r.success);
    assert(r.getValue() == data);

    std::cout << "  PASS: encode(identity) returns data unchanged" << std::endl;
}

void test_decode_identity() {
    IdentityCompressionEngine engine;
    std::vector<uint8_t> data = {0xAA, 0xBB, 0xCC};

    auto r = engine.decode(data, "identity");
    assert(r.success);
    assert(r.getValue() == data);

    std::cout << "  PASS: decode(identity) returns data unchanged" << std::endl;
}

void test_roundtrip() {
    IdentityCompressionEngine engine;
    std::vector<uint8_t> data = {0x10, 0x20, 0x30, 0x40, 0x50};

    auto encoded = engine.encode(data, "identity");
    assert(encoded.success);

    auto decoded = engine.decode(encoded.getValue(), "identity");
    assert(decoded.success);
    assert(decoded.getValue() == data);

    std::cout << "  PASS: encode -> decode roundtrip preserves data" << std::endl;
}

void test_empty_data() {
    IdentityCompressionEngine engine;
    std::vector<uint8_t> empty;

    auto enc = engine.encode(empty, "identity");
    assert(enc.success);
    assert(enc.getValue().empty());

    auto dec = engine.decode(empty, "identity");
    assert(dec.success);
    assert(dec.getValue().empty());

    std::cout << "  PASS: encode/decode of empty data works" << std::endl;
}

void test_large_data() {
    IdentityCompressionEngine engine;
    std::vector<uint8_t> data(1024 * 1024); // 1 MiB
    std::iota(data.begin(), data.end(), 0);

    auto enc = engine.encode(data, "identity");
    assert(enc.success);
    assert(enc.getValue() == data);

    auto dec = engine.decode(enc.getValue(), "identity");
    assert(dec.success);
    assert(dec.getValue() == data);

    std::cout << "  PASS: encode/decode of 1 MiB data works" << std::endl;
}

void test_unsupported_method_encode() {
    IdentityCompressionEngine engine;
    std::vector<uint8_t> data = {0x01};

    auto r = engine.encode(data, "zstd");
    assert(!r.success);
    assert(r.error.find("Unsupported") != std::string::npos);

    std::cout << "  PASS: encode with unsupported method returns error" << std::endl;
}

void test_unsupported_method_decode() {
    IdentityCompressionEngine engine;
    std::vector<uint8_t> data = {0x01};

    auto r = engine.decode(data, "xor-delta");
    assert(!r.success);
    assert(r.error.find("Unsupported") != std::string::npos);

    std::cout << "  PASS: decode with unsupported method returns error" << std::endl;
}

void test_encode_with_base_not_implemented() {
    IdentityCompressionEngine engine;
    std::vector<uint8_t> data = {0x01};
    std::vector<uint8_t> base = {0x02};

    auto r = engine.encodeWithBase(data, base, "identity");
    assert(!r.success);
    assert(r.error.find("not implemented") != std::string::npos);

    std::cout << "  PASS: encodeWithBase returns not implemented" << std::endl;
}

void test_decode_with_base_not_implemented() {
    IdentityCompressionEngine engine;
    std::vector<uint8_t> data = {0x01};
    std::vector<uint8_t> base = {0x02};

    auto r = engine.decodeWithBase(data, base, "identity");
    assert(!r.success);
    assert(r.error.find("not implemented") != std::string::npos);

    std::cout << "  PASS: decodeWithBase returns not implemented" << std::endl;
}

void test_supported_methods() {
    IdentityCompressionEngine engine;
    auto methods = engine.supportedMethods();

    assert(methods.size() == 1);
    assert(methods[0] == "identity");

    std::cout << "  PASS: supportedMethods returns {\"identity\"}" << std::endl;
}

int main() {
    std::cout << "=== test_compression_engine ===" << std::endl;

    test_encode_identity();
    test_decode_identity();
    test_roundtrip();
    test_empty_data();
    test_large_data();
    test_unsupported_method_encode();
    test_unsupported_method_decode();
    test_encode_with_base_not_implemented();
    test_decode_with_base_not_implemented();
    test_supported_methods();

    std::cout << "=== ALL PASSED ===" << std::endl;
    return 0;
}
