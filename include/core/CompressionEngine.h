#ifndef CHECKSTORE_COMPRESSION_ENGINE_H
#define CHECKSTORE_COMPRESSION_ENGINE_H

#include "core/Common.h"
#include <string>
#include <vector>
#include <cstdint>

namespace checkstore {

// ── CompressionEngine 抽象接口 ─────────────────────────────
class CompressionEngine {
public:
    virtual ~CompressionEngine() = default;

    // 无基准压缩（原型使用）
    virtual Result<std::vector<uint8_t>> encode(
        const std::vector<uint8_t>& raw_data,
        const std::string& method) = 0;

    virtual Result<std::vector<uint8_t>> decode(
        const std::vector<uint8_t>& encoded_data,
        const std::string& method) = 0;

    // 有基准的差分压缩（后续扩展，原型返回 not implemented）
    virtual Result<std::vector<uint8_t>> encodeWithBase(
        const std::vector<uint8_t>& raw_data,
        const std::vector<uint8_t>& base_data,
        const std::string& method) = 0;

    virtual Result<std::vector<uint8_t>> decodeWithBase(
        const std::vector<uint8_t>& encoded_data,
        const std::vector<uint8_t>& base_data,
        const std::string& method) = 0;

    virtual std::vector<std::string> supportedMethods() const = 0;
};

// ── IdentityCompressionEngine：透传实现 ───────────────────
class IdentityCompressionEngine : public CompressionEngine {
public:
    Result<std::vector<uint8_t>> encode(
        const std::vector<uint8_t>& raw_data,
        const std::string& method) override;

    Result<std::vector<uint8_t>> decode(
        const std::vector<uint8_t>& encoded_data,
        const std::string& method) override;

    Result<std::vector<uint8_t>> encodeWithBase(
        const std::vector<uint8_t>& raw_data,
        const std::vector<uint8_t>& base_data,
        const std::string& method) override;

    Result<std::vector<uint8_t>> decodeWithBase(
        const std::vector<uint8_t>& encoded_data,
        const std::vector<uint8_t>& base_data,
        const std::string& method) override;

    std::vector<std::string> supportedMethods() const override;
};

} // namespace checkstore

#endif // CHECKSTORE_COMPRESSION_ENGINE_H
