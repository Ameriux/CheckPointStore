#include "core/CompressionEngine.h"

namespace checkstore {

// ── IdentityCompressionEngine ─────────────────────────────

Result<std::vector<uint8_t>> IdentityCompressionEngine::encode(
    const std::vector<uint8_t>& raw_data,
    const std::string& method) {
    if (method != "identity") {
        return Result<std::vector<uint8_t>>::Err(
            "Unsupported compression method: " + method);
    }
    return Result<std::vector<uint8_t>>::Ok(raw_data);
}

Result<std::vector<uint8_t>> IdentityCompressionEngine::decode(
    const std::vector<uint8_t>& encoded_data,
    const std::string& method) {
    if (method != "identity") {
        return Result<std::vector<uint8_t>>::Err(
            "Unsupported compression method: " + method);
    }
    return Result<std::vector<uint8_t>>::Ok(encoded_data);
}

Result<std::vector<uint8_t>> IdentityCompressionEngine::encodeWithBase(
    const std::vector<uint8_t>& /*raw_data*/,
    const std::vector<uint8_t>& /*base_data*/,
    const std::string& /*method*/) {
    return Result<std::vector<uint8_t>>::Err(
        "encodeWithBase is not implemented in prototype");
}

Result<std::vector<uint8_t>> IdentityCompressionEngine::decodeWithBase(
    const std::vector<uint8_t>& /*encoded_data*/,
    const std::vector<uint8_t>& /*base_data*/,
    const std::string& /*method*/) {
    return Result<std::vector<uint8_t>>::Err(
        "decodeWithBase is not implemented in prototype");
}

std::vector<std::string> IdentityCompressionEngine::supportedMethods() const {
    return {"identity"};
}

} // namespace checkstore
