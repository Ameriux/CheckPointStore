#include "core/StorageEngine.h"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <filesystem>
#include <cstdio>
#include <unistd.h>

// macOS 自带 CommonCrypto，无需额外安装 OpenSSL
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/sha.h>
#endif

namespace fs = std::filesystem;

namespace checkstore {

// ── sha256 工具函数 ────────────────────────────────────────

std::string sha256_hex(const std::vector<uint8_t>& data) {
#ifdef __APPLE__
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), hash);
    const int digest_len = CC_SHA256_DIGEST_LENGTH;
#else
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(data.data(), data.size(), hash);
    const int digest_len = SHA256_DIGEST_LENGTH;
#endif

    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < digest_len; ++i) {
        oss << std::setw(2) << static_cast<int>(hash[i]);
    }
    return oss.str();
}

std::string sha256_blob_id(const std::vector<uint8_t>& data) {
    return "sha256:" + sha256_hex(data);
}

// ── LocalStorageEngine ────────────────────────────────────

std::string LocalStorageEngine::extractHex(const std::string& blob_id) {
    // "sha256:abcdef..." → "abcdef..."
    const std::string prefix = "sha256:";
    if (blob_id.substr(0, prefix.size()) == prefix) {
        return blob_id.substr(prefix.size());
    }
    return blob_id;
}

std::string LocalStorageEngine::blobPath(const std::string& blob_id) const {
    std::string hex = extractHex(blob_id);
    // <root>/blobs/<前2字符>/<完整hex>
    return root_path_ + "/" + hex.substr(0, 2) + "/" + hex;
}

LocalStorageEngine::LocalStorageEngine(const std::string& root_path)
    : root_path_(root_path + "/blobs") {
    fs::create_directories(root_path_);
}

Result<bool> LocalStorageEngine::writeBlob(const std::string& blob_id,
                                            const std::vector<uint8_t>& data) {
    std::string path = blobPath(blob_id);

    // 幂等：已存在则跳过
    if (fs::exists(path)) {
        return Result<bool>::Ok(true);
    }

    // 确保子目录存在
    fs::path dir = fs::path(path).parent_path();
    try {
        fs::create_directories(dir);
    } catch (const fs::filesystem_error& e) {
        return Result<bool>::Err("Failed to create blob directory: " + std::string(e.what()));
    }

    // 原子写入：先写临时文件，再 rename
    std::string tmp_path = path + ".tmp." + std::to_string(getpid());

    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        if (!ofs.is_open()) {
            return Result<bool>::Err("Failed to create temp file: " + tmp_path);
        }
        ofs.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
        if (!ofs.good()) {
            std::remove(tmp_path.c_str());
            return Result<bool>::Err("Failed to write blob data to: " + tmp_path);
        }
    }

    // 原子 rename
    try {
        fs::rename(tmp_path, path);
    } catch (const fs::filesystem_error& e) {
        std::remove(tmp_path.c_str());
        return Result<bool>::Err("Failed to rename temp file: " + std::string(e.what()));
    }

    return Result<bool>::Ok(true);
}

Result<std::vector<uint8_t>> LocalStorageEngine::readBlob(const std::string& blob_id) {
    std::string path = blobPath(blob_id);

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return Result<std::vector<uint8_t>>::Err("Blob not found: " + blob_id);
    }

    // 获取文件大小
    ifs.seekg(0, std::ios::end);
    auto size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);

    std::vector<uint8_t> data(static_cast<size_t>(size));
    ifs.read(reinterpret_cast<char*>(data.data()), size);
    if (!ifs.good()) {
        return Result<std::vector<uint8_t>>::Err("Failed to read blob: " + blob_id);
    }

    return Result<std::vector<uint8_t>>::Ok(std::move(data));
}

bool LocalStorageEngine::blobExists(const std::string& blob_id) const {
    return fs::exists(blobPath(blob_id));
}

} // namespace checkstore
