#ifndef CHECKSTORE_STORAGE_ENGINE_H
#define CHECKSTORE_STORAGE_ENGINE_H

#include "core/Common.h"
#include <string>
#include <vector>
#include <cstdint>

namespace checkstore {

// ── sha256 工具函数 ────────────────────────────────────────
// 返回 "sha256:<64位hex>" 格式的 blob_id
std::string sha256_blob_id(const std::vector<uint8_t>& data);

// 返回纯 64 位 hex 字符串
std::string sha256_hex(const std::vector<uint8_t>& data);

// ── StorageEngine 抽象接口 ─────────────────────────────────
class StorageEngine {
public:
    virtual ~StorageEngine() = default;

    virtual Result<bool> writeBlob(const std::string& blob_id,
                                    const std::vector<uint8_t>& data) = 0;
    virtual Result<std::vector<uint8_t>> readBlob(const std::string& blob_id) = 0;
    virtual bool blobExists(const std::string& blob_id) const = 0;
};

// ── LocalStorageEngine：本地文件系统实现 ───────────────────
class LocalStorageEngine : public StorageEngine {
public:
    explicit LocalStorageEngine(const std::string& root_path);

    Result<bool> writeBlob(const std::string& blob_id,
                            const std::vector<uint8_t>& data) override;
    Result<std::vector<uint8_t>> readBlob(const std::string& blob_id) override;
    bool blobExists(const std::string& blob_id) const override;

private:
    std::string root_path_;   // <root>/blobs/
    
    // 从 blob_id "sha256:abcdef..." 解析出文件路径 "<root>/blobs/ab/abcdef..."
    std::string blobPath(const std::string& blob_id) const;
    
    // 从 blob_id 提取纯 hex（去掉 "sha256:" 前缀）
    static std::string extractHex(const std::string& blob_id);
};

} // namespace checkstore

#endif // CHECKSTORE_STORAGE_ENGINE_H
