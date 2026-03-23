#ifndef CHECKSTORE_CHECKPOINT_MANAGER_H
#define CHECKSTORE_CHECKPOINT_MANAGER_H

#include "core/Common.h"
#include "core/Recipe.h"
#include "core/SafetensorsParser.h"
#include "core/MetadataStore.h"
#include "core/StorageEngine.h"
#include "core/CompressionEngine.h"
#include <string>
#include <vector>
#include <optional>
#include <memory>

namespace checkstore {

// ── CheckpointManager 抽象接口 ─────────────────────────────
class CheckpointManager {
public:
    virtual ~CheckpointManager() = default;

    virtual Result<Recipe> save(
        const std::string& model, const std::string& tag,
        const std::string& src_path) = 0;

    virtual Result<bool> restore(
        const std::string& model, const std::string& tag,
        const std::string& dest_path) = 0;

    virtual Result<std::vector<Recipe>> list(
        const std::optional<std::string>& model = std::nullopt) = 0;

    virtual Result<Recipe> info(
        const std::string& model, const std::string& tag) = 0;
};

// ── CheckpointManagerImpl ──────────────────────────────────
class CheckpointManagerImpl : public CheckpointManager {
public:
    CheckpointManagerImpl(
        std::shared_ptr<MetadataStore> metadata_store,
        std::shared_ptr<StorageEngine> storage_engine,
        std::shared_ptr<CompressionEngine> compression_engine,
        uint64_t max_chunk_size = 536870912  // 512 MiB
    );

    Result<Recipe> save(
        const std::string& model, const std::string& tag,
        const std::string& src_path) override;

    Result<bool> restore(
        const std::string& model, const std::string& tag,
        const std::string& dest_path) override;

    Result<std::vector<Recipe>> list(
        const std::optional<std::string>& model = std::nullopt) override;

    Result<Recipe> info(
        const std::string& model, const std::string& tag) override;

private:
    std::shared_ptr<MetadataStore>     metadata_store_;
    std::shared_ptr<StorageEngine>     storage_engine_;
    std::shared_ptr<CompressionEngine> compression_engine_;
    uint64_t                           max_chunk_size_;

    // 扫描目录下所有 .safetensors 文件，按文件名排序
    static Result<std::vector<std::string>> scanSafetensorsFiles(
        const std::string& dir_path);

    // 按 tensor 边界生成 chunk 列表（含超大 tensor 二级切分）
    static std::vector<ChunkInfo> chunkifySafetensors(
        const SafetensorsIndex& index, uint64_t max_chunk_size);

    // 从文件指定 offset 读取 length 字节
    static Result<std::vector<uint8_t>> readFileRange(
        const std::string& file_path, uint64_t offset, uint64_t length);

    // 获取当前 ISO8601 时间字符串
    static std::string currentTimestamp();

    // 解析 REF source：查找被引用 Recipe 中对应 chunk 的 blob_id
    Result<std::string> resolveRefToBlobId(const ChunkSource& source);

    // 将数据写入文件指定偏移处
    static Result<bool> writeFileRange(
        std::ofstream& ofs, const std::vector<uint8_t>& data, uint64_t offset);
};

} // namespace checkstore

#endif // CHECKSTORE_CHECKPOINT_MANAGER_H
