#include "core/CheckpointManager.h"
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>

namespace fs = std::filesystem;

namespace checkstore {

// ── 构造函数 ──────────────────────────────────────────────

CheckpointManagerImpl::CheckpointManagerImpl(
    std::shared_ptr<MetadataStore> metadata_store,
    std::shared_ptr<StorageEngine> storage_engine,
    std::shared_ptr<CompressionEngine> compression_engine,
    uint64_t max_chunk_size)
    : metadata_store_(std::move(metadata_store)),
      storage_engine_(std::move(storage_engine)),
      compression_engine_(std::move(compression_engine)),
      max_chunk_size_(max_chunk_size) {}

// ── 辅助：扫描 .safetensors 文件 ──────────────────────────

Result<std::vector<std::string>> CheckpointManagerImpl::scanSafetensorsFiles(
    const std::string& dir_path) {

    if (!fs::exists(dir_path) || !fs::is_directory(dir_path)) {
        return Result<std::vector<std::string>>::Err(
            "Source path does not exist or is not a directory: " + dir_path);
    }

    std::vector<std::string> files;
    for (auto& entry : fs::recursive_directory_iterator(dir_path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            files.push_back(entry.path().string());
        }
    }

    if (files.empty()) {
        return Result<std::vector<std::string>>::Err(
            "No .safetensors files found in: " + dir_path);
    }

    std::sort(files.begin(), files.end());
    return Result<std::vector<std::string>>::Ok(std::move(files));
}

// ── 辅助：按 tensor 边界分块 ──────────────────────────────

std::vector<ChunkInfo> CheckpointManagerImpl::chunkifySafetensors(
    const SafetensorsIndex& index, uint64_t max_chunk_size) {

    std::vector<ChunkInfo> chunks;

    // Step 1: Header chunk
    ChunkInfo header_chunk;
    header_chunk.chunk_type = "header";
    header_chunk.sub_index = 0;
    header_chunk.file_offset = 0;
    header_chunk.length = index.data_region_start;  // 8 + header_size
    header_chunk.compression = "identity";
    chunks.push_back(std::move(header_chunk));

    // Step 2: Tensor chunks (tensors 已按 data_offset_start 排序)
    for (const auto& t : index.tensors) {
        uint64_t abs_offset = index.data_region_start + t.data_offset_start;
        uint64_t tensor_size = t.data_offset_end - t.data_offset_start;

        // 跳过零长度 tensor（data_offsets: [n, n]，合法但无数据）
        if (tensor_size == 0) {
            continue;
        }

        if (tensor_size <= max_chunk_size) {
            // 正常情况：一个 tensor 一个 chunk
            ChunkInfo c;
            c.chunk_type = "tensor";
            c.tensor_name = t.name;
            c.dtype = t.dtype;
            c.shape = t.shape;
            c.sub_index = 0;
            c.file_offset = abs_offset;
            c.length = tensor_size;
            c.compression = "identity";
            chunks.push_back(std::move(c));
        } else {
            // 超大 tensor：二级切分
            int sub = 0;
            uint64_t remaining = tensor_size;
            uint64_t cur_offset = abs_offset;
            while (remaining > 0) {
                uint64_t piece = std::min(max_chunk_size, remaining);
                ChunkInfo c;
                c.chunk_type = "tensor";
                c.tensor_name = t.name;
                c.dtype = t.dtype;
                c.shape = t.shape;
                c.sub_index = sub;
                c.file_offset = cur_offset;
                c.length = piece;
                c.compression = "identity";
                chunks.push_back(std::move(c));
                cur_offset += piece;
                remaining -= piece;
                sub++;
            }
        }
    }

    return chunks;
}

// ── 辅助：读取文件指定范围 ────────────────────────────────

Result<std::vector<uint8_t>> CheckpointManagerImpl::readFileRange(
    const std::string& file_path, uint64_t offset, uint64_t length) {

    // 零长度读取：直接返回空 vector，不执行 IO
    if (length == 0) {
        return Result<std::vector<uint8_t>>::Ok(std::vector<uint8_t>{});
    }

    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        return Result<std::vector<uint8_t>>::Err(
            "Failed to open file: " + file_path);
    }

    ifs.seekg(static_cast<std::streamoff>(offset));
    if (!ifs.good()) {
        return Result<std::vector<uint8_t>>::Err(
            "Failed to seek to offset " + std::to_string(offset) + " in: " + file_path);
    }

    std::vector<uint8_t> data(length);
    ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(length));
    if (static_cast<uint64_t>(ifs.gcount()) != length) {
        return Result<std::vector<uint8_t>>::Err(
            "Failed to read " + std::to_string(length) + " bytes from: " + file_path);
    }

    return Result<std::vector<uint8_t>>::Ok(std::move(data));
}

// ── 辅助：ISO8601 时间戳 ──────────────────────────────────

std::string CheckpointManagerImpl::currentTimestamp() {
    auto now = std::chrono::system_clock::now();
    auto time_t_now = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
    gmtime_r(&time_t_now, &tm_buf);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

// ── save 流程 ─────────────────────────────────────────────

Result<Recipe> CheckpointManagerImpl::save(
    const std::string& model, const std::string& tag,
    const std::string& src_path) {

    // Step 0: 校验 model / tag
    if (model.empty()) {
        return Result<Recipe>::Err("Model name must not be empty");
    }
    if (tag.empty()) {
        return Result<Recipe>::Err("Tag must not be empty");
    }
    auto containsInvalid = [](const std::string& s) {
        for (char c : s) {
            if (c == '/' || c == '\\' || c == '\0') return true;
        }
        return false;
    };
    if (containsInvalid(model)) {
        return Result<Recipe>::Err(
            "Model name contains invalid characters (/, \\, or null): " + model);
    }
    if (containsInvalid(tag)) {
        return Result<Recipe>::Err(
            "Tag contains invalid characters (/, \\, or null): " + tag);
    }

    // Step 1: 扫描目录
    auto scan_result = scanSafetensorsFiles(src_path);
    if (!scan_result.success) {
        return Result<Recipe>::Err(scan_result.error);
    }
    const auto& files = scan_result.getValue();

    // Step 2: 初始化 Recipe
    Recipe recipe;
    recipe.model = model;
    recipe.tag = tag;
    recipe.created_at = currentTimestamp();
    recipe.status = CheckpointStatus::UPLOADING;
    recipe.max_chunk_size_bytes = max_chunk_size_;
    recipe.original_size_bytes = 0;
    recipe.stored_size_bytes = 0;

    // 持久化初始状态
    auto save_init = metadata_store_->saveRecipe(recipe);
    if (!save_init.success) {
        return Result<Recipe>::Err("Failed to save initial recipe: " + save_init.error);
    }

    // Step 3: 逐文件处理
    for (const auto& file_path : files) {
        // 计算相对路径
        std::string relative_path = fs::relative(file_path, src_path).string();
        uint64_t file_size = fs::file_size(file_path);

        // 解析 safetensors header
        auto parse_result = SafetensorsParser::parse(file_path);
        if (!parse_result.success) {
            recipe.status = CheckpointStatus::FAILED;
            metadata_store_->saveRecipe(recipe);
            return Result<Recipe>::Err(
                "Failed to parse " + relative_path + ": " + parse_result.error);
        }
        const auto& index = parse_result.getValue();

        // 按 tensor 边界分块
        auto chunk_list = chunkifySafetensors(index, max_chunk_size_);

        // 创建 FileRecipeEntry
        FileRecipeEntry file_entry;
        file_entry.relative_path = relative_path;
        file_entry.original_size = file_size;
        file_entry.header_size = index.header_size;

        recipe.original_size_bytes += file_size;

        // 逐 chunk 处理
        for (auto& chunk : chunk_list) {
            // 读取原始数据
            auto read_result = readFileRange(file_path, chunk.file_offset, chunk.length);
            if (!read_result.success) {
                recipe.status = CheckpointStatus::FAILED;
                metadata_store_->saveRecipe(recipe);
                return Result<Recipe>::Err(
                    "Failed to read chunk from " + relative_path + ": " + read_result.error);
            }
            auto& raw_data = read_result.getValue();

            // 编码（identity 透传）
            auto encode_result = compression_engine_->encode(raw_data, chunk.compression);
            if (!encode_result.success) {
                recipe.status = CheckpointStatus::FAILED;
                metadata_store_->saveRecipe(recipe);
                return Result<Recipe>::Err(
                    "Failed to encode chunk: " + encode_result.error);
            }
            auto& encoded_data = encode_result.getValue();

            // 计算 blob_id 并去重写入
            std::string blob_id = sha256_blob_id(encoded_data);
            if (!storage_engine_->blobExists(blob_id)) {
                auto write_result = storage_engine_->writeBlob(blob_id, encoded_data);
                if (!write_result.success) {
                    recipe.status = CheckpointStatus::FAILED;
                    metadata_store_->saveRecipe(recipe);
                    return Result<Recipe>::Err(
                        "Failed to write blob: " + write_result.error);
                }
            }

            recipe.stored_size_bytes += encoded_data.size();

            // 填充 ChunkInfo 的 source
            chunk.source.type = ChunkSource::Type::BLOB;
            chunk.source.blob_id = blob_id;

            file_entry.chunks.push_back(std::move(chunk));
        }

        recipe.files.push_back(std::move(file_entry));
    }

    // Step 4: 收尾
    recipe.status = CheckpointStatus::AVAILABLE;
    auto save_final = metadata_store_->saveRecipe(recipe);
    if (!save_final.success) {
        return Result<Recipe>::Err("Failed to save final recipe: " + save_final.error);
    }

    return Result<Recipe>::Ok(std::move(recipe));
}

// ── 辅助：解析 REF source → blob_id ──────────────────────

Result<std::string> CheckpointManagerImpl::resolveRefToBlobId(const ChunkSource& source) {
    // 读取被引用的 Recipe
    auto ref_recipe_result = metadata_store_->getRecipe(source.ref_model, source.ref_tag);
    if (!ref_recipe_result.success) {
        return Result<std::string>::Err(
            "Failed to load referenced recipe (" + source.ref_model + "/" +
            source.ref_tag + "): " + ref_recipe_result.error);
    }
    const auto& ref_recipe = ref_recipe_result.getValue();

    // 校验状态
    if (ref_recipe.status != CheckpointStatus::AVAILABLE) {
        return Result<std::string>::Err(
            "Referenced recipe (" + source.ref_model + "/" + source.ref_tag +
            ") is not AVAILABLE");
    }

    // 在被引用 Recipe 中按 (relative_path, tensor_name, sub_index) 查找 chunk
    for (const auto& file_entry : ref_recipe.files) {
        if (file_entry.relative_path != source.ref_relative_path) {
            continue;
        }
        for (const auto& chunk : file_entry.chunks) {
            // header chunk: tensor_name 为空，REF 的 ref_tensor_name 也为空
            bool name_match = (chunk.tensor_name == source.ref_tensor_name);
            bool sub_match = (chunk.sub_index == source.ref_sub_index);
            if (name_match && sub_match) {
                // 原型阶段强制一级引用：REF 指向的 chunk 必须是 BLOB
                if (chunk.source.type != ChunkSource::Type::BLOB) {
                    return Result<std::string>::Err(
                        "REF target chunk is not a BLOB (chained REF not supported in prototype)");
                }
                return Result<std::string>::Ok(std::string(chunk.source.blob_id));
            }
        }
    }

    return Result<std::string>::Err(
        "REF target not found: " + source.ref_relative_path + " / " +
        source.ref_tensor_name + " sub_index=" + std::to_string(source.ref_sub_index));
}

// ── 辅助：写入文件指定偏移 ────────────────────────────────

Result<bool> CheckpointManagerImpl::writeFileRange(
    std::ofstream& ofs, const std::vector<uint8_t>& data, uint64_t offset) {

    ofs.seekp(static_cast<std::streamoff>(offset));
    if (!ofs.good()) {
        return Result<bool>::Err(
            "Failed to seek to offset " + std::to_string(offset));
    }

    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
    if (!ofs.good()) {
        return Result<bool>::Err(
            "Failed to write " + std::to_string(data.size()) + " bytes at offset " +
            std::to_string(offset));
    }

    return Result<bool>::Ok(true);
}

// ── restore 流程（Step 9 实现）─────────────────────────────

Result<bool> CheckpointManagerImpl::restore(
    const std::string& model, const std::string& tag,
    const std::string& dest_path) {

    // Step 1: 读取 Recipe
    auto recipe_result = metadata_store_->getRecipe(model, tag);
    if (!recipe_result.success) {
        return Result<bool>::Err(
            "Failed to load recipe: " + recipe_result.error);
    }
    auto& recipe = recipe_result.getValue();

    // 校验状态
    if (recipe.status != CheckpointStatus::AVAILABLE) {
        return Result<bool>::Err(
            "Recipe status is not AVAILABLE (current: " +
            to_string(recipe.status) + ")");
    }

    // 创建目标目录
    std::error_code ec;
    fs::create_directories(dest_path, ec);
    if (ec) {
        return Result<bool>::Err(
            "Failed to create destination directory: " + ec.message());
    }

    // Step 2: 逐文件重建
    for (const auto& file_entry : recipe.files) {
        std::string dest_file = (fs::path(dest_path) / file_entry.relative_path).string();

        // 创建文件父目录（支持子目录结构）
        fs::create_directories(fs::path(dest_file).parent_path(), ec);
        if (ec) {
            return Result<bool>::Err(
                "Failed to create parent directory for: " + dest_file + ": " + ec.message());
        }

        // 创建并预分配文件
        {
            std::ofstream touch(dest_file, std::ios::binary | std::ios::trunc);
            if (!touch.is_open()) {
                return Result<bool>::Err(
                    "Failed to create file: " + dest_file);
            }
            // 预分配：seek 到末尾写一个字节，使文件达到 original_size
            if (file_entry.original_size > 0) {
                touch.seekp(static_cast<std::streamoff>(file_entry.original_size - 1));
                char zero = 0;
                touch.write(&zero, 1);
            }
        }

        // 打开文件用于写入各 chunk
        std::ofstream ofs(dest_file, std::ios::binary | std::ios::in | std::ios::out);
        if (!ofs.is_open()) {
            return Result<bool>::Err(
                "Failed to open file for writing: " + dest_file);
        }

        // 按 file_offset 升序处理每个 chunk
        // chunks 在 save 时已按 file_offset 顺序存储，但为安全起见可排序
        auto sorted_chunks = file_entry.chunks;
        std::sort(sorted_chunks.begin(), sorted_chunks.end(),
            [](const ChunkInfo& a, const ChunkInfo& b) {
                return a.file_offset < b.file_offset;
            });

        for (const auto& chunk : sorted_chunks) {
            // 解析来源，获取 encoded_data
            std::vector<uint8_t> encoded_data;

            if (chunk.source.type == ChunkSource::Type::BLOB) {
                // BLOB: 直接从 StorageEngine 读取
                auto read_result = storage_engine_->readBlob(chunk.source.blob_id);
                if (!read_result.success) {
                    return Result<bool>::Err(
                        "Failed to read blob " + chunk.source.blob_id + ": " +
                        read_result.error);
                }
                encoded_data = std::move(read_result.getValue());

            } else if (chunk.source.type == ChunkSource::Type::REF) {
                // REF: 解析引用链，找到最终 blob_id，再读取
                auto blob_id_result = resolveRefToBlobId(chunk.source);
                if (!blob_id_result.success) {
                    return Result<bool>::Err(
                        "Failed to resolve REF: " + blob_id_result.error);
                }
                auto read_result = storage_engine_->readBlob(blob_id_result.getValue());
                if (!read_result.success) {
                    return Result<bool>::Err(
                        "Failed to read blob for REF " + blob_id_result.getValue() +
                        ": " + read_result.error);
                }
                encoded_data = std::move(read_result.getValue());
            }

            // 解码
            auto decode_result = compression_engine_->decode(encoded_data, chunk.compression);
            if (!decode_result.success) {
                return Result<bool>::Err(
                    "Failed to decode chunk: " + decode_result.error);
            }
            const auto& raw_data = decode_result.getValue();

            // 校验解码后长度
            if (raw_data.size() != chunk.length) {
                return Result<bool>::Err(
                    "Decoded data size mismatch: expected " +
                    std::to_string(chunk.length) + " but got " +
                    std::to_string(raw_data.size()));
            }

            // 写入文件指定偏移
            auto write_result = writeFileRange(ofs, raw_data, chunk.file_offset);
            if (!write_result.success) {
                return Result<bool>::Err(
                    "Failed to write chunk to " + dest_file + ": " + write_result.error);
            }
        }

        ofs.close();

        // 验证恢复后的文件大小
        uint64_t actual_size = fs::file_size(dest_file);
        if (actual_size != file_entry.original_size) {
            return Result<bool>::Err(
                "Restored file size mismatch for " + file_entry.relative_path +
                ": expected " + std::to_string(file_entry.original_size) +
                " but got " + std::to_string(actual_size));
        }
    }

    // Step 3: 收尾
    return Result<bool>::Ok(true);
}

// ── list / info（Step 10 实现）─────────────────────────────

Result<std::vector<Recipe>> CheckpointManagerImpl::list(
    const std::optional<std::string>& model) {
    return metadata_store_->listRecipes(model);
}

Result<Recipe> CheckpointManagerImpl::info(
    const std::string& model, const std::string& tag) {
    return metadata_store_->getRecipe(model, tag);
}

} // namespace checkstore
