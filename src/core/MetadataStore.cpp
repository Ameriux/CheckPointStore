#include "core/MetadataStore.h"
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace fs = std::filesystem;

namespace checkstore {

// ── 路径构造 ──────────────────────────────────────────────

std::string LocalMetadataStore::modelDir(const std::string& model) const {
    return root_path_ + "/" + model;
}

std::string LocalMetadataStore::recipePath(const std::string& model,
                                            const std::string& tag) const {
    return root_path_ + "/" + model + "/" + tag + "/recipe.json";
}

// ── 构造函数 ──────────────────────────────────────────────

LocalMetadataStore::LocalMetadataStore(const std::string& root_path)
    : root_path_(root_path + "/recipes") {
    fs::create_directories(root_path_);
}

// ── saveRecipe ────────────────────────────────────────────

Result<bool> LocalMetadataStore::saveRecipe(const Recipe& recipe) {
    std::string path = recipePath(recipe.model, recipe.tag);

    // 确保目录存在
    fs::path dir = fs::path(path).parent_path();
    try {
        fs::create_directories(dir);
    } catch (const fs::filesystem_error& e) {
        return Result<bool>::Err("Failed to create recipe directory: " + std::string(e.what()));
    }

    // 序列化为 JSON
    std::string json_str = recipe_to_json_string(recipe, 2);

    // 原子写入：先写 tmp 再 rename
    std::string tmp_path = path + ".tmp." + std::to_string(getpid());

    {
        std::ofstream ofs(tmp_path);
        if (!ofs.is_open()) {
            return Result<bool>::Err("Failed to create temp file: " + tmp_path);
        }
        ofs << json_str;
        if (!ofs.good()) {
            std::remove(tmp_path.c_str());
            return Result<bool>::Err("Failed to write recipe JSON to: " + tmp_path);
        }
    }

    try {
        fs::rename(tmp_path, path);
    } catch (const fs::filesystem_error& e) {
        std::remove(tmp_path.c_str());
        return Result<bool>::Err("Failed to rename temp file: " + std::string(e.what()));
    }

    return Result<bool>::Ok(true);
}

// ── getRecipe ─────────────────────────────────────────────

Result<Recipe> LocalMetadataStore::getRecipe(const std::string& model,
                                              const std::string& tag) {
    std::string path = recipePath(model, tag);

    if (!fs::exists(path)) {
        return Result<Recipe>::Err("Recipe not found: " + model + "/" + tag);
    }

    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return Result<Recipe>::Err("Failed to open recipe file: " + path);
    }

    std::string json_str((std::istreambuf_iterator<char>(ifs)),
                          std::istreambuf_iterator<char>());

    return recipe_from_json_string(json_str);
}

// ── listRecipes ───────────────────────────────────────────

Result<std::vector<Recipe>> LocalMetadataStore::listRecipes(
    const std::optional<std::string>& model) {

    std::vector<Recipe> results;

    if (!fs::exists(root_path_)) {
        return Result<std::vector<Recipe>>::Ok(std::move(results));
    }

    // 确定要扫描的 model 目录列表
    std::vector<std::string> model_dirs;

    if (model.has_value()) {
        // 只扫描指定 model
        std::string mdir = modelDir(model.value());
        if (fs::exists(mdir) && fs::is_directory(mdir)) {
            model_dirs.push_back(mdir);
        }
    } else {
        // 扫描所有 model
        for (auto& entry : fs::directory_iterator(root_path_)) {
            if (entry.is_directory()) {
                model_dirs.push_back(entry.path().string());
            }
        }
    }

    // 遍历每个 model 目录下的 tag 子目录
    for (const auto& mdir : model_dirs) {
        for (auto& tag_entry : fs::directory_iterator(mdir)) {
            if (!tag_entry.is_directory()) continue;

            std::string recipe_file = tag_entry.path().string() + "/recipe.json";
            if (!fs::exists(recipe_file)) continue;

            std::ifstream ifs(recipe_file);
            if (!ifs.is_open()) continue;

            std::string json_str((std::istreambuf_iterator<char>(ifs)),
                                  std::istreambuf_iterator<char>());

            auto r = recipe_from_json_string(json_str);
            if (r.success) {
                results.push_back(std::move(r.getValue()));
            }
        }
    }

    return Result<std::vector<Recipe>>::Ok(std::move(results));
}

} // namespace checkstore
