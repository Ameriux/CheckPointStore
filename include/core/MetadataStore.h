#ifndef CHECKSTORE_METADATA_STORE_H
#define CHECKSTORE_METADATA_STORE_H

#include "core/Common.h"
#include "core/Recipe.h"
#include <string>
#include <vector>
#include <optional>

namespace checkstore {

// ── MetadataStore 抽象接口 ─────────────────────────────────
class MetadataStore {
public:
    virtual ~MetadataStore() = default;

    virtual Result<bool> saveRecipe(const Recipe& recipe) = 0;
    virtual Result<Recipe> getRecipe(const std::string& model, const std::string& tag) = 0;
    virtual Result<std::vector<Recipe>> listRecipes(
        const std::optional<std::string>& model = std::nullopt) = 0;
};

// ── LocalMetadataStore：本地文件系统实现 ───────────────────
//    路径: <root>/recipes/<model>/<tag>/recipe.json
class LocalMetadataStore : public MetadataStore {
public:
    explicit LocalMetadataStore(const std::string& root_path);

    Result<bool> saveRecipe(const Recipe& recipe) override;
    Result<Recipe> getRecipe(const std::string& model, const std::string& tag) override;
    Result<std::vector<Recipe>> listRecipes(
        const std::optional<std::string>& model = std::nullopt) override;

private:
    std::string root_path_;   // <root>/recipes/

    // 构造 recipe.json 的完整路径
    std::string recipePath(const std::string& model, const std::string& tag) const;

    // 构造 model 目录路径
    std::string modelDir(const std::string& model) const;
};

} // namespace checkstore

#endif // CHECKSTORE_METADATA_STORE_H
