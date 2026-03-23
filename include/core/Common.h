#ifndef CHECKSTORE_COMMON_H
#define CHECKSTORE_COMMON_H

#include <string>
#include <optional>
#include <stdexcept>

namespace checkstore {

// ── Result<T>: 统一的错误处理模板 ──────────────────────────
template <typename T>
struct Result {
    bool success;
    std::string error;
    std::optional<T> value;

    // 成功构造
    static Result Ok(T val) {
        return Result{true, "", std::move(val)};
    }

    // 失败构造
    static Result Err(const std::string& msg) {
        return Result{false, msg, std::nullopt};
    }

    // 获取值（成功时），失败时抛异常
    const T& getValue() const {
        if (!success) {
            throw std::runtime_error("Result::getValue() called on error: " + error);
        }
        return value.value();
    }

    T& getValue() {
        if (!success) {
            throw std::runtime_error("Result::getValue() called on error: " + error);
        }
        return value.value();
    }
};

// ── CheckpointStatus 枚举 ──────────────────────────────────
enum class CheckpointStatus {
    UPLOADING,
    AVAILABLE,
    RESTORING,
    FAILED
};

// 枚举 ↔ 字符串 转换
std::string to_string(CheckpointStatus status);
CheckpointStatus checkpoint_status_from_string(const std::string& s);

} // namespace checkstore

#endif // CHECKSTORE_COMMON_H
