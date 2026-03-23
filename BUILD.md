# BUILD.md — CheckStore 构建与运行指南（适用于任意机器、从头开始）

本文档提供一份简明、稳健且可移植的构建与运行指导，适用于把仓库克隆到任意机器后从零开始配置并运行 CheckStore 的 CLI。

注意：请在执行本指南前删除历史的 build 目录（若存在），以避免 CMake 缓存中的旧绝对路径导致错误。

---

## 1. 前提条件

- CMake >= 3.16（推荐最新稳定版）
- C++ 编译器（GCC/Clang/MSVC）
- OpenSSL 开发包（libssl-dev / openssl）
- Ninja（可选，但推荐加速构建）
- Python（用于测试脚本，可选）

Linux (Debian/Ubuntu) 安装示例：

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libssl-dev ninja-build
```

macOS（Homebrew）：

```bash
brew install cmake openssl ninja
```

Windows（使用 vcpkg 或者在 VS 中安装 C++）：
- 推荐使用 vcpkg 管理依赖：`vcpkg install openssl:x64-windows`

---

## 2. 克隆仓库

```bash
git clone <repo-url> CheckPointStore
cd CheckPointStore
```

（如果已存在旧的 build 目录，先删除：`rm -rf build`）

---

## 3. 为什么会出现 `CMakeCache.txt` 路径不匹配错误

错误示例：

```
CMake Error: The current CMakeCache.txt directory /home/you/..../build/CMakeCache.txt is different than the directory /old/path/..../build where CMakeCache.txt was created.
```

原因：上次运行 CMake 时生成的 CMakeCache.txt 中保存了当时的源路径或其它配置，之后如果把代码迁移到新目录而仍然重用旧的 build 目录，就会出现路径不一致。

解决办法（任意一种）：
- 最简单：删除整个 build 目录再重新配置：`rm -rf build`
- 或仅删除 CMakeCache：`rm -f build/CMakeCache.txt`
- 强烈建议：始终用 `-S` / `-B` 指定源目录和构建目录来避免混淆（见下）

---

## 4. 推荐的构建流程（跨平台、稳健）

在项目根目录下执行：

```bash
# 使用 CMake 的 -S (source) 和 -B (build) 明确指定目录
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DOPENSSL_ROOT_DIR=/path/to/openssl  # 根据需要指定

# 然后构建
cmake --build build -- -j$(nproc)
```

说明：
- 使用 `-S . -B build` 可以避免 CMake 在错误目录下查找缓存
- 指定 `-G Ninja` 或 `-G "Unix Makefiles"`，若未安装 Ninja 则省略或使用 Make
- 如果 OpenSSL 在非标准路径，设置 `-DOPENSSL_ROOT_DIR=` 指向安装目录

举例（Ubuntu，默认 OpenSSL）：

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Windows（使用 vcpkg）：

```bash
cmake -S . -B build -G "Visual Studio 16 2019" -A x64 -DCMAKE_TOOLCHAIN_FILE=/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
```

---

## 5. 运行测试

构建完成后：

```bash
# 在构建目录运行全部测试
ctest --test-dir build --output-on-failure

# 或直接运行特定测试可执行文件
./build/test_checkpoint_manager
```

---

## 6. 使用 CLI（checkstore）

编译成功后，可在 build 目录下找到可执行文件 `checkstore`：

```bash
# 查看帮助
./build/checkstore --help

# 保存 checkpoint（示例）
./build/checkstore save -m my-model -t v1 -p /path/to/checkpoint_files/

# 列表
./build/checkstore list

# 恢复
./build/checkstore restore -m my-model -t v1 -d /path/to/restore_dir/
```

注意：如果希望永久改变默认存储根目录，可以在命令中添加 `--root /your/storage/path`。

---

## 7. 从头迁移到新机器后的完整步骤

1. 在新机器上安装依赖（见第 1 节）。
2. 克隆代码：`git clone ... && cd CheckPointStore`
3. 确保没有遗留 build：`rm -rf build`
4. 配置构建：`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`
5. 构建：`cmake --build build -- -j$(nproc)`
6. 运行测试：`ctest --test-dir build --output-on-failure`
7. 使用 CLI：`./build/checkstore --help`

---

## 8. 常见问题与诊断

- CMake 找不到 OpenSSL：
  - 指定 `-DOPENSSL_ROOT_DIR=/path/to/openssl`
  - 或安装系统的 openssl dev 包（libssl-dev）

- `CMakeCache.txt` 路径不匹配：删除 build 或 CMakeCache.txt 后重新运行 `cmake -S . -B build`

- 编译内存不足或链接失败：降低并行度：`cmake --build build -- -j1`

- 运行时缺少库：检查 `ldd ./build/checkstore`（Linux） 或 `otool -L`（macOS）

---

## 9. 其它建议

- 推荐在 CI 中使用与本地相同的构建命令（-S / -B），避免在开发主目录和 CI 工作目录间迁移 build 目录。
- 将 third-party 依赖通过包管理器（apt/homebrew/vcpkg）安装，避免手动编译。
- 若需要对 checkstore 做二次开发，使用 `cmake --build build --target <target>` 构建单个目标更高效。

---

如需我把 README 中的示例脚本 demo.sh 修改为基于当前仓库路径并兼容本机，我可以继续帮你生成。

