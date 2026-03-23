# CheckStore — Tensor-Aware Checkpoint Storage System

> 面向大模型训练场景的 Checkpoint 存储与恢复系统原型

CheckStore 是一个高效的 Checkpoint 管理系统，能够**按 tensor 边界**智能切分 safetensors 文件，实现内容寻址去重存储与精确还原。系统理解 safetensors 文件的内部结构，以 tensor 为最小存储单元，为后续差分压缩与跨 checkpoint 聚合优化奠定基础。

---

## 目录

- [功能特性](#功能特性)
- [系统架构](#系统架构)
- [核心概念](#核心概念)
  - [Tensor-Aware 分块](#tensor-aware-分块)
  - [Recipe](#recipe)
  - [Content-Addressable Blob Store](#content-addressable-blob-store)
- [构建与安装](#构建与安装)
- [使用方法](#使用方法)
  - [save — 保存 Checkpoint](#save--保存-checkpoint)
  - [restore — 恢复 Checkpoint](#restore--恢复-checkpoint)
  - [list — 列出已保存的 Checkpoint](#list--列出已保存的-checkpoint)
  - [info — 查看 Checkpoint 详情](#info--查看-checkpoint-详情)
- [存储目录结构](#存储目录结构)
- [去重机制](#去重机制)
- [测试](#测试)
- [设计决策与未来扩展](#设计决策与未来扩展)

---

## 功能特性

- **Tensor-Aware 分块**：按 safetensors 文件的 tensor 边界切分，每个 chunk 对应一个完整的 tensor 数据块，不跨 tensor 截断
- **内容寻址去重**：基于 SHA-256 的 blob store，相同 tensor 内容自动去重，仅存一份
- **逐字节精确还原**：restore 后的文件与原始文件完全一致（binary identical）
- **超大 Tensor 二级切分**：单个 tensor 超过可配置阈值（默认 512 MiB）时自动二级切分，控制内存上限
- **多文件 Checkpoint 支持**：一个 Checkpoint 可包含多个 safetensors 文件，支持 sharded model 场景
- **Recipe 元数据管理**：每个 Checkpoint 生成一份 Recipe（JSON），记录完整的分块信息与 blob 映射关系
- **REF 引用机制**：Recipe 中的 chunk 可引用其他 Checkpoint 的 tensor，支持跨版本共享（原型阶段所有 chunk 均为 BLOB 类型）
- **压缩引擎可插拔**：原型阶段使用 `identity`（透传），接口预留 `zipnn`、`xor-delta` 等 tensor 级压缩

---

## 系统架构

```
┌──────────────────────────────────────────────────────────────┐
│                         CLI Client                           │
│    checkstore save / restore / list / info                   │
└─────────────────────────┬────────────────────────────────────┘
                          │
┌─────────────────────────▼────────────────────────────────────┐
│                   Checkpoint Manager                          │
│  · 协调 save / restore 完整流程                               │
│  · 调用 SafetensorsParser 解析文件结构                         │
│  · 驱动 CompressionEngine 逐 Chunk 编/解码                    │
│  · 驱动 StorageEngine 逐 Chunk 读写 blob                      │
│  · 通过 MetadataStore 读写 Recipe                             │
└──┬──────────┬──────────────┬──────────────┬──────────────────┘
   │          │              │              │
┌──▼────┐ ┌──▼────────┐ ┌───▼──────┐ ┌────▼───────────────┐
│Safet. │ │ Metadata  │ │ Storage  │ │ Compression Engine │
│Parser │ │ Store     │ │ Engine   │ │ (identity 透传)    │
│       │ │ (Recipe   │ │ (blob    │ │                    │
│       │ │  JSON I/O)│ │  读写)   │ └────────────────────┘
└───────┘ └───────────┘ └──────────┘
```

### 组件职责

| 组件 | 职责 |
|------|------|
| **SafetensorsParser** | 解析 safetensors 文件 header，提取 tensor 索引（name, dtype, shape, data_offsets）。只读取 header（通常几十 KB），不加载 tensor 数据 |
| **CheckpointManager** | 核心协调器。save 时：解析 → 分块 → 逐 chunk 编码写 blob → 生成 Recipe。restore 时：读 Recipe → 逐 chunk 读 blob 解码 → 按偏移写入目标文件 |
| **MetadataStore** | Recipe 的持久化与查询，存储为 JSON 文件，路径：`<root>/recipes/<model>/<tag>/recipe.json` |
| **StorageEngine** | blob 的内容寻址存储，路径：`<root>/blobs/<sha256前2位>/<完整sha256>`，原子写入（先 tmp 再 rename），天然去重 |
| **CompressionEngine** | 对单个 chunk 执行编码/解码。原型实现 `identity`（透传），接口预留差分压缩扩展 |

---

## 核心概念

### Tensor-Aware 分块

传统的固定字节切分（如 256 MiB 一块）会截断 tensor 数据，导致无法做 tensor 级差分压缩、无法精准读取单个 tensor、偏移漂移导致去重失效等问题。

CheckStore 按 **tensor 边界** 切分 safetensors 文件：

```
safetensors 文件结构：
┌───────────────┬──────────────────────┬─────────────────────────────────┐
│ 8 bytes       │ header_size bytes    │ tensor 数据区                    │
│ header_size   │ JSON header          │ [tensor_0][tensor_1]...[tensor_N]│
│ (little-end.) │                      │ 紧密排列，无填充                 │
└───────────────┴──────────────────────┴─────────────────────────────────┘

分块结果：
  chunk 0: [8B size + JSON header]   ← header chunk
  chunk 1: [tensor_0 完整数据]        ← tensor chunk
  chunk 2: [tensor_1 完整数据]        ← tensor chunk
  ...
  chunk N+1: [tensor_N 完整数据]      ← tensor chunk
```

**优势**：
- 每个 chunk = 完整 tensor，可按 `tensor_name` 精准定位
- 未变化的 tensor 自动 SHA-256 去重，不受偏移漂移影响
- 为后续 xor-delta 差分压缩提供天然对齐的输入

**超大 Tensor 二级切分**：当单个 tensor 超过 `max_chunk_size`（默认 512 MiB）时，按该阈值做二级切分，每片标记 `sub_index`，控制单次 IO 内存上限。

### Recipe

Recipe 是描述"如何存储/还原一个 Checkpoint"的元数据文档，是系统的核心数据结构：

```json
{
  "model": "llama-7b",
  "tag": "epoch-10",
  "created_at": "2026-03-12T10:00:00Z",
  "status": "AVAILABLE",
  "max_chunk_size_bytes": 536870912,
  "original_size_bytes": 14000000000,
  "stored_size_bytes": 9800000000,
  "files": [
    {
      "relative_path": "model-00001.safetensors",
      "original_size": 2147483648,
      "header_size": 32768,
      "chunks": [
        {
          "chunk_type": "header",
          "sub_index": 0,
          "file_offset": 0,
          "length": 32776,
          "source": { "type": "blob", "blob_id": "sha256:b1c2d3..." },
          "compression": "identity"
        },
        {
          "chunk_type": "tensor",
          "tensor_name": "model.layers.0.self_attn.q_proj.weight",
          "dtype": "BF16",
          "shape": [4096, 4096],
          "sub_index": 0,
          "file_offset": 32776,
          "length": 33554432,
          "source": { "type": "blob", "blob_id": "sha256:ff01a2..." },
          "compression": "identity"
        }
      ]
    }
  ]
}
```

**Chunk Source 类型**：

| 类型 | 说明 |
|------|------|
| `BLOB` | 数据存储在 blob store 中，通过 `blob_id` 定位 |
| `REF` | 引用另一个 Checkpoint 的某个 tensor chunk，通过 `(model, tag, relative_path, tensor_name, sub_index)` 五元组定位 |

**生命周期状态**：

```
UPLOADING ──→ AVAILABLE
     └──────→ FAILED
```

### Content-Addressable Blob Store

所有 chunk 数据以 SHA-256 哈希作为标识，存储在 blob store 中：

- **去重**：相同内容的 chunk（无论来自哪个 Checkpoint）只存一份
- **原子写入**：先写 `.tmp` 文件，再 `rename`，防止脏写
- **幂等**：对已存在的 blob 写入操作直接跳过

---

## 构建与安装

### 前置要求

- **C++17** 兼容的编译器（GCC 8+, Clang 10+, Apple Clang 12+）
- **CMake** 3.16+
- **OpenSSL**（用于 SHA-256 计算）
- **网络连接**（首次构建时 CMake FetchContent 会自动下载 [nlohmann/json](https://github.com/nlohmann/json)）

### 构建步骤

```bash
cd CheckPointStore

# 配置
cmake -B build

# 编译
cmake --build build

# 运行测试
cd build && ctest --output-on-failure && cd ..
```

编译产物：
- `build/checkstore` — CLI 可执行文件
- `build/libcheckstore_core.a` — 核心静态库

### 生成测试数据

测试数据文件已包含在 `tests/testdata/` 目录中。如需重新生成：

```bash
# 生成基础测试数据（需要 Python 3 + safetensors + torch）
python3 tests/gen_test_safetensors.py

# 生成边界测试数据（纯 Python，无外部依赖）
python3 tests/gen_boundary_test_data.py tests/testdata
```

---

## 使用方法

### 全局选项

```bash
checkstore [--root <path>] <command> [options]
```

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `--root <path>` | 存储根目录 | `~/.checkstore` |

### save — 保存 Checkpoint

将一个包含 safetensors 文件的目录保存到系统中。

```bash
checkstore save --model <model> --tag <tag> --path <dir>
```

| 参数 | 缩写 | 说明 |
|------|------|------|
| `--model` | `-m` | 模型名称 |
| `--tag` | `-t` | 标签/版本名 |
| `--path` | `-p` | Checkpoint 源目录路径 |

**示例**：

```bash
# 保存一个 checkpoint
checkstore save --model llama-7b --tag epoch-1 --path ./checkpoint_epoch1/

# 使用自定义存储目录
checkstore --root /data/checkstore save -m llama-7b -t epoch-2 -p ./checkpoint_epoch2/
```

**输出示例**：

```
Saving checkpoint llama-7b:epoch-1 from ./checkpoint_epoch1/ ...
Done.
  Model:          llama-7b
  Tag:            epoch-1
  Files:          3
  Chunks:         19
  Original size:  4.50 GiB
  Stored size:    4.50 GiB
```

### restore — 恢复 Checkpoint

从系统中恢复一个 Checkpoint 到指定目录。还原后的文件与原始文件**逐字节一致**。

```bash
checkstore restore --model <model> --tag <tag> --dest <dir>
```

| 参数 | 缩写 | 说明 |
|------|------|------|
| `--model` | `-m` | 模型名称 |
| `--tag` | `-t` | 标签/版本名 |
| `--dest` | `-d` | 目标恢复目录（自动创建） |

**示例**：

```bash
checkstore restore --model llama-7b --tag epoch-1 --dest ./restored_checkpoint/
```

### list — 列出已保存的 Checkpoint

```bash
checkstore list [--model <model>]
```

| 参数 | 缩写 | 说明 |
|------|------|------|
| `--model` | `-m` | 按模型名称过滤（可选） |

**示例**：

```bash
# 列出所有 checkpoint
checkstore list

# 只列出某个模型的 checkpoint
checkstore list --model llama-7b
```

**输出示例**：

```
MODEL               TAG                 STATUS        FILES   CHUNKS    ORIGINAL      STORED
----------------------------------------------------------------------------------------------------
llama-7b            epoch-1             AVAILABLE     3       19        4.50 GiB      4.50 GiB
llama-7b            epoch-2             AVAILABLE     3       19        4.50 GiB      4.50 GiB
mistral-7b          v1                  AVAILABLE     2       12        2.80 GiB      2.80 GiB
```

### info — 查看 Checkpoint 详情

以缩进 JSON 格式输出完整的 Recipe 信息，包括每个文件的所有 chunk 详情。

```bash
checkstore info --model <model> --tag <tag>
```

**示例**：

```bash
checkstore info --model llama-7b --tag epoch-1
```

---

## 存储目录结构

```
<root>/                               # 默认 ~/.checkstore
├── recipes/
│   └── <model>/
│       └── <tag>/
│           └── recipe.json           # Checkpoint 的完整 Recipe
└── blobs/
    ├── a3/
    │   └── a3f1c2d4e5f6...           # 某个 tensor/header 的数据
    └── 7e/
        └── 7e9b01f3a2b1...           # 另一个 blob
```

- **recipes/** — 按 `model/tag` 组织的 Recipe JSON 文件
- **blobs/** — 按 SHA-256 前 2 字符分桶的 blob 文件，内容寻址

---

## 去重机制

CheckStore 在 tensor chunk 粒度实现自动去重：

1. **同一 Checkpoint 内去重**：如果两个 safetensors 文件包含相同 tensor 数据，blob 只存一份
2. **跨 Checkpoint 去重**：不同版本的 Checkpoint 中未变化的 tensor 自动共享 blob

**示例场景**：

```
Epoch 1: save → 6 个 tensor → 6 个 blob (假设每个 tensor 都不同)
Epoch 2: save → 6 个 tensor，其中 5 个与 epoch-1 相同
  → 只产生 1 个新 blob（变化的 tensor）
  → 另外 5 个 tensor 的 sha256 与 epoch-1 相同，去重跳过
```

由于按 tensor 边界切分，不存在"偏移漂移导致相同 tensor 的 SHA-256 不同"的问题。即使前面的 tensor 在新版本中被删除或大小变了，后面 tensor 的 chunk 内容不受影响。

---

## 测试

项目包含多层次的测试：

```bash
cd build

# 运行全部测试
ctest --output-on-failure

# 运行单个测试
./test_common
./test_safetensors_parser
./test_recipe
./test_storage_engine
./test_metadata_store
./test_compression_engine
./test_checkpoint_manager
```

### 测试矩阵

| 测试目标 | 测试文件 | 覆盖内容 |
|----------|----------|----------|
| Common 基础类型 | `test_common.cpp` | `Result<T>` 模板、`CheckpointStatus` 枚举转换 |
| SafetensorsParser | `test_safetensors_parser.cpp` | header 解析、tensor 索引、错误处理 |
| Recipe 序列化 | `test_recipe.cpp` | JSON 往返转换、BLOB/REF source、边界情况 |
| StorageEngine | `test_storage_engine.cpp` | blob 写入/读取/去重/幂等性 |
| MetadataStore | `test_metadata_store.cpp` | Recipe 持久化/查询/覆盖写入 |
| CompressionEngine | `test_compression_engine.cpp` | identity 编解码、不支持的 method 错误 |
| CheckpointManager | `test_checkpoint_manager.cpp` | save/restore 端到端、去重验证、多文件、边界情况 |

### 测试数据

`tests/testdata/` 目录包含：

| 文件/目录 | 说明 |
|-----------|------|
| `test_small.safetensors` | 多 tensor 小文件 |
| `test_single.safetensors` | 单 tensor 文件 |
| `test_with_metadata.safetensors` | 含 `__metadata__` 的文件 |
| `boundary_exact_chunk.safetensors` | tensor 大小恰好等于测试 max_chunk_size |
| `boundary_large_tensor.safetensors` | tensor 超过 max_chunk_size，触发二级切分 |
| `empty_tensor/` | 包含 0 字节 tensor 的文件 |
| `epoch1/`, `epoch2/` | 多文件模拟 checkpoint，epoch2 部分 tensor 修改，用于去重验证 |
| `mixed_dir/` | 包含 safetensors 和非 safetensors 文件的混合目录 |

---

## 设计决策与未来扩展

### 为什么按 Tensor 边界切分而非固定字节

| 对比维度 | 固定字节切分 | Tensor 边界切分 |
|----------|-------------|----------------|
| Tensor 完整性 | ❌ 会截断 tensor | ✅ 每个 chunk = 完整 tensor |
| 精准读取 | ❌ 需还原整文件再解析 | ✅ 按 tensor_name 直接定位 |
| 去重稳定性 | ❌ 偏移漂移导致 sha256 变化 | ✅ 不受前面 tensor 变化影响 |
| 差分压缩 | ❌ 数据不对齐，无法做 tensor 级 xor-delta | ✅ 天然对齐，输入完整且 shape 一致 |
| 部分恢复 | ❌ 无法只恢复某些 tensor | ✅ 可按 tensor 选择性恢复 |

### 原型阶段简化策略

- 压缩方法固定为 `identity`（透传），后续可替换为 `zipnn`、`xor-delta` 等
- 所有 chunk source 均为 `BLOB`，后续引入差分分析可使用 `REF`
- 不含删除、GC、守护进程、并发调度等功能

### 未来扩展路径

1. **差分压缩（xor-delta）**：利用相邻 epoch 同名 tensor 的高度相似性，做 XOR 差分后压缩，只需修改 CompressionEngine 和 save 策略逻辑
2. **Container 聚合压缩**：将多个 checkpoint 的同名 tensor 打包压缩，扩展 ChunkSource 增加 `CONTAINER` 类型
3. **文件级快速跳过**：在 FileRecipeEntry 中增加 `file_hash`，整文件 sha256 相同时直接复制 chunk 信息
4. **并行 IO**：逐 chunk 处理天然支持并行化
5. **远程存储后端**：StorageEngine 接口可扩展为 S3、HDFS 等远程实现

---

## 项目结构

```
CheckPointStore/
├── CMakeLists.txt                    # 构建配置
├── main.cpp                          # CLI 入口
├── include/
│   ├── cli/
│   │   └── CLI.h                     # CLI 命令解析
│   └── core/
│       ├── Common.h                  # Result<T>, CheckpointStatus
│       ├── SafetensorsParser.h       # safetensors 解析器
│       ├── Recipe.h                  # Recipe 数据结构
│       ├── MetadataStore.h           # Recipe 持久化接口
│       ├── StorageEngine.h           # Blob 存储接口
│       ├── CompressionEngine.h       # 压缩引擎接口
│       └── CheckpointManager.h       # 核心流程协调器
├── src/
│   ├── cli/
│   │   └── CLI.cpp
│   └── core/
│       ├── Common.cpp
│       ├── SafetensorsParser.cpp
│       ├── Recipe.cpp
│       ├── MetadataStore.cpp
│       ├── StorageEngine.cpp
│       ├── CompressionEngine.cpp
│       └── CheckpointManager.cpp
└── tests/
    ├── gen_test_safetensors.py       # 测试数据生成（需 torch）
    ├── gen_boundary_test_data.py     # 边界测试数据生成（纯 Python）
    ├── test_common.cpp
    ├── test_safetensors_parser.cpp
    ├── test_recipe.cpp
    ├── test_storage_engine.cpp
    ├── test_metadata_store.cpp
    ├── test_compression_engine.cpp
    ├── test_checkpoint_manager.cpp
    └── testdata/                     # 测试用 safetensors 文件
```

---

## License

本项目为原型系统，暂未指定开源许可证。
