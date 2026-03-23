cmake_minimum_required(VERSION 3.16)
project(CheckStore VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ── 第三方依赖 ──────────────────────────────────────────────
include(FetchContent)

# nlohmann/json
FetchContent_Declare(
    json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
)
FetchContent_MakeAvailable(json)

# ── 头文件搜索路径 ──────────────────────────────────────────
include_directories(${PROJECT_SOURCE_DIR}/include)

# ── 源文件列表 ──────────────────────────────────────────────
set(CORE_SOURCES
    src/core/Common.cpp
    src/core/SafetensorsParser.cpp
    src/core/Recipe.cpp
    src/core/MetadataStore.cpp
    src/core/StorageEngine.cpp
    src/core/CompressionEngine.cpp
    src/core/CheckpointManager.cpp
)

set(CLI_SOURCES
    src/cli/CLI.cpp
)

# ── 主可执行目标 ────────────────────────────────────────────
add_executable(checkstore
    main.cpp
    ${CORE_SOURCES}
    ${CLI_SOURCES}
)

target_link_libraries(checkstore PRIVATE nlohmann_json::nlohmann_json)

# Link OpenSSL libcrypto for SHA256 on non-macOS platforms
find_package(OpenSSL REQUIRED)
if(OpenSSL_FOUND)
    target_link_libraries(checkstore PRIVATE OpenSSL::Crypto)
endif()

# ── 测试 ────────────────────────────────────────────────────
enable_testing()

# 核心库（不含 main.cpp），供测试链接
add_library(checkstore_core STATIC
    ${CORE_SOURCES}
)
target_link_libraries(checkstore_core PUBLIC nlohmann_json::nlohmann_json OpenSSL::Crypto)
target_include_directories(checkstore_core PUBLIC ${PROJECT_SOURCE_DIR}/include)

# Step 2: Common 基础类型测试
add_executable(test_common tests/test_common.cpp)
target_link_libraries(test_common PRIVATE checkstore_core)
add_test(NAME test_common COMMAND test_common)

# Step 3: SafetensorsParser 测试
add_executable(test_safetensors_parser tests/test_safetensors_parser.cpp)
target_link_libraries(test_safetensors_parser PRIVATE checkstore_core)
target_compile_definitions(test_safetensors_parser PRIVATE
    TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/testdata"
)
add_test(NAME test_safetensors_parser COMMAND test_safetensors_parser)

# Step 4: Recipe 结构体与 JSON 序列化测试
add_executable(test_recipe tests/test_recipe.cpp)
target_link_libraries(test_recipe PRIVATE checkstore_core)
add_test(NAME test_recipe COMMAND test_recipe)

# Step 5: StorageEngine 测试
add_executable(test_storage_engine tests/test_storage_engine.cpp)
target_link_libraries(test_storage_engine PRIVATE checkstore_core)
add_test(NAME test_storage_engine COMMAND test_storage_engine)

# Step 6: MetadataStore 测试
add_executable(test_metadata_store tests/test_metadata_store.cpp)
target_link_libraries(test_metadata_store PRIVATE checkstore_core)
add_test(NAME test_metadata_store COMMAND test_metadata_store)

# Step 7: CompressionEngine 测试
add_executable(test_compression_engine tests/test_compression_engine.cpp)
target_link_libraries(test_compression_engine PRIVATE checkstore_core)
add_test(NAME test_compression_engine COMMAND test_compression_engine)

# Step 8: CheckpointManager 测试
add_executable(test_checkpoint_manager tests/test_checkpoint_manager.cpp)
target_link_libraries(test_checkpoint_manager PRIVATE checkstore_core)
target_compile_definitions(test_checkpoint_manager PRIVATE
    TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/testdata"
)
add_test(NAME test_checkpoint_manager COMMAND test_checkpoint_manager)
