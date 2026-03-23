#!/usr/bin/env python3
"""生成 Step 12 边界测试用 safetensors 文件（不依赖 torch）

生成以下测试数据:
  1. boundary_exact_chunk.safetensors   — tensor 大小恰好等于 max_chunk_size
  2. boundary_large_tensor.safetensors  — tensor 大于 max_chunk_size，触发二级切分
  3. empty_tensor/                      — 包含 0 字节 tensor 的文件
  4. epoch1/                            — 模拟真实多文件 checkpoint (epoch 1)
  5. epoch2/                            — 模拟真实多文件 checkpoint (epoch 2)，部分 tensor 修改
  6. mixed_dir/                         — 包含 .safetensors 和非 safetensors 文件的混合目录
"""
import json
import struct
import os
import sys


def make_safetensors(tensors_info, output_path, metadata=None):
    """
    tensors_info: list of (name, dtype, shape, data_bytes)
    metadata: optional dict for __metadata__ key
    """
    header = {}
    if metadata:
        header["__metadata__"] = metadata

    offset = 0
    all_data = b""
    for name, dtype, shape, data in tensors_info:
        size = len(data)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size]
        }
        all_data += data
        offset += size

    header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_size = len(header_json)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(struct.pack("<Q", header_size))  # 8 bytes little-endian
        f.write(header_json)
        f.write(all_data)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)

    # ── 1. boundary_exact_chunk.safetensors ──
    # 使用小 max_chunk_size (1024 bytes) 做测试
    # tensor 大小恰好 = 1024 bytes
    exact_data = os.urandom(1024)
    make_safetensors(
        [("exact_tensor", "F32", [256], exact_data)],
        os.path.join(out_dir, "boundary_exact_chunk.safetensors")
    )

    # ── 2. boundary_large_tensor.safetensors ──
    # tensor 大小 = 2560 bytes，当 max_chunk_size=1024 时触发二级切分 (3 sub-chunks)
    large_data = os.urandom(2560)
    make_safetensors(
        [("large_tensor", "F32", [640], large_data)],
        os.path.join(out_dir, "boundary_large_tensor.safetensors")
    )

    # ── 3. empty_tensor/ ──
    # 包含 0 字节 tensor 的文件（data_offsets: [0, 0]）
    empty_dir = os.path.join(out_dir, "empty_tensor")
    os.makedirs(empty_dir, exist_ok=True)
    make_safetensors(
        [("zero_tensor", "F32", [0], b"")],
        os.path.join(empty_dir, "empty.safetensors")
    )

    # ── 4. epoch1/ — 多文件模拟 checkpoint ──
    # 3 个文件，每文件含多个 tensor，使用确定性数据 (seed)
    import random
    rng1 = random.Random(42)
    epoch1_dir = os.path.join(out_dir, "epoch1")
    os.makedirs(epoch1_dir, exist_ok=True)

    # 生成确定性随机数据
    def det_random(rng, size):
        return bytes(rng.getrandbits(8) for _ in range(size))

    # 文件 1: 3 个 tensor
    shared_weight_a = det_random(rng1, 512)
    shared_weight_b = det_random(rng1, 256)
    unique_e1_c     = det_random(rng1, 128)
    make_safetensors([
        ("layer0.weight", "F16", [16, 16], shared_weight_a),
        ("layer0.bias",   "F16", [16],     shared_weight_b),
        ("layer1.weight", "F32", [4, 8],   unique_e1_c),
    ], os.path.join(epoch1_dir, "model-00001.safetensors"))

    # 文件 2: 2 个 tensor
    shared_weight_d = det_random(rng1, 1024)
    shared_weight_e = det_random(rng1, 64)
    make_safetensors([
        ("layer2.weight", "BF16", [16, 32], shared_weight_d),
        ("layer2.bias",   "F32",  [16],     shared_weight_e),
    ], os.path.join(epoch1_dir, "model-00002.safetensors"))

    # 文件 3: 1 个 tensor
    shared_weight_f = det_random(rng1, 2048)
    make_safetensors([
        ("embedding.weight", "F16", [64, 16], shared_weight_f),
    ], os.path.join(epoch1_dir, "model-00003.safetensors"))

    # ── 5. epoch2/ — 部分 tensor 修改 ──
    # layer0.weight 和 layer0.bias 不变 (共享 epoch1 数据)
    # layer1.weight 变化
    # layer2 不变
    # embedding 不变
    rng2 = random.Random(99)
    epoch2_dir = os.path.join(out_dir, "epoch2")
    os.makedirs(epoch2_dir, exist_ok=True)

    modified_e2_c = det_random(rng2, 128)  # 不同的随机种子 → 不同数据
    make_safetensors([
        ("layer0.weight", "F16", [16, 16], shared_weight_a),  # 不变
        ("layer0.bias",   "F16", [16],     shared_weight_b),  # 不变
        ("layer1.weight", "F32", [4, 8],   modified_e2_c),    # 变化!
    ], os.path.join(epoch2_dir, "model-00001.safetensors"))

    make_safetensors([
        ("layer2.weight", "BF16", [16, 32], shared_weight_d),  # 不变
        ("layer2.bias",   "F32",  [16],     shared_weight_e),  # 不变
    ], os.path.join(epoch2_dir, "model-00002.safetensors"))

    make_safetensors([
        ("embedding.weight", "F16", [64, 16], shared_weight_f),  # 不变
    ], os.path.join(epoch2_dir, "model-00003.safetensors"))

    # ── 6. mixed_dir/ — 包含非 safetensors 文件 ──
    mixed_dir = os.path.join(out_dir, "mixed_dir")
    os.makedirs(mixed_dir, exist_ok=True)
    make_safetensors(
        [("mixed_tensor", "F32", [4, 4], os.urandom(64))],
        os.path.join(mixed_dir, "model.safetensors")
    )
    # 非 safetensors 文件，应被忽略
    with open(os.path.join(mixed_dir, "config.json"), "w") as f:
        json.dump({"model_type": "test"}, f)
    with open(os.path.join(mixed_dir, "README.md"), "w") as f:
        f.write("# Test model\n")
    with open(os.path.join(mixed_dir, "optimizer.bin"), "wb") as f:
        f.write(os.urandom(256))

    print(f"Generated boundary test data in {out_dir}")
    print(f"  boundary_exact_chunk.safetensors  (tensor=1024B)")
    print(f"  boundary_large_tensor.safetensors  (tensor=2560B, needs secondary split at 1024B)")
    print(f"  empty_tensor/empty.safetensors     (zero-size tensor)")
    print(f"  epoch1/  (3 files, 6 tensors)")
    print(f"  epoch2/  (3 files, 6 tensors, 1 modified)")
    print(f"  mixed_dir/ (1 safetensors + 3 non-safetensors files)")


if __name__ == "__main__":
    main()
