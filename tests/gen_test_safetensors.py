#!/usr/bin/env python3
"""生成测试用 safetensors 文件（不依赖 torch）"""
import json
import struct
import os
import sys

def make_safetensors(tensors_info, output_path):
    """
    tensors_info: list of (name, dtype, shape, data_bytes)
    """
    header = {}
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

    with open(output_path, "wb") as f:
        f.write(struct.pack("<Q", header_size))  # 8 bytes little-endian
        f.write(header_json)
        f.write(all_data)

def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)

    # --- test_small.safetensors ---
    # 3 个小 tensor: F16 4x4=32B, F16 8x8=128B, F32 2x2=16B
    tensors = [
        ("weight_a", "F16",  [4, 4],  os.urandom(32)),
        ("weight_b", "F16",  [8, 8],  os.urandom(128)),
        ("weight_c", "F32",  [2, 2],  os.urandom(16)),
    ]
    make_safetensors(tensors, os.path.join(out_dir, "test_small.safetensors"))

    # --- test_single.safetensors ---
    # 1 个 tensor
    tensors = [
        ("only_tensor", "BF16", [16], os.urandom(32)),
    ]
    make_safetensors(tensors, os.path.join(out_dir, "test_single.safetensors"))

    # --- test_with_metadata.safetensors ---
    # 含 __metadata__ 键的文件
    header = {
        "__metadata__": {"format": "pt", "source": "test"},
        "layer.weight": {
            "dtype": "F32",
            "shape": [3, 3],
            "data_offsets": [0, 36]
        }
    }
    header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    data = os.urandom(36)
    with open(os.path.join(out_dir, "test_with_metadata.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        f.write(data)

    print(f"Generated test files in {out_dir}")

if __name__ == "__main__":
    main()
