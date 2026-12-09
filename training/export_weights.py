from __future__ import annotations

import argparse
import copy
import os
import struct
from pathlib import Path
from typing import Union

import numpy as np
import torch
import torch.nn as nn

from .model import (
    D_SEAT,
    D_TRUNK,
    EXPECTED_INFERENCE_PARAMS,
    F_GLOBAL,
    F_SEAT,
    NUM_ACTIONS,
    PolicyValueNet,
)

WEIGHT_MAGIC = b"FTN2"
WEIGHT_VERSION = 1
WEIGHT_HEADER_BYTES = 32
EXPECTED_BIN_BYTES = WEIGHT_HEADER_BYTES + EXPECTED_INFERENCE_PARAMS * 2


def _tensor_to_f16_le_bytes(t: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy(), dtype="<f2")
    return arr.tobytes()


def export_f16_bytes(model: PolicyValueNet) -> bytes:
    """Serialize inference parameters to exact FTN2 32-byte header + contiguous f16 payload."""
    num_params = model.inference_param_count()
    if num_params != EXPECTED_INFERENCE_PARAMS:
        raise ValueError(
            f"Inference param count mismatch: got {num_params}, expected {EXPECTED_INFERENCE_PARAMS}"
        )

    chunks = [
        struct.pack(
            "<4s7I",
            WEIGHT_MAGIC,
            WEIGHT_VERSION,
            F_SEAT,
            F_GLOBAL,
            D_SEAT,
            D_TRUNK,
            NUM_ACTIONS,
            num_params,
        )
    ]

    for mod in model.inference_modules():
        if isinstance(mod, nn.Linear):
            chunks.append(_tensor_to_f16_le_bytes(mod.weight))
            if mod.bias is not None:
                chunks.append(_tensor_to_f16_le_bytes(mod.bias))
        elif isinstance(mod, nn.LayerNorm):
            chunks.append(_tensor_to_f16_le_bytes(mod.weight))
            chunks.append(_tensor_to_f16_le_bytes(mod.bias))
        else:
            raise TypeError(f"Unsupported inference module type: {type(mod)}")

    blob = b"".join(chunks)
    if len(blob) != EXPECTED_BIN_BYTES:
        raise ValueError(f"Exported byte length {len(blob)} != expected {EXPECTED_BIN_BYTES}")
    return blob


def export_f16_file(model: PolicyValueNet, path: Union[str, Path]) -> Path:
    """Atomically write FTN2 f16 weight file to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    blob = export_f16_bytes(model)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return target


def roundtrip_f16_model(model: PolicyValueNet) -> PolicyValueNet:
    """Return a copy of `model` whose inference parameters are roundtripped f32 -> f16 -> f32."""
    clone = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        for mod in clone.inference_modules():
            for p in mod.parameters():
                p.copy_(p.to(torch.float16).to(torch.float32))
    return clone


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch FlipToons v2 checkpoint to FTN2 f16 .bin")
    parser.add_argument("checkpoint", type=Path, help="Input .pt checkpoint path")
    parser.add_argument("output", type=Path, help="Output .bin f16 path")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = PolicyValueNet()
    model.load_state_dict(state_dict)
    model.eval()
    out_path = export_f16_file(model, args.output)
    print(f"Exported {out_path} ({out_path.stat().st_size} bytes, {model.inference_param_count()} params)")


if __name__ == "__main__":
    main()
