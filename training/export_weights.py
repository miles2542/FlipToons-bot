from __future__ import annotations

import argparse
import copy
import os
import struct
from pathlib import Path
from typing import Dict, Union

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
from .model_v3 import (
    D_TOK as V3_D_TOK,
    D_TRUNK as V3_D_TRUNK,
    EXPECTED_V3_INFERENCE_PARAMS,
    PolicyValueNetV3,
)

WEIGHT_MAGIC = b"FTN2"
WEIGHT_MAGIC_V3 = b"FTN3"
WEIGHT_VERSION = 1
WEIGHT_HEADER_BYTES = 32
EXPECTED_BIN_BYTES = WEIGHT_HEADER_BYTES + EXPECTED_INFERENCE_PARAMS * 2
EXPECTED_V3_BIN_BYTES = WEIGHT_HEADER_BYTES + EXPECTED_V3_INFERENCE_PARAMS * 2


def _tensor_to_f16_le_bytes(t: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy(), dtype="<f2")
    return arr.tobytes()


def _serialize_inference_items(items) -> list[bytes]:
    chunks: list[bytes] = []
    for mod in items:
        if isinstance(mod, nn.Linear):
            chunks.append(_tensor_to_f16_le_bytes(mod.weight))
            if mod.bias is not None:
                chunks.append(_tensor_to_f16_le_bytes(mod.bias))
        elif isinstance(mod, nn.LayerNorm):
            chunks.append(_tensor_to_f16_le_bytes(mod.weight))
            chunks.append(_tensor_to_f16_le_bytes(mod.bias))
        elif isinstance(mod, nn.Parameter):
            chunks.append(_tensor_to_f16_le_bytes(mod))
        else:
            raise TypeError(f"Unsupported inference module/parameter type: {type(mod)}")
    return chunks


def export_f16_bytes(model: PolicyValueNet) -> bytes:
    """Serialize v2 inference parameters to exact FTN2 32-byte header + contiguous f16 payload."""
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
    chunks.extend(_serialize_inference_items(model.inference_modules()))

    blob = b"".join(chunks)
    if len(blob) != EXPECTED_BIN_BYTES:
        raise ValueError(f"Exported byte length {len(blob)} != expected {EXPECTED_BIN_BYTES}")
    return blob


def export_f16_v3_bytes(model: PolicyValueNetV3) -> bytes:
    """Serialize v3-Slot64 inference parameters to exact FTN3 32-byte header + contiguous f16 payload."""
    num_params = model.inference_param_count()
    if num_params != EXPECTED_V3_INFERENCE_PARAMS:
        raise ValueError(
            f"v3 inference param count mismatch: got {num_params}, expected {EXPECTED_V3_INFERENCE_PARAMS}"
        )

    chunks = [
        struct.pack(
            "<4s7I",
            WEIGHT_MAGIC_V3,
            WEIGHT_VERSION,
            F_SEAT,
            F_GLOBAL,
            V3_D_TOK,
            V3_D_TRUNK,
            NUM_ACTIONS,
            num_params,
        )
    ]
    chunks.extend(_serialize_inference_items(model.inference_modules()))

    blob = b"".join(chunks)
    if len(blob) != EXPECTED_V3_BIN_BYTES:
        raise ValueError(f"Exported v3 byte length {len(blob)} != expected {EXPECTED_V3_BIN_BYTES}")
    return blob


def _atomic_write_bytes(blob: bytes, path: Union[str, Path]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return target


def export_f16_file(model: PolicyValueNet, path: Union[str, Path]) -> Path:
    """Atomically write FTN2 f16 weight file to disk."""
    return _atomic_write_bytes(export_f16_bytes(model), path)


def export_f16_v3_file(model: PolicyValueNetV3, path: Union[str, Path]) -> Path:
    """Atomically write FTN3 f16 weight file to disk."""
    return _atomic_write_bytes(export_f16_v3_bytes(model), path)


def load_f16_bytes(blob: bytes) -> Union[PolicyValueNet, PolicyValueNetV3]:
    """Deserialize an FTN2 or FTN3 f16 binary weight blob back into a PyTorch model."""
    if len(blob) < WEIGHT_HEADER_BYTES:
        raise ValueError(f"Weight blob too short: {len(blob)} bytes")
    magic, version, f_seat, f_global, d_tok, d_trunk, num_actions, num_params = struct.unpack(
        "<4s7I", blob[:WEIGHT_HEADER_BYTES]
    )
    if version != WEIGHT_VERSION:
        raise ValueError(f"Unsupported weight version: {version}")

    if magic == WEIGHT_MAGIC:
        if (f_seat, f_global, d_tok, d_trunk, num_actions, num_params) != (
            F_SEAT,
            F_GLOBAL,
            D_SEAT,
            D_TRUNK,
            NUM_ACTIONS,
            EXPECTED_INFERENCE_PARAMS,
        ):
            raise ValueError(f"Unexpected FTN2 header dimensions: {(f_seat, f_global, d_tok, d_trunk, num_actions, num_params)}")
        model: Union[PolicyValueNet, PolicyValueNetV3] = PolicyValueNet()
    elif magic == WEIGHT_MAGIC_V3:
        if (f_seat, f_global, d_tok, d_trunk, num_actions, num_params) != (
            F_SEAT,
            F_GLOBAL,
            V3_D_TOK,
            V3_D_TRUNK,
            NUM_ACTIONS,
            EXPECTED_V3_INFERENCE_PARAMS,
        ):
            raise ValueError(f"Unexpected FTN3 header dimensions: {(f_seat, f_global, d_tok, d_trunk, num_actions, num_params)}")
        model = PolicyValueNetV3()
    else:
        raise ValueError(f"Unknown weight magic: {magic!r}")

    payload = np.frombuffer(blob, dtype="<f2", offset=WEIGHT_HEADER_BYTES).astype(np.float32)
    if payload.size != num_params:
        raise ValueError(f"Payload param count {payload.size} != header {num_params}")

    offset = 0
    with torch.no_grad():
        for mod in model.inference_modules():
            if isinstance(mod, nn.Linear):
                n_w = mod.weight.numel()
                mod.weight.copy_(torch.from_numpy(payload[offset : offset + n_w].reshape(mod.weight.shape)))
                offset += n_w
                if mod.bias is not None:
                    n_b = mod.bias.numel()
                    mod.bias.copy_(torch.from_numpy(payload[offset : offset + n_b].reshape(mod.bias.shape)))
                    offset += n_b
            elif isinstance(mod, nn.LayerNorm):
                n_w = mod.weight.numel()
                mod.weight.copy_(torch.from_numpy(payload[offset : offset + n_w].reshape(mod.weight.shape)))
                offset += n_w
                n_b = mod.bias.numel()
                mod.bias.copy_(torch.from_numpy(payload[offset : offset + n_b].reshape(mod.bias.shape)))
                offset += n_b
            elif isinstance(mod, nn.Parameter):
                n_p = mod.numel()
                mod.copy_(torch.from_numpy(payload[offset : offset + n_p].reshape(mod.shape)))
                offset += n_p
            else:
                raise TypeError(f"Unsupported inference item: {type(mod)}")
    if offset != num_params:
        raise ValueError(f"Consumed {offset} params != expected {num_params}")
    model.eval()
    return model


def load_f16_file(path: Union[str, Path]) -> Union[PolicyValueNet, PolicyValueNetV3]:
    return load_f16_bytes(Path(path).read_bytes())


def detect_state_dict_arch(state_dict: Dict[str, torch.Tensor]) -> str:
    """Auto-detect whether a PyTorch state_dict belongs to v2 ('v2') or v3-Slot64 ('v3')."""
    if "mkt_fc1.weight" in state_dict or "seat_order_emb" in state_dict or "q_market_hire.weight" in state_dict:
        return "v3"
    return "v2"


def roundtrip_f16_model(
    model: Union[PolicyValueNet, PolicyValueNetV3],
) -> Union[PolicyValueNet, PolicyValueNetV3]:
    """Return a copy of `model` whose inference parameters are roundtripped f32 -> f16 -> f32."""
    clone = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        for mod in clone.inference_modules():
            if isinstance(mod, nn.Parameter):
                mod.copy_(mod.to(torch.float16).to(torch.float32))
            else:
                for p in mod.parameters():
                    p.copy_(p.to(torch.float16).to(torch.float32))
    return clone


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch FlipToons v2/v3 checkpoint to FTN2/FTN3 f16 .bin")
    parser.add_argument("checkpoint", type=Path, help="Input .pt checkpoint path")
    parser.add_argument("output", type=Path, help="Output .bin f16 path")
    parser.add_argument(
        "--arch",
        type=str,
        default="auto",
        choices=["auto", "v2", "v3"],
        help="Model architecture (default: auto-detect from state_dict)",
    )
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    arch = detect_state_dict_arch(state_dict) if args.arch == "auto" else args.arch

    if arch == "v3":
        model_v3 = PolicyValueNetV3()
        model_v3.load_state_dict(state_dict)
        model_v3.eval()
        out_path = export_f16_v3_file(model_v3, args.output)
        print(
            f"Exported FTN3 {out_path} ({out_path.stat().st_size} bytes, {model_v3.inference_param_count()} params)"
        )
    else:
        model_v2 = PolicyValueNet()
        model_v2.load_state_dict(state_dict)
        model_v2.eval()
        out_path = export_f16_file(model_v2, args.output)
        print(
            f"Exported FTN2 {out_path} ({out_path.stat().st_size} bytes, {model_v2.inference_param_count()} params)"
        )


if __name__ == "__main__":
    main()
