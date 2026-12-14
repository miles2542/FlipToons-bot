from __future__ import annotations

import argparse
import os
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import torch

from .model_v4 import (
    ATTN_HEADS_V4,
    ATTN_LAYERS_V4,
    CARD_BINS_V4,
    D_CARD_V4,
    D_TOK_V4,
    D_TRUNK_V4,
    D_V_V4,
    EXPECTED_V4_PARAMS_VAR0,
    EXPECTED_V4_PARAMS_VAR1,
    FFN_DIM_V4,
    F_GLOBAL_SCALARS_V4,
    F_MKT_SCALARS_V4,
    F_SEAT_SCALARS_V4,
    MARKET_SLOTS_V4,
    NUM_ACTIONS_V4,
    PolicyValueNetV4,
    RES_BLOCKS_V4,
    expected_ftn4_param_count,
    ftn4_config_for_scale,
    infer_ftn4_dims_from_state_dict,
    validate_ftn4_dims,
)

WEIGHT_MAGIC_V4 = b"FTN4"
WEIGHT_VERSION_V4 = 1
QUANT_DTYPE_F16 = 0
FTN4_HEADER_BYTES = 64
FTN4_HEADER_FMT = "<4s15I"

ATTN_LAYERS_HEADS_PACKED = (ATTN_LAYERS_V4 << 16) | ATTN_HEADS_V4
RES_BLOCKS_DV_PACKED = (RES_BLOCKS_V4 << 16) | D_V_V4
OBS_DIMS_PACKED = (F_SEAT_SCALARS_V4 << 16) | (F_MKT_SCALARS_V4 << 8) | F_GLOBAL_SCALARS_V4

EXPECTED_FTN4_BIN_BYTES_VAR0 = FTN4_HEADER_BYTES + EXPECTED_V4_PARAMS_VAR0 * 2
EXPECTED_FTN4_BIN_BYTES_VAR1 = FTN4_HEADER_BYTES + EXPECTED_V4_PARAMS_VAR1 * 2


def _tensor_to_f16_le_bytes(t: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy(), dtype="<f2")
    return arr.tobytes()


def expected_ftn4_params(
    arch_variant: int,
    *,
    d_card: int = D_CARD_V4,
    d_tok: int = D_TOK_V4,
    attn_layers: int = ATTN_LAYERS_V4,
    attn_heads: int = ATTN_HEADS_V4,
    ffn_dim: int = FFN_DIM_V4,
    d_trunk: int = D_TRUNK_V4,
    res_blocks: int = RES_BLOCKS_V4,
    d_v: int = D_V_V4,
) -> int:
    return expected_ftn4_param_count(
        arch_variant,
        d_card=d_card,
        d_tok=d_tok,
        attn_layers=attn_layers,
        attn_heads=attn_heads,
        ffn_dim=ffn_dim,
        d_trunk=d_trunk,
        res_blocks=res_blocks,
        d_v=d_v,
    )


def export_ftn4_bytes(model: PolicyValueNetV4, compute_crc: bool = True) -> bytes:
    """
    Serialize PolicyValueNetV4 (arch_variant 0 or 1, dynamic dims) to exact 64-byte FTN4 header + f16 payload.
    Fuses card_id_emb + prop_proj(static_card_props) into card_embed[60, d_card] and strips all aux heads.
    """
    arch_variant = int(model.arch_variant)
    d_card = int(model.d_card)
    d_tok = int(model.d_tok)
    attn_layers = int(model.attn_layers)
    attn_heads = int(model.attn_heads)
    ffn_dim = int(model.ffn_dim)
    d_trunk = int(model.d_trunk)
    res_blocks = int(model.num_res_blocks)
    d_v = int(model.d_v)
    expected_params = expected_ftn4_params(
        arch_variant,
        d_card=d_card,
        d_tok=d_tok,
        attn_layers=attn_layers,
        attn_heads=attn_heads,
        ffn_dim=ffn_dim,
        d_trunk=d_trunk,
        res_blocks=res_blocks,
        d_v=d_v,
    )

    with torch.no_grad():
        entries = model.inference_tensors()
        num_params = sum(t.numel() for _, t in entries)
        if num_params != expected_params:
            raise ValueError(
                f"FTN4 variant={arch_variant} param count mismatch: got {num_params}, expected {expected_params}"
            )
        payload = b"".join(_tensor_to_f16_le_bytes(t) for _, t in entries)

    if len(payload) != num_params * 2:
        raise ValueError(f"FTN4 payload byte length {len(payload)} != expected {num_params * 2}")

    attn_layers_heads_packed = (attn_layers << 16) | attn_heads
    res_blocks_dv_packed = (res_blocks << 16) | d_v
    payload_crc32 = (zlib.crc32(payload) & 0xFFFFFFFF) if compute_crc else 0
    header = struct.pack(
        FTN4_HEADER_FMT,
        WEIGHT_MAGIC_V4,
        WEIGHT_VERSION_V4,
        arch_variant,
        QUANT_DTYPE_F16,
        CARD_BINS_V4,
        MARKET_SLOTS_V4,
        NUM_ACTIONS_V4,
        d_card,
        d_tok,
        attn_layers_heads_packed,
        ffn_dim,
        d_trunk,
        res_blocks_dv_packed,
        OBS_DIMS_PACKED,
        num_params,
        payload_crc32,
    )
    if len(header) != FTN4_HEADER_BYTES:
        raise ValueError(f"FTN4 header length {len(header)} != {FTN4_HEADER_BYTES}")

    blob = header + payload
    expected_bytes = FTN4_HEADER_BYTES + expected_params * 2
    if len(blob) != expected_bytes:
        raise ValueError(f"Exported FTN4 byte length {len(blob)} != expected {expected_bytes}")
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


def export_ftn4_file(
    model: PolicyValueNetV4,
    path: Union[str, Path],
    compute_crc: bool = True,
) -> Path:
    """Atomically write an FTN4 f16 weight file to disk."""
    return _atomic_write_bytes(export_ftn4_bytes(model, compute_crc=compute_crc), path)


def parse_ftn4_header(blob: bytes) -> Dict[str, Any]:
    """Parse and validate the 64-byte FTN4 header."""
    if len(blob) < FTN4_HEADER_BYTES:
        raise ValueError(f"FTN4 blob too short: {len(blob)} bytes (< {FTN4_HEADER_BYTES})")

    fields = struct.unpack(FTN4_HEADER_FMT, blob[:FTN4_HEADER_BYTES])
    (
        magic,
        version,
        arch_variant,
        quant_dtype,
        card_bins,
        market_slots,
        num_actions,
        d_card,
        d_tok,
        attn_layers_heads,
        ffn_dim,
        d_trunk,
        res_blocks_dv,
        obs_dims_packed,
        num_params,
        payload_crc32,
    ) = fields

    return {
        "magic": magic,
        "version": version,
        "arch_variant": arch_variant,
        "quant_dtype": quant_dtype,
        "card_bins": card_bins,
        "market_slots": market_slots,
        "num_actions": num_actions,
        "d_card": d_card,
        "d_tok": d_tok,
        "attn_layers_heads": attn_layers_heads,
        "attn_layers": (attn_layers_heads >> 16) & 0xFFFF,
        "attn_heads": attn_layers_heads & 0xFFFF,
        "ffn_dim": ffn_dim,
        "d_trunk": d_trunk,
        "res_blocks_dv": res_blocks_dv,
        "res_blocks": (res_blocks_dv >> 16) & 0xFFFF,
        "d_v": res_blocks_dv & 0xFFFF,
        "obs_dims_packed": obs_dims_packed,
        "f_seat_scalars": (obs_dims_packed >> 16) & 0xFF,
        "f_mkt_scalars": (obs_dims_packed >> 8) & 0xFF,
        "f_global_scalars": obs_dims_packed & 0xFF,
        "num_params": num_params,
        "payload_crc32": payload_crc32,
    }


def load_ftn4_bytes(blob: bytes, verify_crc: bool = True) -> PolicyValueNetV4:
    """Deserialize an FTN4 f16 binary blob back into a fused eval-mode PolicyValueNetV4."""
    hdr = parse_ftn4_header(blob)
    if hdr["magic"] != WEIGHT_MAGIC_V4:
        raise ValueError(f"Unknown FTN4 magic: {hdr['magic']!r}")
    if hdr["version"] != WEIGHT_VERSION_V4:
        raise ValueError(f"Unsupported FTN4 version: {hdr['version']}")
    if hdr["quant_dtype"] != QUANT_DTYPE_F16:
        raise ValueError(f"Unsupported FTN4 quant_dtype: {hdr['quant_dtype']}")

    arch_variant = int(hdr["arch_variant"])
    fixed_expected = (CARD_BINS_V4, MARKET_SLOTS_V4, NUM_ACTIONS_V4, OBS_DIMS_PACKED)
    fixed_actual = (hdr["card_bins"], hdr["market_slots"], hdr["num_actions"], hdr["obs_dims_packed"])
    if fixed_actual != fixed_expected:
        raise ValueError(f"Unexpected FTN4 fixed header dimensions: {fixed_actual} != {fixed_expected}")

    d_card = int(hdr["d_card"])
    d_tok = int(hdr["d_tok"])
    attn_layers = int(hdr["attn_layers"])
    attn_heads = int(hdr["attn_heads"])
    ffn_dim = int(hdr["ffn_dim"])
    d_trunk = int(hdr["d_trunk"])
    res_blocks = int(hdr["res_blocks"])
    d_v = int(hdr["d_v"])
    validate_ftn4_dims(
        d_card=d_card,
        d_tok=d_tok,
        attn_layers=attn_layers,
        attn_heads=attn_heads,
        ffn_dim=ffn_dim,
        d_trunk=d_trunk,
        res_blocks=res_blocks,
        d_v=d_v,
    )
    expected_params = expected_ftn4_params(
        arch_variant,
        d_card=d_card,
        d_tok=d_tok,
        attn_layers=attn_layers,
        attn_heads=attn_heads,
        ffn_dim=ffn_dim,
        d_trunk=d_trunk,
        res_blocks=res_blocks,
        d_v=d_v,
    )
    if int(hdr["num_params"]) != expected_params:
        raise ValueError(
            f"Unexpected FTN4 num_params: header={hdr['num_params']} != expected={expected_params}"
        )

    payload_bytes = blob[FTN4_HEADER_BYTES:]
    if verify_crc and hdr["payload_crc32"] != 0:
        actual_crc = zlib.crc32(payload_bytes) & 0xFFFFFFFF
        if actual_crc != hdr["payload_crc32"]:
            raise ValueError(
                f"FTN4 CRC32 mismatch: computed 0x{actual_crc:08x} != header 0x{hdr['payload_crc32']:08x}"
            )

    payload = np.frombuffer(payload_bytes, dtype="<f2").astype(np.float32)
    if payload.size != expected_params:
        raise ValueError(f"FTN4 payload param count {payload.size} != header {expected_params}")

    model = PolicyValueNetV4(
        use_horizon_mixture=(arch_variant == 1),
        static_card_props=None,
        d_card=d_card,
        d_tok=d_tok,
        attn_layers=attn_layers,
        attn_heads=attn_heads,
        ffn_dim=ffn_dim,
        d_trunk=d_trunk,
        res_blocks=res_blocks,
        d_v=d_v,
    )
    offset = 0
    with torch.no_grad():
        for _, tensor in model.inference_tensors():
            n = tensor.numel()
            tensor.copy_(torch.from_numpy(payload[offset : offset + n].reshape(tensor.shape)))
            offset += n
    if offset != expected_params:
        raise ValueError(f"Consumed {offset} params != expected {expected_params}")

    model.eval()
    return model


def load_ftn4_file(path: Union[str, Path], verify_crc: bool = True) -> PolicyValueNetV4:
    return load_ftn4_bytes(Path(path).read_bytes(), verify_crc=verify_crc)


def roundtrip_ftn4_model(model: PolicyValueNetV4) -> PolicyValueNetV4:
    """Fuse static_card_props and roundtrip all FTN4 inference weights through f16."""
    return load_ftn4_bytes(export_ftn4_bytes(model, compute_crc=False), verify_crc=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch PolicyValueNetV4 checkpoint to FTN4 f16 .bin")
    parser.add_argument("checkpoint", type=Path, help="Input .pt checkpoint path")
    parser.add_argument("output", type=Path, help="Output FTN4 .bin path")
    parser.add_argument(
        "--horizon-mixture",
        action="store_true",
        help="Force arch_variant=1 (auto-detected from state_dict if omitted)",
    )
    parser.add_argument(
        "--model-scale",
        type=str,
        default=None,
        choices=["base", "large"],
        help="Optional scale preset (auto-detected from checkpoint config / state_dict if omitted)",
    )
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    use_horizon = args.horizon_mixture or ("v_after_pmf.weight" in state_dict)
    static_props = state_dict.get("static_card_props", None)
    ckpt_scale = args.model_scale
    if ckpt_scale is None and isinstance(ckpt, dict):
        ckpt_scale = ckpt.get("model_scale") or (
            ckpt.get("config", {}).get("model_scale") if isinstance(ckpt.get("config"), dict) else None
        )
    if ckpt_scale is not None:
        dims = ftn4_config_for_scale(str(ckpt_scale))
        model = PolicyValueNetV4(
            use_horizon_mixture=use_horizon,
            static_card_props=static_props,
            model_scale=str(ckpt_scale),
            **dims,
        )
    else:
        dims = infer_ftn4_dims_from_state_dict(state_dict)
        model = PolicyValueNetV4(
            use_horizon_mixture=use_horizon,
            static_card_props=static_props,
            **dims,
        )
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    out_path = export_ftn4_file(model, args.output)
    print(
        f"Exported FTN4 (variant={model.arch_variant}) {out_path} "
        f"({out_path.stat().st_size} bytes, {model.inference_param_count()} params)"
    )


if __name__ == "__main__":
    main()
