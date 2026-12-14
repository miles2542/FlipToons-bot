from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .export_weights_v4 import export_ftn4_file, load_ftn4_file
from .model import MAX_PLAYERS, NUM_RL_SUBPHASES
from .model_v4 import (
    CARD_BINS_V4,
    F_DISMISS_V4,
    F_GLOBAL_SCALARS_V4,
    F_MKT_SCALARS_V4,
    F_SEAT_SCALARS_V4,
    FTN4_SCALE_PRESETS,
    GLOB_IDX_SUBPHASE_START,
    MARKET_SLOTS_V4,
    NUM_ACTIONS_V4,
    PolicyValueNetV4,
    infer_ftn4_dims_from_state_dict,
)
from .train_ppo import resolve_device

# Exact ObsV4 decision keys (matching VecEnvV4 / PolicyValueNetV4.forward_decision)
DECISION_OBS_KEYS: Tuple[str, ...] = (
    "seat_cards",
    "seat_scalars",
    "mkt_cards",
    "mkt_mask",
    "mkt_scalars",
    "unseen_cards",
    "global_scalars",
    "obs_dismiss",
    "active_seats",
)

DECISION_REQUIRED_KEYS: Tuple[str, ...] = (
    *DECISION_OBS_KEYS,
    "action_mask",
    "pi_search",
    "v_search_root",
    "z_game",
    "seat_mask",
)

DECISION_OPTIONAL_KEYS: Tuple[str, ...] = (
    "subphase",
    "mode_id",
    "num_players",
)

# Exact ObsV4 afterstate keys (matching PolicyValueNetV4.forward_afterstate)
AFTERSTATE_OBS_KEYS: Tuple[str, ...] = (
    "after_seat_cards",
    "after_seat_scalars",
    "after_mkt_cards",
    "after_mkt_mask",
    "after_mkt_scalars",
    "after_unseen_cards",
    "after_global_scalars",
    "after_active_seats",
)

AFTERSTATE_REQUIRED_KEYS: Tuple[str, ...] = (
    *AFTERSTATE_OBS_KEYS,
    "after_seat_mask",
    "after_z",
)

AFTERSTATE_OPTIONAL_KEYS: Tuple[str, ...] = ("after_v_rb",)

_DECISION_SHAPES: Dict[str, Tuple[int, ...]] = {
    "seat_cards": (MAX_PLAYERS, 4, CARD_BINS_V4),
    "seat_scalars": (MAX_PLAYERS, F_SEAT_SCALARS_V4),
    "mkt_cards": (MARKET_SLOTS_V4,),
    "mkt_mask": (MARKET_SLOTS_V4,),
    "mkt_scalars": (MARKET_SLOTS_V4, F_MKT_SCALARS_V4),
    "unseen_cards": (CARD_BINS_V4,),
    "global_scalars": (F_GLOBAL_SCALARS_V4,),
    "obs_dismiss": (CARD_BINS_V4, F_DISMISS_V4),
    "active_seats": (),
    "action_mask": (NUM_ACTIONS_V4,),
    "pi_search": (NUM_ACTIONS_V4,),
    "v_search_root": (MAX_PLAYERS,),
    "z_game": (MAX_PLAYERS,),
    "seat_mask": (MAX_PLAYERS,),
}

_AFTERSTATE_SHAPES: Dict[str, Tuple[int, ...]] = {
    "after_seat_cards": (MAX_PLAYERS, 4, CARD_BINS_V4),
    "after_seat_scalars": (MAX_PLAYERS, F_SEAT_SCALARS_V4),
    "after_mkt_cards": (MARKET_SLOTS_V4,),
    "after_mkt_mask": (MARKET_SLOTS_V4,),
    "after_mkt_scalars": (MARKET_SLOTS_V4, F_MKT_SCALARS_V4),
    "after_unseen_cards": (CARD_BINS_V4,),
    "after_global_scalars": (F_GLOBAL_SCALARS_V4,),
    "after_active_seats": (),
    "after_seat_mask": (MAX_PLAYERS,),
    "after_z": (MAX_PLAYERS,),
}


@dataclass
class ReanalyzeV4Config:
    shards: Tuple[str, ...] = ()
    val_shards: Tuple[str, ...] = ()
    seed: int = 42

    # Initialization
    init_checkpoint: Optional[str] = None
    init_bin: Optional[str] = None
    model_scale: str = "base"

    # Optimization & schedule
    epochs: int = 4
    batch_size: int = 512
    lr: float = 1e-4
    warmup_frac: float = 0.05
    min_lr_frac: float = 0.05
    weight_decay: float = 1e-4
    max_grad_norm: float = 0.5
    use_amp: bool = True

    # Distillation loss weights & target blending
    alpha_z: float = 0.35
    alpha_after_z: float = 0.35
    beta_kl: float = 0.02
    vf_dec_coef: float = 0.5
    vf_after_coef: float = 0.5

    # Validation & output
    val_frac: float = 0.05
    output_dir: str = ".scratch/v4_stage2"
    device: str = "auto"


def resolve_shard_paths(
    shards: Union[str, Path, Sequence[Union[str, Path]]],
) -> List[Path]:
    """Expand file paths, directories, and glob patterns into a sorted unique list of .npz files."""
    if isinstance(shards, (str, Path)):
        raw_items: List[str] = [str(shards)]
    else:
        raw_items = [str(x) for x in shards]

    found: List[Path] = []
    seen: set[Path] = set()

    for raw in raw_items:
        for item in [part.strip() for part in raw.split(",") if part.strip()]:
            p = Path(item)
            if p.is_dir():
                matches = sorted(p.glob("*.npz"))
            elif p.is_file():
                matches = [p]
            else:
                matches = sorted(Path(m) for m in glob.glob(item, recursive=True) if Path(m).is_file())
            for m in matches:
                resolved = m.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(m)

    if not found:
        raise FileNotFoundError(f"No .npz shard files matched: {raw_items}")
    return found


def _validate_array_shape(
    shard_path: Path,
    key: str,
    arr: np.ndarray,
    expected_n: int,
    trailing: Tuple[int, ...],
) -> None:
    expected = (expected_n, *trailing)
    if arr.shape != expected:
        raise ValueError(f"Shard {shard_path}: key {key!r} has shape {arr.shape}, expected {expected}")


def load_reanalyze_shards(
    shards: Union[str, Path, Sequence[Union[str, Path]]],
) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]]]:
    """Load and concatenate one or more FTN4 Reanalyze .npz shards into decision and optional afterstate dicts."""
    paths = resolve_shard_paths(shards)

    dec_chunks: Dict[str, List[np.ndarray]] = {
        k: [] for k in (*DECISION_REQUIRED_KEYS, "subphase")
    }
    mode_chunks: List[np.ndarray] = []
    np_chunks: List[np.ndarray] = []
    has_mode_all = True
    has_np_all = True

    aft_chunks: Dict[str, List[np.ndarray]] = {
        k: [] for k in (*AFTERSTATE_REQUIRED_KEYS, "after_v_rb")
    }
    any_after_v_rb = False

    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            missing_dec = [k for k in DECISION_REQUIRED_KEYS if k not in keys]
            if missing_dec:
                raise KeyError(f"Shard {path} missing required decision keys: {missing_dec}")

            n = int(data["seat_cards"].shape[0])
            if n > 0:
                for k, trailing in _DECISION_SHAPES.items():
                    _validate_array_shape(path, k, data[k], n, trailing)

                dec_chunks["seat_cards"].append(np.asarray(data["seat_cards"], dtype=np.uint8))
                dec_chunks["seat_scalars"].append(np.asarray(data["seat_scalars"], dtype=np.float32))
                dec_chunks["mkt_cards"].append(np.asarray(data["mkt_cards"], dtype=np.uint8))
                dec_chunks["mkt_mask"].append(np.asarray(data["mkt_mask"], dtype=np.uint8))
                dec_chunks["mkt_scalars"].append(np.asarray(data["mkt_scalars"], dtype=np.float32))
                dec_chunks["unseen_cards"].append(np.asarray(data["unseen_cards"], dtype=np.uint8))
                dec_chunks["global_scalars"].append(np.asarray(data["global_scalars"], dtype=np.float32))
                dec_chunks["obs_dismiss"].append(np.asarray(data["obs_dismiss"], dtype=np.float32))
                dec_chunks["active_seats"].append(np.asarray(data["active_seats"], dtype=np.uint8))
                dec_chunks["action_mask"].append(np.asarray(data["action_mask"], dtype=bool))
                dec_chunks["pi_search"].append(np.asarray(data["pi_search"], dtype=np.float32))
                dec_chunks["v_search_root"].append(np.asarray(data["v_search_root"], dtype=np.float32))
                dec_chunks["z_game"].append(np.asarray(data["z_game"], dtype=np.float32))
                dec_chunks["seat_mask"].append(np.asarray(data["seat_mask"], dtype=bool))

                if "subphase" in keys:
                    _validate_array_shape(path, "subphase", data["subphase"], n, ())
                    dec_chunks["subphase"].append(np.asarray(data["subphase"], dtype=np.int32))
                else:
                    gs = dec_chunks["global_scalars"][-1]
                    inferred_sp = gs[
                        :, GLOB_IDX_SUBPHASE_START : GLOB_IDX_SUBPHASE_START + NUM_RL_SUBPHASES
                    ].argmax(axis=-1).astype(np.int32)
                    dec_chunks["subphase"].append(inferred_sp)

                if "mode_id" in keys:
                    _validate_array_shape(path, "mode_id", data["mode_id"], n, ())
                    mode_chunks.append(np.asarray(data["mode_id"], dtype=np.int32))
                else:
                    has_mode_all = False

                if "num_players" in keys:
                    _validate_array_shape(path, "num_players", data["num_players"], n, ())
                    np_chunks.append(np.asarray(data["num_players"], dtype=np.int32))
                else:
                    has_np_all = False

            present_aft = [k for k in AFTERSTATE_REQUIRED_KEYS if k in keys]
            if present_aft:
                if len(present_aft) != len(AFTERSTATE_REQUIRED_KEYS):
                    missing_aft = [k for k in AFTERSTATE_REQUIRED_KEYS if k not in keys]
                    raise KeyError(f"Shard {path} has partial afterstate keys; missing: {missing_aft}")
                m = int(data["after_seat_cards"].shape[0])
                if m > 0:
                    for k, trailing in _AFTERSTATE_SHAPES.items():
                        _validate_array_shape(path, k, data[k], m, trailing)

                    aft_chunks["after_seat_cards"].append(np.asarray(data["after_seat_cards"], dtype=np.uint8))
                    aft_chunks["after_seat_scalars"].append(
                        np.asarray(data["after_seat_scalars"], dtype=np.float32)
                    )
                    aft_chunks["after_mkt_cards"].append(np.asarray(data["after_mkt_cards"], dtype=np.uint8))
                    aft_chunks["after_mkt_mask"].append(np.asarray(data["after_mkt_mask"], dtype=np.uint8))
                    aft_chunks["after_mkt_scalars"].append(
                        np.asarray(data["after_mkt_scalars"], dtype=np.float32)
                    )
                    aft_chunks["after_unseen_cards"].append(
                        np.asarray(data["after_unseen_cards"], dtype=np.uint8)
                    )
                    aft_chunks["after_global_scalars"].append(
                        np.asarray(data["after_global_scalars"], dtype=np.float32)
                    )
                    aft_chunks["after_active_seats"].append(
                        np.asarray(data["after_active_seats"], dtype=np.uint8)
                    )
                    aft_chunks["after_seat_mask"].append(np.asarray(data["after_seat_mask"], dtype=bool))
                    after_z = np.asarray(data["after_z"], dtype=np.float32)
                    aft_chunks["after_z"].append(after_z)

                    if "after_v_rb" in keys:
                        _validate_array_shape(path, "after_v_rb", data["after_v_rb"], m, (MAX_PLAYERS,))
                        aft_chunks["after_v_rb"].append(np.asarray(data["after_v_rb"], dtype=np.float32))
                        any_after_v_rb = True
                    else:
                        # Falling back to after_z makes (1 - alpha_after_z) * after_v_rb + alpha_after_z * after_z == after_z.
                        aft_chunks["after_v_rb"].append(after_z)

    if not dec_chunks["seat_cards"]:
        raise ValueError(f"Loaded shards contain 0 decision records: {[str(p) for p in paths]}")

    decisions: Dict[str, np.ndarray] = {
        k: np.ascontiguousarray(np.concatenate(v, axis=0)) for k, v in dec_chunks.items()
    }
    if has_mode_all and mode_chunks:
        decisions["mode_id"] = np.ascontiguousarray(np.concatenate(mode_chunks, axis=0))
    if has_np_all and np_chunks:
        decisions["num_players"] = np.ascontiguousarray(np.concatenate(np_chunks, axis=0))

    afterstates: Optional[Dict[str, np.ndarray]] = None
    if aft_chunks["after_seat_cards"]:
        afterstates = {
            k: np.ascontiguousarray(np.concatenate(v, axis=0))
            for k, v in aft_chunks.items()
            if k != "after_v_rb" or any_after_v_rb
        }

    return decisions, afterstates


def split_dataset(
    data: Dict[str, np.ndarray],
    val_frac: float,
    rng: np.random.Generator,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Split a dict of equal-length arrays into (train_dict, val_dict)."""
    first_key = next(iter(data))
    n = int(data[first_key].shape[0])
    if n <= 1 or val_frac <= 0.0:
        return data, {k: v[:0] for k, v in data.items()}

    n_val = max(1, min(n - 1, int(round(n * float(val_frac)))))
    perm = rng.permutation(n)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    train_dict = {k: np.ascontiguousarray(v[train_idx]) for k, v in data.items()}
    val_dict = {k: np.ascontiguousarray(v[val_idx]) for k, v in data.items()}
    return train_dict, val_dict


def _detect_scale_from_dims(dims: Dict[str, int], fallback: str = "base") -> str:
    for scale_name, preset in FTN4_SCALE_PRESETS.items():
        if all(int(dims.get(k, -1)) == int(v) for k, v in preset.items()):
            return scale_name
    return fallback


def load_initial_v4_model(
    init_checkpoint: Optional[Union[str, Path]] = None,
    init_bin: Optional[Union[str, Path]] = None,
    model_scale: str = "base",
    device: torch.device = torch.device("cpu"),
) -> PolicyValueNetV4:
    """
    Initialize PolicyValueNetV4 from:
      - `--init-checkpoint <.pt>` (auto-detecting scale/dims from config or state_dict)
      - `--init-bin <.bin>` (via `load_ftn4_file`; also accepted if `.bin` passed to `--init-checkpoint`)
      - Fresh `PolicyValueNetV4(model_scale=model_scale)` when neither is provided.
    """
    if init_checkpoint and init_bin:
        raise ValueError("Specify at most one of --init-checkpoint or --init-bin")

    if init_checkpoint is not None and Path(init_checkpoint).suffix.lower() == ".bin":
        init_bin = init_checkpoint
        init_checkpoint = None

    if init_bin is not None:
        model = load_ftn4_file(init_bin, verify_crc=True)
        dims = {
            "d_card": model.d_card,
            "d_tok": model.d_tok,
            "attn_layers": model.attn_layers,
            "attn_heads": model.attn_heads,
            "ffn_dim": model.ffn_dim,
            "d_trunk": model.d_trunk,
            "res_blocks": model.num_res_blocks,
            "d_v": model.d_v,
        }
        model.model_scale = _detect_scale_from_dims(dims, fallback=model_scale)
        return model.to(device)

    if init_checkpoint is not None:
        ckpt = torch.load(Path(init_checkpoint), map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        use_hm = "v_after_pmf.weight" in sd
        static_props = sd.get("static_card_props", None)
        dims = infer_ftn4_dims_from_state_dict(sd)

        detected_scale: Optional[str] = None
        if isinstance(ckpt, dict):
            detected_scale = ckpt.get("model_scale") or (
                ckpt.get("config", {}).get("model_scale") if isinstance(ckpt.get("config"), dict) else None
            )
        if detected_scale not in FTN4_SCALE_PRESETS:
            detected_scale = _detect_scale_from_dims(dims, fallback=model_scale)

        model = PolicyValueNetV4(
            use_horizon_mixture=use_hm,
            static_card_props=static_props,
            model_scale=str(detected_scale),
            **dims,
        ).to(device)
        model.load_state_dict(sd, strict=True)
        return model

    return PolicyValueNetV4(
        use_horizon_mixture=False,
        static_card_props=None,
        model_scale=model_scale,
    ).to(device)


def compute_cosine_lr(
    base_lr: float,
    step: int,
    total_steps: int,
    warmup_frac: float = 0.05,
    min_lr_frac: float = 0.05,
) -> float:
    """Linear warmup followed by cosine decay down to `base_lr * min_lr_frac`."""
    total = max(1, int(total_steps))
    s = min(total, max(0, int(step)))
    floor_frac = min(1.0, max(0.0, float(min_lr_frac)))
    w_steps = int(round(float(warmup_frac) * total)) if warmup_frac > 0.0 else 0
    w_steps = min(total, max(0, w_steps))

    if w_steps > 0 and s < w_steps:
        factor = floor_frac + (1.0 - floor_frac) * (float(s + 1) / float(w_steps))
    else:
        decay_steps = max(1, total - w_steps)
        prog = min(1.0, max(0.0, float(s - w_steps) / float(decay_steps)))
        factor = floor_frac + 0.5 * (1.0 - floor_frac) * (1.0 + math.cos(math.pi * prog))
    return float(base_lr) * factor


def compute_policy_distillation_ce(
    logits: torch.Tensor,
    pi_search: torch.Tensor,
    action_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Masked policy distillation cross-entropy in FP32:
      CE = -sum_a pi_search(a) * log_softmax(logits_legal)(a)
    Also returns exact KL(pi_search || pi_theta) over legal actions.
    """
    am = action_mask.bool()
    l_legal = logits.float().masked_fill(~am, float("-inf"))
    log_p = F.log_softmax(l_legal, dim=-1)
    safe_log_p = torch.where(am, log_p, torch.zeros_like(log_p))

    pi_legal = torch.where(am, pi_search.float().clamp(min=0.0), torch.zeros_like(log_p))
    pi_norm = pi_legal / pi_legal.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    ce_per_step = -(pi_norm * safe_log_p).sum(dim=-1)
    pos = am & (pi_norm > 0.0)
    log_pi = torch.where(pos, torch.log(pi_norm.clamp(min=1e-12)), torch.zeros_like(log_p))
    ent_pi = -(pi_norm * log_pi).sum(dim=-1)
    kl_per_step = (ce_per_step - ent_pi).clamp(min=0.0)
    return ce_per_step.mean(), kl_per_step.mean()


def compute_anchor_kl_loss(
    logits: torch.Tensor,
    anchor_logits: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Masked forward KL from frozen init anchor to learned policy in FP32:
      KL(pi_anchor || pi_theta) = sum_{a in legal} pi_anchor(a) * (log pi_anchor(a) - log pi_theta(a))
    """
    am = action_mask.bool()
    l_cur = logits.float().masked_fill(~am, float("-inf"))
    l_anc = anchor_logits.detach().float().masked_fill(~am, float("-inf"))

    log_p_anc = F.log_softmax(l_anc, dim=-1)
    log_p_cur = F.log_softmax(l_cur, dim=-1)
    p_anc = torch.where(am, torch.exp(log_p_anc), torch.zeros_like(log_p_anc))
    diff = torch.where(am, log_p_anc - log_p_cur, torch.zeros_like(log_p_cur))
    kl_per_step = (p_anc * diff).sum(dim=-1).clamp(min=0.0)
    return kl_per_step.mean()


def compute_masked_value_ce(
    v_log_probs: torch.Tensor,
    v_targets: torch.Tensor,
    seat_mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy -sum_k target_k * log V_k masked strictly to active seats in FP32."""
    sm = seat_mask.bool()
    safe_lp = torch.where(sm, v_log_probs.float(), torch.zeros_like(v_log_probs, dtype=torch.float32))
    tgt = torch.where(sm, v_targets.float().clamp(min=0.0), torch.zeros_like(safe_lp))
    tgt_norm = tgt / tgt.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    per_step_ce = -(tgt_norm * safe_lp).sum(dim=-1)
    return per_step_ce.mean()


def _slice_obs_to_device(
    data: Dict[str, np.ndarray],
    keys: Sequence[str],
    idx: np.ndarray,
    device: torch.device,
    strip_prefix: str = "",
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        out_key = k[len(strip_prefix) :] if strip_prefix and k.startswith(strip_prefix) else k
        out[out_key] = torch.from_numpy(data[k][idx]).to(device, non_blocking=(device.type == "cuda"))
    return out


@torch.no_grad()
def evaluate_reanalyze_v4(
    model: PolicyValueNetV4,
    anchor_model: Optional[PolicyValueNetV4],
    val_dec: Dict[str, np.ndarray],
    val_after: Optional[Dict[str, np.ndarray]],
    cfg: ReanalyzeV4Config,
    device: torch.device,
    amp_enabled: bool,
) -> Dict[str, float]:
    """Evaluate validation losses (`val_pi_ce`, `val_pi_kl`, `val_v_dec_ce`, `val_v_after_ce`)."""
    n_dec = int(val_dec["seat_cards"].shape[0])
    n_aft = int(val_after["after_seat_cards"].shape[0]) if val_after is not None else 0

    was_training = model.training
    model.eval()
    if anchor_model is not None:
        anchor_model.eval()

    bs = max(1, int(cfg.batch_size))
    tot_pi_ce = 0.0
    tot_kl_search = 0.0
    tot_pi_kl = 0.0
    tot_v_dec = 0.0

    for start in range(0, n_dec, bs):
        end = min(n_dec, start + bs)
        sl = np.arange(start, end)
        n_b = end - start

        obs_t = _slice_obs_to_device(val_dec, DECISION_OBS_KEYS, sl, device)
        sp_t = torch.from_numpy(val_dec["subphase"][sl]).to(device, non_blocking=(device.type == "cuda"))
        am_t = torch.from_numpy(val_dec["action_mask"][sl]).to(device, non_blocking=(device.type == "cuda"))
        sm_t = torch.from_numpy(val_dec["seat_mask"][sl]).to(device, non_blocking=(device.type == "cuda"))
        pi_t = torch.from_numpy(val_dec["pi_search"][sl]).to(device, non_blocking=(device.type == "cuda"))
        vs_t = torch.from_numpy(val_dec["v_search_root"][sl]).to(device, non_blocking=(device.type == "cuda"))
        zg_t = torch.from_numpy(val_dec["z_game"][sl]).to(device, non_blocking=(device.type == "cuda"))
        v_dec_tgt = (1.0 - float(cfg.alpha_z)) * vs_t + float(cfg.alpha_z) * zg_t

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            fwd = model(obs_t, subphase=sp_t, return_aux=False)
            pi_ce, kl_s = compute_policy_distillation_ce(fwd["logits"], pi_t, am_t)
            v_dec_ce = compute_masked_value_ce(fwd["v_dec_log_probs"], v_dec_tgt, sm_t)
            if anchor_model is not None:
                anc_logits = anchor_model(obs_t, subphase=sp_t, policy_only=True)["logits"]
                pi_kl = compute_anchor_kl_loss(fwd["logits"], anc_logits, am_t)
            else:
                pi_kl = torch.zeros((), device=device)

        tot_pi_ce += float(pi_ce.item()) * n_b
        tot_kl_search += float(kl_s.item()) * n_b
        tot_pi_kl += float(pi_kl.item()) * n_b
        tot_v_dec += float(v_dec_ce.item()) * n_b

    val_pi_ce = tot_pi_ce / float(n_dec) if n_dec > 0 else 0.0
    val_kl_search = tot_kl_search / float(n_dec) if n_dec > 0 else 0.0
    val_pi_kl = tot_pi_kl / float(n_dec) if n_dec > 0 else 0.0
    val_v_dec_ce = tot_v_dec / float(n_dec) if n_dec > 0 else 0.0

    tot_v_after = 0.0
    if val_after is not None and n_aft > 0:
        has_v_rb = "after_v_rb" in val_after
        for start in range(0, n_aft, bs):
            end = min(n_aft, start + bs)
            sl = np.arange(start, end)
            n_b = end - start

            a_obs = _slice_obs_to_device(val_after, AFTERSTATE_OBS_KEYS, sl, device, strip_prefix="after_")
            a_sm = torch.from_numpy(val_after["after_seat_mask"][sl]).to(
                device, non_blocking=(device.type == "cuda")
            )
            a_z = torch.from_numpy(val_after["after_z"][sl]).to(device, non_blocking=(device.type == "cuda"))
            if has_v_rb:
                a_vrb = torch.from_numpy(val_after["after_v_rb"][sl]).to(
                    device, non_blocking=(device.type == "cuda")
                )
                a_tgt = (1.0 - float(cfg.alpha_after_z)) * a_vrb + float(cfg.alpha_after_z) * a_z
            else:
                a_tgt = a_z

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                a_fwd = model.forward_afterstate(**a_obs, return_aux=False)
                v_aft_ce = compute_masked_value_ce(a_fwd["v_after_log_probs"], a_tgt, a_sm)
            tot_v_after += float(v_aft_ce.item()) * n_b

    val_v_after_ce = tot_v_after / float(n_aft) if n_aft > 0 else 0.0
    val_loss = (
        val_pi_ce
        + float(cfg.beta_kl) * val_pi_kl
        + float(cfg.vf_dec_coef) * val_v_dec_ce
        + (float(cfg.vf_after_coef) * val_v_after_ce if n_aft > 0 else 0.0)
    )

    if was_training:
        model.train()

    return {
        "val_loss": val_loss,
        "val_pi_ce": val_pi_ce,
        "val_kl_to_search": val_kl_search,
        "val_pi_kl": val_pi_kl,
        "val_v_dec_ce": val_v_dec_ce,
        "val_v_after_ce": val_v_after_ce,
    }


def save_reanalyze_v4_checkpoint(
    path: Path,
    model: PolicyValueNetV4,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: ReanalyzeV4Config,
    epoch: int,
    global_step: int,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "v4",
        "stage": "reanalyze_v4",
        "model_scale": str(model.model_scale),
        "arch_variant": int(model.arch_variant),
        "use_horizon_mixture": bool(model.use_horizon_mixture),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": asdict(cfg),
        "epoch": int(epoch),
        "global_step": int(global_step),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def run_reanalyze_v4(cfg: ReanalyzeV4Config) -> Dict[str, Any]:
    """Run offline Stage 2 FTN4 Reanalyze / Search-Target Distillation over .npz shards."""
    if not cfg.shards:
        raise ValueError("--shards must be provided")
    if cfg.epochs <= 0:
        raise ValueError("--epochs must be > 0")
    if cfg.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")

    device = resolve_device(cfg.device)
    amp_enabled = bool(cfg.use_amp and device.type == "cuda")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)

    all_dec, all_after = load_reanalyze_shards(cfg.shards)
    if cfg.val_shards:
        train_dec, train_after = all_dec, all_after
        val_dec, val_after = load_reanalyze_shards(cfg.val_shards)
    else:
        train_dec, val_dec = split_dataset(all_dec, val_frac=cfg.val_frac, rng=np_rng)
        if all_after is not None:
            train_after, val_after = split_dataset(all_after, val_frac=cfg.val_frac, rng=np_rng)
        else:
            train_after, val_after = None, None

    n_train_dec = int(train_dec["seat_cards"].shape[0])
    n_val_dec = int(val_dec["seat_cards"].shape[0])
    n_train_aft = int(train_after["after_seat_cards"].shape[0]) if train_after is not None else 0
    n_val_aft = int(val_after["after_seat_cards"].shape[0]) if val_after is not None else 0

    model = load_initial_v4_model(
        init_checkpoint=cfg.init_checkpoint,
        init_bin=cfg.init_bin,
        model_scale=cfg.model_scale,
        device=device,
    )

    anchor_model = copy.deepcopy(model).to(device).eval()
    for p in anchor_model.parameters():
        p.requires_grad_(False)

    adamw_kwargs: Dict[str, Any] = {
        "lr": float(cfg.lr),
        "eps": 1e-5,
        "weight_decay": float(cfg.weight_decay),
    }
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    mb_size = min(int(cfg.batch_size), n_train_dec)
    steps_per_epoch = max(1, math.ceil(n_train_dec / mb_size))
    total_opt_steps = steps_per_epoch * int(cfg.epochs)
    after_mb_size = max(1, math.ceil(n_train_aft / steps_per_epoch)) if n_train_aft > 0 else 0
    has_after_v_rb = bool(train_after is not None and "after_v_rb" in train_after)

    global_step = 0
    history: List[Dict[str, Any]] = []
    start_time = time.perf_counter()

    for epoch in range(1, int(cfg.epochs) + 1):
        ep_t0 = time.perf_counter()
        model.train()

        dec_inds = np.arange(n_train_dec)
        np_rng.shuffle(dec_inds)
        if n_train_aft > 0:
            aft_inds = np.arange(n_train_aft)
            np_rng.shuffle(aft_inds)
        else:
            aft_inds = np.zeros(0, dtype=np.int64)

        acc_loss = 0.0
        acc_pi_ce = 0.0
        acc_kl_search = 0.0
        acc_pi_kl = 0.0
        acc_v_dec = 0.0
        acc_v_after = 0.0
        mb_count = 0
        aft_mb_count = 0

        for mb_idx, start in enumerate(range(0, n_train_dec, mb_size)):
            cur_lr = compute_cosine_lr(
                base_lr=cfg.lr,
                step=global_step,
                total_steps=total_opt_steps,
                warmup_frac=cfg.warmup_frac,
                min_lr_frac=cfg.min_lr_frac,
            )
            optimizer.param_groups[0]["lr"] = cur_lr

            sl = dec_inds[start : start + mb_size]
            obs_t = _slice_obs_to_device(train_dec, DECISION_OBS_KEYS, sl, device)
            sp_t = torch.from_numpy(train_dec["subphase"][sl]).to(device, non_blocking=(device.type == "cuda"))
            am_t = torch.from_numpy(train_dec["action_mask"][sl]).to(
                device, non_blocking=(device.type == "cuda")
            )
            sm_t = torch.from_numpy(train_dec["seat_mask"][sl]).to(device, non_blocking=(device.type == "cuda"))
            pi_t = torch.from_numpy(train_dec["pi_search"][sl]).to(device, non_blocking=(device.type == "cuda"))
            vs_t = torch.from_numpy(train_dec["v_search_root"][sl]).to(
                device, non_blocking=(device.type == "cuda")
            )
            zg_t = torch.from_numpy(train_dec["z_game"][sl]).to(device, non_blocking=(device.type == "cuda"))
            v_dec_tgt = (1.0 - float(cfg.alpha_z)) * vs_t + float(cfg.alpha_z) * zg_t

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                fwd = model(obs_t, subphase=sp_t, return_aux=False)
                pi_ce, kl_search = compute_policy_distillation_ce(fwd["logits"], pi_t, am_t)
                v_dec_ce = compute_masked_value_ce(fwd["v_dec_log_probs"], v_dec_tgt, sm_t)

                if float(cfg.beta_kl) > 0.0:
                    with torch.no_grad():
                        anc_logits = anchor_model(obs_t, subphase=sp_t, policy_only=True)["logits"]
                    pi_kl = compute_anchor_kl_loss(fwd["logits"], anc_logits, am_t)
                else:
                    pi_kl = torch.zeros((), device=device)

                v_after_ce = torch.zeros((), device=device)
                has_aft_mb = False
                if train_after is not None and n_train_aft > 0:
                    a_start = mb_idx * after_mb_size
                    if a_start < n_train_aft:
                        a_sl = aft_inds[a_start : a_start + after_mb_size]
                        a_obs = _slice_obs_to_device(
                            train_after, AFTERSTATE_OBS_KEYS, a_sl, device, strip_prefix="after_"
                        )
                        a_sm = torch.from_numpy(train_after["after_seat_mask"][a_sl]).to(
                            device, non_blocking=(device.type == "cuda")
                        )
                        a_z = torch.from_numpy(train_after["after_z"][a_sl]).to(
                            device, non_blocking=(device.type == "cuda")
                        )
                        if has_after_v_rb:
                            a_vrb = torch.from_numpy(train_after["after_v_rb"][a_sl]).to(
                                device, non_blocking=(device.type == "cuda")
                            )
                            a_tgt = (1.0 - float(cfg.alpha_after_z)) * a_vrb + float(cfg.alpha_after_z) * a_z
                        else:
                            a_tgt = a_z

                        a_fwd = model.forward_afterstate(**a_obs, return_aux=False)
                        v_after_ce = compute_masked_value_ce(a_fwd["v_after_log_probs"], a_tgt, a_sm)
                        has_aft_mb = True

                loss = (
                    pi_ce
                    + float(cfg.beta_kl) * pi_kl
                    + float(cfg.vf_dec_coef) * v_dec_ce
                    + (float(cfg.vf_after_coef) * v_after_ce if has_aft_mb else 0.0)
                )

            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"Non-finite distillation loss at epoch={epoch}, minibatch={mb_idx}")

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg.max_grad_norm))
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            acc_loss += float(loss.detach().item())
            acc_pi_ce += float(pi_ce.detach().item())
            acc_kl_search += float(kl_search.detach().item())
            acc_pi_kl += float(pi_kl.detach().item())
            acc_v_dec += float(v_dec_ce.detach().item())
            if has_aft_mb:
                acc_v_after += float(v_after_ce.detach().item())
                aft_mb_count += 1
            mb_count += 1

        inv_mb = 1.0 / float(max(1, mb_count))
        inv_aft = 1.0 / float(aft_mb_count) if aft_mb_count > 0 else 0.0
        val_stats = evaluate_reanalyze_v4(
            model=model,
            anchor_model=anchor_model,
            val_dec=val_dec,
            val_after=val_after,
            cfg=cfg,
            device=device,
            amp_enabled=amp_enabled,
        )

        rec: Dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_decisions": n_train_dec,
            "val_decisions": n_val_dec,
            "train_afterstates": n_train_aft,
            "val_afterstates": n_val_aft,
            "train_loss": acc_loss * inv_mb,
            "train_pi_ce": acc_pi_ce * inv_mb,
            "train_kl_to_search": acc_kl_search * inv_mb,
            "train_pi_kl": acc_pi_kl * inv_mb,
            "train_v_dec_ce": acc_v_dec * inv_mb,
            "train_v_after_ce": acc_v_after * inv_aft,
            **val_stats,
            "epoch_sec": round(time.perf_counter() - ep_t0, 2),
        }
        history.append(rec)

        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        print(
            f"ep {epoch:3d}/{cfg.epochs} | lr {rec['lr']:.2e} | "
            f"tr_loss {rec['train_loss']:.4f} (pi {rec['train_pi_ce']:.4f}, kl {rec['train_pi_kl']:.4f}, "
            f"vd {rec['train_v_dec_ce']:.4f}, va {rec['train_v_after_ce']:.4f}) | "
            f"val_pi_ce {rec['val_pi_ce']:.4f} | val_pi_kl {rec['val_pi_kl']:.4f} | "
            f"val_v_dec_ce {rec['val_v_dec_ce']:.4f} | val_v_after_ce {rec['val_v_after_ce']:.4f} | "
            f"{rec['epoch_sec']:.1f}s"
        )

    latest_pt = save_reanalyze_v4_checkpoint(
        out_dir / "latest.pt",
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        cfg=cfg,
        epoch=cfg.epochs,
        global_step=global_step,
    )
    model.eval()
    latest_bin = export_ftn4_file(model, out_dir / "latest.bin", compute_crc=True)
    # Verify exported FTN4 binary header, param count, and CRC32
    _ = load_ftn4_file(latest_bin, verify_crc=True)

    return {
        "epochs": int(cfg.epochs),
        "global_step": global_step,
        "model_scale": str(model.model_scale),
        "arch_variant": int(model.arch_variant),
        "inference_params": int(model.inference_param_count()),
        "elapsed_sec": time.perf_counter() - start_time,
        "latest_pt": str(latest_pt),
        "latest_bin": str(latest_bin),
        "history": history,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 2 Offline Reanalyze / Search-Target Distillation for FlipToons FTN4"
    )
    p.add_argument(
        "--shards",
        type=str,
        nargs="+",
        required=True,
        help="Path(s), directory, or glob pattern(s) of .npz Reanalyze shards",
    )
    p.add_argument(
        "--val-shards",
        type=str,
        nargs="*",
        default=[],
        help="Optional explicit validation .npz shard path(s), directory, or glob",
    )
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--init-checkpoint", type=str, default=None, help="Initial .pt checkpoint (or .bin)")
    p.add_argument("--init-bin", type=str, default=None, help="Initial FTN4 .bin weight file")
    p.add_argument(
        "--model-scale",
        type=str,
        default="base",
        choices=sorted(FTN4_SCALE_PRESETS),
        help="Scale preset when initializing fresh (auto-detected from checkpoint/.bin otherwise)",
    )

    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--min-lr-frac", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--no-amp", action="store_true")

    p.add_argument("--alpha-z", type=float, default=0.35, help="Blend weight on z_game vs v_search_root")
    p.add_argument(
        "--alpha-after-z",
        type=float,
        default=0.35,
        help="Blend weight on after_z vs after_v_rb (falls back to after_z if after_v_rb absent)",
    )
    p.add_argument("--beta-kl", type=float, default=0.02, help="KL(pi_anchor || pi_theta) anchor weight")
    p.add_argument("--vf-dec-coef", type=float, default=0.5)
    p.add_argument("--vf-after-coef", type=float, default=0.5)

    p.add_argument("--val-frac", type=float, default=0.05, help="Holdout fraction when --val-shards unset")
    p.add_argument("--output-dir", type=str, default=".scratch/v4_stage2")
    p.add_argument("--device", type=str, default="auto")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = ReanalyzeV4Config(
        shards=tuple(args.shards),
        val_shards=tuple(args.val_shards),
        seed=args.seed,
        init_checkpoint=args.init_checkpoint,
        init_bin=args.init_bin,
        model_scale=args.model_scale,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_frac=args.warmup_frac,
        min_lr_frac=args.min_lr_frac,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        use_amp=not args.no_amp,
        alpha_z=args.alpha_z,
        alpha_after_z=args.alpha_after_z,
        beta_kl=args.beta_kl,
        vf_dec_coef=args.vf_dec_coef,
        vf_after_coef=args.vf_after_coef,
        val_frac=args.val_frac,
        output_dir=args.output_dir,
        device=args.device,
    )
    run_reanalyze_v4(cfg)


if __name__ == "__main__":
    main()
