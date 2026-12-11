from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .export_weights import export_f16_v3_bytes, export_f16_v3_file, load_f16_file
from .model import F_GLOBAL, F_SEAT, MAX_PLAYERS, NUM_ACTIONS
from .model_v3 import PolicyValueNetV3
from .train_ppo import resolve_device
from .train_ppo_v3 import compute_kl_anchor_loss

DECISION_KEYS: Tuple[str, ...] = (
    "obs_seat",
    "obs_global",
    "seat_mask",
    "action_mask",
    "subphase",
    "pi_search",
    "v_search_root",
    "z_game",
    "round_num",
    "num_players",
)

AFTERSTATE_KEYS: Tuple[str, ...] = (
    "after_obs_seat",
    "after_obs_global",
    "after_seat_mask",
    "after_z",
)


@dataclass
class ReanalyzeV3Config:
    seed: int = 42
    season: str = "s2"
    player_mix: Tuple[float, float, float, float] = (0.50, 0.25, 0.20, 0.05)
    num_threads: int = 0

    # Initialization
    init_checkpoint: Optional[str] = None
    init_bin: Optional[str] = None

    # Stage 2 generation & distillation loop
    generations: int = 5
    games_per_gen: int = 2000
    epochs_per_gen: int = 4
    batch_size: int = 512
    fast_worlds: int = 16
    deep_worlds_late: int = 16
    m0_crn: float = 2.0
    tau_phase: float = 0.010
    c_scale: float = 15.0

    # Ring replay buffer capacities (~3 generations)
    max_buffer_transitions: int = 300_000
    max_afterstate_transitions: int = 100_000

    # Optimization & distillation loss weights
    lr: float = 1e-4
    weight_decay: float = 1e-4
    max_grad_norm: float = 0.5
    use_amp: bool = True
    v_mix_alpha: float = 0.5
    vf_dec_coef: float = 0.5
    vf_after_coef: float = 0.5
    beta_prev_kl: float = 0.01
    val_split: float = 0.10

    # Output & device
    output_dir: str = ".scratch/v3_stage2"
    device: str = "auto"


class ReanalyzeReplayBuffer:
    """Ring buffer holding decision transitions and pre-Flip afterstates across Reanalyze generations."""

    def __init__(
        self,
        max_buffer_transitions: int = 300_000,
        max_afterstate_transitions: Optional[int] = None,
    ) -> None:
        if max_buffer_transitions <= 0:
            raise ValueError("max_buffer_transitions must be > 0")
        self.dec_capacity = int(max_buffer_transitions)
        self.after_capacity = int(
            max_afterstate_transitions
            if max_afterstate_transitions is not None
            else max(1, self.dec_capacity // 3)
        )

        self.obs_seat = np.zeros((self.dec_capacity, MAX_PLAYERS, F_SEAT), dtype=np.float32)
        self.obs_global = np.zeros((self.dec_capacity, F_GLOBAL), dtype=np.float32)
        self.seat_mask = np.zeros((self.dec_capacity, MAX_PLAYERS), dtype=bool)
        self.action_mask = np.zeros((self.dec_capacity, NUM_ACTIONS), dtype=bool)
        self.subphase = np.zeros((self.dec_capacity,), dtype=np.int32)
        self.pi_search = np.zeros((self.dec_capacity, NUM_ACTIONS), dtype=np.float32)
        self.v_search_root = np.zeros((self.dec_capacity, MAX_PLAYERS), dtype=np.float32)
        self.z_game = np.zeros((self.dec_capacity, MAX_PLAYERS), dtype=np.float32)
        self.round_num = np.zeros((self.dec_capacity,), dtype=np.int32)
        self.num_players = np.zeros((self.dec_capacity,), dtype=np.int32)
        self._dec_ptr = 0
        self._dec_size = 0

        self.after_obs_seat = np.zeros((self.after_capacity, MAX_PLAYERS, F_SEAT), dtype=np.float32)
        self.after_obs_global = np.zeros((self.after_capacity, F_GLOBAL), dtype=np.float32)
        self.after_seat_mask = np.zeros((self.after_capacity, MAX_PLAYERS), dtype=bool)
        self.after_z = np.zeros((self.after_capacity, MAX_PLAYERS), dtype=np.float32)
        self._after_ptr = 0
        self._after_size = 0

    def __len__(self) -> int:
        return self._dec_size

    @property
    def num_decisions(self) -> int:
        return self._dec_size

    @property
    def num_afterstates(self) -> int:
        return self._after_size

    @staticmethod
    def _write_ring(
        dst_arrays: Dict[str, np.ndarray],
        src_arrays: Dict[str, np.ndarray],
        ptr: int,
        size: int,
        capacity: int,
    ) -> Tuple[int, int, int]:
        first_key = next(iter(dst_arrays))
        n = int(src_arrays[first_key].shape[0])
        if n <= 0:
            return ptr, size, 0

        if n >= capacity:
            start = n - capacity
            for k, dst in dst_arrays.items():
                dst[:] = np.asarray(src_arrays[k][start:], dtype=dst.dtype)
            return 0, capacity, n

        end = ptr + n
        if end <= capacity:
            for k, dst in dst_arrays.items():
                dst[ptr:end] = np.asarray(src_arrays[k], dtype=dst.dtype)
            new_ptr = end % capacity
        else:
            first_part = capacity - ptr
            rem = n - first_part
            for k, dst in dst_arrays.items():
                arr = np.asarray(src_arrays[k], dtype=dst.dtype)
                dst[ptr:] = arr[:first_part]
                dst[:rem] = arr[first_part:]
            new_ptr = rem

        new_size = min(capacity, size + n)
        return new_ptr, new_size, n

    def add_batch(self, batch: Dict[str, np.ndarray]) -> Tuple[int, int]:
        dec_dst = {
            "obs_seat": self.obs_seat,
            "obs_global": self.obs_global,
            "seat_mask": self.seat_mask,
            "action_mask": self.action_mask,
            "subphase": self.subphase,
            "pi_search": self.pi_search,
            "v_search_root": self.v_search_root,
            "z_game": self.z_game,
            "round_num": self.round_num,
            "num_players": self.num_players,
        }
        self._dec_ptr, self._dec_size, n_dec = self._write_ring(
            dec_dst, batch, self._dec_ptr, self._dec_size, self.dec_capacity
        )

        n_after = 0
        if all(k in batch for k in AFTERSTATE_KEYS):
            after_dst = {
                "after_obs_seat": self.after_obs_seat,
                "after_obs_global": self.after_obs_global,
                "after_seat_mask": self.after_seat_mask,
                "after_z": self.after_z,
            }
            self._after_ptr, self._after_size, n_after = self._write_ring(
                after_dst, batch, self._after_ptr, self._after_size, self.after_capacity
            )
        return n_dec, n_after

    def slice_decisions(self, indices: np.ndarray) -> Dict[str, np.ndarray]:
        return {
            "obs_seat": self.obs_seat[indices],
            "obs_global": self.obs_global[indices],
            "seat_mask": self.seat_mask[indices],
            "action_mask": self.action_mask[indices],
            "subphase": self.subphase[indices],
            "pi_search": self.pi_search[indices],
            "v_search_root": self.v_search_root[indices],
            "z_game": self.z_game[indices],
            "round_num": self.round_num[indices],
            "num_players": self.num_players[indices],
        }

    def slice_afterstates(self, indices: np.ndarray) -> Dict[str, np.ndarray]:
        return {
            "after_obs_seat": self.after_obs_seat[indices],
            "after_obs_global": self.after_obs_global[indices],
            "after_seat_mask": self.after_seat_mask[indices],
            "after_z": self.after_z[indices],
        }

    def sample_decisions(
        self,
        batch_size: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, np.ndarray]:
        if self._dec_size == 0:
            raise ValueError("Cannot sample from an empty decision replay buffer")
        gen = rng if rng is not None else np.random.default_rng()
        replace = batch_size > self._dec_size
        idx = gen.choice(self._dec_size, size=int(batch_size), replace=replace)
        return self.slice_decisions(idx)

    def sample_afterstates(
        self,
        batch_size: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, np.ndarray]:
        if self._after_size == 0:
            raise ValueError("Cannot sample from an empty afterstate replay buffer")
        gen = rng if rng is not None else np.random.default_rng()
        replace = batch_size > self._after_size
        idx = gen.choice(self._after_size, size=int(batch_size), replace=replace)
        return self.slice_afterstates(idx)


def compute_policy_distillation_loss(
    logits: torch.Tensor,
    pi_search: torch.Tensor,
    action_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Masked policy cross-entropy -sum_a pi_search(a) * log_softmax(logits_legal)(a)
    and exact KL(pi_search || pi_theta) over legal actions.
    """
    am = action_mask.bool()
    l_legal = logits.float().masked_fill(~am, float("-inf"))
    log_p = F.log_softmax(l_legal, dim=-1)
    # Zero illegal positions before multiplying so autograd never encounters 0 * (-inf).
    safe_log_p = torch.where(am, log_p, torch.zeros_like(log_p))

    pi_legal = torch.where(am, pi_search.float().clamp(min=0.0), torch.zeros_like(log_p))
    pi_norm = pi_legal / pi_legal.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    ce_per_step = -(pi_norm * safe_log_p).sum(dim=-1)
    pos = am & (pi_norm > 0.0)
    log_pi = torch.where(pos, torch.log(pi_norm.clamp(min=1e-12)), torch.zeros_like(log_p))
    ent_pi = -(pi_norm * log_pi).sum(dim=-1)
    kl_per_step = (ce_per_step - ent_pi).clamp(min=0.0)
    return ce_per_step.mean(), kl_per_step.mean()


def compute_value_ce_loss(
    v_log_probs: torch.Tensor,
    v_targets: torch.Tensor,
    seat_mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy -sum_k target_k * log V_k over active seats."""
    sm = seat_mask.to(torch.float32)
    per_step_ce = -(v_targets.float() * v_log_probs.float() * sm).sum(dim=-1)
    return per_step_ce.mean()


def split_reanalyze_batch(
    batch: Dict[str, np.ndarray],
    val_split: float = 0.10,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Split an incoming Reanalyze batch into train and held-out validation dicts."""
    gen = rng if rng is not None else np.random.default_rng()
    m = int(batch["obs_seat"].shape[0])
    if m <= 1 or val_split <= 0.0:
        empty_val = {k: batch[k][:0] for k in DECISION_KEYS if k in batch}
        return batch, empty_val

    n_val = max(1, min(m - 1, int(round(m * float(val_split)))))
    perm = gen.permutation(m)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_batch: Dict[str, np.ndarray] = {}
    val_batch: Dict[str, np.ndarray] = {}
    for k in DECISION_KEYS:
        if k in batch:
            train_batch[k] = batch[k][train_idx]
            val_batch[k] = batch[k][val_idx]

    # Keep all afterstates in train_batch (temperature calibration only uses decision logits/pi_search).
    for k in AFTERSTATE_KEYS:
        if k in batch:
            train_batch[k] = batch[k]
    return train_batch, val_batch


@torch.no_grad()
def fit_prior_temperature(
    logits: Union[torch.Tensor, np.ndarray],
    pi_search: Union[torch.Tensor, np.ndarray],
    action_mask: Union[torch.Tensor, np.ndarray],
    t_min: float = 0.5,
    t_max: float = 3.0,
    grid_points: int = 51,
    refine_iters: int = 40,
) -> Tuple[float, float]:
    """
    Fit scalar T_prior in [t_min, t_max] minimizing masked cross-entropy
    -sum_a pi_search(a) * log softmax(logits_legal / T_prior)(a)
    using a coarse 1D grid search followed by golden-section refinement.
    """
    logits_t = torch.as_tensor(logits, dtype=torch.float64, device="cpu")
    pi_t = torch.as_tensor(pi_search, dtype=torch.float64, device="cpu")
    am_t = torch.as_tensor(action_mask, dtype=torch.bool, device="cpu")

    if logits_t.shape[0] == 0:
        return 1.0, 0.0

    pi_legal = torch.where(am_t, pi_t.clamp(min=0.0), torch.zeros_like(pi_t))
    pi_norm = pi_legal / pi_legal.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    neg_inf = torch.full_like(logits_t, float("-inf"))

    def eval_ce(temp: float) -> float:
        scaled = torch.where(am_t, logits_t / float(temp), neg_inf)
        log_p = F.log_softmax(scaled, dim=-1)
        safe_log_p = torch.where(am_t, log_p, torch.zeros_like(log_p))
        return float(-(pi_norm * safe_log_p).sum(dim=-1).mean().item())

    grid = np.linspace(float(t_min), float(t_max), max(3, int(grid_points)), dtype=np.float64)
    grid_losses = [eval_ce(float(t)) for t in grid]
    best_idx = int(np.argmin(grid_losses))

    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc = eval_ce(c)
    fd = eval_ce(d)

    for _ in range(int(refine_iters)):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - inv_phi * (hi - lo)
            fc = eval_ce(c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + inv_phi * (hi - lo)
            fd = eval_ce(d)

    best_t = 0.5 * (lo + hi)
    best_ce = eval_ce(best_t)
    return float(best_t), float(best_ce)


@torch.no_grad()
def calibrate_model_prior_temperature(
    model: PolicyValueNetV3,
    val_batch: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 512,
    amp_enabled: bool = False,
    t_min: float = 0.5,
    t_max: float = 3.0,
) -> Tuple[float, float]:
    """Run model forward pass over validation batch and fit optimal T_prior."""
    m = int(val_batch["obs_seat"].shape[0])
    if m == 0:
        return 1.0, 0.0

    was_training = model.training
    model.eval()
    logits_chunks: List[torch.Tensor] = []
    for start in range(0, m, batch_size):
        end = min(m, start + batch_size)
        t_seat = torch.from_numpy(val_batch["obs_seat"][start:end]).to(device, non_blocking=True)
        t_glob = torch.from_numpy(val_batch["obs_global"][start:end]).to(device, non_blocking=True)
        t_sm = torch.from_numpy(val_batch["seat_mask"][start:end]).to(device, non_blocking=True)
        t_sp = torch.from_numpy(val_batch["subphase"][start:end]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            out = model(t_seat, t_glob, t_sm, t_sp)
        logits_chunks.append(out["logits"].float().cpu())

    if was_training:
        model.train()

    all_logits = torch.cat(logits_chunks, dim=0)
    return fit_prior_temperature(
        all_logits,
        val_batch["pi_search"],
        val_batch["action_mask"],
        t_min=t_min,
        t_max=t_max,
    )


def distill_epoch(
    model: PolicyValueNetV3,
    prev_model: Optional[PolicyValueNetV3],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    replay_buffer: ReanalyzeReplayBuffer,
    batch_size: int = 512,
    v_mix_alpha: float = 0.5,
    vf_dec_coef: float = 0.5,
    vf_after_coef: float = 0.5,
    beta_prev_kl: float = 0.01,
    max_grad_norm: float = 0.5,
    device: torch.device = torch.device("cpu"),
    amp_enabled: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, float]:
    """Run one shuffled epoch of Stage 2 Gumbel-Reanalyze distillation over the replay buffer."""
    num_dec = replay_buffer.num_decisions
    if num_dec == 0:
        raise ValueError("Cannot run distill_epoch on an empty ReanalyzeReplayBuffer")

    gen = rng if rng is not None else np.random.default_rng()
    model.train()
    if prev_model is not None:
        prev_model.eval()

    dec_inds = np.arange(num_dec)
    gen.shuffle(dec_inds)
    mb_size = min(int(batch_size), num_dec)
    num_mbs = max(1, math.ceil(num_dec / mb_size))

    num_after = replay_buffer.num_afterstates
    if num_after > 0:
        after_inds = np.arange(num_after)
        gen.shuffle(after_inds)
        after_mb_size = max(1, math.ceil(num_after / num_mbs))
    else:
        after_inds = np.zeros(0, dtype=np.int64)
        after_mb_size = 0

    acc_loss = 0.0
    acc_pi_ce = 0.0
    acc_kl_search = 0.0
    acc_v_dec = 0.0
    acc_v_after = 0.0
    acc_kl_prev = 0.0
    after_mb_count = 0
    mb_count = 0

    for mb_idx, start in enumerate(range(0, num_dec, mb_size)):
        sl = dec_inds[start : start + mb_size]
        dec_mb = replay_buffer.slice_decisions(sl)

        t_seat = torch.from_numpy(dec_mb["obs_seat"]).to(device, non_blocking=True)
        t_glob = torch.from_numpy(dec_mb["obs_global"]).to(device, non_blocking=True)
        t_sm = torch.from_numpy(dec_mb["seat_mask"]).to(device, non_blocking=True)
        t_am = torch.from_numpy(dec_mb["action_mask"]).to(device, non_blocking=True)
        t_sp = torch.from_numpy(dec_mb["subphase"]).to(device, non_blocking=True)
        t_pi = torch.from_numpy(dec_mb["pi_search"]).to(device, non_blocking=True)
        t_v_search = torch.from_numpy(dec_mb["v_search_root"]).to(device, non_blocking=True)
        t_z_game = torch.from_numpy(dec_mb["z_game"]).to(device, non_blocking=True)

        v_mix = float(v_mix_alpha) * t_v_search + (1.0 - float(v_mix_alpha)) * t_z_game
        valid_ones = torch.ones((t_seat.shape[0],), dtype=torch.bool, device=device)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            fwd = model(t_seat, t_glob, t_sm, t_sp, return_aux=False)
            pi_ce, kl_to_search = compute_policy_distillation_loss(fwd["logits"], t_pi, t_am)
            v_dec_ce = compute_value_ce_loss(fwd["v_dec_log_probs"], v_mix, t_sm)

            kl_prev = torch.zeros((), device=device)
            if prev_model is not None and beta_prev_kl > 0.0:
                with torch.no_grad():
                    prev_out = prev_model(t_seat, t_glob, t_sm, t_sp, return_aux=False)
                kl_prev = compute_kl_anchor_loss(fwd["logits"], prev_out["logits"], t_am, valid_ones)

            v_after_ce = torch.zeros((), device=device)
            has_after = False
            if num_after > 0:
                a_start = mb_idx * after_mb_size
                if a_start < num_after:
                    a_sl = after_inds[a_start : a_start + after_mb_size]
                    a_mb = replay_buffer.slice_afterstates(a_sl)
                    a_seat = torch.from_numpy(a_mb["after_obs_seat"]).to(device, non_blocking=True)
                    a_glob = torch.from_numpy(a_mb["after_obs_global"]).to(device, non_blocking=True)
                    a_sm = torch.from_numpy(a_mb["after_seat_mask"]).to(device, non_blocking=True)
                    a_z = torch.from_numpy(a_mb["after_z"]).to(device, non_blocking=True)
                    a_fwd = model.forward_afterstate(a_seat, a_glob, a_sm, return_aux=False)
                    v_after_ce = compute_value_ce_loss(a_fwd["v_after_log_probs"], a_z, a_sm)
                    has_after = True

            loss = (
                pi_ce
                + float(vf_dec_coef) * v_dec_ce
                + float(vf_after_coef) * v_after_ce
                + float(beta_prev_kl) * kl_prev
            )

        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError(f"Non-finite distillation loss detected at minibatch {mb_idx}")

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
        scaler.step(optimizer)
        scaler.update()

        acc_loss += float(loss.detach().item())
        acc_pi_ce += float(pi_ce.detach().item())
        acc_kl_search += float(kl_to_search.detach().item())
        acc_v_dec += float(v_dec_ce.detach().item())
        if has_after:
            acc_v_after += float(v_after_ce.detach().item())
            after_mb_count += 1
        acc_kl_prev += float(kl_prev.detach().item())
        mb_count += 1

    inv_mb = 1.0 / float(max(1, mb_count))
    inv_after = 1.0 / float(max(1, after_mb_count)) if after_mb_count > 0 else 0.0
    return {
        "loss": acc_loss * inv_mb,
        "pi_ce": acc_pi_ce * inv_mb,
        "kl_to_search": acc_kl_search * inv_mb,
        "v_dec_ce": acc_v_dec * inv_mb,
        "v_after_ce": acc_v_after * inv_after,
        "kl_prev": acc_kl_prev * inv_mb,
        "num_minibatches": float(mb_count),
    }


def load_initial_v3_model(
    init_checkpoint: Optional[Union[str, Path]],
    init_bin: Optional[Union[str, Path]],
    device: torch.device,
) -> PolicyValueNetV3:
    """Load starting PolicyValueNetV3 weights from a .pt checkpoint or FTN3 .bin file."""
    if init_checkpoint and init_bin:
        raise ValueError("Specify at most one of --init-checkpoint or --init-bin")

    if init_bin:
        loaded = load_f16_file(init_bin)
        if not isinstance(loaded, PolicyValueNetV3):
            raise ValueError(f"Expected FTN3 PolicyValueNetV3 in {init_bin}, got {type(loaded).__name__}")
        return loaded.to(device)

    model = PolicyValueNetV3().to(device)
    if init_checkpoint:
        ckpt = torch.load(Path(init_checkpoint), map_location=device, weights_only=False)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=False)
    return model


def save_reanalyze_checkpoint(
    path: Path,
    model: PolicyValueNetV3,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: ReanalyzeV3Config,
    generation: int,
    t_prior: float,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "v3",
        "stage": "reanalyze_stage2",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": asdict(cfg),
        "generation": int(generation),
        "optimal_t_prior": float(t_prior),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def run_reanalyze(
    cfg: ReanalyzeV3Config,
    batch_fn: Optional[Callable[..., Dict[str, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Run Stage 2 Gumbel-Reanalyze distillation generations with temperature calibration and FTN3 export."""
    if batch_fn is None:
        import fliptoons_py

        batch_fn = fliptoons_py.generate_reanalyze_batch

    device = resolve_device(cfg.device)
    amp_enabled = bool(cfg.use_amp and device.type == "cuda")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    model = load_initial_v3_model(cfg.init_checkpoint, cfg.init_bin, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        eps=1e-5,
        weight_decay=cfg.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    replay_buffer = ReanalyzeReplayBuffer(
        max_buffer_transitions=cfg.max_buffer_transitions,
        max_afterstate_transitions=cfg.max_afterstate_transitions,
    )

    cur_prior_temp = 1.0
    history: List[Dict[str, Any]] = []
    start_time = time.perf_counter()

    for gen_idx in range(1, cfg.generations + 1):
        gen_t0 = time.perf_counter()
        model.eval()
        bin_bytes = export_f16_v3_bytes(model)

        batch = batch_fn(
            bin_bytes=bin_bytes,
            num_games=cfg.games_per_gen,
            seed=cfg.seed + gen_idx * 10_007,
            season=cfg.season,
            player_mix=list(cfg.player_mix),
            fast_worlds=cfg.fast_worlds,
            deep_worlds_late=cfg.deep_worlds_late,
            m0_crn=cfg.m0_crn,
            tau_phase=cfg.tau_phase,
            c_scale=cfg.c_scale,
            num_threads=int(cfg.num_threads),
        )

        train_batch, val_batch = split_reanalyze_batch(batch, val_split=cfg.val_split, rng=np_rng)
        n_dec_added, n_after_added = replay_buffer.add_batch(train_batch)

        prev_model = copy.deepcopy(model).to(device).eval()
        for p in prev_model.parameters():
            p.requires_grad_(False)

        last_epoch_stats: Dict[str, float] = {}
        for _ in range(cfg.epochs_per_gen):
            last_epoch_stats = distill_epoch(
                model=model,
                prev_model=prev_model,
                optimizer=optimizer,
                scaler=scaler,
                replay_buffer=replay_buffer,
                batch_size=cfg.batch_size,
                v_mix_alpha=cfg.v_mix_alpha,
                vf_dec_coef=cfg.vf_dec_coef,
                vf_after_coef=cfg.vf_after_coef,
                beta_prev_kl=cfg.beta_prev_kl,
                max_grad_norm=cfg.max_grad_norm,
                device=device,
                amp_enabled=amp_enabled,
                rng=np_rng,
            )

        optimal_t_prior, val_pi_ce = calibrate_model_prior_temperature(
            model=model,
            val_batch=val_batch,
            device=device,
            batch_size=cfg.batch_size,
            amp_enabled=amp_enabled,
        )
        cur_prior_temp = optimal_t_prior

        save_reanalyze_checkpoint(
            out_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            cfg=cfg,
            generation=gen_idx,
            t_prior=optimal_t_prior,
        )
        gen_bin_path = export_f16_v3_file(model, out_dir / f"gen_{gen_idx}.bin")
        latest_bin_path = export_f16_v3_file(model, out_dir / "latest.bin")

        rec = {
            "generation": gen_idx,
            "decisions_added": n_dec_added,
            "afterstates_added": n_after_added,
            "val_decisions": int(val_batch["obs_seat"].shape[0]),
            "buffer_decisions": replay_buffer.num_decisions,
            "buffer_afterstates": replay_buffer.num_afterstates,
            "loss": last_epoch_stats["loss"],
            "pi_ce": last_epoch_stats["pi_ce"],
            "kl_to_search": last_epoch_stats["kl_to_search"],
            "v_dec_ce": last_epoch_stats["v_dec_ce"],
            "v_after_ce": last_epoch_stats["v_after_ce"],
            "kl_prev": last_epoch_stats["kl_prev"],
            "t_prior": optimal_t_prior,
            "val_pi_ce": val_pi_ce,
            "gen_sec": round(time.perf_counter() - gen_t0, 2),
            "gen_bin": str(gen_bin_path),
            "latest_bin": str(latest_bin_path),
        }
        history.append(rec)

        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        print(
            f"gen {gen_idx:3d}/{cfg.generations} | dec +{n_dec_added} (buf {replay_buffer.num_decisions}) | "
            f"aft +{n_after_added} (buf {replay_buffer.num_afterstates}) | "
            f"kl_s {rec['kl_to_search']:.4f} | v_dec {rec['v_dec_ce']:.4f} | "
            f"v_aft {rec['v_after_ce']:.4f} | kl_prev {rec['kl_prev']:.4f} | "
            f"T_prior {rec['t_prior']:.3f} | {rec['gen_sec']:.1f}s"
        )

    return {
        "generations": cfg.generations,
        "elapsed_sec": time.perf_counter() - start_time,
        "latest_pt": str(out_dir / "latest.pt"),
        "latest_bin": str(out_dir / "latest.bin"),
        "optimal_t_prior": cur_prior_temp,
        "history": history,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 2 Gumbel-Reanalyze Distillation Trainer for FlipToons v3-Slot64")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--season", type=str, default="s2", choices=["s1", "s2", "combined"])
    p.add_argument("--player-mix", type=float, nargs=4, default=[0.50, 0.25, 0.20, 0.05])
    p.add_argument("--num-threads", type=int, default=0)

    p.add_argument("--init-checkpoint", type=str, default=None)
    p.add_argument("--init-bin", type=str, default=None)

    p.add_argument("--generations", type=int, default=5)
    p.add_argument("--games-per-gen", type=int, default=2000)
    p.add_argument("--epochs-per-gen", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--fast-worlds", type=int, default=16)
    p.add_argument("--deep-worlds-late", type=int, default=16)
    p.add_argument("--m0-crn", type=float, default=2.0)
    p.add_argument("--tau-phase", type=float, default=0.010)
    p.add_argument("--c-scale", type=float, default=15.0)

    p.add_argument("--max-buffer-transitions", type=int, default=300_000)
    p.add_argument("--max-afterstate-transitions", type=int, default=100_000)

    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--v-mix-alpha", type=float, default=0.5)
    p.add_argument("--vf-dec-coef", type=float, default=0.5)
    p.add_argument("--vf-after-coef", type=float, default=0.5)
    p.add_argument("--beta-prev-kl", type=float, default=0.01)
    p.add_argument("--val-split", type=float, default=0.10)

    p.add_argument("--output-dir", type=str, default=".scratch/v3_stage2")
    p.add_argument("--device", type=str, default="auto")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = ReanalyzeV3Config(
        seed=args.seed,
        season=args.season,
        player_mix=tuple(args.player_mix),
        num_threads=args.num_threads,
        init_checkpoint=args.init_checkpoint,
        init_bin=args.init_bin,
        generations=args.generations,
        games_per_gen=args.games_per_gen,
        epochs_per_gen=args.epochs_per_gen,
        batch_size=args.batch_size,
        fast_worlds=args.fast_worlds,
        deep_worlds_late=args.deep_worlds_late,
        m0_crn=args.m0_crn,
        tau_phase=args.tau_phase,
        c_scale=args.c_scale,
        max_buffer_transitions=args.max_buffer_transitions,
        max_afterstate_transitions=args.max_afterstate_transitions,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        use_amp=not args.no_amp,
        v_mix_alpha=args.v_mix_alpha,
        vf_dec_coef=args.vf_dec_coef,
        vf_after_coef=args.vf_after_coef,
        beta_prev_kl=args.beta_prev_kl,
        val_split=args.val_split,
        output_dir=args.output_dir,
        device=args.device,
    )
    run_reanalyze(cfg)


if __name__ == "__main__":
    main()
