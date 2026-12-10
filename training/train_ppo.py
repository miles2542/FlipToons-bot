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
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import fliptoons_py
from .export_weights import export_f16_file
from .model import (
    F_GLOBAL,
    F_SEAT,
    MAX_PLAYERS,
    NUM_ACTIONS,
    SUBPHASE_HORSE_MARKET_CYCLE,
    PolicyValueNet,
)

# Offset of state.round / 10.0 in obs_global (5*37 market + 30+30+1 unseen + 2 flags)
GLOBAL_ROUND_IDX = 248


@dataclass
class PPOConfig:
    seed: int = 42
    season: str = "s2"
    num_envs: int = 128
    num_steps: int = 64
    total_steps: int = 200_000
    m_flips: int = 64
    player_mix: Tuple[float, float, float, float] = (0.50, 0.25, 0.20, 0.05)
    num_threads: Optional[int] = None

    # Optimization
    lr: float = 3e-4
    anneal_lr: bool = True
    lr_schedule: str = "cosine"
    min_lr_frac: float = 0.05
    lr_schedule_steps: Optional[int] = None
    update_epochs: int = 4
    minibatch_size: int = 512
    clip_coef: float = 0.2
    ent_coef: float = 0.015
    ent_coef_end: Optional[float] = None
    vf_coef: float = 0.5
    aux_fame_coef: float = 0.1
    aux_ge30_coef: float = 0.1
    aux_rem_coef: float = 0.05
    max_grad_norm: float = 0.5

    # Locked v2 RL invariants
    gamma: float = 1.0
    lambda_gae: float = 0.93
    lambda_v: float = 1.0

    # PFSP opponent pool
    mirror_prob: float = 0.85
    pfsp_save_interval: int = 10
    pfsp_max_size: int = 16
    pfsp_power: float = 2.0
    pfsp_active_k: int = 2

    # Checkpointing & logging
    save_dir: str = ".scratch/smoke"
    save_interval: int = 10
    log_interval: int = 1
    resume: Optional[str] = None
    device: str = "auto"


def rotate_rel_to_abs(
    vec_rel: np.ndarray,
    active_seat: np.ndarray,
    num_players: np.ndarray,
) -> np.ndarray:
    """Rotate relative-seat array [..., 8] (k=0 is active_seat) to absolute seat order [..., 8]."""
    out = np.zeros_like(vec_rel)
    flat_in = vec_rel.reshape(-1, MAX_PLAYERS)
    flat_out = out.reshape(-1, MAX_PLAYERS)
    act = active_seat.reshape(-1)
    npl = num_players.reshape(-1)
    for k in range(MAX_PLAYERS):
        valid = k < npl
        if not np.any(valid):
            continue
        abs_idx = (act[valid] + k) % npl[valid]
        flat_out[valid, abs_idx] = flat_in[valid, k]
    return out


def rotate_abs_to_rel(
    vec_abs: np.ndarray,
    active_seat: np.ndarray,
    num_players: np.ndarray,
) -> np.ndarray:
    """Rotate absolute-seat array [..., 8] to relative seat order (k=0 is active_seat)."""
    out = np.zeros_like(vec_abs)
    flat_in = vec_abs.reshape(-1, MAX_PLAYERS)
    flat_out = out.reshape(-1, MAX_PLAYERS)
    act = active_seat.reshape(-1)
    npl = num_players.reshape(-1)
    for k in range(MAX_PLAYERS):
        valid = k < npl
        if not np.any(valid):
            continue
        abs_idx = (act[valid] + k) % npl[valid]
        flat_out[valid, k] = flat_in[valid, abs_idx]
    return out


def compute_horse_substep_weights(
    subphase: np.ndarray,
    same_turn_next: np.ndarray,
    done: np.ndarray,
) -> np.ndarray:
    """
    Compute per-step weights for L_V and advantage mean/std:
    Contiguous HorseMarketCycle (subphase == 7) substeps linked by same_turn_next
    receive weight 1.0 / num_substeps_in_turn; all other steps receive 1.0.
    Args:
        subphase: [T, E] int32
        same_turn_next: [T, E] bool
        done: [T, E] bool
    Returns:
        weights: [T, E] float32
    """
    t_len, n_envs = subphase.shape
    weights = np.ones((t_len, n_envs), dtype=np.float32)
    is_horse = subphase == SUBPHASE_HORSE_MARKET_CYCLE
    if not np.any(is_horse):
        return weights

    for e in range(n_envs):
        t = 0
        while t < t_len:
            if not is_horse[t, e]:
                t += 1
                continue
            start = t
            while (
                t + 1 < t_len
                and not done[t, e]
                and same_turn_next[t, e]
                and is_horse[t + 1, e]
            ):
                t += 1
            count = t - start + 1
            weights[start : t + 1, e] = 1.0 / float(count)
            t += 1
    return weights


def compute_turn_aware_gae_and_v_targets(
    v_vec_rel: np.ndarray,
    next_v_vec_rel: np.ndarray,
    active_seat: np.ndarray,
    next_active_seat: np.ndarray,
    num_players: np.ndarray,
    next_num_players: np.ndarray,
    done: np.ndarray,
    p_vec_abs: np.ndarray,
    same_turn_next: np.ndarray,
    hidden_reveal_occurred: np.ndarray,
    gamma: float = 1.0,
    lambda_gae: float = 0.93,
    lambda_v: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute turn-aware GAE advantages (for active seat at each step, scaled by N)
    and V_vec probability targets (in active seat's relative frame).

    Locked v2 invariants:
      - gamma = 1.0
      - lambda_t = 1.0 iff (same_turn_next and not hidden_reveal_occurred), else lambda_gae (0.93)
      - V_vec target uses frozen pre-update V_vec with the same deterministic intra-turn gate:
        lambda_v_t = 1.0 iff (same_turn_next and not hidden_reveal_occurred), else lambda_v.
        When lambda_v == 1.0 (default), G_abs is pure MC terminal p_vec (bootstrapped only on truncation).

    Shapes:
      v_vec_rel: [T, E, 8]
      next_v_vec_rel: [E, 8]
      active_seat: [T, E], next_active_seat: [E]
      num_players: [T, E], next_num_players: [E]
      done, same_turn_next, hidden_reveal_occurred: [T, E] bool
      p_vec_abs: [T, E, 8]
    Returns:
      advantages: [T, E] float32 (active player's advantage * num_players)
      v_targets_rel: [T, E, 8] float32 (valid probability distribution in relative frame)
    """
    t_len, n_envs = done.shape
    v_abs = rotate_rel_to_abs(v_vec_rel, active_seat, num_players)  # [T, E, 8]
    next_v_abs = rotate_rel_to_abs(next_v_vec_rel, next_active_seat, next_num_players)  # [E, 8]

    adv_abs = np.zeros((t_len, n_envs, MAX_PLAYERS), dtype=np.float32)
    g_abs = np.zeros((t_len, n_envs, MAX_PLAYERS), dtype=np.float32)

    last_gae = np.zeros((n_envs, MAX_PLAYERS), dtype=np.float32)
    last_g = next_v_abs.copy()

    intra_turn_det = same_turn_next & (~hidden_reveal_occurred)

    for t in reversed(range(t_len)):
        not_done = (~done[t]).astype(np.float32)[:, None]  # [E, 1]
        v_next = next_v_abs if t == t_len - 1 else v_abs[t + 1]
        target_next_v = np.where(done[t][:, None], p_vec_abs[t], v_next)

        delta = gamma * target_next_v - v_abs[t]
        lam_gae_t = np.where(intra_turn_det[t], 1.0, lambda_gae).astype(np.float32)[:, None]
        last_gae = delta + gamma * lam_gae_t * not_done * last_gae
        adv_abs[t] = last_gae

        lam_v_t = np.where(intra_turn_det[t], 1.0, lambda_v).astype(np.float32)[:, None]
        g_non_term = (1.0 - lam_v_t) * v_next + lam_v_t * last_g
        last_g = np.where(done[t][:, None], p_vec_abs[t], g_non_term)
        g_abs[t] = last_g

    # Extract acting player's advantage and scale by N (matching r_i = N * p_i - 1 across 5P/6P)
    env_idx = np.arange(n_envs)[None, :]
    t_idx = np.arange(t_len)[:, None]
    advantages = adv_abs[t_idx, env_idx, active_seat] * num_players.astype(np.float32)
    v_targets_rel = rotate_abs_to_rel(g_abs, active_seat, num_players)
    return advantages.astype(np.float32), v_targets_rel.astype(np.float32)


def normalize_advantages_per_n_bucket(
    advantages: np.ndarray,
    num_players: np.ndarray,
    weights: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Normalize advantages separately per N-bucket (2P, 3P, 4P, 5P+) using weighted mean/std.
    Args:
        advantages: [...] float32
        num_players: [...] int32
        weights: [...] float32 (e.g., 1 / num_substeps_in_turn for Horse substeps)
        valid_mask: optional [...] bool mask (e.g., hero-controlled steps)
    Returns:
        norm_adv: same shape float32
    """
    out = np.zeros_like(advantages, dtype=np.float32)
    vm = np.ones_like(advantages, dtype=bool) if valid_mask is None else valid_mask.astype(bool)

    bucket_masks = [
        (num_players == 2) & vm,
        (num_players == 3) & vm,
        (num_players == 4) & vm,
        (num_players >= 5) & vm,
    ]
    for bmask in bucket_masks:
        if not np.any(bmask):
            continue
        w = weights[bmask].astype(np.float64)
        a = advantages[bmask].astype(np.float64)
        w_sum = w.sum()
        if w_sum <= 0.0:
            continue
        mean = (w * a).sum() / w_sum
        var = (w * (a - mean) ** 2).sum() / w_sum
        std = math.sqrt(var + eps)
        out[bmask] = ((a - mean) / std).astype(np.float32)
    return out


def backfill_aux_targets(
    flip_occurred: np.ndarray,
    next_flip_fame_abs: np.ndarray,
    done: np.ndarray,
    step_round: np.ndarray,
    term_round: np.ndarray,
    active_seat: np.ndarray,
    num_players: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Backfill auxiliary targets within each rollout:
      - next_flip_fame_rel [T, E, 8] & aux_flip_valid [T, E]
      - remaining_rounds [T, E] & aux_rem_valid [T, E]
    """
    t_len, n_envs = done.shape
    fame_abs_target = np.zeros((t_len, n_envs, MAX_PLAYERS), dtype=np.float32)
    flip_valid = np.zeros((t_len, n_envs), dtype=bool)
    rem_rounds_target = np.zeros((t_len, n_envs), dtype=np.float32)
    rem_valid = np.zeros((t_len, n_envs), dtype=bool)

    cur_fame = np.zeros((n_envs, MAX_PLAYERS), dtype=np.float32)
    has_fame = np.zeros(n_envs, dtype=bool)
    cur_term_round = np.zeros(n_envs, dtype=np.int32)
    has_term = np.zeros(n_envs, dtype=bool)

    for t in reversed(range(t_len)):
        # Episode boundary: done[t] ends the episode at step t (step t+1 was a new episode)
        if t < t_len - 1:
            reset_mask = done[t]
            has_fame = np.where(reset_mask, False, has_fame)
            has_term = np.where(reset_mask, False, has_term)

        f_mask = flip_occurred[t]
        if np.any(f_mask):
            cur_fame[f_mask] = next_flip_fame_abs[t, f_mask]
            has_fame[f_mask] = True

        d_mask = done[t]
        if np.any(d_mask):
            cur_term_round[d_mask] = term_round[t, d_mask]
            has_term[d_mask] = True

        fame_abs_target[t] = cur_fame
        flip_valid[t] = has_fame
        rem_rounds_target[t] = np.maximum(0, cur_term_round - step_round[t]).astype(np.float32)
        rem_valid[t] = has_term

    fame_rel_target = rotate_abs_to_rel(fame_abs_target, active_seat, num_players)
    return fame_rel_target, flip_valid, rem_rounds_target, rem_valid


def compute_v_vec_ce_loss(
    v_log_probs: torch.Tensor,
    v_targets_rel: torch.Tensor,
    seat_mask: torch.Tensor,
    v_weights: torch.Tensor,
    mirror_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Sync-free mirror-only cross-entropy loss: -sum_k G_k * log V_k(s), weighted by v_weights
    (1/num_substeps), strictly masked to 0 on all non-mirror PFSP games.
    """
    per_step_ce = -(v_targets_rel * v_log_probs * seat_mask.to(v_log_probs.dtype)).sum(dim=-1)
    eff_w = v_weights * mirror_mask.to(v_log_probs.dtype)
    denom = eff_w.sum()
    return torch.where(denom > 0.0, (per_step_ce * eff_w).sum() / denom.clamp(min=1e-8), torch.zeros_like(denom))


def compute_masked_ppo_policy_loss(
    log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    entropy: torch.Tensor,
    is_hero: torch.Tensor,
    clip_coef: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Hero-only clipped PPO policy loss, entropy, approx_kl, and clipfrac.
    Masks logratio before exp() so mismatched PFSP opponent log_probs can never overflow to inf*0=NaN.
    """
    hero_bool = is_hero.bool()
    logratio = torch.where(hero_bool, log_prob - old_log_prob, torch.zeros_like(old_log_prob))
    ratio = logratio.exp()

    hero_f = hero_bool.to(ratio.dtype)
    hero_denom = hero_f.sum().clamp(min=1.0)

    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
    pg_loss = (torch.maximum(pg_loss1, pg_loss2) * hero_f).sum() / hero_denom
    ent_loss = (entropy * hero_f).sum() / hero_denom

    with torch.no_grad():
        approx_kl = (((ratio - 1.0) - logratio) * hero_f).sum() / hero_denom
        clipfrac = (((ratio - 1.0).abs() > clip_coef).to(ratio.dtype) * hero_f).sum() / hero_denom
    return pg_loss, ent_loss, approx_kl, clipfrac


def compute_scheduled_lr(
    base_lr: float,
    step: int,
    schedule_steps: int,
    schedule: str = "cosine",
    min_lr_frac: float = 0.05,
    anneal_lr: bool = True,
) -> float:
    """Step-based LR schedule (cosine/linear/constant) with floor, continuous across resumes."""
    if not anneal_lr or schedule == "constant":
        return float(base_lr)
    progress = min(1.0, max(0.0, float(step) / float(max(1, schedule_steps))))
    floor_frac = min(1.0, max(0.0, float(min_lr_frac)))
    if schedule == "cosine":
        factor = floor_frac + 0.5 * (1.0 - floor_frac) * (1.0 + math.cos(math.pi * progress))
    elif schedule == "linear":
        factor = floor_frac + (1.0 - floor_frac) * (1.0 - progress)
    else:
        raise ValueError(f"Unknown lr_schedule: {schedule!r}")
    return max(1e-6, float(base_lr) * factor)


def compute_scheduled_ent_coef(
    ent_coef: float,
    ent_coef_end: Optional[float],
    step: int,
    schedule_steps: int,
    schedule: str = "cosine",
) -> float:
    """Step-based entropy coefficient schedule (constant when ent_coef_end is None)."""
    if ent_coef_end is None or ent_coef_end == ent_coef or schedule == "constant":
        return float(ent_coef)
    progress = min(1.0, max(0.0, float(step) / float(max(1, schedule_steps))))
    if schedule == "cosine":
        decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    elif schedule == "linear":
        decay = 1.0 - progress
    else:
        raise ValueError(f"Unknown schedule: {schedule!r}")
    return float(ent_coef_end) + (float(ent_coef) - float(ent_coef_end)) * decay


def normalize_pfsp_win_rate(raw_win_rate: float, par_win_rate: float) -> float:
    """Convert N-player raw win rate and par (1/N) to Plackett-Luce 2P-equivalent win rate in [0, 1]."""
    p = min(1.0, max(0.0, float(raw_win_rate)))
    par = min(1.0 - 1e-6, max(1e-6, float(par_win_rate)))
    num = p * (1.0 - par)
    den = num + (1.0 - p) * par
    if den <= 0.0:
        return 0.5
    return num / den


class PFSPPool:
    """Prioritized Fictitious Self-Play pool of historical PolicyValueNet snapshots."""

    def __init__(self, max_size: int = 16, power: float = 2.0, device: torch.device = torch.device("cpu")) -> None:
        self.max_size = max_size
        self.power = power
        self.device = device
        self.entries: List[Dict[str, Any]] = []
        self._models: List[PolicyValueNet] = []
        self._next_id: int = 0
        self._id_to_pos: Dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def _rebuild_id_map(self) -> None:
        self._id_to_pos = {int(e["id"]): i for i, e in enumerate(self.entries)}

    def add_snapshot(self, model: PolicyValueNet, step: int) -> int:
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        snap = PolicyValueNet().to(self.device)
        snap.load_state_dict(sd)
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)

        snap_id = self._next_id
        self._next_id += 1
        entry = {
            "id": snap_id,
            "step": int(step),
            "win_rate": 0.5,
            "raw_win_rate": 0.5,
            "par_win_rate": 0.5,
            "games": 0,
            "state_dict": sd,
        }
        if len(self.entries) >= self.max_size:
            self.entries.pop(0)
            self._models.pop(0)
        self.entries.append(entry)
        self._models.append(snap)
        self._rebuild_id_map()
        return snap_id

    def _sampling_probs(self) -> np.ndarray:
        weights = np.array(
            [(max(0.0, 1.0 - e["win_rate"]) ** self.power) + 0.05 for e in self.entries],
            dtype=np.float64,
        )
        return weights / weights.sum()

    def sample_opponent_idx(self, rng: np.random.Generator) -> int:
        if not self.entries:
            return -1
        return int(rng.choice(len(self.entries), p=self._sampling_probs()))

    def sample_active_ids(
        self,
        rng: np.random.Generator,
        k: int,
        exclude_ids: Optional[Set[int]] = None,
    ) -> List[int]:
        """Sample up to k distinct opponent snapshot IDs according to PFSP priority weights."""
        if not self.entries:
            return []
        probs = self._sampling_probs()
        if exclude_ids:
            eligible = [i for i, e in enumerate(self.entries) if int(e["id"]) not in exclude_ids]
            if not eligible:
                return []
            if k <= 0 or k >= len(eligible):
                return [int(self.entries[i]["id"]) for i in eligible]
            sub_probs = probs[eligible]
            sub_probs = sub_probs / sub_probs.sum()
            chosen = rng.choice(eligible, size=k, replace=False, p=sub_probs)
            return [int(self.entries[int(idx)]["id"]) for idx in chosen]
        n = len(self.entries)
        if k <= 0 or k >= n:
            return [int(e["id"]) for e in self.entries]
        chosen = rng.choice(n, size=k, replace=False, p=probs)
        return [int(self.entries[int(idx)]["id"]) for idx in chosen]

    def _record_at_pos(self, pos: int, hero_win_prob: float, num_players: int = 2) -> None:
        e = self.entries[pos]
        e["games"] += 1
        alpha = max(0.05, 1.0 / min(e["games"], 20))
        par = 1.0 / float(max(2, int(num_players)))
        e["raw_win_rate"] = (1.0 - alpha) * e["raw_win_rate"] + alpha * float(hero_win_prob)
        e["par_win_rate"] = (1.0 - alpha) * e["par_win_rate"] + alpha * par
        e["win_rate"] = normalize_pfsp_win_rate(e["raw_win_rate"], e["par_win_rate"])

    def record_outcome(self, idx: int, hero_win_prob: float, num_players: int = 2) -> None:
        if 0 <= idx < len(self.entries):
            self._record_at_pos(idx, hero_win_prob, num_players=num_players)

    def record_outcome_by_id(self, snap_id: int, hero_win_prob: float, num_players: int = 2) -> None:
        pos = self._id_to_pos.get(int(snap_id))
        if pos is not None:
            self._record_at_pos(pos, hero_win_prob, num_players=num_players)

    def get_model(self, idx: int) -> PolicyValueNet:
        return self._models[idx]

    def get_model_by_id(self, snap_id: int) -> Optional[PolicyValueNet]:
        pos = self._id_to_pos.get(int(snap_id))
        if pos is None:
            return None
        return self._models[pos]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "max_size": self.max_size,
            "power": self.power,
            "next_id": self._next_id,
            "entries": self.entries,
        }

    def load_state_dict(self, data: Dict[str, Any]) -> None:
        self.max_size = int(data.get("max_size", self.max_size))
        self.power = float(data.get("power", self.power))
        self.entries = []
        self._models = []
        max_seen_id = -1
        for i, e in enumerate(data.get("entries", [])):
            sd = e["state_dict"]
            snap = PolicyValueNet().to(self.device)
            snap.load_state_dict(sd)
            snap.eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            snap_id = int(e.get("id", i))
            max_seen_id = max(max_seen_id, snap_id)
            win_rate = float(e["win_rate"])
            raw_wr = float(e.get("raw_win_rate", win_rate))
            par_wr = float(e.get("par_win_rate", 0.5))
            self.entries.append(
                {
                    "id": snap_id,
                    "step": int(e["step"]),
                    "win_rate": win_rate,
                    "raw_win_rate": raw_wr,
                    "par_win_rate": par_wr,
                    "games": int(e["games"]),
                    "state_dict": sd,
                }
            )
            self._models.append(snap)
        self._next_id = int(data.get("next_id", max_seen_id + 1))
        self._rebuild_id_map()


class PFSPActiveSlotManager:
    """
    Sticky-slot drain-and-refill manager for active PFSP opponents.

    Guarantees two invariants across multi-update episodes:
      1. Distinct in-flight opponent IDs across all envs stay strictly <= active_k (when active_k > 0).
      2. In-flight episodes never swap opponents mid-game, preserving exact PFSP win-rate attribution.
    """

    def __init__(self, active_k: int) -> None:
        self.active_k = int(active_k)
        self.active_slots: List[int] = []
        self.draining_ids: Set[int] = set()
        self.in_flight_counts: Dict[int, int] = {}

    def _refill_slots(
        self,
        pfsp: PFSPPool,
        rng: np.random.Generator,
        extra_exclude: Optional[Set[int]] = None,
    ) -> None:
        if self.active_k <= 0 or len(pfsp) == 0:
            return
        needed = self.active_k - len(self.active_slots)
        if needed <= 0:
            return
        exclude = set(self.active_slots)
        if extra_exclude:
            exclude |= extra_exclude
        new_ids = pfsp.sample_active_ids(rng, needed, exclude_ids=exclude)
        self.active_slots.extend(new_ids)
        remaining = self.active_k - len(self.active_slots)
        if remaining > 0 and extra_exclude:
            fallback = pfsp.sample_active_ids(rng, remaining, exclude_ids=set(self.active_slots))
            self.active_slots.extend(fallback)

    def _reap_drained(self) -> List[int]:
        reaped: List[int] = []
        if not self.draining_ids:
            return reaped
        kept: List[int] = []
        for cid in self.active_slots:
            if cid in self.draining_ids and self.in_flight_counts.get(cid, 0) <= 0:
                self.draining_ids.discard(cid)
                self.in_flight_counts.pop(cid, None)
                reaped.append(cid)
            else:
                kept.append(cid)
        self.active_slots = kept
        return reaped

    def sync_with_pool(
        self,
        pfsp: PFSPPool,
        rng: np.random.Generator,
        rotate: bool = True,
    ) -> List[int]:
        if self.active_k <= 0:
            self.active_slots = [int(e["id"]) for e in pfsp.entries]
            self.draining_ids.clear()
            return list(self.active_slots)

        for cid in self.active_slots:
            if pfsp.get_model_by_id(cid) is None:
                self.draining_ids.add(cid)

        reaped = self._reap_drained()
        self._refill_slots(pfsp, rng, extra_exclude=set(reaped) if reaped else None)

        if rotate and not self.draining_ids and self.active_slots:
            active_set = set(self.active_slots)
            has_unused = any(int(e["id"]) not in active_set for e in pfsp.entries)
            if has_unused:
                oldest = self.active_slots[0]
                self.draining_ids.add(oldest)
                if self.in_flight_counts.get(oldest, 0) <= 0:
                    self._reap_drained()
                    self._refill_slots(pfsp, rng, extra_exclude={oldest})

        return self.assignable_ids()

    def assignable_ids(self) -> List[int]:
        return [cid for cid in self.active_slots if cid not in self.draining_ids]

    def acquire(self, rng: np.random.Generator, pfsp: PFSPPool) -> Optional[int]:
        if len(pfsp) == 0:
            return None
        if self.active_k <= 0:
            idx = pfsp.sample_opponent_idx(rng)
            if idx < 0:
                return None
            cid = int(pfsp.entries[idx]["id"])
            self.in_flight_counts[cid] = self.in_flight_counts.get(cid, 0) + 1
            return cid

        avail = [
            cid
            for cid in self.active_slots
            if cid not in self.draining_ids and pfsp.get_model_by_id(cid) is not None
        ]
        if not avail:
            return None
        cid = avail[int(rng.integers(0, len(avail)))]
        self.in_flight_counts[cid] = self.in_flight_counts.get(cid, 0) + 1
        return cid

    def release(self, snap_id: int, pfsp: PFSPPool, rng: np.random.Generator) -> None:
        cid = int(snap_id)
        cnt = self.in_flight_counts.get(cid, 0) - 1
        if cnt > 0:
            self.in_flight_counts[cid] = cnt
        else:
            self.in_flight_counts.pop(cid, None)
            if self.active_k > 0 and cid in self.draining_ids:
                self._reap_drained()
                self._refill_slots(pfsp, rng, extra_exclude={cid})


def save_checkpoint(
    path: Path,
    model: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    pfsp: PFSPPool,
    cfg: PPOConfig,
    update: int,
    global_step: int,
    np_rng: np.random.Generator,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "pfsp_state": pfsp.state_dict(),
        "config": asdict(cfg),
        "update": int(update),
        "global_step": int(global_step),
        "py_rng_state": random.getstate(),
        "np_rng_state": np_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(
    path: Path,
    model: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    pfsp: PFSPPool,
    np_rng: np.random.Generator,
    device: torch.device,
) -> Tuple[int, int]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if "pfsp_state" in ckpt:
        pfsp.load_state_dict(ckpt["pfsp_state"])
    if "py_rng_state" in ckpt:
        random.setstate(ckpt["py_rng_state"])
    if "np_rng_state" in ckpt:
        np_rng.bit_generator.state = ckpt["np_rng_state"]
    if "torch_rng_state" in ckpt:
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
    if torch.cuda.is_available() and ckpt.get("torch_cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["torch_cuda_rng_state"]])
    return int(ckpt["update"]), int(ckpt["global_step"])


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def train(cfg: PPOConfig) -> Dict[str, Any]:
    device = resolve_device(cfg.device)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = save_dir / "metrics.jsonl"

    model = PolicyValueNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, eps=1e-5, weight_decay=1e-4)
    pfsp = PFSPPool(max_size=cfg.pfsp_max_size, power=cfg.pfsp_power, device=device)

    start_update = 0
    global_step = 0

    resume_path: Optional[Path] = None
    if cfg.resume == "auto":
        cand = save_dir / "latest.pt"
        if cand.exists():
            resume_path = cand
    elif cfg.resume:
        resume_path = Path(cfg.resume)

    if resume_path is not None and resume_path.exists():
        start_update, global_step = load_checkpoint(resume_path, model, optimizer, pfsp, np_rng, device)
        print(f"Resumed from {resume_path} at update={start_update}, global_step={global_step}")

    batch_size = cfg.num_envs * cfg.num_steps
    start_global_step = global_step
    remaining_steps = max(0, cfg.total_steps - start_global_step)
    extra_updates = (
        max(1, math.ceil(cfg.total_steps / batch_size))
        if start_global_step == 0
        else (math.ceil(remaining_steps / batch_size) if remaining_steps > 0 else 0)
    )
    num_updates = start_update + extra_updates
    schedule_steps = cfg.lr_schedule_steps if cfg.lr_schedule_steps is not None else cfg.total_steps

    env = fliptoons_py.VecEnv(
        num_envs=cfg.num_envs,
        seed=cfg.seed + start_update * 1009,
        season=cfg.season,
        m_flips=cfg.m_flips,
        player_mix=cfg.player_mix,
        num_threads=cfg.num_threads,
    )
    out = env.reset()

    # Per-env episode assignment (mirror vs PFSP historical opponent)
    env_is_mirror = np.ones(cfg.num_envs, dtype=bool)
    env_hero_seat = np.zeros(cfg.num_envs, dtype=np.int32)
    env_opp_id = np.full(cfg.num_envs, -1, dtype=np.int32)
    slot_mgr = PFSPActiveSlotManager(cfg.pfsp_active_k)
    if len(pfsp) > 0:
        slot_mgr.sync_with_pool(pfsp, np_rng, rotate=False)
    curr_round = out["round_number"].copy()

    def assign_env_mode(i: int, n_players_i: int) -> None:
        if len(pfsp) == 0 or np_rng.random() < cfg.mirror_prob:
            env_is_mirror[i] = True
            env_hero_seat[i] = 0
            env_opp_id[i] = -1
        else:
            opp_id = slot_mgr.acquire(np_rng, pfsp)
            if opp_id is None:
                env_is_mirror[i] = True
                env_hero_seat[i] = 0
                env_opp_id[i] = -1
            else:
                env_is_mirror[i] = False
                env_hero_seat[i] = int(np_rng.integers(0, n_players_i))
                env_opp_id[i] = opp_id

    for i in range(cfg.num_envs):
        assign_env_mode(i, int(out["num_players"][i]))

    # Pre-allocated rollout buffers (CPU numpy for zero-overhead step storage)
    T, E = cfg.num_steps, cfg.num_envs
    b_obs_seat = np.zeros((T, E, MAX_PLAYERS, F_SEAT), dtype=np.float32)
    b_obs_global = np.zeros((T, E, F_GLOBAL), dtype=np.float32)
    b_seat_mask = np.zeros((T, E, MAX_PLAYERS), dtype=bool)
    b_action_mask = np.zeros((T, E, NUM_ACTIONS), dtype=bool)
    b_subphase = np.zeros((T, E), dtype=np.int32)
    b_active_seat = np.zeros((T, E), dtype=np.int32)
    b_num_players = np.zeros((T, E), dtype=np.int32)
    b_actions = np.zeros((T, E), dtype=np.int64)
    b_log_probs = np.zeros((T, E), dtype=np.float32)
    b_v_vec = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    b_done = np.zeros((T, E), dtype=bool)
    b_p_vec = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    b_same_turn = np.zeros((T, E), dtype=bool)
    b_hidden_reveal = np.zeros((T, E), dtype=bool)
    b_flip_occ = np.zeros((T, E), dtype=bool)
    b_next_flip_fame = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    b_step_round = np.zeros((T, E), dtype=np.int32)
    b_term_round = np.zeros((T, E), dtype=np.int32)
    b_is_mirror = np.zeros((T, E), dtype=bool)
    b_is_hero_step = np.zeros((T, E), dtype=bool)

    start_time = time.perf_counter()
    total_episodes = 0
    history: List[Dict[str, Any]] = []

    for update in range(start_update + 1, num_updates + 1):
        cur_lr = compute_scheduled_lr(
            base_lr=cfg.lr,
            step=global_step,
            schedule_steps=schedule_steps,
            schedule=cfg.lr_schedule,
            min_lr_frac=cfg.min_lr_frac,
            anneal_lr=cfg.anneal_lr,
        )
        optimizer.param_groups[0]["lr"] = cur_lr
        cur_ent_coef = compute_scheduled_ent_coef(
            ent_coef=cfg.ent_coef,
            ent_coef_end=cfg.ent_coef_end,
            step=global_step,
            schedule_steps=schedule_steps,
            schedule=cfg.lr_schedule,
        )
        if len(pfsp) > 0:
            slot_mgr.sync_with_pool(pfsp, np_rng, rotate=True)

        model.eval()
        ep_in_update = 0

        # 1. Rollout collection
        for t in range(T):
            b_obs_seat[t] = out["obs_seat"]
            b_obs_global[t] = out["obs_global"]
            b_seat_mask[t] = out["seat_mask"]
            b_action_mask[t] = out["action_mask"]
            b_subphase[t] = out["subphase"]
            b_active_seat[t] = out["active_seat"]
            b_num_players[t] = out["num_players"]
            b_step_round[t] = curr_round
            b_is_mirror[t] = env_is_mirror
            is_hero = env_is_mirror | (out["active_seat"] == env_hero_seat)
            b_is_hero_step[t] = is_hero

            with torch.no_grad():
                t_seat = torch.from_numpy(b_obs_seat[t]).to(device, non_blocking=True)
                t_glob = torch.from_numpy(b_obs_global[t]).to(device, non_blocking=True)
                t_sm = torch.from_numpy(b_seat_mask[t]).to(device, non_blocking=True)
                t_sp = torch.from_numpy(b_subphase[t]).to(device, non_blocking=True)
                t_am = torch.from_numpy(b_action_mask[t]).to(device, non_blocking=True)

                res = model.get_action_and_value(t_seat, t_glob, t_sm, t_sp, t_am)
                actions_t = res["action"]

                # Override actions on opponent-controlled steps in PFSP games on-device (no per-ckpt syncs)
                opp_mask = ~is_hero
                if np.any(opp_mask):
                    opp_indices = np.nonzero(opp_mask)[0]
                    by_ckpt: Dict[int, List[int]] = {}
                    for idx_e in opp_indices:
                        c_id = int(env_opp_id[idx_e])
                        by_ckpt.setdefault(c_id, []).append(int(idx_e))
                    for c_id, idxs in by_ckpt.items():
                        opp_model = pfsp.get_model_by_id(c_id)
                        if opp_model is None:
                            continue
                        idx_t = torch.as_tensor(idxs, dtype=torch.long, device=device)
                        o_out = opp_model(
                            t_seat[idx_t],
                            t_glob[idx_t],
                            t_sm[idx_t],
                            t_sp[idx_t],
                        )
                        actions_t[idx_t] = opp_model.masked_categorical(
                            o_out["logits"], t_am[idx_t]
                        ).sample()

                actions_np = actions_t.cpu().numpy()
                log_probs_np = res["log_prob"].cpu().numpy()
                v_vec_np = res["v_vec"].cpu().numpy()

            b_actions[t] = actions_np
            b_log_probs[t] = log_probs_np
            b_v_vec[t] = v_vec_np

            out = env.step(actions_np)
            global_step += E

            done_t = out["done"].copy()
            b_done[t] = done_t
            b_p_vec[t] = out["p_vec"]
            b_same_turn[t] = out["same_turn_next"]
            b_hidden_reveal[t] = out["hidden_reveal_occurred"]
            b_flip_occ[t] = out["flip_occurred"]
            b_next_flip_fame[t] = out["next_flip_fame"]
            b_term_round[t] = out["round_number"]

            # Track exact round number of the NEW state (handles auto-reset envs that skip round 1)
            curr_round = np.rint(out["obs_global"][:, GLOBAL_ROUND_IDX] * 10.0).astype(np.int32)

            if np.any(done_t):
                done_envs = np.nonzero(done_t)[0]
                ep_in_update += len(done_envs)
                total_episodes += len(done_envs)
                for idx_e in done_envs:
                    if not env_is_mirror[idx_e]:
                        finished_opp_id = int(env_opp_id[idx_e])
                        pfsp.record_outcome_by_id(
                            finished_opp_id,
                            float(out["p_vec"][idx_e, env_hero_seat[idx_e]]),
                            num_players=int(b_num_players[t, idx_e]),
                        )
                        slot_mgr.release(finished_opp_id, pfsp, np_rng)
                    assign_env_mode(int(idx_e), int(out["num_players"][idx_e]))

        # Bootstrap V_vec at T
        with torch.no_grad():
            next_out = model(
                torch.from_numpy(out["obs_seat"]).to(device),
                torch.from_numpy(out["obs_global"]).to(device),
                torch.from_numpy(out["seat_mask"]).to(device),
                torch.from_numpy(out["subphase"]).to(device),
            )
            next_v_vec = next_out["v_vec"].cpu().numpy()

        # 2. Credit assignment & targets
        v_weights = compute_horse_substep_weights(b_subphase, b_same_turn, b_done)
        adv_raw, v_targets_rel = compute_turn_aware_gae_and_v_targets(
            v_vec_rel=b_v_vec,
            next_v_vec_rel=next_v_vec,
            active_seat=b_active_seat,
            next_active_seat=out["active_seat"].copy(),
            num_players=b_num_players,
            next_num_players=out["num_players"].copy(),
            done=b_done,
            p_vec_abs=b_p_vec,
            same_turn_next=b_same_turn,
            hidden_reveal_occurred=b_hidden_reveal,
            gamma=cfg.gamma,
            lambda_gae=cfg.lambda_gae,
            lambda_v=cfg.lambda_v,
        )
        adv_norm = normalize_advantages_per_n_bucket(
            adv_raw, b_num_players, v_weights, valid_mask=b_is_hero_step
        )
        aux_fame_rel, aux_flip_valid, aux_rem_rounds, aux_rem_valid = backfill_aux_targets(
            flip_occurred=b_flip_occ,
            next_flip_fame_abs=b_next_flip_fame,
            done=b_done,
            step_round=b_step_round,
            term_round=b_term_round,
            active_seat=b_active_seat,
            num_players=b_num_players,
        )

        # Flatten [T, E, ...] -> [B, ...] and transfer to device ONCE per update
        f_obs_seat = torch.from_numpy(b_obs_seat.reshape(batch_size, MAX_PLAYERS, F_SEAT)).to(device, non_blocking=True)
        f_obs_global = torch.from_numpy(b_obs_global.reshape(batch_size, F_GLOBAL)).to(device, non_blocking=True)
        f_seat_mask = torch.from_numpy(b_seat_mask.reshape(batch_size, MAX_PLAYERS)).to(device, non_blocking=True)
        f_action_mask = torch.from_numpy(b_action_mask.reshape(batch_size, NUM_ACTIONS)).to(device, non_blocking=True)
        f_subphase = torch.from_numpy(b_subphase.reshape(batch_size)).to(device, non_blocking=True)
        f_actions = torch.from_numpy(b_actions.reshape(batch_size)).to(device, non_blocking=True)
        f_old_logp = torch.from_numpy(b_log_probs.reshape(batch_size)).to(device, non_blocking=True)
        f_adv = torch.from_numpy(adv_norm.reshape(batch_size)).to(device, non_blocking=True)
        f_v_targets = torch.from_numpy(v_targets_rel.reshape(batch_size, MAX_PLAYERS)).to(device, non_blocking=True)
        f_v_weights = torch.from_numpy(v_weights.reshape(batch_size)).to(device, non_blocking=True)
        f_is_mirror = torch.from_numpy(b_is_mirror.reshape(batch_size)).to(device, non_blocking=True)
        f_is_hero = torch.from_numpy(b_is_hero_step.reshape(batch_size)).to(device, non_blocking=True)
        f_aux_fame = torch.from_numpy((aux_fame_rel / 30.0).reshape(batch_size, MAX_PLAYERS)).to(device, non_blocking=True)
        f_aux_ge30 = torch.from_numpy((aux_fame_rel >= 30.0).astype(np.float32).reshape(batch_size, MAX_PLAYERS)).to(device, non_blocking=True)
        f_aux_flip_valid = torch.from_numpy((aux_flip_valid & b_is_mirror).reshape(batch_size)).to(device, non_blocking=True)
        f_aux_rem = torch.from_numpy((aux_rem_rounds / 10.0).reshape(batch_size)).to(device, non_blocking=True)
        f_aux_rem_valid = torch.from_numpy((aux_rem_valid & b_is_mirror).reshape(batch_size)).to(device, non_blocking=True)

        # 3. PPO minibatch updates (zero per-minibatch GPU-CPU syncs)
        model.train()
        mb_size = min(cfg.minibatch_size, batch_size)
        inds = np.arange(batch_size)

        acc_pg = torch.zeros((), device=device)
        acc_v = torch.zeros((), device=device)
        acc_aux = torch.zeros((), device=device)
        acc_ent = torch.zeros((), device=device)
        acc_kl = torch.zeros((), device=device)
        acc_clip = torch.zeros((), device=device)
        all_finite = torch.tensor(True, device=device)
        mb_count = 0

        for _ in range(cfg.update_epochs):
            np_rng.shuffle(inds)
            inds_t = torch.from_numpy(inds).to(device, non_blocking=True)
            for start in range(0, batch_size, mb_size):
                mb_t = inds_t[start : start + mb_size]

                mb_seat = f_obs_seat[mb_t]
                mb_glob = f_obs_global[mb_t]
                mb_sm = f_seat_mask[mb_t]
                mb_am = f_action_mask[mb_t]
                mb_sp = f_subphase[mb_t]
                mb_act = f_actions[mb_t]
                mb_old_lp = f_old_logp[mb_t]
                mb_adv = f_adv[mb_t]
                mb_vt = f_v_targets[mb_t]
                mb_vw = f_v_weights[mb_t]
                mb_mir = f_is_mirror[mb_t]
                mb_hero = f_is_hero[mb_t]
                mb_afame = f_aux_fame[mb_t]
                mb_age30 = f_aux_ge30[mb_t]
                mb_afval = f_aux_flip_valid[mb_t]
                mb_arem = f_aux_rem[mb_t]
                mb_arval = f_aux_rem_valid[mb_t]

                fwd = model.get_action_and_value(
                    mb_seat, mb_glob, mb_sm, mb_sp, mb_am, action=mb_act, return_aux=True
                )

                pg_loss, ent_loss, approx_kl, clipfrac = compute_masked_ppo_policy_loss(
                    fwd["log_prob"], mb_old_lp, mb_adv, fwd["entropy"], mb_hero, cfg.clip_coef
                )

                # Mirror-only V_vec cross-entropy loss weighted by 1/num_substeps
                v_loss = compute_v_vec_ce_loss(fwd["v_log_probs"], mb_vt, mb_sm, mb_vw, mb_mir)

                # Sync-free training-only Aux losses (reduction="none" avoids CUDA nonzero syncs)
                seat_flip_f = (mb_sm & mb_afval.unsqueeze(-1)).to(mb_afame.dtype)
                sf_denom = seat_flip_f.sum().clamp(min=1.0)
                aux_fame_loss = (
                    F.huber_loss(fwd["aux_next_flip_fame"], mb_afame, reduction="none", delta=0.5) * seat_flip_f
                ).sum() / sf_denom
                aux_ge30_loss = (
                    F.binary_cross_entropy_with_logits(fwd["aux_p_ge_30_logit"], mb_age30, reduction="none")
                    * seat_flip_f
                ).sum() / sf_denom

                ar_f = mb_arval.to(mb_arem.dtype)
                ar_denom = ar_f.sum().clamp(min=1.0)
                aux_rem_loss = (
                    F.huber_loss(fwd["aux_rem_rounds"], mb_arem, reduction="none", delta=0.5) * ar_f
                ).sum() / ar_denom

                aux_total = (
                    cfg.aux_fame_coef * aux_fame_loss
                    + cfg.aux_ge30_coef * aux_ge30_loss
                    + cfg.aux_rem_coef * aux_rem_loss
                )
                loss = pg_loss - cur_ent_coef * ent_loss + cfg.vf_coef * v_loss + aux_total

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                with torch.no_grad():
                    all_finite = all_finite & torch.isfinite(loss)
                    acc_pg = acc_pg + pg_loss
                    acc_v = acc_v + v_loss
                    acc_aux = acc_aux + (aux_fame_loss + aux_ge30_loss + aux_rem_loss)
                    acc_ent = acc_ent + ent_loss
                    acc_kl = acc_kl + approx_kl
                    acc_clip = acc_clip + clipfrac
                    mb_count += 1

        if not bool(all_finite.item()):
            raise RuntimeError(f"Non-finite loss detected at update={update}, step={global_step}")
        inv_mb = 1.0 / float(max(1, mb_count))

        if update % cfg.pfsp_save_interval == 0:
            pfsp.add_snapshot(model, global_step)

        elapsed = time.perf_counter() - start_time
        sps = (global_step - start_global_step) / max(1e-6, elapsed)
        pfsp_mean_wr = (
            float(np.mean([e["win_rate"] for e in pfsp.entries])) if len(pfsp) > 0 else float("nan")
        )
        rec = {
            "update": update,
            "global_step": global_step,
            "episodes": total_episodes,
            "sps": round(sps, 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "ent_coef": float(cur_ent_coef),
            "pg_loss": float(acc_pg.item() * inv_mb),
            "v_ce": float(acc_v.item() * inv_mb),
            "aux_loss": float(acc_aux.item() * inv_mb),
            "entropy": float(acc_ent.item() * inv_mb),
            "approx_kl": float(acc_kl.item() * inv_mb),
            "clipfrac": float(acc_clip.item() * inv_mb),
            "pfsp_pool": len(pfsp),
            "pfsp_wr": None if math.isnan(pfsp_mean_wr) else round(pfsp_mean_wr, 4),
        }
        history.append(rec)

        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        if update % cfg.log_interval == 0 or update == num_updates:
            print(
                f"upd {update:4d}/{num_updates} | step {global_step:8d} | sps {sps:7.0f} | "
                f"ep {total_episodes:5d} | v_ce {rec['v_ce']:.4f} | aux {rec['aux_loss']:.4f} | "
                f"ent {rec['entropy']:.3f} | kl {rec['approx_kl']:.4f} | pool {len(pfsp)}"
            )

        if update % cfg.save_interval == 0 or update == num_updates:
            save_checkpoint(save_dir / "latest.pt", model, optimizer, pfsp, cfg, update, global_step, np_rng)
            export_f16_file(model, save_dir / "latest.bin")

    return {
        "final_step": global_step,
        "total_episodes": total_episodes,
        "elapsed_sec": time.perf_counter() - start_time,
        "latest_pt": str(save_dir / "latest.pt"),
        "latest_bin": str(save_dir / "latest.bin"),
        "history": history,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CleanRL-style Maskable PPO trainer for FlipToons v2")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--season", type=str, default="s2", choices=["s1", "s2", "combined"])
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--total-steps", type=int, default=200_000)
    p.add_argument("--m-flips", type=int, default=64)
    p.add_argument("--player-mix", type=float, nargs=4, default=[0.50, 0.25, 0.20, 0.05])
    p.add_argument("--num-threads", type=int, default=None)

    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-anneal-lr", action="store_true")
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "linear", "constant"])
    p.add_argument("--min-lr-frac", type=float, default=0.05)
    p.add_argument("--lr-schedule-steps", type=int, default=None, help="Total step horizon for LR/entropy schedule (defaults to --total-steps)")
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--ent-coef-end", type=float, default=None, help="Optional final entropy coef annealed over schedule horizon")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)

    p.add_argument("--lambda-gae", type=float, default=0.93)
    p.add_argument("--lambda-v", type=float, default=1.0, help="V_vec target lambda (1.0=pure MC; 0.95/0.98 for Day-1 ablation)")

    p.add_argument("--mirror-prob", type=float, default=0.85)
    p.add_argument("--pfsp-save-interval", type=int, default=10)
    p.add_argument("--pfsp-max-size", type=int, default=16)
    p.add_argument("--pfsp-active-k", type=int, default=2, help="Active PFSP opponent snapshots sampled per update (<=0 uses full pool)")

    p.add_argument("--save-dir", type=str, default=".scratch/smoke")
    p.add_argument("--save-interval", type=int, default=10)
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--resume", type=str, default=None, help="Path to .pt checkpoint or 'auto'")
    p.add_argument("--device", type=str, default="auto")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = PPOConfig(
        seed=args.seed,
        season=args.season,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        total_steps=args.total_steps,
        m_flips=args.m_flips,
        player_mix=tuple(args.player_mix),
        num_threads=args.num_threads,
        lr=args.lr,
        anneal_lr=not args.no_anneal_lr,
        lr_schedule=args.lr_schedule,
        min_lr_frac=args.min_lr_frac,
        lr_schedule_steps=args.lr_schedule_steps,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        clip_coef=args.clip_coef,
        ent_coef=args.ent_coef,
        ent_coef_end=args.ent_coef_end,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        lambda_gae=args.lambda_gae,
        lambda_v=args.lambda_v,
        mirror_prob=args.mirror_prob,
        pfsp_save_interval=args.pfsp_save_interval,
        pfsp_max_size=args.pfsp_max_size,
        pfsp_active_k=args.pfsp_active_k,
        save_dir=args.save_dir,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        resume=args.resume,
        device=args.device,
    )
    train(cfg)


if __name__ == "__main__":
    main()
