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
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .export_weights import (
    detect_state_dict_arch,
    export_f16_v3_file,
    load_f16_file,
)
from .model import F_GLOBAL, F_SEAT, MAX_PLAYERS, NUM_ACTIONS, PolicyValueNet
from .model_v3 import AUX_MARGIN_BINS, PolicyValueNetV3
from .train_ppo import (
    GLOBAL_ROUND_IDX,
    PFSPActiveSlotManager,
    compute_horse_substep_weights,
    compute_masked_ppo_policy_loss,
    compute_v_vec_ce_loss,
    normalize_advantages_per_n_bucket,
    normalize_pfsp_win_rate,
    resolve_device,
    rotate_abs_to_rel,
    rotate_rel_to_abs,
)

AnchorModel = Union[PolicyValueNet, PolicyValueNetV3]


@dataclass
class PPOv3Config:
    seed: int = 42
    season: str = "s2"
    num_envs: int = 256
    num_steps: int = 64
    total_steps: int = 150_000_000
    m_flips: int = 32
    player_mix: Tuple[float, float, float, float] = (0.50, 0.25, 0.20, 0.05)
    num_threads: Optional[int] = None

    # Optimization & WSD LR schedule
    lr: float = 1.5e-4
    warmup_frac: float = 0.03
    decay_frac: float = 0.15
    min_lr_frac: float = 0.05
    lr_schedule_steps: Optional[int] = None
    update_epochs: int = 4
    minibatch_size: int = 1024
    clip_coef: float = 0.2
    max_grad_norm: float = 0.5
    use_amp: bool = True

    # Anti-collapse regularization
    ent_coef: float = 0.005
    ent_floor_coef: float = 0.10
    ent_floor_early: float = 0.12  # R1-4
    ent_floor_late: float = 0.06  # R5-8+
    ent_early_max_round: int = 4
    beta_kl: float = 0.02
    kl_anchor_bin: Optional[str] = None
    beta_anchor: float = 0.0

    # Value & Auxiliary loss weights
    vf_dec_coef: float = 0.5
    vf_after_coef: float = 0.5
    aux_flip_coef: float = 0.10
    aux_rem_coef: float = 0.05
    aux_margin_coef: float = 0.10
    hl_gauss_sigma: float = 1.5

    # Round-boundary TD(lambda) & EMA targets
    gamma: float = 1.0
    lambda_gae: float = 0.93
    lambda_round: float = 0.85
    td_mix: float = 0.5
    ema_target_decay: float = 0.999
    ema_policy_decay: float = 0.995

    # Single-Point Exploring Starts
    exploring_start_prob: float = 0.15
    es_max_step: int = 15
    es_top_k: int = 5
    es_tau: float = 1.5

    # 3-Tier 48-Slot Opponent Pool (50% mirror, 30% recent PFSP, 20% permanent anchors)
    mirror_prob: float = 0.50
    recent_prob: float = 0.30
    anchor_prob: float = 0.20
    recent_max_size: int = 16
    anchor_max_size: int = 32
    pfsp_power: float = 2.0
    pfsp_active_k: int = 4
    pfsp_save_interval_steps: int = 500_000
    anchor_bins: Tuple[str, ...] = ()

    # Checkpointing & logging
    output_dir: str = ".scratch/v3_stage1"
    save_interval_steps: int = 2_000_000
    log_interval: int = 1
    resume: Optional[str] = None
    device: str = "auto"


@torch.no_grad()
def update_ema(ema_model: nn.Module, source_model: nn.Module, decay: float) -> None:
    """Exponential moving average update: ema = decay * ema + (1 - decay) * source."""
    one_minus = 1.0 - float(decay)
    ema_params = list(ema_model.parameters())
    src_params = [p.detach() for p in source_model.parameters()]
    if ema_params:
        if hasattr(torch, "_foreach_lerp_") and len(ema_params) == len(src_params):
            torch._foreach_lerp_(ema_params, src_params, one_minus)
        else:
            for p_ema, p_src in zip(ema_params, src_params):
                p_ema.mul_(decay).add_(p_src, alpha=one_minus)
    for b_ema, b_src in zip(ema_model.buffers(), source_model.buffers()):
        b_ema.copy_(b_src)


def compute_wsd_lr(
    base_lr: float,
    step: int,
    schedule_steps: int,
    warmup_frac: float = 0.03,
    decay_frac: float = 0.15,
    min_lr_frac: float = 0.05,
) -> float:
    """Warmup-Stable-Decay (WSD) LR schedule: linear warmup -> flat plateau -> cosine decay."""
    total = float(max(1, schedule_steps))
    progress = min(1.0, max(0.0, float(step) / total))
    w_frac = min(1.0, max(0.0, float(warmup_frac)))
    d_frac = min(1.0 - w_frac, max(0.0, float(decay_frac)))
    floor_frac = min(1.0, max(0.0, float(min_lr_frac)))

    if w_frac > 0.0 and progress < w_frac:
        factor = floor_frac + (1.0 - floor_frac) * (progress / w_frac)
    elif d_frac > 0.0 and progress > (1.0 - d_frac):
        decay_prog = min(1.0, max(0.0, (progress - (1.0 - d_frac)) / d_frac))
        factor = floor_frac + 0.5 * (1.0 - floor_frac) * (1.0 + math.cos(math.pi * decay_prog))
    else:
        factor = 1.0
    return max(1e-6, float(base_lr) * factor)


def hl_gauss_targets(
    values: torch.Tensor,
    num_bins: int = AUX_MARGIN_BINS,
    vmin: float = -20.0,
    vmax: float = 20.0,
    sigma: float = 1.5,
) -> torch.Tensor:
    """
    Convert scalar targets in [vmin, vmax] to normalized HL-Gauss histogram probabilities.
    Bin centers lie at linspace(vmin, vmax, num_bins); bin edges extend half a bin width beyond endpoints.
    """
    bin_width = (vmax - vmin) / float(num_bins - 1)
    edges = torch.linspace(
        vmin - 0.5 * bin_width,
        vmax + 0.5 * bin_width,
        num_bins + 1,
        dtype=torch.float32,
        device=values.device,
    )
    clamped = values.float().clamp(vmin, vmax).unsqueeze(-1)
    denom = float(sigma) * math.sqrt(2.0)
    cdf = 0.5 * (1.0 + torch.erf((edges - clamped) / denom))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return probs


def compute_hl_gauss_ce_loss(
    logits: torch.Tensor,
    target_values: torch.Tensor,
    mask: torch.Tensor,
    num_bins: int = AUX_MARGIN_BINS,
    vmin: float = -20.0,
    vmax: float = 20.0,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Sync-free masked 21-bin HL-Gauss cross-entropy loss."""
    probs = hl_gauss_targets(target_values, num_bins=num_bins, vmin=vmin, vmax=vmax, sigma=sigma)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    ce = -(probs * log_probs).sum(dim=-1)
    m = mask.to(ce.dtype)
    denom = m.sum()
    return torch.where(denom > 0.0, (ce * m).sum() / denom.clamp(min=1e-8), torch.zeros_like(denom))


def compute_after_flip_moments_loss(
    pred_moments: torch.Tensor,
    target_moments: torch.Tensor,
    seat_mask: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Rao-Blackwellized 32-Flip analytical moments loss on afterstates:
      - ch 0: MSE(mean_fame / 30)
      - ch 1: MSE(std_fame / 15)
      - ch 2: BCEWithLogits(p_ge_30)
      - ch 3: MSE(cond_mean_ge_30 / 30) masked where target p_ge_30 > 0
    """
    pred = pred_moments.float()
    tgt = target_moments.float()
    sm = (seat_mask.bool() & valid_mask.bool().unsqueeze(-1)).to(pred.dtype)
    denom = sm.sum()

    loss_mean = ((pred[..., 0] - tgt[..., 0]) ** 2 * sm).sum()
    loss_std = ((pred[..., 1] - tgt[..., 1]) ** 2 * sm).sum()
    loss_p30 = (F.binary_cross_entropy_with_logits(pred[..., 2], tgt[..., 2], reduction="none") * sm).sum()

    cond_mask = sm * (tgt[..., 2] > 0.0).to(pred.dtype)
    cond_denom = cond_mask.sum()
    loss_cond = ((pred[..., 3] - tgt[..., 3]) ** 2 * cond_mask).sum()

    base = torch.where(
        denom > 0.0,
        (loss_mean + loss_std + loss_p30) / denom.clamp(min=1e-8),
        torch.zeros_like(denom),
    )
    cond = torch.where(
        cond_denom > 0.0,
        loss_cond / cond_denom.clamp(min=1e-8),
        torch.zeros_like(cond_denom),
    )
    return base + cond


def compute_kl_to_ema_loss(
    logits: torch.Tensor,
    ema_logits: torch.Tensor,
    action_mask: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Exact masked forward KL(pi_theta || pi_ema) over legal actions.
    Penalizes sharp policy drift away from the slow EMA policy.
    """
    am = action_mask.bool()
    l_cur = logits.float().masked_fill(~am, float("-inf"))
    l_ema = ema_logits.detach().float().masked_fill(~am, float("-inf"))

    log_p = F.log_softmax(l_cur, dim=-1)
    log_q = F.log_softmax(l_ema, dim=-1)
    p = torch.where(am, torch.exp(log_p), torch.zeros_like(log_p))
    diff = torch.where(am, log_p - log_q, torch.zeros_like(log_p))
    kl_per_step = (p * diff).sum(dim=-1).clamp(min=0.0)

    m = valid_mask.to(kl_per_step.dtype)
    denom = m.sum()
    return torch.where(denom > 0.0, (kl_per_step * m).sum() / denom.clamp(min=1e-8), torch.zeros_like(denom))


def load_kl_anchor_model(path: Union[str, Path], device: torch.device) -> AnchorModel:
    """Load a frozen FTN3 or FTN2 binary anchor model onto device for KL-anchored PPO polish."""
    anchor = load_f16_file(path).to(device).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    return anchor


def compute_kl_anchor_loss(
    logits: torch.Tensor,
    anchor_logits: torch.Tensor,
    action_mask: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact masked forward KL(pi_theta || pi_anchor) over legal actions."""
    return compute_kl_to_ema_loss(logits, anchor_logits, action_mask, valid_mask)


def compute_entropy_floor_hinge_loss(
    entropy: torch.Tensor,
    action_mask: torch.Tensor,
    step_round: torch.Tensor,
    valid_mask: torch.Tensor,
    early_floor: float = 0.12,
    late_floor: float = 0.06,
    early_max_round: int = 4,
) -> torch.Tensor:
    """
    Phase-dependent normalized entropy floor hinge:
      H_norm = H / log(n_legal) for states with n_legal >= 2.
      Penalty = ReLU(floor(round) - H_norm), with floor = 0.12 (R1-4) or 0.06 (R5+).
    """
    n_legal = action_mask.bool().sum(dim=-1)
    has_choice = n_legal >= 2
    max_ent = torch.log(n_legal.clamp(min=2).to(torch.float32))
    h_norm = entropy.float() / max_ent

    floors = torch.where(
        step_round <= early_max_round,
        torch.full_like(h_norm, float(early_floor)),
        torch.full_like(h_norm, float(late_floor)),
    )
    hinge = F.relu(floors - h_norm)

    m = (valid_mask.bool() & has_choice).to(hinge.dtype)
    denom = m.sum()
    return torch.where(denom > 0.0, (hinge * m).sum() / denom.clamp(min=1e-8), torch.zeros_like(denom))


@torch.no_grad()
def sample_perturbed_action(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    top_k: int = 5,
    tau: float = 1.5,
) -> torch.Tensor:
    """
    Sample a Single-Point Exploring Starts perturbed legal action:
    softmax(top_k_legal_logits / tau) over top-5 legal actions.
    """
    masked = logits.float().masked_fill(~action_mask.bool(), float("-inf"))
    k = min(int(top_k), masked.shape[-1])
    top_vals, top_idx = torch.topk(masked, k=k, dim=-1)
    is_finite = torch.isfinite(top_vals)
    scaled = torch.where(is_finite, top_vals / float(tau), torch.full_like(top_vals, float("-inf")))
    dist = torch.distributions.Categorical(logits=scaled)
    chosen_local = dist.sample()
    return top_idx.gather(-1, chosen_local.unsqueeze(-1)).squeeze(-1)


def compute_v3_gae_and_round_td_targets(
    v_dec_rel: np.ndarray,
    next_v_dec_rel: np.ndarray,
    v_ema_rel: np.ndarray,
    next_v_ema_rel: np.ndarray,
    active_seat: np.ndarray,
    next_active_seat: np.ndarray,
    num_players: np.ndarray,
    next_num_players: np.ndarray,
    done: np.ndarray,
    p_vec_abs: np.ndarray,
    same_turn_next: np.ndarray,
    hidden_reveal_occurred: np.ndarray,
    flip_occurred: np.ndarray,
    es_masked: np.ndarray,
    gamma: float = 1.0,
    lambda_gae: float = 0.93,
    lambda_round: float = 0.85,
    td_mix: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Stage 1 v3 credit assignment:
      1. Turn-aware GAE advantages (using current V_dec), strictly breaking propagation
         and zeroing advantages on Exploring Starts masked steps (es_masked == True, i.e., t <= t*).
      2. Mixed value targets V_target = td_mix * V_TD(lambda_round=0.85, EMA) + (1 - td_mix) * z_MC.
         Returns both relative-frame targets (for V_dec) and canonical absolute-frame targets (for V_after).
    """
    t_len, n_envs = done.shape
    v_abs = rotate_rel_to_abs(v_dec_rel, active_seat, num_players)
    next_v_abs = rotate_rel_to_abs(next_v_dec_rel, next_active_seat, next_num_players)

    v_ema_abs = rotate_rel_to_abs(v_ema_rel, active_seat, num_players)
    next_v_ema_abs = rotate_rel_to_abs(next_v_ema_rel, next_active_seat, next_num_players)

    adv_abs = np.zeros((t_len, n_envs, MAX_PLAYERS), dtype=np.float32)
    v_targets_abs = np.zeros((t_len, n_envs, MAX_PLAYERS), dtype=np.float32)

    last_gae = np.zeros((n_envs, MAX_PLAYERS), dtype=np.float32)
    last_g_td = next_v_ema_abs.copy()
    last_g_mc = next_v_ema_abs.copy()

    intra_turn_det = same_turn_next & (~hidden_reveal_occurred)

    for t in reversed(range(t_len)):
        not_done = (~done[t]).astype(np.float32)[:, None]
        v_next = next_v_abs if t == t_len - 1 else v_abs[t + 1]
        target_next_v = np.where(done[t][:, None], p_vec_abs[t], v_next)

        delta = gamma * target_next_v - v_abs[t]
        lam_gae_t = np.where(intra_turn_det[t], 1.0, lambda_gae).astype(np.float32)[:, None]
        gae_t = delta + gamma * lam_gae_t * not_done * last_gae

        # CRITICAL INVARIANT: break GAE propagation and zero advantages for all t <= t* in ES episodes
        es_m = es_masked[t][:, None]
        last_gae = np.where(es_m, 0.0, gae_t)
        adv_abs[t] = last_gae

        # Round-boundary TD(lambda_round) with EMA target + MC terminal target
        v_ema_next = next_v_ema_abs if t == t_len - 1 else v_ema_abs[t + 1]
        g_td_non_term = np.where(
            flip_occurred[t][:, None],
            (1.0 - lambda_round) * v_ema_next + lambda_round * last_g_td,
            last_g_td,
        )
        last_g_td = np.where(done[t][:, None], p_vec_abs[t], g_td_non_term)
        last_g_mc = np.where(done[t][:, None], p_vec_abs[t], last_g_mc)
        v_targets_abs[t] = td_mix * last_g_td + (1.0 - td_mix) * last_g_mc

    env_idx = np.arange(n_envs)[None, :]
    t_idx = np.arange(t_len)[:, None]
    advantages = adv_abs[t_idx, env_idx, active_seat] * num_players.astype(np.float32)
    advantages = np.where(es_masked, 0.0, advantages)
    v_targets_rel = rotate_abs_to_rel(v_targets_abs, active_seat, num_players)
    return (
        advantages.astype(np.float32),
        v_targets_rel.astype(np.float32),
        v_targets_abs.astype(np.float32),
    )


def backfill_v3_episode_aux(
    done: np.ndarray,
    step_round: np.ndarray,
    term_round: np.ndarray,
    final_fame_margin_abs: np.ndarray,
    active_seat: np.ndarray,
    num_players: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Backfill episode-level auxiliary targets from terminal steps:
      - rem_rounds_target [T, E], rem_valid [T, E]
      - margin_rel_target [T, E, 8], margin_valid [T, E]
    """
    t_len, n_envs = done.shape
    rem_rounds_target = np.zeros((t_len, n_envs), dtype=np.float32)
    margin_abs_target = np.zeros((t_len, n_envs, MAX_PLAYERS), dtype=np.float32)
    ep_valid = np.zeros((t_len, n_envs), dtype=bool)

    cur_term_round = np.zeros(n_envs, dtype=np.int32)
    cur_margin = np.zeros((n_envs, MAX_PLAYERS), dtype=np.float32)
    has_term = np.zeros(n_envs, dtype=bool)

    for t in reversed(range(t_len)):
        if t < t_len - 1:
            has_term = np.where(done[t], False, has_term)

        d_mask = done[t]
        if np.any(d_mask):
            cur_term_round[d_mask] = term_round[t, d_mask]
            cur_margin[d_mask] = final_fame_margin_abs[t, d_mask]
            has_term[d_mask] = True

        rem_rounds_target[t] = np.maximum(0, cur_term_round - step_round[t]).astype(np.float32)
        margin_abs_target[t] = cur_margin
        ep_valid[t] = has_term

    margin_rel_target = rotate_abs_to_rel(margin_abs_target, active_seat, num_players)
    return rem_rounds_target, ep_valid, margin_rel_target, ep_valid.copy()


class SnapshotPoolV3:
    """PFSP-compatible snapshot pool supporting both PolicyValueNetV3 and frozen v2/v3 anchors."""

    def __init__(
        self,
        max_size: int = 16,
        power: float = 2.0,
        device: torch.device = torch.device("cpu"),
        evict_oldest: bool = True,
    ) -> None:
        self.max_size = int(max_size)
        self.power = float(power)
        self.device = device
        self.evict_oldest = bool(evict_oldest)
        self.entries: List[Dict[str, Any]] = []
        self._models: List[AnchorModel] = []
        self._next_id: int = 0
        self._id_to_pos: Dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def _rebuild_id_map(self) -> None:
        self._id_to_pos = {int(e["id"]): i for i, e in enumerate(self.entries)}

    def _instantiate_model(self, arch: str, state_dict: Dict[str, torch.Tensor]) -> AnchorModel:
        snap: AnchorModel = PolicyValueNetV3() if arch == "v3" else PolicyValueNet()
        snap = snap.to(self.device)
        snap.load_state_dict(state_dict)
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        return snap

    def add_snapshot(
        self,
        model: AnchorModel,
        step: int,
        arch: Optional[str] = None,
        label: Optional[str] = None,
    ) -> int:
        if len(self.entries) >= self.max_size and not self.evict_oldest:
            return -1

        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        resolved_arch = arch or ("v3" if isinstance(model, PolicyValueNetV3) else "v2")
        snap = self._instantiate_model(resolved_arch, sd)

        snap_id = self._next_id
        self._next_id += 1
        entry = {
            "id": snap_id,
            "step": int(step),
            "arch": resolved_arch,
            "label": label or f"{resolved_arch}@{step}",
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
        if self.power <= 0.0:
            return np.full(len(self.entries), 1.0 / len(self.entries), dtype=np.float64)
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

    def record_outcome_by_id(self, snap_id: int, hero_win_prob: float, num_players: int = 2) -> None:
        pos = self._id_to_pos.get(int(snap_id))
        if pos is not None:
            self._record_at_pos(pos, hero_win_prob, num_players=num_players)

    def get_model_by_id(self, snap_id: int) -> Optional[AnchorModel]:
        pos = self._id_to_pos.get(int(snap_id))
        if pos is None:
            return None
        return self._models[pos]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "max_size": self.max_size,
            "power": self.power,
            "evict_oldest": self.evict_oldest,
            "next_id": self._next_id,
            "entries": self.entries,
        }

    def load_state_dict(self, data: Dict[str, Any]) -> None:
        self.max_size = int(data.get("max_size", self.max_size))
        self.power = float(data.get("power", self.power))
        self.evict_oldest = bool(data.get("evict_oldest", self.evict_oldest))
        self.entries = []
        self._models = []
        max_seen_id = -1
        for i, e in enumerate(data.get("entries", [])):
            sd = e["state_dict"]
            arch = str(e.get("arch", detect_state_dict_arch(sd)))
            snap = self._instantiate_model(arch, sd)
            snap_id = int(e.get("id", i))
            max_seen_id = max(max_seen_id, snap_id)
            win_rate = float(e["win_rate"])
            self.entries.append(
                {
                    "id": snap_id,
                    "step": int(e["step"]),
                    "arch": arch,
                    "label": str(e.get("label", f"{arch}@{e['step']}")),
                    "win_rate": win_rate,
                    "raw_win_rate": float(e.get("raw_win_rate", win_rate)),
                    "par_win_rate": float(e.get("par_win_rate", 0.5)),
                    "games": int(e["games"]),
                    "state_dict": sd,
                }
            )
            self._models.append(snap)
        self._next_id = int(data.get("next_id", max_seen_id + 1))
        self._rebuild_id_map()


class ThreeTierPool:
    """
    3-Tier 48-Slot Opponent Pool:
      - Tier 0 (50%): Mirror self-play
      - Tier 1 (30%): Recent PFSP ring buffer (last 16 snapshots)
      - Tier 2 (20%): Permanent log-spaced anchors (up to 32 snapshots + optional external v2/v3 anchors)
    Preserves bounded <= pfsp_active_k distinct in-flight opponent models via PFSPActiveSlotManager.
    """

    TIER_MIRROR = 0
    TIER_RECENT = 1
    TIER_ANCHOR = 2

    def __init__(
        self,
        mirror_prob: float = 0.50,
        recent_prob: float = 0.30,
        anchor_prob: float = 0.20,
        recent_max_size: int = 16,
        anchor_max_size: int = 32,
        pfsp_power: float = 2.0,
        pfsp_active_k: int = 4,
        total_steps: int = 150_000_000,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        prob_sum = mirror_prob + recent_prob + anchor_prob
        if prob_sum <= 0.0:
            raise ValueError("Pool probabilities must sum to > 0")
        self.mirror_prob = float(mirror_prob) / prob_sum
        self.recent_prob = float(recent_prob) / prob_sum
        self.anchor_prob = float(anchor_prob) / prob_sum
        self.pfsp_active_k = int(pfsp_active_k)
        self.device = device

        self.recent_pool = SnapshotPoolV3(
            max_size=recent_max_size, power=pfsp_power, device=device, evict_oldest=True
        )
        self.anchor_pool = SnapshotPoolV3(
            max_size=anchor_max_size, power=pfsp_power, device=device, evict_oldest=False
        )

        # Split active_k across recent and anchor tiers so total distinct in-flight models <= pfsp_active_k
        if self.pfsp_active_k <= 0:
            recent_k, anchor_k = 0, 0
        elif self.pfsp_active_k == 1:
            recent_k, anchor_k = 1, 1
        elif self.pfsp_active_k >= 4:
            anchor_k = max(2, self.pfsp_active_k // 3)
            recent_k = max(2, self.pfsp_active_k - anchor_k)
        else:
            anchor_k = max(1, self.pfsp_active_k // 3)
            recent_k = max(1, self.pfsp_active_k - anchor_k)
        self.recent_slot_mgr = PFSPActiveSlotManager(recent_k)
        self.anchor_slot_mgr = PFSPActiveSlotManager(anchor_k)

        # Log-spaced permanent anchor milestones across training horizon
        self.anchor_milestones = self._build_log_milestones(total_steps, anchor_max_size)
        self._next_milestone_idx = 0

    @staticmethod
    def _build_log_milestones(total_steps: int, max_anchors: int) -> List[int]:
        if max_anchors <= 0 or total_steps <= 0:
            return []
        start = max(100_000, total_steps // 300)
        end = max(start + 1, int(total_steps * 0.95))
        raw = np.geomspace(start, end, num=max_anchors)
        milestones = sorted({int(round(x)) for x in raw})
        return milestones

    def load_external_anchor(self, path: Union[str, Path]) -> int:
        p = Path(path)
        if p.suffix.lower() == ".bin":
            model = load_f16_file(p)
            arch = "v3" if isinstance(model, PolicyValueNetV3) else "v2"
            return self.anchor_pool.add_snapshot(model, step=0, arch=arch, label=p.name)
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        arch = detect_state_dict_arch(sd)
        model = PolicyValueNetV3() if arch == "v3" else PolicyValueNet()
        model.load_state_dict(sd)
        step = int(ckpt.get("global_step", 0)) if isinstance(ckpt, dict) else 0
        return self.anchor_pool.add_snapshot(model, step=step, arch=arch, label=p.name)

    def add_recent_snapshot(self, model: PolicyValueNetV3, step: int) -> int:
        return self.recent_pool.add_snapshot(model, step=step, arch="v3")

    def maybe_promote_anchor(self, model: PolicyValueNetV3, step: int) -> Optional[int]:
        if len(self.anchor_pool) >= self.anchor_pool.max_size:
            return None
        promoted: Optional[int] = None
        while (
            self._next_milestone_idx < len(self.anchor_milestones)
            and step >= self.anchor_milestones[self._next_milestone_idx]
        ):
            self._next_milestone_idx += 1
            if len(self.anchor_pool) < self.anchor_pool.max_size:
                promoted = self.anchor_pool.add_snapshot(model, step=step, arch="v3", label=f"anchor@{step}")
        return promoted

    def sync_slots(self, rng: np.random.Generator, rotate: bool = True) -> None:
        if len(self.recent_pool) > 0:
            self.recent_slot_mgr.sync_with_pool(self.recent_pool, rng, rotate=rotate)
        if len(self.anchor_pool) > 0:
            self.anchor_slot_mgr.sync_with_pool(self.anchor_pool, rng, rotate=rotate)

    def acquire_episode(
        self,
        rng: np.random.Generator,
        n_players: int,
    ) -> Tuple[int, int, int]:
        """
        Assign an episode to a tier.
        Returns (tier, hero_seat, opp_id) where tier in {TIER_MIRROR, TIER_RECENT, TIER_ANCHOR}.
        """
        u = float(rng.random())
        if u < self.mirror_prob or (len(self.recent_pool) == 0 and len(self.anchor_pool) == 0):
            return self.TIER_MIRROR, 0, -1

        prefer_recent = u < (self.mirror_prob + self.recent_prob)
        order = (
            (self.TIER_RECENT, self.TIER_ANCHOR)
            if prefer_recent
            else (self.TIER_ANCHOR, self.TIER_RECENT)
        )
        for tier in order:
            if tier == self.TIER_RECENT and len(self.recent_pool) > 0:
                opp_id = self.recent_slot_mgr.acquire(rng, self.recent_pool)
                if opp_id is not None:
                    return self.TIER_RECENT, int(rng.integers(0, n_players)), opp_id
            elif tier == self.TIER_ANCHOR and len(self.anchor_pool) > 0:
                opp_id = self.anchor_slot_mgr.acquire(rng, self.anchor_pool)
                if opp_id is not None:
                    return self.TIER_ANCHOR, int(rng.integers(0, n_players)), opp_id
        return self.TIER_MIRROR, 0, -1

    def release_episode(
        self,
        tier: int,
        opp_id: int,
        hero_win_prob: float,
        num_players: int,
        rng: np.random.Generator,
    ) -> None:
        if tier == self.TIER_RECENT and opp_id >= 0:
            self.recent_pool.record_outcome_by_id(opp_id, hero_win_prob, num_players=num_players)
            self.recent_slot_mgr.release(opp_id, self.recent_pool, rng)
        elif tier == self.TIER_ANCHOR and opp_id >= 0:
            self.anchor_pool.record_outcome_by_id(opp_id, hero_win_prob, num_players=num_players)
            self.anchor_slot_mgr.release(opp_id, self.anchor_pool, rng)

    def get_model(self, tier: int, opp_id: int) -> Optional[AnchorModel]:
        if tier == self.TIER_RECENT:
            return self.recent_pool.get_model_by_id(opp_id)
        if tier == self.TIER_ANCHOR:
            return self.anchor_pool.get_model_by_id(opp_id)
        return None

    def active_slot_count(self) -> int:
        return len(self.recent_slot_mgr.active_slots) + len(self.anchor_slot_mgr.active_slots)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "recent_pool": self.recent_pool.state_dict(),
            "anchor_pool": self.anchor_pool.state_dict(),
            "next_milestone_idx": self._next_milestone_idx,
            "anchor_milestones": self.anchor_milestones,
        }

    def load_state_dict(self, data: Dict[str, Any]) -> None:
        if "recent_pool" in data:
            self.recent_pool.load_state_dict(data["recent_pool"])
        if "anchor_pool" in data:
            self.anchor_pool.load_state_dict(data["anchor_pool"])
        self._next_milestone_idx = int(data.get("next_milestone_idx", self._next_milestone_idx))
        if "anchor_milestones" in data:
            self.anchor_milestones = [int(x) for x in data["anchor_milestones"]]


def save_v3_checkpoint(
    path: Path,
    model: PolicyValueNetV3,
    ema_target_net: PolicyValueNetV3,
    ema_policy_net: PolicyValueNetV3,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    pool: ThreeTierPool,
    cfg: PPOv3Config,
    update: int,
    global_step: int,
    np_rng: np.random.Generator,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "v3",
        "model_state_dict": model.state_dict(),
        "ema_target_state_dict": ema_target_net.state_dict(),
        "ema_policy_state_dict": ema_policy_net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "pool_state": pool.state_dict(),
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


def load_v3_checkpoint(
    path: Path,
    model: PolicyValueNetV3,
    ema_target_net: PolicyValueNetV3,
    ema_policy_net: PolicyValueNetV3,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    pool: ThreeTierPool,
    np_rng: np.random.Generator,
    device: torch.device,
) -> Tuple[int, int]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if "ema_target_state_dict" in ckpt:
        ema_target_net.load_state_dict(ckpt["ema_target_state_dict"])
    else:
        ema_target_net.load_state_dict(ckpt["model_state_dict"])
    if "ema_policy_state_dict" in ckpt:
        ema_policy_net.load_state_dict(ckpt["ema_policy_state_dict"])
    else:
        ema_policy_net.load_state_dict(ckpt["model_state_dict"])
    if ckpt.get("stage") != "reanalyze_stage2" and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if ckpt.get("stage") != "reanalyze_stage2" and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if "pool_state" in ckpt:
        pool.load_state_dict(ckpt["pool_state"])
    if "py_rng_state" in ckpt:
        random.setstate(ckpt["py_rng_state"])
    if "np_rng_state" in ckpt:
        np_rng.bit_generator.state = ckpt["np_rng_state"]
    if "torch_rng_state" in ckpt:
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
    if torch.cuda.is_available() and ckpt.get("torch_cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["torch_cuda_rng_state"]])
    return int(ckpt.get("update", 0)), int(ckpt.get("global_step", 0))


def train(cfg: PPOv3Config) -> Dict[str, Any]:
    import fliptoons_py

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

    model = PolicyValueNetV3().to(device)
    ema_target_net = copy.deepcopy(model).to(device).eval()
    ema_policy_net = copy.deepcopy(model).to(device).eval()
    for net in (ema_target_net, ema_policy_net):
        for p in net.parameters():
            p.requires_grad_(False)

    kl_anchor_net: Optional[AnchorModel] = None
    if cfg.kl_anchor_bin:
        kl_anchor_net = load_kl_anchor_model(cfg.kl_anchor_bin, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, eps=1e-5, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    pool = ThreeTierPool(
        mirror_prob=cfg.mirror_prob,
        recent_prob=cfg.recent_prob,
        anchor_prob=cfg.anchor_prob,
        recent_max_size=cfg.recent_max_size,
        anchor_max_size=cfg.anchor_max_size,
        pfsp_power=cfg.pfsp_power,
        pfsp_active_k=cfg.pfsp_active_k,
        total_steps=cfg.total_steps,
        device=device,
    )
    for anchor_path in cfg.anchor_bins:
        pool.load_external_anchor(anchor_path)

    start_update = 0
    global_step = 0
    resume_path: Optional[Path] = None
    if cfg.resume == "auto":
        cand = out_dir / "latest.pt"
        if cand.exists():
            resume_path = cand
    elif cfg.resume:
        resume_path = Path(cfg.resume)

    if resume_path is not None and resume_path.exists():
        start_update, global_step = load_v3_checkpoint(
            resume_path, model, ema_target_net, ema_policy_net, optimizer, scaler, pool, np_rng, device
        )
        print(f"Resumed v3 from {resume_path} at update={start_update}, global_step={global_step}")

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

    E = cfg.num_envs
    T = cfg.num_steps

    env_tier = np.zeros(E, dtype=np.int32)
    env_hero_seat = np.zeros(E, dtype=np.int32)
    env_opp_id = np.full(E, -1, dtype=np.int32)

    # Single-Point Exploring Starts per-env episode state
    env_es_active = np.zeros(E, dtype=bool)
    env_es_target_step = np.full(E, -1, dtype=np.int32)
    env_ep_step = np.zeros(E, dtype=np.int32)

    pool.sync_slots(np_rng, rotate=False)
    curr_round = out["round_number"].copy()

    def assign_env_episode(i: int, n_players_i: int) -> None:
        tier, h_seat, opp_id = pool.acquire_episode(np_rng, n_players_i)
        env_tier[i] = tier
        env_hero_seat[i] = h_seat
        env_opp_id[i] = opp_id
        env_ep_step[i] = 0
        if tier == ThreeTierPool.TIER_MIRROR and np_rng.random() < cfg.exploring_start_prob:
            env_es_active[i] = True
            env_es_target_step[i] = int(np_rng.integers(0, cfg.es_max_step + 1))
        else:
            env_es_active[i] = False
            env_es_target_step[i] = -1

    for i in range(E):
        assign_env_episode(i, int(out["num_players"][i]))

    # Pre-allocated rollout buffers
    b_obs_seat = np.zeros((T, E, MAX_PLAYERS, F_SEAT), dtype=np.float32)
    b_obs_global = np.zeros((T, E, F_GLOBAL), dtype=np.float32)
    b_seat_mask = np.zeros((T, E, MAX_PLAYERS), dtype=bool)
    b_action_mask = np.zeros((T, E, NUM_ACTIONS), dtype=bool)
    b_subphase = np.zeros((T, E), dtype=np.int32)
    b_active_seat = np.zeros((T, E), dtype=np.int32)
    b_num_players = np.zeros((T, E), dtype=np.int32)
    b_actions = np.zeros((T, E), dtype=np.int64)
    b_log_probs = np.zeros((T, E), dtype=np.float32)
    b_v_dec = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    b_v_ema = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    b_done = np.zeros((T, E), dtype=bool)
    b_p_vec = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    b_same_turn = np.zeros((T, E), dtype=bool)
    b_hidden_reveal = np.zeros((T, E), dtype=bool)
    b_flip_occ = np.zeros((T, E), dtype=bool)
    b_step_round = np.zeros((T, E), dtype=np.int32)
    b_term_round = np.zeros((T, E), dtype=np.int32)
    b_is_mirror = np.zeros((T, E), dtype=bool)
    b_is_hero_step = np.zeros((T, E), dtype=bool)
    b_es_masked = np.zeros((T, E), dtype=bool)

    # Stage 1 v3 additive afterstate & margin buffers
    b_after_valid = np.zeros((T, E), dtype=bool)
    b_after_obs_seat = np.zeros((T, E, MAX_PLAYERS, F_SEAT), dtype=np.float32)
    b_after_obs_global = np.zeros((T, E, F_GLOBAL), dtype=np.float32)
    b_after_seat_mask = np.zeros((T, E, MAX_PLAYERS), dtype=bool)
    b_after_flip_moments = np.zeros((T, E, MAX_PLAYERS, 4), dtype=np.float32)
    b_final_margin = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)

    last_pfsp_save_step = global_step
    last_ckpt_save_step = global_step
    start_time = time.perf_counter()
    total_episodes = 0
    history: List[Dict[str, Any]] = []

    for update in range(start_update + 1, num_updates + 1):
        cur_lr = compute_wsd_lr(
            base_lr=cfg.lr,
            step=global_step,
            schedule_steps=schedule_steps,
            warmup_frac=cfg.warmup_frac,
            decay_frac=cfg.decay_frac,
            min_lr_frac=cfg.min_lr_frac,
        )
        optimizer.param_groups[0]["lr"] = cur_lr
        pool.sync_slots(np_rng, rotate=True)

        model.eval()
        ema_target_net.eval()
        ema_policy_net.eval()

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

            is_mirror = env_tier == ThreeTierPool.TIER_MIRROR
            b_is_mirror[t] = is_mirror
            is_hero = is_mirror | (out["active_seat"] == env_hero_seat)
            b_is_hero_step[t] = is_hero

            # Exploring Starts mask: True for all t <= t* in perturbed mirror episodes
            es_is_le = env_es_active & (env_ep_step <= env_es_target_step)
            es_is_perturb = env_es_active & (env_ep_step == env_es_target_step)
            b_es_masked[t] = es_is_le

            with torch.no_grad():
                t_seat = torch.from_numpy(b_obs_seat[t]).to(device, non_blocking=True)
                t_glob = torch.from_numpy(b_obs_global[t]).to(device, non_blocking=True)
                t_sm = torch.from_numpy(b_seat_mask[t]).to(device, non_blocking=True)
                t_sp = torch.from_numpy(b_subphase[t]).to(device, non_blocking=True)
                t_am = torch.from_numpy(b_action_mask[t]).to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    res = model.get_action_and_value(t_seat, t_glob, t_sm, t_sp, t_am)
                    ema_res = ema_target_net(t_seat, t_glob, t_sm, t_sp)

                actions_t = res["action"]

                # Apply Single-Point Exploring Starts perturbation on t == t*
                if np.any(es_is_perturb):
                    p_idx = torch.as_tensor(np.nonzero(es_is_perturb)[0], dtype=torch.long, device=device)
                    actions_t[p_idx] = sample_perturbed_action(
                        res["logits"][p_idx],
                        t_am[p_idx],
                        top_k=cfg.es_top_k,
                        tau=cfg.es_tau,
                    )

                # Override actions on opponent-controlled steps in recent/anchor pool games
                opp_mask = ~is_hero
                if np.any(opp_mask):
                    opp_indices = np.nonzero(opp_mask)[0]
                    by_key: Dict[Tuple[int, int], List[int]] = {}
                    for idx_e in opp_indices:
                        key = (int(env_tier[idx_e]), int(env_opp_id[idx_e]))
                        by_key.setdefault(key, []).append(int(idx_e))
                    for (tier_k, opp_id_k), idxs in by_key.items():
                        opp_model = pool.get_model(tier_k, opp_id_k)
                        if opp_model is None:
                            continue
                        idx_t = torch.as_tensor(idxs, dtype=torch.long, device=device)
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                            o_out = opp_model(t_seat[idx_t], t_glob[idx_t], t_sm[idx_t], t_sp[idx_t])
                        actions_t[idx_t] = opp_model.masked_categorical(
                            o_out["logits"], t_am[idx_t]
                        ).sample()

                actions_np = actions_t.cpu().numpy()
                log_probs_np = res["log_prob"].float().cpu().numpy()
                v_dec_np = res["v_dec"].float().cpu().numpy()
                v_ema_np = ema_res["v_dec"].float().cpu().numpy()

            b_actions[t] = actions_np
            b_log_probs[t] = log_probs_np
            b_v_dec[t] = v_dec_np
            b_v_ema[t] = v_ema_np

            out = env.step(actions_np)
            global_step += E
            env_ep_step += 1

            done_t = out["done"].copy()
            b_done[t] = done_t
            b_p_vec[t] = out["p_vec"]
            b_same_turn[t] = out["same_turn_next"]
            b_hidden_reveal[t] = out["hidden_reveal_occurred"]
            b_flip_occ[t] = out["flip_occurred"]
            b_term_round[t] = out["round_number"]

            # Stage 1 additive keys
            b_after_valid[t] = out["after_valid"]
            b_after_obs_seat[t] = out["after_obs_seat"]
            b_after_obs_global[t] = out["after_obs_global"]
            b_after_seat_mask[t] = out["after_seat_mask"]
            b_after_flip_moments[t] = out["after_flip_moments"]
            b_final_margin[t] = out["final_fame_margin"]

            curr_round = np.rint(out["obs_global"][:, GLOBAL_ROUND_IDX] * 10.0).astype(np.int32)

            if np.any(done_t):
                done_envs = np.nonzero(done_t)[0]
                total_episodes += len(done_envs)
                for idx_e in done_envs:
                    if env_tier[idx_e] != ThreeTierPool.TIER_MIRROR:
                        pool.release_episode(
                            tier=int(env_tier[idx_e]),
                            opp_id=int(env_opp_id[idx_e]),
                            hero_win_prob=float(out["p_vec"][idx_e, env_hero_seat[idx_e]]),
                            num_players=int(b_num_players[t, idx_e]),
                            rng=np_rng,
                        )
                    assign_env_episode(int(idx_e), int(out["num_players"][idx_e]))

        # Bootstrap at T
        with torch.no_grad():
            t_seat_n = torch.from_numpy(out["obs_seat"]).to(device)
            t_glob_n = torch.from_numpy(out["obs_global"]).to(device)
            t_sm_n = torch.from_numpy(out["seat_mask"]).to(device)
            t_sp_n = torch.from_numpy(out["subphase"]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                next_v_dec = model(t_seat_n, t_glob_n, t_sm_n, t_sp_n)["v_dec"].float().cpu().numpy()
                next_v_ema = ema_target_net(t_seat_n, t_glob_n, t_sm_n, t_sp_n)["v_dec"].float().cpu().numpy()

        # 2. Credit assignment & targets
        v_weights = compute_horse_substep_weights(b_subphase, b_same_turn, b_done)
        adv_raw, v_targets_rel, v_targets_abs = compute_v3_gae_and_round_td_targets(
            v_dec_rel=b_v_dec,
            next_v_dec_rel=next_v_dec,
            v_ema_rel=b_v_ema,
            next_v_ema_rel=next_v_ema,
            active_seat=b_active_seat,
            next_active_seat=out["active_seat"].copy(),
            num_players=b_num_players,
            next_num_players=out["num_players"].copy(),
            done=b_done,
            p_vec_abs=b_p_vec,
            same_turn_next=b_same_turn,
            hidden_reveal_occurred=b_hidden_reveal,
            flip_occurred=b_flip_occ,
            es_masked=b_es_masked,
            gamma=cfg.gamma,
            lambda_gae=cfg.lambda_gae,
            lambda_round=cfg.lambda_round,
            td_mix=cfg.td_mix,
        )

        # Mask Exploring Starts t <= t* from policy, value, and aux training
        is_hero_train = b_is_hero_step & (~b_es_masked)
        is_mirror_train = b_is_mirror & (~b_es_masked)

        adv_norm = normalize_advantages_per_n_bucket(
            adv_raw, b_num_players, v_weights, valid_mask=is_hero_train
        )
        aux_rem_rounds, aux_rem_valid, aux_margin_rel, aux_margin_valid = backfill_v3_episode_aux(
            done=b_done,
            step_round=b_step_round,
            term_round=b_term_round,
            final_fame_margin_abs=b_final_margin,
            active_seat=b_active_seat,
            num_players=b_num_players,
        )

        # Flatten [T, E, ...] -> [B, ...] and transfer to device ONCE
        f_obs_seat = torch.from_numpy(b_obs_seat.reshape(batch_size, MAX_PLAYERS, F_SEAT)).to(device, non_blocking=True)
        f_obs_global = torch.from_numpy(b_obs_global.reshape(batch_size, F_GLOBAL)).to(device, non_blocking=True)
        f_seat_mask = torch.from_numpy(b_seat_mask.reshape(batch_size, MAX_PLAYERS)).to(device, non_blocking=True)
        f_action_mask = torch.from_numpy(b_action_mask.reshape(batch_size, NUM_ACTIONS)).to(device, non_blocking=True)
        f_subphase = torch.from_numpy(b_subphase.reshape(batch_size)).to(device, non_blocking=True)
        f_step_round = torch.from_numpy(b_step_round.reshape(batch_size)).to(device, non_blocking=True)
        f_actions = torch.from_numpy(b_actions.reshape(batch_size)).to(device, non_blocking=True)
        f_old_logp = torch.from_numpy(b_log_probs.reshape(batch_size)).to(device, non_blocking=True)
        f_adv = torch.from_numpy(adv_norm.reshape(batch_size)).to(device, non_blocking=True)
        f_v_targets_rel = torch.from_numpy(v_targets_rel.reshape(batch_size, MAX_PLAYERS)).to(device, non_blocking=True)
        f_v_weights = torch.from_numpy(v_weights.reshape(batch_size)).to(device, non_blocking=True)
        f_is_mirror_train = torch.from_numpy(is_mirror_train.reshape(batch_size)).to(device, non_blocking=True)
        f_is_hero_train = torch.from_numpy(is_hero_train.reshape(batch_size)).to(device, non_blocking=True)
        f_aux_rem = torch.from_numpy((aux_rem_rounds / 10.0).reshape(batch_size)).to(device, non_blocking=True)
        f_aux_rem_valid = torch.from_numpy((aux_rem_valid & is_mirror_train).reshape(batch_size)).to(device, non_blocking=True)
        f_aux_margin = torch.from_numpy(aux_margin_rel.reshape(batch_size, MAX_PLAYERS)).to(device, non_blocking=True)
        f_aux_margin_valid = torch.from_numpy((aux_margin_valid & is_mirror_train).reshape(batch_size)).to(device, non_blocking=True)

        # Compact valid mirror afterstate transitions for fast V_after + aux_flip_moments pass
        after_train_mask = b_after_valid & is_mirror_train
        after_flat_idx = np.nonzero(after_train_mask.reshape(batch_size))[0]
        num_after = int(after_flat_idx.size)
        if num_after > 0:
            a_obs_seat = torch.from_numpy(b_after_obs_seat.reshape(batch_size, MAX_PLAYERS, F_SEAT)[after_flat_idx]).to(
                device, non_blocking=True
            )
            a_obs_global = torch.from_numpy(b_after_obs_global.reshape(batch_size, F_GLOBAL)[after_flat_idx]).to(
                device, non_blocking=True
            )
            a_seat_mask = torch.from_numpy(b_after_seat_mask.reshape(batch_size, MAX_PLAYERS)[after_flat_idx]).to(
                device, non_blocking=True
            )
            a_v_targets_abs = torch.from_numpy(v_targets_abs.reshape(batch_size, MAX_PLAYERS)[after_flat_idx]).to(
                device, non_blocking=True
            )
            a_flip_moments = torch.from_numpy(
                b_after_flip_moments.reshape(batch_size, MAX_PLAYERS, 4)[after_flat_idx]
            ).to(device, non_blocking=True)
            a_ones = torch.ones(num_after, dtype=torch.float32, device=device)
            a_true = torch.ones(num_after, dtype=torch.bool, device=device)

        # 3. PPO minibatch updates
        model.train()
        mb_size = min(cfg.minibatch_size, batch_size)
        inds = np.arange(batch_size)
        num_mbs_per_epoch = max(1, math.ceil(batch_size / mb_size))
        after_mb_size = max(1, math.ceil(num_after / num_mbs_per_epoch)) if num_after > 0 else 0

        acc_pg = torch.zeros((), device=device)
        acc_v_dec = torch.zeros((), device=device)
        acc_v_after = torch.zeros((), device=device)
        acc_aux = torch.zeros((), device=device)
        acc_ent = torch.zeros((), device=device)
        acc_ent_hinge = torch.zeros((), device=device)
        acc_kl_ema = torch.zeros((), device=device)
        acc_kl_anchor = torch.zeros((), device=device)
        acc_approx_kl = torch.zeros((), device=device)
        acc_clip = torch.zeros((), device=device)
        all_finite = torch.tensor(True, device=device)
        mb_count = 0

        for _ in range(cfg.update_epochs):
            np_rng.shuffle(inds)
            inds_t = torch.from_numpy(inds).to(device, non_blocking=True)
            if num_after > 0:
                a_inds = np.arange(num_after)
                np_rng.shuffle(a_inds)
                a_inds_t = torch.from_numpy(a_inds).to(device, non_blocking=True)

            for mb_idx, start in enumerate(range(0, batch_size, mb_size)):
                mb_t = inds_t[start : start + mb_size]

                mb_seat = f_obs_seat[mb_t]
                mb_glob = f_obs_global[mb_t]
                mb_sm = f_seat_mask[mb_t]
                mb_am = f_action_mask[mb_t]
                mb_sp = f_subphase[mb_t]
                mb_rnd = f_step_round[mb_t]
                mb_act = f_actions[mb_t]
                mb_old_lp = f_old_logp[mb_t]
                mb_adv = f_adv[mb_t]
                mb_vt = f_v_targets_rel[mb_t]
                mb_vw = f_v_weights[mb_t]
                mb_mir = f_is_mirror_train[mb_t]
                mb_hero = f_is_hero_train[mb_t]
                mb_arem = f_aux_rem[mb_t]
                mb_arval = f_aux_rem_valid[mb_t]
                mb_amarg = f_aux_margin[mb_t]
                mb_amval = f_aux_margin_valid[mb_t]

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    fwd = model.get_action_and_value(
                        mb_seat, mb_glob, mb_sm, mb_sp, mb_am, action=mb_act, return_aux=True
                    )
                    with torch.no_grad():
                        ema_pol_out = ema_policy_net(mb_seat, mb_glob, mb_sm, mb_sp)

                    pg_loss, ent_loss, approx_kl, clipfrac = compute_masked_ppo_policy_loss(
                        fwd["log_prob"], mb_old_lp, mb_adv, fwd["entropy"], mb_hero, cfg.clip_coef
                    )
                    v_dec_loss = compute_v_vec_ce_loss(fwd["v_dec_log_probs"], mb_vt, mb_sm, mb_vw, mb_mir)
                    kl_ema_loss = compute_kl_to_ema_loss(fwd["logits"], ema_pol_out["logits"], mb_am, mb_hero)
                    kl_anchor_loss = torch.zeros((), device=device)
                    if kl_anchor_net is not None:
                        with torch.no_grad():
                            anchor_out = kl_anchor_net(mb_seat, mb_glob, mb_sm, mb_sp)
                        kl_anchor_loss = compute_kl_anchor_loss(
                            fwd["logits"], anchor_out["logits"], mb_am, mb_hero
                        )
                    ent_hinge_loss = compute_entropy_floor_hinge_loss(
                        fwd["entropy"],
                        mb_am,
                        mb_rnd,
                        mb_hero,
                        early_floor=cfg.ent_floor_early,
                        late_floor=cfg.ent_floor_late,
                        early_max_round=cfg.ent_early_max_round,
                    )

                    # Decision-state aux losses: remaining rounds + 21-bin HL-Gauss final fame margin
                    ar_f = mb_arval.to(torch.float32)
                    ar_denom = ar_f.sum()
                    aux_rem_loss = torch.where(
                        ar_denom > 0.0,
                        (F.huber_loss(fwd["aux_rem_rounds"], mb_arem, reduction="none", delta=0.5) * ar_f).sum()
                        / ar_denom.clamp(min=1e-8),
                        torch.zeros_like(ar_denom),
                    )
                    margin_mask = mb_sm & mb_amval.unsqueeze(-1)
                    aux_margin_loss = compute_hl_gauss_ce_loss(
                        fwd["aux_margin"],
                        mb_amarg,
                        margin_mask,
                        num_bins=AUX_MARGIN_BINS,
                        sigma=cfg.hl_gauss_sigma,
                    )

                    # Afterstate fast path: V_after CE + Rao-Blackwellized 32-Flip moments aux
                    v_after_loss = torch.zeros((), device=device)
                    aux_flip_loss = torch.zeros((), device=device)
                    if num_after > 0:
                        a_start = mb_idx * after_mb_size
                        if a_start < num_after:
                            a_sl = a_inds_t[a_start : a_start + after_mb_size]
                            a_fwd = model.forward_afterstate(
                                a_obs_seat[a_sl], a_obs_global[a_sl], a_seat_mask[a_sl], return_aux=True
                            )
                            v_after_loss = compute_v_vec_ce_loss(
                                a_fwd["v_after_log_probs"],
                                a_v_targets_abs[a_sl],
                                a_seat_mask[a_sl],
                                a_ones[: a_sl.numel()],
                                a_true[: a_sl.numel()],
                            )
                            aux_flip_loss = compute_after_flip_moments_loss(
                                a_fwd["aux_flip_moments"],
                                a_flip_moments[a_sl],
                                a_seat_mask[a_sl],
                                a_true[: a_sl.numel()],
                            )

                    loss = (
                        pg_loss
                        - cfg.ent_coef * ent_loss
                        + cfg.ent_floor_coef * ent_hinge_loss
                        + cfg.beta_kl * kl_ema_loss
                        + (cfg.beta_anchor * kl_anchor_loss if kl_anchor_net is not None and cfg.beta_anchor > 0.0 else 0.0)
                        + cfg.vf_dec_coef * v_dec_loss
                        + cfg.vf_after_coef * v_after_loss
                        + cfg.aux_flip_coef * aux_flip_loss
                        + cfg.aux_rem_coef * aux_rem_loss
                        + cfg.aux_margin_coef * aux_margin_loss
                    )

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()

                update_ema(ema_target_net, model, cfg.ema_target_decay)
                update_ema(ema_policy_net, model, cfg.ema_policy_decay)

                with torch.no_grad():
                    all_finite = all_finite & torch.isfinite(loss)
                    acc_pg = acc_pg + pg_loss.detach()
                    acc_v_dec = acc_v_dec + v_dec_loss.detach()
                    acc_v_after = acc_v_after + v_after_loss.detach()
                    acc_aux = acc_aux + (aux_flip_loss + aux_rem_loss + aux_margin_loss).detach()
                    acc_ent = acc_ent + ent_loss.detach()
                    acc_ent_hinge = acc_ent_hinge + ent_hinge_loss.detach()
                    acc_kl_ema = acc_kl_ema + kl_ema_loss.detach()
                    acc_kl_anchor = acc_kl_anchor + kl_anchor_loss.detach()
                    acc_approx_kl = acc_approx_kl + approx_kl.detach()
                    acc_clip = acc_clip + clipfrac.detach()
                    mb_count += 1

        if not bool(all_finite.item()):
            raise RuntimeError(f"Non-finite loss detected at update={update}, step={global_step}")
        inv_mb = 1.0 / float(max(1, mb_count))

        if global_step - last_pfsp_save_step >= cfg.pfsp_save_interval_steps:
            pool.add_recent_snapshot(model, global_step)
            pool.maybe_promote_anchor(model, global_step)
            last_pfsp_save_step = global_step

        elapsed = time.perf_counter() - start_time
        sps = (global_step - start_global_step) / max(1e-6, elapsed)
        rec = {
            "update": update,
            "global_step": global_step,
            "episodes": total_episodes,
            "sps": round(sps, 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "pg_loss": float(acc_pg.item() * inv_mb),
            "v_dec_ce": float(acc_v_dec.item() * inv_mb),
            "v_after_ce": float(acc_v_after.item() * inv_mb),
            "aux_loss": float(acc_aux.item() * inv_mb),
            "entropy": float(acc_ent.item() * inv_mb),
            "ent_hinge": float(acc_ent_hinge.item() * inv_mb),
            "kl_ema": float(acc_kl_ema.item() * inv_mb),
            "kl_anchor": float(acc_kl_anchor.item() * inv_mb),
            "approx_kl": float(acc_approx_kl.item() * inv_mb),
            "clipfrac": float(acc_clip.item() * inv_mb),
            "recent_pool": len(pool.recent_pool),
            "anchor_pool": len(pool.anchor_pool),
            "after_samples": num_after,
            "es_masked_frac": round(float(b_es_masked.mean()), 4),
        }
        history.append(rec)

        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        if update % cfg.log_interval == 0 or update == num_updates:
            print(
                f"upd {update:5d}/{num_updates} | step {global_step:9d} | sps {sps:7.0f} | "
                f"ep {total_episodes:6d} | v_dec {rec['v_dec_ce']:.4f} | v_aft {rec['v_after_ce']:.4f} | "
                f"aux {rec['aux_loss']:.4f} | ent {rec['entropy']:.3f} | kl_ema {rec['kl_ema']:.4f} | "
                f"pool {len(pool.recent_pool)}/{len(pool.anchor_pool)}"
            )

        if (global_step - last_ckpt_save_step >= cfg.save_interval_steps) or update == num_updates:
            save_v3_checkpoint(
                out_dir / "latest.pt",
                model,
                ema_target_net,
                ema_policy_net,
                optimizer,
                scaler,
                pool,
                cfg,
                update,
                global_step,
                np_rng,
            )
            export_f16_v3_file(model, out_dir / "latest.bin")
            last_ckpt_save_step = global_step

    return {
        "final_step": global_step,
        "total_episodes": total_episodes,
        "elapsed_sec": time.perf_counter() - start_time,
        "latest_pt": str(out_dir / "latest.pt"),
        "latest_bin": str(out_dir / "latest.bin"),
        "history": history,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1 Off-Policy-Hardened PPO trainer for FlipToons v3-Slot64")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--season", type=str, default="s2", choices=["s1", "s2", "combined"])
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--total-steps", type=int, default=150_000_000)
    p.add_argument("--m-flips", type=int, default=32)
    p.add_argument("--player-mix", type=float, nargs=4, default=[0.50, 0.25, 0.20, 0.05])
    p.add_argument("--num-threads", type=int, default=None)

    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--decay-frac", type=float, default=0.15)
    p.add_argument("--min-lr-frac", type=float, default=0.05)
    p.add_argument("--lr-schedule-steps", type=int, default=None)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=1024)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--no-amp", action="store_true")

    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--ent-floor-coef", type=float, default=0.10)
    p.add_argument("--ent-floor-early", type=float, default=0.12)
    p.add_argument("--ent-floor-late", type=float, default=0.06)
    p.add_argument("--beta-kl", type=float, default=0.02)
    p.add_argument("--kl-anchor-bin", type=str, default=None)
    p.add_argument("--beta-anchor", type=float, default=0.0)

    p.add_argument("--vf-dec-coef", type=float, default=0.5)
    p.add_argument("--vf-after-coef", type=float, default=0.5)
    p.add_argument("--aux-flip-coef", type=float, default=0.10)
    p.add_argument("--aux-rem-coef", type=float, default=0.05)
    p.add_argument("--aux-margin-coef", type=float, default=0.10)

    p.add_argument("--lambda-gae", type=float, default=0.93)
    p.add_argument("--lambda-round", type=float, default=0.85)
    p.add_argument("--td-mix", type=float, default=0.5)
    p.add_argument("--ema-target-decay", type=float, default=0.999)
    p.add_argument("--ema-policy-decay", type=float, default=0.995)

    p.add_argument("--exploring-start-prob", type=float, default=0.15)
    p.add_argument("--es-max-step", type=int, default=15)
    p.add_argument("--es-top-k", type=int, default=5)
    p.add_argument("--es-tau", type=float, default=1.5)

    p.add_argument("--mirror-prob", type=float, default=0.50)
    p.add_argument("--recent-prob", type=float, default=0.30)
    p.add_argument("--anchor-prob", type=float, default=0.20)
    p.add_argument("--recent-max-size", type=int, default=16)
    p.add_argument("--anchor-max-size", type=int, default=32)
    p.add_argument("--pfsp-active-k", type=int, default=4)
    p.add_argument("--pfsp-save-interval-steps", type=int, default=500_000)
    p.add_argument("--anchor-bins", type=str, nargs="*", default=[])

    p.add_argument("--output-dir", type=str, default=".scratch/v3_stage1")
    p.add_argument("--save-interval-steps", type=int, default=2_000_000)
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = PPOv3Config(
        seed=args.seed,
        season=args.season,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        total_steps=args.total_steps,
        m_flips=args.m_flips,
        player_mix=tuple(args.player_mix),
        num_threads=args.num_threads,
        lr=args.lr,
        warmup_frac=args.warmup_frac,
        decay_frac=args.decay_frac,
        min_lr_frac=args.min_lr_frac,
        lr_schedule_steps=args.lr_schedule_steps,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        clip_coef=args.clip_coef,
        max_grad_norm=args.max_grad_norm,
        use_amp=not args.no_amp,
        ent_coef=args.ent_coef,
        ent_floor_coef=args.ent_floor_coef,
        ent_floor_early=args.ent_floor_early,
        ent_floor_late=args.ent_floor_late,
        beta_kl=args.beta_kl,
        kl_anchor_bin=args.kl_anchor_bin,
        beta_anchor=args.beta_anchor,
        vf_dec_coef=args.vf_dec_coef,
        vf_after_coef=args.vf_after_coef,
        aux_flip_coef=args.aux_flip_coef,
        aux_rem_coef=args.aux_rem_coef,
        aux_margin_coef=args.aux_margin_coef,
        lambda_gae=args.lambda_gae,
        lambda_round=args.lambda_round,
        td_mix=args.td_mix,
        ema_target_decay=args.ema_target_decay,
        ema_policy_decay=args.ema_policy_decay,
        exploring_start_prob=args.exploring_start_prob,
        es_max_step=args.es_max_step,
        es_top_k=args.es_top_k,
        es_tau=args.es_tau,
        mirror_prob=args.mirror_prob,
        recent_prob=args.recent_prob,
        anchor_prob=args.anchor_prob,
        recent_max_size=args.recent_max_size,
        anchor_max_size=args.anchor_max_size,
        pfsp_active_k=args.pfsp_active_k,
        pfsp_save_interval_steps=args.pfsp_save_interval_steps,
        anchor_bins=tuple(args.anchor_bins),
        output_dir=args.output_dir,
        save_interval_steps=args.save_interval_steps,
        log_interval=args.log_interval,
        resume=args.resume,
        device=args.device,
    )
    train(cfg)


if __name__ == "__main__":
    main()
