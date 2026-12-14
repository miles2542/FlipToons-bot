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

from .export_weights_v4 import export_ftn4_file, load_ftn4_file
from .model_v4 import (
    AUX_FINAL_FAME_BINS_V4,
    AUX_MARGIN_BINS_V4,
    AUX_NEXT_FLIP_BINS_V4,
    CARD_BINS_V4,
    F_DISMISS_V4,
    F_GLOBAL_SCALARS_V4,
    F_MKT_SCALARS_V4,
    F_SEAT_SCALARS_V4,
    HORIZON_PMF_BINS_V4,
    HORIZON_PMF_VMAX_V4,
    HORIZON_PMF_VMIN_V4,
    MARKET_SLOTS_V4,
    MAX_PLAYERS,
    NUM_ACTIONS_V4,
    PolicyValueNetV4,
    compute_hl_gauss_ce_loss,
    infer_ftn4_dims_from_state_dict,
)
from .train_ppo import (
    PFSPActiveSlotManager,
    compute_horse_substep_weights,
    compute_masked_ppo_policy_loss,
    compute_v_vec_ce_loss,
    normalize_pfsp_win_rate,
    resolve_device,
    rotate_abs_to_rel,
    rotate_rel_to_abs,
)
from .train_ppo_v3 import (
    compute_after_flip_moments_loss,
    compute_entropy_floor_hinge_loss,
    compute_kl_to_ema_loss,
    sample_perturbed_action,
    update_ema,
)

# global_scalars[9] holds round / 10.0 per ftn4-wire-contract.md §2.7
GLOBAL_ROUND_IDX_V4 = 9


@dataclass
class PPOv4Config:
    seed: int = 42
    num_envs: int = 256
    num_steps: int = 64
    total_steps: int = 250_000_000
    m_flips_indep: int = 128
    m_flips_coupled: int = 64
    num_threads: Optional[int] = None

    # Multi-mode curriculum: Phase A (0..20M) -> Phase B (20M+), 45/30/25/0 player mix
    phase_a_mode_mix: Tuple[float, float, float] = (0.40, 0.35, 0.25)  # (Combined, S2, S1)
    phase_b_mode_mix: Tuple[float, float, float] = (0.50, 0.30, 0.20)
    phase_b_switch_steps: int = 20_000_000
    player_mix: Tuple[float, float, float] = (0.45, 0.30, 0.25)  # (2P, 3P, 4P)

    # Wave 1 F4 + F7 experimental arms & model scale
    model_scale: str = "base"  # "base" (~880K) | "large" (~2.6M)
    feature_mode: str = "full"  # "structural" (Arm 1) | "full" (Arm 2)
    use_horizon_mixture: bool = False  # Arm 3 (F7 K=3 Horizon-Mixture PMF [0..62])
    use_afterstate_gae: bool = True  # Afterstate-Decomposed GAE

    # Optimization & WSD LR schedule (hold vs 35M cooldown)
    lr: float = 1.5e-4
    warmup_frac: float = 0.03
    decay_mode: str = "hold"  # "hold" | "cooldown"
    cooldown_steps: int = 35_000_000
    min_lr_frac: float = 0.05
    lr_schedule_steps: Optional[int] = None
    update_epochs: int = 4
    minibatch_size: int = 1024
    clip_coef: float = 0.2
    max_grad_norm: float = 0.5
    use_amp: bool = True
    compile: bool = False

    # Anti-collapse regularization
    ent_coef: float = 0.005
    ent_floor_coef: float = 0.10
    ent_floor_early: float = 0.12  # R1-4
    ent_floor_late: float = 0.06  # R5+
    ent_early_max_round: int = 4
    beta_kl: float = 0.02

    # Value & Auxiliary loss weights
    vf_dec_coef: float = 0.5
    vf_after_coef: float = 0.5
    horizon_pi_coef: float = 0.10
    horizon_pmf_coef: float = 0.15
    aux_flip_coef: float = 0.10
    aux_next_pmf_coef: float = 0.10
    aux_final_fame_coef: float = 0.10
    aux_rem_coef: float = 0.05
    aux_margin_coef: float = 0.10
    hl_gauss_sigma: float = 2.0

    # Afterstate-Decomposed GAE & Round-boundary TD(lambda)
    gamma: float = 1.0
    lambda_gae: float = 0.93
    lambda_flip_start: float = 0.85
    lambda_flip_end: float = 0.45
    lambda_flip_anneal_steps: int = 30_000_000
    lambda_round: float = 0.85
    td_mix: float = 0.5
    ema_target_decay: float = 0.999
    ema_policy_decay: float = 0.995

    # Single-Point Exploring Starts (on Mirror episodes)
    exploring_start_prob: float = 0.15
    es_max_step: int = 15
    es_top_k: int = 5
    es_tau: float = 1.5

    # 4-Tier PFSP Opponent Pool (57% Mirror / 20% Recent 16 / 13% Log-Spaced 24 / 10% External)
    mirror_prob: float = 0.57
    recent_prob: float = 0.20
    anchor_prob: float = 0.13
    external_prob: float = 0.10
    recent_max_size: int = 16
    anchor_max_size: int = 24
    pfsp_power: float = 2.0
    pfsp_active_k: int = 4
    pfsp_save_interval_steps: int = 500_000
    external_anchor_bin: Optional[str] = None

    # Checkpointing, wall-clock guard, & logging
    output_dir: str = ".scratch/v4_stage1"
    save_interval_steps: int = 2_000_000
    milestone_interval_steps: int = 10_000_000
    max_wall_sec: float = 39600.0  # 11h Kaggle T4 safety budget
    log_interval: int = 1
    resume: Optional[str] = None
    device: str = "auto"


def compute_wsd_lr_v4(
    base_lr: float,
    step: int,
    schedule_steps: int,
    warmup_frac: float = 0.03,
    decay_mode: str = "hold",
    cooldown_steps: int = 35_000_000,
    min_lr_frac: float = 0.05,
) -> float:
    """
    Warmup-Stable-Decay (WSD) LR schedule:
      - Warmup: linear ramp over `warmup_frac * schedule_steps`
      - Hold (`decay_mode == "hold"`): flat plateau at `base_lr`
      - Cooldown (`decay_mode == "cooldown"`): cosine decay over final `cooldown_steps`
    """
    total = float(max(1, schedule_steps))
    w_steps = max(1.0, float(warmup_frac) * total)
    floor_frac = min(1.0, max(0.0, float(min_lr_frac)))
    s = float(max(0, step))

    if s < w_steps:
        factor = floor_frac + (1.0 - floor_frac) * (s / w_steps)
    elif decay_mode == "cooldown":
        cd = float(max(1, min(cooldown_steps, schedule_steps)))
        cd_start = max(w_steps, total - cd)
        if s > cd_start:
            prog = min(1.0, max(0.0, (s - cd_start) / max(1.0, total - cd_start)))
            factor = floor_frac + 0.5 * (1.0 - floor_frac) * (1.0 + math.cos(math.pi * prog))
        else:
            factor = 1.0
    else:
        factor = 1.0
    return max(1e-6, float(base_lr) * factor)


def compute_lambda_flip(
    step: int,
    start: float = 0.85,
    end: float = 0.45,
    anneal_steps: int = 30_000_000,
) -> float:
    """Linearly anneal `lambda_flip` from `start` (0.85) to `end` (0.45) over `anneal_steps` (30M)."""
    if anneal_steps <= 0:
        return float(end)
    frac = min(1.0, max(0.0, float(step) / float(anneal_steps)))
    return float(start) + frac * (float(end) - float(start))


def compute_soft_pmf_ce_loss(
    logits: torch.Tensor,
    target_pmf: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked cross-entropy between predicted logits [..., B] and empirical PMF [..., B]."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tgt = target_pmf.float()
    tgt_sum = tgt.sum(dim=-1, keepdim=True)
    valid_dist = tgt_sum.squeeze(-1) > 1e-6
    tgt_norm = tgt / tgt_sum.clamp(min=1e-8)
    ce = -(tgt_norm * log_probs).sum(dim=-1)
    m = (mask.bool() & valid_dist).to(ce.dtype)
    denom = m.sum()
    return torch.where(denom > 0.0, (ce * m).sum() / denom.clamp(min=1e-8), torch.zeros_like(denom))


def compute_horizon_mixture_losses(
    pi_logits: torch.Tensor,
    pmf_logits: torch.Tensor,
    rem_bucket: torch.Tensor,
    final_fame_canon: torch.Tensor,
    seat_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    sigma: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    F7 K=3 Horizon-Mixture PMF supervision on valid mirror afterstates:
      - `pi_m`: 3-class CE against `rem_rounds_bucket` (`0: rem==0, 1: rem in {1,2}, 2: rem>=3`)
      - `p_{s|m*}`: 32-bin HL-Gauss CE `[0..62]` at ground-truth bucket `m*` against `final_fame`
    """
    vm = valid_mask.bool() & (rem_bucket >= 0) & (rem_bucket <= 2)
    bkt = rem_bucket.clamp(0, 2).long()

    # 1. 3-class CE on pi_m
    ce_pi = F.cross_entropy(pi_logits.float(), bkt, reduction="none")
    vm_f = vm.to(ce_pi.dtype)
    pi_denom = vm_f.sum()
    loss_pi = torch.where(
        pi_denom > 0.0, (ce_pi * vm_f).sum() / pi_denom.clamp(min=1e-8), torch.zeros_like(pi_denom)
    )

    # 2. HL-Gauss CE on selected mode m* PMF [B, 8, 32]
    bsz = pmf_logits.shape[0]
    batch_idx = torch.arange(bsz, device=pmf_logits.device)
    selected_pmf_logits = pmf_logits[batch_idx, :, bkt, :]  # [B, 8, 32]
    pmf_mask = seat_mask.bool() & vm.unsqueeze(-1)
    loss_pmf = compute_hl_gauss_ce_loss(
        selected_pmf_logits,
        final_fame_canon,
        pmf_mask,
        num_bins=HORIZON_PMF_BINS_V4,
        vmin=HORIZON_PMF_VMIN_V4,
        vmax=HORIZON_PMF_VMAX_V4,
        sigma=sigma,
    )
    return loss_pi, loss_pmf


def normalize_advantages_per_mode_and_n(
    advantages: np.ndarray,
    env_mode: np.ndarray,
    num_players: np.ndarray,
    weights: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Normalize advantages separately per `(mode, N)` bucket (`{S1, S2, Combined} x {2P, 3P, 4P}`)
    using weighted mean/std to prevent scale drift across seasons and player counts.
    """
    out = np.zeros_like(advantages, dtype=np.float32)
    vm = np.ones_like(advantages, dtype=bool) if valid_mask is None else valid_mask.astype(bool)

    for mode_id in (0, 1, 2):
        m_mask = (env_mode == mode_id) & vm
        if not np.any(m_mask):
            continue
        for n_val in (2, 3, 4):
            bmask = m_mask & (num_players == n_val)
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


def compute_v4_gae_and_targets(
    v_dec_rel: np.ndarray,
    next_v_dec_rel: np.ndarray,
    v_ema_rel: np.ndarray,
    next_v_ema_rel: np.ndarray,
    v_after_ema_abs: Optional[np.ndarray],
    after_valid: np.ndarray,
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
    lambda_flip: float = 0.65,
    lambda_round: float = 0.85,
    td_mix: float = 0.5,
    use_afterstate_gae: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Stage 1 v4 credit assignment:
      1. Afterstate-Decomposed GAE (when `use_afterstate_gae` and `v_after_ema_abs` provided):
         At Flip boundaries (`after_valid[t] == True`), splits TD error into:
           delta_act  = V_after_ema(s_after) - V_dec(s_t)
           delta_flip = target_next_v - V_after_ema(s_after)
           gae_t      = delta_act + lambda_flip * delta_flip + gamma * lambda_flip * not_done * last_gae
         Otherwise uses deterministic intra-turn gate (`lam = 1.0` if `same_turn_next & ~hidden_reveal`).
         Strictly zeroes and breaks propagation on ES masked steps (`es_masked == True`).
      2. Mixed value targets: `V_target = td_mix * V_TD(lambda_round, EMA) + (1 - td_mix) * z_MC`.
         Returns `(advantages [T, E], v_targets_rel [T, E, 8], v_targets_abs [T, E, 8])`.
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
    has_after_gae = bool(use_afterstate_gae and v_after_ema_abs is not None)

    for t in reversed(range(t_len)):
        not_done = (~done[t]).astype(np.float32)[:, None]
        v_next = next_v_abs if t == t_len - 1 else v_abs[t + 1]
        target_next_v = np.where(done[t][:, None], p_vec_abs[t], v_next)

        if has_after_gae:
            assert v_after_ema_abs is not None
            av = after_valid[t][:, None]
            delta_std = gamma * target_next_v - v_abs[t]
            lam_std = np.where(intra_turn_det[t], 1.0, lambda_gae).astype(np.float32)[:, None]
            gae_std = delta_std + gamma * lam_std * not_done * last_gae

            # Afterstate-decomposed TD across the Flip boundary
            v_aft_t = v_after_ema_abs[t]
            delta_act = v_aft_t - v_abs[t]
            delta_flip = gamma * target_next_v - v_aft_t
            gae_aft = delta_act + float(lambda_flip) * (
                delta_flip + gamma * not_done * last_gae
            )
            gae_t = np.where(av, gae_aft, gae_std)
        else:
            delta = gamma * target_next_v - v_abs[t]
            lam_gae_t = np.where(intra_turn_det[t], 1.0, lambda_gae).astype(np.float32)[:, None]
            gae_t = delta + gamma * lam_gae_t * not_done * last_gae

        # Break GAE propagation and zero advantages for all t <= t* in ES episodes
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


def backfill_v4_episode_aux(
    done: np.ndarray,
    step_round: np.ndarray,
    term_round: np.ndarray,
    final_mean_fame_abs: np.ndarray,
    final_fame_margin_abs: np.ndarray,
    active_seat: np.ndarray,
    num_players: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Backfill episode-level auxiliary targets from terminal steps:
      - rem_rounds [T, E] float32
      - rem_bucket [T, E] int32 (`0: rem==0, 1: rem in {1,2}, 2: rem>=3`, `-1` if invalid)
      - final_fame_abs [T, E, 8] float32
      - final_fame_rel [T, E, 8] float32
      - margin_rel [T, E, 8] float32
      - ep_valid [T, E] bool
    """
    t_len, n_envs = done.shape
    rem_rounds = np.zeros((t_len, n_envs), dtype=np.float32)
    rem_bucket = np.full((t_len, n_envs), -1, dtype=np.int32)
    final_fame_abs = np.zeros((t_len, n_envs, MAX_PLAYERS), dtype=np.float32)
    margin_abs = np.zeros((t_len, n_envs, MAX_PLAYERS), dtype=np.float32)
    ep_valid = np.zeros((t_len, n_envs), dtype=bool)

    cur_term_round = np.zeros(n_envs, dtype=np.int32)
    cur_final_fame = np.zeros((n_envs, MAX_PLAYERS), dtype=np.float32)
    cur_margin = np.zeros((n_envs, MAX_PLAYERS), dtype=np.float32)
    has_term = np.zeros(n_envs, dtype=bool)

    for t in reversed(range(t_len)):
        if t < t_len - 1:
            has_term = np.where(done[t], False, has_term)

        d_mask = done[t]
        if np.any(d_mask):
            cur_term_round[d_mask] = term_round[t, d_mask]
            cur_final_fame[d_mask] = final_mean_fame_abs[t, d_mask]
            cur_margin[d_mask] = final_fame_margin_abs[t, d_mask]
            has_term[d_mask] = True

        rem_int = np.maximum(0, cur_term_round - step_round[t])
        rem_rounds[t] = rem_int.astype(np.float32)
        bkt = np.where(rem_int == 0, 0, np.where(rem_int <= 2, 1, 2)).astype(np.int32)
        rem_bucket[t] = np.where(has_term, bkt, -1)
        final_fame_abs[t] = cur_final_fame
        margin_abs[t] = cur_margin
        ep_valid[t] = has_term

    final_fame_rel = rotate_abs_to_rel(final_fame_abs, active_seat, num_players)
    margin_rel = rotate_abs_to_rel(margin_abs, active_seat, num_players)
    return rem_rounds, rem_bucket, final_fame_abs, final_fame_rel, margin_rel, ep_valid


class SnapshotPoolV4:
    """PFSP-compatible snapshot pool for PolicyValueNetV4 checkpoints."""

    def __init__(
        self,
        max_size: int = 16,
        power: float = 2.0,
        device: torch.device = torch.device("cpu"),
        evict_oldest: bool = True,
        use_horizon_mixture: bool = False,
        static_card_props: Optional[torch.Tensor] = None,
        model_scale: str = "base",
    ) -> None:
        self.max_size = int(max_size)
        self.power = float(power)
        self.device = device
        self.evict_oldest = bool(evict_oldest)
        self.use_horizon_mixture = bool(use_horizon_mixture)
        self.model_scale = str(model_scale)
        self.static_card_props = static_card_props.detach().cpu() if static_card_props is not None else None
        self.entries: List[Dict[str, Any]] = []
        self._models: List[PolicyValueNetV4] = []
        self._next_id: int = 0
        self._id_to_pos: Dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def _rebuild_id_map(self) -> None:
        self._id_to_pos = {int(e["id"]): i for i, e in enumerate(self.entries)}

    def _instantiate_model(
        self,
        state_dict: Dict[str, torch.Tensor],
        use_horizon_mixture: Optional[bool] = None,
    ) -> PolicyValueNetV4:
        use_hm = (
            bool(use_horizon_mixture)
            if use_horizon_mixture is not None
            else ("v_after_pmf.weight" in state_dict)
        )
        props = state_dict.get("static_card_props", self.static_card_props)
        dims = infer_ftn4_dims_from_state_dict(state_dict)
        snap = PolicyValueNetV4(
            use_horizon_mixture=use_hm,
            static_card_props=props,
            model_scale=self.model_scale,
            **dims,
        ).to(self.device)
        snap.load_state_dict(state_dict, strict=True)
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        return snap

    def add_snapshot(
        self,
        model: PolicyValueNetV4,
        step: int,
        label: Optional[str] = None,
    ) -> int:
        if len(self.entries) >= self.max_size and not self.evict_oldest:
            return -1

        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        use_hm = bool(model.use_horizon_mixture)
        snap = self._instantiate_model(sd, use_horizon_mixture=use_hm)

        snap_id = self._next_id
        self._next_id += 1
        entry = {
            "id": snap_id,
            "step": int(step),
            "use_horizon_mixture": use_hm,
            "label": label or f"v4@{step}",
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

    def get_model_by_id(self, snap_id: int) -> Optional[PolicyValueNetV4]:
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
            use_hm = bool(e.get("use_horizon_mixture", "v_after_pmf.weight" in sd))
            snap = self._instantiate_model(sd, use_horizon_mixture=use_hm)
            snap_id = int(e.get("id", i))
            max_seen_id = max(max_seen_id, snap_id)
            win_rate = float(e["win_rate"])
            self.entries.append(
                {
                    "id": snap_id,
                    "step": int(e["step"]),
                    "use_horizon_mixture": use_hm,
                    "label": str(e.get("label", f"v4@{e['step']}")),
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


class FourTierPoolV4:
    """
    4-Tier PFSP Opponent Pool (57% / 20% / 13% / 10%):
      - Tier 0 (57%): Mirror self-play (with 15% Single-Point Exploring Starts)
      - Tier 1 (20%): Recent PFSP 16-ring buffer
      - Tier 2 (13%): Permanent Log-Spaced PFSP anchors (24 slots)
      - Tier 3 (10%): External opponents:
          - 5% Native Rust Randomized-Personality McEvBot (zero GPU cost)
          - 5% Frozen v4-TrainAnchor (.bin loaded via `--external-anchor-bin`, falls back to McEvBot if unset)
    """

    TIER_MIRROR = 0
    TIER_RECENT = 1
    TIER_ANCHOR = 2
    TIER_EXT_MCEV = 3
    TIER_EXT_ANCHOR = 4

    def __init__(
        self,
        mirror_prob: float = 0.57,
        recent_prob: float = 0.20,
        anchor_prob: float = 0.13,
        external_prob: float = 0.10,
        recent_max_size: int = 16,
        anchor_max_size: int = 24,
        pfsp_power: float = 2.0,
        pfsp_active_k: int = 4,
        total_steps: int = 250_000_000,
        device: torch.device = torch.device("cpu"),
        use_horizon_mixture: bool = False,
        static_card_props: Optional[torch.Tensor] = None,
        external_anchor_bin: Optional[str] = None,
        model_scale: str = "base",
    ) -> None:
        prob_sum = mirror_prob + recent_prob + anchor_prob + external_prob
        if prob_sum <= 0.0:
            raise ValueError("4-Tier pool probabilities must sum to > 0")
        self.mirror_prob = float(mirror_prob) / prob_sum
        self.recent_prob = float(recent_prob) / prob_sum
        self.anchor_prob = float(anchor_prob) / prob_sum
        self.external_prob = float(external_prob) / prob_sum
        self.pfsp_active_k = int(pfsp_active_k)
        self.device = device

        self.recent_pool = SnapshotPoolV4(
            max_size=recent_max_size,
            power=pfsp_power,
            device=device,
            evict_oldest=True,
            use_horizon_mixture=use_horizon_mixture,
            static_card_props=static_card_props,
            model_scale=model_scale,
        )
        self.anchor_pool = SnapshotPoolV4(
            max_size=anchor_max_size,
            power=pfsp_power,
            device=device,
            evict_oldest=False,
            use_horizon_mixture=use_horizon_mixture,
            static_card_props=static_card_props,
            model_scale=model_scale,
        )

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

        self.anchor_milestones = self._build_log_milestones(total_steps, anchor_max_size)
        self._next_milestone_idx = 0

        # Tier-3 external stats & optional frozen v4-TrainAnchor
        self.ext_anchor_model: Optional[PolicyValueNetV4] = None
        self.ext_anchor_path: Optional[str] = external_anchor_bin
        if external_anchor_bin:
            ext_m = load_ftn4_file(external_anchor_bin).to(device).eval()
            for p in ext_m.parameters():
                p.requires_grad_(False)
            self.ext_anchor_model = ext_m

        self.ext_mcev_stats = {"games": 0, "raw_wr": 0.5, "par_wr": 0.5, "norm_wr": 0.5}
        self.ext_anchor_stats = {"games": 0, "raw_wr": 0.5, "par_wr": 0.5, "norm_wr": 0.5}

    @staticmethod
    def _build_log_milestones(total_steps: int, max_anchors: int) -> List[int]:
        if max_anchors <= 0 or total_steps <= 0:
            return []
        start = max(250_000, total_steps // 250)
        end = max(start + 1, int(total_steps * 0.95))
        raw = np.geomspace(start, end, num=max_anchors)
        return sorted({int(round(x)) for x in raw})

    def add_recent_snapshot(self, model: PolicyValueNetV4, step: int) -> int:
        return self.recent_pool.add_snapshot(model, step=step)

    def maybe_promote_anchor(self, model: PolicyValueNetV4, step: int) -> Optional[int]:
        if len(self.anchor_pool) >= self.anchor_pool.max_size:
            return None
        promoted: Optional[int] = None
        while (
            self._next_milestone_idx < len(self.anchor_milestones)
            and step >= self.anchor_milestones[self._next_milestone_idx]
        ):
            self._next_milestone_idx += 1
            if len(self.anchor_pool) < self.anchor_pool.max_size:
                promoted = self.anchor_pool.add_snapshot(model, step=step, label=f"anchor@{step}")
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
        """Assign an episode to a tier. Returns `(tier, hero_seat, opp_id)`."""
        u = float(rng.random())
        if u < self.mirror_prob:
            return self.TIER_MIRROR, 0, -1

        if u >= (self.mirror_prob + self.recent_prob + self.anchor_prob):
            hero_seat = int(rng.integers(0, n_players))
            if self.ext_anchor_model is not None and float(rng.random()) < 0.5:
                return self.TIER_EXT_ANCHOR, hero_seat, -1
            return self.TIER_EXT_MCEV, hero_seat, -1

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

    @staticmethod
    def _update_ext_stats(stats: Dict[str, Any], hero_win_prob: float, num_players: int) -> None:
        stats["games"] += 1
        alpha = max(0.02, 1.0 / min(stats["games"], 50))
        par = 1.0 / float(max(2, int(num_players)))
        stats["raw_wr"] = (1.0 - alpha) * stats["raw_wr"] + alpha * float(hero_win_prob)
        stats["par_wr"] = (1.0 - alpha) * stats["par_wr"] + alpha * par
        stats["norm_wr"] = normalize_pfsp_win_rate(stats["raw_wr"], stats["par_wr"])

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
        elif tier == self.TIER_EXT_MCEV:
            self._update_ext_stats(self.ext_mcev_stats, hero_win_prob, num_players)
        elif tier == self.TIER_EXT_ANCHOR:
            self._update_ext_stats(self.ext_anchor_stats, hero_win_prob, num_players)

    def get_model(self, tier: int, opp_id: int) -> Optional[PolicyValueNetV4]:
        if tier == self.TIER_RECENT:
            return self.recent_pool.get_model_by_id(opp_id)
        if tier == self.TIER_ANCHOR:
            return self.anchor_pool.get_model_by_id(opp_id)
        if tier == self.TIER_EXT_ANCHOR:
            return self.ext_anchor_model
        return None

    def state_dict(self) -> Dict[str, Any]:
        return {
            "recent_pool": self.recent_pool.state_dict(),
            "anchor_pool": self.anchor_pool.state_dict(),
            "next_milestone_idx": self._next_milestone_idx,
            "anchor_milestones": self.anchor_milestones,
            "ext_mcev_stats": dict(self.ext_mcev_stats),
            "ext_anchor_stats": dict(self.ext_anchor_stats),
        }

    def load_state_dict(self, data: Dict[str, Any]) -> None:
        if "recent_pool" in data:
            self.recent_pool.load_state_dict(data["recent_pool"])
        if "anchor_pool" in data:
            self.anchor_pool.load_state_dict(data["anchor_pool"])
        self._next_milestone_idx = int(data.get("next_milestone_idx", self._next_milestone_idx))
        if "anchor_milestones" in data:
            self.anchor_milestones = [int(x) for x in data["anchor_milestones"]]
        if "ext_mcev_stats" in data:
            self.ext_mcev_stats.update(data["ext_mcev_stats"])
        if "ext_anchor_stats" in data:
            self.ext_anchor_stats.update(data["ext_anchor_stats"])


def save_v4_checkpoint(
    path: Path,
    model: PolicyValueNetV4,
    ema_target_net: PolicyValueNetV4,
    ema_policy_net: PolicyValueNetV4,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    pool: FourTierPoolV4,
    cfg: PPOv4Config,
    update: int,
    global_step: int,
    total_episodes: int,
    phase_b_switched: bool,
    np_rng: np.random.Generator,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "v4",
        "model_scale": str(model.model_scale),
        "use_horizon_mixture": bool(model.use_horizon_mixture),
        "model_state_dict": model.state_dict(),
        "ema_target_state_dict": ema_target_net.state_dict(),
        "ema_policy_state_dict": ema_policy_net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "pool_state": pool.state_dict(),
        "config": asdict(cfg),
        "update": int(update),
        "global_step": int(global_step),
        "total_episodes": int(total_episodes),
        "phase_b_switched": bool(phase_b_switched),
        "py_rng_state": random.getstate(),
        "np_rng_state": np_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_v4_checkpoint(
    path: Path,
    model: PolicyValueNetV4,
    ema_target_net: PolicyValueNetV4,
    ema_policy_net: PolicyValueNetV4,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    pool: FourTierPoolV4,
    np_rng: np.random.Generator,
    device: torch.device,
) -> Tuple[int, int, int, bool]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if "ema_target_state_dict" in ckpt:
        ema_target_net.load_state_dict(ckpt["ema_target_state_dict"], strict=True)
    else:
        ema_target_net.load_state_dict(ckpt["model_state_dict"], strict=True)
    if "ema_policy_state_dict" in ckpt:
        ema_policy_net.load_state_dict(ckpt["ema_policy_state_dict"], strict=True)
    else:
        ema_policy_net.load_state_dict(ckpt["model_state_dict"], strict=True)
    if "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if "scaler_state_dict" in ckpt:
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
    return (
        int(ckpt.get("update", 0)),
        int(ckpt.get("global_step", 0)),
        int(ckpt.get("total_episodes", 0)),
        bool(ckpt.get("phase_b_switched", False)),
    )


def _slice_obs_dict(obs: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in obs.items()}


def _slice_obs_range(obs: Dict[str, torch.Tensor], start: int, end: int) -> Dict[str, torch.Tensor]:
    return {k: v[start:end] for k, v in obs.items()}


def _alloc_host_buf(
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    pin: bool,
) -> Tuple[torch.Tensor, np.ndarray]:
    t = torch.zeros(shape, dtype=dtype, pin_memory=pin)
    return t, t.numpy()


def _to_device(arr: np.ndarray, device: torch.device, pin: bool) -> torch.Tensor:
    t = torch.from_numpy(arr)
    if pin:
        t = t.pin_memory()
    return t.to(device, non_blocking=pin)


def train(cfg: PPOv4Config) -> Dict[str, Any]:
    import fliptoons_py

    device = resolve_device(cfg.device)
    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    structural_only = cfg.feature_mode == "structural"

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    np_rng = np.random.default_rng(cfg.seed)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    milestones_dir = out_dir / "milestones"
    metrics_path = out_dir / "metrics.jsonl"

    resume_path: Optional[Path] = None
    if cfg.resume == "auto":
        cand = out_dir / "latest.pt"
        if cand.exists():
            resume_path = cand
    elif cfg.resume:
        resume_path = Path(cfg.resume)

    if resume_path is not None and resume_path.exists():
        peek_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if isinstance(peek_ckpt, dict):
            saved_cfg = peek_ckpt.get("config")
            saved_scale = peek_ckpt.get("model_scale") or (
                saved_cfg.get("model_scale") if isinstance(saved_cfg, dict) else None
            )
            if saved_scale is not None:
                cfg.model_scale = str(saved_scale)
            if "use_horizon_mixture" in peek_ckpt:
                cfg.use_horizon_mixture = bool(peek_ckpt["use_horizon_mixture"])
        del peek_ckpt

    static_props = torch.from_numpy(np.array(fliptoons_py.get_static_card_props_v4(), dtype=np.float32))
    model = PolicyValueNetV4(
        use_horizon_mixture=cfg.use_horizon_mixture,
        static_card_props=static_props,
        model_scale=cfg.model_scale,
    ).to(device)
    ema_target_net = copy.deepcopy(model).to(device).eval()
    ema_policy_net = copy.deepcopy(model).to(device).eval()
    for net in (ema_target_net, ema_policy_net):
        for p in net.parameters():
            p.requires_grad_(False)

    adamw_kwargs: Dict[str, Any] = {"lr": cfg.lr, "eps": 1e-5, "weight_decay": 1e-4}
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    pool = FourTierPoolV4(
        mirror_prob=cfg.mirror_prob,
        recent_prob=cfg.recent_prob,
        anchor_prob=cfg.anchor_prob,
        external_prob=cfg.external_prob,
        recent_max_size=cfg.recent_max_size,
        anchor_max_size=cfg.anchor_max_size,
        pfsp_power=cfg.pfsp_power,
        pfsp_active_k=cfg.pfsp_active_k,
        total_steps=cfg.total_steps,
        device=device,
        use_horizon_mixture=cfg.use_horizon_mixture,
        static_card_props=static_props,
        external_anchor_bin=cfg.external_anchor_bin,
        model_scale=cfg.model_scale,
    )

    start_update = 0
    global_step = 0
    total_episodes = 0
    phase_b_switched = False

    if resume_path is not None and resume_path.exists():
        start_update, global_step, total_episodes, phase_b_switched = load_v4_checkpoint(
            resume_path, model, ema_target_net, ema_policy_net, optimizer, scaler, pool, np_rng, device
        )
        print(
            f"Resumed FTN4 from {resume_path} at update={start_update}, "
            f"global_step={global_step}, episodes={total_episodes}, phase_b={phase_b_switched}"
        )

    use_compile = bool(cfg.compile and device.type == "cuda" and hasattr(torch, "compile"))
    if use_compile:
        exec_model: Any = torch.compile(model, mode="default")
        exec_model_after: Any = torch.compile(model.forward_afterstate, mode="default")
        exec_ema_target: Any = torch.compile(ema_target_net, mode="default")
        exec_ema_target_after: Any = torch.compile(ema_target_net.forward_afterstate, mode="default")
        exec_ema_policy: Any = torch.compile(ema_policy_net, mode="default")
    else:
        exec_model = model
        exec_model_after = model.forward_afterstate
        exec_ema_target = ema_target_net
        exec_ema_target_after = ema_target_net.forward_afterstate
        exec_ema_policy = ema_policy_net

    use_pin = device.type == "cuda"
    eval_chunk = 8192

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

    init_mode_mix = (
        cfg.phase_b_mode_mix
        if (phase_b_switched or global_step >= cfg.phase_b_switch_steps)
        else cfg.phase_a_mode_mix
    )
    if global_step >= cfg.phase_b_switch_steps:
        phase_b_switched = True

    env = fliptoons_py.VecEnvV4(
        num_envs=cfg.num_envs,
        seed=cfg.seed + start_update * 1009,
        mode_mix=init_mode_mix,
        player_mix=cfg.player_mix,
        structural_only=structural_only,
        m_flips_indep=cfg.m_flips_indep,
        m_flips_coupled=cfg.m_flips_coupled,
        num_threads=cfg.num_threads,
    )
    out = env.reset()

    E = cfg.num_envs
    T = cfg.num_steps

    env_tier = np.zeros(E, dtype=np.int32)
    env_hero_seat = np.zeros(E, dtype=np.int32)
    env_opp_id = np.full(E, -1, dtype=np.int32)

    # Single-Point Exploring Starts per-env state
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
        if tier == FourTierPoolV4.TIER_MIRROR and np_rng.random() < cfg.exploring_start_prob:
            env_es_active[i] = True
            env_es_target_step[i] = int(np_rng.integers(0, cfg.es_max_step + 1))
        else:
            env_es_active[i] = False
            env_es_target_step[i] = -1

    for i in range(E):
        assign_env_episode(i, int(out["num_players"][i]))

    # Pre-allocated decision rollout buffers (pinned host memory when on CUDA)
    t_seat_cards, b_seat_cards = _alloc_host_buf((T, E, MAX_PLAYERS, 4, CARD_BINS_V4), torch.uint8, use_pin)
    t_seat_scalars, b_seat_scalars = _alloc_host_buf((T, E, MAX_PLAYERS, F_SEAT_SCALARS_V4), torch.float32, use_pin)
    t_mkt_cards, b_mkt_cards = _alloc_host_buf((T, E, MARKET_SLOTS_V4), torch.uint8, use_pin)
    t_mkt_mask, b_mkt_mask = _alloc_host_buf((T, E, MARKET_SLOTS_V4), torch.uint8, use_pin)
    t_mkt_scalars, b_mkt_scalars = _alloc_host_buf((T, E, MARKET_SLOTS_V4, F_MKT_SCALARS_V4), torch.float32, use_pin)
    t_unseen_cards, b_unseen_cards = _alloc_host_buf((T, E, CARD_BINS_V4), torch.uint8, use_pin)
    t_global_scalars, b_global_scalars = _alloc_host_buf((T, E, F_GLOBAL_SCALARS_V4), torch.float32, use_pin)
    t_obs_dismiss, b_obs_dismiss = _alloc_host_buf((T, E, CARD_BINS_V4, F_DISMISS_V4), torch.float32, use_pin)
    t_active_seats, b_active_seats = _alloc_host_buf((T, E), torch.uint8, use_pin)

    t_seat_mask, b_seat_mask = _alloc_host_buf((T, E, MAX_PLAYERS), torch.bool, use_pin)
    t_action_mask, b_action_mask = _alloc_host_buf((T, E, NUM_ACTIONS_V4), torch.bool, use_pin)
    t_subphase, b_subphase = _alloc_host_buf((T, E), torch.int32, use_pin)
    b_active_seat = np.zeros((T, E), dtype=np.int32)
    b_num_players = np.zeros((T, E), dtype=np.int32)
    b_env_mode = np.zeros((T, E), dtype=np.int32)
    b_actions = np.zeros((T, E), dtype=np.int64)
    b_log_probs = np.zeros((T, E), dtype=np.float32)
    b_v_dec = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    b_v_ema = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    b_done = np.zeros((T, E), dtype=bool)
    b_p_vec = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    b_next_flip_fame = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    b_same_turn = np.zeros((T, E), dtype=bool)
    b_hidden_reveal = np.zeros((T, E), dtype=bool)
    b_flip_occ = np.zeros((T, E), dtype=bool)
    b_step_round = np.zeros((T, E), dtype=np.int32)
    b_term_round = np.zeros((T, E), dtype=np.int32)
    b_is_mirror = np.zeros((T, E), dtype=bool)
    b_is_hero_step = np.zeros((T, E), dtype=bool)
    b_es_masked = np.zeros((T, E), dtype=bool)
    b_final_margin = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)

    # Pre-allocated afterstate rollout buffers (100% of episodes for aux_flip_moments + aux_next_flip_pmf)
    b_after_valid = np.zeros((T, E), dtype=bool)
    b_after_first_player = np.zeros((T, E), dtype=np.int32)
    b_after_seat_cards = np.zeros((T, E, MAX_PLAYERS, 4, CARD_BINS_V4), dtype=np.uint8)
    b_after_seat_scalars = np.zeros((T, E, MAX_PLAYERS, F_SEAT_SCALARS_V4), dtype=np.float32)
    b_after_mkt_cards = np.zeros((T, E, MARKET_SLOTS_V4), dtype=np.uint8)
    b_after_mkt_mask = np.zeros((T, E, MARKET_SLOTS_V4), dtype=np.uint8)
    b_after_mkt_scalars = np.zeros((T, E, MARKET_SLOTS_V4, F_MKT_SCALARS_V4), dtype=np.float32)
    b_after_unseen_cards = np.zeros((T, E, CARD_BINS_V4), dtype=np.uint8)
    b_after_global_scalars = np.zeros((T, E, F_GLOBAL_SCALARS_V4), dtype=np.float32)
    b_after_active_seats = np.zeros((T, E), dtype=np.uint8)
    b_after_seat_mask = np.zeros((T, E, MAX_PLAYERS), dtype=bool)
    b_after_flip_moments = np.zeros((T, E, MAX_PLAYERS, 4), dtype=np.float32)
    b_after_next_flip_pmf = np.zeros((T, E, MAX_PLAYERS, AUX_NEXT_FLIP_BINS_V4), dtype=np.float32)

    last_pfsp_save_step = global_step
    last_ckpt_save_step = global_step
    last_milestone_step = global_step
    start_time = time.perf_counter()
    history: List[Dict[str, Any]] = []
    wall_stopped = False

    def save_all_checkpoints(upd_idx: int, export_milestone: bool = False) -> None:
        save_v4_checkpoint(
            out_dir / "latest.pt",
            model,
            ema_target_net,
            ema_policy_net,
            optimizer,
            scaler,
            pool,
            cfg,
            upd_idx,
            global_step,
            total_episodes,
            phase_b_switched,
            np_rng,
        )
        export_ftn4_file(model, out_dir / "latest.bin")
        if export_milestone:
            milestones_dir.mkdir(parents=True, exist_ok=True)
            export_ftn4_file(model, milestones_dir / f"v4_step_{global_step:09d}.bin")

    for update in range(start_update + 1, num_updates + 1):
        # Phase A -> Phase B mode curriculum switch at 20M steps
        if not phase_b_switched and global_step >= cfg.phase_b_switch_steps:
            env.set_mode_mix(*cfg.phase_b_mode_mix)
            phase_b_switched = True
            print(f"Switched VecEnvV4 to Phase B mode_mix={cfg.phase_b_mode_mix} at step={global_step}")

        cur_lr = compute_wsd_lr_v4(
            base_lr=cfg.lr,
            step=global_step,
            schedule_steps=schedule_steps,
            warmup_frac=cfg.warmup_frac,
            decay_mode=cfg.decay_mode,
            cooldown_steps=cfg.cooldown_steps,
            min_lr_frac=cfg.min_lr_frac,
        )
        optimizer.param_groups[0]["lr"] = cur_lr
        cur_lambda_flip = compute_lambda_flip(
            global_step,
            start=cfg.lambda_flip_start,
            end=cfg.lambda_flip_end,
            anneal_steps=cfg.lambda_flip_anneal_steps,
        )
        pool.sync_slots(np_rng, rotate=True)

        model.eval()
        ema_target_net.eval()
        ema_policy_net.eval()

        # 1. Rollout collection
        for t in range(T):
            b_seat_cards[t] = out["seat_cards"]
            b_seat_scalars[t] = out["seat_scalars"]
            b_mkt_cards[t] = out["mkt_cards"]
            b_mkt_mask[t] = out["mkt_mask"]
            b_mkt_scalars[t] = out["mkt_scalars"]
            b_unseen_cards[t] = out["unseen_cards"]
            b_global_scalars[t] = out["global_scalars"]
            b_obs_dismiss[t] = out["obs_dismiss"]
            b_active_seats[t] = out["active_seats"]

            b_seat_mask[t] = out["seat_mask"]
            b_action_mask[t] = out["action_mask"]
            b_subphase[t] = out["subphase"]
            b_active_seat[t] = out["active_seat"]
            b_num_players[t] = out["num_players"]
            b_env_mode[t] = out["env_mode"]
            b_step_round[t] = curr_round

            is_mirror = env_tier == FourTierPoolV4.TIER_MIRROR
            b_is_mirror[t] = is_mirror
            is_hero = is_mirror | (out["active_seat"] == env_hero_seat)
            b_is_hero_step[t] = is_hero

            es_is_le = env_es_active & (env_ep_step <= env_es_target_step)
            es_is_perturb = env_es_active & (env_ep_step == env_es_target_step)
            b_es_masked[t] = es_is_le

            with torch.no_grad():
                obs_t = {
                    "seat_cards": t_seat_cards[t].to(device, non_blocking=use_pin),
                    "seat_scalars": t_seat_scalars[t].to(device, non_blocking=use_pin),
                    "mkt_cards": t_mkt_cards[t].to(device, non_blocking=use_pin),
                    "mkt_mask": t_mkt_mask[t].to(device, non_blocking=use_pin),
                    "mkt_scalars": t_mkt_scalars[t].to(device, non_blocking=use_pin),
                    "unseen_cards": t_unseen_cards[t].to(device, non_blocking=use_pin),
                    "global_scalars": t_global_scalars[t].to(device, non_blocking=use_pin),
                    "obs_dismiss": t_obs_dismiss[t].to(device, non_blocking=use_pin),
                    "active_seats": t_active_seats[t].to(device, non_blocking=use_pin),
                }
                t_sp = t_subphase[t].to(device, non_blocking=use_pin)
                t_am = t_action_mask[t].to(device, non_blocking=use_pin)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    res = exec_model(obs_t, subphase=t_sp)

                dist = PolicyValueNetV4.masked_categorical(res["logits"], t_am)
                actions_t = dist.sample()
                log_probs_t = dist.log_prob(actions_t)

                # Apply Single-Point Exploring Starts perturbation on t == t*
                if np.any(es_is_perturb):
                    p_idx = torch.as_tensor(np.nonzero(es_is_perturb)[0], dtype=torch.long, device=device)
                    actions_t[p_idx] = sample_perturbed_action(
                        res["logits"][p_idx],
                        t_am[p_idx],
                        top_k=cfg.es_top_k,
                        tau=cfg.es_tau,
                    )

                # Override actions on opponent-controlled steps
                opp_mask = ~is_hero
                mcev_indices: List[int] = []
                if np.any(opp_mask):
                    opp_indices = np.nonzero(opp_mask)[0]
                    by_key: Dict[Tuple[int, int], List[int]] = {}
                    for idx_e in opp_indices:
                        t_k = int(env_tier[idx_e])
                        if t_k == FourTierPoolV4.TIER_EXT_MCEV:
                            mcev_indices.append(int(idx_e))
                        else:
                            key = (t_k, int(env_opp_id[idx_e]))
                            by_key.setdefault(key, []).append(int(idx_e))

                    for (tier_k, opp_id_k), idxs in by_key.items():
                        opp_model = pool.get_model(tier_k, opp_id_k)
                        if opp_model is None:
                            continue
                        idx_t = torch.as_tensor(idxs, dtype=torch.long, device=device)
                        sub_obs = _slice_obs_dict(obs_t, idx_t)
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                            o_out = opp_model(sub_obs, subphase=t_sp[idx_t], policy_only=True)
                        actions_t[idx_t] = PolicyValueNetV4.masked_categorical(
                            o_out["logits"], t_am[idx_t]
                        ).sample()

                actions_np = actions_t.cpu().numpy()
                log_probs_np = log_probs_t.float().cpu().numpy()
                v_dec_np = res["v_dec"].float().cpu().numpy()

            # Tier-3 Native Rust Randomized-Personality McEvBot (zero GPU cost)
            if mcev_indices:
                idx_arr = np.asarray(mcev_indices, dtype=np.int64)
                actions_np[idx_arr] = env.select_mc_ev_actions(idx_arr)

            b_actions[t] = actions_np
            b_log_probs[t] = log_probs_np
            b_v_dec[t] = v_dec_np

            out = env.step(actions_np)
            global_step += E
            env_ep_step += 1

            done_t = out["done"].copy()
            b_done[t] = done_t
            b_p_vec[t] = out["p_vec"]
            b_next_flip_fame[t] = out["next_flip_fame"]
            b_same_turn[t] = out["same_turn_next"]
            b_hidden_reveal[t] = out["hidden_reveal_occurred"]
            b_flip_occ[t] = out["flip_occurred"]
            b_term_round[t] = out["round_number"]
            b_final_margin[t] = out["final_fame_margin"]

            # Pre-Flip afterstate buffers: sparse copy on valid indices only (~16% of rows)
            av_t = out["after_valid"]
            b_after_valid[t] = av_t
            if np.any(av_t):
                av_idx = np.nonzero(av_t)[0]
                b_after_first_player[t, av_idx] = out["after_first_player"][av_idx]
                b_after_seat_cards[t, av_idx] = out["after_seat_cards"][av_idx]
                b_after_seat_scalars[t, av_idx] = out["after_seat_scalars"][av_idx]
                b_after_mkt_cards[t, av_idx] = out["after_mkt_cards"][av_idx]
                b_after_mkt_mask[t, av_idx] = out["after_mkt_mask"][av_idx]
                b_after_mkt_scalars[t, av_idx] = out["after_mkt_scalars"][av_idx]
                b_after_unseen_cards[t, av_idx] = out["after_unseen_cards"][av_idx]
                b_after_global_scalars[t, av_idx] = out["after_global_scalars"][av_idx]
                b_after_active_seats[t, av_idx] = out["after_active_seats"][av_idx]
                b_after_seat_mask[t, av_idx] = out["after_seat_mask"][av_idx]
                b_after_flip_moments[t, av_idx] = out["after_flip_moments"][av_idx]
                b_after_next_flip_pmf[t, av_idx] = out["after_next_flip_pmf"][av_idx]

            curr_round = np.rint(out["global_scalars"][:, GLOBAL_ROUND_IDX_V4] * 10.0).astype(np.int32)

            if np.any(done_t):
                done_envs = np.nonzero(done_t)[0]
                total_episodes += len(done_envs)
                for idx_e in done_envs:
                    if env_tier[idx_e] != FourTierPoolV4.TIER_MIRROR:
                        pool.release_episode(
                            tier=int(env_tier[idx_e]),
                            opp_id=int(env_opp_id[idx_e]),
                            hero_win_prob=float(out["p_vec"][idx_e, env_hero_seat[idx_e]]),
                            num_players=int(b_num_players[t, idx_e]),
                            rng=np_rng,
                        )
                    assign_env_episode(int(idx_e), int(out["num_players"][idx_e]))

        # Flatten decision observation buffers [T, E, ...] -> [B, ...] on device ONCE
        f_obs = {
            "seat_cards": t_seat_cards.view(batch_size, MAX_PLAYERS, 4, CARD_BINS_V4).to(
                device, non_blocking=use_pin
            ),
            "seat_scalars": t_seat_scalars.view(batch_size, MAX_PLAYERS, F_SEAT_SCALARS_V4).to(
                device, non_blocking=use_pin
            ),
            "mkt_cards": t_mkt_cards.view(batch_size, MARKET_SLOTS_V4).to(device, non_blocking=use_pin),
            "mkt_mask": t_mkt_mask.view(batch_size, MARKET_SLOTS_V4).to(device, non_blocking=use_pin),
            "mkt_scalars": t_mkt_scalars.view(batch_size, MARKET_SLOTS_V4, F_MKT_SCALARS_V4).to(
                device, non_blocking=use_pin
            ),
            "unseen_cards": t_unseen_cards.view(batch_size, CARD_BINS_V4).to(device, non_blocking=use_pin),
            "global_scalars": t_global_scalars.view(batch_size, F_GLOBAL_SCALARS_V4).to(
                device, non_blocking=use_pin
            ),
            "obs_dismiss": t_obs_dismiss.view(batch_size, CARD_BINS_V4, F_DISMISS_V4).to(
                device, non_blocking=use_pin
            ),
            "active_seats": t_active_seats.view(batch_size).to(device, non_blocking=use_pin),
        }
        f_seat_mask = t_seat_mask.view(batch_size, MAX_PLAYERS).to(device, non_blocking=use_pin)
        f_action_mask = t_action_mask.view(batch_size, NUM_ACTIONS_V4).to(device, non_blocking=use_pin)
        f_subphase = t_subphase.view(batch_size).to(device, non_blocking=use_pin)

        # Compact valid afterstate observation tensors to device ONCE (reused for GAE + PPO)
        after_all_idx = np.nonzero(b_after_valid.reshape(batch_size))[0]
        num_after_all = int(after_all_idx.size)
        if num_after_all > 0:
            a_sc = _to_device(
                b_after_seat_cards.reshape(batch_size, MAX_PLAYERS, 4, CARD_BINS_V4)[after_all_idx],
                device,
                use_pin,
            )
            a_ss = _to_device(
                b_after_seat_scalars.reshape(batch_size, MAX_PLAYERS, F_SEAT_SCALARS_V4)[after_all_idx],
                device,
                use_pin,
            )
            a_mc = _to_device(
                b_after_mkt_cards.reshape(batch_size, MARKET_SLOTS_V4)[after_all_idx],
                device,
                use_pin,
            )
            a_mm = _to_device(
                b_after_mkt_mask.reshape(batch_size, MARKET_SLOTS_V4)[after_all_idx],
                device,
                use_pin,
            )
            a_ms = _to_device(
                b_after_mkt_scalars.reshape(batch_size, MARKET_SLOTS_V4, F_MKT_SCALARS_V4)[after_all_idx],
                device,
                use_pin,
            )
            a_uc = _to_device(
                b_after_unseen_cards.reshape(batch_size, CARD_BINS_V4)[after_all_idx],
                device,
                use_pin,
            )
            a_gs = _to_device(
                b_after_global_scalars.reshape(batch_size, F_GLOBAL_SCALARS_V4)[after_all_idx],
                device,
                use_pin,
            )
            a_as = _to_device(
                b_after_active_seats.reshape(batch_size)[after_all_idx],
                device,
                use_pin,
            )

        # Batched post-rollout passes:
        #   1. ema_target_net rollout v_dec (1-2 large batches instead of T small rollout calls)
        #   2. Bootstrap next_v_dec / next_v_ema at T
        #   3. ema_target_net.forward_afterstate over valid afterstates
        #   4. Precompute ema_policy_net logits ONCE per update (instead of 4x across PPO epochs)
        with torch.no_grad():
            v_ema_chunks: List[torch.Tensor] = []
            ema_logits_chunks: List[torch.Tensor] = []
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                for c_start in range(0, batch_size, eval_chunk):
                    c_end = min(c_start + eval_chunk, batch_size)
                    c_obs = _slice_obs_range(f_obs, c_start, c_end)
                    c_sp = f_subphase[c_start:c_end]
                    v_ema_chunks.append(exec_ema_target(c_obs, subphase=c_sp, value_only=True)["v_dec"].float())
                    ema_logits_chunks.append(
                        exec_ema_policy(c_obs, subphase=c_sp, policy_only=True)["logits"].float()
                    )
            b_v_ema = torch.cat(v_ema_chunks, dim=0).cpu().numpy().reshape(T, E, MAX_PLAYERS)
            f_ema_logits = torch.cat(ema_logits_chunks, dim=0)

            obs_n = {
                "seat_cards": _to_device(out["seat_cards"], device, use_pin),
                "seat_scalars": _to_device(out["seat_scalars"], device, use_pin),
                "mkt_cards": _to_device(out["mkt_cards"], device, use_pin),
                "mkt_mask": _to_device(out["mkt_mask"], device, use_pin),
                "mkt_scalars": _to_device(out["mkt_scalars"], device, use_pin),
                "unseen_cards": _to_device(out["unseen_cards"], device, use_pin),
                "global_scalars": _to_device(out["global_scalars"], device, use_pin),
                "obs_dismiss": _to_device(out["obs_dismiss"], device, use_pin),
                "active_seats": _to_device(out["active_seats"], device, use_pin),
            }
            t_sp_n = _to_device(out["subphase"], device, use_pin)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                next_v_dec = exec_model(obs_n, subphase=t_sp_n, value_only=True)["v_dec"].float().cpu().numpy()
                next_v_ema = exec_ema_target(obs_n, subphase=t_sp_n, value_only=True)["v_dec"].float().cpu().numpy()

            # 1 post-rollout forward_afterstate pass over all valid afterstates
            v_after_ema_abs: Optional[np.ndarray] = None
            if cfg.use_afterstate_gae and num_after_all > 0:
                v_after_ema_abs = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
                v_aft_chunks: List[torch.Tensor] = []
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    for c_start in range(0, num_after_all, eval_chunk):
                        c_end = min(c_start + eval_chunk, num_after_all)
                        v_aft_chunks.append(
                            exec_ema_target_after(
                                a_sc[c_start:c_end],
                                a_ss[c_start:c_end],
                                a_mc[c_start:c_end],
                                a_mm[c_start:c_end],
                                a_ms[c_start:c_end],
                                a_uc[c_start:c_end],
                                a_gs[c_start:c_end],
                                a_as[c_start:c_end],
                                return_aux=False,
                            )["v_after"].float()
                        )
                v_aft_canon = torch.cat(v_aft_chunks, dim=0).cpu().numpy()
                # Un-rotate from first_player-canonical frame back to absolute seat order
                a_fp_flat = b_after_first_player.reshape(batch_size)[after_all_idx]
                a_np_flat = b_num_players.reshape(batch_size)[after_all_idx]
                v_aft_abs_flat = rotate_rel_to_abs(v_aft_canon, a_fp_flat, a_np_flat)
                v_after_ema_abs.reshape(batch_size, MAX_PLAYERS)[after_all_idx] = v_aft_abs_flat

        # 2. Credit assignment & targets
        v_weights = compute_horse_substep_weights(b_subphase, b_same_turn, b_done)
        adv_raw, v_targets_rel, v_targets_abs = compute_v4_gae_and_targets(
            v_dec_rel=b_v_dec,
            next_v_dec_rel=next_v_dec,
            v_ema_rel=b_v_ema,
            next_v_ema_rel=next_v_ema,
            v_after_ema_abs=v_after_ema_abs,
            after_valid=b_after_valid,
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
            lambda_flip=cur_lambda_flip,
            lambda_round=cfg.lambda_round,
            td_mix=cfg.td_mix,
            use_afterstate_gae=cfg.use_afterstate_gae,
        )

        # Strict masking: is_hero_train for policy, is_mirror_train for V_dec/V_after/episode-aux
        is_hero_train = b_is_hero_step & (~b_es_masked)
        is_mirror_train = b_is_mirror & (~b_es_masked)

        # Per-(mode, N) advantage normalization
        adv_norm = normalize_advantages_per_mode_and_n(
            adv_raw, b_env_mode, b_num_players, v_weights, valid_mask=is_hero_train
        )

        aux_rem_rounds, aux_rem_bucket, final_fame_abs, final_fame_rel, aux_margin_rel, ep_valid = (
            backfill_v4_episode_aux(
                done=b_done,
                step_round=b_step_round,
                term_round=b_term_round,
                final_mean_fame_abs=b_next_flip_fame,
                final_fame_margin_abs=b_final_margin,
                active_seat=b_active_seat,
                num_players=b_num_players,
            )
        )

        # Transfer computed targets/masks to device ONCE
        f_step_round = _to_device(b_step_round.reshape(batch_size), device, use_pin)
        f_actions = _to_device(b_actions.reshape(batch_size), device, use_pin)
        f_old_logp = _to_device(b_log_probs.reshape(batch_size), device, use_pin)
        f_adv = _to_device(adv_norm.reshape(batch_size), device, use_pin)
        f_v_targets_rel = _to_device(v_targets_rel.reshape(batch_size, MAX_PLAYERS), device, use_pin)
        f_v_weights = _to_device(v_weights.reshape(batch_size), device, use_pin)
        f_is_mirror_train = _to_device(is_mirror_train.reshape(batch_size), device, use_pin)
        f_is_hero_train = _to_device(is_hero_train.reshape(batch_size), device, use_pin)
        f_aux_rem = _to_device((aux_rem_rounds / 10.0).reshape(batch_size), device, use_pin)
        f_ep_mirror_valid = _to_device((ep_valid & is_mirror_train).reshape(batch_size), device, use_pin)
        f_aux_final_fame = _to_device(final_fame_rel.reshape(batch_size, MAX_PLAYERS), device, use_pin)
        f_aux_margin = _to_device(aux_margin_rel.reshape(batch_size, MAX_PLAYERS), device, use_pin)

        # Compact ALL valid afterstate targets (observations a_sc..a_as already on device)
        if num_after_all > 0:
            a_fp_sel = b_after_first_player.reshape(batch_size)[after_all_idx]
            a_np_sel = b_num_players.reshape(batch_size)[after_all_idx]

            # Rotate all afterstate targets from absolute seat order into first_player-canonical frame
            a_vt_canon_np = rotate_abs_to_rel(
                v_targets_abs.reshape(batch_size, MAX_PLAYERS)[after_all_idx], a_fp_sel, a_np_sel
            )
            a_ff_canon_np = rotate_abs_to_rel(
                final_fame_abs.reshape(batch_size, MAX_PLAYERS)[after_all_idx], a_fp_sel, a_np_sel
            )
            # Rotate moments [N_a, 8, 4] and next_flip_pmf [N_a, 8, 25] along seat dim
            mom_abs_sel = b_after_flip_moments.reshape(batch_size, MAX_PLAYERS, 4)[after_all_idx]
            pmf_abs_sel = b_after_next_flip_pmf.reshape(
                batch_size, MAX_PLAYERS, AUX_NEXT_FLIP_BINS_V4
            )[after_all_idx]
            mom_canon_np = np.zeros_like(mom_abs_sel)
            pmf_canon_np = np.zeros_like(pmf_abs_sel)
            for k_s in range(MAX_PLAYERS):
                v_k = k_s < a_np_sel
                if not np.any(v_k):
                    continue
                abs_s = (a_fp_sel[v_k] + k_s) % a_np_sel[v_k]
                mom_canon_np[v_k, k_s] = mom_abs_sel[v_k, abs_s]
                pmf_canon_np[v_k, k_s] = pmf_abs_sel[v_k, abs_s]

            a_sm = _to_device(
                b_after_seat_mask.reshape(batch_size, MAX_PLAYERS)[after_all_idx], device, use_pin
            )
            a_vt_canon = _to_device(a_vt_canon_np, device, use_pin)
            a_ff_canon = _to_device(a_ff_canon_np, device, use_pin)
            a_mom_canon = _to_device(mom_canon_np, device, use_pin)
            a_pmf_canon = _to_device(pmf_canon_np, device, use_pin)
            a_is_mirror_train = _to_device(
                is_mirror_train.reshape(batch_size)[after_all_idx], device, use_pin
            )
            a_ep_mirror_valid = _to_device(
                (ep_valid & is_mirror_train).reshape(batch_size)[after_all_idx], device, use_pin
            )
            a_rem_bucket = _to_device(
                aux_rem_bucket.reshape(batch_size)[after_all_idx], device, use_pin
            )
            a_ones = torch.ones(num_after_all, dtype=torch.float32, device=device)
            a_true = torch.ones(num_after_all, dtype=torch.bool, device=device)

        # 3. PPO minibatch updates
        model.train()
        mb_size = min(cfg.minibatch_size, batch_size)
        inds = np.arange(batch_size)
        num_mbs_per_epoch = max(1, math.ceil(batch_size / mb_size))
        after_mb_size = max(1, math.ceil(num_after_all / num_mbs_per_epoch)) if num_after_all > 0 else 0

        acc_pg = torch.zeros((), device=device)
        acc_v_dec = torch.zeros((), device=device)
        acc_v_after = torch.zeros((), device=device)
        acc_horizon = torch.zeros((), device=device)
        acc_aux = torch.zeros((), device=device)
        acc_ent = torch.zeros((), device=device)
        acc_ent_hinge = torch.zeros((), device=device)
        acc_kl_ema = torch.zeros((), device=device)
        acc_approx_kl = torch.zeros((), device=device)
        acc_clip = torch.zeros((), device=device)
        all_finite = torch.tensor(True, device=device)
        mb_count = 0

        for _ in range(cfg.update_epochs):
            np_rng.shuffle(inds)
            inds_t = torch.from_numpy(inds).to(device, non_blocking=True)
            if num_after_all > 0:
                a_inds = np.arange(num_after_all)
                np_rng.shuffle(a_inds)
                a_inds_t = torch.from_numpy(a_inds).to(device, non_blocking=True)

            for mb_idx, start in enumerate(range(0, batch_size, mb_size)):
                mb_t = inds_t[start : start + mb_size]

                mb_obs = _slice_obs_dict(f_obs, mb_t)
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
                mb_ep_mir = f_ep_mirror_valid[mb_t]
                mb_afame = f_aux_final_fame[mb_t]
                mb_amarg = f_aux_margin[mb_t]

                mb_ema_logits = f_ema_logits[mb_t]

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    fwd = exec_model(mb_obs, subphase=mb_sp, return_aux=True)
                    mb_dist = PolicyValueNetV4.masked_categorical(fwd["logits"], mb_am)
                    mb_log_prob = mb_dist.log_prob(mb_act)
                    mb_entropy = mb_dist.entropy()

                    pg_loss, ent_loss, approx_kl, clipfrac = compute_masked_ppo_policy_loss(
                        mb_log_prob, mb_old_lp, mb_adv, mb_entropy, mb_hero, cfg.clip_coef
                    )
                    v_dec_loss = compute_v_vec_ce_loss(
                        fwd["v_dec_log_probs"], mb_vt, mb_sm, mb_vw, mb_mir
                    )
                    kl_ema_loss = compute_kl_to_ema_loss(
                        fwd["logits"], mb_ema_logits, mb_am, mb_hero
                    )
                    ent_hinge_loss = compute_entropy_floor_hinge_loss(
                        mb_entropy,
                        mb_am,
                        mb_rnd,
                        mb_hero,
                        early_floor=cfg.ent_floor_early,
                        late_floor=cfg.ent_floor_late,
                        early_max_round=cfg.ent_early_max_round,
                    )

                    # Decision-state aux losses (strictly masked by is_mirror_train & ep_valid)
                    ar_f = mb_ep_mir.to(torch.float32)
                    ar_denom = ar_f.sum()
                    aux_rem_loss = torch.where(
                        ar_denom > 0.0,
                        (
                            F.huber_loss(
                                fwd["aux_rem_rounds"].squeeze(-1),
                                mb_arem,
                                reduction="none",
                                delta=0.5,
                            )
                            * ar_f
                        ).sum()
                        / ar_denom.clamp(min=1e-8),
                        torch.zeros_like(ar_denom),
                    )
                    ep_seat_mask = mb_sm & mb_ep_mir.unsqueeze(-1)
                    aux_final_fame_loss = compute_hl_gauss_ce_loss(
                        fwd["aux_final_fame_dist"],
                        mb_afame,
                        ep_seat_mask,
                        num_bins=AUX_FINAL_FAME_BINS_V4,
                        vmin=0.0,
                        vmax=60.0,
                        sigma=cfg.hl_gauss_sigma,
                    )
                    aux_margin_loss = compute_hl_gauss_ce_loss(
                        fwd["aux_margin"],
                        mb_amarg,
                        ep_seat_mask,
                        num_bins=AUX_MARGIN_BINS_V4,
                        vmin=-25.0,
                        vmax=25.0,
                        sigma=cfg.hl_gauss_sigma,
                    )

                    # Afterstate fast path:
                    # - V_after (+ F7 Horizon-Mixture) strictly masked by is_mirror_train
                    # - aux_flip_moments + aux_next_flip_pmf UNMASKED on 100% of valid afterstates
                    v_after_loss = torch.zeros((), device=device)
                    horizon_pi_loss = torch.zeros((), device=device)
                    horizon_pmf_loss = torch.zeros((), device=device)
                    aux_flip_loss = torch.zeros((), device=device)
                    aux_next_pmf_loss = torch.zeros((), device=device)

                    if num_after_all > 0:
                        a_start = mb_idx * after_mb_size
                        if a_start < num_after_all:
                            a_sl = a_inds_t[a_start : a_start + after_mb_size]
                            n_sl = a_sl.numel()
                            a_fwd = exec_model_after(
                                a_sc[a_sl],
                                a_ss[a_sl],
                                a_mc[a_sl],
                                a_mm[a_sl],
                                a_ms[a_sl],
                                a_uc[a_sl],
                                a_gs[a_sl],
                                a_as[a_sl],
                                return_aux=True,
                            )
                            v_after_loss = compute_v_vec_ce_loss(
                                a_fwd["v_after_log_probs"],
                                a_vt_canon[a_sl],
                                a_sm[a_sl],
                                a_ones[:n_sl],
                                a_is_mirror_train[a_sl],
                            )
                            if cfg.use_horizon_mixture:
                                horizon_pi_loss, horizon_pmf_loss = compute_horizon_mixture_losses(
                                    pi_logits=a_fwd["v_after_pi_logits"],
                                    pmf_logits=a_fwd["v_after_pmf_logits"],
                                    rem_bucket=a_rem_bucket[a_sl],
                                    final_fame_canon=a_ff_canon[a_sl],
                                    seat_mask=a_sm[a_sl],
                                    valid_mask=a_ep_mirror_valid[a_sl],
                                    sigma=cfg.hl_gauss_sigma,
                                )

                            # 100%-episode unmasked flip physics supervision
                            aux_flip_loss = compute_after_flip_moments_loss(
                                a_fwd["aux_flip_moments"],
                                a_mom_canon[a_sl],
                                a_sm[a_sl],
                                a_true[:n_sl],
                            )
                            aux_next_pmf_loss = compute_soft_pmf_ce_loss(
                                a_fwd["aux_next_flip_pmf"],
                                a_pmf_canon[a_sl],
                                a_sm[a_sl],
                            )

                    loss = (
                        pg_loss
                        - cfg.ent_coef * ent_loss
                        + cfg.ent_floor_coef * ent_hinge_loss
                        + cfg.beta_kl * kl_ema_loss
                        + cfg.vf_dec_coef * v_dec_loss
                        + cfg.vf_after_coef * v_after_loss
                        + cfg.horizon_pi_coef * horizon_pi_loss
                        + cfg.horizon_pmf_coef * horizon_pmf_loss
                        + cfg.aux_flip_coef * aux_flip_loss
                        + cfg.aux_next_pmf_coef * aux_next_pmf_loss
                        + cfg.aux_final_fame_coef * aux_final_fame_loss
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
                    acc_horizon = acc_horizon + (horizon_pi_loss + horizon_pmf_loss).detach()
                    acc_aux = (
                        acc_aux
                        + (
                            aux_flip_loss
                            + aux_next_pmf_loss
                            + aux_final_fame_loss
                            + aux_rem_loss
                            + aux_margin_loss
                        ).detach()
                    )
                    acc_ent = acc_ent + ent_loss.detach()
                    acc_ent_hinge = acc_ent_hinge + ent_hinge_loss.detach()
                    acc_kl_ema = acc_kl_ema + kl_ema_loss.detach()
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
            "elapsed_sec": round(elapsed, 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "lambda_flip": round(cur_lambda_flip, 4),
            "phase": "B" if phase_b_switched else "A",
            "pg_loss": float(acc_pg.item() * inv_mb),
            "v_dec_ce": float(acc_v_dec.item() * inv_mb),
            "v_after_ce": float(acc_v_after.item() * inv_mb),
            "horizon_loss": float(acc_horizon.item() * inv_mb),
            "aux_loss": float(acc_aux.item() * inv_mb),
            "entropy": float(acc_ent.item() * inv_mb),
            "ent_hinge": float(acc_ent_hinge.item() * inv_mb),
            "kl_ema": float(acc_kl_ema.item() * inv_mb),
            "approx_kl": float(acc_approx_kl.item() * inv_mb),
            "clipfrac": float(acc_clip.item() * inv_mb),
            "recent_pool": len(pool.recent_pool),
            "anchor_pool": len(pool.anchor_pool),
            "ext_mcev_wr": round(float(pool.ext_mcev_stats["norm_wr"]), 4),
            "ext_anchor_wr": round(float(pool.ext_anchor_stats["norm_wr"]), 4),
            "after_samples": num_after_all,
            "es_masked_frac": round(float(b_es_masked.mean()), 4),
        }
        history.append(rec)

        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        if update % cfg.log_interval == 0 or update == num_updates:
            print(
                f"upd {update:5d}/{num_updates} | step {global_step:9d} | sps {sps:7.0f} | "
                f"ep {total_episodes:6d} | ph {rec['phase']} | v_dec {rec['v_dec_ce']:.4f} | "
                f"v_aft {rec['v_after_ce']:.4f} | aux {rec['aux_loss']:.4f} | "
                f"ent {rec['entropy']:.3f} | mcev_wr {rec['ext_mcev_wr']:.3f} | "
                f"pool {len(pool.recent_pool)}/{len(pool.anchor_pool)}"
            )

        need_milestone = (global_step - last_milestone_step) >= cfg.milestone_interval_steps
        hit_wall = cfg.max_wall_sec > 0.0 and elapsed >= cfg.max_wall_sec
        need_ckpt = (
            (global_step - last_ckpt_save_step >= cfg.save_interval_steps)
            or need_milestone
            or hit_wall
            or update == num_updates
        )
        if need_ckpt:
            save_all_checkpoints(update, export_milestone=need_milestone or update == num_updates)
            last_ckpt_save_step = global_step
            if need_milestone:
                last_milestone_step = global_step

        if hit_wall:
            wall_stopped = True
            print(
                f"Reached --max-wall-sec={cfg.max_wall_sec:.0f}s (elapsed={elapsed:.1f}s) "
                f"at step={global_step}; saved resumable checkpoint and exiting cleanly."
            )
            break

    return {
        "final_step": global_step,
        "total_episodes": total_episodes,
        "elapsed_sec": time.perf_counter() - start_time,
        "wall_stopped": wall_stopped,
        "latest_pt": str(out_dir / "latest.pt"),
        "latest_bin": str(out_dir / "latest.bin"),
        "history": history,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1 PPO trainer for FlipToons FTN4 (Multi-Mode S1/S2/Combined)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-steps", "--rollout-steps", dest="num_steps", type=int, default=64)
    p.add_argument("--total-steps", type=int, default=250_000_000)
    p.add_argument("--m-flips-indep", type=int, default=128)
    p.add_argument("--m-flips-coupled", type=int, default=64)
    p.add_argument("--num-threads", type=int, default=None)

    p.add_argument("--phase-a-mode-mix", type=float, nargs=3, default=[0.40, 0.35, 0.25])
    p.add_argument("--phase-b-mode-mix", type=float, nargs=3, default=[0.50, 0.30, 0.20])
    p.add_argument("--phase-b-switch-steps", type=int, default=20_000_000)
    p.add_argument("--player-mix", type=float, nargs=3, default=[0.45, 0.30, 0.25])

    # Wave 1 F4 + F7 arm switches & model scale
    p.add_argument("--model-scale", type=str, default="base", choices=["base", "large"])
    p.add_argument("--feature-mode", type=str, default="full", choices=["structural", "full"])
    p.add_argument("--use-horizon-mixture", "--f7-horizon-mixture", dest="use_horizon_mixture", action="store_true")
    p.add_argument("--use-afterstate-gae", action=argparse.BooleanOptionalAction, default=True)

    # WSD LR schedule
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--decay-mode", type=str, default="hold", choices=["hold", "cooldown"])
    p.add_argument("--cooldown-steps", type=int, default=35_000_000)
    p.add_argument("--min-lr-frac", type=float, default=0.05)
    p.add_argument("--lr-schedule-steps", type=int, default=None)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=1024)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--compile", action="store_true")

    # Anti-collapse & loss weights
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--ent-floor-coef", type=float, default=0.10)
    p.add_argument("--ent-floor-early", type=float, default=0.12)
    p.add_argument("--ent-floor-late", type=float, default=0.06)
    p.add_argument("--beta-kl", type=float, default=0.02)

    p.add_argument("--vf-dec-coef", type=float, default=0.5)
    p.add_argument("--vf-after-coef", type=float, default=0.5)
    p.add_argument("--horizon-pi-coef", type=float, default=0.10)
    p.add_argument("--horizon-pmf-coef", type=float, default=0.15)
    p.add_argument("--aux-flip-coef", type=float, default=0.10)
    p.add_argument("--aux-next-pmf-coef", type=float, default=0.10)
    p.add_argument("--aux-final-fame-coef", type=float, default=0.10)
    p.add_argument("--aux-rem-coef", type=float, default=0.05)
    p.add_argument("--aux-margin-coef", type=float, default=0.10)

    # GAE / TD / EMA
    p.add_argument("--lambda-gae", type=float, default=0.93)
    p.add_argument("--lambda-flip-start", type=float, default=0.85)
    p.add_argument("--lambda-flip-end", type=float, default=0.45)
    p.add_argument("--lambda-flip-anneal-steps", type=int, default=30_000_000)
    p.add_argument("--lambda-round", type=float, default=0.85)
    p.add_argument("--td-mix", type=float, default=0.5)
    p.add_argument("--ema-target-decay", type=float, default=0.999)
    p.add_argument("--ema-policy-decay", type=float, default=0.995)

    # Exploring Starts
    p.add_argument("--exploring-start-prob", type=float, default=0.15)
    p.add_argument("--es-max-step", type=int, default=15)
    p.add_argument("--es-top-k", type=int, default=5)
    p.add_argument("--es-tau", type=float, default=1.5)

    # 4-Tier PFSP Pool
    p.add_argument("--mirror-prob", type=float, default=0.57)
    p.add_argument("--recent-prob", type=float, default=0.20)
    p.add_argument("--anchor-prob", type=float, default=0.13)
    p.add_argument("--external-prob", type=float, default=0.10)
    p.add_argument("--recent-max-size", type=int, default=16)
    p.add_argument("--anchor-max-size", type=int, default=24)
    p.add_argument("--pfsp-active-k", type=int, default=4)
    p.add_argument("--pfsp-save-interval-steps", type=int, default=500_000)
    p.add_argument("--external-anchor-bin", type=str, default=None)

    # Checkpointing & wall-clock guard
    p.add_argument("--output-dir", type=str, default=".scratch/v4_stage1")
    p.add_argument("--save-interval-steps", type=int, default=2_000_000)
    p.add_argument("--milestone-interval-steps", type=int, default=10_000_000)
    p.add_argument("--max-wall-sec", type=float, default=39600.0)
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = PPOv4Config(
        seed=args.seed,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        total_steps=args.total_steps,
        m_flips_indep=args.m_flips_indep,
        m_flips_coupled=args.m_flips_coupled,
        num_threads=args.num_threads,
        phase_a_mode_mix=tuple(args.phase_a_mode_mix),
        phase_b_mode_mix=tuple(args.phase_b_mode_mix),
        phase_b_switch_steps=args.phase_b_switch_steps,
        player_mix=tuple(args.player_mix),
        model_scale=args.model_scale,
        feature_mode=args.feature_mode,
        use_horizon_mixture=args.use_horizon_mixture,
        use_afterstate_gae=args.use_afterstate_gae,
        lr=args.lr,
        warmup_frac=args.warmup_frac,
        decay_mode=args.decay_mode,
        cooldown_steps=args.cooldown_steps,
        min_lr_frac=args.min_lr_frac,
        lr_schedule_steps=args.lr_schedule_steps,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        clip_coef=args.clip_coef,
        max_grad_norm=args.max_grad_norm,
        use_amp=not args.no_amp,
        compile=args.compile,
        ent_coef=args.ent_coef,
        ent_floor_coef=args.ent_floor_coef,
        ent_floor_early=args.ent_floor_early,
        ent_floor_late=args.ent_floor_late,
        beta_kl=args.beta_kl,
        vf_dec_coef=args.vf_dec_coef,
        vf_after_coef=args.vf_after_coef,
        horizon_pi_coef=args.horizon_pi_coef,
        horizon_pmf_coef=args.horizon_pmf_coef,
        aux_flip_coef=args.aux_flip_coef,
        aux_next_pmf_coef=args.aux_next_pmf_coef,
        aux_final_fame_coef=args.aux_final_fame_coef,
        aux_rem_coef=args.aux_rem_coef,
        aux_margin_coef=args.aux_margin_coef,
        lambda_gae=args.lambda_gae,
        lambda_flip_start=args.lambda_flip_start,
        lambda_flip_end=args.lambda_flip_end,
        lambda_flip_anneal_steps=args.lambda_flip_anneal_steps,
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
        external_prob=args.external_prob,
        recent_max_size=args.recent_max_size,
        anchor_max_size=args.anchor_max_size,
        pfsp_active_k=args.pfsp_active_k,
        pfsp_save_interval_steps=args.pfsp_save_interval_steps,
        external_anchor_bin=args.external_anchor_bin,
        output_dir=args.output_dir,
        save_interval_steps=args.save_interval_steps,
        milestone_interval_steps=args.milestone_interval_steps,
        max_wall_sec=args.max_wall_sec,
        log_interval=args.log_interval,
        resume=args.resume,
        device=args.device,
    )
    train(cfg)


if __name__ == "__main__":
    main()
