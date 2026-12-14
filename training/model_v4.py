from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import (
    LN_EPS,
    MAX_PLAYERS,
    NUM_RL_SUBPHASES,
    SUBPHASE_ALLIGATOR_DISMISS,
    SUBPHASE_BUTTERFLY_DISMISS,
    SUBPHASE_CROW_HIRE,
    SUBPHASE_HORSE_MARKET_CYCLE,
    SUBPHASE_MARKET_ACTION,
    SUBPHASE_PANTHER_DISMISS,
    SUBPHASE_PIG_PLACEMENT,
    SUBPHASE_RACCOON_CARD,
    SUBPHASE_RACCOON_PILE,
    SUBPHASE_SKUNK_DISMISS,
)

# Core FTN4 constants (matching ftn4-wire-contract.md)
CARD_BINS_V4 = 60
EMPTY_CARD_ID_V4 = 60
MARKET_SLOTS_V4 = 7
NUM_ACTIONS_V4 = 147

ACT_MARKET_START_V4 = 0
ACT_GRID_TARGET_START_V4 = 7
ACT_RACCOON_CARD_START_V4 = 67
ACT_PIG_START_V4 = 127
ACT_PIG_TOON_DECK_V4 = 135
ACT_RACCOON_PILE_START_V4 = 136
ACT_HORSE_KEEP_V4 = 144
ACT_HORSE_DISCARD_V4 = 145
ACT_PASS_V4 = 146

D_CARD_V4 = 48
D_TOK_V4 = 64
ATTN_LAYERS_V4 = 2
ATTN_HEADS_V4 = 4
D_HEAD_V4 = D_TOK_V4 // ATTN_HEADS_V4  # 16
FFN_DIM_V4 = 128
D_TRUNK_V4 = 256
RES_BLOCKS_V4 = 4
D_V_V4 = 64
MODE_DIM_V4 = 8
FILM_HID_V4 = 16

F_SEAT_SCALARS_V4 = 32
F_MKT_SCALARS_V4 = 16
F_GLOBAL_SCALARS_V4 = 48
F_DISMISS_V4 = 4
STATIC_CARD_PROPS_DIM_V4 = 14

SEAT_IN_DIM_V4 = 5 * D_CARD_V4 + F_SEAT_SCALARS_V4  # 272
MKT_IN_DIM_V4 = D_CARD_V4 + F_MKT_SCALARS_V4  # 64
TRUNK_IN_DIM_V4 = 5 * D_TOK_V4 + D_CARD_V4 + F_GLOBAL_SCALARS_V4  # 416

# Indices into global_scalars [B, 48]
GLOB_IDX_FINAL_FLIP = 6
GLOB_IDX_IS_AFTERSTATE = 7
GLOB_IDX_SUBPHASE_START = 12
MODE_SCALAR_INDICES_V4: Tuple[int, ...] = (1, 2, 3, 4, 6, 8, 9, 10)

# Horizon-Mixture PMF constants (arch_variant == 1)
HORIZON_MODES_V4 = 3
HORIZON_PMF_BINS_V4 = 32
HORIZON_PMF_VMIN_V4 = 0.0
HORIZON_PMF_VMAX_V4 = 62.0
HORIZON_PMF_BIN_WIDTH_V4 = 2.0

# Training-only auxiliary head bins
AUX_NEXT_FLIP_BINS_V4 = 25  # [0..50]
AUX_FINAL_FAME_BINS_V4 = 25  # [0..60]
AUX_MARGIN_BINS_V4 = 25  # [-25..+25]

INACTIVE_LOGIT_V4 = -1.0e9
INV_SQRT_48 = 1.0 / math.sqrt(float(D_CARD_V4))
INV_SQRT_64 = 1.0 / math.sqrt(float(D_TOK_V4))
INV_SQRT_16 = 1.0 / math.sqrt(float(D_HEAD_V4))

# Exact parameter counts matching ftn4-wire-contract.md §4 (base scale)
# (includes scalar bias on v_dec_out and v_after_out per §4 item 6)
EXPECTED_V4_PARAMS_VAR0 = 879_856
EXPECTED_V4_PARAMS_VAR1 = 886_867

FTN4_SCALE_PRESETS: Dict[str, Dict[str, int]] = {
    "base": {
        "d_card": D_CARD_V4,
        "d_tok": D_TOK_V4,
        "attn_layers": ATTN_LAYERS_V4,
        "attn_heads": ATTN_HEADS_V4,
        "ffn_dim": FFN_DIM_V4,
        "d_trunk": D_TRUNK_V4,
        "res_blocks": RES_BLOCKS_V4,
        "d_v": D_V_V4,
    },
    "large": {
        "d_card": 64,
        "d_tok": 96,
        "attn_layers": 3,
        "attn_heads": 6,
        "ffn_dim": 256,
        "d_trunk": 384,
        "res_blocks": 6,
        "d_v": 96,
    },
}


def ftn4_config_for_scale(model_scale: str = "base") -> Dict[str, int]:
    if model_scale not in FTN4_SCALE_PRESETS:
        raise ValueError(
            f"Unsupported FTN4 model_scale {model_scale!r} (expected one of {sorted(FTN4_SCALE_PRESETS)})"
        )
    return dict(FTN4_SCALE_PRESETS[model_scale])


def validate_ftn4_dims(
    *,
    d_card: int,
    d_tok: int,
    attn_layers: int,
    attn_heads: int,
    ffn_dim: int,
    d_trunk: int,
    res_blocks: int,
    d_v: int,
) -> None:
    for name, val in (
        ("d_card", d_card),
        ("d_tok", d_tok),
        ("ffn_dim", ffn_dim),
        ("d_trunk", d_trunk),
        ("d_v", d_v),
    ):
        if val <= 0 or val % 4 != 0:
            raise ValueError(f"FTN4 {name} must be a positive multiple of 4, got {val}")
    if attn_layers <= 0 or attn_layers > 0xFFFF:
        raise ValueError(f"FTN4 attn_layers out of range: {attn_layers}")
    if attn_heads <= 0 or attn_heads > 0xFFFF:
        raise ValueError(f"FTN4 attn_heads out of range: {attn_heads}")
    if d_tok % attn_heads != 0:
        raise ValueError(f"FTN4 d_tok ({d_tok}) must be divisible by attn_heads ({attn_heads})")
    if res_blocks < 0 or res_blocks > 0xFFFF:
        raise ValueError(f"FTN4 res_blocks out of range: {res_blocks}")
    if d_v > 0xFFFF:
        raise ValueError(f"FTN4 d_v out of u16 range: {d_v}")


def expected_ftn4_param_count(
    arch_variant: int = 0,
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
    if arch_variant not in (0, 1):
        raise ValueError(f"Unsupported FTN4 arch_variant: {arch_variant}")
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
    seat_in = 5 * d_card + F_SEAT_SCALARS_V4
    mkt_in = d_card + F_MKT_SCALARS_V4
    trunk_in = 5 * d_tok + d_card + F_GLOBAL_SCALARS_V4

    p_card = CARD_BINS_V4 * d_card + 4 * d_card + d_card
    p_seat = (seat_in * d_tok + d_tok) + 2 * d_tok + (d_tok * d_tok + d_tok) + 2 * d_tok + MAX_PLAYERS * d_tok
    p_mkt = (mkt_in * d_tok + d_tok) + 2 * d_tok + (d_tok * d_tok + d_tok) + 2 * d_tok + MARKET_SLOTS_V4 * d_tok
    p_attn_layer = (
        2 * d_tok
        + (d_tok * (3 * d_tok) + 3 * d_tok)
        + (d_tok * d_tok + d_tok)
        + 2 * d_tok
        + (d_tok * ffn_dim + ffn_dim)
        + (ffn_dim * d_tok + d_tok)
    )
    p_attn = attn_layers * p_attn_layer
    p_res_blk = 2 * d_trunk + (d_trunk * d_trunk + d_trunk) * 2
    p_trunk = (
        (trunk_in * d_trunk + d_trunk)
        + (MODE_DIM_V4 * FILM_HID_V4 + FILM_HID_V4)
        + (FILM_HID_V4 * (2 * d_trunk) + 2 * d_trunk)
        + res_blocks * p_res_blk
        + 2 * d_trunk
    )
    p_v_dec = (d_tok * d_v) + (d_trunk * d_v + d_v) + (d_v + 1)
    if arch_variant == 0:
        p_v_after = (d_tok * d_v) + (d_trunk * d_v + d_v) + (d_v + 1)
    else:
        pmf_out = HORIZON_MODES_V4 * HORIZON_PMF_BINS_V4
        p_v_after = (
            (d_tok * d_v)
            + (d_trunk * d_v + d_v)
            + (d_v * pmf_out + pmf_out)
            + (d_v + 1)
            + (d_trunk * HORIZON_MODES_V4 + HORIZON_MODES_V4)
        )
    p_pol = (
        (d_trunk * d_tok + d_tok)
        + MARKET_SLOTS_V4
        + (d_trunk * d_tok + d_tok)
        + MARKET_SLOTS_V4
        + (d_trunk * d_card + d_card)
        + CARD_BINS_V4
        + (d_trunk * F_DISMISS_V4 + F_DISMISS_V4)
        + (d_trunk * d_card + d_card)
        + CARD_BINS_V4
        + (d_trunk * d_tok + d_tok)
        + (d_trunk + 1)
        + (d_trunk * d_tok + d_tok)
        + (d_trunk * 2 + 2)
        + (d_trunk + 1)
    )
    return p_card + p_seat + p_mkt + p_attn + p_trunk + p_v_dec + p_v_after + p_pol


def infer_ftn4_dims_from_state_dict(
    state_dict: Dict[str, torch.Tensor],
    default_attn_heads: Optional[int] = None,
) -> Dict[str, int]:
    """Infer dynamic FTN4 architecture dims from a PyTorch state_dict."""
    d_card = int(state_dict["card_id_emb"].shape[1])
    d_tok = int(state_dict["seat_order_emb"].shape[1])
    attn_layers = sum(
        1 for k in state_dict if k.startswith("attn_blocks.") and k.endswith(".attn_o.weight")
    )
    ffn_dim = int(state_dict["attn_blocks.0.ffn_fc1.weight"].shape[0])
    d_trunk = int(state_dict["trunk_in_fc.weight"].shape[0])
    res_blocks = sum(
        1 for k in state_dict if k.startswith("res_blocks.") and k.endswith(".fc1.weight")
    )
    d_v = int(state_dict["v_dec_ws.weight"].shape[0])
    if default_attn_heads is not None and d_tok % default_attn_heads == 0:
        attn_heads = int(default_attn_heads)
    elif d_tok % 16 == 0:
        attn_heads = d_tok // 16
    else:
        attn_heads = ATTN_HEADS_V4
    return {
        "d_card": d_card,
        "d_tok": d_tok,
        "attn_layers": attn_layers,
        "attn_heads": attn_heads,
        "ffn_dim": ffn_dim,
        "d_trunk": d_trunk,
        "res_blocks": res_blocks,
        "d_v": d_v,
    }


InferenceTensorEntry = Tuple[str, torch.Tensor]


def hl_gauss_targets(
    values: torch.Tensor,
    num_bins: int,
    vmin: float,
    vmax: float,
    sigma: float,
) -> torch.Tensor:
    """Convert scalar targets in [vmin, vmax] to normalized HL-Gauss histogram probabilities."""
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
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def compute_hl_gauss_ce_loss(
    logits: torch.Tensor,
    target_values: torch.Tensor,
    mask: torch.Tensor,
    num_bins: int,
    vmin: float,
    vmax: float,
    sigma: float,
) -> torch.Tensor:
    """Masked HL-Gauss cross-entropy loss over arbitrary leading dimensions."""
    probs = hl_gauss_targets(target_values, num_bins=num_bins, vmin=vmin, vmax=vmax, sigma=sigma)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    ce = -(probs * log_probs).sum(dim=-1)
    m = mask.to(ce.dtype)
    denom = m.sum()
    return torch.where(denom > 0.0, (ce * m).sum() / denom.clamp(min=1e-8), torch.zeros_like(denom))


# 4-point Gauss-Legendre nodes and weights on [0, 1] (exact for degree <= 7, i.e. n_seats <= 8)
_GL4_SQRT_30 = math.sqrt(30.0)
_GL4_R1 = 0.5 * math.sqrt((3.0 + 2.0 * math.sqrt(6.0 / 5.0)) / 7.0)
_GL4_R2 = 0.5 * math.sqrt((3.0 - 2.0 * math.sqrt(6.0 / 5.0)) / 7.0)
_GL4_X: Tuple[float, ...] = (0.5 - _GL4_R1, 0.5 - _GL4_R2, 0.5 + _GL4_R2, 0.5 + _GL4_R1)
_GL4_W: Tuple[float, ...] = (
    (18.0 - _GL4_SQRT_30) / 72.0,
    (18.0 + _GL4_SQRT_30) / 72.0,
    (18.0 + _GL4_SQRT_30) / 72.0,
    (18.0 - _GL4_SQRT_30) / 72.0,
)
_GL4_DEVICE_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_gl_rule(n_seats: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if n_seats <= 8:
        cached = _GL4_DEVICE_CACHE.get(device)
        if cached is None:
            x_q = torch.tensor(_GL4_X, dtype=torch.float32, device=device)
            w_q = torch.tensor(_GL4_W, dtype=torch.float32, device=device)
            cached = (x_q, w_q)
            _GL4_DEVICE_CACHE[device] = cached
        return cached
    import numpy as np

    n_quad = (n_seats + 1) // 2
    gx, gw = np.polynomial.legendre.leggauss(n_quad)
    return (
        torch.tensor(0.5 * (gx + 1.0), dtype=torch.float32, device=device),
        torch.tensor(0.5 * gw, dtype=torch.float32, device=device),
    )


def compute_exact_tie_splitting_win_probs(
    pmf: torch.Tensor,
    seat_mask_bool: torch.Tensor,
) -> torch.Tensor:
    """
    Exact differentiable tie-splitting win probability from per-seat discrete PMFs.

    Uses the generating-function identity:
        sum_{t=0}^{S-1} (1/(t+1)) [x^t] prod_{j!=s} (c_j + p_j x)
        = integral_0^1 prod_{j!=s} (c_j + p_j x) dx
    evaluated exactly via ceil(S/2)-point Gauss-Legendre quadrature (4 points for S<=8)
    and division-free prefix/suffix products (exact zero-safe gradients).

    Args:
        pmf: [B, 8, K, 32] normalized probability distributions over score bins.
        seat_mask_bool: [B, 8] active seat mask.

    Returns:
        p_win_mode: [B, K, 8] exact win probability per mode and seat (0 for inactive seats).
    """
    bsz, n_seats, n_modes, _ = pmf.shape
    p = pmf.float().transpose(0, 1).contiguous()  # [S, B, K, M]
    active = seat_mask_bool.t()[:, :, None, None]  # [S, B, 1, 1]
    p_act = torch.where(active, p, torch.zeros_like(p))
    if n_seats == 1:
        return p_act.sum(dim=-1).permute(1, 2, 0).contiguous()

    # Strict CDF: c[..., b] = P(score < b); inactive seats contribute multiplicative identity (c=1, p=0)
    c = F.pad(torch.cumsum(p[..., :-1], dim=-1), (1, 0))
    c_act = torch.where(active, c, torch.ones_like(c))

    x_q, w_q = _get_gl_rule(n_seats, p.device)
    f = c_act.unsqueeze(-1) + p_act.unsqueeze(-1) * x_q  # [S, B, K, M, Q]
    f_list = f.unbind(0)

    # Prefix/suffix leave-one-out products along seat dim without division
    left: List[Optional[torch.Tensor]] = [None] * n_seats
    left[1] = f_list[0]
    for s in range(2, n_seats):
        prev_l = left[s - 1]
        assert prev_l is not None
        left[s] = prev_l * f_list[s - 1]

    right: List[Optional[torch.Tensor]] = [None] * n_seats
    right[n_seats - 2] = f_list[n_seats - 1]
    for s in range(n_seats - 3, -1, -1):
        next_r = right[s + 1]
        assert next_r is not None
        right[s] = next_r * f_list[s + 1]

    r0 = right[0]
    l_last = left[n_seats - 1]
    assert r0 is not None and l_last is not None
    loo_list: List[torch.Tensor] = [r0]
    for s in range(1, n_seats - 1):
        ls = left[s]
        rs = right[s]
        assert ls is not None and rs is not None
        loo_list.append(ls * rs)
    loo_list.append(l_last)

    loo = torch.stack(loo_list, dim=0)  # [S, B, K, M, Q]
    tie_factor = torch.matmul(loo, w_q)  # [S, B, K, M]
    return (p_act * tie_factor).sum(dim=-1).permute(1, 2, 0).contiguous()  # [B, K, S]


class JointAttnBlockV4(nn.Module):
    """Pre-LN multi-head Joint Seat-Market Attention + SiLU FFN."""

    def __init__(
        self,
        d_tok: int = D_TOK_V4,
        attn_heads: int = ATTN_HEADS_V4,
        ffn_dim: int = FFN_DIM_V4,
    ) -> None:
        super().__init__()
        if d_tok % attn_heads != 0:
            raise ValueError(f"d_tok ({d_tok}) must be divisible by attn_heads ({attn_heads})")
        self.d_tok = int(d_tok)
        self.attn_heads = int(attn_heads)
        self.d_head = self.d_tok // self.attn_heads
        self.inv_sqrt_d_head = 1.0 / math.sqrt(float(self.d_head))
        self.attn_ln = nn.LayerNorm(self.d_tok, eps=LN_EPS)
        self.attn_qkv = nn.Linear(self.d_tok, self.d_tok * 3, bias=True)
        self.attn_o = nn.Linear(self.d_tok, self.d_tok, bias=True)
        self.ffn_ln = nn.LayerNorm(self.d_tok, eps=LN_EPS)
        self.ffn_fc1 = nn.Linear(self.d_tok, int(ffn_dim), bias=True)
        self.ffn_fc2 = nn.Linear(int(ffn_dim), self.d_tok, bias=True)

    def forward(self, x: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        u = self.attn_ln(x)
        qkv = self.attn_qkv(u)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.attn_heads, self.d_head).transpose(1, 2)
        k = k.view(bsz, seq_len, self.attn_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.attn_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.inv_sqrt_d_head
        key_mask = tok_mask[:, None, None, :]
        scores = scores.float().masked_fill(~key_mask, float("-inf"))
        attn_w = torch.softmax(scores, dim=-1)
        attn_w = torch.where(key_mask, attn_w, torch.zeros_like(attn_w)).to(v.dtype)

        ctx = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_tok)
        x = x + self.attn_o(ctx)
        x = x + self.ffn_fc2(F.silu(self.ffn_fc1(self.ffn_ln(x))))
        return x


class ResBlockV4(nn.Module):
    """Pre-LN Residual MLP Block (256 -> 256 -> 256) with SiLU activation."""

    def __init__(self, dim: int = D_TRUNK_V4) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=LN_EPS)
        self.fc1 = nn.Linear(dim, dim, bias=True)
        self.fc2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.ln(x))))


class PolicyValueNetV4(nn.Module):
    """FTN4 Policy-Value network matching ftn4-wire-contract.md byte-for-byte."""

    def __init__(
        self,
        use_horizon_mixture: bool = False,
        static_card_props: Optional[torch.Tensor] = None,
        model_scale: str = "base",
        *,
        d_card: Optional[int] = None,
        d_tok: Optional[int] = None,
        attn_layers: Optional[int] = None,
        attn_heads: Optional[int] = None,
        ffn_dim: Optional[int] = None,
        d_trunk: Optional[int] = None,
        res_blocks: Optional[int] = None,
        d_v: Optional[int] = None,
    ) -> None:
        super().__init__()
        preset = ftn4_config_for_scale(model_scale)
        self.model_scale = str(model_scale)
        self.d_card = int(preset["d_card"] if d_card is None else d_card)
        self.d_tok = int(preset["d_tok"] if d_tok is None else d_tok)
        self.attn_layers = int(preset["attn_layers"] if attn_layers is None else attn_layers)
        self.attn_heads = int(preset["attn_heads"] if attn_heads is None else attn_heads)
        self.ffn_dim = int(preset["ffn_dim"] if ffn_dim is None else ffn_dim)
        self.d_trunk = int(preset["d_trunk"] if d_trunk is None else d_trunk)
        self.num_res_blocks = int(preset["res_blocks"] if res_blocks is None else res_blocks)
        self.d_v = int(preset["d_v"] if d_v is None else d_v)

        validate_ftn4_dims(
            d_card=self.d_card,
            d_tok=self.d_tok,
            attn_layers=self.attn_layers,
            attn_heads=self.attn_heads,
            ffn_dim=self.ffn_dim,
            d_trunk=self.d_trunk,
            res_blocks=self.num_res_blocks,
            d_v=self.d_v,
        )
        self.d_head = self.d_tok // self.attn_heads
        self.seat_in_dim = 5 * self.d_card + F_SEAT_SCALARS_V4
        self.mkt_in_dim = self.d_card + F_MKT_SCALARS_V4
        self.trunk_in_dim = 5 * self.d_tok + self.d_card + F_GLOBAL_SCALARS_V4
        self.inv_sqrt_d_card = 1.0 / math.sqrt(float(self.d_card))
        self.inv_sqrt_d_tok = 1.0 / math.sqrt(float(self.d_tok))

        self.use_horizon_mixture = bool(use_horizon_mixture)
        self.arch_variant = 1 if self.use_horizon_mixture else 0

        # 1. CardEmbed + PMA-1
        self.card_id_emb = nn.Parameter(torch.zeros(CARD_BINS_V4, self.d_card))
        if static_card_props is not None:
            props = torch.as_tensor(static_card_props, dtype=torch.float32)
            if props.shape != (CARD_BINS_V4, STATIC_CARD_PROPS_DIM_V4):
                raise ValueError(
                    f"static_card_props shape must be {(CARD_BINS_V4, STATIC_CARD_PROPS_DIM_V4)}, got {tuple(props.shape)}"
                )
            self.register_buffer("static_card_props", props.clone())
            self.prop_proj: Optional[nn.Linear] = nn.Linear(STATIC_CARD_PROPS_DIM_V4, self.d_card, bias=True)
        else:
            self.register_buffer("static_card_props", None)
            self.prop_proj = None

        self.count_emb = nn.Parameter(torch.zeros(4, self.d_card))
        self.pma_q = nn.Parameter(torch.zeros(self.d_card))

        # 2. SeatEncoder + seat_order_emb [8, d_tok]
        self.seat_fc1 = nn.Linear(self.seat_in_dim, self.d_tok, bias=True)
        self.seat_ln1 = nn.LayerNorm(self.d_tok, eps=LN_EPS)
        self.seat_fc2 = nn.Linear(self.d_tok, self.d_tok, bias=True)
        self.seat_ln2 = nn.LayerNorm(self.d_tok, eps=LN_EPS)
        self.seat_order_emb = nn.Parameter(torch.zeros(MAX_PLAYERS, self.d_tok))

        # 3. MarketEncoder + mkt_slot_emb [7, d_tok]
        self.mkt_fc1 = nn.Linear(self.mkt_in_dim, self.d_tok, bias=True)
        self.mkt_ln1 = nn.LayerNorm(self.d_tok, eps=LN_EPS)
        self.mkt_fc2 = nn.Linear(self.d_tok, self.d_tok, bias=True)
        self.mkt_ln2 = nn.LayerNorm(self.d_tok, eps=LN_EPS)
        self.mkt_slot_emb = nn.Parameter(torch.zeros(MARKET_SLOTS_V4, self.d_tok))

        # 4. Joint Masked Attention
        self.attn_blocks = nn.ModuleList(
            [
                JointAttnBlockV4(d_tok=self.d_tok, attn_heads=self.attn_heads, ffn_dim=self.ffn_dim)
                for _ in range(self.attn_layers)
            ]
        )

        # 5. Trunk + Single FiLM + Pre-LN ResBlocks + trunk_ln
        self.trunk_in_fc = nn.Linear(self.trunk_in_dim, self.d_trunk, bias=True)
        self.film_fc1 = nn.Linear(MODE_DIM_V4, FILM_HID_V4, bias=True)
        self.film_fc2 = nn.Linear(FILM_HID_V4, self.d_trunk * 2, bias=True)
        self.res_blocks = nn.ModuleList([ResBlockV4(self.d_trunk) for _ in range(self.num_res_blocks)])
        self.trunk_ln = nn.LayerNorm(self.d_trunk, eps=LN_EPS)

        # 6. Dual Equivariant Value Heads (v_dec, v_after)
        self.v_dec_ws = nn.Linear(self.d_tok, self.d_v, bias=False)
        self.v_dec_wc = nn.Linear(self.d_trunk, self.d_v, bias=True)
        self.v_dec_out = nn.Linear(self.d_v, 1, bias=True)

        self.v_after_ws = nn.Linear(self.d_tok, self.d_v, bias=False)
        self.v_after_wc = nn.Linear(self.d_trunk, self.d_v, bias=True)
        if self.use_horizon_mixture:
            self.v_after_out: Optional[nn.Linear] = None
            self.v_after_pmf: Optional[nn.Linear] = nn.Linear(
                self.d_v, HORIZON_MODES_V4 * HORIZON_PMF_BINS_V4, bias=True
            )
            self.v_after_res: Optional[nn.Linear] = nn.Linear(self.d_v, 1, bias=True)
            self.v_after_pi: Optional[nn.Linear] = nn.Linear(self.d_trunk, HORIZON_MODES_V4, bias=True)
        else:
            self.v_after_out = nn.Linear(self.d_v, 1, bias=True)
            self.v_after_pmf = None
            self.v_after_res = None
            self.v_after_pi = None

        # 7. Policy Heads + Dismiss Hook (147 actions)
        self.q_mkt = nn.Linear(self.d_trunk, self.d_tok, bias=True)
        self.b_mkt = nn.Parameter(torch.zeros(MARKET_SLOTS_V4))
        self.q_crow = nn.Linear(self.d_trunk, self.d_tok, bias=True)
        self.b_crow = nn.Parameter(torch.zeros(MARKET_SLOTS_V4))
        self.q_grid = nn.Linear(self.d_trunk, self.d_card, bias=True)
        self.b_grid = nn.Parameter(torch.zeros(CARD_BINS_V4))
        self.w_dis = nn.Linear(self.d_trunk, F_DISMISS_V4, bias=True)
        self.q_racc_card = nn.Linear(self.d_trunk, self.d_card, bias=True)
        self.b_racc_card = nn.Parameter(torch.zeros(CARD_BINS_V4))
        self.q_pig = nn.Linear(self.d_trunk, self.d_tok, bias=True)
        self.head_pig_toon = nn.Linear(self.d_trunk, 1, bias=True)
        self.q_racc_pile = nn.Linear(self.d_trunk, self.d_tok, bias=True)
        self.head_horse = nn.Linear(self.d_trunk, 2, bias=True)
        self.head_pass = nn.Linear(self.d_trunk, 1, bias=True)

        # 8. Training-Only Auxiliary Heads (stripped at FTN4 export)
        self.aux_flip_fc1 = nn.Linear(self.d_tok + self.d_trunk, 64, bias=True)
        self.aux_flip_out = nn.Linear(64, 4, bias=True)
        self.aux_next_flip_fc1 = nn.Linear(self.d_tok + self.d_trunk, 64, bias=True)
        self.aux_next_flip_out = nn.Linear(64, AUX_NEXT_FLIP_BINS_V4, bias=True)
        self.aux_final_fame_fc1 = nn.Linear(self.d_tok + self.d_trunk, 64, bias=True)
        self.aux_final_fame_out = nn.Linear(64, AUX_FINAL_FAME_BINS_V4, bias=True)
        self.aux_margin_fc1 = nn.Linear(self.d_tok + self.d_trunk, 64, bias=True)
        self.aux_margin_out = nn.Linear(64, AUX_MARGIN_BINS_V4, bias=True)
        self.aux_rem_fc1 = nn.Linear(self.d_trunk, 64, bias=True)
        self.aux_rem_out = nn.Linear(64, 1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.normal_(self.card_id_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.count_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.pma_q, mean=0.0, std=0.02)
        nn.init.normal_(self.seat_order_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.mkt_slot_emb, mean=0.0, std=0.02)

        nn.init.zeros_(self.b_mkt)
        nn.init.zeros_(self.b_crow)
        nn.init.zeros_(self.b_grid)
        nn.init.zeros_(self.b_racc_card)

        # Single FiLM starts as exact identity (gamma=0, beta=0)
        nn.init.zeros_(self.film_fc2.weight)
        nn.init.zeros_(self.film_fc2.bias)

        small_heads: List[nn.Linear] = [
            self.v_dec_out,
            self.q_mkt,
            self.q_crow,
            self.q_grid,
            self.w_dis,
            self.q_racc_card,
            self.q_pig,
            self.head_pig_toon,
            self.q_racc_pile,
            self.head_horse,
            self.head_pass,
        ]
        if self.use_horizon_mixture:
            assert self.v_after_pmf is not None and self.v_after_res is not None and self.v_after_pi is not None
            small_heads.extend([self.v_after_pmf, self.v_after_res, self.v_after_pi])
        else:
            assert self.v_after_out is not None
            small_heads.append(self.v_after_out)

        for head in small_heads:
            nn.init.orthogonal_(head.weight, gain=0.01)

    def fused_card_embed(self) -> torch.Tensor:
        """Return effective [60, 48] card embedding (fusing static_card_props when present)."""
        if self.static_card_props is not None and self.prop_proj is not None:
            return self.card_id_emb + self.prop_proj(self.static_card_props.to(self.card_id_emb.dtype))
        return self.card_id_emb

    def expected_inference_param_count(self) -> int:
        return expected_ftn4_param_count(
            self.arch_variant,
            d_card=self.d_card,
            d_tok=self.d_tok,
            attn_layers=self.attn_layers,
            attn_heads=self.attn_heads,
            ffn_dim=self.ffn_dim,
            d_trunk=self.d_trunk,
            res_blocks=self.num_res_blocks,
            d_v=self.d_v,
        )

    def inference_tensors(self) -> Tuple[InferenceTensorEntry, ...]:
        """Exact ordered (name, tensor) list matching FTN4 f16 binary serialization order."""
        entries: List[InferenceTensorEntry] = [
            ("card_embed", self.fused_card_embed()),
            ("count_emb", self.count_emb),
            ("pma_q", self.pma_q),
            ("seat_fc1.w", self.seat_fc1.weight),
            ("seat_fc1.b", self.seat_fc1.bias),
            ("seat_ln1.g", self.seat_ln1.weight),
            ("seat_ln1.b", self.seat_ln1.bias),
            ("seat_fc2.w", self.seat_fc2.weight),
            ("seat_fc2.b", self.seat_fc2.bias),
            ("seat_ln2.g", self.seat_ln2.weight),
            ("seat_ln2.b", self.seat_ln2.bias),
            ("seat_order_emb", self.seat_order_emb),
            ("mkt_fc1.w", self.mkt_fc1.weight),
            ("mkt_fc1.b", self.mkt_fc1.bias),
            ("mkt_ln1.g", self.mkt_ln1.weight),
            ("mkt_ln1.b", self.mkt_ln1.bias),
            ("mkt_fc2.w", self.mkt_fc2.weight),
            ("mkt_fc2.b", self.mkt_fc2.bias),
            ("mkt_ln2.g", self.mkt_ln2.weight),
            ("mkt_ln2.b", self.mkt_ln2.bias),
            ("mkt_slot_emb", self.mkt_slot_emb),
        ]
        for idx, blk in enumerate(self.attn_blocks):
            entries.extend(
                [
                    (f"attn.{idx}.attn_ln.g", blk.attn_ln.weight),
                    (f"attn.{idx}.attn_ln.b", blk.attn_ln.bias),
                    (f"attn.{idx}.attn_qkv.w", blk.attn_qkv.weight),
                    (f"attn.{idx}.attn_qkv.b", blk.attn_qkv.bias),
                    (f"attn.{idx}.attn_o.w", blk.attn_o.weight),
                    (f"attn.{idx}.attn_o.b", blk.attn_o.bias),
                    (f"attn.{idx}.ffn_ln.g", blk.ffn_ln.weight),
                    (f"attn.{idx}.ffn_ln.b", blk.ffn_ln.bias),
                    (f"attn.{idx}.ffn_fc1.w", blk.ffn_fc1.weight),
                    (f"attn.{idx}.ffn_fc1.b", blk.ffn_fc1.bias),
                    (f"attn.{idx}.ffn_fc2.w", blk.ffn_fc2.weight),
                    (f"attn.{idx}.ffn_fc2.b", blk.ffn_fc2.bias),
                ]
            )
        entries.extend(
            [
                ("trunk_in_fc.w", self.trunk_in_fc.weight),
                ("trunk_in_fc.b", self.trunk_in_fc.bias),
                ("film_fc1.w", self.film_fc1.weight),
                ("film_fc1.b", self.film_fc1.bias),
                ("film_fc2.w", self.film_fc2.weight),
                ("film_fc2.b", self.film_fc2.bias),
            ]
        )
        for idx, rblk in enumerate(self.res_blocks):
            entries.extend(
                [
                    (f"res.{idx}.ln.g", rblk.ln.weight),
                    (f"res.{idx}.ln.b", rblk.ln.bias),
                    (f"res.{idx}.fc1.w", rblk.fc1.weight),
                    (f"res.{idx}.fc1.b", rblk.fc1.bias),
                    (f"res.{idx}.fc2.w", rblk.fc2.weight),
                    (f"res.{idx}.fc2.b", rblk.fc2.bias),
                ]
            )
        entries.extend(
            [
                ("trunk_ln.g", self.trunk_ln.weight),
                ("trunk_ln.b", self.trunk_ln.bias),
                ("v_dec_ws.w", self.v_dec_ws.weight),
                ("v_dec_wc.w", self.v_dec_wc.weight),
                ("v_dec_wc.b", self.v_dec_wc.bias),
                ("v_dec_out.w", self.v_dec_out.weight),
                ("v_dec_out.b", self.v_dec_out.bias),
                ("v_after_ws.w", self.v_after_ws.weight),
                ("v_after_wc.w", self.v_after_wc.weight),
                ("v_after_wc.b", self.v_after_wc.bias),
            ]
        )
        if self.use_horizon_mixture:
            assert self.v_after_pmf is not None and self.v_after_res is not None and self.v_after_pi is not None
            entries.extend(
                [
                    ("v_after_pmf.w", self.v_after_pmf.weight),
                    ("v_after_pmf.b", self.v_after_pmf.bias),
                    ("v_after_res.w", self.v_after_res.weight),
                    ("v_after_res.b", self.v_after_res.bias),
                    ("v_after_pi.w", self.v_after_pi.weight),
                    ("v_after_pi.b", self.v_after_pi.bias),
                ]
            )
        else:
            assert self.v_after_out is not None
            entries.extend(
                [
                    ("v_after_out.w", self.v_after_out.weight),
                    ("v_after_out.b", self.v_after_out.bias),
                ]
            )

        entries.extend(
            [
                ("q_mkt.w", self.q_mkt.weight),
                ("q_mkt.b", self.q_mkt.bias),
                ("b_mkt", self.b_mkt),
                ("q_crow.w", self.q_crow.weight),
                ("q_crow.b", self.q_crow.bias),
                ("b_crow", self.b_crow),
                ("q_grid.w", self.q_grid.weight),
                ("q_grid.b", self.q_grid.bias),
                ("b_grid", self.b_grid),
                ("w_dis.w", self.w_dis.weight),
                ("w_dis.b", self.w_dis.bias),
                ("q_racc_card.w", self.q_racc_card.weight),
                ("q_racc_card.b", self.q_racc_card.bias),
                ("b_racc_card", self.b_racc_card),
                ("q_pig.w", self.q_pig.weight),
                ("q_pig.b", self.q_pig.bias),
                ("head_pig_toon.w", self.head_pig_toon.weight),
                ("head_pig_toon.b", self.head_pig_toon.bias),
                ("q_racc_pile.w", self.q_racc_pile.weight),
                ("q_racc_pile.b", self.q_racc_pile.bias),
                ("head_horse.w", self.head_horse.weight),
                ("head_horse.b", self.head_horse.bias),
                ("head_pass.w", self.head_pass.weight),
                ("head_pass.b", self.head_pass.bias),
            ]
        )
        return tuple(entries)

    def inference_param_count(self) -> int:
        return sum(t.numel() for _, t in self.inference_tensors())

    def _encode_backbone(
        self,
        seat_cards: torch.Tensor,
        seat_scalars: torch.Tensor,
        mkt_cards: torch.Tensor,
        mkt_mask: torch.Tensor,
        mkt_scalars: torch.Tensor,
        unseen_cards: torch.Tensor,
        global_scalars: torch.Tensor,
        active_seats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = seat_scalars.shape[0]
        dtype = seat_scalars.dtype
        device = seat_scalars.device

        e_card = self.fused_card_embed().to(dtype)  # [60, 48]
        count_emb = self.count_emb.to(dtype)  # [4, 48]
        pma_q = self.pma_q.to(dtype)  # [48]

        seat_idx = torch.arange(MAX_PLAYERS, device=device).unsqueeze(0)
        seat_mask_bool = seat_idx < active_seats.long().unsqueeze(1)  # [B, 8]
        seat_mask_f = seat_mask_bool.unsqueeze(-1).to(dtype)  # [B, 8, 1]

        mkt_mask_bool = mkt_mask.bool()  # [B, 7]
        mkt_mask_f = mkt_mask_bool.unsqueeze(-1).to(dtype)  # [B, 7, 1]

        # 1. Sparse CardEmbed pools per seat
        owned_cnt = seat_cards[:, :, 0, :]  # [B, 8, 60]
        undrawn_cnt = seat_cards[:, :, 1, :].to(dtype)
        dismissed_cnt = seat_cards[:, :, 2, :].to(dtype)
        grid_up_cnt = seat_cards[:, :, 3, :].to(dtype)

        owned_cnt_f = owned_cnt.to(dtype)
        owned_sum_div6 = torch.matmul(owned_cnt_f, e_card) / 6.0  # [B, 8, 48]

        # Exact PMA-1 over unique owned cards (owned_cnt > 0)
        has_card = owned_cnt > 0  # [B, 8, 60]
        cnt_idx = owned_cnt.long().clamp(1, 4) - 1  # [B, 8, 60] in {0, 1, 2, 3}
        q_card = torch.matmul(e_card.float(), pma_q.float())  # [60]
        q_cnt = torch.matmul(count_emb.float(), pma_q.float())  # [4]
        pma_scores = (q_card.view(1, 1, CARD_BINS_V4) + q_cnt[cnt_idx]) * self.inv_sqrt_d_card
        pma_scores = pma_scores.masked_fill(~has_card, float("-inf"))
        pma_w = torch.softmax(pma_scores, dim=-1)
        pma_w = torch.where(has_card, pma_w, torch.zeros_like(pma_w)).to(dtype)

        pma_card_part = torch.matmul(pma_w, e_card)  # [B, 8, 48]
        cnt_weights = torch.zeros((bsz, MAX_PLAYERS, 4), dtype=dtype, device=device)
        cnt_weights.scatter_add_(2, cnt_idx, pma_w)
        pma_cnt_part = torch.matmul(cnt_weights, count_emb)  # [B, 8, 48]
        owned_pma1 = pma_card_part + pma_cnt_part

        undrawn_mean = torch.matmul(undrawn_cnt, e_card) / undrawn_cnt.sum(dim=-1, keepdim=True).clamp(min=1.0)
        dismissed_mean = torch.matmul(dismissed_cnt, e_card) / dismissed_cnt.sum(dim=-1, keepdim=True).clamp(min=1.0)
        grid_up_mean = torch.matmul(grid_up_cnt, e_card) / grid_up_cnt.sum(dim=-1, keepdim=True).clamp(min=1.0)

        seat_in = torch.cat(
            [owned_sum_div6, owned_pma1, undrawn_mean, dismissed_mean, grid_up_mean, seat_scalars],
            dim=-1,
        )  # [B, 8, 272]

        # 2. SeatEncoder + V_after equivariance order-embedding gate
        h_s = F.silu(self.seat_ln1(self.seat_fc1(seat_in)))
        h_s = F.silu(self.seat_ln2(self.seat_fc2(h_s)))

        is_afterstate = global_scalars[:, GLOB_IDX_IS_AFTERSTATE]  # [B]
        final_flip = global_scalars[:, GLOB_IDX_FINAL_FLIP]  # [B]
        zero_order = (is_afterstate > 0.5) & (final_flip > 0.5)
        order_scale = (~zero_order).to(h_s.dtype).view(bsz, 1, 1)
        h_s = (h_s + self.seat_order_emb.to(h_s.dtype).unsqueeze(0) * order_scale) * seat_mask_f

        # 3. MarketEncoder
        e_card_pad = torch.cat(
            [e_card, torch.zeros((1, self.d_card), dtype=dtype, device=device)], dim=0
        )  # [61, 48]
        mkt_ids = mkt_cards.long().clamp(0, EMPTY_CARD_ID_V4)
        e_mkt = e_card_pad[mkt_ids] * mkt_mask_f  # [B, 7, 48]
        mkt_in = torch.cat([e_mkt, mkt_scalars * mkt_mask_f], dim=-1)  # [B, 7, 64]
        h_m = F.silu(self.mkt_ln1(self.mkt_fc1(mkt_in)))
        h_m = F.silu(self.mkt_ln2(self.mkt_fc2(h_m)))
        h_m = (h_m + self.mkt_slot_emb.to(h_m.dtype).unsqueeze(0)) * mkt_mask_f

        # 4. Joint Masked Attention (T = 15 = 8 + 7)
        x = torch.cat([h_s, h_m], dim=1)
        tok_mask = torch.cat([seat_mask_bool, mkt_mask_bool], dim=1)
        for blk in self.attn_blocks:
            x = blk(x, tok_mask)

        h_seat = x[:, :MAX_PLAYERS, :] * seat_mask_f.to(x.dtype)
        h_mkt = x[:, MAX_PLAYERS:, :] * mkt_mask_f.to(x.dtype)

        # 5. Pooling + Trunk + Single FiLM + 4x Pre-LN ResBlocks + trunk_ln
        h_hero_gated = h_seat[:, 0, :] * (1.0 - is_afterstate.to(h_seat.dtype)).unsqueeze(-1)

        seat_count = seat_mask_bool.sum(dim=1, keepdim=True)
        has_seat = seat_count > 0
        mean_active_seats = (h_seat * seat_mask_f.to(h_seat.dtype)).sum(dim=1) / seat_count.clamp(min=1).to(
            h_seat.dtype
        )
        max_seat_raw = h_seat.float().masked_fill(~seat_mask_bool.unsqueeze(-1), float("-inf")).max(dim=1).values
        max_active_seats = torch.where(has_seat, max_seat_raw, torch.zeros_like(max_seat_raw)).to(h_seat.dtype)

        mkt_count = mkt_mask_bool.sum(dim=1, keepdim=True)
        has_mkt = mkt_count > 0
        mean_active_mkt = (h_mkt * mkt_mask_f.to(h_mkt.dtype)).sum(dim=1) / mkt_count.clamp(min=1).to(
            h_mkt.dtype
        )
        max_mkt_raw = h_mkt.float().masked_fill(~mkt_mask_bool.unsqueeze(-1), float("-inf")).max(dim=1).values
        max_active_mkt = torch.where(has_mkt, max_mkt_raw, torch.zeros_like(max_mkt_raw)).to(h_mkt.dtype)

        unseen_f = unseen_cards.to(dtype)
        unseen_mean = torch.matmul(unseen_f, e_card) / unseen_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

        trunk_in = torch.cat(
            [
                h_hero_gated,
                mean_active_seats,
                max_active_seats,
                mean_active_mkt,
                max_active_mkt,
                unseen_mean.to(h_seat.dtype),
                global_scalars.to(h_seat.dtype),
            ],
            dim=-1,
        )  # [B, 416]

        h = self.trunk_in_fc(trunk_in)
        mode_vec = global_scalars[:, MODE_SCALAR_INDICES_V4].to(h.dtype)  # [B, 8]
        film = self.film_fc2(F.silu(self.film_fc1(mode_vec)))  # [B, 512]
        gamma, beta = film.chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta

        for rblk in self.res_blocks:
            h = rblk(h)
        h_trunk = self.trunk_ln(h)

        return h_seat, h_mkt, h_trunk, e_card, seat_mask_bool, mkt_mask_bool

    def _compute_v_dec(
        self,
        h_seat: torch.Tensor,
        h_trunk: torch.Tensor,
        seat_mask_bool: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v_h = F.silu(self.v_dec_ws(h_seat) + self.v_dec_wc(h_trunk).unsqueeze(1))
        v_logits = self.v_dec_out(v_h).squeeze(-1).float()
        v_logits_masked = v_logits.masked_fill(~seat_mask_bool, float("-inf"))
        v_lp = F.log_softmax(v_logits_masked, dim=1)
        zeros = torch.zeros_like(v_lp)
        v_dec_lp = torch.where(seat_mask_bool, v_lp, zeros)
        v_dec = torch.where(seat_mask_bool, torch.exp(v_lp), zeros)
        return v_dec, v_dec_lp

    def _compute_v_after(
        self,
        h_seat: torch.Tensor,
        h_trunk: torch.Tensor,
        seat_mask_bool: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        v_h = F.silu(self.v_after_ws(h_seat) + self.v_after_wc(h_trunk).unsqueeze(1))
        if not self.use_horizon_mixture:
            assert self.v_after_out is not None
            v_logits = self.v_after_out(v_h).squeeze(-1).float()
            v_logits_masked = v_logits.masked_fill(~seat_mask_bool, float("-inf"))
            v_lp = F.log_softmax(v_logits_masked, dim=1)
            zeros = torch.zeros_like(v_lp)
            return {
                "v_after": torch.where(seat_mask_bool, torch.exp(v_lp), zeros),
                "v_after_log_probs": torch.where(seat_mask_bool, v_lp, zeros),
            }

        assert self.v_after_pmf is not None and self.v_after_res is not None and self.v_after_pi is not None
        bsz = h_seat.shape[0]
        pi_logits = self.v_after_pi(h_trunk).float()  # [B, 3]
        pi_m = torch.softmax(pi_logits, dim=-1)  # [B, 3]

        pmf_logits = self.v_after_pmf(v_h).float().view(
            bsz, MAX_PLAYERS, HORIZON_MODES_V4, HORIZON_PMF_BINS_V4
        )  # [B, 8, 3, 32]
        pmf = torch.softmax(pmf_logits, dim=-1)  # [B, 8, 3, 32]
        r_s = self.v_after_res(v_h).squeeze(-1).float()  # [B, 8]

        p_win_mode = compute_exact_tie_splitting_win_probs(pmf, seat_mask_bool)  # [B, 3, 8]
        p_dist = (pi_m.unsqueeze(-1) * p_win_mode).sum(dim=1)  # [B, 8]
        v_logits = torch.log(p_dist.clamp_min(1.0e-5)) + r_s
        v_logits_masked = v_logits.masked_fill(~seat_mask_bool, float("-inf"))
        v_lp = F.log_softmax(v_logits_masked, dim=1)
        zeros = torch.zeros_like(v_lp)
        return {
            "v_after": torch.where(seat_mask_bool, torch.exp(v_lp), zeros),
            "v_after_log_probs": torch.where(seat_mask_bool, v_lp, zeros),
            "v_after_pi_logits": pi_logits,
            "v_after_pmf_logits": pmf_logits,
            "v_after_p_dist": p_dist,
        }

    def _compute_aux_heads(
        self,
        h_seat: torch.Tensor,
        h_trunk: torch.Tensor,
        mode: str = "all",
    ) -> Dict[str, torch.Tensor]:
        h_trunk_exp = h_trunk.unsqueeze(1).expand(-1, MAX_PLAYERS, -1)
        seat_aux_in = torch.cat([h_seat, h_trunk_exp], dim=-1)
        if mode == "decision":
            return {
                "aux_final_fame_dist": self.aux_final_fame_out(F.silu(self.aux_final_fame_fc1(seat_aux_in))).float(),
                "aux_margin": self.aux_margin_out(F.silu(self.aux_margin_fc1(seat_aux_in))).float(),
                "aux_rem_rounds": self.aux_rem_out(F.silu(self.aux_rem_fc1(h_trunk))).float(),
            }
        if mode == "afterstate":
            return {
                "aux_flip_moments": self.aux_flip_out(F.silu(self.aux_flip_fc1(seat_aux_in))).float(),
                "aux_next_flip_pmf": self.aux_next_flip_out(F.silu(self.aux_next_flip_fc1(seat_aux_in))).float(),
            }
        if mode == "all":
            return {
                "aux_flip_moments": self.aux_flip_out(F.silu(self.aux_flip_fc1(seat_aux_in))).float(),
                "aux_next_flip_pmf": self.aux_next_flip_out(F.silu(self.aux_next_flip_fc1(seat_aux_in))).float(),
                "aux_final_fame_dist": self.aux_final_fame_out(F.silu(self.aux_final_fame_fc1(seat_aux_in))).float(),
                "aux_margin": self.aux_margin_out(F.silu(self.aux_margin_fc1(seat_aux_in))).float(),
                "aux_rem_rounds": self.aux_rem_out(F.silu(self.aux_rem_fc1(h_trunk))).float(),
            }
        raise ValueError(f"Unsupported aux head mode: {mode!r}")

    def _compute_policy_logits(
        self,
        h_seat: torch.Tensor,
        h_mkt: torch.Tensor,
        h_trunk: torch.Tensor,
        e_card: torch.Tensor,
        obs_dismiss: torch.Tensor,
        seat_mask_bool: torch.Tensor,
        mkt_mask_bool: torch.Tensor,
        subphase: torch.Tensor,
    ) -> torch.Tensor:
        bsz = h_trunk.shape[0]
        sp = subphase.long()
        neg_inf = torch.full(
            (bsz, NUM_ACTIONS_V4), INACTIVE_LOGIT_V4, dtype=torch.float32, device=h_trunk.device
        )

        # 0..7: Market Hire / Crow Hire
        is_mkt = (sp == SUBPHASE_MARKET_ACTION).unsqueeze(-1)
        is_crow = (sp == SUBPHASE_CROW_HIRE).unsqueeze(-1)
        q_mkt_vec = self.q_mkt(h_trunk).unsqueeze(1)  # [B, 1, 64]
        l_mkt = ((h_mkt * q_mkt_vec).sum(dim=-1) * self.inv_sqrt_d_tok).float() + self.b_mkt.float()
        q_crow_vec = self.q_crow(h_trunk).unsqueeze(1)
        l_crow = ((h_mkt * q_crow_vec).sum(dim=-1) * self.inv_sqrt_d_tok).float() + self.b_crow.float()
        slot_0_7 = torch.where(
            is_mkt & mkt_mask_bool,
            l_mkt,
            torch.where(
                is_crow & mkt_mask_bool,
                l_crow,
                neg_inf[:, ACT_MARKET_START_V4 : ACT_MARKET_START_V4 + MARKET_SLOTS_V4],
            ),
        )

        # 7..67: Grid Target (card-bilinear + w_dis(h_trunk) . obs_dismiss[c])
        is_grid = (
            (sp == SUBPHASE_MARKET_ACTION)
            | (sp == SUBPHASE_PANTHER_DISMISS)
            | (sp == SUBPHASE_BUTTERFLY_DISMISS)
            | (sp == SUBPHASE_SKUNK_DISMISS)
            | (sp == SUBPHASE_ALLIGATOR_DISMISS)
        ).unsqueeze(-1)
        q_grid_vec = self.q_grid(h_trunk)  # [B, 48]
        l_grid_card = (torch.matmul(q_grid_vec, e_card.transpose(0, 1)) * self.inv_sqrt_d_card).float() + self.b_grid.float()
        w_dis_vec = self.w_dis(h_trunk).float().unsqueeze(1)  # [B, 1, 4]
        l_grid_dis = (obs_dismiss.float() * w_dis_vec).sum(dim=-1)  # [B, 60]
        slot_7_67 = torch.where(
            is_grid,
            l_grid_card + l_grid_dis,
            neg_inf[:, ACT_GRID_TARGET_START_V4 : ACT_GRID_TARGET_START_V4 + CARD_BINS_V4],
        )

        # 67..127: Raccoon Card (card-bilinear)
        is_rac_card = (sp == SUBPHASE_RACCOON_CARD).unsqueeze(-1)
        q_racc_vec = self.q_racc_card(h_trunk)  # [B, 48]
        l_rac_card = (
            torch.matmul(q_racc_vec, e_card.transpose(0, 1)) * self.inv_sqrt_d_card
        ).float() + self.b_racc_card.float()
        slot_67_127 = torch.where(
            is_rac_card,
            l_rac_card,
            neg_inf[:, ACT_RACCOON_CARD_START_V4 : ACT_RACCOON_CARD_START_V4 + CARD_BINS_V4],
        )

        # 127..135: Pig Relative Seat (bilinear) + 135: Pig Toon Deck
        is_pig = (sp == SUBPHASE_PIG_PLACEMENT).unsqueeze(-1)
        q_pig_vec = self.q_pig(h_trunk).unsqueeze(1)
        l_pig = ((h_seat * q_pig_vec).sum(dim=-1) * self.inv_sqrt_d_tok).float()
        slot_127_135 = torch.where(
            is_pig & seat_mask_bool,
            l_pig,
            neg_inf[:, ACT_PIG_START_V4 : ACT_PIG_START_V4 + MAX_PLAYERS],
        )
        slot_135 = torch.where(
            is_pig,
            self.head_pig_toon(h_trunk).float(),
            neg_inf[:, ACT_PIG_TOON_DECK_V4 : ACT_PIG_TOON_DECK_V4 + 1],
        )

        # 136..144: Raccoon Pile (bilinear)
        is_rac_pile = (sp == SUBPHASE_RACCOON_PILE).unsqueeze(-1)
        q_pile_vec = self.q_racc_pile(h_trunk).unsqueeze(1)
        l_rac_pile = ((h_seat * q_pile_vec).sum(dim=-1) * self.inv_sqrt_d_tok).float()
        slot_136_144 = torch.where(
            is_rac_pile & seat_mask_bool,
            l_rac_pile,
            neg_inf[:, ACT_RACCOON_PILE_START_V4 : ACT_RACCOON_PILE_START_V4 + MAX_PLAYERS],
        )

        # 144..146: Horse Keep / Discard
        is_horse = (sp == SUBPHASE_HORSE_MARKET_CYCLE).unsqueeze(-1)
        slot_144_146 = torch.where(
            is_horse,
            self.head_horse(h_trunk).float(),
            neg_inf[:, ACT_HORSE_KEEP_V4 : ACT_HORSE_KEEP_V4 + 2],
        )

        # 146: Pass / Skip
        is_pass = (
            (sp == SUBPHASE_MARKET_ACTION)
            | (sp == SUBPHASE_CROW_HIRE)
            | (sp == SUBPHASE_PANTHER_DISMISS)
            | (sp == SUBPHASE_RACCOON_PILE)
            | (sp == SUBPHASE_RACCOON_CARD)
            | (sp == SUBPHASE_BUTTERFLY_DISMISS)
            | (sp == SUBPHASE_SKUNK_DISMISS)
            | (sp == SUBPHASE_ALLIGATOR_DISMISS)
        ).unsqueeze(-1)
        slot_146 = torch.where(
            is_pass,
            self.head_pass(h_trunk).float(),
            neg_inf[:, ACT_PASS_V4 : ACT_PASS_V4 + 1],
        )

        return torch.cat(
            [
                slot_0_7,
                slot_7_67,
                slot_67_127,
                slot_127_135,
                slot_135,
                slot_136_144,
                slot_144_146,
                slot_146,
            ],
            dim=-1,
        )

    def forward_afterstate(
        self,
        seat_cards: torch.Tensor,
        seat_scalars: torch.Tensor,
        mkt_cards: torch.Tensor,
        mkt_mask: torch.Tensor,
        mkt_scalars: torch.Tensor,
        unseen_cards: torch.Tensor,
        global_scalars: torch.Tensor,
        active_seats: torch.Tensor,
        return_aux: Union[bool, str] = True,
    ) -> Dict[str, torch.Tensor]:
        """Fast path for Pre-Flip Afterstates (computes V_after and optional afterstate aux heads without policy heads)."""
        h_seat, _, h_trunk, _, seat_mask_bool, _ = self._encode_backbone(
            seat_cards=seat_cards,
            seat_scalars=seat_scalars,
            mkt_cards=mkt_cards,
            mkt_mask=mkt_mask,
            mkt_scalars=mkt_scalars,
            unseen_cards=unseen_cards,
            global_scalars=global_scalars,
            active_seats=active_seats,
        )
        out = self._compute_v_after(h_seat, h_trunk, seat_mask_bool)
        if return_aux:
            aux_mode = return_aux if isinstance(return_aux, str) else "afterstate"
            out.update(self._compute_aux_heads(h_seat, h_trunk, mode=aux_mode))
        return out

    def forward_decision(
        self,
        seat_cards: torch.Tensor,
        seat_scalars: torch.Tensor,
        mkt_cards: torch.Tensor,
        mkt_mask: torch.Tensor,
        mkt_scalars: torch.Tensor,
        unseen_cards: torch.Tensor,
        global_scalars: torch.Tensor,
        obs_dismiss: torch.Tensor,
        active_seats: torch.Tensor,
        subphase: Optional[torch.Tensor] = None,
        return_aux: Union[bool, str] = False,
        compute_v_after: bool = False,
        policy_only: bool = False,
        value_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Decision-state forward pass returning policy logits, V_dec, and optional V_after / aux heads."""
        h_seat, h_mkt, h_trunk, e_card, seat_mask_bool, mkt_mask_bool = self._encode_backbone(
            seat_cards=seat_cards,
            seat_scalars=seat_scalars,
            mkt_cards=mkt_cards,
            mkt_mask=mkt_mask,
            mkt_scalars=mkt_scalars,
            unseen_cards=unseen_cards,
            global_scalars=global_scalars,
            active_seats=active_seats,
        )
        if value_only:
            v_dec, v_dec_lp = self._compute_v_dec(h_seat, h_trunk, seat_mask_bool)
            return {
                "v_dec": v_dec,
                "v_dec_log_probs": v_dec_lp,
                "v_vec": v_dec,
                "v_log_probs": v_dec_lp,
            }

        if subphase is None:
            subphase = global_scalars[
                :, GLOB_IDX_SUBPHASE_START : GLOB_IDX_SUBPHASE_START + NUM_RL_SUBPHASES
            ].argmax(dim=-1)

        logits = self._compute_policy_logits(
            h_seat=h_seat,
            h_mkt=h_mkt,
            h_trunk=h_trunk,
            e_card=e_card,
            obs_dismiss=obs_dismiss,
            seat_mask_bool=seat_mask_bool,
            mkt_mask_bool=mkt_mask_bool,
            subphase=subphase,
        )
        if policy_only:
            return {"logits": logits}

        v_dec, v_dec_lp = self._compute_v_dec(h_seat, h_trunk, seat_mask_bool)

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "v_dec": v_dec,
            "v_dec_log_probs": v_dec_lp,
            "v_vec": v_dec,
            "v_log_probs": v_dec_lp,
        }
        if compute_v_after:
            out.update(self._compute_v_after(h_seat, h_trunk, seat_mask_bool))
        if return_aux:
            aux_mode = return_aux if isinstance(return_aux, str) else "decision"
            out.update(self._compute_aux_heads(h_seat, h_trunk, mode=aux_mode))
        return out

    def forward(
        self,
        seat_cards: Union[torch.Tensor, Dict[str, torch.Tensor]],
        seat_scalars: Optional[torch.Tensor] = None,
        mkt_cards: Optional[torch.Tensor] = None,
        mkt_mask: Optional[torch.Tensor] = None,
        mkt_scalars: Optional[torch.Tensor] = None,
        unseen_cards: Optional[torch.Tensor] = None,
        global_scalars: Optional[torch.Tensor] = None,
        obs_dismiss: Optional[torch.Tensor] = None,
        active_seats: Optional[torch.Tensor] = None,
        subphase: Optional[torch.Tensor] = None,
        return_aux: Union[bool, str] = False,
        compute_v_after: bool = False,
        policy_only: bool = False,
        value_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Accept either an observation dict or explicit positional/keyword tensors."""
        if isinstance(seat_cards, dict):
            obs = seat_cards
            return self.forward_decision(
                seat_cards=obs["seat_cards"],
                seat_scalars=obs["seat_scalars"],
                mkt_cards=obs["mkt_cards"],
                mkt_mask=obs["mkt_mask"],
                mkt_scalars=obs["mkt_scalars"],
                unseen_cards=obs["unseen_cards"],
                global_scalars=obs["global_scalars"],
                obs_dismiss=obs["obs_dismiss"],
                active_seats=obs["active_seats"],
                subphase=obs.get("subphase", subphase),
                return_aux=return_aux,
                compute_v_after=compute_v_after,
                policy_only=policy_only,
                value_only=value_only,
            )
        assert (
            seat_scalars is not None
            and mkt_cards is not None
            and mkt_mask is not None
            and mkt_scalars is not None
            and unseen_cards is not None
            and global_scalars is not None
            and obs_dismiss is not None
            and active_seats is not None
        ), "All v4 observation tensors must be provided when not passing an obs dict."
        return self.forward_decision(
            seat_cards=seat_cards,
            seat_scalars=seat_scalars,
            mkt_cards=mkt_cards,
            mkt_mask=mkt_mask,
            mkt_scalars=mkt_scalars,
            unseen_cards=unseen_cards,
            global_scalars=global_scalars,
            obs_dismiss=obs_dismiss,
            active_seats=active_seats,
            subphase=subphase,
            return_aux=return_aux,
            compute_v_after=compute_v_after,
            policy_only=policy_only,
            value_only=value_only,
        )

    @staticmethod
    def masked_categorical(
        logits: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.distributions.Categorical:
        masked_logits = logits.float().masked_fill(~action_mask.bool(), INACTIVE_LOGIT_V4)
        return torch.distributions.Categorical(logits=masked_logits)

    def get_action_and_value(
        self,
        obs: Dict[str, torch.Tensor],
        action_mask: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        subphase: Optional[torch.Tensor] = None,
        return_aux: Union[bool, str] = False,
        compute_v_after: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self.forward(
            obs,
            subphase=subphase,
            return_aux=return_aux,
            compute_v_after=compute_v_after,
        )
        dist = self.masked_categorical(out["logits"], action_mask)
        if action is None:
            action = dist.sample()
        out["action"] = action
        out["log_prob"] = dist.log_prob(action)
        out["entropy"] = dist.entropy()
        return out
