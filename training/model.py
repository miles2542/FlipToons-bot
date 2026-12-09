from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_PLAYERS = 8
CARD_BINS = 30
MARKET_SLOTS = 5
NUM_ACTIONS = 85
F_SEAT = 161
F_GLOBAL = 274
NUM_RL_SUBPHASES = 10

D_SEAT = 64
ATTN_HEADS = 2
HEAD_DIM = D_SEAT // ATTN_HEADS
D_TRUNK = 192
D_V = 64
TRUNK_IN = D_SEAT * 3 + F_GLOBAL

LN_EPS = 1e-5
INACTIVE_LOGIT = -1.0e9
EXPECTED_INFERENCE_PARAMS = 326_090

# RlSubphase enum values matching crates/fliptoons-core/src/rl.rs
SUBPHASE_MARKET_ACTION = 0
SUBPHASE_CROW_HIRE = 1
SUBPHASE_PANTHER_DISMISS = 2
SUBPHASE_RACCOON_PILE = 3
SUBPHASE_RACCOON_CARD = 4
SUBPHASE_BUTTERFLY_DISMISS = 5
SUBPHASE_SKUNK_DISMISS = 6
SUBPHASE_HORSE_MARKET_CYCLE = 7
SUBPHASE_PIG_PLACEMENT = 8
SUBPHASE_ALLIGATOR_DISMISS = 9

# Canonical action offsets
ACT_MARKET_START = 0
ACT_GRID_TARGET_START = 5
ACT_RACCOON_CARD_START = 35
ACT_PIG_START = 65
ACT_PIG_TOON_DECK = 73
ACT_RACCOON_PILE_START = 74
ACT_HORSE_KEEP = 82
ACT_HORSE_DISCARD = 83
ACT_PASS = 84


class ResBlock(nn.Module):
    def __init__(self, dim: int = D_TRUNK) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=LN_EPS)
        self.fc1 = nn.Linear(dim, dim, bias=True)
        self.fc2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = F.silu(self.fc1(h))
        return x + self.fc2(h)


class PolicyValueNet(nn.Module):
    """Exact 326,090-param v2 inference architecture + stripped training-only aux heads."""

    def __init__(self) -> None:
        super().__init__()
        # 1. SeatEncoder (14,784 params)
        self.seat_fc1 = nn.Linear(F_SEAT, D_SEAT, bias=True)
        self.seat_ln1 = nn.LayerNorm(D_SEAT, eps=LN_EPS)
        self.seat_fc2 = nn.Linear(D_SEAT, D_SEAT, bias=True)
        self.seat_ln2 = nn.LayerNorm(D_SEAT, eps=LN_EPS)

        # 2. SeatSelfAttn: Pre-LN 2-head attention, QKV+O only (16,768 params)
        self.attn_ln = nn.LayerNorm(D_SEAT, eps=LN_EPS)
        self.attn_qkv = nn.Linear(D_SEAT, D_SEAT * 3, bias=True)
        self.attn_o = nn.Linear(D_SEAT, D_SEAT, bias=True)

        # 3. Trunk ResMLP (239,040 params)
        self.trunk_in = nn.Linear(TRUNK_IN, D_TRUNK, bias=True)
        self.res_blocks = nn.ModuleList([ResBlock(D_TRUNK), ResBlock(D_TRUNK)])
        self.trunk_ln = nn.LayerNorm(D_TRUNK, eps=LN_EPS)

        # 4. Factorized V_vec Head (16,512 params)
        self.v_ws = nn.Linear(D_SEAT, D_V, bias=False)
        self.v_wc = nn.Linear(D_TRUNK, D_V, bias=True)
        self.v_out = nn.Linear(D_V, 1, bias=False)

        # 5. Subphase-gated Policy Heads (38,986 params)
        self.head_market_hire = nn.Linear(D_TRUNK, MARKET_SLOTS, bias=True)
        self.head_crow_hire = nn.Linear(D_TRUNK, MARKET_SLOTS, bias=True)
        self.head_grid_target = nn.Linear(D_TRUNK, CARD_BINS, bias=True)
        self.head_raccoon_card = nn.Linear(D_TRUNK, CARD_BINS, bias=True)
        self.q_pig = nn.Linear(D_TRUNK, D_SEAT, bias=True)
        self.head_pig_toon = nn.Linear(D_TRUNK, 1, bias=True)
        self.q_raccoon_pile = nn.Linear(D_TRUNK, D_SEAT, bias=True)
        self.head_horse = nn.Linear(D_TRUNK, 2, bias=True)
        self.head_pass = nn.Linear(D_TRUNK, 1, bias=True)

        # 6. Training-only Aux Heads (stripped on f16 export)
        self.aux_seat_fc1 = nn.Linear(D_SEAT + D_TRUNK, 64, bias=True)
        self.aux_seat_out = nn.Linear(64, 2, bias=True)  # [next_flip_fame/30, p_ge_30_logit]
        self.aux_rem_fc1 = nn.Linear(D_TRUNK, 64, bias=True)
        self.aux_rem_out = nn.Linear(64, 1, bias=True)  # remaining_rounds/10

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

        # Small gain on policy and value output projections for stable initial entropy/V_vec
        small_heads = [
            self.v_out,
            self.head_market_hire,
            self.head_crow_hire,
            self.head_grid_target,
            self.head_raccoon_card,
            self.q_pig,
            self.head_pig_toon,
            self.q_raccoon_pile,
            self.head_horse,
            self.head_pass,
        ]
        for head in small_heads:
            nn.init.orthogonal_(head.weight, gain=0.01)

    def inference_modules(self) -> Tuple[nn.Module, ...]:
        """Exact module list in FTN2 serialization order."""
        return (
            self.seat_fc1,
            self.seat_ln1,
            self.seat_fc2,
            self.seat_ln2,
            self.attn_ln,
            self.attn_qkv,
            self.attn_o,
            self.trunk_in,
            self.res_blocks[0].ln,
            self.res_blocks[0].fc1,
            self.res_blocks[0].fc2,
            self.res_blocks[1].ln,
            self.res_blocks[1].fc1,
            self.res_blocks[1].fc2,
            self.trunk_ln,
            self.v_ws,
            self.v_wc,
            self.v_out,
            self.head_market_hire,
            self.head_crow_hire,
            self.head_grid_target,
            self.head_raccoon_card,
            self.q_pig,
            self.head_pig_toon,
            self.q_raccoon_pile,
            self.head_horse,
            self.head_pass,
        )

    def inference_param_count(self) -> int:
        return sum(p.numel() for m in self.inference_modules() for p in m.parameters())

    def forward(
        self,
        obs_seat: torch.Tensor,
        obs_global: torch.Tensor,
        seat_mask: torch.Tensor,
        subphase: torch.Tensor,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            obs_seat: [B, 8, 161] float32
            obs_global: [B, 274] float32
            seat_mask: [B, 8] bool
            subphase: [B] int32/int64
            return_aux: if True, also compute training-only auxiliary predictions
        Returns:
            dict with:
              - logits: [B, 85] raw subphase-gated logits (inactive heads = -1e9)
              - v_vec: [B, 8] masked win-probability distribution (0 on inactive seats)
              - v_log_probs: [B, 8] masked log-probabilities (0 on inactive seats)
              - aux_next_flip_fame: [B, 8] (optional, normalized by /30)
              - aux_p_ge_30_logit: [B, 8] (optional)
              - aux_rem_rounds: [B] (optional, normalized by /10)
        """
        bsz = obs_seat.shape[0]
        seat_mask_bool = seat_mask.bool()
        seat_mask_f = seat_mask_bool.unsqueeze(-1).to(obs_seat.dtype)

        # 1. SeatEncoder
        h_s = F.silu(self.seat_ln1(self.seat_fc1(obs_seat)))
        e_enc = F.silu(self.seat_ln2(self.seat_fc2(h_s))) * seat_mask_f

        # 2. SeatSelfAttn (Pre-LN, 2-head, QKV+O, residual)
        qkv = self.attn_qkv(self.attn_ln(e_enc))  # [B, 8, 192]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, MAX_PLAYERS, ATTN_HEADS, HEAD_DIM).transpose(1, 2)  # [B, 2, 8, 32]
        k = k.view(bsz, MAX_PLAYERS, ATTN_HEADS, HEAD_DIM).transpose(1, 2)
        v = v.view(bsz, MAX_PLAYERS, ATTN_HEADS, HEAD_DIM).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))  # [B, 2, 8, 8]
        key_mask = seat_mask_bool[:, None, None, :]  # [B, 1, 1, 8]
        scores = scores.masked_fill(~key_mask, float("-inf"))
        attn_w = torch.softmax(scores, dim=-1)
        attn_w = torch.where(key_mask, attn_w, torch.zeros_like(attn_w))
        ctx = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(bsz, MAX_PLAYERS, D_SEAT)
        e_seat = (e_enc + self.attn_o(ctx)) * seat_mask_f

        # 3. Opponent pooling & Trunk ResMLP
        opp_mask = seat_mask_bool[:, 1:]  # [B, 7]
        opp_emb = e_seat[:, 1:, :]  # [B, 7, 64]
        opp_count = opp_mask.sum(dim=1, keepdim=True)  # [B, 1]
        has_opp = opp_count > 0

        mean_opp = (opp_emb * opp_mask.unsqueeze(-1).to(obs_seat.dtype)).sum(dim=1) / opp_count.clamp(min=1).to(
            obs_seat.dtype
        )
        max_opp_raw = opp_emb.masked_fill(~opp_mask.unsqueeze(-1), float("-inf")).max(dim=1).values
        max_opp = torch.where(has_opp, max_opp_raw, torch.zeros_like(max_opp_raw))

        trunk_in = torch.cat([e_seat[:, 0, :], obs_global, max_opp, mean_opp], dim=-1)
        h_ctx = self.trunk_in(trunk_in)
        for blk in self.res_blocks:
            h_ctx = blk(h_ctx)
        h_ctx = self.trunk_ln(h_ctx)

        # 4. Factorized V_vec Head
        vc = self.v_wc(h_ctx).unsqueeze(1)  # [B, 1, 64]
        vs = self.v_ws(e_seat)  # [B, 8, 64]
        v_logits = self.v_out(F.silu(vs + vc)).squeeze(-1)  # [B, 8]
        v_logits_masked = v_logits.masked_fill(~seat_mask_bool, float("-inf"))
        v_log_probs = F.log_softmax(v_logits_masked, dim=-1)
        v_vec = torch.exp(v_log_probs)
        v_log_probs = torch.where(seat_mask_bool, v_log_probs, torch.zeros_like(v_log_probs))
        v_vec = torch.where(seat_mask_bool, v_vec, torch.zeros_like(v_vec))

        # 5. Subphase-gated Policy Heads
        sp = subphase.long()
        neg_inf = torch.full((bsz, NUM_ACTIONS), INACTIVE_LOGIT, dtype=h_ctx.dtype, device=h_ctx.device)

        # 0..5: Market Hire vs Crow Hire
        is_mkt = (sp == SUBPHASE_MARKET_ACTION).unsqueeze(-1)
        is_crow = (sp == SUBPHASE_CROW_HIRE).unsqueeze(-1)
        l_mkt = self.head_market_hire(h_ctx)
        l_crow = self.head_crow_hire(h_ctx)
        slot_0_5 = torch.where(
            is_mkt,
            l_mkt,
            torch.where(is_crow, l_crow, neg_inf[:, ACT_MARKET_START : ACT_MARKET_START + MARKET_SLOTS]),
        )

        # 5..35: Grid target
        is_grid = (
            (sp == SUBPHASE_MARKET_ACTION)
            | (sp == SUBPHASE_PANTHER_DISMISS)
            | (sp == SUBPHASE_BUTTERFLY_DISMISS)
            | (sp == SUBPHASE_SKUNK_DISMISS)
            | (sp == SUBPHASE_ALLIGATOR_DISMISS)
        ).unsqueeze(-1)
        slot_5_35 = torch.where(
            is_grid,
            self.head_grid_target(h_ctx),
            neg_inf[:, ACT_GRID_TARGET_START : ACT_GRID_TARGET_START + CARD_BINS],
        )

        # 35..65: Raccoon card
        is_rac_card = (sp == SUBPHASE_RACCOON_CARD).unsqueeze(-1)
        slot_35_65 = torch.where(
            is_rac_card,
            self.head_raccoon_card(h_ctx),
            neg_inf[:, ACT_RACCOON_CARD_START : ACT_RACCOON_CARD_START + CARD_BINS],
        )

        # 65..73: Pig seat destination (bilinear) + 73: Pig ToonDeck
        bilinear_scale = 1.0 / math.sqrt(D_SEAT)
        is_pig = (sp == SUBPHASE_PIG_PLACEMENT).unsqueeze(-1)
        q_pig_vec = self.q_pig(h_ctx).unsqueeze(1)  # [B, 1, 64]
        pig_seat_logits = (e_seat * q_pig_vec).sum(dim=-1) * bilinear_scale  # [B, 8]
        slot_65_73 = torch.where(
            is_pig & seat_mask_bool,
            pig_seat_logits,
            neg_inf[:, ACT_PIG_START : ACT_PIG_START + MAX_PLAYERS],
        )
        slot_73 = torch.where(
            is_pig,
            self.head_pig_toon(h_ctx),
            neg_inf[:, ACT_PIG_TOON_DECK : ACT_PIG_TOON_DECK + 1],
        )

        # 74..82: Raccoon pile (bilinear)
        is_rac_pile = (sp == SUBPHASE_RACCOON_PILE).unsqueeze(-1)
        q_rac_vec = self.q_raccoon_pile(h_ctx).unsqueeze(1)
        rac_pile_logits = (e_seat * q_rac_vec).sum(dim=-1) * bilinear_scale
        slot_74_82 = torch.where(
            is_rac_pile & seat_mask_bool,
            rac_pile_logits,
            neg_inf[:, ACT_RACCOON_PILE_START : ACT_RACCOON_PILE_START + MAX_PLAYERS],
        )

        # 82..84: Horse keep/discard
        is_horse = (sp == SUBPHASE_HORSE_MARKET_CYCLE).unsqueeze(-1)
        slot_82_84 = torch.where(
            is_horse,
            self.head_horse(h_ctx),
            neg_inf[:, ACT_HORSE_KEEP : ACT_HORSE_KEEP + 2],
        )

        # 84: Pass / Skip
        is_pass = (
            (sp == SUBPHASE_MARKET_ACTION)
            | (sp == SUBPHASE_CROW_HIRE)
            | (sp == SUBPHASE_PANTHER_DISMISS)
            | (sp == SUBPHASE_RACCOON_PILE)
            | (sp == SUBPHASE_RACCOON_CARD)
            | (sp == SUBPHASE_BUTTERFLY_DISMISS)
            | (sp == SUBPHASE_SKUNK_DISMISS)
        ).unsqueeze(-1)
        slot_84 = torch.where(
            is_pass,
            self.head_pass(h_ctx),
            neg_inf[:, ACT_PASS : ACT_PASS + 1],
        )

        logits = torch.cat(
            [slot_0_5, slot_5_35, slot_35_65, slot_65_73, slot_73, slot_74_82, slot_82_84, slot_84],
            dim=-1,
        )

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "v_vec": v_vec,
            "v_log_probs": v_log_probs,
        }

        if return_aux:
            h_ctx_exp = h_ctx.unsqueeze(1).expand(-1, MAX_PLAYERS, -1)
            seat_aux_in = torch.cat([e_seat, h_ctx_exp], dim=-1)
            seat_aux = self.aux_seat_out(F.silu(self.aux_seat_fc1(seat_aux_in)))
            out["aux_next_flip_fame"] = seat_aux[..., 0]
            out["aux_p_ge_30_logit"] = seat_aux[..., 1]
            out["aux_rem_rounds"] = self.aux_rem_out(F.silu(self.aux_rem_fc1(h_ctx))).squeeze(-1)

        return out

    @staticmethod
    def masked_categorical(
        logits: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.distributions.Categorical:
        masked_logits = logits.masked_fill(~action_mask.bool(), -1.0e9)
        return torch.distributions.Categorical(logits=masked_logits)

    def get_action_and_value(
        self,
        obs_seat: torch.Tensor,
        obs_global: torch.Tensor,
        seat_mask: torch.Tensor,
        subphase: torch.Tensor,
        action_mask: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self.forward(obs_seat, obs_global, seat_mask, subphase, return_aux=return_aux)
        dist = self.masked_categorical(out["logits"], action_mask)
        if action is None:
            action = dist.sample()
        out["action"] = action
        out["log_prob"] = dist.log_prob(action)
        out["entropy"] = dist.entropy()
        return out
