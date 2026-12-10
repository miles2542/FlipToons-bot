from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import (
    ACT_GRID_TARGET_START,
    ACT_HORSE_KEEP,
    ACT_MARKET_START,
    ACT_PASS,
    ACT_PIG_START,
    ACT_PIG_TOON_DECK,
    ACT_RACCOON_CARD_START,
    ACT_RACCOON_PILE_START,
    CARD_BINS,
    F_GLOBAL,
    F_SEAT,
    LN_EPS,
    MARKET_SLOTS,
    MAX_PLAYERS,
    NUM_ACTIONS,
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

MARKET_SLOT_FEATURES = 37
GLOBAL_SCALARS = F_GLOBAL - MARKET_SLOTS * MARKET_SLOT_FEATURES  # 89

D_TOK = 64
ATTN_HEADS = 4
HEAD_DIM = D_TOK // ATTN_HEADS  # 16
FFN_DIM = 128
ATTN_LAYERS = 2
D_TRUNK = 256
RES_BLOCKS = 3
D_V = 64
TRUNK_IN = D_TOK * 5 + GLOBAL_SCALARS  # 409

INACTIVE_LOGIT = -1.0e9
INV_SQRT_D = 1.0 / 8.0  # 1 / sqrt(64)
AUX_MARGIN_BINS = 21

EXPECTED_V3_INFERENCE_PARAMS = 694_090

InferenceItem = Union[nn.Module, nn.Parameter]


class JointAttnBlock(nn.Module):
    """Pre-LN 4-head Joint Seat-Market Attention + SiLU FFN (64 -> 128 -> 64)."""

    def __init__(self) -> None:
        super().__init__()
        self.attn_ln = nn.LayerNorm(D_TOK, eps=LN_EPS)
        self.attn_qkv = nn.Linear(D_TOK, D_TOK * 3, bias=True)
        self.attn_o = nn.Linear(D_TOK, D_TOK, bias=True)
        self.ffn_ln = nn.LayerNorm(D_TOK, eps=LN_EPS)
        self.ffn_fc1 = nn.Linear(D_TOK, FFN_DIM, bias=True)
        self.ffn_fc2 = nn.Linear(FFN_DIM, D_TOK, bias=True)

    def forward(self, x: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        u = self.attn_ln(x)
        qkv = self.attn_qkv(u)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, ATTN_HEADS, HEAD_DIM).transpose(1, 2)  # [B, 4, 13, 16]
        k = k.view(bsz, seq_len, ATTN_HEADS, HEAD_DIM).transpose(1, 2)
        v = v.view(bsz, seq_len, ATTN_HEADS, HEAD_DIM).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
        key_mask = tok_mask[:, None, None, :]  # [B, 1, 1, 13]
        scores = scores.float().masked_fill(~key_mask, float("-inf"))
        attn_w = torch.softmax(scores, dim=-1)
        attn_w = torch.where(key_mask, attn_w, torch.zeros_like(attn_w)).to(v.dtype)

        ctx = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(bsz, seq_len, D_TOK)
        x = x + self.attn_o(ctx)
        x = x + self.ffn_fc2(F.silu(self.ffn_fc1(self.ffn_ln(x))))
        return x


class ResBlockV3(nn.Module):
    def __init__(self, dim: int = D_TRUNK) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=LN_EPS)
        self.fc1 = nn.Linear(dim, dim, bias=True)
        self.fc2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.ln(x))))


class PolicyValueNetV3(nn.Module):
    """Exact v3-Slot64 inference architecture (FTN3) + stripped training-only aux heads."""

    def __init__(self) -> None:
        super().__init__()

        # 1. SeatEncoder (161 -> 64 -> 64) + seat_order_emb [8, 64]
        self.seat_fc1 = nn.Linear(F_SEAT, D_TOK, bias=True)
        self.seat_ln1 = nn.LayerNorm(D_TOK, eps=LN_EPS)
        self.seat_fc2 = nn.Linear(D_TOK, D_TOK, bias=True)
        self.seat_ln2 = nn.LayerNorm(D_TOK, eps=LN_EPS)
        self.seat_order_emb = nn.Parameter(torch.zeros(MAX_PLAYERS, D_TOK))

        # 2. MarketSlotEncoder (37 -> 64 -> 64) + mkt_slot_emb [5, 64]
        self.mkt_fc1 = nn.Linear(MARKET_SLOT_FEATURES, D_TOK, bias=True)
        self.mkt_ln1 = nn.LayerNorm(D_TOK, eps=LN_EPS)
        self.mkt_fc2 = nn.Linear(D_TOK, D_TOK, bias=True)
        self.mkt_ln2 = nn.LayerNorm(D_TOK, eps=LN_EPS)
        self.mkt_slot_emb = nn.Parameter(torch.zeros(MARKET_SLOTS, D_TOK))

        # 3. Joint Seat-Market Attention (2 layers, Pre-LN, 4 heads, d_head=16, FFN=128)
        self.attn_blocks = nn.ModuleList([JointAttnBlock() for _ in range(ATTN_LAYERS)])

        # 4. Trunk ResMLP (409 -> 256, 3 Pre-LN ResBlocks, trunk_ln)
        self.trunk_in_fc = nn.Linear(TRUNK_IN, D_TRUNK, bias=True)
        self.res_blocks = nn.ModuleList([ResBlockV3(D_TRUNK) for _ in range(RES_BLOCKS)])
        self.trunk_ln = nn.LayerNorm(D_TRUNK, eps=LN_EPS)

        # 5. Dual Equivariant Value Heads (V_dec, V_after)
        self.v_ws = nn.Linear(D_TOK, D_V, bias=False)
        self.v_wc = nn.Linear(D_TRUNK, D_V, bias=True)
        self.v_out = nn.Linear(D_V, 2, bias=False)

        # 6. Subphase-Gated Equivariant/Bilinear Policy Heads
        self.q_market_hire = nn.Linear(D_TRUNK, D_TOK, bias=True)
        self.b_market_hire = nn.Parameter(torch.zeros(MARKET_SLOTS))
        self.q_crow_hire = nn.Linear(D_TRUNK, D_TOK, bias=True)
        self.b_crow_hire = nn.Parameter(torch.zeros(MARKET_SLOTS))
        self.head_grid_target = nn.Linear(D_TRUNK, CARD_BINS, bias=True)
        self.head_raccoon_card = nn.Linear(D_TRUNK, CARD_BINS, bias=True)
        self.q_pig = nn.Linear(D_TRUNK, D_TOK, bias=True)
        self.head_pig_toon = nn.Linear(D_TRUNK, 1, bias=True)
        self.q_raccoon_pile = nn.Linear(D_TRUNK, D_TOK, bias=True)
        self.head_horse = nn.Linear(D_TRUNK, 2, bias=True)
        self.head_pass = nn.Linear(D_TRUNK, 1, bias=True)

        # 7. Training-only Aux Heads (stripped at FTN3 export)
        self.aux_flip_fc1 = nn.Linear(D_TOK + D_TRUNK, 64, bias=True)
        self.aux_flip_out = nn.Linear(64, 4, bias=True)
        self.aux_rem_fc1 = nn.Linear(D_TRUNK, 64, bias=True)
        self.aux_rem_out = nn.Linear(64, 1, bias=True)
        self.aux_margin_fc1 = nn.Linear(D_TOK + D_TRUNK, 64, bias=True)
        self.aux_margin_out = nn.Linear(64, AUX_MARGIN_BINS, bias=True)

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

        nn.init.normal_(self.seat_order_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.mkt_slot_emb, mean=0.0, std=0.02)
        nn.init.zeros_(self.b_market_hire)
        nn.init.zeros_(self.b_crow_hire)

        small_heads = [
            self.v_out,
            self.q_market_hire,
            self.q_crow_hire,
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

    def inference_modules(self) -> Tuple[InferenceItem, ...]:
        """Exact ordered modules and raw Parameters matching FTN3 binary serialization order."""
        items = [
            self.seat_fc1,
            self.seat_ln1,
            self.seat_fc2,
            self.seat_ln2,
            self.seat_order_emb,
            self.mkt_fc1,
            self.mkt_ln1,
            self.mkt_fc2,
            self.mkt_ln2,
            self.mkt_slot_emb,
        ]
        for blk in self.attn_blocks:
            items.extend(
                [
                    blk.attn_ln,
                    blk.attn_qkv,
                    blk.attn_o,
                    blk.ffn_ln,
                    blk.ffn_fc1,
                    blk.ffn_fc2,
                ]
            )
        items.append(self.trunk_in_fc)
        for rblk in self.res_blocks:
            items.extend([rblk.ln, rblk.fc1, rblk.fc2])
        items.extend(
            [
                self.trunk_ln,
                self.v_ws,
                self.v_wc,
                self.v_out,
                self.q_market_hire,
                self.b_market_hire,
                self.q_crow_hire,
                self.b_crow_hire,
                self.head_grid_target,
                self.head_raccoon_card,
                self.q_pig,
                self.head_pig_toon,
                self.q_raccoon_pile,
                self.head_horse,
                self.head_pass,
            ]
        )
        return tuple(items)

    def inference_param_count(self) -> int:
        total = 0
        for item in self.inference_modules():
            if isinstance(item, nn.Parameter):
                total += item.numel()
            else:
                total += sum(p.numel() for p in item.parameters())
        return total

    def _encode_backbone(
        self,
        obs_seat: torch.Tensor,
        obs_global: torch.Tensor,
        seat_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = obs_seat.shape[0]
        seat_mask_bool = seat_mask.bool()
        seat_mask_f = seat_mask_bool.unsqueeze(-1).to(obs_seat.dtype)

        obs_market = obs_global[:, : MARKET_SLOTS * MARKET_SLOT_FEATURES].reshape(
            bsz, MARKET_SLOTS, MARKET_SLOT_FEATURES
        )
        obs_scalars = obs_global[:, MARKET_SLOTS * MARKET_SLOT_FEATURES :]

        # 1. SeatEncoder
        h_s = F.silu(self.seat_ln1(self.seat_fc1(obs_seat)))
        h_s = F.silu(self.seat_ln2(self.seat_fc2(h_s)))
        h_s = (h_s + self.seat_order_emb.to(h_s.dtype)) * seat_mask_f

        # 2. MarketSlotEncoder
        h_m = F.silu(self.mkt_ln1(self.mkt_fc1(obs_market)))
        h_m = F.silu(self.mkt_ln2(self.mkt_fc2(h_m)))
        h_m = h_m + self.mkt_slot_emb.to(h_m.dtype)

        # 3. Joint Seat-Market Attention (T = 13 = 8 + 5)
        x = torch.cat([h_s, h_m], dim=1)
        mkt_ones = torch.ones((bsz, MARKET_SLOTS), dtype=torch.bool, device=obs_seat.device)
        tok_mask = torch.cat([seat_mask_bool, mkt_ones], dim=1)
        for blk in self.attn_blocks:
            x = blk(x, tok_mask)

        h_seat = x[:, :MAX_PLAYERS, :] * seat_mask_f.to(x.dtype)
        h_mkt = x[:, MAX_PLAYERS:, :]

        # 4. Pooling & Trunk ResMLP
        h_hero = h_seat[:, 0, :]
        opp_mask = seat_mask_bool[:, 1:MAX_PLAYERS]
        opp_emb = h_seat[:, 1:MAX_PLAYERS, :]
        opp_count = opp_mask.sum(dim=1, keepdim=True)
        has_opp = opp_count > 0

        mean_opp = (opp_emb * opp_mask.unsqueeze(-1).to(opp_emb.dtype)).sum(dim=1) / opp_count.clamp(
            min=1
        ).to(opp_emb.dtype)
        max_opp_raw = opp_emb.float().masked_fill(~opp_mask.unsqueeze(-1), float("-inf")).max(dim=1).values
        max_opp = torch.where(has_opp, max_opp_raw, torch.zeros_like(max_opp_raw)).to(opp_emb.dtype)

        mean_mkt = h_mkt.mean(dim=1)
        max_mkt = h_mkt.max(dim=1).values

        trunk_in = torch.cat(
            [h_hero, mean_opp, max_opp, mean_mkt, max_mkt, obs_scalars.to(h_hero.dtype)], dim=-1
        )
        h = self.trunk_in_fc(trunk_in)
        for rblk in self.res_blocks:
            h = rblk(h)
        h_trunk = self.trunk_ln(h)
        return h_seat, h_mkt, h_trunk, seat_mask_bool

    def _compute_dual_values(
        self,
        h_seat: torch.Tensor,
        h_trunk: torch.Tensor,
        seat_mask_bool: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v_h = F.silu(self.v_ws(h_seat) + self.v_wc(h_trunk).unsqueeze(1))
        v_logits = self.v_out(v_h).float()  # [B, 8, 2]
        v_logits_masked = v_logits.masked_fill(~seat_mask_bool.unsqueeze(-1), float("-inf"))
        v_log_probs = F.log_softmax(v_logits_masked, dim=1)  # [B, 8, 2]
        zeros = torch.zeros_like(v_log_probs[:, :, 0])

        v_dec_lp = torch.where(seat_mask_bool, v_log_probs[:, :, 0], zeros)
        v_after_lp = torch.where(seat_mask_bool, v_log_probs[:, :, 1], zeros)
        v_dec = torch.where(seat_mask_bool, torch.exp(v_log_probs[:, :, 0]), zeros)
        v_after = torch.where(seat_mask_bool, torch.exp(v_log_probs[:, :, 1]), zeros)
        return v_dec, v_dec_lp, v_after, v_after_lp

    def _compute_aux_flip_moments(self, h_seat: torch.Tensor, h_trunk: torch.Tensor) -> torch.Tensor:
        h_trunk_exp = h_trunk.unsqueeze(1).expand(-1, MAX_PLAYERS, -1)
        seat_aux_in = torch.cat([h_seat, h_trunk_exp], dim=-1)
        return self.aux_flip_out(F.silu(self.aux_flip_fc1(seat_aux_in))).float()  # [B, 8, 4]

    def forward_afterstate(
        self,
        obs_seat: torch.Tensor,
        obs_global: torch.Tensor,
        seat_mask: torch.Tensor,
        return_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Fast path for Pre-Flip Afterstates (computes V_after and optional aux_flip_moments without policy heads)."""
        h_seat, _, h_trunk, seat_mask_bool = self._encode_backbone(obs_seat, obs_global, seat_mask)
        _, _, v_after, v_after_lp = self._compute_dual_values(h_seat, h_trunk, seat_mask_bool)
        out: Dict[str, torch.Tensor] = {
            "v_after": v_after,
            "v_after_log_probs": v_after_lp,
        }
        if return_aux:
            out["aux_flip_moments"] = self._compute_aux_flip_moments(h_seat, h_trunk)
        return out

    def forward(
        self,
        obs_seat: torch.Tensor,
        obs_global: torch.Tensor,
        seat_mask: torch.Tensor,
        subphase: torch.Tensor,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        bsz = obs_seat.shape[0]
        h_seat, h_mkt, h_trunk, seat_mask_bool = self._encode_backbone(obs_seat, obs_global, seat_mask)

        # 5. Dual Equivariant Value Heads
        v_dec, v_dec_lp, v_after, v_after_lp = self._compute_dual_values(h_seat, h_trunk, seat_mask_bool)

        # 6. Subphase-Gated Policy Heads (compute in float32 to prevent FP16 overflow on -1e9)
        sp = subphase.long()
        neg_inf = torch.full((bsz, NUM_ACTIONS), INACTIVE_LOGIT, dtype=torch.float32, device=h_trunk.device)

        # 0..5: MarketAction vs CrowHire (bilinear over h_mkt + per-slot bias)
        is_mkt = (sp == SUBPHASE_MARKET_ACTION).unsqueeze(-1)
        is_crow = (sp == SUBPHASE_CROW_HIRE).unsqueeze(-1)
        q_mkt = self.q_market_hire(h_trunk).unsqueeze(1)  # [B, 1, 64]
        l_mkt = ((h_mkt * q_mkt).sum(dim=-1) * INV_SQRT_D).float() + self.b_market_hire.float()
        q_crow = self.q_crow_hire(h_trunk).unsqueeze(1)
        l_crow = ((h_mkt * q_crow).sum(dim=-1) * INV_SQRT_D).float() + self.b_crow_hire.float()
        slot_0_5 = torch.where(
            is_mkt,
            l_mkt,
            torch.where(is_crow, l_crow, neg_inf[:, ACT_MARKET_START : ACT_MARKET_START + MARKET_SLOTS]),
        )

        # 5..35: Grid dismiss
        is_grid = (
            (sp == SUBPHASE_MARKET_ACTION)
            | (sp == SUBPHASE_PANTHER_DISMISS)
            | (sp == SUBPHASE_BUTTERFLY_DISMISS)
            | (sp == SUBPHASE_SKUNK_DISMISS)
            | (sp == SUBPHASE_ALLIGATOR_DISMISS)
        ).unsqueeze(-1)
        slot_5_35 = torch.where(
            is_grid,
            self.head_grid_target(h_trunk).float(),
            neg_inf[:, ACT_GRID_TARGET_START : ACT_GRID_TARGET_START + CARD_BINS],
        )

        # 35..65: Raccoon card
        is_rac_card = (sp == SUBPHASE_RACCOON_CARD).unsqueeze(-1)
        slot_35_65 = torch.where(
            is_rac_card,
            self.head_raccoon_card(h_trunk).float(),
            neg_inf[:, ACT_RACCOON_CARD_START : ACT_RACCOON_CARD_START + CARD_BINS],
        )

        # 65..73: Pig seat destination (bilinear) + 73: Pig Toon Deck
        is_pig = (sp == SUBPHASE_PIG_PLACEMENT).unsqueeze(-1)
        q_pig_vec = self.q_pig(h_trunk).unsqueeze(1)
        pig_seat_logits = ((h_seat * q_pig_vec).sum(dim=-1) * INV_SQRT_D).float()
        slot_65_73 = torch.where(
            is_pig & seat_mask_bool,
            pig_seat_logits,
            neg_inf[:, ACT_PIG_START : ACT_PIG_START + MAX_PLAYERS],
        )
        slot_73 = torch.where(
            is_pig,
            self.head_pig_toon(h_trunk).float(),
            neg_inf[:, ACT_PIG_TOON_DECK : ACT_PIG_TOON_DECK + 1],
        )

        # 74..82: Raccoon pile (bilinear)
        is_rac_pile = (sp == SUBPHASE_RACCOON_PILE).unsqueeze(-1)
        q_rac_vec = self.q_raccoon_pile(h_trunk).unsqueeze(1)
        rac_pile_logits = ((h_seat * q_rac_vec).sum(dim=-1) * INV_SQRT_D).float()
        slot_74_82 = torch.where(
            is_rac_pile & seat_mask_bool,
            rac_pile_logits,
            neg_inf[:, ACT_RACCOON_PILE_START : ACT_RACCOON_PILE_START + MAX_PLAYERS],
        )

        # 82..84: Horse keep/discard
        is_horse = (sp == SUBPHASE_HORSE_MARKET_CYCLE).unsqueeze(-1)
        slot_82_84 = torch.where(
            is_horse,
            self.head_horse(h_trunk).float(),
            neg_inf[:, ACT_HORSE_KEEP : ACT_HORSE_KEEP + 2],
        )

        # 84: Pass (matches v3-contract.md §1.6 incl. AlligatorDismiss=9)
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
        slot_84 = torch.where(
            is_pass,
            self.head_pass(h_trunk).float(),
            neg_inf[:, ACT_PASS : ACT_PASS + 1],
        )

        logits = torch.cat(
            [slot_0_5, slot_5_35, slot_35_65, slot_65_73, slot_73, slot_74_82, slot_82_84, slot_84],
            dim=-1,
        )

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "v_dec": v_dec,
            "v_dec_log_probs": v_dec_lp,
            "v_after": v_after,
            "v_after_log_probs": v_after_lp,
            "v_vec": v_dec,
            "v_log_probs": v_dec_lp,
        }

        if return_aux:
            h_trunk_exp = h_trunk.unsqueeze(1).expand(-1, MAX_PLAYERS, -1)
            seat_aux_in = torch.cat([h_seat, h_trunk_exp], dim=-1)
            out["aux_flip_moments"] = self.aux_flip_out(F.silu(self.aux_flip_fc1(seat_aux_in))).float()
            out["aux_rem_rounds"] = self.aux_rem_out(F.silu(self.aux_rem_fc1(h_trunk))).float().squeeze(-1)
            out["aux_margin"] = self.aux_margin_out(F.silu(self.aux_margin_fc1(seat_aux_in))).float()

        return out

    @staticmethod
    def masked_categorical(
        logits: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.distributions.Categorical:
        masked_logits = logits.float().masked_fill(~action_mask.bool(), -1.0e9)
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
