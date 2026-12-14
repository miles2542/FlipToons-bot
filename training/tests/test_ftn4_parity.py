from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from training.export_weights_v4 import (
    ATTN_LAYERS_HEADS_PACKED,
    EXPECTED_FTN4_BIN_BYTES_VAR0,
    EXPECTED_FTN4_BIN_BYTES_VAR1,
    FTN4_HEADER_BYTES,
    OBS_DIMS_PACKED,
    QUANT_DTYPE_F16,
    RES_BLOCKS_DV_PACKED,
    WEIGHT_MAGIC_V4,
    WEIGHT_VERSION_V4,
    export_ftn4_bytes,
    export_ftn4_file,
    load_ftn4_bytes,
    parse_ftn4_header,
    roundtrip_ftn4_model,
)
from training.model import MAX_PLAYERS, NUM_RL_SUBPHASES
from training.model_v4 import (
    AUX_FINAL_FAME_BINS_V4,
    AUX_MARGIN_BINS_V4,
    AUX_NEXT_FLIP_BINS_V4,
    CARD_BINS_V4,
    D_CARD_V4,
    D_TOK_V4,
    D_TRUNK_V4,
    EMPTY_CARD_ID_V4,
    EXPECTED_V4_PARAMS_VAR0,
    EXPECTED_V4_PARAMS_VAR1,
    FFN_DIM_V4,
    F_DISMISS_V4,
    F_GLOBAL_SCALARS_V4,
    F_MKT_SCALARS_V4,
    F_SEAT_SCALARS_V4,
    GLOB_IDX_FINAL_FLIP,
    GLOB_IDX_IS_AFTERSTATE,
    GLOB_IDX_SUBPHASE_START,
    HORIZON_MODES_V4,
    HORIZON_PMF_BINS_V4,
    HORIZON_PMF_VMAX_V4,
    HORIZON_PMF_VMIN_V4,
    MARKET_SLOTS_V4,
    NUM_ACTIONS_V4,
    PolicyValueNetV4,
    STATIC_CARD_PROPS_DIM_V4,
    compute_exact_tie_splitting_win_probs,
    compute_hl_gauss_ce_loss,
)


def _make_synthetic_v4_batch(
    bsz: int = 10,
    seed: int = 0,
    afterstate: bool = False,
    final_flip: bool = False,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    rng = np.random.default_rng(seed)
    n_players_base = [2, 3, 4, 5, 6, 8, 2, 3, 4, 6]
    if bsz <= len(n_players_base):
        active_seats = np.array(n_players_base[:bsz], dtype=np.uint8)
    else:
        active_seats = rng.integers(2, MAX_PLAYERS + 1, size=bsz, dtype=np.uint8)

    seat_cards = np.zeros((bsz, MAX_PLAYERS, 4, CARD_BINS_V4), dtype=np.uint8)
    seat_scalars = np.zeros((bsz, MAX_PLAYERS, F_SEAT_SCALARS_V4), dtype=np.float32)
    mkt_cards = np.full((bsz, MARKET_SLOTS_V4), EMPTY_CARD_ID_V4, dtype=np.uint8)
    mkt_mask = np.zeros((bsz, MARKET_SLOTS_V4), dtype=np.uint8)
    mkt_scalars = np.zeros((bsz, MARKET_SLOTS_V4, F_MKT_SCALARS_V4), dtype=np.float32)
    unseen_cards = rng.integers(0, 4, size=(bsz, CARD_BINS_V4), dtype=np.uint8)
    global_scalars = np.zeros((bsz, F_GLOBAL_SCALARS_V4), dtype=np.float32)
    obs_dismiss = np.zeros((bsz, CARD_BINS_V4, F_DISMISS_V4), dtype=np.float32)
    subphase = np.arange(bsz, dtype=np.int64) % NUM_RL_SUBPHASES

    for i in range(bsz):
        n = int(active_seats[i])
        for s in range(n):
            owned = rng.choice(CARD_BINS_V4, size=6, replace=False)
            seat_cards[i, s, 0, owned] = rng.integers(1, 5, size=6, dtype=np.uint8)
            seat_cards[i, s, 1, owned[:3]] = 1
            seat_cards[i, s, 2, owned[3:5]] = 1
            seat_cards[i, s, 3, owned[:4]] = 1
            seat_scalars[i, s] = rng.uniform(-0.5, 1.0, size=F_SEAT_SCALARS_V4).astype(np.float32)
            seat_scalars[i, s, 0] = 0.0 if afterstate else (1.0 if s == 0 else 0.0)

        n_mkt = 7 if (i % 2 == 0) else 5
        mkt_mask[i, :n_mkt] = 1
        mkt_cards[i, :n_mkt] = rng.integers(0, CARD_BINS_V4, size=n_mkt, dtype=np.uint8)
        mkt_scalars[i, :n_mkt] = rng.uniform(0.0, 1.0, size=(n_mkt, F_MKT_SCALARS_V4)).astype(np.float32)

        global_scalars[i, 0] = float(unseen_cards[i].sum()) / 110.0
        global_scalars[i, 1 + (i % 3)] = 1.0
        global_scalars[i, 4] = 1.0 if (i % 2 == 0) else 0.0
        global_scalars[i, 5] = float(n_mkt) / 7.0
        global_scalars[i, GLOB_IDX_FINAL_FLIP] = 1.0 if final_flip else 0.0
        global_scalars[i, GLOB_IDX_IS_AFTERSTATE] = 1.0 if afterstate else 0.0
        global_scalars[i, 8] = 1.0 if n == 2 else 0.0
        global_scalars[i, 9] = float((i % 6) + 1) / 10.0
        global_scalars[i, 10] = 1.0 / float(n)
        global_scalars[i, 11] = float(n) / 8.0
        if not afterstate:
            global_scalars[i, GLOB_IDX_SUBPHASE_START + int(subphase[i])] = 1.0
            obs_dismiss[i] = rng.uniform(-0.3, 0.8, size=(CARD_BINS_V4, F_DISMISS_V4)).astype(np.float32)

    obs = {
        "seat_cards": torch.from_numpy(seat_cards),
        "seat_scalars": torch.from_numpy(seat_scalars),
        "mkt_cards": torch.from_numpy(mkt_cards),
        "mkt_mask": torch.from_numpy(mkt_mask),
        "mkt_scalars": torch.from_numpy(mkt_scalars),
        "unseen_cards": torch.from_numpy(unseen_cards),
        "global_scalars": torch.from_numpy(global_scalars),
        "obs_dismiss": torch.from_numpy(obs_dismiss),
        "active_seats": torch.from_numpy(active_seats),
    }
    return obs, torch.from_numpy(subphase)


def _perturb_model_weights(model: PolicyValueNetV4, seed: int = 101) -> None:
    """Give output/FiLM heads non-trivial weights so parity/equivariance tests are non-vacuous."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "film_fc2" in name:
                param.normal_(0.0, 0.05, generator=gen)
            elif param.ndim == 1:
                param.uniform_(-0.15, 0.15, generator=gen)
            else:
                param.mul_(1.2)


@pytest.mark.parametrize("arch_variant", [0, 1])
def test_ftn4_param_count_header_crc_fusion_and_roundtrip(arch_variant: int, tmp_path: Path):
    torch.manual_seed(17 + arch_variant)
    static_props = torch.randn(CARD_BINS_V4, STATIC_CARD_PROPS_DIM_V4)
    model = PolicyValueNetV4(
        use_horizon_mixture=(arch_variant == 1),
        static_card_props=static_props,
    ).eval()
    _perturb_model_weights(model, seed=200 + arch_variant)

    expected_params = EXPECTED_V4_PARAMS_VAR1 if arch_variant == 1 else EXPECTED_V4_PARAMS_VAR0
    expected_bytes = EXPECTED_FTN4_BIN_BYTES_VAR1 if arch_variant == 1 else EXPECTED_FTN4_BIN_BYTES_VAR0

    assert model.inference_param_count() == expected_params
    assert sum(p.numel() for p in model.parameters()) > expected_params

    blob = export_ftn4_bytes(model, compute_crc=True)
    assert len(blob) == expected_bytes == FTN4_HEADER_BYTES + expected_params * 2

    hdr = parse_ftn4_header(blob)
    assert hdr["magic"] == WEIGHT_MAGIC_V4 == b"FTN4"
    assert hdr["version"] == WEIGHT_VERSION_V4 == 1
    assert hdr["arch_variant"] == arch_variant
    assert hdr["quant_dtype"] == QUANT_DTYPE_F16 == 0
    assert hdr["card_bins"] == CARD_BINS_V4 == 60
    assert hdr["market_slots"] == MARKET_SLOTS_V4 == 7
    assert hdr["num_actions"] == NUM_ACTIONS_V4 == 147
    assert hdr["d_card"] == D_CARD_V4 == 48
    assert hdr["d_tok"] == D_TOK_V4 == 64
    assert hdr["attn_layers_heads"] == ATTN_LAYERS_HEADS_PACKED == ((2 << 16) | 4)
    assert hdr["ffn_dim"] == FFN_DIM_V4 == 128
    assert hdr["d_trunk"] == D_TRUNK_V4 == 256
    assert hdr["res_blocks_dv"] == RES_BLOCKS_DV_PACKED == ((4 << 16) | 64)
    assert hdr["obs_dims_packed"] == OBS_DIMS_PACKED == ((32 << 16) | (16 << 8) | 48)
    assert hdr["num_params"] == expected_params
    assert hdr["payload_crc32"] == (zlib.crc32(blob[FTN4_HEADER_BYTES:]) & 0xFFFFFFFF)

    # Aux heads must be completely stripped from FTN4 export
    with torch.no_grad():
        model.aux_flip_out.weight.add_(42.0)
        model.aux_next_flip_out.weight.add_(42.0)
        model.aux_final_fame_out.weight.add_(42.0)
        model.aux_margin_out.weight.add_(42.0)
        model.aux_rem_out.weight.add_(42.0)
    assert export_ftn4_bytes(model, compute_crc=True) == blob

    # Corrupted payload must fail CRC32 check
    corrupted = bytearray(blob)
    corrupted[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        load_ftn4_bytes(bytes(corrupted), verify_crc=True)

    # Roundtrip load fuses static_card_props into card_id_emb and matches roundtrip_ftn4_model bit-for-bit
    reloaded = load_ftn4_bytes(blob, verify_crc=True)
    assert reloaded.arch_variant == arch_variant
    assert reloaded.static_card_props is None
    assert reloaded.prop_proj is None
    expected_fused_f16 = model.fused_card_embed().to(torch.float16).to(torch.float32)
    assert torch.equal(reloaded.card_id_emb, expected_fused_f16)

    ref = roundtrip_ftn4_model(model)
    obs, subphase = _make_synthetic_v4_batch(10, seed=33 + arch_variant)
    with torch.no_grad():
        out_re = reloaded(obs, subphase=subphase, compute_v_after=True)
        out_ref = ref(obs, subphase=subphase, compute_v_after=True)
    assert torch.equal(out_re["logits"], out_ref["logits"])
    assert torch.equal(out_re["v_dec"], out_ref["v_dec"])
    assert torch.equal(out_re["v_after"], out_ref["v_after"])

    # Atomic file write check
    bin_path = export_ftn4_file(model, tmp_path / f"ftn4_var{arch_variant}.bin")
    assert bin_path.read_bytes() == blob


@pytest.mark.parametrize("arch_variant", [0, 1])
def test_ftn4_shapes_subphase_gates_dismiss_hook_and_afterstate_parity(arch_variant: int):
    torch.manual_seed(41 + arch_variant)
    model = PolicyValueNetV4(use_horizon_mixture=(arch_variant == 1)).eval()
    _perturb_model_weights(model, seed=300 + arch_variant)

    obs, subphase = _make_synthetic_v4_batch(10, seed=42 + arch_variant)
    with torch.no_grad():
        out = model.forward_decision(**obs, subphase=subphase, return_aux="all", compute_v_after=True)
        out_inferred_sp = model(obs, return_aux="all", compute_v_after=True)
        aft = model.forward_afterstate(
            seat_cards=obs["seat_cards"],
            seat_scalars=obs["seat_scalars"],
            mkt_cards=obs["mkt_cards"],
            mkt_mask=obs["mkt_mask"],
            mkt_scalars=obs["mkt_scalars"],
            unseen_cards=obs["unseen_cards"],
            global_scalars=obs["global_scalars"],
            active_seats=obs["active_seats"],
            return_aux=True,
        )

    assert torch.equal(out["logits"], out_inferred_sp["logits"])
    assert out["logits"].shape == (10, NUM_ACTIONS_V4)
    assert out["v_dec"].shape == (10, MAX_PLAYERS)
    assert out["v_after"].shape == (10, MAX_PLAYERS)
    assert out["aux_flip_moments"].shape == (10, MAX_PLAYERS, 4)
    assert out["aux_next_flip_pmf"].shape == (10, MAX_PLAYERS, AUX_NEXT_FLIP_BINS_V4)
    assert out["aux_final_fame_dist"].shape == (10, MAX_PLAYERS, AUX_FINAL_FAME_BINS_V4)
    assert out["aux_margin"].shape == (10, MAX_PLAYERS, AUX_MARGIN_BINS_V4)
    assert out["aux_rem_rounds"].shape == (10, 1)

    if arch_variant == 1:
        assert out["v_after_pi_logits"].shape == (10, HORIZON_MODES_V4)
        assert out["v_after_pmf_logits"].shape == (10, MAX_PLAYERS, HORIZON_MODES_V4, HORIZON_PMF_BINS_V4)

    # Exact parity between forward_decision and forward_afterstate
    assert torch.allclose(out["v_after"], aft["v_after"], atol=1e-6)
    assert torch.allclose(out["v_after_log_probs"], aft["v_after_log_probs"], atol=1e-6)
    assert torch.allclose(out["aux_flip_moments"], aft["aux_flip_moments"], atol=1e-6)

    # Value distributions sum to 1 over active seats and 0 on inactive seats
    seat_mask = torch.arange(MAX_PLAYERS).unsqueeze(0) < obs["active_seats"].long().unsqueeze(1)
    for key in ("v_dec", "v_after"):
        assert torch.allclose(out[key].sum(dim=-1), torch.ones(10), atol=1e-5)
        assert torch.all(out[key][~seat_mask] == 0.0)

    # Verify all 10 subphase gates
    logits = out["logits"]
    n_players = obs["active_seats"].tolist()
    mkt_masks = obs["mkt_mask"].tolist()
    for sp in range(NUM_RL_SUBPHASES):
        active_mkt = {m for m in range(MARKET_SLOTS_V4) if mkt_masks[sp][m] > 0}
        active_set = set(torch.nonzero(logits[sp] > -1e8).squeeze(-1).tolist())
        if sp == 0:
            expected = active_mkt | set(range(7, 67)) | {146}
        elif sp == 1:
            expected = active_mkt | {146}
        elif sp in (2, 5, 6, 9):
            expected = set(range(7, 67)) | {146}
        elif sp == 3:
            expected = {136 + j for j in range(int(n_players[sp]))} | {146}
        elif sp == 4:
            expected = set(range(67, 127)) | {146}
        elif sp == 7:
            expected = {144, 145}
        elif sp == 8:
            expected = {127 + j for j in range(int(n_players[sp]))} | {135}
        else:
            raise AssertionError(f"Unexpected subphase {sp}")
        assert active_set == expected, f"Subphase {sp} gate mismatch: {active_set} vs {expected}"

    # Verify w_dis hook directly modulates 7..67 Grid Target logits and nothing else
    obs_mod = {k: v.clone() for k, v in obs.items()}
    obs_mod["obs_dismiss"][:, :, :] += 1.0
    with torch.no_grad():
        out_mod = model.forward_decision(**obs_mod, subphase=subphase)
    diff_grid = (out_mod["logits"][0, 7:67] - out["logits"][0, 7:67]).abs().max().item()
    assert diff_grid > 1e-4, "obs_dismiss hook had no effect on Grid Target logits"
    assert torch.allclose(out_mod["logits"][0, :7], out["logits"][0, :7], atol=1e-6)
    assert torch.allclose(out_mod["v_dec"], out["v_dec"], atol=1e-6)

    # Inactive seat / market garbage must have zero effect on active outputs
    obs_corrupt = {k: v.clone() for k, v in obs.items()}
    obs_corrupt["seat_cards"][~seat_mask] = 9
    obs_corrupt["seat_scalars"][~seat_mask] = 999.0
    mkt_mask_bool = obs["mkt_mask"].bool()
    obs_corrupt["mkt_cards"][~mkt_mask_bool] = 5
    obs_corrupt["mkt_scalars"][~mkt_mask_bool] = 999.0
    with torch.no_grad():
        out_corrupt = model.forward_decision(**obs_corrupt, subphase=subphase, compute_v_after=True)
    assert torch.allclose(out["logits"], out_corrupt["logits"], atol=1e-6)
    assert torch.allclose(out["v_dec"], out_corrupt["v_dec"], atol=1e-6)
    assert torch.allclose(out["v_after"], out_corrupt["v_after"], atol=1e-6)


@pytest.mark.parametrize("arch_variant", [0, 1])
def test_ftn4_zero_nan_gradients_including_empty_owned_cards(arch_variant: int):
    torch.manual_seed(77 + arch_variant)
    static_props = torch.randn(CARD_BINS_V4, STATIC_CARD_PROPS_DIM_V4)
    model = PolicyValueNetV4(
        use_horizon_mixture=(arch_variant == 1),
        static_card_props=static_props,
    )
    _perturb_model_weights(model, seed=400 + arch_variant)

    obs, subphase = _make_synthetic_v4_batch(10, seed=78 + arch_variant)
    # Edge case: seat 0 in row 0 has zero owned/undrawn/dismissed/grid cards (PMA-1 must not produce NaN)
    obs["seat_cards"][0, 0, :, :] = 0

    out = model.forward_decision(**obs, subphase=subphase, return_aux="all", compute_v_after=True)
    seat_mask = torch.arange(MAX_PLAYERS).unsqueeze(0) < obs["active_seats"].long().unsqueeze(1)
    active_logits = out["logits"][out["logits"] > -1e8]

    loss = (
        active_logits.pow(2).mean()
        - out["v_dec_log_probs"][seat_mask].mean()
        - out["v_after_log_probs"][seat_mask].mean()
        + out["aux_flip_moments"][seat_mask].pow(2).mean()
        + out["aux_next_flip_pmf"][seat_mask].pow(2).mean()
        + out["aux_final_fame_dist"][seat_mask].pow(2).mean()
        + out["aux_margin"][seat_mask].pow(2).mean()
        + out["aux_rem_rounds"].pow(2).mean()
    )
    if arch_variant == 1:
        pi_targets = torch.arange(10, dtype=torch.long) % HORIZON_MODES_V4
        loss = loss + F.cross_entropy(out["v_after_pi_logits"], pi_targets)
        # HL-Gauss CE on realized horizon bucket m*
        bsz_idx = torch.arange(10)
        selected_pmf_logits = out["v_after_pmf_logits"][bsz_idx, :, pi_targets, :]  # [B, 8, 32]
        target_fame = torch.linspace(10.0, 50.0, 10).unsqueeze(1).expand(10, MAX_PLAYERS)
        loss = loss + compute_hl_gauss_ce_loss(
            selected_pmf_logits,
            target_fame,
            seat_mask,
            num_bins=HORIZON_PMF_BINS_V4,
            vmin=HORIZON_PMF_VMIN_V4,
            vmax=HORIZON_PMF_VMAX_V4,
            sigma=2.0,
        )

    assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"


@pytest.mark.parametrize("arch_variant", [0, 1])
def test_ftn4_v_after_seat_permutation_equivariance(arch_variant: int):
    """
    Exact V_after equivariance invariant:
    When is_afterstate=1 and final_flip_triggered=1 (so seat_order_emb is zeroed and
    h_seat[:, 0, :] * (1 - is_afterstate) == 0), permuting the N active seats by any
    permutation perm must permute v_after[:, :N] identically.
    """
    torch.manual_seed(91 + arch_variant)
    model = PolicyValueNetV4(use_horizon_mixture=(arch_variant == 1)).eval()
    _perturb_model_weights(model, seed=500 + arch_variant)

    obs, _ = _make_synthetic_v4_batch(6, seed=92 + arch_variant, afterstate=True, final_flip=True)
    with torch.no_grad():
        base_out = model.forward_afterstate(
            seat_cards=obs["seat_cards"],
            seat_scalars=obs["seat_scalars"],
            mkt_cards=obs["mkt_cards"],
            mkt_mask=obs["mkt_mask"],
            mkt_scalars=obs["mkt_scalars"],
            unseen_cards=obs["unseen_cards"],
            global_scalars=obs["global_scalars"],
            active_seats=obs["active_seats"],
            return_aux=False,
        )

    rng = np.random.default_rng(1234 + arch_variant)
    obs_perm = {k: v.clone() for k, v in obs.items()}
    perms = []
    for i in range(6):
        n = int(obs["active_seats"][i].item())
        perm = rng.permutation(n)
        perms.append(perm)
        perm_t = torch.from_numpy(perm).long()
        obs_perm["seat_cards"][i, :n] = obs["seat_cards"][i, perm_t]
        obs_perm["seat_scalars"][i, :n] = obs["seat_scalars"][i, perm_t]

    with torch.no_grad():
        perm_out = model.forward_afterstate(
            seat_cards=obs_perm["seat_cards"],
            seat_scalars=obs_perm["seat_scalars"],
            mkt_cards=obs_perm["mkt_cards"],
            mkt_mask=obs_perm["mkt_mask"],
            mkt_scalars=obs_perm["mkt_scalars"],
            unseen_cards=obs_perm["unseen_cards"],
            global_scalars=obs_perm["global_scalars"],
            active_seats=obs_perm["active_seats"],
            return_aux=False,
        )

    for i, perm in enumerate(perms):
        n = len(perm)
        expected_v = base_out["v_after"][i, torch.from_numpy(perm).long()]
        actual_v = perm_out["v_after"][i, :n]
        max_err = float((actual_v - expected_v).abs().max().item())
        assert max_err < 1e-5, f"variant={arch_variant} row={i} N={n} equivariance err={max_err:.3e}"


def test_exact_tie_splitting_dp_matches_bruteforce():
    """Verify exact Poisson-binomial tie-splitting win probability DP against brute-force enumeration."""
    torch.manual_seed(314)
    # 3 active seats, 1 mode, 5 active bins (rest 0)
    pmf = torch.zeros((1, MAX_PLAYERS, 1, HORIZON_PMF_BINS_V4), dtype=torch.float32)
    raw = torch.softmax(torch.randn(3, 5), dim=-1)
    pmf[0, :3, 0, :5] = raw
    seat_mask = torch.zeros((1, MAX_PLAYERS), dtype=torch.bool)
    seat_mask[0, :3] = True

    dp_win = compute_exact_tie_splitting_win_probs(pmf, seat_mask)[0, 0, :3]

    # Brute-force over all 5^3 = 125 outcomes
    bf_win = torch.zeros(3, dtype=torch.float32)
    p = raw
    for b0 in range(5):
        for b1 in range(5):
            for b2 in range(5):
                prob = p[0, b0] * p[1, b1] * p[2, b2]
                m = max(b0, b1, b2)
                winners = [idx for idx, val in enumerate((b0, b1, b2)) if val == m]
                share = prob / float(len(winners))
                for w in winners:
                    bf_win[w] += share

    assert torch.allclose(dp_win, bf_win, atol=1e-6)
    assert abs(float(dp_win.sum().item()) - 1.0) < 1e-6


@pytest.mark.parametrize("arch_variant", [0, 1])
def test_pytorch_vs_rust_ftn4_parity(arch_variant: int):
    """Verify PyTorch f16-roundtrip vs Rust FTN4 parity when fliptoons_py exposes eval_ftn4_bin_parity."""
    try:
        import fliptoons_py
    except ImportError:
        pytest.skip("fliptoons_py is not installed")

    if not hasattr(fliptoons_py, "eval_ftn4_bin_parity"):
        pytest.skip("fliptoons_py.eval_ftn4_bin_parity not yet exposed")

    torch.manual_seed(55 + arch_variant)
    static_props = torch.randn(CARD_BINS_V4, STATIC_CARD_PROPS_DIM_V4)
    model = PolicyValueNetV4(
        use_horizon_mixture=(arch_variant == 1),
        static_card_props=static_props,
    ).eval()
    _perturb_model_weights(model, seed=600 + arch_variant)

    blob = export_ftn4_bytes(model, compute_crc=True)
    model_f16 = roundtrip_ftn4_model(model)

    obs, subphase = _make_synthetic_v4_batch(20, seed=56 + arch_variant)
    rust_res = fliptoons_py.eval_ftn4_bin_parity(
        blob,
        obs["seat_cards"].numpy(),
        obs["seat_scalars"].numpy(),
        obs["mkt_cards"].numpy(),
        obs["mkt_mask"].numpy(),
        obs["mkt_scalars"].numpy(),
        obs["unseen_cards"].numpy(),
        obs["global_scalars"].numpy(),
        obs["obs_dismiss"].numpy(),
        obs["active_seats"].numpy(),
        subphase.numpy().astype(np.int32),
    )

    if isinstance(rust_res, dict):
        rust_logits = np.asarray(rust_res["logits"], dtype=np.float32)
        rust_v_dec = np.asarray(rust_res["v_dec"], dtype=np.float32)
        rust_v_after = np.asarray(rust_res["v_after"], dtype=np.float32)
    else:
        rust_logits, rust_v_dec, rust_v_after = (np.asarray(x, dtype=np.float32) for x in rust_res[:3])

    with torch.no_grad():
        pt = model_f16.forward_decision(**obs, subphase=subphase, compute_v_after=True)

    pt_logits = pt["logits"].numpy()
    pt_v_dec = pt["v_dec"].numpy()
    pt_v_after = pt["v_after"].numpy()

    active_mask = pt_logits > -1e8
    assert np.array_equal(active_mask, rust_logits > -1e8), "FTN4 subphase gate mask mismatch vs Rust"

    max_logit_err = float(np.abs(pt_logits[active_mask] - rust_logits[active_mask]).max())
    max_vdec_err = float(np.abs(pt_v_dec - rust_v_dec).max())
    max_vafter_err = float(np.abs(pt_v_after - rust_v_after).max())

    pt_masked = np.where(active_mask, pt_logits, -1e9)
    rs_masked = np.where(active_mask, rust_logits, -1e9)
    argmax_agree = float((pt_masked.argmax(axis=1) == rs_masked.argmax(axis=1)).mean())

    assert max_logit_err < 5e-4, f"FTN4 var={arch_variant} max logit err {max_logit_err:.3e} >= 5e-4"
    assert max_vdec_err < 5e-4, f"FTN4 var={arch_variant} max V_dec err {max_vdec_err:.3e} >= 5e-4"
    assert max_vafter_err < 5e-4, f"FTN4 var={arch_variant} max V_after err {max_vafter_err:.3e} >= 5e-4"
    assert argmax_agree == 1.0, f"FTN4 var={arch_variant} argmax agreement {argmax_agree:.4f} < 1.0"


def _reference_tie_splitting_win_probs(
    pmf: torch.Tensor,
    seat_mask_bool: torch.Tensor,
) -> torch.Tensor:
    """Reference Poisson-binomial DP implementation for tie-splitting parity tests."""
    bsz, n_seats, n_modes, n_bins = pmf.shape
    p = pmf.float().permute(0, 2, 1, 3)
    zero_col = torch.zeros((bsz, n_modes, n_seats, 1), dtype=torch.float32, device=p.device)
    c = torch.cat([zero_col, torch.cumsum(p[..., :-1], dim=-1)], dim=-1)
    inv_tie = torch.tensor([1.0 / float(t + 1) for t in range(n_seats)], dtype=torch.float32, device=p.device)

    win_cols = []
    for s in range(n_seats):
        dp = [torch.ones((bsz, n_modes, n_bins), dtype=torch.float32, device=p.device)] + [
            torch.zeros((bsz, n_modes, n_bins), dtype=torch.float32, device=p.device)
            for _ in range(n_seats - 1)
        ]
        max_t = 0
        for j in range(n_seats):
            if j == s:
                continue
            active_j = seat_mask_bool[:, j].view(bsz, 1, 1)
            p_j = p[:, :, j, :]
            c_j = c[:, :, j, :]
            next_max_t = max_t + 1
            new_dp = []
            for t in range(n_seats):
                if t > next_max_t:
                    new_dp.append(dp[t])
                    continue
                updated = dp[0] * c_j if t == 0 else (dp[t] * c_j + dp[t - 1] * p_j)
                new_dp.append(torch.where(active_j, updated, dp[t]))
            dp = new_dp
            max_t = next_max_t

        tie_factor = torch.zeros((bsz, n_modes, n_bins), dtype=torch.float32, device=p.device)
        for t in range(n_seats):
            tie_factor = tie_factor + dp[t] * inv_tie[t]
        p_win_s = (p[:, :, s, :] * tie_factor).sum(dim=-1)
        p_win_s = torch.where(seat_mask_bool[:, s].view(bsz, 1), p_win_s, torch.zeros_like(p_win_s))
        win_cols.append(p_win_s)
    return torch.stack(win_cols, dim=-1)


def test_vectorized_tie_splitting_matches_reference_2p_3p_4p_8p():
    """Verify vectorized Gauss-Legendre tie-splitting matches reference DP to < 1e-5 across 2P/3P/4P/8P with ties."""
    torch.manual_seed(2026)
    bsz = 32
    pmf = torch.zeros((bsz, MAX_PLAYERS, HORIZON_MODES_V4, HORIZON_PMF_BINS_V4), dtype=torch.float32)
    seat_mask = torch.zeros((bsz, MAX_PLAYERS), dtype=torch.bool)
    counts = [2, 3, 4, 8]

    for i in range(bsz):
        n = counts[i % len(counts)]
        seat_mask[i, :n] = True
        if i % 8 == 0:
            # Degenerate all-way tie on a single bin
            pmf[i, :n, :, (i * 3) % HORIZON_PMF_BINS_V4] = 1.0
        elif i % 8 == 1:
            # Sparse 2-bin ties with exact zeros on all other bins
            pmf[i, :n, :, 0] = 0.4
            pmf[i, :n, :, 15] = 0.6
        elif i % 8 == 2:
            # Identical random PMFs across active seats (heavy multi-way ties)
            shared = torch.softmax(torch.randn(HORIZON_MODES_V4, HORIZON_PMF_BINS_V4) * 2.0, dim=-1)
            pmf[i, :n] = shared.unsqueeze(0).expand(n, -1, -1)
        else:
            pmf[i, :n] = torch.softmax(torch.randn(n, HORIZON_MODES_V4, HORIZON_PMF_BINS_V4), dim=-1)

    pmf_vec = pmf.clone().requires_grad_(True)
    pmf_ref = pmf.clone().requires_grad_(True)

    out_vec = compute_exact_tie_splitting_win_probs(pmf_vec, seat_mask)
    out_ref = _reference_tie_splitting_win_probs(pmf_ref, seat_mask)

    max_abs_diff = float((out_vec - out_ref).abs().max().item())
    assert max_abs_diff < 1e-5, f"Vectorized tie-splitting max abs diff {max_abs_diff:.3e} >= 1e-5"
    assert torch.allclose(out_vec.sum(dim=-1), torch.ones((bsz, HORIZON_MODES_V4)), atol=1e-5)
    assert torch.all(out_vec.permute(0, 2, 1)[~seat_mask] == 0.0)

    # Verify exact gradient parity (including zero-probability bins)
    weights = torch.randn_like(out_vec)
    (out_vec * weights).sum().backward()
    (out_ref * weights).sum().backward()
    assert pmf_vec.grad is not None and torch.isfinite(pmf_vec.grad).all()
    grad_diff = float((pmf_vec.grad - pmf_ref.grad).abs().max().item())
    assert grad_diff < 1e-5, f"Vectorized tie-splitting grad max diff {grad_diff:.3e} >= 1e-5"


@pytest.mark.parametrize("arch_variant", [0, 1])
def test_ftn4_fast_paths_and_split_aux_heads(arch_variant: int):
    """Verify compute_v_after=False default, policy_only, value_only, and split decision/afterstate aux heads."""
    torch.manual_seed(808 + arch_variant)
    model = PolicyValueNetV4(use_horizon_mixture=(arch_variant == 1)).eval()
    _perturb_model_weights(model, seed=808 + arch_variant)
    obs, subphase = _make_synthetic_v4_batch(8, seed=808 + arch_variant)

    with torch.no_grad():
        full = model.forward_decision(**obs, subphase=subphase, return_aux="all", compute_v_after=True)
        dec_default = model.forward_decision(**obs, subphase=subphase, return_aux=True)
        pol_only = model.forward_decision(**obs, subphase=subphase, policy_only=True)
        val_only = model.forward_decision(**obs, subphase=subphase, value_only=True)
        aft_default = model.forward_afterstate(
            seat_cards=obs["seat_cards"],
            seat_scalars=obs["seat_scalars"],
            mkt_cards=obs["mkt_cards"],
            mkt_mask=obs["mkt_mask"],
            mkt_scalars=obs["mkt_scalars"],
            unseen_cards=obs["unseen_cards"],
            global_scalars=obs["global_scalars"],
            active_seats=obs["active_seats"],
            return_aux=True,
        )

    assert "v_after" not in dec_default
    assert {"aux_final_fame_dist", "aux_margin", "aux_rem_rounds"}.issubset(dec_default.keys())
    assert "aux_flip_moments" not in dec_default and "aux_next_flip_pmf" not in dec_default

    assert set(pol_only.keys()) == {"logits"}
    assert set(val_only.keys()) == {"v_dec", "v_dec_log_probs", "v_vec", "v_log_probs"}

    assert {"aux_flip_moments", "aux_next_flip_pmf"}.issubset(aft_default.keys())
    assert "aux_final_fame_dist" not in aft_default and "aux_margin" not in aft_default and "aux_rem_rounds" not in aft_default

    assert torch.equal(dec_default["logits"], full["logits"])
    assert torch.equal(dec_default["v_dec"], full["v_dec"])
    assert torch.equal(pol_only["logits"], full["logits"])
    assert torch.equal(val_only["v_dec"], full["v_dec"])
    assert torch.equal(dec_default["aux_final_fame_dist"], full["aux_final_fame_dist"])
    assert torch.equal(dec_default["aux_margin"], full["aux_margin"])
    assert torch.equal(dec_default["aux_rem_rounds"], full["aux_rem_rounds"])
    assert torch.allclose(aft_default["aux_flip_moments"], full["aux_flip_moments"], atol=1e-6)
    assert torch.allclose(aft_default["aux_next_flip_pmf"], full["aux_next_flip_pmf"], atol=1e-6)


@pytest.mark.parametrize("arch_variant", [0, 1])
def test_pytorch_vs_rust_ftn4_large_parity(arch_variant: int):
    """Verify PyTorch f16-roundtrip vs Rust FTN4-Large parity (< 5e-4, 100% argmax match)."""
    try:
        import fliptoons_py
    except ImportError:
        pytest.skip("fliptoons_py is not installed")

    if not hasattr(fliptoons_py, "eval_ftn4_bin_parity"):
        pytest.skip("fliptoons_py.eval_ftn4_bin_parity not yet exposed")

    torch.manual_seed(155 + arch_variant)
    static_props = torch.randn(CARD_BINS_V4, STATIC_CARD_PROPS_DIM_V4)
    model = PolicyValueNetV4(
        use_horizon_mixture=(arch_variant == 1),
        static_card_props=static_props,
        model_scale="large",
    ).eval()
    _perturb_model_weights(model, seed=700 + arch_variant)

    expected_params = model.expected_inference_param_count()
    assert model.inference_param_count() == expected_params
    assert 2_400_000 <= expected_params <= 3_200_000

    blob = export_ftn4_bytes(model, compute_crc=True)
    assert len(blob) == FTN4_HEADER_BYTES + expected_params * 2

    hdr = parse_ftn4_header(blob)
    assert hdr["d_card"] == 64
    assert hdr["d_tok"] == 96
    assert hdr["attn_layers"] == 3
    assert hdr["attn_heads"] == 6
    assert hdr["ffn_dim"] == 256
    assert hdr["d_trunk"] == 384
    assert hdr["res_blocks"] == 6
    assert hdr["d_v"] == 96
    assert hdr["num_params"] == expected_params

    model_f16 = roundtrip_ftn4_model(model)
    assert model_f16.d_card == 64 and model_f16.d_tok == 96 and model_f16.d_trunk == 384

    obs, subphase = _make_synthetic_v4_batch(20, seed=156 + arch_variant)
    rust_res = fliptoons_py.eval_ftn4_bin_parity(
        blob,
        obs["seat_cards"].numpy(),
        obs["seat_scalars"].numpy(),
        obs["mkt_cards"].numpy(),
        obs["mkt_mask"].numpy(),
        obs["mkt_scalars"].numpy(),
        obs["unseen_cards"].numpy(),
        obs["global_scalars"].numpy(),
        obs["obs_dismiss"].numpy(),
        obs["active_seats"].numpy(),
        subphase.numpy().astype(np.int32),
    )

    if isinstance(rust_res, dict):
        rust_logits = np.asarray(rust_res["logits"], dtype=np.float32)
        rust_v_dec = np.asarray(rust_res["v_dec"], dtype=np.float32)
        rust_v_after = np.asarray(rust_res["v_after"], dtype=np.float32)
    else:
        rust_logits, rust_v_dec, rust_v_after = (np.asarray(x, dtype=np.float32) for x in rust_res[:3])

    with torch.no_grad():
        pt = model_f16.forward_decision(**obs, subphase=subphase, compute_v_after=True)

    pt_logits = pt["logits"].numpy()
    pt_v_dec = pt["v_dec"].numpy()
    pt_v_after = pt["v_after"].numpy()

    active_mask = pt_logits > -1e8
    assert np.array_equal(active_mask, rust_logits > -1e8), "FTN4-Large subphase gate mask mismatch vs Rust"

    max_logit_err = float(np.abs(pt_logits[active_mask] - rust_logits[active_mask]).max())
    max_vdec_err = float(np.abs(pt_v_dec - rust_v_dec).max())
    max_vafter_err = float(np.abs(pt_v_after - rust_v_after).max())

    pt_masked = np.where(active_mask, pt_logits, -1e9)
    rs_masked = np.where(active_mask, rust_logits, -1e9)
    argmax_agree = float((pt_masked.argmax(axis=1) == rs_masked.argmax(axis=1)).mean())

    assert max_logit_err < 5e-4, f"FTN4-Large var={arch_variant} max logit err {max_logit_err:.3e} >= 5e-4"
    assert max_vdec_err < 5e-4, f"FTN4-Large var={arch_variant} max V_dec err {max_vdec_err:.3e} >= 5e-4"
    assert max_vafter_err < 5e-4, f"FTN4-Large var={arch_variant} max V_after err {max_vafter_err:.3e} >= 5e-4"
    assert argmax_agree == 1.0, f"FTN4-Large var={arch_variant} argmax agreement {argmax_agree:.4f} < 1.0"
