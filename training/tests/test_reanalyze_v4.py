from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch

from training.export_weights_v4 import (
    export_ftn4_file,
    load_ftn4_file,
    parse_ftn4_header,
)
from training.model import MAX_PLAYERS, NUM_RL_SUBPHASES
from training.model_v4 import (
    CARD_BINS_V4,
    EMPTY_CARD_ID_V4,
    EXPECTED_V4_PARAMS_VAR0,
    F_DISMISS_V4,
    F_GLOBAL_SCALARS_V4,
    F_MKT_SCALARS_V4,
    F_SEAT_SCALARS_V4,
    GLOB_IDX_FINAL_FLIP,
    GLOB_IDX_IS_AFTERSTATE,
    GLOB_IDX_SUBPHASE_START,
    MARKET_SLOTS_V4,
    NUM_ACTIONS_V4,
    PolicyValueNetV4,
    STATIC_CARD_PROPS_DIM_V4,
)
from training.reanalyze_v4 import (
    ReanalyzeV4Config,
    compute_anchor_kl_loss,
    compute_cosine_lr,
    compute_masked_value_ce,
    compute_policy_distillation_ce,
    load_initial_v4_model,
    load_reanalyze_shards,
    run_reanalyze_v4,
)


def _legal_actions_for_subphase(sp: int, n_players: int, n_mkt: int) -> List[int]:
    if sp == 0:
        return list(range(n_mkt)) + list(range(7, 13)) + [146]
    if sp == 1:
        return list(range(n_mkt)) + [146]
    if sp in (2, 5, 6, 9):
        return list(range(7, 13)) + [146]
    if sp == 3:
        return [136 + j for j in range(n_players)] + [146]
    if sp == 4:
        return list(range(67, 73)) + [146]
    if sp == 7:
        return [144, 145]
    if sp == 8:
        return [127 + j for j in range(n_players)] + [135]
    raise ValueError(f"Unknown subphase {sp}")


def _make_synthetic_reanalyze_v4_shard(
    n_dec: int = 48,
    n_after: int = 24,
    seed: int = 0,
    include_afterstates: bool = True,
    include_after_v_rb: bool = True,
    include_subphase: bool = True,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    player_counts = (2, 3, 4)

    seat_cards = np.zeros((n_dec, MAX_PLAYERS, 4, CARD_BINS_V4), dtype=np.uint8)
    seat_scalars = np.zeros((n_dec, MAX_PLAYERS, F_SEAT_SCALARS_V4), dtype=np.float32)
    mkt_cards = np.full((n_dec, MARKET_SLOTS_V4), EMPTY_CARD_ID_V4, dtype=np.uint8)
    mkt_mask = np.zeros((n_dec, MARKET_SLOTS_V4), dtype=np.uint8)
    mkt_scalars = np.zeros((n_dec, MARKET_SLOTS_V4, F_MKT_SCALARS_V4), dtype=np.float32)
    unseen_cards = rng.integers(0, 4, size=(n_dec, CARD_BINS_V4), dtype=np.uint8)
    global_scalars = np.zeros((n_dec, F_GLOBAL_SCALARS_V4), dtype=np.float32)
    obs_dismiss = np.zeros((n_dec, CARD_BINS_V4, F_DISMISS_V4), dtype=np.float32)
    active_seats = np.zeros((n_dec,), dtype=np.uint8)
    seat_mask = np.zeros((n_dec, MAX_PLAYERS), dtype=bool)
    action_mask = np.zeros((n_dec, NUM_ACTIONS_V4), dtype=bool)
    pi_search = np.zeros((n_dec, NUM_ACTIONS_V4), dtype=np.float32)
    v_search_root = np.zeros((n_dec, MAX_PLAYERS), dtype=np.float32)
    z_game = np.zeros((n_dec, MAX_PLAYERS), dtype=np.float32)
    subphase = np.zeros((n_dec,), dtype=np.int32)
    mode_id = np.zeros((n_dec,), dtype=np.int32)
    num_players = np.zeros((n_dec,), dtype=np.int32)

    for i in range(n_dec):
        n = player_counts[i % len(player_counts)]
        m_id = i % 3  # 0=S1, 1=S2, 2=Combined
        sp = i % NUM_RL_SUBPHASES
        active_seats[i] = n
        num_players[i] = n
        mode_id[i] = m_id
        subphase[i] = sp
        seat_mask[i, :n] = True

        for s in range(n):
            owned = rng.choice(CARD_BINS_V4, size=6, replace=False)
            seat_cards[i, s, 0, owned] = rng.integers(1, 4, size=6, dtype=np.uint8)
            seat_cards[i, s, 1, owned[:3]] = 1
            seat_cards[i, s, 2, owned[3:5]] = 1
            seat_cards[i, s, 3, owned[:4]] = 1
            seat_scalars[i, s] = rng.uniform(-0.3, 0.8, size=F_SEAT_SCALARS_V4).astype(np.float32)
            seat_scalars[i, s, 0] = 1.0 if s == 0 else 0.0

        n_mkt = 7 if (i % 2 == 0) else 5
        mkt_mask[i, :n_mkt] = 1
        mkt_cards[i, :n_mkt] = rng.integers(0, CARD_BINS_V4, size=n_mkt, dtype=np.uint8)
        mkt_scalars[i, :n_mkt] = rng.uniform(0.0, 1.0, size=(n_mkt, F_MKT_SCALARS_V4)).astype(np.float32)

        global_scalars[i, 0] = float(unseen_cards[i].sum()) / 110.0
        global_scalars[i, 1 + m_id] = 1.0
        global_scalars[i, 4] = 1.0 if (m_id == 2) else 0.0
        global_scalars[i, 5] = float(n_mkt) / 7.0
        global_scalars[i, GLOB_IDX_FINAL_FLIP] = 0.0
        global_scalars[i, GLOB_IDX_IS_AFTERSTATE] = 0.0
        global_scalars[i, 8] = 1.0 if n == 2 else 0.0
        global_scalars[i, 9] = float((i % 6) + 1) / 10.0
        global_scalars[i, 10] = 1.0 / float(n)
        global_scalars[i, 11] = float(n) / 8.0
        global_scalars[i, GLOB_IDX_SUBPHASE_START + sp] = 1.0
        obs_dismiss[i] = rng.uniform(-0.2, 0.5, size=(CARD_BINS_V4, F_DISMISS_V4)).astype(np.float32)

        legal = _legal_actions_for_subphase(sp, n, n_mkt)
        action_mask[i, legal] = True
        # Sharp learnable target distribution favoring the first legal action
        probs = np.full(len(legal), 0.1 / max(1, len(legal) - 1), dtype=np.float32)
        probs[0] = 0.9
        probs /= probs.sum()
        pi_search[i, legal] = probs

        # Learnable win-prob target favoring seat 0
        v_raw = np.full(n, 0.2 / max(1, n - 1), dtype=np.float32)
        v_raw[0] = 0.8
        v_search_root[i, :n] = v_raw
        z_game[i, 0] = 1.0

    shard: Dict[str, np.ndarray] = {
        "seat_cards": seat_cards,
        "seat_scalars": seat_scalars,
        "mkt_cards": mkt_cards,
        "mkt_mask": mkt_mask,
        "mkt_scalars": mkt_scalars,
        "unseen_cards": unseen_cards,
        "global_scalars": global_scalars,
        "obs_dismiss": obs_dismiss,
        "active_seats": active_seats,
        "action_mask": action_mask,
        "pi_search": pi_search,
        "v_search_root": v_search_root,
        "z_game": z_game,
        "seat_mask": seat_mask,
        "mode_id": mode_id,
        "num_players": num_players,
    }
    if include_subphase:
        shard["subphase"] = subphase

    if include_afterstates and n_after > 0:
        a_sc = np.zeros((n_after, MAX_PLAYERS, 4, CARD_BINS_V4), dtype=np.uint8)
        a_ss = np.zeros((n_after, MAX_PLAYERS, F_SEAT_SCALARS_V4), dtype=np.float32)
        a_mc = np.full((n_after, MARKET_SLOTS_V4), EMPTY_CARD_ID_V4, dtype=np.uint8)
        a_mm = np.zeros((n_after, MARKET_SLOTS_V4), dtype=np.uint8)
        a_ms = np.zeros((n_after, MARKET_SLOTS_V4, F_MKT_SCALARS_V4), dtype=np.float32)
        a_uc = rng.integers(0, 4, size=(n_after, CARD_BINS_V4), dtype=np.uint8)
        a_gs = np.zeros((n_after, F_GLOBAL_SCALARS_V4), dtype=np.float32)
        a_as = np.zeros((n_after,), dtype=np.uint8)
        a_sm = np.zeros((n_after, MAX_PLAYERS), dtype=bool)
        a_z = np.zeros((n_after, MAX_PLAYERS), dtype=np.float32)
        a_vrb = np.zeros((n_after, MAX_PLAYERS), dtype=np.float32)

        for i in range(n_after):
            n = player_counts[i % len(player_counts)]
            m_id = i % 3
            a_as[i] = n
            a_sm[i, :n] = True
            for s in range(n):
                owned = rng.choice(CARD_BINS_V4, size=6, replace=False)
                a_sc[i, s, 0, owned] = rng.integers(1, 4, size=6, dtype=np.uint8)
                a_sc[i, s, 1, owned[:3]] = 1
                a_sc[i, s, 2, owned[3:5]] = 1
                a_sc[i, s, 3, owned[:4]] = 1
                a_ss[i, s] = rng.uniform(-0.3, 0.8, size=F_SEAT_SCALARS_V4).astype(np.float32)
                a_ss[i, s, 0] = 0.0

            n_mkt = 7 if (i % 2 == 0) else 5
            a_mm[i, :n_mkt] = 1
            a_mc[i, :n_mkt] = rng.integers(0, CARD_BINS_V4, size=n_mkt, dtype=np.uint8)
            a_ms[i, :n_mkt] = rng.uniform(0.0, 1.0, size=(n_mkt, F_MKT_SCALARS_V4)).astype(np.float32)

            a_gs[i, 0] = float(a_uc[i].sum()) / 110.0
            a_gs[i, 1 + m_id] = 1.0
            a_gs[i, 5] = float(n_mkt) / 7.0
            a_gs[i, GLOB_IDX_FINAL_FLIP] = 1.0 if (i % 4 == 0) else 0.0
            a_gs[i, GLOB_IDX_IS_AFTERSTATE] = 1.0
            a_gs[i, 8] = 1.0 if n == 2 else 0.0
            a_gs[i, 9] = float((i % 6) + 1) / 10.0
            a_gs[i, 10] = 1.0 / float(n)
            a_gs[i, 11] = float(n) / 8.0

            v_raw = np.full(n, 0.25 / max(1, n - 1), dtype=np.float32)
            v_raw[0] = 0.75
            a_vrb[i, :n] = v_raw
            a_z[i, 0] = 1.0

        shard.update(
            {
                "after_seat_cards": a_sc,
                "after_seat_scalars": a_ss,
                "after_mkt_cards": a_mc,
                "after_mkt_mask": a_mm,
                "after_mkt_scalars": a_ms,
                "after_unseen_cards": a_uc,
                "after_global_scalars": a_gs,
                "after_active_seats": a_as,
                "after_seat_mask": a_sm,
                "after_z": a_z,
            }
        )
        if include_after_v_rb:
            shard["after_v_rb"] = a_vrb

    return shard


@pytest.mark.parametrize("model_scale", ["base", "large"])
def test_reanalyze_v4_distillation_loss_decrease_and_rust_parity(model_scale: str, tmp_path: Path):
    import fliptoons_py

    assert hasattr(fliptoons_py, "eval_ftn4_bin_parity"), "fliptoons_py.eval_ftn4_bin_parity is required"

    shard_dir = tmp_path / f"shards_{model_scale}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    s0 = _make_synthetic_reanalyze_v4_shard(n_dec=48, n_after=24, seed=101)
    s1 = _make_synthetic_reanalyze_v4_shard(n_dec=48, n_after=24, seed=202)
    np.savez(shard_dir / "shard_000.npz", **s0)
    np.savez(shard_dir / "shard_001.npz", **s1)

    out_dir = tmp_path / f"out_{model_scale}"
    cfg = ReanalyzeV4Config(
        shards=(str(shard_dir),),
        seed=7,
        model_scale=model_scale,
        epochs=2,
        batch_size=32,
        lr=1e-3,
        warmup_frac=0.1,
        min_lr_frac=0.1,
        alpha_z=0.35,
        alpha_after_z=0.35,
        beta_kl=0.01,
        vf_dec_coef=0.5,
        vf_after_coef=0.5,
        val_frac=0.15,
        output_dir=str(out_dir),
        device="cpu",
        use_amp=False,
    )
    res = run_reanalyze_v4(cfg)

    assert res["model_scale"] == model_scale
    assert res["arch_variant"] == 0
    assert len(res["history"]) == 2
    ep1, ep2 = res["history"]

    for ep in (ep1, ep2):
        for key in (
            "train_loss",
            "train_pi_ce",
            "train_pi_kl",
            "train_v_dec_ce",
            "train_v_after_ce",
            "val_loss",
            "val_pi_ce",
            "val_pi_kl",
            "val_v_dec_ce",
            "val_v_after_ce",
        ):
            assert np.isfinite(ep[key]), f"{model_scale}: non-finite metric {key}={ep[key]}"

    assert ep2["train_loss"] < ep1["train_loss"], (
        f"{model_scale}: expected train_loss to decrease ({ep1['train_loss']:.4f} -> {ep2['train_loss']:.4f})"
    )
    assert ep2["val_loss"] < ep1["val_loss"], (
        f"{model_scale}: expected val_loss to decrease ({ep1['val_loss']:.4f} -> {ep2['val_loss']:.4f})"
    )

    latest_pt = Path(res["latest_pt"])
    latest_bin = Path(res["latest_bin"])
    assert latest_pt.exists() and latest_bin.exists()
    assert (out_dir / "metrics.jsonl").exists()

    blob = latest_bin.read_bytes()
    hdr = parse_ftn4_header(blob)
    assert hdr["arch_variant"] == 0
    if model_scale == "base":
        assert hdr["num_params"] == EXPECTED_V4_PARAMS_VAR0
        assert hdr["d_card"] == 48 and hdr["d_tok"] == 64 and hdr["d_trunk"] == 256
    else:
        assert 2_400_000 <= hdr["num_params"] <= 3_200_000
        assert hdr["d_card"] == 64 and hdr["d_tok"] == 96 and hdr["d_trunk"] == 384

    # PyTorch f16-roundtrip vs Rust FTN4 parity check (< 5e-4)
    model_f16 = load_ftn4_file(latest_bin, verify_crc=True).eval()
    eval_shard = _make_synthetic_reanalyze_v4_shard(n_dec=20, n_after=0, seed=909, include_afterstates=False)
    rust_res = fliptoons_py.eval_ftn4_bin_parity(
        blob,
        eval_shard["seat_cards"],
        eval_shard["seat_scalars"],
        eval_shard["mkt_cards"],
        eval_shard["mkt_mask"],
        eval_shard["mkt_scalars"],
        eval_shard["unseen_cards"],
        eval_shard["global_scalars"],
        eval_shard["obs_dismiss"],
        eval_shard["active_seats"],
        eval_shard["subphase"],
    )
    if isinstance(rust_res, dict):
        rust_logits = np.asarray(rust_res["logits"], dtype=np.float32)
        rust_v_dec = np.asarray(rust_res["v_dec"], dtype=np.float32)
        rust_v_after = np.asarray(rust_res["v_after"], dtype=np.float32)
    else:
        rust_logits, rust_v_dec, rust_v_after = (np.asarray(x, dtype=np.float32) for x in rust_res[:3])

    obs_t = {
        k: torch.from_numpy(eval_shard[k])
        for k in (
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
    }
    subphase_t = torch.from_numpy(eval_shard["subphase"])
    with torch.no_grad():
        pt = model_f16.forward_decision(**obs_t, subphase=subphase_t, compute_v_after=True)

    pt_logits = pt["logits"].numpy()
    pt_v_dec = pt["v_dec"].numpy()
    pt_v_after = pt["v_after"].numpy()

    active_mask = pt_logits > -1e8
    assert np.array_equal(active_mask, rust_logits > -1e8)

    max_logit_err = float(np.abs(pt_logits[active_mask] - rust_logits[active_mask]).max())
    max_vdec_err = float(np.abs(pt_v_dec - rust_v_dec).max())
    max_vafter_err = float(np.abs(pt_v_after - rust_v_after).max())

    pt_masked = np.where(active_mask, pt_logits, -1e9)
    rs_masked = np.where(active_mask, rust_logits, -1e9)
    argmax_agree = float((pt_masked.argmax(axis=1) == rs_masked.argmax(axis=1)).mean())

    assert max_logit_err < 5e-4, f"{model_scale} max logit err {max_logit_err:.3e} >= 5e-4"
    assert max_vdec_err < 5e-4, f"{model_scale} max V_dec err {max_vdec_err:.3e} >= 5e-4"
    assert max_vafter_err < 5e-4, f"{model_scale} max V_after err {max_vafter_err:.3e} >= 5e-4"
    assert argmax_agree == 1.0, f"{model_scale} argmax agreement {argmax_agree:.4f} < 1.0"


def test_reanalyze_v4_init_from_checkpoint_and_bin(tmp_path: Path):
    torch.manual_seed(123)
    static_props = torch.randn(CARD_BINS_V4, STATIC_CARD_PROPS_DIM_V4)
    large_model = PolicyValueNetV4(model_scale="large", static_card_props=static_props)
    pt_path = tmp_path / "init_large.pt"
    torch.save({"model_state_dict": large_model.state_dict()}, pt_path)

    # Auto-detects large scale from state_dict even when default model_scale="base"
    loaded_pt = load_initial_v4_model(init_checkpoint=pt_path, model_scale="base")
    assert loaded_pt.model_scale == "large"
    assert loaded_pt.d_card == 64 and loaded_pt.d_tok == 96 and loaded_pt.d_trunk == 384
    assert loaded_pt.static_card_props is not None

    base_model = PolicyValueNetV4(model_scale="base")
    bin_path = export_ftn4_file(base_model, tmp_path / "init_base.bin")
    loaded_bin = load_initial_v4_model(init_bin=bin_path, model_scale="large")
    assert loaded_bin.model_scale == "base"
    assert loaded_bin.d_card == 48 and loaded_bin.d_tok == 64 and loaded_bin.d_trunk == 256


def test_reanalyze_v4_optional_afterstates_and_fallback_targets(tmp_path: Path):
    # 1. No afterstates and no explicit subphase key (inferred from global_scalars)
    no_aft_path = tmp_path / "no_aft.npz"
    np.savez(
        no_aft_path,
        **_make_synthetic_reanalyze_v4_shard(
            n_dec=24, n_after=0, seed=11, include_afterstates=False, include_subphase=False
        ),
    )
    dec, aft = load_reanalyze_shards(no_aft_path)
    assert aft is None
    assert dec["subphase"].shape == (24,)

    res_no_aft = run_reanalyze_v4(
        ReanalyzeV4Config(
            shards=(str(no_aft_path),),
            epochs=1,
            batch_size=12,
            val_frac=0.2,
            output_dir=str(tmp_path / "out_no_aft"),
            device="cpu",
            use_amp=False,
        )
    )
    assert res_no_aft["history"][0]["train_afterstates"] == 0
    assert res_no_aft["history"][0]["val_v_after_ce"] == 0.0

    # 2. Afterstates present without after_v_rb (falls back to after_z)
    no_vrb_path = tmp_path / "no_vrb.npz"
    np.savez(
        no_vrb_path,
        **_make_synthetic_reanalyze_v4_shard(
            n_dec=24, n_after=16, seed=12, include_afterstates=True, include_after_v_rb=False
        ),
    )
    _, aft2 = load_reanalyze_shards(no_vrb_path)
    assert aft2 is not None and "after_v_rb" not in aft2

    res_no_vrb = run_reanalyze_v4(
        ReanalyzeV4Config(
            shards=(str(no_vrb_path),),
            epochs=1,
            batch_size=12,
            val_frac=0.25,
            output_dir=str(tmp_path / "out_no_vrb"),
            device="cpu",
            use_amp=False,
        )
    )
    assert res_no_vrb["history"][0]["val_v_after_ce"] > 0.0


def test_reanalyze_v4_losses_and_cosine_lr_math():
    torch.manual_seed(99)
    bsz = 8
    am = torch.zeros((bsz, NUM_ACTIONS_V4), dtype=torch.bool)
    am[:, :5] = True

    logits = torch.full((bsz, NUM_ACTIONS_V4), -1.0e9, dtype=torch.float32)
    logits[:, :5] = torch.randn((bsz, 5))
    logits.requires_grad_(True)

    anchor = logits.detach().clone()
    kl_zero = compute_anchor_kl_loss(logits, anchor, am)
    assert float(kl_zero.item()) == pytest.approx(0.0, abs=1e-6)

    anchor_diff = anchor.clone()
    anchor_diff[:, :5] += 0.5
    kl_pos = compute_anchor_kl_loss(logits, anchor_diff, am)
    assert float(kl_pos.item()) > 0.0

    pi_search = torch.zeros((bsz, NUM_ACTIONS_V4), dtype=torch.float32)
    pi_search[:, :5] = torch.softmax(torch.randn((bsz, 5)), dim=-1)
    pi_ce, kl_s = compute_policy_distillation_ce(logits, pi_search, am)
    assert torch.isfinite(pi_ce) and torch.isfinite(kl_s)
    (pi_ce + 0.02 * kl_pos).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    sm = torch.zeros((bsz, MAX_PLAYERS), dtype=torch.bool)
    sm[:, :3] = True
    v_logits = torch.randn((bsz, MAX_PLAYERS), requires_grad=True)
    v_lp = torch.where(
        sm,
        torch.log_softmax(v_logits.masked_fill(~sm, float("-inf")), dim=-1),
        torch.zeros_like(v_logits),
    )
    v_tgt = torch.zeros((bsz, MAX_PLAYERS))
    v_tgt[:, :3] = torch.tensor([0.6, 0.3, 0.1])
    v_ce = compute_masked_value_ce(v_lp, v_tgt, sm)
    assert torch.isfinite(v_ce)
    v_ce.backward()
    assert v_logits.grad is not None and torch.isfinite(v_logits.grad).all()

    # Cosine LR schedule: warmup to peak, then decay to min_lr_frac * base_lr
    lr_start = compute_cosine_lr(1e-4, step=0, total_steps=100, warmup_frac=0.1, min_lr_frac=0.05)
    lr_peak = compute_cosine_lr(1e-4, step=9, total_steps=100, warmup_frac=0.1, min_lr_frac=0.05)
    lr_end = compute_cosine_lr(1e-4, step=100, total_steps=100, warmup_frac=0.1, min_lr_frac=0.05)
    assert lr_start < lr_peak
    assert lr_peak == pytest.approx(1e-4, rel=1e-6)
    assert lr_end == pytest.approx(5e-6, rel=1e-6)
