from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from training.export_weights import export_f16_v3_file, load_f16_file
from training.model import F_GLOBAL, F_SEAT, MAX_PLAYERS, NUM_ACTIONS, SUBPHASE_MARKET_ACTION
from training.model_v3 import PolicyValueNetV3
from training.reanalyze_v3 import (
    ReanalyzeReplayBuffer,
    ReanalyzeV3Config,
    distill_epoch,
    fit_prior_temperature,
    run_reanalyze,
)
from training.train_ppo_v3 import (
    PPOv3Config,
    build_arg_parser as build_ppo_v3_arg_parser,
    compute_kl_anchor_loss,
    load_kl_anchor_model,
)


def _make_synthetic_reanalyze_batch(
    num_decisions: int = 96,
    num_afterstates: int = 32,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    obs_seat = rng.normal(0.0, 0.5, size=(num_decisions, MAX_PLAYERS, F_SEAT)).astype(np.float32)
    obs_global = rng.normal(0.0, 0.5, size=(num_decisions, F_GLOBAL)).astype(np.float32)
    num_players = rng.choice(np.array([2, 3, 4], dtype=np.int32), size=num_decisions)

    seat_mask = np.zeros((num_decisions, MAX_PLAYERS), dtype=bool)
    for i, n_p in enumerate(num_players):
        seat_mask[i, :n_p] = True
        obs_seat[i, n_p:, :] = 0.0

    # MarketAction subphase: legal actions in [0..5) + pass (84)
    subphase = np.full((num_decisions,), SUBPHASE_MARKET_ACTION, dtype=np.int32)
    action_mask = np.zeros((num_decisions, NUM_ACTIONS), dtype=bool)
    pi_search = np.zeros((num_decisions, NUM_ACTIONS), dtype=np.float32)
    v_search_root = np.zeros((num_decisions, MAX_PLAYERS), dtype=np.float32)
    z_game = np.zeros((num_decisions, MAX_PLAYERS), dtype=np.float32)

    for i in range(num_decisions):
        legal = np.array([0, 1, 2, 3, 4, 84], dtype=np.int64)
        action_mask[i, legal] = True
        # Deterministic peaked target conditioned on obs_global[i, 0] so the network can learn it cleanly.
        target_slot = int(i % 4)
        logits_tgt = np.full(legal.shape[0], -2.0, dtype=np.float32)
        logits_tgt[target_slot] = 2.5
        probs = np.exp(logits_tgt - logits_tgt.max())
        probs /= probs.sum()
        pi_search[i, legal] = probs

        n_p = int(num_players[i])
        winner = int(i % n_p)
        v_s = np.full(n_p, 0.15 / max(1, n_p - 1), dtype=np.float32)
        v_s[winner] = 0.85
        v_search_root[i, :n_p] = v_s
        z_game[i, winner] = 1.0

    round_num = rng.integers(1, 7, size=num_decisions, dtype=np.int32)

    after_obs_seat = rng.normal(0.0, 0.5, size=(num_afterstates, MAX_PLAYERS, F_SEAT)).astype(np.float32)
    after_obs_global = rng.normal(0.0, 0.5, size=(num_afterstates, F_GLOBAL)).astype(np.float32)
    after_n = rng.choice(np.array([2, 3, 4], dtype=np.int32), size=num_afterstates)
    after_seat_mask = np.zeros((num_afterstates, MAX_PLAYERS), dtype=bool)
    after_z = np.zeros((num_afterstates, MAX_PLAYERS), dtype=np.float32)
    for k in range(num_afterstates):
        n_p = int(after_n[k])
        after_seat_mask[k, :n_p] = True
        after_obs_seat[k, n_p:, :] = 0.0
        after_z[k, int(k % n_p)] = 1.0

    return {
        "obs_seat": obs_seat,
        "obs_global": obs_global,
        "seat_mask": seat_mask,
        "action_mask": action_mask,
        "subphase": subphase,
        "pi_search": pi_search,
        "v_search_root": v_search_root,
        "z_game": z_game,
        "round_num": round_num,
        "num_players": num_players,
        "after_obs_seat": after_obs_seat,
        "after_obs_global": after_obs_global,
        "after_seat_mask": after_seat_mask,
        "after_z": after_z,
    }


def test_kl_anchor_loss_and_ppo_v3_cli_flags(tmp_path: Path) -> None:
    torch.manual_seed(7)
    device = torch.device("cpu")

    # Verify CLI & config defaults preserve Stage 1 behavior when omitted
    args = build_ppo_v3_arg_parser().parse_args([])
    assert args.kl_anchor_bin is None
    assert args.beta_anchor == 0.0
    default_cfg = PPOv3Config()
    assert default_cfg.kl_anchor_bin is None
    assert default_cfg.beta_anchor == 0.0

    # Export FTN3 anchor and reload via load_kl_anchor_model (frozen, eval)
    base_model = PolicyValueNetV3().eval()
    anchor_path = export_f16_v3_file(base_model, tmp_path / "anchor_v3.bin")
    anchor_net = load_kl_anchor_model(anchor_path, device)
    assert not anchor_net.training
    assert all(not p.requires_grad for p in anchor_net.parameters())

    # Start policy with identical weights to the loaded f16 anchor -> KL must be ~0
    policy_net = copy.deepcopy(anchor_net).train()
    for p in policy_net.parameters():
        p.requires_grad_(True)

    batch = _make_synthetic_reanalyze_batch(num_decisions=16, num_afterstates=0, seed=11)
    t_seat = torch.from_numpy(batch["obs_seat"])
    t_glob = torch.from_numpy(batch["obs_global"])
    t_sm = torch.from_numpy(batch["seat_mask"])
    t_sp = torch.from_numpy(batch["subphase"])
    t_am = torch.from_numpy(batch["action_mask"])
    valid = torch.ones((16,), dtype=torch.bool)

    with torch.no_grad():
        anchor_logits = anchor_net(t_seat, t_glob, t_sm, t_sp)["logits"]

    same_logits = policy_net(t_seat, t_glob, t_sm, t_sp)["logits"]
    kl_same = compute_kl_anchor_loss(same_logits, anchor_logits, t_am, valid)
    assert torch.isfinite(kl_same)
    assert kl_same.item() < 1e-6

    # Perturb policy heads so policy diverges from frozen anchor -> strictly positive KL + finite grad
    with torch.no_grad():
        policy_net.q_market_hire.weight.add_(0.5)
        policy_net.b_market_hire.add_(torch.tensor([1.0, -1.0, 0.5, -0.5, 0.25]))

    div_logits = policy_net(t_seat, t_glob, t_sm, t_sp)["logits"]
    kl_div = compute_kl_anchor_loss(div_logits, anchor_logits, t_am, valid)
    assert torch.isfinite(kl_div)
    assert kl_div.item() > 1e-2

    kl_div.backward()
    assert policy_net.b_market_hire.grad is not None
    assert torch.isfinite(policy_net.b_market_hire.grad).all()
    assert all(p.grad is None for p in anchor_net.parameters())


def test_reanalyze_replay_buffer_ring_eviction_and_shapes() -> None:
    buf = ReanalyzeReplayBuffer(max_buffer_transitions=10, max_afterstate_transitions=5)
    assert len(buf) == 0
    assert buf.num_afterstates == 0

    # Insert 6 decisions (round_num = 1..6) and 3 afterstates
    b1 = _make_synthetic_reanalyze_batch(num_decisions=6, num_afterstates=3, seed=1)
    b1["round_num"][:] = np.arange(1, 7, dtype=np.int32)
    b1["after_z"][:, 0] = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    n_d, n_a = buf.add_batch(b1)
    assert (n_d, n_a) == (6, 3)
    assert len(buf) == 6
    assert buf.num_afterstates == 3

    # Wrap-around insert: 7 more decisions (round_num = 7..13) and 4 more afterstates
    b2 = _make_synthetic_reanalyze_batch(num_decisions=7, num_afterstates=4, seed=2)
    b2["round_num"][:] = np.arange(7, 14, dtype=np.int32)
    b2["after_z"][:, 0] = np.array([0.4, 0.5, 0.6, 0.7], dtype=np.float32)
    buf.add_batch(b2)
    assert len(buf) == 10
    assert buf.num_afterstates == 5

    # Oldest 3 decisions (1, 2, 3) must be evicted; remaining set must be 4..13
    assert set(buf.round_num[: len(buf)].tolist()) == set(range(4, 14))
    assert np.allclose(sorted(buf.after_z[: buf.num_afterstates, 0].tolist()), [0.3, 0.4, 0.5, 0.6, 0.7])

    # Oversized batch (> capacity) keeps only the tail `capacity` items
    b3 = _make_synthetic_reanalyze_batch(num_decisions=15, num_afterstates=8, seed=3)
    b3["round_num"][:] = np.arange(100, 115, dtype=np.int32)
    buf.add_batch(b3)
    assert len(buf) == 10
    assert buf.num_afterstates == 5
    assert buf.round_num.tolist() == list(range(105, 115))

    rng = np.random.default_rng(99)
    dec_sample = buf.sample_decisions(8, rng=rng)
    assert dec_sample["obs_seat"].shape == (8, MAX_PLAYERS, F_SEAT)
    assert dec_sample["obs_global"].shape == (8, F_GLOBAL)
    assert dec_sample["seat_mask"].shape == (8, MAX_PLAYERS)
    assert dec_sample["action_mask"].shape == (8, NUM_ACTIONS)
    assert dec_sample["subphase"].shape == (8,)
    assert dec_sample["pi_search"].shape == (8, NUM_ACTIONS)
    assert dec_sample["v_search_root"].shape == (8, MAX_PLAYERS)
    assert dec_sample["z_game"].shape == (8, MAX_PLAYERS)
    assert dec_sample["round_num"].shape == (8,)
    assert dec_sample["num_players"].shape == (8,)

    aft_sample = buf.sample_afterstates(4, rng=rng)
    assert aft_sample["after_obs_seat"].shape == (4, MAX_PLAYERS, F_SEAT)
    assert aft_sample["after_obs_global"].shape == (4, F_GLOBAL)
    assert aft_sample["after_seat_mask"].shape == (4, MAX_PLAYERS)
    assert aft_sample["after_z"].shape == (4, MAX_PLAYERS)


def test_distill_epoch_strictly_reduces_losses_without_nans() -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")
    model = PolicyValueNetV3().to(device)
    prev_model = copy.deepcopy(model).to(device).eval()
    for p in prev_model.parameters():
        p.requires_grad_(False)

    buf = ReanalyzeReplayBuffer(max_buffer_transitions=128, max_afterstate_transitions=64)
    batch = _make_synthetic_reanalyze_batch(num_decisions=64, num_afterstates=32, seed=42)
    buf.add_batch(batch)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    rng = np.random.default_rng(42)

    epoch_stats = []
    for _ in range(12):
        stats = distill_epoch(
            model=model,
            prev_model=prev_model,
            optimizer=optimizer,
            scaler=scaler,
            replay_buffer=buf,
            batch_size=32,
            v_mix_alpha=0.5,
            vf_dec_coef=0.5,
            vf_after_coef=0.5,
            beta_prev_kl=0.01,
            max_grad_norm=0.5,
            device=device,
            amp_enabled=False,
            rng=rng,
        )
        for k, v in stats.items():
            assert np.isfinite(v), f"Non-finite metric {k}={v}"
        epoch_stats.append(stats)

    first = epoch_stats[0]
    last = epoch_stats[-1]
    assert last["kl_to_search"] < first["kl_to_search"], f"kl_to_search did not decrease: {first} -> {last}"
    assert last["v_dec_ce"] < first["v_dec_ce"], f"v_dec_ce did not decrease: {first} -> {last}"
    assert last["v_after_ce"] < first["v_after_ce"], f"v_after_ce did not decrease: {first} -> {last}"
    assert last["kl_prev"] > 0.0


def test_fit_prior_temperature_recovers_known_temperature() -> None:
    rng = np.random.default_rng(2026)
    n_samples = 512
    action_mask = np.zeros((n_samples, NUM_ACTIONS), dtype=bool)
    for i in range(n_samples):
        legal = rng.choice(NUM_ACTIONS, size=6, replace=False)
        action_mask[i, legal] = True

    raw_logits = rng.normal(0.0, 2.0, size=(n_samples, NUM_ACTIONS)).astype(np.float32)
    # Put extreme sentinel values on illegal actions to ensure strict masking
    raw_logits[~action_mask] = -1.0e9

    for true_t in (0.75, 1.45, 2.35):
        scaled = np.where(action_mask, raw_logits / true_t, -np.inf)
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        exp_l = np.where(action_mask, np.exp(shifted), 0.0)
        pi_search = (exp_l / exp_l.sum(axis=-1, keepdims=True)).astype(np.float32)

        est_t, best_ce = fit_prior_temperature(raw_logits, pi_search, action_mask)
        assert np.isfinite(best_ce)
        assert abs(est_t - true_t) <= 0.05, f"Expected T*={true_t}, got {est_t:.4f}"


def test_run_reanalyze_end_to_end_synthetic_and_export(tmp_path: Path) -> None:
    init_model = PolicyValueNetV3().eval()
    init_bin = export_f16_v3_file(init_model, tmp_path / "init_150m.bin")

    call_log = []

    def fake_batch_fn(**kwargs):
        call_log.append(kwargs)
        assert isinstance(kwargs["bin_bytes"], (bytes, bytearray))
        assert len(kwargs["bin_bytes"]) > 0
        assert isinstance(kwargs["num_threads"], int)
        return _make_synthetic_reanalyze_batch(num_decisions=40, num_afterstates=16, seed=kwargs["seed"])

    out_dir = tmp_path / "stage2_out"
    cfg = ReanalyzeV3Config(
        seed=7,
        init_bin=str(init_bin),
        generations=2,
        games_per_gen=10,
        epochs_per_gen=2,
        batch_size=16,
        max_buffer_transitions=128,
        max_afterstate_transitions=64,
        lr=1e-3,
        use_amp=False,
        output_dir=str(out_dir),
        device="cpu",
    )

    res = run_reanalyze(cfg, batch_fn=fake_batch_fn)
    assert len(call_log) == 2
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "gen_1.bin").exists()
    assert (out_dir / "gen_2.bin").exists()
    assert (out_dir / "latest.bin").exists()

    # Verify exported FTN3 binaries reload cleanly as PolicyValueNetV3
    reloaded = load_f16_file(out_dir / "gen_2.bin")
    assert isinstance(reloaded, PolicyValueNetV3)

    # Verify metrics.jsonl contains T_prior and all loss keys for both generations
    lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec2 = json.loads(lines[1])
    assert rec2["generation"] == 2
    assert 0.5 <= rec2["t_prior"] <= 3.0
    assert np.isfinite(rec2["kl_to_search"])
    assert np.isfinite(rec2["v_dec_ce"])
    assert np.isfinite(rec2["v_after_ce"])
    assert res["generations"] == 2
