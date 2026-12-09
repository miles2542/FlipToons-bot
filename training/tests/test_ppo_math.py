from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from training.model import F_GLOBAL, F_SEAT, MAX_PLAYERS, NUM_ACTIONS, SUBPHASE_HORSE_MARKET_CYCLE, PolicyValueNet
from training.train_ppo import (
    PFSPPool,
    PPOConfig,
    backfill_aux_targets,
    compute_horse_substep_weights,
    compute_turn_aware_gae_and_v_targets,
    compute_v_vec_ce_loss,
    load_checkpoint,
    normalize_advantages_per_n_bucket,
    save_checkpoint,
)


def test_turn_aware_gae_lambda_1_vs_093_and_seat_rotation():
    """
    Verify exact turn-aware GAE (gamma=1.0):
      - t=0 -> t=1: same_turn_next=True, hidden_reveal=False => lambda=1.0
      - t=1 -> t=2: same_turn_next=True, hidden_reveal=True  => lambda=0.93 (reveal breaks 1.0!)
      - t=2 -> t=3: same_turn_next=False (opponent turn)     => lambda=0.93
      - t=3: terminal with p_vec_abs = [1.0, 0.0]
    """
    T, E = 4, 1
    # 2P game: seat 0 acts at t=0,1,2; seat 1 acts at t=3
    active_seat = np.array([[0], [0], [0], [1]], dtype=np.int32)
    next_active_seat = np.array([0], dtype=np.int32)
    num_players = np.full((T, E), 2, dtype=np.int32)
    next_num_players = np.array([2], dtype=np.int32)

    # V_abs for [seat0, seat1]:
    # t=0: [0.40, 0.60]
    # t=1: [0.50, 0.50]
    # t=2: [0.60, 0.40]
    # t=3: [0.70, 0.30] -> active=1, so relative V_vec is [0.30, 0.70]
    v_rel = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    v_rel[0, 0, :2] = [0.40, 0.60]
    v_rel[1, 0, :2] = [0.50, 0.50]
    v_rel[2, 0, :2] = [0.60, 0.40]
    v_rel[3, 0, :2] = [0.30, 0.70]  # seat 1 is k=0, seat 0 is k=1

    next_v_rel = np.zeros((E, MAX_PLAYERS), dtype=np.float32)
    next_v_rel[0, :2] = [0.5, 0.5]

    done = np.array([[False], [False], [False], [True]], dtype=bool)
    p_vec_abs = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    p_vec_abs[3, 0, :2] = [1.0, 0.0]

    same_turn_next = np.array([[True], [True], [False], [False]], dtype=bool)
    hidden_reveal = np.array([[False], [True], [False], [False]], dtype=bool)

    adv, v_tgt = compute_turn_aware_gae_and_v_targets(
        v_vec_rel=v_rel,
        next_v_vec_rel=next_v_rel,
        active_seat=active_seat,
        next_active_seat=next_active_seat,
        num_players=num_players,
        next_num_players=next_num_players,
        done=done,
        p_vec_abs=p_vec_abs,
        same_turn_next=same_turn_next,
        hidden_reveal_occurred=hidden_reveal,
        gamma=1.0,
        lambda_gae=0.93,
        lambda_v=1.0,
    )

    # Hand-computed seat 0 & seat 1 GAE (before * N=2 scaling):
    # t=3 (done): delta_s0 = 1.0 - 0.7 = +0.3, delta_s1 = 0.0 - 0.3 = -0.3
    # t=2 (lam=0.93): delta_s0 = 0.7 - 0.6 = +0.1; A2_s0 = 0.1 + 0.93 * 0.3 = 0.379
    # t=1 (reveal -> lam=0.93): delta_s0 = 0.6 - 0.5 = +0.1; A1_s0 = 0.1 + 0.93 * 0.379 = 0.45247
    # t=0 (same_turn & !reveal -> lam=1.0): delta_s0 = 0.5 - 0.4 = +0.1; A0_s0 = 0.1 + 1.0 * 0.45247 = 0.55247
    expected = np.array([0.55247, 0.45247, 0.379, -0.3], dtype=np.float32) * 2.0
    np.testing.assert_allclose(adv[:, 0], expected, atol=1e-5)

    # With lambda_v=1.0 (pure MC), v_tgt at every step must equal rotated terminal p_vec_abs
    np.testing.assert_allclose(v_tgt[0, 0, :2], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(v_tgt[1, 0, :2], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(v_tgt[2, 0, :2], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(v_tgt[3, 0, :2], [0.0, 1.0], atol=1e-6)  # active=1

    # Day-1 ablation: lambda_v=0.95 uses frozen pre-update V_vec with same intra-turn gate
    _, v_tgt_95 = compute_turn_aware_gae_and_v_targets(
        v_vec_rel=v_rel,
        next_v_vec_rel=next_v_rel,
        active_seat=active_seat,
        next_active_seat=next_active_seat,
        num_players=num_players,
        next_num_players=next_num_players,
        done=done,
        p_vec_abs=p_vec_abs,
        same_turn_next=same_turn_next,
        hidden_reveal_occurred=hidden_reveal,
        gamma=1.0,
        lambda_gae=0.93,
        lambda_v=0.95,
    )
    # t=3: G3_s0 = 1.0
    # t=2 (lam_v=0.95): G2_s0 = 0.05 * 0.70 + 0.95 * 1.0 = 0.985
    # t=1 (reveal -> lam_v=0.95): G1_s0 = 0.05 * 0.60 + 0.95 * 0.985 = 0.96575
    # t=0 (same_turn & !reveal -> lam_v=1.0): G0_s0 = G1_s0 = 0.96575
    np.testing.assert_allclose(v_tgt_95[2, 0, 0], 0.985, atol=1e-5)
    np.testing.assert_allclose(v_tgt_95[1, 0, 0], 0.96575, atol=1e-5)
    np.testing.assert_allclose(v_tgt_95[0, 0, 0], 0.96575, atol=1e-5)
    np.testing.assert_allclose(v_tgt_95[:, 0, :2].sum(axis=-1), np.ones(4), atol=1e-6)


def test_horse_substep_weights_and_per_n_bucket_normalization():
    # Env 0 (2P): 5 Horse substeps followed by 1 MarketAction
    # Env 1 (3P): 3 Horse substeps followed by 3 MarketActions
    # Env 2 (5P) & Env 3 (6P): share the 5P+ bucket
    T, E = 6, 4
    subphase = np.zeros((T, E), dtype=np.int32)
    subphase[0:5, 0] = SUBPHASE_HORSE_MARKET_CYCLE
    subphase[0:3, 1] = SUBPHASE_HORSE_MARKET_CYCLE

    same_turn_next = np.zeros((T, E), dtype=bool)
    same_turn_next[0:4, 0] = True
    same_turn_next[0:2, 1] = True
    done = np.zeros((T, E), dtype=bool)

    w = compute_horse_substep_weights(subphase, same_turn_next, done)
    np.testing.assert_allclose(w[0:5, 0], 0.2, atol=1e-6)
    assert w[5, 0] == 1.0
    np.testing.assert_allclose(w[0:3, 1], 1.0 / 3.0, atol=1e-6)
    np.testing.assert_allclose(w[3:6, 1], 1.0, atol=1e-6)
    np.testing.assert_allclose(w[:, 2:], 1.0, atol=1e-6)

    # Construct distinct scales per N-bucket to prove isolation & 5P/6P grouping
    num_players = np.array([[2, 3, 5, 6]] * T, dtype=np.int32)
    adv = np.zeros((T, E), dtype=np.float32)
    adv[:, 0] = [10.0, 10.0, 10.0, 10.0, 10.0, 20.0]  # 2P: weighted mean = (5*0.2*10 + 1*20)/2 = 15.0!
    adv[:, 1] = [-5.0, -5.0, -5.0, 1.0, 2.0, 3.0]     # 3P
    adv[:, 2] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]        # 5P
    adv[:, 3] = [101.0, 102.0, 103.0, 104.0, 105.0, 106.0]  # 6P (shares 5P+ bucket with 5P)

    norm_adv = normalize_advantages_per_n_bucket(adv, num_players, w)

    # For 2P: Horse group total weight = 1.0 at value 10.0, Market step weight = 1.0 at value 20.0
    # Weighted mean = 15.0, weighted std = 5.0 -> Horse steps = -1.0, Market step = +1.0!
    np.testing.assert_allclose(norm_adv[0:5, 0], -1.0, atol=1e-5)
    np.testing.assert_allclose(norm_adv[5, 0], 1.0, atol=1e-5)

    # Weighted mean of each bucket (2P, 3P, 5P+) must be ~0 and weighted var ~1
    for bmask in (num_players == 2, num_players == 3, num_players >= 5):
        bw = w[bmask]
        ba = norm_adv[bmask]
        w_mean = (bw * ba).sum() / bw.sum()
        w_var = (bw * (ba - w_mean) ** 2).sum() / bw.sum()
        assert abs(w_mean) < 1e-5
        assert abs(w_var - 1.0) < 1e-4

    # 5P and 6P shared the 5P+ bucket, so 5P values are negative and 6P values are positive
    assert np.all(norm_adv[:, 2] < 0.0)
    assert np.all(norm_adv[:, 3] > 0.0)


def test_mirror_only_v_vec_ce_masking():
    v_logits = torch.tensor([[1.0, 0.0, 0, 0, 0, 0, 0, 0], [0.2, 0.8, 0, 0, 0, 0, 0, 0]], requires_grad=True)
    seat_mask = torch.tensor([[True, True, False, False, False, False, False, False]] * 2)
    v_lp = torch.log_softmax(v_logits.masked_fill(~seat_mask, float("-inf")), dim=-1)
    v_lp = torch.where(seat_mask, v_lp, torch.zeros_like(v_lp))
    v_tgt = torch.tensor([[1.0, 0.0, 0, 0, 0, 0, 0, 0], [0.0, 1.0, 0, 0, 0, 0, 0, 0]])
    v_w = torch.tensor([0.2, 1.0])

    # All non-mirror -> exact 0.0 loss and zero gradient
    loss_zero = compute_v_vec_ce_loss(v_lp, v_tgt, seat_mask, v_w, torch.tensor([False, False]))
    assert loss_zero.item() == 0.0
    assert not loss_zero.requires_grad

    # Only sample 0 is mirror -> matches -v_lp[0, 0] regardless of sample 1
    loss_m0 = compute_v_vec_ce_loss(v_lp, v_tgt, seat_mask, v_w, torch.tensor([True, False]))
    expected_m0 = -v_lp[0, 0]
    assert torch.allclose(loss_m0, expected_m0, atol=1e-6)
    loss_m0.backward()
    assert torch.allclose(v_logits.grad[1], torch.zeros(8), atol=1e-7)
    assert v_logits.grad[0, 0].abs().item() > 0.0


def test_aux_target_backfill():
    T, E = 4, 1
    flip_occ = np.array([[False], [True], [False], [True]], dtype=bool)
    fame_abs = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    fame_abs[1, 0, :2] = [22.0, 18.0]
    fame_abs[3, 0, :2] = [34.0, 29.0]
    done = np.array([[False], [False], [False], [True]], dtype=bool)
    step_round = np.array([[1], [1], [2], [2]], dtype=np.int32)
    term_round = np.array([[1], [2], [2], [3]], dtype=np.int32)
    active_seat = np.array([[0], [1], [0], [1]], dtype=np.int32)
    num_players = np.full((T, E), 2, dtype=np.int32)

    fame_rel, flip_valid, rem, rem_valid = backfill_aux_targets(
        flip_occ, fame_abs, done, step_round, term_round, active_seat, num_players
    )
    assert np.all(flip_valid)
    assert np.all(rem_valid)
    np.testing.assert_allclose(fame_rel[0, 0, :2], [22.0, 18.0])
    np.testing.assert_allclose(fame_rel[1, 0, :2], [18.0, 22.0])  # active=1
    np.testing.assert_allclose(fame_rel[2, 0, :2], [34.0, 29.0])
    np.testing.assert_allclose(fame_rel[3, 0, :2], [29.0, 34.0])  # active=1
    np.testing.assert_allclose(rem[:, 0], [2.0, 2.0, 1.0, 1.0])


def test_checkpoint_save_resume_bit_consistency(tmp_path: Path):
    torch.manual_seed(123)
    np_rng_a = np.random.default_rng(99)
    cfg = PPOConfig(seed=99)

    model_a = PolicyValueNet()
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=3e-4, eps=1e-5)
    pfsp_a = PFSPPool(max_size=4)
    pfsp_a.add_snapshot(model_a, step=1024)
    pfsp_a.record_outcome(0, 0.75)

    # Run 1 dummy optimizer step so AdamW momentum/variance buffers are populated
    x_s = torch.randn(4, MAX_PLAYERS, F_SEAT)
    x_g = torch.randn(4, F_GLOBAL)
    sm = torch.tensor([[True, True, False, False, False, False, False, False]] * 4)
    sp = torch.zeros(4, dtype=torch.int32)
    am = torch.ones(4, NUM_ACTIONS, dtype=torch.bool)
    out = model_a.get_action_and_value(x_s, x_g, sm, sp, am, return_aux=True)
    loss = out["logits"].mean() + out["v_vec"].mean() + out["aux_rem_rounds"].mean()
    opt_a.zero_grad()
    loss.backward()
    opt_a.step()

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt_path, model_a, opt_a, pfsp_a, cfg, update=5, global_step=40960, np_rng=np_rng_a)

    # Advance branch A by 1 step + RNG draw
    draw_a = np_rng_a.random(5)
    torch_draw_a = torch.randn(4)
    out_a = model_a.get_action_and_value(x_s, x_g, sm, sp, am, return_aux=True)
    loss_a = out_a["logits"].mean() + out_a["v_vec"].mean() + out_a["aux_rem_rounds"].mean()
    opt_a.zero_grad()
    loss_a.backward()
    opt_a.step()

    # Restore into fresh objects B and repeat exact same step
    model_b = PolicyValueNet()
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=3e-4, eps=1e-5)
    pfsp_b = PFSPPool(max_size=4)
    np_rng_b = np.random.default_rng(0)
    upd, gstep = load_checkpoint(ckpt_path, model_b, opt_b, pfsp_b, np_rng_b, torch.device("cpu"))
    assert upd == 5
    assert gstep == 40960
    assert len(pfsp_b) == 1
    assert abs(pfsp_b.entries[0]["win_rate"] - pfsp_a.entries[0]["win_rate"]) < 1e-12

    draw_b = np_rng_b.random(5)
    torch_draw_b = torch.randn(4)
    np.testing.assert_array_equal(draw_a, draw_b)
    assert torch.equal(torch_draw_a, torch_draw_b)

    out_b = model_b.get_action_and_value(x_s, x_g, sm, sp, am, return_aux=True)
    loss_b = out_b["logits"].mean() + out_b["v_vec"].mean() + out_b["aux_rem_rounds"].mean()
    opt_b.zero_grad()
    loss_b.backward()
    opt_b.step()

    for (k, pa), (_, pb) in zip(model_a.state_dict().items(), model_b.state_dict().items()):
        assert torch.equal(pa, pb), f"Parameter {k} diverged after checkpoint resume!"
