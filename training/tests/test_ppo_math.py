from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from training.model import F_GLOBAL, F_SEAT, MAX_PLAYERS, NUM_ACTIONS, SUBPHASE_HORSE_MARKET_CYCLE, PolicyValueNet
from training.train_ppo import (
    PFSPActiveSlotManager,
    PFSPPool,
    PPOConfig,
    backfill_aux_targets,
    compute_horse_substep_weights,
    compute_masked_ppo_policy_loss,
    compute_scheduled_ent_coef,
    compute_scheduled_lr,
    compute_turn_aware_gae_and_v_targets,
    compute_v_vec_ce_loss,
    load_checkpoint,
    normalize_advantages_per_n_bucket,
    normalize_pfsp_win_rate,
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

    # All non-mirror -> exact 0.0 loss and exact zero gradient (sync-free)
    loss_zero = compute_v_vec_ce_loss(v_lp, v_tgt, seat_mask, v_w, torch.tensor([False, False]))
    assert loss_zero.item() == 0.0
    if loss_zero.requires_grad:
        loss_zero.backward(retain_graph=True)
        assert torch.allclose(v_logits.grad, torch.zeros_like(v_logits), atol=1e-7)
        v_logits.grad.zero_()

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


def test_multiplayer_3p_4p_gae_seat_perspective_and_episode_boundary():
    """
    Step-by-step 3P + 4P GAE audit across different acting seats (A -> B -> C -> D)
    and across a terminal episode boundary transitioning from 4P (t=0..3) to 3P (t=4..5).
    Proves:
      1. Seat A never bootstraps Seat B's V_vec[0] as Seat A's value.
      2. Terminal p_vec_abs rotates accurately into each acting seat's relative frame.
      3. Zero advantage or V_target leakage across the episode boundary (even when N changes 4 -> 3).
    """
    T, E = 6, 1
    # Episode 1 (4P): t=0 (seat 0), t=1 (seat 1), t=2 (seat 2), t=3 (seat 3, done=True)
    # Episode 2 (3P): t=4 (seat 2), t=5 (seat 0, truncated -> bootstraps next_v_rel at seat 1)
    active_seat = np.array([[0], [1], [2], [3], [2], [0]], dtype=np.int32)
    next_active_seat = np.array([1], dtype=np.int32)
    num_players = np.array([[4], [4], [4], [4], [3], [3]], dtype=np.int32)
    next_num_players = np.array([3], dtype=np.int32)

    # True V_abs at each step:
    # Ep 1 (4P):
    #   t=0 (act=0): abs=[0.10, 0.20, 0.30, 0.40] -> rel=[0.10, 0.20, 0.30, 0.40]
    #   t=1 (act=1): abs=[0.15, 0.25, 0.35, 0.25] -> rel=[0.25, 0.35, 0.25, 0.15]
    #   t=2 (act=2): abs=[0.20, 0.10, 0.50, 0.20] -> rel=[0.50, 0.20, 0.20, 0.10]
    #   t=3 (act=3): abs=[0.05, 0.15, 0.20, 0.60] -> rel=[0.60, 0.05, 0.15, 0.20]
    #   terminal p_vec_abs[3] = [0.00, 0.25, 0.00, 0.75]
    # Ep 2 (3P):
    #   t=4 (act=2): abs=[0.20, 0.30, 0.50] -> rel=[0.50, 0.20, 0.30]
    #   t=5 (act=0): abs=[0.40, 0.20, 0.40] -> rel=[0.40, 0.20, 0.40]
    #   next (act=1): abs=[0.60, 0.10, 0.30] -> rel=[0.10, 0.30, 0.60]
    v_rel = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    v_rel[0, 0, :4] = [0.10, 0.20, 0.30, 0.40]
    v_rel[1, 0, :4] = [0.25, 0.35, 0.25, 0.15]
    v_rel[2, 0, :4] = [0.50, 0.20, 0.20, 0.10]
    v_rel[3, 0, :4] = [0.60, 0.05, 0.15, 0.20]
    v_rel[4, 0, :3] = [0.50, 0.20, 0.30]
    v_rel[5, 0, :3] = [0.40, 0.20, 0.40]

    next_v_rel = np.zeros((E, MAX_PLAYERS), dtype=np.float32)
    next_v_rel[0, :3] = [0.10, 0.30, 0.60]

    done = np.array([[False], [False], [False], [True], [False], [False]], dtype=bool)
    p_vec_abs = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    p_vec_abs[3, 0, :4] = [0.00, 0.25, 0.00, 0.75]

    same_turn_next = np.zeros((T, E), dtype=bool)
    hidden_reveal = np.zeros((T, E), dtype=bool)
    lam = 0.93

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
        lambda_gae=lam,
        lambda_v=1.0,
    )

    # Hand-computed Episode 1 (4P) per-seat GAE:
    # t=3 (act=3, done): d3_s3 = 0.75 - 0.60 = +0.15 -> adv[3] = 0.15 * 4
    # t=2 (act=2): d3_s2 = 0.00 - 0.20 = -0.20; d2_s2 = 0.20 - 0.50 = -0.30 -> A2_s2 = -0.30 + 0.93*(-0.20)
    # t=1 (act=1): d3_s1 = 0.25 - 0.15 = +0.10; d2_s1 = 0.15 - 0.10 = +0.05; d1_s1 = 0.10 - 0.25 = -0.15
    #              A2_s1 = 0.05 + 0.93*0.10 = 0.143; A1_s1 = -0.15 + 0.93*0.143 = -0.01701
    # t=0 (act=0): d3_s0 = 0.00 - 0.05 = -0.05; d2_s0 = 0.05 - 0.20 = -0.15; d1_s0 = 0.20 - 0.15 = +0.05;
    #              d0_s0 = 0.15 - 0.10 = +0.05
    #              A2_s0 = -0.15 + 0.93*(-0.05) = -0.1965
    #              A1_s0 = 0.05 + 0.93*(-0.1965) = -0.132745
    #              A0_s0 = 0.05 + 0.93*(-0.132745) = -0.07345285
    # Episode 2 (3P) per-seat GAE:
    # t=5 (act=0): d5_s0 = 0.60 - 0.40 = +0.20 -> adv[5] = 0.20 * 3
    # t=4 (act=2): d5_s2 = 0.30 - 0.40 = -0.10; d4_s2 = 0.40 - 0.50 = -0.10
    #              A4_s2 = -0.10 + 0.93*(-0.10) = -0.193 -> adv[4] = -0.193 * 3
    expected_adv = np.array(
        [
            -0.07345285 * 4.0,
            -0.01701 * 4.0,
            (-0.30 + 0.93 * -0.20) * 4.0,
            0.15 * 4.0,
            -0.193 * 3.0,
            0.20 * 3.0,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(adv[:, 0], expected_adv, atol=1e-5)

    # Check rotated V_targets for Episode 1 (p_vec_abs = [0.00, 0.25, 0.00, 0.75]):
    np.testing.assert_allclose(v_tgt[0, 0, :4], [0.00, 0.25, 0.00, 0.75], atol=1e-6)  # act=0
    np.testing.assert_allclose(v_tgt[1, 0, :4], [0.25, 0.00, 0.75, 0.00], atol=1e-6)  # act=1
    np.testing.assert_allclose(v_tgt[2, 0, :4], [0.00, 0.75, 0.00, 0.25], atol=1e-6)  # act=2
    np.testing.assert_allclose(v_tgt[3, 0, :4], [0.75, 0.00, 0.25, 0.00], atol=1e-6)  # act=3
    # Check rotated V_targets for Episode 2 (bootstrapped next_v_abs = [0.60, 0.10, 0.30]):
    np.testing.assert_allclose(v_tgt[4, 0, :3], [0.30, 0.60, 0.10], atol=1e-6)  # act=2
    np.testing.assert_allclose(v_tgt[5, 0, :3], [0.60, 0.10, 0.30], atol=1e-6)  # act=0
    assert np.all(v_tgt[4:, 0, 3:] == 0.0), "Inactive seat 3+ must stay 0 in 3P episode"


def test_pfsp_opponent_step_zero_gradient_and_overflow_safety():
    """
    Verify PFSP opponent steps (is_hero=False):
      1. Produce exact zero gradient into policy log_prob & entropy.
      2. Never overflow to NaN even when old_log_prob is extreme (-120.0, which would make exp(logratio)=inf).
      3. Produce identical pg_loss, ent_loss, approx_kl, clipfrac to a hero-only batch.
    """
    lp = torch.tensor([-0.5, -0.1, -1.2, -0.2], requires_grad=True)
    ent = torch.tensor([0.8, 0.3, 1.1, 0.4], requires_grad=True)
    # Indices 1 and 3 are PFSP opponent steps with mismatched/extreme old_log_prob=-120.0
    old_lp = torch.tensor([-0.6, -120.0, -1.0, -120.0])
    adv = torch.tensor([1.5, 0.0, -0.7, 0.0])
    is_hero = torch.tensor([True, False, True, False])

    pg, ent_l, kl, cf = compute_masked_ppo_policy_loss(lp, old_lp, adv, ent, is_hero, clip_coef=0.2)
    assert torch.isfinite(pg) and torch.isfinite(ent_l) and torch.isfinite(kl) and torch.isfinite(cf)

    # Compare against hero-only slice
    hero_idx = torch.tensor([0, 2])
    pg_ref, ent_ref, kl_ref, cf_ref = compute_masked_ppo_policy_loss(
        lp[hero_idx].detach(), old_lp[hero_idx], adv[hero_idx], ent[hero_idx].detach(),
        torch.tensor([True, True]), clip_coef=0.2,
    )
    assert torch.allclose(pg, pg_ref, atol=1e-6)
    assert torch.allclose(ent_l, ent_ref, atol=1e-6)
    assert torch.allclose(kl, kl_ref, atol=1e-6)
    assert torch.allclose(cf, cf_ref, atol=1e-6)

    (pg - 0.015 * ent_l).backward()
    assert torch.isfinite(lp.grad).all() and torch.isfinite(ent.grad).all()
    assert lp.grad[1].item() == 0.0 and lp.grad[3].item() == 0.0
    assert ent.grad[1].item() == 0.0 and ent.grad[3].item() == 0.0
    assert lp.grad[0].abs().item() > 0.0 and lp.grad[2].abs().item() > 0.0


def test_aux_target_backfill_multiplayer_rotation_and_reset_boundary():
    """Verify 3P relative seat rotation and zero post-reset corruption in backfill_aux_targets."""
    T, E = 4, 1
    # Episode 1 (3P): t=0 (act=1, round 2), t=1 (act=2, round 2, done=True, term_round=3)
    # Episode 2 (3P): t=2 (act=0, round 1, no flip/done yet), t=3 (act=1, round 1, no flip/done yet)
    flip_occ = np.array([[False], [True], [False], [False]], dtype=bool)
    fame_abs = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    fame_abs[1, 0, :3] = [10.0, 20.0, 35.0]
    done = np.array([[False], [True], [False], [False]], dtype=bool)
    step_round = np.array([[2], [2], [1], [1]], dtype=np.int32)
    term_round = np.array([[2], [3], [1], [1]], dtype=np.int32)
    active_seat = np.array([[1], [2], [0], [1]], dtype=np.int32)
    num_players = np.full((T, E), 3, dtype=np.int32)

    fame_rel, flip_valid, rem, rem_valid = backfill_aux_targets(
        flip_occ, fame_abs, done, step_round, term_round, active_seat, num_players
    )
    assert list(flip_valid[:, 0]) == [True, True, False, False]
    assert list(rem_valid[:, 0]) == [True, True, False, False]
    np.testing.assert_allclose(fame_rel[0, 0, :3], [20.0, 35.0, 10.0])  # act=1 -> [s1, s2, s0]
    np.testing.assert_allclose(fame_rel[1, 0, :3], [35.0, 10.0, 20.0])  # act=2 -> [s2, s0, s1]
    np.testing.assert_allclose(rem[:2, 0], [1.0, 1.0])


def test_lr_and_entropy_schedules_continuous_across_resumes():
    base_lr = 3e-4
    horizon = 30_000_000

    # Cosine schedule: monotonic, hits exact endpoints, clamps past horizon
    lr_0 = compute_scheduled_lr(base_lr, 0, horizon, schedule="cosine", min_lr_frac=0.05)
    lr_5m = compute_scheduled_lr(base_lr, 5_000_000, horizon, schedule="cosine", min_lr_frac=0.05)
    lr_15m = compute_scheduled_lr(base_lr, 15_000_000, horizon, schedule="cosine", min_lr_frac=0.05)
    lr_30m = compute_scheduled_lr(base_lr, 30_000_000, horizon, schedule="cosine", min_lr_frac=0.05)
    lr_40m = compute_scheduled_lr(base_lr, 40_000_000, horizon, schedule="cosine", min_lr_frac=0.05)

    assert abs(lr_0 - base_lr) < 1e-12
    assert lr_0 > lr_5m > lr_15m > lr_30m
    assert abs(lr_15m - base_lr * 0.525) < 1e-10  # midpoint of [0.05, 1.0]
    assert abs(lr_30m - base_lr * 0.05) < 1e-12
    assert abs(lr_40m - lr_30m) < 1e-12

    # Linear schedule with min_lr_frac=0.10
    lin_mid = compute_scheduled_lr(base_lr, 15_000_000, horizon, schedule="linear", min_lr_frac=0.10)
    lin_end = compute_scheduled_lr(base_lr, 30_000_000, horizon, schedule="linear", min_lr_frac=0.10)
    assert abs(lin_mid - base_lr * 0.55) < 1e-12
    assert abs(lin_end - base_lr * 0.10) < 1e-12

    # Constant mode / anneal_lr=False
    assert compute_scheduled_lr(base_lr, 25_000_000, horizon, schedule="constant", min_lr_frac=0.05) == base_lr
    assert compute_scheduled_lr(base_lr, 25_000_000, horizon, schedule="cosine", min_lr_frac=0.05, anneal_lr=False) == base_lr

    # Entropy schedule: constant when end is None, smooth decay when set
    assert compute_scheduled_ent_coef(0.015, None, 15_000_000, horizon) == 0.015
    ent_0 = compute_scheduled_ent_coef(0.015, 0.005, 0, horizon, schedule="cosine")
    ent_mid = compute_scheduled_ent_coef(0.015, 0.005, 15_000_000, horizon, schedule="cosine")
    ent_end = compute_scheduled_ent_coef(0.015, 0.005, horizon, horizon, schedule="cosine")
    assert abs(ent_0 - 0.015) < 1e-12
    assert abs(ent_mid - 0.010) < 1e-12
    assert abs(ent_end - 0.005) < 1e-12


def test_pfsp_par_normalization_active_k_and_eviction_safety():
    # Direct Plackett-Luce 2P-equivalent normalization checks
    assert abs(normalize_pfsp_win_rate(0.50, 0.50) - 0.50) < 1e-12
    assert abs(normalize_pfsp_win_rate(0.75, 0.50) - 0.75) < 1e-12
    assert abs(normalize_pfsp_win_rate(0.25, 0.25) - 0.50) < 1e-12  # 4P par -> 0.50
    assert abs(normalize_pfsp_win_rate(1.0 / 3.0, 1.0 / 3.0) - 0.50) < 1e-12  # 3P par -> 0.50
    assert abs(normalize_pfsp_win_rate(0.50, 0.25) - 0.75) < 1e-12  # 4P 2x par -> 0.75 2P-equiv
    assert abs(normalize_pfsp_win_rate(0.0, 0.25) - 0.0) < 1e-12
    assert abs(normalize_pfsp_win_rate(1.0, 0.25) - 1.0) < 1e-12

    pool = PFSPPool(max_size=3, power=2.0)
    m = PolicyValueNet()
    id0 = pool.add_snapshot(m, step=1000)
    id1 = pool.add_snapshot(m, step=2000)
    id2 = pool.add_snapshot(m, step=3000)

    # Record equal-strength outcomes in 4P (1/4 wins) on id0 -> win_rate stays ~0.50, not 0.25!
    for i in range(40):
        pool.record_outcome_by_id(id0, 1.0 if (i % 4 == 0) else 0.0, num_players=4)
    assert abs(pool.entries[0]["raw_win_rate"] - 0.25) < 0.05
    assert abs(pool.entries[0]["par_win_rate"] - 0.25) < 1e-6
    assert abs(pool.entries[0]["win_rate"] - 0.50) < 0.08

    # Make id1 easy (hero wins 95% in 2P) and id2 hard (hero wins 10% in 2P)
    for _ in range(40):
        pool.record_outcome_by_id(id1, 0.95, num_players=2)
        pool.record_outcome_by_id(id2, 0.10, num_players=2)

    # Active-K sampling picks K distinct IDs and prioritizes hard opponent id2 over easy id1
    rng = np.random.default_rng(7)
    counts = {id0: 0, id1: 0, id2: 0}
    for _ in range(400):
        active = pool.sample_active_ids(rng, k=2)
        assert len(active) == 2 and len(set(active)) == 2
        for cid in active:
            counts[cid] += 1
    assert counts[id2] > counts[id1] * 2

    # Eviction safety: adding id3 evicts id0 without shifting id1/id2 attribution
    id3 = pool.add_snapshot(m, step=4000)
    assert pool.get_model_by_id(id0) is None
    assert pool.get_model_by_id(id1) is not None
    assert pool.get_model_by_id(id3) is not None
    wr_id1_before = pool.entries[0]["win_rate"]
    pool.record_outcome_by_id(id0, 0.0, num_players=2)  # evicted -> must be no-op!
    assert pool.entries[0]["win_rate"] == wr_id1_before

    # Legacy checkpoint compatibility (entries without id/raw_win_rate/par_win_rate)
    legacy_state = {
        "max_size": 4,
        "power": 2.0,
        "entries": [{"step": 5000, "win_rate": 0.42, "games": 10, "state_dict": m.state_dict()}],
    }
    pool2 = PFSPPool(max_size=4)
    pool2.load_state_dict(legacy_state)
    assert len(pool2) == 1
    assert pool2.get_model_by_id(0) is not None
    assert abs(pool2.entries[0]["win_rate"] - 0.42) < 1e-12


def test_pfsp_active_slot_manager_bounds_carryover_and_preserves_attribution():
    """
    Verify PFSPActiveSlotManager enforces:
      1. Distinct in-flight opponent snapshot IDs <= active_k at every step across multi-update episodes.
      2. Zero mid-episode opponent swaps and exact PFSP win-rate attribution per completed episode.
      3. Pool rotation visits > active_k distinct snapshots over time (no starvation).
      4. Eviction of an in-flight snapshot drains cleanly without misattributing outcomes.
    """
    pool = PFSPPool(max_size=8, power=2.0)
    m = PolicyValueNet()
    snap_ids = [pool.add_snapshot(m, step=(i + 1) * 1000) for i in range(8)]

    # Make snap_ids[5] hard (hero loses) and snap_ids[1] easy (hero wins)
    for _ in range(25):
        pool.record_outcome_by_id(snap_ids[1], 0.95, num_players=2)
        pool.record_outcome_by_id(snap_ids[5], 0.10, num_players=2)

    rng = np.random.default_rng(123)
    active_k = 2
    n_envs = 64
    slot_mgr = PFSPActiveSlotManager(active_k=active_k)
    slot_mgr.sync_with_pool(pool, rng, rotate=False)

    # Simulate staggered long episodes (lengths 90..180 steps, spanning 2-3 updates of 64 steps)
    env_is_mirror = np.ones(n_envs, dtype=bool)
    env_opp_id = np.full(n_envs, -1, dtype=np.int32)
    env_ep_start_opp = np.full(n_envs, -1, dtype=np.int32)
    env_rem_steps = rng.integers(90, 181, size=n_envs)

    def assign(i: int) -> None:
        if rng.random() < 0.50:  # 50% PFSP to stress carryover heavily
            env_is_mirror[i] = True
            env_opp_id[i] = -1
            env_ep_start_opp[i] = -1
        else:
            cid = slot_mgr.acquire(rng, pool)
            assert cid is not None  # active_k=2 always has >= 1 non-draining slot
            env_is_mirror[i] = False
            env_opp_id[i] = cid
            env_ep_start_opp[i] = cid

    for i in range(n_envs):
        assign(i)

    visited_ids = set()
    completed_by_id = {cid: 0 for cid in snap_ids}
    max_distinct_live = 0
    evicted_once = False

    for upd in range(1, 25):
        slot_mgr.sync_with_pool(pool, rng, rotate=True)

        # Mid-run eviction test: evict oldest pool snapshot while it may be in-flight
        if upd == 10 and not evicted_once:
            evicted_id = pool.entries[0]["id"]
            new_id = pool.add_snapshot(m, step=999_000)
            completed_by_id[new_id] = 0
            assert pool.get_model_by_id(evicted_id) is None
            slot_mgr.sync_with_pool(pool, rng, rotate=False)
            evicted_once = True

        for _ in range(64):
            live_ids = {int(env_opp_id[i]) for i in range(n_envs) if not env_is_mirror[i]}
            max_distinct_live = max(max_distinct_live, len(live_ids))
            assert len(live_ids) <= active_k, f"Carryover fanout exceeded active_k={active_k}: {live_ids}"
            visited_ids |= live_ids

            # Verify no mid-episode swap occurred
            for i in range(n_envs):
                if not env_is_mirror[i]:
                    assert env_opp_id[i] == env_ep_start_opp[i]

            env_rem_steps -= 1
            done_envs = np.nonzero(env_rem_steps <= 0)[0]
            for idx_e in done_envs:
                if not env_is_mirror[idx_e]:
                    finished_id = int(env_opp_id[idx_e])
                    assert finished_id == int(env_ep_start_opp[idx_e])
                    games_before = (
                        pool.entries[pool._id_to_pos[finished_id]]["games"]
                        if finished_id in pool._id_to_pos
                        else None
                    )
                    pool.record_outcome_by_id(finished_id, 0.75, num_players=2)
                    if games_before is not None:
                        assert pool.entries[pool._id_to_pos[finished_id]]["games"] == games_before + 1
                    completed_by_id[finished_id] = completed_by_id.get(finished_id, 0) + 1
                    slot_mgr.release(finished_id, pool, rng)
                env_rem_steps[idx_e] = int(rng.integers(90, 181))
                assign(int(idx_e))

    assert max_distinct_live == active_k
    assert len(visited_ids) >= 5, f"Expected rotation across pool, only saw {visited_ids}"
    assert sum(completed_by_id.values()) > 200

    # Edge case: active_k=1 must also strictly bound live opponents to <= 1 and still rotate
    slot_mgr_1 = PFSPActiveSlotManager(active_k=1)
    slot_mgr_1.sync_with_pool(pool, rng, rotate=False)
    live_1 = set()
    in_flight_1: list[int] = []
    seen_1 = set()
    for _ in range(12):
        slot_mgr_1.sync_with_pool(pool, rng, rotate=True)
        for _ in range(4):
            cid = slot_mgr_1.acquire(rng, pool)
            if cid is not None:
                in_flight_1.append(cid)
                seen_1.add(cid)
        live_1 = set(in_flight_1)
        assert len(live_1) <= 1, f"active_k=1 exceeded bound: {live_1}"
        # Drain all in-flight episodes
        while in_flight_1:
            slot_mgr_1.release(in_flight_1.pop(), pool, rng)
    assert len(seen_1) >= 2
