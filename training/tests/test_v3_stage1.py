from __future__ import annotations

import copy
import math
import struct
from pathlib import Path

import numpy as np
import torch

from training.export_weights import (
    EXPECTED_V3_BIN_BYTES,
    WEIGHT_HEADER_BYTES,
    WEIGHT_MAGIC_V3,
    detect_state_dict_arch,
    export_f16_file,
    export_f16_v3_bytes,
    export_f16_v3_file,
    load_f16_bytes,
    roundtrip_f16_model,
)
from training.model import (
    F_GLOBAL,
    F_SEAT,
    MAX_PLAYERS,
    NUM_ACTIONS,
    NUM_RL_SUBPHASES,
    PolicyValueNet,
)
from training.model_v3 import (
    AUX_MARGIN_BINS,
    D_TOK,
    D_TRUNK,
    EXPECTED_V3_INFERENCE_PARAMS,
    PolicyValueNetV3,
)
from training.train_ppo import compute_masked_ppo_policy_loss, compute_v_vec_ce_loss
from training.train_ppo_v3 import (
    PPOv3Config,
    ThreeTierPool,
    backfill_v3_episode_aux,
    compute_after_flip_moments_loss,
    compute_entropy_floor_hinge_loss,
    compute_hl_gauss_ce_loss,
    compute_kl_to_ema_loss,
    compute_v3_gae_and_round_td_targets,
    compute_wsd_lr,
    hl_gauss_targets,
    load_v3_checkpoint,
    sample_perturbed_action,
    save_v3_checkpoint,
    update_ema,
)


def _make_synthetic_batch(bsz: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    obs_seat = torch.from_numpy(rng.standard_normal((bsz, MAX_PLAYERS, F_SEAT)).astype(np.float32))
    obs_global = torch.from_numpy(rng.standard_normal((bsz, F_GLOBAL)).astype(np.float32))
    n_players = np.array([2, 3, 4, 5, 6, 8, 2, 3, 4, 2][:bsz], dtype=np.int32)
    if bsz > 10:
        n_players = rng.integers(2, 9, size=bsz, dtype=np.int32)
    seat_mask = torch.zeros((bsz, MAX_PLAYERS), dtype=torch.bool)
    for i, n in enumerate(n_players):
        seat_mask[i, : int(n)] = True
    subphase = torch.arange(bsz, dtype=torch.int64) % NUM_RL_SUBPHASES
    return obs_seat, obs_global, seat_mask, subphase, n_players


def test_v3_param_count_and_ftn3_export_roundtrip(tmp_path: Path):
    torch.manual_seed(11)
    model = PolicyValueNetV3().eval()
    assert model.inference_param_count() == EXPECTED_V3_INFERENCE_PARAMS == 694_090

    total_params = sum(p.numel() for p in model.parameters())
    assert total_params > EXPECTED_V3_INFERENCE_PARAMS

    blob = export_f16_v3_bytes(model)
    assert len(blob) == EXPECTED_V3_BIN_BYTES == WEIGHT_HEADER_BYTES + 694_090 * 2
    magic, ver, f_seat, f_global, d_tok, d_trunk, n_act, n_params = struct.unpack("<4s7I", blob[:32])
    assert magic == WEIGHT_MAGIC_V3 == b"FTN3"
    assert (ver, f_seat, f_global, d_tok, d_trunk, n_act, n_params) == (
        1,
        F_SEAT,
        F_GLOBAL,
        D_TOK,
        D_TRUNK,
        NUM_ACTIONS,
        EXPECTED_V3_INFERENCE_PARAMS,
    )

    # Aux heads must be completely stripped from FTN3 export
    with torch.no_grad():
        model.aux_flip_out.weight.add_(99.0)
        model.aux_rem_out.weight.add_(99.0)
        model.aux_margin_out.weight.add_(99.0)
    assert export_f16_v3_bytes(model) == blob

    # Roundtrip FTN3 load matches roundtrip_f16_model bit-for-bit
    reloaded = load_f16_bytes(blob)
    assert isinstance(reloaded, PolicyValueNetV3)
    ref = roundtrip_f16_model(model)
    obs_seat, obs_global, seat_mask, subphase, _ = _make_synthetic_batch(10, seed=12)
    with torch.no_grad():
        out_re = reloaded(obs_seat, obs_global, seat_mask, subphase)
        out_ref = ref(obs_seat, obs_global, seat_mask, subphase)
    assert torch.equal(out_re["logits"], out_ref["logits"])
    assert torch.equal(out_re["v_dec"], out_ref["v_dec"])
    assert torch.equal(out_re["v_after"], out_ref["v_after"])

    # Auto-detection of v2 vs v3 state dicts
    v2 = PolicyValueNet().eval()
    assert detect_state_dict_arch(v2.state_dict()) == "v2"
    assert detect_state_dict_arch(model.state_dict()) == "v3"

    # Atomic file write for FTN3
    bin_path = export_f16_v3_file(model, tmp_path / "v3.bin")
    assert bin_path.read_bytes() == blob


def test_v3_forward_shapes_subphase_gates_and_afterstate_parity():
    torch.manual_seed(21)
    model = PolicyValueNetV3().eval()
    obs_seat, obs_global, seat_mask, subphase, n_players = _make_synthetic_batch(10, seed=22)

    with torch.no_grad():
        out = model(obs_seat, obs_global, seat_mask, subphase, return_aux=True)
        aft = model.forward_afterstate(obs_seat, obs_global, seat_mask, return_aux=True)

    assert out["logits"].shape == (10, NUM_ACTIONS)
    assert out["v_dec"].shape == (10, MAX_PLAYERS)
    assert out["v_after"].shape == (10, MAX_PLAYERS)
    assert out["aux_flip_moments"].shape == (10, MAX_PLAYERS, 4)
    assert out["aux_rem_rounds"].shape == (10,)
    assert out["aux_margin"].shape == (10, MAX_PLAYERS, AUX_MARGIN_BINS)

    # Exact parity between forward() and fast-path forward_afterstate()
    assert torch.allclose(out["v_after"], aft["v_after"], atol=1e-6)
    assert torch.allclose(out["v_after_log_probs"], aft["v_after_log_probs"], atol=1e-6)
    assert torch.allclose(out["aux_flip_moments"], aft["aux_flip_moments"], atol=1e-6)

    # Value heads sum to 1 over active seats and 0 on inactive seats
    for key in ("v_dec", "v_after"):
        assert torch.allclose(out[key].sum(dim=-1), torch.ones(10), atol=1e-5)
        assert torch.all(out[key][~seat_mask] == 0.0)

    # Verify exact subphase gates matching v3-contract.md §1.6
    logits = out["logits"]
    expected_active = {
        0: set(range(0, 5)) | set(range(5, 35)) | {84},
        1: set(range(0, 5)) | {84},
        2: set(range(5, 35)) | {84},
        3: {74 + j for j in range(int(n_players[3]))} | {84},
        4: set(range(35, 65)) | {84},
        5: set(range(5, 35)) | {84},
        6: set(range(5, 35)) | {84},
        7: {82, 83},
        8: {65 + j for j in range(int(n_players[8]))} | {73},
        9: set(range(5, 35)) | {84},
    }
    for sp in range(NUM_RL_SUBPHASES):
        active_set = set(torch.nonzero(logits[sp] > -1e8).squeeze(-1).tolist())
        assert active_set == expected_active[sp], f"Subphase {sp} gate mismatch: {active_set} vs {expected_active[sp]}"

    # Inactive seat garbage must have zero effect on active outputs
    obs_seat_corrupt = obs_seat.clone()
    obs_seat_corrupt[~seat_mask] = 12345.0
    with torch.no_grad():
        out_corrupt = model(obs_seat_corrupt, obs_global, seat_mask, subphase, return_aux=True)
    assert torch.allclose(out["logits"], out_corrupt["logits"], atol=1e-6)
    assert torch.allclose(out["v_dec"], out_corrupt["v_dec"], atol=1e-6)
    assert torch.allclose(out["v_after"], out_corrupt["v_after"], atol=1e-6)


def test_round_boundary_td085_and_ema_mixing():
    # 1 env, 3 players, T=5 steps:
    # t=0 (R1, seat 0), t=1 (R1 -> Flip!, seat 1), t=2 (R2, seat 2), t=3 (R2 -> Flip!, seat 0), t=4 (R3 -> Done!, seat 1)
    T, E = 5, 1
    active_seat = np.array([[0], [1], [2], [0], [1]], dtype=np.int32)
    next_active_seat = np.array([0], dtype=np.int32)
    num_players = np.full((T, E), 3, dtype=np.int32)
    next_num_players = np.array([3], dtype=np.int32)
    done = np.array([[False], [False], [False], [False], [True]], dtype=bool)
    flip_occurred = np.array([[False], [True], [False], [True], [True]], dtype=bool)
    same_turn_next = np.zeros((T, E), dtype=bool)
    hidden_reveal = np.zeros((T, E), dtype=bool)
    es_masked = np.zeros((T, E), dtype=bool)

    # Known absolute EMA values (rotated to relative for input)
    v_ema_abs_true = np.array(
        [
            [0.30, 0.30, 0.40],  # t=0
            [0.35, 0.25, 0.40],  # t=1
            [0.50, 0.30, 0.20],  # t=2 (post-Flip 1)
            [0.45, 0.35, 0.20],  # t=3
            [0.70, 0.20, 0.10],  # t=4 (post-Flip 2)
        ],
        dtype=np.float32,
    )
    v_ema_abs_pad = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    v_ema_abs_pad[:, 0, :3] = v_ema_abs_true
    from training.train_ppo import rotate_abs_to_rel

    v_ema_rel = rotate_abs_to_rel(v_ema_abs_pad, active_seat, num_players)
    v_dec_rel = v_ema_rel.copy()
    next_v_rel = np.zeros((E, MAX_PLAYERS), dtype=np.float32)
    next_v_rel[0, :3] = [1.0 / 3, 1.0 / 3, 1.0 / 3]

    p_vec_abs = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    p_vec_abs[4, 0, :3] = [1.0, 0.0, 0.0]

    _, v_targets_rel, v_targets_abs = compute_v3_gae_and_round_td_targets(
        v_dec_rel=v_dec_rel,
        next_v_dec_rel=next_v_rel,
        v_ema_rel=v_ema_rel,
        next_v_ema_rel=next_v_rel,
        active_seat=active_seat,
        next_active_seat=next_active_seat,
        num_players=num_players,
        next_num_players=next_num_players,
        done=done,
        p_vec_abs=p_vec_abs,
        same_turn_next=same_turn_next,
        hidden_reveal_occurred=hidden_reveal,
        flip_occurred=flip_occurred,
        es_masked=es_masked,
        gamma=1.0,
        lambda_gae=0.93,
        lambda_round=0.85,
        td_mix=0.5,
    )

    # Hand-derived exact values:
    z_mc = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    g_td_4 = z_mc
    # t=3 has flip_occurred=True -> bootstraps from v_ema_abs[4] with lambda_round=0.85
    g_td_3 = 0.15 * v_ema_abs_true[4] + 0.85 * g_td_4
    # t=2 has flip_occurred=False -> intra-round, no decay!
    g_td_2 = g_td_3
    # t=1 has flip_occurred=True -> bootstraps from v_ema_abs[2]
    g_td_1 = 0.15 * v_ema_abs_true[2] + 0.85 * g_td_2
    # t=0 has flip_occurred=False -> intra-round, no decay!
    g_td_0 = g_td_1

    expected_abs = [0.5 * g + 0.5 * z_mc for g in (g_td_0, g_td_1, g_td_2, g_td_3, g_td_4)]
    for t in range(T):
        assert np.allclose(v_targets_abs[t, 0, :3], expected_abs[t], atol=1e-6)
        assert abs(float(v_targets_abs[t, 0, :3].sum()) - 1.0) < 1e-6
        # Check relative frame rotation at t=1 (active_seat=1 => rel[0] = abs[1], rel[1] = abs[2], rel[2] = abs[0])
        s = int(active_seat[t, 0])
        exp_rel = np.roll(expected_abs[t], -s)
        assert np.allclose(v_targets_rel[t, 0, :3], exp_rel, atol=1e-6)


def test_exploring_starts_zero_gradient_and_gae_isolation():
    # 1. Verify GAE strictly zeroes and breaks propagation across t <= t*
    T, E = 8, 1
    active_seat = (np.arange(T) % 2).reshape(T, E).astype(np.int32)
    next_active_seat = np.array([0], dtype=np.int32)
    num_players = np.full((T, E), 2, dtype=np.int32)
    next_num_players = np.array([2], dtype=np.int32)
    done = np.zeros((T, E), dtype=bool)
    done[7, 0] = True
    flip_occ = np.zeros((T, E), dtype=bool)
    flip_occ[3, 0] = True
    flip_occ[7, 0] = True
    same_turn = np.zeros((T, E), dtype=bool)
    hidden_rev = np.zeros((T, E), dtype=bool)

    es_masked = np.zeros((T, E), dtype=bool)
    es_masked[:4, 0] = True  # t* = 3 => t in {0, 1, 2, 3} masked, t in {4, 5, 6, 7} trainable

    v_dec = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    v_dec[:, 0, 0] = 0.4
    v_dec[:, 0, 1] = 0.6
    next_v = np.zeros((E, MAX_PLAYERS), dtype=np.float32)
    next_v[0, :2] = [0.5, 0.5]
    p_vec = np.zeros((T, E, MAX_PLAYERS), dtype=np.float32)
    p_vec[7, 0, :2] = [1.0, 0.0]

    adv, v_t_rel, v_t_abs = compute_v3_gae_and_round_td_targets(
        v_dec_rel=v_dec,
        next_v_dec_rel=next_v,
        v_ema_rel=v_dec,
        next_v_ema_rel=next_v,
        active_seat=active_seat,
        next_active_seat=next_active_seat,
        num_players=num_players,
        next_num_players=next_num_players,
        done=done,
        p_vec_abs=p_vec,
        same_turn_next=same_turn,
        hidden_reveal_occurred=hidden_rev,
        flip_occurred=flip_occ,
        es_masked=es_masked,
    )
    assert np.all(adv[:4, 0] == 0.0), f"Expected zero GAE for t <= t*, got {adv[:4, 0]}"
    assert np.any(np.abs(adv[4:, 0]) > 1e-3), "Expected non-zero GAE for t > t*"

    # 2. Full backward pass: batch with ONLY es_masked steps must produce EXACT 0.0 loss and 0.0 grad
    torch.manual_seed(31)
    model = PolicyValueNetV3()
    ema_pol = copy.deepcopy(model).eval()
    bsz = 6
    obs_seat, obs_global, seat_mask, subphase, _ = _make_synthetic_batch(bsz, seed=32)
    action_mask = torch.zeros((bsz, NUM_ACTIONS), dtype=torch.bool)
    action_mask[:, 84] = True
    action_mask[:, 82] = True
    action_mask[:, 83] = True
    action_mask[:, 73] = True
    actions = torch.where(subphase == 7, torch.full((bsz,), 82), torch.where(subphase == 8, torch.full((bsz,), 73), torch.full((bsz,), 84)))

    all_masked_out = torch.zeros(bsz, dtype=torch.bool)
    old_lp = torch.zeros(bsz)
    adv_t = torch.ones(bsz) * 5.0
    vt_t = torch.zeros((bsz, MAX_PLAYERS))
    vt_t[:, 0] = 1.0
    vw_t = torch.ones(bsz)
    step_round = torch.ones(bsz, dtype=torch.int32)
    margins = torch.zeros((bsz, MAX_PLAYERS))
    moments = torch.zeros((bsz, MAX_PLAYERS, 4))

    fwd = model.get_action_and_value(obs_seat, obs_global, seat_mask, subphase, action_mask, action=actions, return_aux=True)
    with torch.no_grad():
        ema_out = ema_pol(obs_seat, obs_global, seat_mask, subphase)
    aft = model.forward_afterstate(obs_seat, obs_global, seat_mask, return_aux=True)

    pg_loss, ent_loss, _, _ = compute_masked_ppo_policy_loss(fwd["log_prob"], old_lp, adv_t, fwd["entropy"], all_masked_out, 0.2)
    v_dec_loss = compute_v_vec_ce_loss(fwd["v_dec_log_probs"], vt_t, seat_mask, vw_t, all_masked_out)
    v_aft_loss = compute_v_vec_ce_loss(aft["v_after_log_probs"], vt_t, seat_mask, vw_t, all_masked_out)
    kl_loss = compute_kl_to_ema_loss(fwd["logits"], ema_out["logits"], action_mask, all_masked_out)
    hinge_loss = compute_entropy_floor_hinge_loss(fwd["entropy"], action_mask, step_round, all_masked_out)
    margin_loss = compute_hl_gauss_ce_loss(fwd["aux_margin"], margins, seat_mask & all_masked_out.unsqueeze(-1))
    flip_loss = compute_after_flip_moments_loss(aft["aux_flip_moments"], moments, seat_mask, all_masked_out)

    total_loss = pg_loss - 0.005 * ent_loss + 0.1 * hinge_loss + 0.02 * kl_loss + 0.5 * v_dec_loss + 0.5 * v_aft_loss + 0.1 * margin_loss + 0.1 * flip_loss
    assert float(total_loss.item()) == 0.0
    total_loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.all(p.grad == 0.0), f"Non-zero gradient on {name} for ES-masked steps!"

    # 3. sample_perturbed_action always picks legal actions even when n_legal < top_k
    for n_leg in (1, 2, 3, 7):
        am = torch.zeros((32, NUM_ACTIONS), dtype=torch.bool)
        am[:, :n_leg] = True
        lg = torch.randn((32, NUM_ACTIONS))
        chosen = sample_perturbed_action(lg, am, top_k=5, tau=1.5)
        assert torch.all(am[torch.arange(32), chosen]), f"Illegal action sampled for n_legal={n_leg}"


def test_hl_gauss_targets_and_loss():
    vals = torch.tensor([-25.0, -20.0, 0.0, 6.0, 20.0, 35.0])
    probs = hl_gauss_targets(vals, num_bins=AUX_MARGIN_BINS, vmin=-20.0, vmax=20.0, sigma=1.5)
    assert probs.shape == (6, 21)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(6), atol=1e-6)
    # Clamping: -25 == -20, +35 == +20
    assert torch.allclose(probs[0], probs[1], atol=1e-6)
    assert torch.allclose(probs[4], probs[5], atol=1e-6)
    # Symmetry around 0.0 (bin index 10)
    assert int(probs[2].argmax()) == 10
    assert torch.allclose(probs[2], probs[2].flip(0), atol=1e-6)
    # Peak at +6.0 -> bin index 13 (-20 + 13*2 = +6)
    assert int(probs[3].argmax()) == 13

    # Loss minimized when logits == log(probs)
    opt_logits = torch.log(probs.clamp(min=1e-12))
    bad_logits = torch.zeros_like(opt_logits)
    mask = torch.ones(6, dtype=torch.bool)
    l_opt = compute_hl_gauss_ce_loss(opt_logits, vals, mask, sigma=1.5)
    l_bad = compute_hl_gauss_ce_loss(bad_logits, vals, mask, sigma=1.5)
    assert float(l_opt.item()) < float(l_bad.item())
    assert float(compute_hl_gauss_ce_loss(bad_logits, vals, torch.zeros(6, dtype=torch.bool)).item()) == 0.0


def test_after_flip_moments_loss_conditional_masking():
    pred = torch.randn((4, MAX_PLAYERS, 4), requires_grad=True)
    target = torch.zeros((4, MAX_PLAYERS, 4))
    seat_mask = torch.zeros((4, MAX_PLAYERS), dtype=torch.bool)
    seat_mask[:, :2] = True
    valid = torch.ones(4, dtype=torch.bool)

    # Seat 0 has p_ge_30 = 0.0 (cond_mean should be masked out!), Seat 1 has p_ge_30 = 0.5
    target[:, 0, :] = torch.tensor([0.5, 0.2, 0.0, 0.0])
    target[:, 1, :] = torch.tensor([0.9, 0.3, 0.5, 1.1])

    loss = compute_after_flip_moments_loss(pred, target, seat_mask, valid)
    loss.backward()
    assert pred.grad is not None
    # Zero gradient on channel 3 where target p_ge_30 == 0 (seat 0) and on inactive seats (2..7)
    assert torch.all(pred.grad[:, 0, 3] == 0.0)
    assert torch.all(pred.grad[:, 2:, :] == 0.0)
    # Non-zero gradient on seat 1 channel 3
    assert torch.all(pred.grad[:, 1, 3] != 0.0)


def test_anti_collapse_kl_ema_entropy_hinge_and_wsd_lr():
    # 1. KL-to-EMA
    logits = torch.tensor([[1.0, 2.0, -50.0, 999.0], [0.5, -0.5, 0.2, 100.0]])
    action_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    valid = torch.tensor([True, True])
    assert float(compute_kl_to_ema_loss(logits, logits.clone(), action_mask, valid).item()) < 1e-6

    ema_logits = torch.tensor([[2.0, 1.0, 50.0, -999.0], [-0.5, 0.5, 0.2, -100.0]])
    kl_pos = compute_kl_to_ema_loss(logits, ema_logits, action_mask, valid)
    assert float(kl_pos.item()) > 0.05

    # 2. Phase-dependent entropy floor hinge
    # n_legal=4 => max_ent = ln(4) ≈ 1.3863
    am_4 = torch.zeros((4, NUM_ACTIONS), dtype=torch.bool)
    am_4[0, :4] = True  # R2, low H_norm=0.05 < 0.12 => penalty 0.07
    am_4[1, :4] = True  # R2, high H_norm=0.50 >= 0.12 => penalty 0.0
    am_4[2, :4] = True  # R6, low H_norm=0.02 < 0.06 => penalty 0.04
    am_4[3, :1] = True  # R2, forced move n_legal=1 => ignored!
    max_e = math.log(4.0)
    ent = torch.tensor([0.05 * max_e, 0.50 * max_e, 0.02 * max_e, 0.0])
    rounds = torch.tensor([2, 2, 6, 2], dtype=torch.int32)
    hinge = compute_entropy_floor_hinge_loss(ent, am_4, rounds, torch.ones(4, dtype=torch.bool))
    expected_hinge = (0.07 + 0.0 + 0.04) / 3.0
    assert abs(float(hinge.item()) - expected_hinge) < 1e-5

    # 3. WSD LR schedule
    base = 1.5e-4
    total = 100_000
    lr_start = compute_wsd_lr(base, 0, total, warmup_frac=0.03, decay_frac=0.15, min_lr_frac=0.05)
    lr_mid_warm = compute_wsd_lr(base, 1_500, total, warmup_frac=0.03, decay_frac=0.15, min_lr_frac=0.05)
    lr_plat1 = compute_wsd_lr(base, 5_000, total, warmup_frac=0.03, decay_frac=0.15, min_lr_frac=0.05)
    lr_plat2 = compute_wsd_lr(base, 84_000, total, warmup_frac=0.03, decay_frac=0.15, min_lr_frac=0.05)
    lr_decay_mid = compute_wsd_lr(base, 92_500, total, warmup_frac=0.03, decay_frac=0.15, min_lr_frac=0.05)
    lr_end = compute_wsd_lr(base, 100_000, total, warmup_frac=0.03, decay_frac=0.15, min_lr_frac=0.05)
    assert abs(lr_start - base * 0.05) < 1e-9
    assert lr_start < lr_mid_warm < base
    assert abs(lr_plat1 - base) < 1e-9
    assert abs(lr_plat2 - base) < 1e-9
    assert lr_end < lr_decay_mid < base
    assert abs(lr_end - base * 0.05) < 1e-9

    # 4. EMA update
    m1 = PolicyValueNetV3()
    m2 = copy.deepcopy(m1)
    with torch.no_grad():
        for p in m1.parameters():
            p.fill_(1.0)
        for p in m2.parameters():
            p.fill_(0.0)
    update_ema(m2, m1, decay=0.9)
    assert torch.allclose(m2.seat_fc1.weight, torch.full_like(m2.seat_fc1.weight, 0.1), atol=1e-6)


def test_three_tier_pool_bounds_active_k_and_mixed_v2_v3_anchors(tmp_path: Path):
    rng = np.random.default_rng(77)
    pool = ThreeTierPool(
        mirror_prob=0.50,
        recent_prob=0.30,
        anchor_prob=0.20,
        recent_max_size=16,
        anchor_max_size=32,
        pfsp_active_k=4,
        total_steps=10_000_000,
        device=torch.device("cpu"),
    )

    # Load frozen v2 (.bin FTN2) and v3 (.bin FTN3) external anchors
    v2_bin = export_f16_file(PolicyValueNet().eval(), tmp_path / "v2_anchor.bin")
    v3_model = PolicyValueNetV3().eval()
    v3_bin = export_f16_v3_file(v3_model, tmp_path / "v3_anchor.bin")
    a_v2_id = pool.load_external_anchor(v2_bin)
    a_v3_id = pool.load_external_anchor(v3_bin)
    assert isinstance(pool.get_model(ThreeTierPool.TIER_ANCHOR, a_v2_id), PolicyValueNet)
    assert isinstance(pool.get_model(ThreeTierPool.TIER_ANCHOR, a_v3_id), PolicyValueNetV3)

    # Fill recent ring buffer past capacity (20 > 16) and trigger log-spaced anchor promotion
    for i in range(20):
        step = (i + 1) * 500_000
        pool.add_recent_snapshot(v3_model, step=step)
        pool.maybe_promote_anchor(v3_model, step=step)
    assert len(pool.recent_pool) == 16
    assert len(pool.anchor_pool) > 2

    # Simulate episode assignments & verify bounded active_k and mixed v2/v3 inference
    pool.sync_slots(rng, rotate=False)
    assert pool.active_slot_count() <= 4

    counts = {0: 0, 1: 0, 2: 0}
    in_flight = []
    for _ in range(400):
        tier, hero_seat, opp_id = pool.acquire_episode(rng, n_players=3)
        counts[tier] += 1
        if tier != ThreeTierPool.TIER_MIRROR:
            in_flight.append((tier, opp_id))
            distinct_models = set(in_flight)
            assert len(distinct_models) <= 4
        if len(in_flight) > 20:
            t_rel, o_rel = in_flight.pop(0)
            pool.release_episode(t_rel, o_rel, hero_win_prob=0.5, num_players=3, rng=rng)
            pool.sync_slots(rng, rotate=True)

    # Approximate 50/30/20 distribution
    assert 0.38 < counts[0] / 400.0 < 0.62
    assert 0.18 < counts[1] / 400.0 < 0.42
    assert 0.10 < counts[2] / 400.0 < 0.32

    # Backfill episode aux sanity check across episode boundary
    done = np.array([[False], [True], [False], [True]], dtype=bool)
    step_round = np.array([[1], [2], [1], [3]], dtype=np.int32)
    term_round = np.array([[0], [2], [0], [3]], dtype=np.int32)
    margins = np.zeros((4, 1, MAX_PLAYERS), dtype=np.float32)
    margins[1, 0, :2] = [5.0, -5.0]
    margins[3, 0, :2] = [-8.0, 8.0]
    active_seat = np.array([[0], [1], [1], [0]], dtype=np.int32)
    num_players = np.full((4, 1), 2, dtype=np.int32)
    rem, rem_v, m_rel, m_v = backfill_v3_episode_aux(done, step_round, term_round, margins, active_seat, num_players)
    assert np.all(rem_v) and np.all(m_v)
    assert rem[:, 0].tolist() == [1.0, 0.0, 2.0, 0.0]
    assert np.allclose(m_rel[0, 0, :2], [5.0, -5.0])
    assert np.allclose(m_rel[1, 0, :2], [-5.0, 5.0])
    assert np.allclose(m_rel[2, 0, :2], [8.0, -8.0])
    assert np.allclose(m_rel[3, 0, :2], [-8.0, 8.0])

    # Checkpoint save & resume roundtrip
    model = PolicyValueNetV3()
    ema_t = copy.deepcopy(model)
    ema_p = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    cfg = PPOv3Config(output_dir=str(tmp_path))
    ckpt_path = save_v3_checkpoint(
        tmp_path / "latest.pt", model, ema_t, ema_p, opt, scaler, pool, cfg, update=7, global_step=12345, np_rng=rng
    )
    model2 = PolicyValueNetV3()
    ema_t2 = PolicyValueNetV3()
    ema_p2 = PolicyValueNetV3()
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1.5e-4)
    scaler2 = torch.amp.GradScaler("cuda", enabled=False)
    pool2 = ThreeTierPool(device=torch.device("cpu"))
    rng2 = np.random.default_rng(1)
    u, gs = load_v3_checkpoint(ckpt_path, model2, ema_t2, ema_p2, opt2, scaler2, pool2, rng2, torch.device("cpu"))
    assert (u, gs) == (7, 12345)
    assert len(pool2.recent_pool) == len(pool.recent_pool)
    assert len(pool2.anchor_pool) == len(pool.anchor_pool)
    assert torch.equal(model.trunk_in_fc.weight, model2.trunk_in_fc.weight)
