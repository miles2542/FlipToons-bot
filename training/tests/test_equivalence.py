from __future__ import annotations

import numpy as np
import pytest
import torch

import fliptoons_py
from training.export_weights import (
    EXPECTED_BIN_BYTES,
    EXPECTED_V3_BIN_BYTES,
    export_f16_bytes,
    export_f16_v3_bytes,
    roundtrip_f16_model,
)
from training.model_v3 import EXPECTED_V3_INFERENCE_PARAMS, PolicyValueNetV3
from training.model import (
    EXPECTED_INFERENCE_PARAMS,
    F_GLOBAL,
    F_SEAT,
    MAX_PLAYERS,
    NUM_ACTIONS,
    NUM_RL_SUBPHASES,
    PolicyValueNet,
)


def _sample_real_states(target_count: int = 1000, seed: int = 12345):
    """Sample real valid states from VecEnv across 2P-6P and both S2 and S1 seasons."""
    rng = np.random.default_rng(seed)
    obs_seats = []
    obs_globals = []
    seat_masks = []
    action_masks = []
    subphases = []
    num_players_list = []

    seen_subphases = set()
    for season, quota in (("s2", 750), ("s1", target_count - 750)):
        env = fliptoons_py.VecEnv(
            num_envs=64,
            seed=seed + (0 if season == "s2" else 999),
            season=season,
            m_flips=8,
            player_mix=(0.25, 0.25, 0.25, 0.25),
        )
        out = env.reset()
        collected = 0
        steps = 0
        while collected < quota and steps < 800:
            am = out["action_mask"]
            sp = out["subphase"]
            for i in range(64):
                if collected >= quota:
                    break
                sp_i = int(sp[i])
                if sp_i != 0 or (steps % 3 == 0 and i < 16):
                    obs_seats.append(out["obs_seat"][i].copy())
                    obs_globals.append(out["obs_global"][i].copy())
                    seat_masks.append(out["seat_mask"][i].copy())
                    action_masks.append(am[i].copy())
                    subphases.append(sp_i)
                    num_players_list.append(int(out["num_players"][i]))
                    seen_subphases.add(sp_i)
                    collected += 1

            probs = am.astype(np.float64)
            probs /= probs.sum(axis=1, keepdims=True)
            cdf = np.cumsum(probs, axis=1)
            u = rng.random((64, 1))
            actions = (cdf < u).sum(axis=1).astype(np.int64)
            actions = np.clip(actions, 0, NUM_ACTIONS - 1)
            out = env.step(actions)
            steps += 1

    return (
        np.stack(obs_seats, axis=0),
        np.stack(obs_globals, axis=0),
        np.stack(seat_masks, axis=0),
        np.stack(action_masks, axis=0),
        np.array(subphases, dtype=np.int32),
        np.array(num_players_list, dtype=np.int32),
        seen_subphases,
    )


def test_inference_param_count_and_bin_size():
    model = PolicyValueNet()
    assert model.inference_param_count() == EXPECTED_INFERENCE_PARAMS == 326_090
    blob = export_f16_bytes(model)
    assert len(blob) == EXPECTED_BIN_BYTES == 652_212
    assert blob[:4] == b"FTN2"


def test_pytorch_vs_rust_numerical_equivalence():
    torch.manual_seed(7)
    model = PolicyValueNet().eval()
    with torch.no_grad():
        for m in model.inference_modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.mul_(1.5)
                if m.bias is not None:
                    m.bias.uniform_(-0.2, 0.2)

    blob = export_f16_bytes(model)
    model_f16rt = roundtrip_f16_model(model)

    obs_seat, obs_global, seat_mask, action_mask, subphase, num_players, seen_subphases = (
        _sample_real_states(target_count=1000, seed=2026)
    )

    assert obs_seat.shape == (1000, MAX_PLAYERS, F_SEAT)
    assert obs_global.shape == (1000, F_GLOBAL)
    assert set(num_players.tolist()).issuperset({2, 3, 4, 5, 6})
    assert len(seen_subphases) >= 7, f"Too few subphases covered: {seen_subphases}"

    rust_logits, rust_v, rust_v_after = fliptoons_py.nn_forward_bin(
        blob, obs_seat, obs_global, seat_mask, subphase
    )

    with torch.no_grad():
        t_seat = torch.from_numpy(obs_seat)
        t_glob = torch.from_numpy(obs_global)
        t_sm = torch.from_numpy(seat_mask)
        t_sp = torch.from_numpy(subphase)

        pt_f32 = model(t_seat, t_glob, t_sm, t_sp)
        pt_f16 = model_f16rt(t_seat, t_glob, t_sm, t_sp)

    pt_f32_logits = pt_f32["logits"].numpy()
    pt_f32_v = pt_f32["v_vec"].numpy()
    pt_f16_logits = pt_f16["logits"].numpy()
    pt_f16_v = pt_f16["v_vec"].numpy()

    legal_mask = action_mask.astype(bool)
    f32_logit_err = float(np.abs(pt_f32_logits[legal_mask] - rust_logits[legal_mask]).max())
    f32_v_err = float(np.abs(pt_f32_v - rust_v).max())
    f16_logit_err = float(np.abs(pt_f16_logits[legal_mask] - rust_logits[legal_mask]).max())
    f16_v_err = float(np.abs(pt_f16_v - rust_v).max())

    pt_masked = np.where(legal_mask, pt_f32_logits, -1e9)
    rs_masked = np.where(legal_mask, rust_logits, -1e9)
    argmax_agree = float((pt_masked.argmax(axis=1) == rs_masked.argmax(axis=1)).mean())

    print(
        f"\nEquivalence (N=1000, real subphases={sorted(seen_subphases)}): "
        f"f32_max_logit_err={f32_logit_err:.6f}, f32_max_v_err={f32_v_err:.6f}, "
        f"f16rt_max_logit_err={f16_logit_err:.6e}, f16rt_max_v_err={f16_v_err:.6e}, "
        f"argmax_agree={argmax_agree * 100:.2f}%"
    )

    assert f32_logit_err < 1e-2, f"f32 logit max abs err {f32_logit_err} >= 1e-2"
    assert f32_v_err < 1e-2, f"f32 V_vec max abs err {f32_v_err} >= 1e-2"
    assert f16_logit_err < 1e-4, f"f16-rt logit max abs err {f16_logit_err} >= 1e-4"
    assert f16_v_err < 1e-4, f"f16-rt V_vec max abs err {f16_v_err} >= 1e-4"
    assert argmax_agree > 0.995, f"argmax agreement {argmax_agree:.4f} <= 0.995"

    # Also verify all 10 subphase gates (0..9, incl. PigPlacement=8 & AlligatorDismiss=9) directly
    all_sp = np.arange(NUM_RL_SUBPHASES, dtype=np.int32)
    s_seat = obs_seat[:NUM_RL_SUBPHASES]
    s_glob = obs_global[:NUM_RL_SUBPHASES]
    s_sm = seat_mask[:NUM_RL_SUBPHASES]
    r_log_all, r_v_all, r_va_all = fliptoons_py.nn_forward_bin(blob, s_seat, s_glob, s_sm, all_sp)
    assert np.allclose(r_va_all, r_v_all, atol=1e-6)
    assert np.allclose(rust_v_after, rust_v, atol=1e-6)
    with torch.no_grad():
        p_all = model_f16rt(
            torch.from_numpy(s_seat),
            torch.from_numpy(s_glob),
            torch.from_numpy(s_sm),
            torch.from_numpy(all_sp),
        )
    p_log_all = p_all["logits"].numpy()
    p_v_all = p_all["v_vec"].numpy()
    active_entries = p_log_all > -1e8
    assert np.array_equal(active_entries, r_log_all > -1e8), "Subphase gate mask mismatch!"
    assert float(np.abs(p_log_all[active_entries] - r_log_all[active_entries]).max()) < 1e-4
    assert float(np.abs(p_v_all - r_v_all).max()) < 1e-4


def test_pytorch_vs_rust_v3_ftn3_equivalence():
    torch.manual_seed(19)
    model = PolicyValueNetV3().eval()
    assert model.inference_param_count() == EXPECTED_V3_INFERENCE_PARAMS == 694_090
    with torch.no_grad():
        for m in model.inference_modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.mul_(1.3)
                if m.bias is not None:
                    m.bias.uniform_(-0.2, 0.2)
            elif isinstance(m, torch.nn.Parameter):
                m.uniform_(-0.2, 0.2)

    blob = export_f16_v3_bytes(model)
    assert len(blob) == EXPECTED_V3_BIN_BYTES == 1_388_212
    assert blob[:4] == b"FTN3"
    model_f16rt = roundtrip_f16_model(model)

    obs_seat, obs_global, seat_mask, action_mask, subphase, num_players, seen_subphases = (
        _sample_real_states(target_count=500, seed=2027)
    )
    rust_logits, rust_v_dec, rust_v_after = fliptoons_py.nn_forward_bin(
        blob, obs_seat, obs_global, seat_mask, subphase
    )

    with torch.no_grad():
        t_seat = torch.from_numpy(obs_seat)
        t_glob = torch.from_numpy(obs_global)
        t_sm = torch.from_numpy(seat_mask)
        t_sp = torch.from_numpy(subphase)
        pt_f16 = model_f16rt(t_seat, t_glob, t_sm, t_sp)

    pt_logits = pt_f16["logits"].numpy()
    pt_v_dec = pt_f16["v_dec"].numpy()
    pt_v_after = pt_f16["v_after"].numpy()

    legal_mask = action_mask.astype(bool)
    f16_logit_err = float(np.abs(pt_logits[legal_mask] - rust_logits[legal_mask]).max())
    f16_vdec_err = float(np.abs(pt_v_dec - rust_v_dec).max())
    f16_vafter_err = float(np.abs(pt_v_after - rust_v_after).max())

    pt_masked = np.where(legal_mask, pt_logits, -1e9)
    rs_masked = np.where(legal_mask, rust_logits, -1e9)
    argmax_agree = float((pt_masked.argmax(axis=1) == rs_masked.argmax(axis=1)).mean())

    print(
        f"\nV3 FTN3 Equivalence (N=500): "
        f"f16rt_max_logit_err={f16_logit_err:.6e}, "
        f"f16rt_max_vdec_err={f16_vdec_err:.6e}, "
        f"f16rt_max_vafter_err={f16_vafter_err:.6e}, "
        f"argmax_agree={argmax_agree * 100:.2f}%"
    )

    assert f16_logit_err < 1e-4, f"V3 f16-rt logit max abs err {f16_logit_err} >= 1e-4"
    assert f16_vdec_err < 1e-4, f"V3 f16-rt V_dec max abs err {f16_vdec_err} >= 1e-4"
    assert f16_vafter_err < 1e-4, f"V3 f16-rt V_after max abs err {f16_vafter_err} >= 1e-4"
    assert argmax_agree == 1.0, f"V3 argmax agreement {argmax_agree:.4f} < 1.0"

    # Verify all 10 subphase gates directly
    all_sp = np.arange(NUM_RL_SUBPHASES, dtype=np.int32)
    s_seat = obs_seat[:NUM_RL_SUBPHASES]
    s_glob = obs_global[:NUM_RL_SUBPHASES]
    s_sm = seat_mask[:NUM_RL_SUBPHASES]
    r_log_all, r_vd_all, r_va_all = fliptoons_py.nn_forward_bin(blob, s_seat, s_glob, s_sm, all_sp)
    with torch.no_grad():
        p_all = model_f16rt(
            torch.from_numpy(s_seat),
            torch.from_numpy(s_glob),
            torch.from_numpy(s_sm),
            torch.from_numpy(all_sp),
        )
    p_log_all = p_all["logits"].numpy()
    active_entries = p_log_all > -1e8
    assert np.array_equal(active_entries, r_log_all > -1e8), "V3 subphase gate mask mismatch!"
    assert float(np.abs(p_log_all[active_entries] - r_log_all[active_entries]).max()) < 1e-4
    assert float(np.abs(p_all["v_dec"].numpy() - r_vd_all).max()) < 1e-4
    assert float(np.abs(p_all["v_after"].numpy() - r_va_all).max()) < 1e-4
