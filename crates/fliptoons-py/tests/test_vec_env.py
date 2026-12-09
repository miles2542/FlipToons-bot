import time
import numpy as np
import pytest
import fliptoons_py


def sample_masked_actions(action_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast vectorized uniform sampling over legal actions in action_mask [N, 85]."""
    noise = rng.random(action_mask.shape, dtype=np.float32)
    scores = np.where(action_mask, noise + 1.0, -1.0)
    return np.argmax(scores, axis=1).astype(np.int64)


def test_vec_env_shapes_and_illegal_action_rejection():
    n_envs = 16
    env = fliptoons_py.VecEnv(num_envs=n_envs, seed=123, season="s2", m_flips=64)
    out = env.reset()

    assert out["obs_seat"].shape == (n_envs, fliptoons_py.MAX_PLAYERS, fliptoons_py.F_SEAT)
    assert out["obs_seat"].dtype == np.float32
    assert out["obs_global"].shape == (n_envs, fliptoons_py.F_GLOBAL)
    assert out["obs_global"].dtype == np.float32
    assert out["seat_mask"].shape == (n_envs, fliptoons_py.MAX_PLAYERS)
    assert out["seat_mask"].dtype == np.bool_
    assert out["action_mask"].shape == (n_envs, fliptoons_py.NUM_ACTIONS)
    assert out["action_mask"].dtype == np.bool_
    assert out["subphase"].shape == (n_envs,)
    assert out["same_turn_next"].shape == (n_envs,)
    assert out["hidden_reveal_occurred"].shape == (n_envs,)
    assert out["active_seat"].shape == (n_envs,)
    assert out["num_players"].shape == (n_envs,)
    assert out["done"].shape == (n_envs,)
    assert out["p_vec"].shape == (n_envs, fliptoons_py.MAX_PLAYERS)
    assert out["next_flip_fame"].shape == (n_envs, fliptoons_py.MAX_PLAYERS)
    assert out["remaining_rounds"].shape == (n_envs,)

    # Every env must have >= 2 legal actions (1-action forced states are auto-skipped).
    legal_counts = out["action_mask"].sum(axis=1)
    assert np.all(legal_counts >= 2)

    # Passing an illegal action must raise ValueError.
    illegal_actions = np.argmin(out["action_mask"].astype(np.int32), axis=1).astype(np.int64)
    assert not out["action_mask"][0, illegal_actions[0]]
    with pytest.raises(ValueError, match="illegal action"):
        env.step(illegal_actions)


def test_vec_env_100k_random_masked_steps_and_terminal_p_vec():
    n_envs = 256
    n_iters = 400  # 256 * 400 = 102,400 decision steps
    env = fliptoons_py.VecEnv(num_envs=n_envs, seed=2026, season="s2", m_flips=64)
    rng = np.random.default_rng(7)
    out = env.reset()

    seen_player_counts = set(int(x) for x in out["num_players"])
    terminal_episodes = 0
    same_turn_count = 0
    reveal_count = 0
    flip_count = 0

    for _ in range(n_iters):
        actions = sample_masked_actions(out["action_mask"], rng)
        out = env.step(actions)

        assert np.all(np.isfinite(out["obs_seat"]))
        assert np.all(np.isfinite(out["obs_global"]))
        assert np.all(out["action_mask"].sum(axis=1) >= 2)

        seen_player_counts.update(int(x) for x in out["num_players"])
        same_turn_count += int(out["same_turn_next"].sum())
        reveal_count += int(out["hidden_reveal_occurred"].sum())
        flip_count += int(out["flip_occurred"].sum())

        done_mask = out["done"]
        if np.any(done_mask):
            p_done = out["p_vec"][done_mask]
            assert np.all(np.isfinite(p_done))
            assert np.all(p_done >= 0.0)
            p_sums = p_done.sum(axis=1)
            assert np.allclose(p_sums, 1.0, atol=1e-4), f"bad p_vec sums: {p_sums}"
            assert np.all(out["remaining_rounds"][done_mask] == 0.0)
            terminal_episodes += int(done_mask.sum())

    assert terminal_episodes >= 500, f"expected >=500 episodes, got {terminal_episodes}"
    assert seen_player_counts == {2, 3, 4, 5, 6}, f"missing player counts: {seen_player_counts}"
    assert same_turn_count > 0
    assert flip_count > 0
    print(
        f"\n[100k contract] steps={n_envs * n_iters:,} episodes={terminal_episodes:,} "
        f"same_turn={same_turn_count:,} reveals={reveal_count:,} flips={flip_count:,} "
        f"players={sorted(seen_player_counts)}"
    )


@pytest.mark.parametrize("n_envs", [256, 512])
def test_vec_env_throughput_benchmark(n_envs: int):
    env = fliptoons_py.VecEnv(num_envs=n_envs, seed=99, season="s2", m_flips=64)
    rng = np.random.default_rng(42)
    out = env.reset()

    # Warmup
    for _ in range(10):
        out = env.step(sample_masked_actions(out["action_mask"], rng))

    n_iters = 200
    t0 = time.perf_counter()
    for _ in range(n_iters):
        actions = sample_masked_actions(out["action_mask"], rng)
        out = env.step(actions)
    dt = time.perf_counter() - t0
    total_steps = n_envs * n_iters
    steps_per_sec = total_steps / dt
    print(f"\n[bench N={n_envs}] {total_steps:,} steps in {dt:.3f}s -> {steps_per_sec:,.0f} steps/sec")
    assert steps_per_sec >= 30_000.0, f"throughput {steps_per_sec:.0f} < 30,000 steps/sec"
