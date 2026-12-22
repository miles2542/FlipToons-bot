from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

import fliptoons_py


VALID_PRESETS = (
    "regime-r4-hybrid",
    "regime-r4-hybrid-max",
    "regime-r4-puct-all",
    "regime-r4-teacher-max",
    "regime-r4-2r-w64",
    "regime-r4-2r-w96",
    "regime-r4-puct-w64-s48",
    "regime-r4-w48",
    "regime-r4-w64",
    "regime-r3-w48",
    "mid",
    "fast",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate FTN4 Regime-Split Reanalyze .npz shards on CPU via fliptoons_py."
    )
    p.add_argument("--weights", type=str, required=True, help="Path to FTN4 .bin weights file")
    p.add_argument("--output-dir", type=str, required=True, help="Directory to write shard_XXXX.npz files")
    p.add_argument("--num-games", type=int, default=64, help="Total number of self-play games to generate")
    p.add_argument("--num-shards", type=int, default=1, help="Number of .npz shards to split games across")
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    p.add_argument(
        "--preset",
        type=str,
        default="regime-r4-hybrid",
        choices=VALID_PRESETS,
        help="SearchV3 preset",
    )
    p.add_argument(
        "--mode-mix",
        type=float,
        nargs=3,
        default=[0.25, 0.35, 0.40],
        metavar=("S1", "S2", "COMBINED"),
        help="Sampling probabilities for [S1, S2, Combined]",
    )
    p.add_argument(
        "--player-mix",
        type=float,
        nargs=3,
        default=[0.333, 0.333, 0.334],
        metavar=("P2", "P3", "P4"),
        help="Sampling probabilities for [2P, 3P, 4P]",
    )
    p.add_argument("--threads", type=int, default=0, help="Worker threads (0 = all available CPUs)")
    p.add_argument(
        "--structural-only",
        action="store_true",
        help="Use structural-only ObsV4 encoding (zeroing non-structural card identity features)",
    )
    p.add_argument("--c-scale", type=float, default=15.0, help="Completed-Q policy temperature scale")
    return p.parse_args(argv)


def split_games_across_shards(num_games: int, num_shards: int) -> List[int]:
    if num_games <= 0:
        raise ValueError(f"--num-games must be > 0, got {num_games}")
    if num_shards <= 0:
        raise ValueError(f"--num-shards must be > 0, got {num_shards}")
    actual_shards = min(num_games, num_shards)
    base = num_games // actual_shards
    rem = num_games % actual_shards
    return [base + (1 if i < rem else 0) for i in range(actual_shards)]


def generate_shards(
    weights_path: Path,
    output_dir: Path,
    num_games: int,
    num_shards: int,
    seed: int,
    preset: str,
    mode_mix: Sequence[float],
    player_mix: Sequence[float],
    threads: int,
    structural_only: bool,
    c_scale: float = 15.0,
) -> Dict[str, int]:
    bin_bytes = weights_path.read_bytes()
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_counts = split_games_across_shards(num_games, num_shards)

    total_games = 0
    total_decisions = 0
    total_afterstates = 0
    mode_dec_counts = [0, 0, 0]
    t_all = time.perf_counter()

    for shard_idx, n_games in enumerate(shard_counts):
        shard_seed = int((seed + shard_idx * 1_000_003) & 0xFFFFFFFFFFFFFFFF)
        t0 = time.perf_counter()
        batch = fliptoons_py.generate_reanalyze_v4_batch(
            bin_bytes,
            n_games,
            seed=shard_seed,
            mode_mix=list(mode_mix),
            player_mix=list(player_mix),
            preset=preset,
            structural_only=bool(structural_only),
            num_threads=int(threads),
            c_scale=float(c_scale),
        )
        dt = time.perf_counter() - t0

        shard_path = output_dir / f"shard_{shard_idx:04d}.npz"
        tmp_path = output_dir / f"shard_{shard_idx:04d}.tmp.npz"
        np.savez_compressed(tmp_path, **batch)
        os.replace(tmp_path, shard_path)

        n_dec = int(batch["seat_cards"].shape[0])
        n_aft = int(batch["after_seat_cards"].shape[0])
        modes = batch["mode_id"]
        c_s1 = int((modes == 0).sum())
        c_s2 = int((modes == 1).sum())
        c_cb = int((modes == 2).sum())
        mode_dec_counts[0] += c_s1
        mode_dec_counts[1] += c_s2
        mode_dec_counts[2] += c_cb

        total_games += n_games
        total_decisions += n_dec
        total_afterstates += n_aft
        size_mb = shard_path.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[shard {shard_idx:04d}/{len(shard_counts):04d}] "
            f"games={n_games} decisions={n_dec} afterstates={n_aft} "
            f"modes(S1/S2/Comb)={c_s1}/{c_s2}/{c_cb} "
            f"size={size_mb:.2f}MB time={dt:.2f}s ({n_games / max(dt, 1e-6):.2f} g/s) -> {shard_path}"
        )

    dt_all = time.perf_counter() - t_all
    print(
        f"[done] shards={len(shard_counts)} games={total_games} "
        f"decisions={total_decisions} afterstates={total_afterstates} "
        f"modes(S1/S2/Comb)={mode_dec_counts[0]}/{mode_dec_counts[1]}/{mode_dec_counts[2]} "
        f"time={dt_all:.2f}s ({total_games / max(dt_all, 1e-6):.2f} g/s)"
    )
    return {
        "shards": len(shard_counts),
        "games": total_games,
        "decisions": total_decisions,
        "afterstates": total_afterstates,
        "decisions_s1": mode_dec_counts[0],
        "decisions_s2": mode_dec_counts[1],
        "decisions_combined": mode_dec_counts[2],
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    generate_shards(
        weights_path=Path(args.weights),
        output_dir=Path(args.output_dir),
        num_games=args.num_games,
        num_shards=args.num_shards,
        seed=args.seed,
        preset=args.preset,
        mode_mix=args.mode_mix,
        player_mix=args.player_mix,
        threads=args.threads,
        structural_only=args.structural_only,
        c_scale=args.c_scale,
    )


if __name__ == "__main__":
    main()
