# Training Arc: From First PPO Policy to `v0.3.0`

This document traces the full machine learning, reinforcement learning, and search-algorithm progression behind the **FlipToons BGA Advisor** (`miles2542/FlipToons-bot`), from the first pure-PPO neural checkpoint (`FTN2`) to the shipping `v0.3.0` model (`Base-Gen6-F7-TMax`, `1.77 MB` quantized `f16` weights) paired with the `regime-r4-hybrid-deep` anytime search routing.

All win rates and Elo figures come from **Common Random Numbers (CRN) paired-seed benchmarks** (`fliptoons-cli bench`), where every seed is replayed across all seat permutations. Human-play calibration metrics are measured on real Board Game Arena (BGA) game replays scored by `fliptoons-cli analyze-replays`.

## Executive Progression Summary

| Generation | Format & Arch | Params / Size (`f16`) | Modes Covered | Training Method | Defining Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`FTN2`** | `v2` (`model.py`) | `326,090` / `652 KB` | Season 2 (5-slot) | Pure PPO + PFSP (250M steps) | **`+223.3 Elo`** 2P vs `mc-ev` heuristic; plateaued at ~200M steps |
| **`FTN3`** | `v3-Slot64` (`model_v3.py`) | `694,090` / `~1.4 MB` | Season 2 (5-slot) | Hardened PPO + `V_after` + early Reanalyze (`Gen1–Gen2`) | `V_after` **`R² = 0.963`**; matched `FTN2-250M` at 30M–150M steps; search saturated at `+10–16 Elo` |
| **`FTN4-Base` (`arch=0`)** | `v4` (`model_v4.py`) | `879,856` / `1.68 MB` | S1 + S2 + Combined (7-slot) | Hybrid-factorized RL + WSD cooldown + Reanalyze (`Gen1–Gen3`) | Closed-form `DeckSummary` (`R² = 0.9948`); first `Base` model `< 3.00` NLL (`2.9856`) on 1600+ replays |
| **`FTN4-Large` (`arch=0/1`)** | `v4` (`model_v4.py`) | `~2.64M` / `5.04–5.30 MB` | S1 + S2 + Combined (7-slot) | Self-play PPO + Reanalyze (`Gen1–Gen6`) + 4P PPO polish | Record **`2.2410`** 1600+ NLL; `+65.9 Elo` raw-NN 2P; rejected for shipping after `-128.1 Elo` 4P search drop |
| **`FTN4-Base` (`arch=1`, `v0.3.0`)** | `v4` + Horizon-Mixture (`Base-Gen6-F7-TMax`) | `886,867` / `1.77 MB` | S1 + S2 + Combined (7-slot) | 6 gens of iterative Reanalyze distillation (`Teacher-Max` shards) | **`2.2987`** 1600+ NLL, **`Brier 0.3466`**, **`+34.9 Elo`** 2P matched-search (280g); shipped in `extension/wasm/` |

### Key Training & Evaluation Scripts

| Script | Purpose |
| :--- | :--- |
| `training/model.py`, `training/train_ppo.py`, `training/export_weights.py` | First-generation `FTN2` architecture, maskable PPO + PFSP self-play, and `FTN2` exporter |
| `training/model_v3.py`, `training/train_ppo_v3.py`, `training/reanalyze_v3.py` | `FTN3` (`v3-Slot64`) joint seat-market attention, decoupled `V_after` head, and early Gumbel-Reanalyze + KL-anchored PPO polish |
| `training/model_v4.py` | `FTN4` 60-card, 7-slot Combined architecture with shared card embeddings, FiLM mode conditioning, dynamic `base`/`large` scaling, and `arch_variant=1` Horizon-Mixture PMF head |
| `training/train_ppo_v4.py` | `FTN4` self-play PPO with Afterstate-GAE, auxiliary heads, PFSP opponent pools, and KL-anchor support |
| `training/generate_reanalyze_shards_v4.py` | Multi-threaded CPU shard generator running search teachers to produce `.npz` distillation buffers |
| `training/reanalyze_v4.py` | Offline search-to-network distillation with advantage-standardized Completed-Q targets and prior temperature calibration |
| `training/export_weights_v4.py` | `FTN4` `f16` binary exporter (64-byte header) verified against Rust SIMD128 inference (`max err 4.47e-08`) |

## 1. First-Generation Pure PPO (`FTN2`, 326K params)

### Breakthrough vs. Heuristic Baseline
The first neural generation (`training/model.py`) was built strictly for Season 2 (5 market slots, 85 canonical actions). It encoded each seat (`[B, 8, 161]`) through a 2-layer `SeatEncoder` (`D_seat = 64`), ran 2-head Pre-LN `SeatSelfAttn`, concatenated global features (`[B, 274]`), and passed the representation through a `ResMLP` trunk (`D_trunk = 192`) into a factorized win-probability head (`V_vec`) and subphase-gated policy heads (**`326,090` inference parameters**, `652,212 B` in `f16`).

Trained with maskable PPO (`training/train_ppo.py`, `gamma = 1.0`, `lambda_gae = 0.93`, pure Monte Carlo `V_vec` cross-entropy, mirror-only value loss, and sticky-slot Prioritized Fictitious Self-Play with `pfsp_max_size = 24`), it quickly surpassed the hand-crafted Monte Carlo EV heuristic (`mc-ev`, 128 turn sequences × 64 rollouts + 500-rollout Final-Flip Solver):

| Checkpoint (Season 2, vs `mc-ev`) | 2P (`50.0%` par) | 3P (`33.3%` par) | 4P (`25.0%` par) |
| :--- | :--- | :--- | :--- |
| **`FTN2` 30M Pure NN** (240g) | `64.58%` (`+104.4 Elo`) | `47.92%` (`+105.9 Elo`) | `31.67%` (`+57.2 Elo`) |
| **`FTN2` 250M Pure NN** (240g) | `78.33%` (`+223.3 Elo`) | `48.75%` (`+111.7 Elo`) | `36.25%` (`+92.8 Elo`) |
| **`FTN2` 250M + FinalSolver** (240g) | **`78.75%` (`+227.6 Elo`)** | **`51.67%` (`+132.0 Elo`)** | **`41.25%` (`+129.4 Elo`)** |

In head-to-head (H2H) play, `250M` beat `30M` (`+43.7 Elo` 2P / `+53.9 Elo` 4P) and `150M` (`+24.4` 2P / `+20.5` 4P), but effectively tied `200M` (`+3.5 Elo` 2P). Pure PPO had hit a hard plateau.

### Root-Cause Diagnostics at 250M Steps
Auditing 1,800 self-play games and training logs exposed four compounding bottlenecks:

1. **Policy entropy collapse & optimization freeze:** Policy entropy fell to **`0.116–0.123 nats`**, leaving **`70–72%` of decisions with `>99%` probability mass on a single action**. `approx_kl` collapsed `22×` (`0.01226 -> 0.00055`) and `clipfrac` fell to `0.63%`.
2. **Flatlined value and auxiliary heads:** `v_ce` (`0.876–0.882`) and `aux_loss` (`0.134–0.136`) made zero progress between 50M and 250M steps. Early-game (Rounds 1–3) value `R²` stayed at `0.074–0.187` (versus `0.915–0.941` on the Final Market Turn).
3. **Narrow PFSP window:** All 24 snapshots in the active opponent pool came from the final `38.7M` steps (`211M–249M`) of nearly frozen policies, starving the policy of diverse tactical challenges.
4. **1-ply Expectimax maximizer's bias:** Against `FTN2-250M` pure NN, default 1-ply Expectimax was statistically flat (`2P -21.7 Elo`, `3P -8.8 Elo`, `4P +18.8 Elo` over 818 CRN games). Widening 1-ply search `4×` (`wide4x`) actually **lost `-49.0 Elo` in 2P** across independent seed splits because the maximizer exploited noisy `V_vec` overestimates on low-prior prefixes.

## 2. Afterstate Value & Early Reanalyze (`FTN3`, `v3-Slot64`)

### Decoupled Pre-Flip Afterstate Value (`V_after`)
In FlipToons, the main source of variance on any decision is the upcoming stochastic Flip. `FTN3` (`training/model_v3.py`, **`694,090` params**) replaced seat-only attention with a 2-layer, 4-head joint seat-market attention encoder (`D_tok = 64`), widened the trunk to 3 residual blocks (`D_trunk = 256`), and introduced a **decoupled pre-Flip afterstate value head (`V_after`)** trained alongside the standard decision value head (`V_dec`).

Even at just **30M steps** of GPU self-play, `FTN3` dramatically improved sample efficiency and calibration:
- **Anti-collapse dynamics:** Healthy policy entropy (`0.305 nats` at 30M, `0.229 nats` at 150M vs `FTN2`'s `0.120 nats`).
- **Pre-Flip accuracy (`diag-b2`):** On 300 states × 128 Flips, `V_after` reached **`R² = +0.947`** at 30M (`FTN2` fallback: `R² = +0.444`), **`+0.957`** at 150M, and **`+0.963`** after Reanalyze `Gen1` (`R5 = +0.972`, `R7 = +0.968`, `MAE = 0.0279`).
- **Self-play progression vs `mc-ev` (240g):**
  - `v3-30M` pure NN hit `75.83% (+198.7 Elo)` in 2P — `+94.3 Elo` ahead of `v2-30M` and matching `v2-250M` pure NN H2H (`50.50%`, `+3.5 Elo`) in 1/8th the steps.
  - `v3-150M` pure NN reached `40.00% (+120.4 Elo)` in 4P (`+27.6 Elo` over `v2-250M`).
  - `v3-Gen1` polished (after Reanalyze + KL-anchored PPO) reached `49.58% (+117.5 Elo)` in 3P and `42.92% (+141.3 Elo)` in 4P.

### Full-Turn Search Branching & The Search Saturation Audit
Upgrading the search engine (`search_v3.rs`) from greedy 2nd-action rollouts to **full-turn hero branching** (top-8 2nd actions in the Final Market PMF DP and top-3 soft-max 2nd actions in the Fast Pass) immediately lifted `v3-Gen1` by `+22.9 Elo` on average across 2P/3P/4P (`+20.9 / +25.5 / +22.4`) and pushed `v3-Gen2` Fast-Only to `44.17% (+150.1 Elo)` vs `mc-ev` in 4P.

However, when evaluated with a strict **high-N promotion gate** (`5,120` CRN games across 2P/3P/4P against converged `v3-Gen2` pure NN), *every* `FTN3` search variant hit the same ceiling:

| `v3-Gen2` Search Variant vs Pure NN (`1,280g` each) | 2P Elo | 3P Elo | 4P Elo | Mean Elo |
| :--- | :---: | :---: | :---: | :---: |
| **`Fast-Only` (`fast=24`, post-fix)** | `+4.6` | `+6.5` | `-2.9` | **`+2.7`** |
| **`Mid-PUCT v3` (`w=16, s=48`, post-fix)** | `-10.4` | `+33.7` | `+5.7` | **`+9.7`** |
| **`Mid v2` (2-round flat `w=64`, post-fix)** | `+10.4` | `+27.5` | `+11.4` | **`+16.4`** |

Four concrete search bugs were discovered and fixed during the audit (turn-plan caching skipping search on ~46% of nontrivial 2P decisions, un-control-variated Round `r+2` Flip widening in 2P PUCT, discarded Fast-Pass `V_after` anchors, and unfiltered `snapshot()` ranking). Yet fixing all four bugs left the ceiling virtually unchanged at **`~+10–16 Elo`**, and high-N pure-NN H2H across `v2-250M`, `v3-150M`, `Gen1`, and `Gen2` sat at `~0 Elo` (`1,280g` per matchup).

A Bayes-ceiling audit (`diag-b5`) explained why: `v3-Gen2`'s value head was already capturing `87.8%–92.7%` of the Round 1–3 Bayes ceiling (`RMSE 0.033–0.040`). Meanwhile, pure offline Reanalyze (`training/reanalyze_v3.py`) had stalled in an **identity-distillation trap**: using `c_scale = 15.0` kept `kl_to_search` at only **`0.0055–0.0058 nats`**, so the student barely moved away from its teacher's own prior.

## 3. Multi-Mode Scaling & Iterative Reanalyze (`FTN4`, S1 + S2 + Combined)

To break out of Season-2 saturation and cover all real-world BGA play, the project completed the full **60/60 card catalog** (Season 1 + Season 2, verified to **`99.74%` legal fidelity** across 68 real high-Elo BGA replays, `4,287 / 4,298` actions — `100.00%` on Pure S2), widened the engine to `MAX_MARKET_SLOTS = 7` (5 slots for S1/S2, 7 slots for Combined), and redesigned the network from the ground up as **`FTN4`** (`training/model_v4.py`).

### Architecture & Feature Upgrades
- **Hybrid-factorized `FTN4` backbone:** Shared `CardEmbed[60, 48]` table, 2-layer+ joint seat-market attention, FiLM mode conditioning across player counts and card pools (Season 1, Season 2, Combined, random starters, Pig toggle), `147` canonical actions, and decoupled `V_dec` / `V_after` heads.
- **Closed-form `DeckSummary` features:** Deterministic $O(D)$ analytical flip-EV and deck-distribution features achieving **`R² = 0.9948`** against empirical Monte Carlo Flip values at negligible WASM cost.
- **Dynamic capacity (`base` vs `large`):** A 64-byte `FTN4` header cleanly supports both:
  - **`Base` (`arch_variant=0`):** `879,856` params (`1.68 MB` `f16`). With **`arch_variant=1`** (Horizon-Mixture 3-mode × 32-bin PMF head, `F7`): **`886,867` params (`1.77 MB` `f16`)**.
  - **`Large` (`arch_variant=0/1`):** `d_card=64, d_tok=96, 3 attn layers, 6 heads, d_trunk=384, 6 res blocks, d_v=96` — **`~2.64M` params (`5.04–5.30 MB` `f16`)**.
- **Afterstate-GAE & un-stuck Reanalyze:** Replacing `c_scale = 15.0` with **advantage-standardized Completed-Q distillation** (`training/reanalyze_v4.py`, `c_scale = 50.0` in shard generation) raised `val_kl_to_search` from `0.0055` into a healthy **`0.097–0.187 nats`**, while decoupled CPU shard generation (`training/generate_reanalyze_shards_v4.py`) let search teachers run independently of GPU training.

### Initial `FTN4` Self-Play & WSD Cooldown
GPU self-play trained both scales from scratch, followed by Warmup-Stable-Decay (WSD) cooldown runs (`lr: 1.5e-4 -> 7.5e-6`):
- **`Base 81.9M`:** Beat `v3-Gen2` in Pure S2 by **`+30.2 Elo` mean** (`+52.5 / +25.5 / +12.6`).
- **`Base 155M-CD` (`81.95M -> 155.03M`):** `ext_mcev_wr 79.27%` (peak `80.08%`). Beat `Base 81.9M` by **`+22.0 Elo` in S2** and lifted Combined by `+16.9 Elo` over pre-cooldown `122M`, though `880K` params showed saturation in Combined (`-4.7` vs `81.9M`).
- **`Large 132M-CD` (`68.52M -> 132.02M`):** Reached **`51.06%` Top-1** on 68 high-Elo (`1600+`) BGA replays (`3P 52.43%`, `R1–R3 58.16%`), beat `Large 68.5M` by **`+26.4 Elo` in S2**, and beat `Large-Gen1` by **`+24.9 Elo` in Combined**.

### Search Architecture Gates: Discovering Player-Count Regimes
A `2,040`-game search architecture gate on `Base 81.9M` revealed that **no single search tree works best for all player counts**:

| Player Count | Winning Search Architecture | Gate Result (vs Raw NN, S2) | Why |
| :---: | :--- | :--- | :--- |
| **2P** | **Flat `TwoRound` (`W=96`)** | **`+49.6 Elo`** (CI `[+5.3, +93.8]`, stat-sig) | Zero-sum duel; wide world coverage on hero + single opponent beats shallow tree depth |
| **3P** | **Deep `PUCT` (`W=48–64, s=48`)** | **`+62.0 Elo`** (CI `[+10.7, +113.3]`, stat-sig) | 3-player dynamics reward multi-ply tree lookahead; crushed `puct32x16` (`+4.3`) |
| **4P** | **Flat `TwoRound` (`W=96`) / `1-round W=64`** | **`+43.7 Elo` (`2r-w96`)**; `puct64x48` **`-5.8 Elo`** | 3 opponents amplify tree branching noise; PUCT lags until paired with 4P-rebalanced weights |

This led directly to the locked hybrid presets in `search_v3.rs`:
- **`regime-r4-hybrid` / `regime-r4-hybrid-max`:** `2P/4P: TwoRound W=64/96`, `3P: PUCT W=48/64 s=48`, `Final opp W=48/64` (`15s` anytime budget). Against raw NN on `Base 155M-CD`, `hybrid-max` delivered **`+22.2 Elo` S2** and **`+35.4 Elo` Combined** (`2P +49.0*`, `3P +45.9`, `4P +11.4`).
- **`regime-r4-teacher-max`:** Offline shard-generation teacher (`R3+`, `2P/3P PUCT W=96 s=64`, `4P PUCT W=64 s=32`, `R1 W=48`, `Final W=96`, `120s` cap). On `Base-Gen5-F7` in 2P Combined, `Teacher-Max` beat both raw NN and `hybrid-max` by **`+34.9 Elo`** (`4×` `hybrid-max`'s `+8.7 Elo` lift over raw NN).

### Iterative Reanalyze Distillation (`Gen1` -> `Gen6`)
- **`Gen1` (`51,680` decisions, CPU distill):** `Large-Gen1` set a new replay NLL record (`2.4983` on 68 `1600+` replays, `50.81%` Top-1, `+13.1 Elo` S2 vs `Large 68.5M`). `Base-Gen1` was flat (`+2.0 Elo` S2) because its pre-gate teacher (`regime-r4-w48`) was too weak.
- **`Gen2` (`89` hybrid-search shards, `4,450` games, `199,290` decisions):**
  - `Base-Gen2` dropped 68-replay `1600+` NLL from `3.9192 -> 3.1203` (`-0.80` NLL) and **beat `Large-Gen2` by `+9.4 Elo` grand mean** at 1/3rd the size and `2.1×` faster inference.
  - `Large-Gen2-ep3` became the first model under `3.00` NLL on the 68-replay set (`2.9902`).
  - Short KL-anchored PPO polish (`Base-Gen2-PPO`, `26.8M` steps) recovered `Base-Gen2`'s 4P S2 covariate shift (`-29.0 -> +12.1`, a `+41.1 Elo` swing), though replay NLL drifted back up (`3.1203 -> 3.7734`).
- **`Gen3` (`139` 2P/3P-focused shards, `6,950` games, `290,252` decisions):** `Base-Gen3` (`base_gen3_from_gen2`) became the first `Base` (`1.68 MB`) model under `3.00` NLL on the expanded **148 high-Elo (`1600+`) BGA replay suite** (`N = 2,222` decisions): **`2.9856` NLL** (`-0.270` vs `Base-Gen2`).
- **`Gen4`–`Gen5` (`arch_variant=1` Horizon-Mixture `F7`):** Warm-starting the `F7` PMF head onto `Base` (`886,867` params, `1.77 MB`) and distilling multi-teacher shards (`168` shards / `349,344` decisions across 3 teachers) pushed `Base-Gen5-F7` to **`2.3594` Mean NLL** (`47.88%` Top-1, `78.17%` Top-3) on the 148 `1600+` replays. Counterfactual evaluation on its top-25 worst NLL outliers showed `-9.50% ± 4.76%` (~4σ superhuman vs 1600–1707 Elo humans), though self-play H2H against `Base 155M-CD` under the *same* `hybrid-max` teacher had plateaued (`+0.7 Elo` grand mean).
- **`Gen6` (`Teacher-Max` 4P+Combined-rebalanced shards, `72` shards, `1,080` deep games, `52,434` decisions):** Shifted the data distribution to fix 4P starvation (`2P 21.1% / 3P 26.8% / 4P 52.1%`, `Combined 77.1%`) using the stronger `regime-r4-teacher-max` teacher.

## 4. Late-Stage Distillation vs. RL Polish Findings

The final shipping decision for `v0.3.0` came down to a direct comparison between the distilled `Base-Gen6-F7-TMax` (`1.77 MB`), the distilled `Large-Gen5-F7-TMax` (`5.30 MB`), and the RL-polished + re-distilled `Large-Gen6-F7-from-PPO` (`5.30 MB`).

### 148 High-Elo (`1600+`) BGA Replays (`N = 2,222` decisions, raw 0-ply NN)

| Model | Size | Mean NLL | 2P NLL / Top-1 | 4P NLL | Value Brier / LogLoss | Final Mkt Top-1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base-Gen5-F7` (prior ship) | `1.77 MB` | `2.3594` | `2.2216` / `49.37%` | `3.6386` | `0.3489` / `0.9722` | `43.55%` |
| `Large-Gen5-F7-TMax` | `5.30 MB` | **`2.2410`** | **`2.1196`** / **`50.42%`** | **`3.1601`** | — | — |
| `Large-Gen6-F7-from-PPO` (`lr=6e-5`) | `5.30 MB` | `2.2957` | — | `3.3395` | **`0.3416`** / **`0.9569`** | — |
| **`Base-Gen6-F7-TMax` (`v0.3.0`)** | **`1.77 MB`** | `2.2987` | — | — | `0.3466` / `0.9692` | **`44.25%`** |

### Why `Large-Gen6-F7-from-PPO` Was Rejected Despite `+65.9 Elo` Raw-NN 2P
Training `Large-Gen5-F7` with 7.29M steps of 4P+Combined-rebalanced PPO (`4P=40%`, `Combined=75%`) and re-distilling `Teacher-Max` shards produced a dramatic raw-NN jump:
- **Raw-NN 2P Combined vs `Base-Gen5-F7`:** **`95/160` (`59.38%`, `+65.9 Elo`, 95% CI `[+11.3, +120.5]`, `>2σ`)** with the best value head ever measured (`Brier 0.3416 / LogLoss 0.9569`).
- **4P Combined raw-NN recovery:** Jumped **`+51.4 Elo`** from `Large-Gen5-F7-TMax`'s `-59.2 Elo` deficit up to `-7.8 Elo`.

**Under live search, however, it collapsed in multiplayer.** Paired against `Base-Gen5-F7` in Combined mode:

| Candidate vs `Base-Gen5-F7` (Combined, Live Search) | Search Preset | 2P Elo | 3P Elo | 4P Elo |
| :--- | :---: | :---: | :---: | :---: |
| **`Large-Gen6-F7-from-PPO` (`5.30 MB`)** | `hybrid-max` | `-13.0` (`77/160`) | `-26.8` (`36/120`) | **`-128.1`** (`11/80`, 95% CI `[-236.9, -19.4]`) |
| **`Large-Gen6-F7-from-PPO` (`5.30 MB`)** | `Teacher-Max` | `+34.9` (`66/120`) | — | `-50.0` (`16/80`) |
| **`Large-Gen5-F7-TMax` (`5.30 MB`)** | `hybrid-max` | `-30.5` (`73/160`) | `+6.5` (`41/120`) | `+22.4` (`22/80`) |
| **`Base-Gen6-F7-TMax` (`1.77 MB`, `v0.3.0`)** | `hybrid-max` | **`+34.9`** (`88/160`, `55.00%`) | — | **`+0.0`** (`20/80`) |
| **`Base-Gen6-F7-TMax` (`1.77 MB`, `v0.3.0`)** | `Teacher-Max` | **`+34.9`** (`66/120`, `55.00%`) | **`+43.9`** (`47/120`, `39.17%`) | `-36.7` (`17/80`) |

**Mechanism:** PPO sharpened the policy priors inside `Large-Gen6-F7-from-PPO`. While sharp priors are rewarded in 0-ply raw-NN play, they **over-pruned candidate generation inside 4P search** — causing statistically significant `-128.1 Elo` losses under `hybrid-max` while running `3×` slower than `Base` in WASM (`~14.7–19.1s` mean est. WASM vs `~3.6–5.9s`).

### Why `Base-Gen6-F7-TMax` + `regime-r4-hybrid-deep` Won the `v0.3.0` Slot
1. **Matched-search 2P dominance:** Pooled across both matched-search 2P Combined gates (`hybrid-max` `88/160` + `Teacher-Max` `66/120`), **`Base-Gen6-F7-TMax` defeated `Base-Gen5-F7` by `154/280` (`55.00%`, `+34.9 Elo`)**, with neutral 4P (`20/80`, `+0.0 Elo`) under `hybrid-max` and strong 3P lift (`47/120`, `39.17%`, `+43.9 Elo`) under `Teacher-Max`.
2. **Compact, fast, calibrated:** At **`1.77 MB`** (`3.092 MB` total unpacked extension bundle), it runs `2–3×` faster than `Large` under SIMD128 WASM and achieved the best `Base` replay calibration (`2.2987` Mean NLL, `Brier 0.3466 / LogLoss 0.9692`, Final Market `44.25%` Top-1, `Pass` `4.4670` NLL).
3. **Capturing the 3P PUCT lift via `regime-r4-hybrid-deep`:** Keeping `hybrid-max` in 2P/4P while deepening 3P PUCT to **`W=96, s=64` (`final_opp_worlds = 96`, `120s` cap)** produced a consistent **`+16.0 Elo`** lift in both 144-game 3P Combined cells (`51/144 = 35.42%` vs both `Base-Gen5-F7 hybrid-max` and matched-weights `Base-Gen6-F7-TMax hybrid-max`; 95% Wilson `[28.08%, 43.51%]`). Pooled with the `Teacher-Max` 3P cell (`47/120`), deep 3P PUCT scored **`98/264` (`37.12%`, `+28.3 Elo`)** at `~10.9s` mean / `~26.6s` p95 estimated single-threaded WASM — well suited to anytime `+2`-world streaming without degrading 2P or 4P.

## 5. Key Lessons & What Didn't Work

1. **Raw-NN strength ≠ search strength.** Over-sharpened PPO policies (`Large-Gen6-F7-from-PPO`: `+65.9 Elo` raw-NN 2P, `-128.1 Elo` 4P search) starve search branching and collapse multiplayer play. Always gate candidates under the **exact shipping search engine**, not 0-ply argmax.
2. **Small-N benchmarks lie.** Early 72-game gates reported `+74.2 Elo` gains for `Mid-PUCT v2` over `Fast-Only` that evaporated to **`+5.1 Elo`** at `1,280` games. High-N CRN paired-seed gates are mandatory before promoting search or model changes.
3. **Beware the identity-distillation trap.** Low `c_scale` (`15.0`) in early Reanalyze kept `kl_to_search` at `0.0055 nats`, producing students indistinguishable from their teacher. Advantage-standardized Completed-Q targets (`c_scale = 50.0`) were required to make distillation actually move the policy.
4. **Reanalyzing the same teacher saturates quickly.** Repeatedly distilling the same `hybrid-max` teacher into the same `880K` backbone plateaued near `~0 Elo` across consecutive generations. Meaningful gains required upgrading the **teacher budget** (`Teacher-Max`), **data mix** (4P + Combined rebalancing), and **search routing** (`regime-r4-hybrid-deep`).
5. **1-ply Expectimax hits maximizer's bias when widened.** On FlipToons, scaling 1-ply rollouts (`wide4x`) without stronger value/afterstate calibration or variance reduction *hurts* play (`-49.0 Elo` in 2P) by overfitting noisy leaf estimates on low-prior lines.
6. **Value-head pre-Flip decoupling is the single highest-leverage architectural win.** Predicting `V_after` before the stochastic Flip (`R² = 0.963`) eliminated the main variance bottleneck that trapped `FTN2` and unlocked fast, reliable hybrid search in a `1.77 MB` browser-side model.
