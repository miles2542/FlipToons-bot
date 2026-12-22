# FlipToons Bot Training Arc (`FTN2` → `FTN4 v0.3.0`)

Chronological technical record of model architectures, training pipelines, diagnostics, bug fixes, and scaling decisions for `miles2542/FlipToons-bot`.

---

## Master Progression Table & Script Map

| Milestone | Generation / Family | Training / Export Scripts | Params (`f16` size) | Key Signal / Delta |
| :--- | :--- | :--- | :--- | :--- |
| `FTN2 30M` | Pure PPO | `training/model.py`, `training/train_ppo.py` | `326,090` (`652,212 B`) | Pure NN vs `mc-ev` (240g): 2P `64.58% (+104.4)`, 3P `47.92% (+105.9)`, 4P `31.67% (+57.2)` |
| `FTN2 150M` | Pure PPO | `training/model.py`, `training/train_ppo.py` | `326,090` (`652,212 B`) | Baseline for `250M` H2H (`250M` led `+24.4` 2P / `+20.5` 4P) |
| `FTN2 200M` | Pure PPO | `training/model.py`, `training/train_ppo.py` | `326,090` (`652,212 B`) | Near-plateau (`250M` led `+3.5` 2P) |
| `FTN2 250M` | Pure PPO | `training/model.py`, `training/train_ppo.py` | `326,090` (`652,212 B`) | Pure NN (240g): 2P `78.33% (+223.3)`, 3P `48.75% (+111.7)`, 4P `36.25% (+92.8)`; `+FinalSolver`: `+227.6 / +132.0 / +129.4`; `Expectimax` (120g): `+214.8 / +155.3 / +95.9`; vs `30M`: `+43.7` 2P / `+53.9` 4P |
| `FTN3 30M` | Afterstate Value + Joint Attn | `training/model_v3.py`, `training/train_ppo_v3.py` | `694,090` (`~1.4 MB`) | `V_after` pre-Flip decoupling (`diag-b2`): `R² = +0.947` (`MAE 0.0312`) vs `FTN2` `+0.444` |
| `FTN3 150M` | Afterstate Value + Joint Attn | `training/model_v3.py`, `training/train_ppo_v3.py` | `694,090` (`~1.4 MB`) | `V_after` `R² = +0.957` (`MAE 0.0292`) |
| `FTN3 Gen1` | Reanalyze (`c_scale = 15.0`) | `training/reanalyze_v3.py` | `694,090` (`~1.4 MB`) | `V_after` `R² = +0.963` (`MAE 0.0279`); full-turn hero branching `+22.9 Elo` mean (`+20.9 / +25.5 / +22.4`) |
| `FTN3 Gen2` | Reanalyze (`c_scale = 15.0`) | `training/reanalyze_v3.py` | `694,090` (`~1.4 MB`) | `V_after` `R² = +0.962` (`MAE 0.0268`); `kl_to_search` stuck at `0.0055–0.0058 nats` |
| `FTN4 Base 81.9M` | 60-Card Multi-Mode FiLM | `training/model_v4.py`, `training/train_ppo_v4.py` | `879,856` (`1.68 MB`) | Early Base PPO checkpoint (pre-cooldown) |
| `FTN4 Base 122M` | 60-Card Multi-Mode FiLM | `training/model_v4.py`, `training/train_ppo_v4.py` | `879,856` (`1.68 MB`) | Mid Base PPO scaling checkpoint |
| `FTN4 Base 155M-CD` | 60-Card Multi-Mode FiLM (WSD CD) | `training/model_v4.py`, `training/train_ppo_v4.py` | `879,856` (`1.68 MB`) | Base PPO post-cooldown anchor for iterative reanalyze |
| `FTN4 Base Gen1–Gen5-F7` | Iterative Reanalyze + Horizon-Mixture (`arch=1`) | `training/generate_reanalyze_shards_v4.py`, `training/reanalyze_v4.py` | `886,867` (`1.77 MB`) | Progressive distillation to `F7` PMF head; `Gen5-F7` baseline for late-stage gates |
| `FTN4 Base Gen6-F7-TMax` (`v0.3.0`) | Iterative Reanalyze (`Teacher-Max` 4P+Combined) | `training/reanalyze_v4.py`, `training/export_weights_v4.py` | `886,867` (`1.77 MB`) | Shipped `v0.3.0`; `2.2987` NLL, `Brier 0.3466 / LogLoss 0.9692`, 2P `+34.9 Elo`, 3P `TMax` `+43.9 Elo`, 3P `hybrid-deep` `+16.0` matched / `+28.3` pooled |
| `FTN4 Large 68.5M` | 60-Card Large FiLM | `training/model_v4.py`, `training/train_ppo_v4.py` | `~2.64M` (`5.04–5.30 MB`) | Early Large PPO checkpoint |
| `FTN4 Large 132M-CD` | 60-Card Large FiLM (WSD CD) | `training/model_v4.py`, `training/train_ppo_v4.py` | `~2.64M` (`5.04–5.30 MB`) | Large PPO post-cooldown anchor |
| `FTN4 Large Gen1–Gen6-F7-from-PPO` | Iterative Reanalyze from PPO | `training/reanalyze_v4.py`, `training/export_weights_v4.py` | `~2.64M` (`5.04–5.30 MB`) | Record `Brier 0.3416 / LogLoss 0.9569`, raw-NN 2P `+65.9 Elo`, but rejected after `-128.1 Elo` 4P live-search collapse |

---

## 1. First-Generation Pure PPO (`FTN2`)

### Architecture (`training/model.py`)
- **Input / Output Space**: `CARD_BINS=30`, `MARKET_SLOTS=5`, `NUM_ACTIONS=85`, `F_SEAT=161`, `F_GLOBAL=274`, `MAX_PLAYERS=8`, `NUM_RL_SUBPHASES=10`.
- **Backbone**: `D_SEAT=64`, `ATTN_HEADS=2`, `HEAD_DIM=32`, `D_TRUNK=192`, `D_V=64`, `TRUNK_IN=466`.
- **Footprint & Parity**: `326,090` inference parameters (`652,212 B` in `f16`). PyTorch-vs-Rust max logit error: `4.92e-7`.

### PPO, GAE & Self-Play Hyperparameters (`training/train_ppo.py`)
- **Rollout & Mix**: `num_envs=128`, `num_steps=64`, `m_flips=64`, `player_mix=(0.50, 0.25, 0.20, 0.05)`.
- **Optimization**: `lr=3e-4` cosine decay (`min_lr_frac=0.05`), `update_epochs=4`, `minibatch_size=512`, `clip_coef=0.2`, `ent_coef=0.015`, `vf_coef=0.5`, `max_grad_norm=0.5`.
- **Advantage Estimation**: `gamma=1.0`, `lambda_gae=0.93`, `lambda_v=1.0`.
- **Auxiliary Losses**: `aux_fame_coef=0.1`, `aux_ge30_coef=0.1`, `aux_rem_coef=0.05`.
- **PFSP Self-Play**: `mirror_prob=0.85`, `pfsp_max_size=16` (`24` in the `250M` run), `pfsp_power=2.0`, `pfsp_active_k=2`.

### Scaling Curve vs `mc-ev`
- **`30M` Pure NN** (`240` games): 2P `64.58%` (`+104.4 Elo`), 3P `47.92%` (`+105.9 Elo`), 4P `31.67%` (`+57.2 Elo`).
- **`250M` Pure NN** (`240` games): 2P `78.33%` (`+223.3 Elo`), 3P `48.75%` (`+111.7 Elo`), 4P `36.25%` (`+92.8 Elo`).
- **`250M` `+FinalSolver`**: 2P `78.75%` (`+227.6 Elo`), 3P `51.67%` (`+132.0 Elo`), 4P `41.25%` (`+129.4 Elo`).
- **`250M` `Expectimax`** (`120` games): 2P `77.50%` (`+214.8 Elo`), 3P `55.00%` (`+155.3 Elo`), 4P `36.67%` (`+95.9 Elo`).
- **Direct H2H (`250M`)**: `+43.7 Elo` (2P) / `+53.9 Elo` (4P) vs `30M`; `+24.4 Elo` (2P) / `+20.5 Elo` (4P) vs `150M`; `+3.5 Elo` (2P) vs `200M`.

### Four-Part Root-Cause Diagnostic of the `250M` Plateau
Diagnosed across `1,800` evaluation games and training logs:
1. **Policy Entropy Collapse & Update Starvation**: Policy entropy fell to `0.116–0.123 nats`, placing `>99%` probability mass on a single action on `70–72%` of decisions. `approx_kl` dropped `22×` (`0.01226 -> 0.00055`), with `clipfrac=0.63%`.
2. **Early-Round Value Variance Gap**: Round 1–3 value `R²` stalled at `0.074–0.187` versus Final Market `R² = 0.915–0.941`, leaving `v_ce = 0.876–0.882` and `aux_loss = 0.134–0.136`.
3. **Narrow Opponent Diversity Window**: The active PFSP window spanned only `38.7M` steps (`211M–249M`), reducing strategic coverage late in training.
4. **Search Maximizer's Bias**: 1-ply Expectimax (`wide4x`) regressed `-49.0 Elo` in 2P because high-variance value estimates were exploited by `max` backups.

---

## 2. Afterstate Value & Early Reanalyze (`FTN3`)

### Architecture (`training/model_v3.py`)
- **Features**: `MARKET_SLOT_FEATURES=37`, `GLOBAL_SCALARS=89`, `AUX_MARGIN_BINS=21`.
- **Joint Seat-Market Attention Backbone**: `D_TOK=64`, `ATTN_HEADS=4`, `HEAD_DIM=16`, `FFN_DIM=128`, `ATTN_LAYERS=2`, `D_TRUNK=256`, `RES_BLOCKS=3`, `D_V=64`, `TRUNK_IN=409`.
- **Footprint**: `694,090` inference parameters (`~1.4 MB` `f16`).

### Training & Reanalyze Hyperparameters (`training/train_ppo_v3.py`, `training/reanalyze_v3.py`)
- **PPO**: `num_envs=256`, `num_steps=64`, `m_flips=32`, `lr=1.5e-4`, WSD schedule (`warmup=0.03`, `decay=0.15`, `min_lr_frac=0.05`), `minibatch_size=1024`.
- **Regularization & Variance Reduction**: `ent_coef=0.005`, `ent_floor_coef=0.10` (`0.12` Rounds 1–4, `0.06` Round 5+), `beta_kl=0.02`, `lambda_round=0.85`, `td_mix=0.5`, `ema_target_decay=0.999`, `ema_policy_decay=0.995`, `exploring_start_prob=0.15`.
- **3-Tier Opponent Pool (`48` slots)**: `50%` mirror / `30%` recent `16` / `20%` anchor `32`, `pfsp_active_k=4`.
- **Reanalyze (`reanalyze_v3.py`)**: `c_scale=15.0`, `max_buffer_transitions=300_000`, `max_afterstate_transitions=100_000`, `lr=1e-4`, `beta_prev_kl=0.01`.

### `V_after` Pre-Flip Decoupling (`diag-b2`) & Full-Turn Branching
Decoupling the post-market / pre-Flip afterstate value target removed Flip RNG noise from backup targets:

| Model | `V_after` `R²` | `MAE` |
| :--- | :---: | :---: |
| `FTN2` | `+0.444` | — |
| `FTN3 30M` | `+0.947` | `0.0312` |
| `FTN3 150M` | `+0.957` | `0.0292` |
| `FTN3 Gen1` | `+0.963` | `0.0279` |
| `FTN3 Gen2` | `+0.962` | `0.0268` |

- **Full-Turn Hero Branching**: Switching from partial-action to full-turn hero branching lifted `v3-Gen1` by `+22.9 Elo` mean (`+20.9` 2P / `+25.5` 3P / `+22.4` 4P).

### `5,120`-Game Search Saturation Audit & 4 Concrete Bug Fixes
Four bugs were isolated and fixed during the `5,120`-game saturation audit:
1. **Turn-plan cache skipping `46%` of 2P decisions** (stale plans reused instead of re-evaluating).
2. **Un-control-variated R+2 widening** (excess Flip noise in deeper backups).
3. **Discarded Fast-Pass `V_after` anchors** (wasted accurate pre-Flip value estimates).
4. **Unfiltered `snapshot()`** (state cloning carried irrelevant or unmasked information).

Post-fix High-N Gate (`1,280` games per configuration, 2P / 3P / 4P Elo):
- **`Fast-Only`**: `+4.6 / +6.5 / -2.9` (`+2.7` mean).
- **`Mid-PUCT v3`**: `-10.4 / +33.7 / +5.7` (`+9.7` mean).
- **`Mid v2`**: `+10.4 / +27.5 / +11.4` (`+16.4` mean).
- **`Mid-PUCT v3` vs `Fast-Only`**: `+2.3 / +21.3 / +11.4` (`+11.7` mean).

### Bayes-Ceiling Audit (`diag-b5`) & `c_scale = 15.0` Identity-Distillation Trap
- **`diag-b5` Value Ceiling**: Round 1–3 value predictions reached `87.8%–92.7%` of the estimated Bayes ceiling (`RMSE 0.033–0.040`).
- **Identity-Distillation Trap**: With `c_scale = 15.0`, completed-Q softmax targets stayed nearly identical to the prior policy (`kl_to_search` stuck at `0.0055–0.0058 nats`), capping distillation gains and motivating the later `c_scale = 50.0` advantage-standardized breakthrough in `FTN4`.

---

## 3. Full 60-Card Expansion & `FTN4` Multi-Mode Scaling

### 60/60 Catalog Parity & Rule Fix
- **Catalog Expansion**: Full 60-card simulator coverage verified at **`4,287/4,298` (`99.74%`)** across `68` replays (`100.00%` Pure S2, `99.67%` Combined, `98.94%` Pure S1).
- **Rule Fix**: Corrected `VULTURE=6` effect value for exact parity with live replays.

### `FTN4` Architecture (`training/model_v4.py`, `export_weights_v4.py`)
- **Action & Input Space:** `CARD_BINS_V4 = 60` (`EMPTY = 60`), `MARKET_SLOTS_V4 = 7`, `NUM_ACTIONS_V4 = 147`, `F_SEAT_SCALARS_V4 = 32`, `F_MKT_SCALARS_V4 = 16`, `F_GLOBAL_SCALARS_V4 = 48`, `F_DISMISS_V4 = 4`.
- **Closed-Form `DeckSummary` Features:** Deterministic $O(D)$ analytical flip-EV and deck-distribution features achieving **`R² = 0.9948`** against empirical Monte Carlo Flip values at `+1.8 µs` native (`~11 ms` per 2,200 WASM evals).
- **Shared Card Embeddings (fused at export):** `card_id_emb + prop_proj(static_card_props[60, 14])` fused into a single `card_embed[60, d_card]` table in `export_weights_v4.py`.
- **FiLM Mode Conditioning:** `MODE_DIM_V4 = 8` (`MODE_SCALAR_INDICES_V4 = (1, 2, 3, 4, 6, 8, 9, 10)`) -> `FILM_HID_V4 = 16` -> `2 * d_trunk` affine modulation across player counts, card pools (S1 / S2 / Combined), random starters, and Pig toggle.
- **Dynamic Capacity Presets (64-byte `FTN4` header `<4s15I`):**

| Preset | `d_card` | `d_tok` | Attn Layers / Heads / FFN | `d_trunk` / ResBlocks | `d_v` | Params (`arch=0` / `arch=1`) | `f16` Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base`** | `48` | `64` | `2` / `4` / `128` | `256` / `4` | `64` | **`879,856`** / **`886,867`** | `1.68 MB` / `1.77 MB` |
| **`large`** | `64` | `96` | `3` / `6` / `256` | `384` / `6` | `96` | `~2.64M` | `5.04 MB` / `5.30 MB` |

- **Aux Heads (stripped on export):** 25-bin HL-Gauss `aux_next_flip` (`[0..50]`), `aux_final_fame` (`[0..60]`), and `aux_margin` (`[-25..+25]`, `sigma=2.0`).
- **Horizon-Mixture PMF Head (`arch_variant=1`, `F7`):** Predicts `K=3` horizon modes × `32` score bins (`[0..62]`, bin width `2.0`) per seat, with exact differentiable tie-splitting win probabilities via **4-point Gauss-Legendre quadrature** (`compute_exact_tie_splitting_win_probs`, exact for degree `<= 7`, i.e., `<= 8` seats).

### `FTN4` Self-Play PPO & WSD Cooldown (`training/train_ppo_v4.py`)
- **Afterstate-GAE (`+38.2 Elo` PASS):** Decoupled Flip-step advantage smoothing (`lambda_flip` annealed `0.85 -> 0.45` over `30M` steps, `lambda_gae=0.93`, `lambda_round=0.85`, `td_mix=0.5`).
- **Multi-Mode Curriculum:** `(Combined, S2, S1)` = `(0.40, 0.35, 0.25)` for `0–20M` steps -> `(0.50, 0.30, 0.20)` for `20M+` steps; `player_mix = (0.45, 0.30, 0.25)` (2P/3P/4P). `m_flips_indep=128`, `m_flips_coupled=64`.
- **4-Tier PFSP Pool:** `57%` mirror / `20%` recent (`16`) / `13%` log-spaced anchors (`24`) / `10%` external anchor (`pfsp_active_k=4`, `pfsp_power=2.0`).
- **WSD Schedule & Cooldowns (`lr: 1.5e-4 -> 7.5e-6`, `cooldown_steps=35M`, `min_lr_frac=0.05`):**
  - **`Base 81.9M`** (`2,068` SPS, `entropy=0.294`, `ext_mcev_wr=0.729`): Beat `FTN3 Gen2` Pure S2 by **`+30.2 Elo` mean** (`+52.5 / +25.5 / +12.6`); 68-replay `1600+` Top-1 `49.53%`, NLL `3.3607`.
  - **`Large 68.5M`** (`1,729` SPS, `entropy=0.399`, `ext_mcev_wr=0.741`): Beat `Base 81.9M` in Combined (`+3.9 / +8.6 / +7.6`); 68-replay `1600+` NLL `2.6398` (`-0.88` better than `Base 81.9M`).
  - **`Base 155M-CD`** (`81.95M -> 155.03M`, `9.65h`, `2,103.8` SPS, `entropy=0.2283`): **`ext_mcev_wr 79.27%`** (peak `80.08%`). CRN H2H (`300g`/cell): **`+22.0 Elo` S2** vs `Base 81.9M`, **`+24.1` S2** vs `Large-Gen1`, **`+16.9` Combined** vs pre-CD `Base 122M` (cooldown lift), `-4.7` Combined vs `Base 81.9M` (`880K` saturating in Combined). `1600+` Top-1 `48.94%` (`Dismiss 60.66%`), NLL `3.9192`.
  - **`Large 132M-CD`** (`68.52M -> 132.02M`, `9.95h`, `1,772.9` SPS, `entropy=0.2456`): `ext_mcev_wr 78.46%`. **68-replay `1600+` Top-1 record `51.06%`** (`3P 52.43%`, `R1-R3 58.16%`, `Hire 51.97%`; pre-CD `108.5M` hit `Brier 0.3055`). CRN H2H (`300g`/cell): **`+26.4` S2** vs `Large 68.5M`, **`+24.9` Combined** vs `Large-Gen1` (`+13.9 / +42.7* / +18.1`), **`+16.4` S2** vs `v3-Gen2`, `+1.5` grand mean vs `Base 155M-CD` with `23M` fewer steps.

### `2,040`-Game Search Architecture Gate: Player-Count Regimes
Evaluating search trees on `Base 81.9M` (`2,040` CRN games, 0 GPU hours) proved **no single search architecture wins across all player counts**:

| Player Count | Winning Search Architecture | Gate Result vs Raw NN (S2) | Runner-Up / Failure | Mechanism |
| :---: | :--- | :--- | :--- | :--- |
| **2P** | **Flat `TwoRound` (`W=96`)** | **`+49.6 Elo`** (`57.08%`, CI `[+5.3, +93.8]` stat-sig, `4.42s` mean / `9.49s` p95 WASM) | Comb `2r-w96`: `+8.7 Elo` | Zero-sum duel: wide world coverage beats shallow tree depth |
| **3P** | **Deep `PUCT` (`W=48–64, s=48`)** | **`+62.0 Elo`** (`41.67%`, CI `[+10.7, +113.3]` stat-sig, `6.38s` mean / `16.27s` p95 WASM) | `puct32x16`: `+4.3`; `2r-w64`: `+31.7`; `2r-w96`: `+12.9` | 3-player dynamics reward multi-ply tree lookahead |
| **4P** | **Flat `TwoRound` (`W=96`) / `1-round W=64`** | **`+43.7 Elo`** (`2r-w96`, CI `[-14.8, +102.1]`) | **`puct64x48`: `-5.8 Elo`** (and `puct32x16`: `-17.8`) | 3 opponents amplify tree branching noise; PUCT fails at `3×` sims |

A dedicated **4P Search Tuning Gate** (`640g`, `0h` GPU) later sharpened the 4P finding: **`regime-r4-w64` (1-round flat rollout `W=64`)** hit **`+83.3 Elo`** (`35.00%`, CI `[+4.2, +162.4]` stat-sig) vs raw NN in 4P S2 and beat `TwoRound W=96` by **`+43.7 Elo` at `1.86×` fewer NN evals** (`2,477` vs `4,461`), tying Combined (`+0.0` at `1.87×` fewer evals).

Locked presets in `search_v3.rs`:
- **`regime-r4-hybrid`:** `2P/4P: TwoRound W=64`, `3P: PUCT W=48 s=48`, `R1-R3 W=24`, `Final opp W=48`.
- **`regime-r4-hybrid-max`:** `2P/4P: TwoRound W=96`, `3P: PUCT W=64 s=48`, `R1-R3 W=32`, `Final opp W=64`, `15s` cap. On `Base 155M-CD` vs raw NN (`1,920g`): **S2 mean `+22.2 Elo`** (`+45.4 / +21.3 / +0.0`, p95 `5.55–11.91s` WASM), **Combined mean `+35.4 Elo`** (`+49.0* / +45.9 / +11.4`, p95 `6.87–13.65s` WASM). Against `Base 155M-CD (hybrid-max)`, `Large 132M-CD (hybrid)` tied (`+5.0` grand mean S2) while running **`2.0–2.1×` slower** (`11.26–24.03s` p95).
- **`regime-r4-teacher-max`:** Offline distillation teacher (`R3+`, `2P/3P PUCT W=96 s=64`, `4P PUCT W=64 s=32`, `R1 W=48`, `Final W=96`, `120s` cap). On `Base-Gen5-F7` in 2P Combined, beat raw NN and `hybrid-max` by **`+34.9 Elo`** (`4×` `hybrid-max`'s `+8.7 Elo` lift over raw NN).

---

## 4. Iterative Reanalyze Distillation (`Gen1` -> `Gen6`) & Horizon-Mixture (`F7`)

### Un-Sticking Distillation: `c_scale = 50.0` Advantage-Standardized Completed-Q
Decoupling CPU shard generation (`training/generate_reanalyze_shards_v4.py`) from GPU distillation (`training/reanalyze_v4.py`) and raising **`c_scale` from `15.0` to `50.0`** broke `FTN3`'s identity-distillation trap: **`val_kl_to_search` jumped from `0.0055–0.0058 nats` into `0.097–0.187 nats`**. Default distillation settings: `alpha_z=0.35`, `alpha_after_z=0.35`, `beta_kl=0.02`, `vf_dec_coef=0.5`, `vf_after_coef=0.5`, `lr=1e-4`, `batch_size=512`, `val_frac=0.05`.

### Generation-by-Generation Progression

| Gen | Shard Pool & Mix | Teacher Preset(s) | Key Outcomes & Diagnostics |
| :--- | :--- | :--- | :--- |
| **`Gen1`** | `1,200g`, `51,680` dec (CPU distill) | Pre-gate `regime-r4-w48` | `Large-Gen1`: 68-replay `1600+` NLL `2.4983`, Top-1 `50.81%`, Top-3 `81.05%`, `+13.1` S2 vs `68.5M`. `Base-Gen1`: flat (`+2.0` S2, `+1.0` Comb) due to weak teacher + tight KL. |
| **`Gen2`** | `89` shards, `4,450g`, `199,290` dec (`57.25 MB`, `S1 15.4% / S2 43.9% / Comb 40.8%`; `2P 26.6% / 3P 35.9% / 4P 37.5%`; `c_scale=50.0`, mean `pi` entropy `0.2117`) | `regime-r4-hybrid` (`3,050g` Base + `1,400g` Large) | **`Base-Gen2`**: `val_loss 1.2262->1.2081`, `val_kl_to_search 0.1488`, 68-replay `1600+` NLL **`3.1203`** (`-0.80` vs `155M-CD`); beat `Large-Gen2` **`+9.4 Elo`** grand mean; 4P S2 shifted `-29.0 Elo`. **`Large-Gen2-ep3`**: first `<3.00` NLL on 68 replays (`2.9902`, `val_kl_to_search 0.1836`). |
| **`Gen2-PPO`** | Short KL-anchored PPO polish (`26.82M` Base / `22.27M` Large) | Self-play + KL anchor | **`Base-Gen2-PPO`** (`5.0h`, `1,489.8` SPS): fixed 4P S2 covariate shift (`-29.0 -> +12.1`, **`+41.1 Elo` swing**), Comb `+18.3` vs `Base-Gen2`, NLL drifted `3.1203 -> 3.7734`. **`Large-Gen2-PPO`**: lost **`-14.8 Elo`** grand mean to `Base-Gen2-PPO` (`2P S1 -70.4*`, `2P S2 -39.5*`). |
| **`Gen3`** | `139` shards, `6,950g`, `290,252` dec (`83.5 MB`, `2P/3P`-focused, `0` non-finite) | `regime-r4-hybrid` | **`Base-Gen3` (`from_gen2`)**: `val_loss 1.1890->1.1783`, `val_kl_to_search 0.0972`, `val_pi_kl 0.0193`. First `Base` `<3.00` NLL on expanded **148 `1600+` replays (`N=2,222`)**: **`2.9856`** (`-0.270` vs `Base-Gen2`; `1650+` `2.8402`). `from_155m`: `3.0029`. |
| **`Gen4–Gen5` (`F7`)** | `168` shards, `349,344` dec (`115.67 MB`, `116` fresh Comb-heavy + `52` `Large-Gen3`) | 3-teacher mix (`hybrid-max` + `Large-Gen3`) | Warm-started **`arch_variant=1` Horizon-Mixture `F7`** (`129/138` tensors, `886,867` params, `1.77 MB`). **`Base-Gen5-F7`**: 148 `1600+` NLL **`2.3594`**, Top-1 `47.88%`, Top-3 `78.17%`, `Brier 0.3489 / LogLoss 0.9722`. Top-25 worst-NLL outlier CF (`K=32`): `17` bot wins / `3` blind spots / `5` ties (**`-9.50% ± 4.76%`**, ~4σ). **Same-teacher saturation:** H2H vs `Base 155M-CD` under same `hybrid-max` teacher plateaued near **`+0.7 Elo` grand mean**. |
| **`Gen6` (`TMax`)** | `72` shards, `1,080` deep games, `52,434` dec (`2P 21.1% / 3P 26.8% / 4P 52.1%`, **`Combined 77.1%`**) | **`regime-r4-teacher-max`** | Fixed 4P starvation and broke same-teacher saturation with a stronger deep teacher. Produced `Base-Gen6-F7-TMax` (`v0.3.0`), `Large-Gen5-F7-TMax`, and `Large-Gen6-F7-from-PPO`. |

*Note on Gen2 live search (`Base-Gen2` vs `Base 155M-CD` under `hybrid-max`):* Salvaged `11/18` cells (`1,000g`) showed `Base-Gen2` tied in 2P (`2P Comb 115/220 = +15.8`, `2P S2 105/220 = -15.8` pooled) but lagging in 4P (`4P Comb -50.0`, `4P S2 -78.5`), motivating the 4P-rebalanced `Gen6` shard distribution.

---

## 5. Late-Stage Shipping Decision (`v0.3.0`) & `regime-r4-hybrid-deep`

### 148 High-Elo (`1600+`) BGA Replays (`N = 2,222` decisions, raw 0-ply NN)

| Model | Size (`f16`) | Mean NLL | 2P NLL / Top-1 | 4P NLL | Value Brier / LogLoss | Final Mkt Top-1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base-Gen5-F7` (prior ship) | `1.77 MB` | `2.3594` | `2.2216` / `49.37%` | `3.6386` | `0.3489` / `0.9722` | `43.55%` |
| `Large-Gen5-F7-TMax` | `5.30 MB` | **`2.2410`** | **`2.1196`** / **`50.42%`** | **`3.1601`** | — | — |
| `Large-Gen6-F7-from-PPO` (`lr=6e-5`) | `5.30 MB` | `2.2957` | — | `3.3395` | **`0.3416`** / **`0.9569`** | — |
| **`Base-Gen6-F7-TMax` (`v0.3.0`)** | **`1.77 MB`** | `2.2987` | — | — | `0.3466` / `0.9692` | **`44.25%`** |

### Why `Large-Gen6-F7-from-PPO` Was Rejected Despite `+65.9 Elo` Raw-NN 2P
Training `Large-Gen5-F7` with `7.29M` steps of 4P+Combined-rebalanced PPO (`4P=40%`, `Combined=75%`) and re-distilling `Teacher-Max` shards created a dramatic split between **0-ply raw NN** and **live search**:
- **Raw-NN 2P Combined vs `Base-Gen5-F7`:** **`95/160` (`59.38%`, `+65.9 Elo`, 95% CI `[+11.3, +120.5]`, `>2σ`)** with record value calibration (`Brier 0.3416 / LogLoss 0.9569`).
- **Raw-NN 4P Combined recovery:** Jumped **`+51.4 Elo`** from `Large-Gen5-F7-TMax`'s `-59.2 Elo` deficit up to `-7.8 Elo`.
- **Failure under live search (Combined vs `Base-Gen5-F7`):**

| Candidate vs `Base-Gen5-F7` (Combined, Live Search) | Search Preset | 2P Elo | 3P Elo | 4P Elo |
| :--- | :---: | :---: | :---: | :---: |
| **`Large-Gen6-F7-from-PPO`** (`5.30 MB`) | `hybrid-max` | `-13.0` (`77/160`) | `-26.8` (`36/120`) | **`-128.1`** (`11/80`, CI `[-236.9, -19.4]`) |
| **`Large-Gen6-F7-from-PPO`** (`5.30 MB`) | `Teacher-Max` | `+34.9` (`66/120`) | — | `-50.0` (`16/80`) |
| **`Large-Gen5-F7-TMax`** (`5.30 MB`) | `hybrid-max` | `-30.5` (`73/160`) | `+6.5` (`41/120`) | `+22.4` (`22/80`) |
| **`Base-Gen6-F7-TMax`** (`1.77 MB`, `v0.3.0`) | `hybrid-max` | **`+34.9`** (`88/160`, `55.00%`) | — | **`+0.0`** (`20/80`) |
| **`Base-Gen6-F7-TMax`** (`1.77 MB`, `v0.3.0`) | `Teacher-Max` | **`+34.9`** (`66/120`, `55.00%`) | **`+43.9`** (`47/120`, `39.17%`) | `-36.7` (`17/80`) |

**Root cause:** PPO over-sharpened the policy priors in `Large-Gen6-F7-from-PPO`. While sharp priors reward 0-ply argmax play, they **over-prune candidate generation inside 4P search**, causing a statistically significant **`-128.1 Elo`** collapse under `hybrid-max` while running **`~3×` slower** in WASM (`~14.7–19.1s` mean est. vs `Base`'s `~3.6–5.9s`).

### Why `Base-Gen6-F7-TMax` + `regime-r4-hybrid-deep` Won `v0.3.0`
1. **Matched-search 2P dominance:** Pooled across both matched-search 2P Combined gates (`hybrid-max` `88/160` + `Teacher-Max` `66/120`), **`Base-Gen6-F7-TMax` beat `Base-Gen5-F7` by `154/280` (`55.00%`, `+34.9 Elo`)**, with neutral 4P (`20/80`, `+0.0 Elo`) under `hybrid-max` and strong 3P lift (`47/120`, `39.17%`, `+43.9 Elo`) under `Teacher-Max`.
2. **Compact, fast, calibrated:** `1.77 MB` `f16` weights (`3.092 MB` unpacked extension bundle, `1.99 MB` zip, `0.51 ms` instant / `95.82 ms` search Node E2E, `81/81` legal, `124/124` Rust tests, `0` Fair Play violations). Replay calibration: `2.2987` Mean NLL, `Brier 0.3466 / LogLoss 0.9692`, Final Market `44.25%` Top-1 (`2.2929` NLL), `Pass` `4.4670` NLL.
3. **`regime-r4-hybrid-deep` 3P Gate (`288g`, `36.7m` native):** Keeping `hybrid-max` in 2P/4P while deepening 3P PUCT to **`W=96, s=64`, `final_opp_worlds=96`, `120s` cap**:
   - `Base-Gen6-F7-TMax (hybrid-deep)` vs `Base-Gen5-F7 (hybrid-max)` (3P Comb, `144g`): **`51/144` (`35.42%`, `+16.0 Elo`)**, 95% Wilson `[28.08%, 43.51%]`, 95% Elo CI `[-43.0, +75.1]`.
   - `Base-Gen6-F7-TMax (hybrid-deep)` vs `Base-Gen6-F7-TMax (hybrid-max)` (matched-weights 3P Comb, `144g`): **`51/144` (`35.42%`, `+16.0 Elo`)**, 95% Wilson `[28.08%, 43.51%]`, 95% Elo CI `[-43.0, +75.1]`.
   - **Pooled with `Teacher-Max` 3P (`47/120`):** **`98/264` (`37.12%`, `+28.3 Elo`)**.
   - **Latency:** Hero `~10.8–11.0s` mean / `~26.5–26.8s` p95 `est_wasm_ms_2.75x` (vs `~6.9–7.0s` / `~16.5–17.4s` for `hybrid-max`, `+56%` cost), safe under anytime `+2`-world streaming.

---

## 6. Distilled Engineering & Research Lessons

1. **Raw-NN Elo ≠ Search Elo.** PPO polish sharpens priors: `Large-Gen6-F7-from-PPO` gained `+65.9 Elo` raw-NN 2P and record `Brier 0.3416`, yet collapsed `-128.1 Elo` inside 4P search due to candidate over-pruning. Always promote under the **exact shipping search engine**.
2. **Pre-Flip `V_after` decoupling is the highest-leverage architecture win.** Moving value prediction ahead of the stochastic Flip jumped `R²` from `0.444` (`FTN2` fallback) to `0.947 -> 0.963`, enabling reliable search in a `1.77 MB` model.
3. **Small-N gates create costly mirages.** A `72g` benchmark reported `+74.2 Elo` for `Mid-PUCT v2` over `Fast-Only`, which vanished to `+5.1 Elo` at `1,280g`. Use high-N CRN paired-seed gates for every promotion.
4. **Prevent the identity-distillation trap.** Low `c_scale` (`15.0`) kept `kl_to_search` at `0.0055 nats`, producing no-op students. Advantage-standardized Completed-Q at `c_scale=50.0` lifted `val_kl_to_search` to `0.097–0.187 nats`.
5. **Same-teacher Reanalyze saturates quickly.** Repeatedly distilling the same `hybrid-max` teacher into `880K` params plateaued at `+0.7 Elo`. Further gains required a **stronger teacher (`Teacher-Max`)**, **4P+Combined shard rebalancing**, and **player-count-specific search routing (`regime-r4-hybrid-deep`)**.
6. **1-ply Expectimax hits maximizer's bias when widened.** Scaling 1-ply rollouts `4×` (`wide4x`) lost `-49.0 Elo` in 2P by overfitting noisy leaves on low-prior lines.
7. **Match search topology to player count.** In FlipToons, wide flat rollouts dominate **2P** (`TwoRound W=96`, `+49.6 Elo*`) and **4P** (`1-round W=64`, `+83.3 Elo*`, `1.86×` cheaper than `TwoRound W=96`), while multi-ply **PUCT** dominates **3P** (`W=64–96, s=48–64`, `+62.0 Elo*`).
8. **Offline distillation induces covariate shift that short KL-anchored PPO fixes — at an NLL cost.** `Base-Gen2-PPO` recovered `+41.1 Elo` in 4P S2 (`-29.0 -> +12.1`) from `Base-Gen2`'s offline shift, but drifted replay NLL back from `3.1203 -> 3.7734`.
9. **Audit telemetry end-to-end.** Caching bugs (`~46%` skipped 2P searches), discarded Fast-Pass `V_after` anchors, inverted control variates (`97.4%` thrown away), and unfiltered `snapshot()` tiers can hide silently beneath plausible aggregate Elo numbers.
