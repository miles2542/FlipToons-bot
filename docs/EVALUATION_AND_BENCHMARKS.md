# Evaluation & Benchmarks

Complete evaluation methodology, model strength progression, search architecture gates, high-Elo human replay audits, value-head diagnostics, and `v0.3.0` (`75dc72d`) extension verification for `miles2542/FlipToons-bot`.

## 1. Evaluation Methodology & Statistical Rigor

### 1.1 Arena Design & Metrics
- **Common Random Numbers (CRN) Arena:** Every head-to-head (H2H) and baseline benchmark evaluates paired random seeds across all seat permutations (`2`/`3`/`4` seats) with identical market deals, starting decks, and flip RNG streams.
- **Multiplayer Elo Conversion:** Win rates are converted to Elo relative to uniform par (`50.0%` 2P, `33.3%` 3P, `25.0%` 4P) using exact logistic scaling (`ΔElo = -400 * log10((1/w) - 1)` for 2P; generalized multiplayer par-relative offset for 3P/4P).
- **Confidence Intervals:** All reported win-rate and Elo intervals use **Wilson 95% CIs**. Statistical significance requires the 95% CI to exclude `0.0 Elo`.
- **Why Small-N Gates Fail (Variance Example):** On a 72-game pilot, `Mid-PUCT v2` vs `Fast-Only` measured `+74.2 Elo`. Expanding to `1,280` paired CRN games collapsed the gap to **`+5.1 Elo`** (`2P -13.9 [-41.7, +13.9]`, `3P +23.4 [-13.8, +60.6]`, `4P +5.7 [-37.7, +49.2]`). All shipping gates therefore require large paired samples (`≥ 160` 2P / `≥ 120` 3P / `≥ 80` 4P per cell).

### 1.2 Baselines & Engine Verification
- **`mc-ev` Baseline:** Non-neural Monte Carlo expected-value agent evaluating `128` candidate action sequences × `64` flip rollouts per midgame turn, plus a `500`-rollout Final-Flip solver on the Final Market Turn.
- **Core Simulator Throughput & Parity:** Pure-Rust, zero-dependency, `wasm32`-clean engine (`~3.43M Flips/sec`). Verified against Board Game Arena (BGA) fixture tables `960577811` and `960578538`: `32/32 fameChecked`, `74/74 iconFame`, `51/51 marketSort`, `68/68 legalActions`, `5/5 undo`.
- **Weight Export Parity:** PyTorch-to-Rust `f16` binary export max numerical error: `4.92e-7` (`FTN2 250M`), `4.47e-8` (`FTN4 Large`).

### 1.3 Replay Capture, Counterfactual Grading & Latency Calibration
- **BGA Replay Pipeline:** Parses raw BGA table packets, reconstructs deterministic legal-action sets at every decision point, verifies exact legality parity against BGA server logs, and scores model policy/value calibration (NLL, Top-1/Top-3, Brier, LogLoss).
- **Counterfactual Rollout Grading (`K = 32`):** Whenever a bot disagrees with a high-Elo human move, both actions are branched from the exact state and evaluated over `K = 32` paired CRN playouts (`delta_wr = human_cf_wr - bot_cf_wr`; negative values favor the bot).
- **Native-to-WASM Calibration:** Estimated browser runtime uses `est_wasm_ms_2.75x = native_ms × 2.75` (single-threaded `wasm32` + SIMD128 relative to native Rust).
- **Turn-Plan Caching:** Non-revealing multi-step turn plans are cached across decisions (`58.1%–63.3%` hit rate across gates).
- **Real BGA Human Turn-Time Distributions:**

| Source | Median Turn | IQR | Game Avg |
|---|---:|---:|---:|
| BGA Table `960577811` | `17.7 s` | `5.8–23.0 s` | — |
| BGA Table `960578538` | `24.5 s` | `22.0–45.8 s` | — |
| BGA Site Average | `~15–30 s` (fast: `3–6 s`) | — | `11 min/game` |

## 2. Model Strength Progression

### 2.1 Season 2 Progression vs `mc-ev`

| Model | Params / Size | Training | Games | 2P vs `mc-ev` | 3P vs `mc-ev` | 4P vs `mc-ev` |
|---|---|---|---:|---:|---:|---:|
| `FTN2 30M` (Pure NN) | `326,090` / `652 KB` `f16` | `107 m` (`5.8k SPS`) | `240` | `64.58% (+104.4)` | `47.92% (+105.9)` | `31.67% (+57.2)` |
| `FTN2 250M` (Pure NN) | `326,090` / `652 KB` `f16` | `5.21 h` (`14.4k SPS`) | `240` | `78.33% (+223.3)` | `48.75% (+111.7)` | `36.25% (+92.8)` |
| `FTN2 250M + FinalSolver` | `326,090` / `652 KB` `f16` | `5.21 h` + solver | `240` | `78.75% (+227.6)` | `51.67% (+132.0)` | `41.25% (+129.4)` |
| `FTN2 250M Expectimax` | `326,090` / `652 KB` `f16` | `5.21 h` + search | `120` | `77.50% (+214.8)` | `55.00% (+155.3)` | `36.67% (+95.9)` |
| `FTN3 30M` (Pure NN) | `694,090` / `~1.4 MB` `f16` | `87.4 m` (`6,014 SPS`) | `240` | `75.83% (+198.7)` | `45.42% (+88.5)` | `32.92% (+67.2)` |
| `FTN3 150M` (Pure NN) | `694,090` / `~1.4 MB` `f16` | `399.4 m` (`5,746 SPS`) | `240` | `73.75% (+179.5)` | `47.92% (+105.9)` | `40.00% (+120.4)` |
| `FTN3 150M + Fast-Only` | `694,090` (`fw=16, m0=1.4, tp=0.0`) | — | `120` | `81.67% (+259.5)` | — | `37.50% (+102.1)` |
| `FTN3 Gen1` (`stage2_polished`) | `694,090` / `~1.4 MB` `f16` | `243.0 m` | `240` | `75.00% (+190.8)` | `49.58% (+117.5)` | `42.92% (+141.3)` |
| `FTN3 Gen2` (`stage2_gen2_polished`) | `694,090` / `~1.4 MB` `f16` | `426.2 m` | `240` | `76.25% (+202.6)` | `47.92% (+105.9)` | `40.00% (+120.4)` |
| `FTN3 Gen2 + Fast-Only` | `694,090` (`fw=16, m0=1.7, tp=0.005`) | — | `120` | `78.33% (+223.3)` | `49.17% (+114.6)` | `44.17% (+150.1)` |

**Season 2 H2H Anchors (Pure NN):**
- `FTN2 250M` vs `FTN2 30M`: `+43.7` 2P / `+53.9` 4P; vs `150M`: `+24.4` 2P / `+20.5` 4P; vs `200M`: `+3.5` 2P.
- `FTN3 30M` vs `FTN2 250M`: `2P 50.50% (+3.5, 200g)`, `3P -33.7 (120g)`, `4P -41.1 (120g)`.
- `FTN3 150M` vs `FTN2 250M`: `2P +5.8 (240g)`, `3P -8.8 (180g)`, `4P +5.7 (160g)`.
- `FTN3 Gen1` vs `FTN2 250M`: `2P -2.9 (240g)`, `3P +21.3 (180g)`, `4P +38.5 (160g)` (high-N `1,280g`, `600/360/320`, seed `777`: `2P -1.2`, `3P -4.4`, `4P +0.0`).
- `FTN3 Gen2` vs `FTN2 250M` (`1,280g`): `2P +1.2`, `3P -22.2`, `4P +0.0`; vs `FTN3 Gen1`: `2P +3.5`, `3P +6.5`, `4P -5.8`.

### 2.2 `FTN4` Architecture & Cross-Generation H2H (CRN)

Architecture specs: **`Base`** (`arch=1`, `886,867` params, `1.68–1.77 MB` `f16`); **`Large`** (`2.64M` params, `5.04–5.30 MB` `f16`).

#### Pre-Distillation & Fine-Tuning Progression (Raw NN)

| Candidate | Opponent | Mode / Games | 2P ΔElo | 3P ΔElo | 4P ΔElo | Summary |
|---|---|---|---:|---:|---:|---|
| `Base 81.9M` (`2,068 SPS`, `ent=0.294`, `mcev 72.9%`) | `FTN3 Gen2` | Pure S2 | `+52.5` | `+25.5` | `+12.6` | Mean **`+30.2 Elo`** |
| `Large 68.5M` (`1,729 SPS`, `ent=0.399`, `mcev 74.1%`) | `Base 81.9M` | Combined | `+3.9` | `+8.6` | `+7.6` | Slight edge |
| `Base 155M-CD` (`9.65h`, `2,103.8 SPS`, `ent=0.2283`, `mcev 79.27%` / pk `80.08%`) | `Base 81.9M` | S2 (`300g`/p) | — | — | — | **`+22.0`** S2; `-4.7` Comb; `+16.9` Comb vs `Base 122M` |
| `Large 132M-CD` (`9.95h`, `1,772.9 SPS`, `ent=0.2456`, `mcev 78.46%`) | `Large 68.5M` | S2 (`300g`/p) | `+25.5` | `+12.9` | `+40.9` | Mean **`+26.4`** S2; `+24.9` Comb vs `Large-Gen1` (`+13.9/+42.7*/+18.1`) |
| `Large 132M-CD` | `Base 155M-CD` | All (`300g`/p) | — | — | — | Grand mean `+1.5` (`+2.4` S2, `-2.9` Comb, `+5.1` S1) |
| `Large 132M-CD` | `FTN3 Gen2` | S2 (`300g`/p) | `-25.5` | `+25.5` | `+49.1*` | Mean `+16.4` S2 |
| `Base-Gen2` (`1.68 MB`) | `Base 155M-CD` | `2,700g` | — | — | — | Grand mean `+3.7` (Comb `+6.4`: `+4.6/+2.6/+12.1`; S1 `+13.9`; S2 `-9.3`: `+11.6/-10.5/-29.0`) |
| `Base-Gen2` | `Large-Gen2` | All | — | — | — | Beats `Large-Gen2` by **`+9.4`** grand mean (`+15.1` Comb, `+15.0` S1, `-1.9` S2) |
| `Large-Gen2-ep3` | `Large-Gen2-PPO` | All | — | — | — | Beats `Large-Gen2-PPO` by **`+9.4`** grand mean |
| `Base-Gen2-PPO` (`26.82M` steps, `1,489.8 SPS`) | `Base-Gen2` | All | — | — | — | Grand mean `+5.3` (Comb `+18.3`, S1 `+5.3`, S2 `-7.7`) |
| `Base-Gen2-PPO` | `Base 155M-CD` | All | — | — | — | 4P S2 recovery: **`-29.0 → +12.1` (`+41.1 Elo` swing)**; grand mean `-1.2` |
| `Large-Gen2-PPO` (`22.27M` steps) | `Base-Gen2-PPO` | All | `-70.4*` S1 / `-39.5*` S2 | — | — | Grand mean **`-14.8`** (`-17.9` Comb, `-18.1` S1, `-8.4` S2) |

`*` denotes Wilson 95% CI excluding `0.0 Elo`.

#### Live-Search Cross-Generation Gates (Distillation & Shipping Selection)

| Candidate (Preset) | Opponent (Preset) | 2P Comb (W/N, Elo [95% CI]) | 3P Comb (W/N, Elo [95% CI]) | 4P Comb (W/N, Elo [95% CI]) |
|---|---|---|---|---|
| `Base-Gen5-F7` (`hybrid-max`) | `Base 155M-CD` (`hybrid-max`) | `84/160` (`52.50%`, `+17.4 [-36.3, +71.1]`) | `36/120` (`30.00%`, `-26.8 [-94.2, +40.6]`) | `21/80` (`26.25%`, `+11.4 [-74.3, +97.0]`) |
| `Base-Gen5-F7` (`hybrid-max`) | `PPO8M` (`hybrid-max`) | `73/160` (`45.62%`, `-30.5`) / S2 `77/160 (-13.0)` | `45/120` (`37.50%`, `+31.7`) | — |
| `Large-Gen5-F7-TMax` (`hybrid-max`) | `Base-Gen5-F7` (`hybrid-max`) | `73/160` (`45.62%`, `-30.5 [-84.3, +23.3]`) | `41/120` (`34.17%`, `+6.5 [-58.7, +71.6]`) | `22/80` (`27.50%`, `+22.4 [-62.0, +106.9]`) |
| `Large-Gen5-F7-TMax` (`Teacher-Max`) | `Base-Gen5-F7` (`Teacher-Max`) | `58/120` (`48.33%`, `-11.6 [-73.5, +50.3]`) | — | `23/80` (`28.75%`, `+33.2 [-50.1, +116.5]`) |
| `Large-Gen6-F7-from-PPO` (`hybrid-max`) | `Base-Gen5-F7` (`hybrid-max`) | `77/160` (`48.12%`, `-13.0 [-66.7, +40.6]`) | `36/120` (`30.00%`, `-26.8 [-94.2, +40.6]`) | **`11/80` (`13.75%`, `-128.1 [-236.9, -19.4]`)** |
| `Large-Gen6-F7-from-PPO` (`Teacher-Max`) | `Base-Gen5-F7` (`Teacher-Max`) | `66/120` (`55.00%`, `+34.9 [-27.3, +97.0]`) | — | `16/80` (`20.00%`, `-50.0 [-144.0, +44.0]`) |
| **`Base-Gen6-F7-TMax`** (`hybrid-max`) | `Base-Gen5-F7` (`hybrid-max`) | `88/160` (`55.00%`, `+34.9 [-19.0, +88.7]`) | — | `20/80` (`25.00%`, `+0.0 [-87.0, +87.0]`) |
| **`Base-Gen6-F7-TMax`** (`Teacher-Max`) | `Base-Gen5-F7` (`Teacher-Max`) | `66/120` (`55.00%`, `+34.9 [-27.3, +97.0]`) | — | — |
| **`Base-Gen6-F7-TMax`** (`Teacher-Max`) | `Base-Gen5-F7` (`hybrid-max`) | `72/160` (`45.00%`, `-34.9 [-88.7, +19.0]`) | **`47/120` (`39.17%`, `+43.9 [-19.4, +107.2]`)** | `17/80` (`21.25%`, `-36.7 [-128.7, +55.3]`) |

**Key Takeaways:**
- `Large-Gen6-F7-from-PPO` collapsed under live `hybrid-max` search in 4P (`-128.1 Elo`, stat-sig loss) and remained negative in 4P under `Teacher-Max` (`-50.0 Elo`) at `~23–25 s` mean / `~50–55 s` p95 estimated WASM latency.
- **Shipped model (`v0.3.0`): `Base-Gen6-F7-TMax`** (`886,867` params, `1.77 MB` `f16`, SHA-256 `5593D8F4...`). Pooled matched-search 2P Combined vs `Base-Gen5-F7`: **`154/280 (55.00%, +34.9 Elo)`**.

## 3. Search Architecture & Shipping Preset Gates

### 3.1 `FTN3` `5,120`-Game Saturation Audit (`stage2_gen2_polished.bin`, seed `777`)

| Run | Matchup | Mean ΔElo | 2P ΔElo [CI] | 3P ΔElo [CI] | 4P ΔElo [CI] | Est. WASM / Evals |
|---|---|---:|---:|---:|---:|---|
| `v1` (`1,280g`/row) | `Fast-Only (fast=24)` vs `Gen2 NN` | `+2.7` | `+13.9 [-13.9, +41.7]` | `0.0 [-38.0, +38.0]` | `-5.8 [-50.1, +38.4]` | `1,327 / 1,814 / 2,607 ms` |
| `v1` (`1,280g`/row) | `Mid-PUCT v2 (w=16, s=48)` vs `Gen2 NN` | `+10.7` | `-3.5 [-31.2, +24.3]` | `+21.3 [-16.0, +58.6]` | `+14.2 [-28.8, +57.2]` | `4,690 / 6,667 / 8,006 ms`* |
| `v1` (`1,280g`/row) | `Mid-PUCT v2` vs `Fast-Only` | `+5.1` | `-13.9` | `+23.4` | `+5.7` | — |
| `v1` (`1,280g`/row) | `Mid v2 (2r flat w=64)` vs `Gen2 NN` | `+14.4` | `+20.9 [-6.9, +48.7]` | `0.0` | `+22.4 [-20.1, +65.0]` | — |
| `v2` (post 4 fixes) | `Fast-Only (fixed)` vs `Gen2 NN` | `+2.73` | `+4.6` | `+6.5` | `-2.9` | — |
| `v2` (post 4 fixes) | `Mid-PUCT v3` vs `Gen2 NN` | `+9.67` | `-10.4` | `+33.7` | `+5.7` | `1,200 / 1,531 / 2,047` evals |
| `v2` (post 4 fixes) | `Mid-PUCT v3` vs `Fast-Only (fixed)` | `+11.67` | `+2.3` | `+21.3` | `+11.4` | — |
| `v2` (post 4 fixes) | `Mid v2 (fixed)` vs `Gen2 NN` | `+16.43` | `+10.4` | `+27.5` | `+11.4` | — |

`*` Measured under 4-worker contention; single-threaded equivalent: `1.41–2.14 s`.

### 3.2 `FTN4` Search Architecture Gate (`2,040g`, `Base 81.9M`) & 4P Tuning (`640g`, `Base 155M-CD`)

| Mode / Player Count | Winning Architecture | Score vs Raw NN [95% CI] | Est. Latency (mean / p95) | Key Comparisons |
|---|---|---|---|---|
| 2P Pure S2 | `2r-w96` (TwoRound) | **`+49.6 Elo`** (`57.08%`, `[+5.3, +93.8]`*) | `4.42 s` / `9.49 s` | Combined `2r-w96`: `+8.7` |
| 3P Pure S2 | `puct64x48` (PUCT) | **`+62.0 Elo`** (`41.67%`, `[+10.7, +113.3]`*) | `6.38 s` / `16.27 s` | Beat `puct32x16` (`+4.3`), `2r-w64` (`+31.7`), `2r-w96` (`+12.9`); Comb `2r-w64`: `+34.8` |
| 4P Pure S2 | `2r-w96` (TwoRound) | **`+43.7 Elo`** (`30.00%`, `[-14.8, +102.1]`) | — | `2r-w64` `+22.4` vs `puct64x48` `-5.8` |
| 4P Pure S2 (`640g` tuning) | `regime-r4-w64` (1-round flat `W=64`) | **`+83.3 Elo`** (`28/80`, `35.00%`, `[+4.2, +162.4]`*) | `7.72 s` / `20.70 s` | vs `hybrid-max`: S2 `+43.7` (`24/80`, `2,477.5` vs `4,460.8` evals, `1.80×` fewer), Comb `+0.0` (`20/80`); `puct-w64-s48`: S2 `-36.7` vs `hybrid-max`, Comb `-24.0` vs NN |

### 3.3 Shipping Preset Comparison (`est_wasm_ms_2.75x`)

| Preset | Model | Matchup | 2P ΔElo (p95) | 3P ΔElo (p95) | 4P ΔElo (p95) | Mean ΔElo |
|---|---|---|---:|---:|---:|---:|
| `regime-r4-hybrid-max` | `Base 155M-CD` | S2 vs Raw NN | `+45.4` (`5.55 s`) | `+21.3` (`8.98 s`) | `+0.0` (`11.91 s`) | `+22.2` |
| `regime-r4-hybrid-max` | `Base 155M-CD` | Comb vs Raw NN | **`+49.0*`** (`[+0.5, +97.4]`, `6.87 s`) | `+45.9` (`10.13 s`) | `+11.4` (`13.65 s`) | **`+35.4`** |
| `regime-r4-hybrid` | `Large 132M-CD` | S2 vs Raw NN | `+27.1` (`11.51 s`) | `+50.0` (`19.98 s`) | `+22.4` (`23.68 s`) | `+33.2` |
| `regime-r4-hybrid` | `Large 132M-CD` | S2 vs `Base hybrid-max` | `+26.1` | `+12.9` | `-24.0` | `+5.0` (`2.0–2.1×` slower) |
| `regime-r4-teacher-max` | `Base-Gen5-F7` | Comb vs `hybrid-max` (2P vs NN: `+34.9`) | `66/120 (+34.9)` | `39/120 (-6.6)` | `20/80 (+0.0)` | — |
| `regime-r4-teacher-max` | `Base-Gen6-F7-TMax` | Comb vs `G5 hybrid-max` | `72/160 (-34.9)` | **`47/120 (+43.9)`** | `17/80 (-36.7)` | — |
| **`regime-r4-hybrid-deep`** *(default extension Deep Search)* | `Base-Gen6-F7-TMax` | 3P Comb vs `G5 hybrid-max` (`144g`) | — | **`51/144 (35.42%, +16.0 [-43.0, +75.1])`** (`~10.9–11.0 s` mean / `~26.5 s` p95 vs opp `~6.9 s` / `~16.5 s`) | — | Wilson `[28.08%, 43.51%]` |
| **`regime-r4-hybrid-deep`** | `Base-Gen6-F7-TMax` | 3P Comb vs `BG6 hybrid-max` (`144g`) | — | **`51/144 (35.42%, +16.0 [-43.0, +75.1])`** (`~10.8 s` mean / `~26.8 s` p95 vs opp `~7.0 s` / `~17.4 s`) | — | — |

**Pooled 3P Combined (`Base-Gen6-F7-TMax`, `hybrid-deep` + `Teacher-Max` vs `Base-Gen5-F7 hybrid-max`):** **`98/264 (37.12%, +28.3 Elo)`**.

## 4. High-Elo BGA Human Replay Parity, Calibration & Counterfactual Grading

### 4.1 Rules Parity Audit (68 Replays)
- **Dataset:** `68` replays (`7,215` packets; `24` Pure S2, `43` Combined, `1` Pure S1; `33` 2P / `24` 3P / `11` 4P; `67/67` ranked tables `maxElo ≥ 1560`, median `1656`, max `1707`).
- **Exact Legal-Action Parity:** **`4,287 / 4,298 (99.74%)`** — Pure S2 **`100.00%`** (`1,155/1,155` scored), Combined **`99.67%`**, Pure S1 **`98.94%`**.

### 4.2 Policy & Value Calibration Across Checkpoints

| Checkpoint | Suite (`N`) | Mean NLL | 2P / 3P / 4P NLL | Top-1 / Top-3 | Brier / LogLoss | Final Mkt (Top-1 / NLL) | Pass NLL |
|---|---|---:|---:|---:|---:|---:|---:|
| `FTN2` default (`crates/fliptoons-wasm`) | 24 Pure S2 (`780`) | `5.9502` | — | `45.13% / 76.67%` | — | — | `11.5965` |
| `FTN3 Gen2` Pure NN | 24 Pure S2 (`780`) | `5.0064` | — | `44.87% / 74.36%` | — | — | `11.1247` |
| `FTN2 250M` Pure NN | 24 Pure S2 (`777`) | `5.1292` | — | `49.81% / 81.98%` | — | `36.27% / 6.2607` | `8.7595` |
| `FTN3 Gen2` Pure NN | 24 Pure S2 (`777`) | `4.2785` | — | `49.03% / 78.64%` | — | `38.24% / 4.8729` | `7.9117` |
| `FTN3 Gen2 + Mid-PUCT v3` | 24 Pure S2 (`777`) | **`3.1182`** | — | `40.93% / 75.80%` | — | `30.39% / 2.8514` | **`4.0859`** |
| `FTN4 Base 81.9M` | 68 Replays (`1600+`) | `3.3607` | — | `49.53% / —` | — | — | — |
| `FTN4 Large 68.5M` | 68 Replays (`1600+` / All) | `2.6398` / `3.1946` | — | — | — | — | — |
| `FTN4 Base 155M-CD` | 68 Replays (`1600+`) | `3.9192` | — | `48.94%` (`Dismiss 60.66%`) | — | — | — |
| `FTN4 Large 132M-CD` | 68 Replays (`1600+`) | — | — | **`51.06%`** (`3P 52.43%`, `R1–R3 58.16%`) | `0.3055` (`108.5M`) | — | — |
| `FTN4 Base-Gen2` | 68 Replays (`1600+`) | `3.1203` | — | `48.51% / —` | — | — | — |
| `FTN4 Large-Gen2-ep3` | 68 Replays (`1600+`) | **`2.9902`** | — | `50.64% / 78.76%` | — | `40.00% / —` | — |
| `FTN4 Large-Gen2-PPO` | 68 Replays (`1600+`) | `3.8627` | — | `49.87%` (`Dismiss 60.89%`) | — | — | — |
| `FTN4 Base-Gen5-F7` | 148 Replays (`2,222`) | `2.3594` | `2.2216 / 2.2468 / 3.6386` | `47.88% / 78.17%` | `0.3489 / 0.9722` | `43.55% / 2.3854` | `4.7201` |
| **`FTN4 Base-Gen6-F7-TMax`** | 148 Replays (`2,222`) | **`2.2987`** | — | — | **`0.3466 / 0.9692`** | **`44.25% / 2.2929`** | `4.4670` |
| `FTN4 Base-Gen5-F7` | Holdout (`573`) | `2.7015` | `2.5417 / 2.1122 / 4.6503` | `46.77% / 77.49%` | `0.2927 / 0.8061` | `34.29% / 2.9836` | `4.2615` |
| `FTN4 Base-Gen6-F7-TMax` | Holdout (`573`) | `2.6543` | `2.5130 / 2.2121 / 4.3071` | `46.07% / 77.14%` | `0.2917 / 0.8055` | `34.29% / 2.8564` | `4.1957` |
| `FTN4 Base-Gen6-F7-TMax-ValCal` | Holdout (`573`) | `2.6576` | `2.5153 / 2.2208 / 4.3153` | `46.25% / 76.96%` | `0.2921 / 0.8063` | `34.29% / 2.8534` | `4.2087` |
| `FTN4 Large-Gen5-F7-TMax` | Holdout (`573`) | **`2.5201`** | `2.4314 / 1.9979 / 3.7747` | `45.20% / 77.84%` | **`0.2833 / 0.7851`** | `28.57% / 3.0421` | **`4.0906`** |

### 4.3 Counterfactual Human-vs-Bot Grading (`K = 32` CRN)

| Policy | Suite / Disagreements (`N`) | Human CF WR | Bot CF WR | `ΔWR` (Human − Bot) | Blind Spots / Mistakes / Ties |
|---|---|---:|---:|---:|---|
| `FTN2 250M` Pure NN | 24 Pure S2 (`390`, `12,480` rollouts) | `47.82%` | `49.28%` | `-1.46% ± 1.23%` | `147 / 175 / 68` |
| `FTN3 Gen2` Pure NN | 24 Pure S2 (`396`, `12,672` rollouts) | `48.19%` | `49.77%` | `-1.58% ± 1.26%` | `146 / 179 / 71` |
| **`FTN3 Gen2 + Mid-PUCT v3`** | 24 Pure S2 (`459`, `14,688` rollouts) | `48.56%` | **`51.08%`** | **`-2.53% ± 1.07%`** (`~4.6σ`) | `139 / 220 / 100` |
| `FTN4 Base-Gen5-F7` (Top-25 NLL) | 148 Replays (`25`, `800` rollouts) | `40.88%` | **`50.38%`** | **`-9.50% ± 4.76%`** (`~4.0σ`) | `3 / 17 / 5` |

**Disagreement Error Taxonomy (24 Pure S2 Replays):**
- **Bot Error — Pure-NN Premature `Pass`:** Humans beat `FTN2 250M` by `+9.38% ± 4.74%` (`6B/0M/0T`) and `FTN3 Gen2` Pure NN by `+11.25% ± 4.58%` (`5B/0M/0T`). Adding `Mid-PUCT v3` search shrinks the gap to `+3.12% ± 8.02%` (`5B/2M/0T`).
- **Human Error — `Hire@15c` Overpays (Other):** `-5.26% ± 5.14%` (`Gen2 NN`) / `-4.69% ± 3.98%` (`Mid-PUCT v3`).
- **Human Error — `Dismiss@5c` vs `Dismiss@3c`:** `-7.81% ± 6.38%` (`Gen2 NN`) / `-5.90% ± 7.53%` (`Mid-PUCT v3`).
- **Human Error — Late `Dismiss` vs `Hire`:** `-3.87% ± 3.65%` (`Gen2 NN`) / `-3.20% ± 3.32%` (`Mid-PUCT v3`).
- **Human Error — Early/Mid `Dismiss` vs `Hire`:** `-3.34% ± 3.71%` (`Gen2 NN`) / `-4.75% ± 3.53%` (`Mid-PUCT v3`).
- **Plausible Small Blind Spot:** `Hire@15c (SWORDFISH)` (`+2.68%` to `+4.30%`, `N = 8`).

## 5. Value-Head & Bayes-Ceiling Diagnostics (`diag-b2` & `diag-b5`)

### 5.1 Pre-Flip `V_after` Accuracy (`diag-b2`, 300 States × 128 Flips)

| Checkpoint | `R²` | MAE | `M0_CRN` |
|---|---:|---:|---:|
| `FTN2` fallback | `+0.444` | — | — |
| `FTN3 30M` | `+0.947` | `0.0312` | `1.70` |
| `FTN3 150M` | `+0.957` | `0.0292` | `1.39` |
| `FTN3 Gen1` | **`+0.963`** | `0.0279` | `1.71` |
| `FTN3 Gen2` | `+0.962` | **`0.0268`** | `1.79` |

### 5.2 Round 1–3 Bayes-Ceiling Capture (`diag-b5`, `M = 200`, `K = 64`)

| Slice (`FTN2 250M`) | `H_corr` | `V_ce` | `KL_corr` | `R²_Bayes` | `R²_model` | Ceiling Capture [95% CI] | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2P R1–R3 | `0.6672±0.0070` | `0.6698±0.0069` | `0.0026±0.0016` | `0.1035` | `0.0935` | **`90.4%`** `[83.0%, 96.1%]` | `0.0430±0.0048` |
| 3P R1–R3 | `1.0348±0.0126` | `1.0424±0.0123` | `0.0076±0.0024` | `0.1468` | `0.1290` | **`87.9%`** `[83.0%, 91.5%]` | `0.0448±0.0033` |
| 4P R1–R3 | `1.2949±0.0146` | `1.3101±0.0137` | `0.0152±0.0040` | `0.1515` | `0.1251` | **`82.6%`** `[77.2%, 87.3%]` | `0.0415±0.0031` |

`FTN3 Gen2` captured **`87.8%–92.7%`** of the R1–R3 Bayes ceiling (`RMSE 0.033–0.040`).

**4P Seat-0 Fairness / Calibration Audit (`FTN2 250M`):**
- `temp = 1.0` (`2,000g`, `116,851` decisions): Seat 0 WR `24.76% ± 1.22% (-2.2 Elo)`, residual `V_all - z = +0.32% ± 0.75%`.
- `temp = 0.0` (`1,000g`, `58,241` decisions): Seat 0 WR `24.35% ± 1.70% (-6.1 Elo)`, residual `V_all - z = +0.73% ± 1.07%`.

## 6. Extension Runtime, Bundle & Safety Verification (`v0.3.0`, `75dc72d`)

### 6.1 Bundle Footprint
- **Unpacked `extension/`:** **`3,288,514 B`** (`3.136 MiB`, well under the `12.00 MB` `MAX_BUNDLE_BYTES` cap):
  - `wasm/fliptoons_wasm_bg.wasm`: `2,953,467 B` (`wasm/fliptoons_wasm.js`: `14,807 B`)
  - JS/Manifest: `advisor_panel.js` (`71,360 B`), `advisor_controller.js` (`70,285 B`), `board_overlay.js` (`39,607 B`), `state_tracker.js` (`36,069 B`), `content_bridge.js` (`28,775 B`), `worker.js` (`11,966 B`), `page_hook.js` (`11,038 B`), `background.js` (`2,690 B`), `manifest.json` (`2,544 B`)
  - Icons: `icon-48.png` (`5,230 B`), `icon-96.png` (`15,930 B`), `icon-128.png` (`24,746 B`)
- **Packaged Release Archive:** `fliptoons-bga-advisor-0.3.0.zip` (with icons): **`2,122,689 B`** (`2.02 MiB`).

### 6.2 Automated Test & Latency Verification
- **Rust Test Suite:** `124/124` passing.
- **Extension E2E (`tools/test_extension_e2e.js`):** Replays `960577811.json` + `960578538.json` — **`81/81` legal actions (`100%`)**, **`5/5` tracker unit regressions** passing.
- **E2E Runtime Latency Assertions:** `advise_instant` mean `0.68 ms` (gate: `max < 20 ms`); `advise_search` mean `113.94 ms` (gate: `max < 500 ms`).

### 6.3 Static Fair-Play Safety Audit (`tools/extension_safety_check.py`)
- **Result:** **`0` Fair Play violations**; Manifest V3 validated; `browser_specific_settings.gecko.id` verified.
- **Tokenizer Rules:** Strips JS comments while lexing string and template literals.
- **Blocked APIs / Patterns:** `bgaPerformAction`, `.performAction()`, `ajaxcall`, `dojo.xhr*`, `actPerformAction`, `actConfirmActions`, `actUndoLast`, `actRestartTurn`, `actPass`, `XMLHttpRequest`, `WebSocket`, `sendBeacon()`, HTTP `POST`/`PUT`/`DELETE`/`PATCH`, external or relative `fetch()`, `.click()`, `.submit()`, `.requestSubmit()`, `dispatchEvent()`, `SharedArrayBuffer`.
- **Fetch Allowlist:** Dynamic `fetch()` restricted strictly to `worker.js` and `wasm/fliptoons_wasm.js`.
