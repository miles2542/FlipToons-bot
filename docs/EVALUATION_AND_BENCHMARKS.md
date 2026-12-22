# Evaluation & Benchmarks

This document explains how **FlipToons BGA Advisor** is evaluated, summarizes the model and search progression from early Season 2 prototypes to the current shipping release (`0.3.0`), and records the runtime and safety gates enforced on the browser extension.

## 1. Evaluation Methodology

### Paired-Seed Multi-Seat Arena (Common Random Numbers)

FlipToons has high deck-draw and Flip variance, so naive head-to-head win rates can easily mislead at small sample sizes. All strength comparisons use **Common Random Numbers (CRN)** in `fliptoons-cli bench`:

- Every seed is played across **all seat permutations** (e.g., `2 seats` in 2P, `3 seats` in 3P, `4 seats` in 4P) with identical market/deck deals, eliminating first-player and deal-luck bias.
- Reported win rates include **95% Wilson confidence intervals** and **multiplayer Elo** deltas relative to equal-skill par (`50.0%` in 2P, `33.3%` in 3P, `25.0%` in 4P).
- Baseline strength is anchored against `mc-ev`, a hand-crafted non-neural Monte Carlo expected-value bot (128 candidate sequences × 64 flip rollouts in midgame, plus a 500-rollout Final-Flip solver on the Final Market Turn). Because `mc-ev` is strong at immediate math but weaker at multi-round engine building and denial, major promotions are always gated on **high-N head-to-head CRN matchups** against prior neural champions.

### High-Elo BGA Human Replay Suite

To verify real-world rules fidelity and measure alignment with strong human play, the engine is validated against real Board Game Arena (BGA) game logs collected via the standalone capture userscript (`tools/bga_fliptoons_capture.user.js`):

- **Initial Suite (68 replays, 7,215 packets):** `24` Pure Season 2, `43` Combined S1+S2, and `1` Pure Season 1 games (`33` 2P / `24` 3P / `11` 4P; `67/67` ranked games have `maxElo >= 1560`, median `1656`, max `1707`). Exact legal-action parity across the full 60-card catalog reaches **`4,287 / 4,298` (`99.74%`)** overall (`100.00%` Pure S2, `99.67%` Combined, `98.94%` Pure S1).
- **Expanded Suite (148 `1600+` Elo replays, `N = 2,222` scored decisions):** Used to track calibration metrics across policy and value heads — **Top-1 / Top-3 agreement**, **mean negative log-likelihood (NLL)**, **Value Brier score**, and **Value LogLoss** — broken down by player count, round phase, and action type (`Hire`, `Dismiss`, `Pass`, `Final Market`).

### Counterfactual Human-vs-Bot Grading

Imitation metrics (Top-1 / NLL) alone cannot distinguish a human mistake from a bot blind spot. `fliptoons-cli analyze-replays` resolves disagreements using **paired CRN counterfactual rollouts** (`K = 32` rollouts per disputed state, `delta_wr = human - bot`):

- On the verified 24-game Pure Season 2 replay set (`777` scored decisions, `1,155/1,155` legal match, `VULTURE = 6` true rules):
  - `FTN2 250M` (Pure NN): `-1.46% ± 1.23%`
  - `FTN3 Gen2` (Pure NN): `-1.58% ± 1.26%`
  - `FTN3 Gen2 + Mid-PUCT v3`: **`-2.53% ± 1.07%` (~4.6σ ahead of 1500–1700 Elo humans)**, Mean NLL `3.12`, Final Market NLL `2.85`.
- Disagreement analysis confirmed genuine human errors in late/early `Dismiss` timing and overpriced `15c` hires, while identifying premature `Pass` as the main pure-NN blind spot — which search reduced by more than 3×.
- On the expanded 148-game `1600+` Elo suite, evaluating the **Top-25 worst-NLL outliers** with `FTN4 Base-Gen5-F7` (`K = 32`) yielded **17 bot wins / 3 blind spots / 5 ties (`-9.50% ± 4.76%`, ~4σ)**.

### Native-to-WASM Latency Calibration

Search presets benchmarked on native CPU report an estimated single-threaded browser latency column (`est_wasm_ms_2.75x = native_ms × 2.75`), accounting for the measured overhead of single-threaded `wasm32` + SIMD128 relative to native Rust. Because real BGA turns typically run `15–30 seconds` (measured medians: `17.7s` and `24.5s` across reference fixtures), multi-second anytime search fits naturally inside normal human play.

### Automated Safety & E2E Gates

Every release build passes three automated verification gates:

1. **Rust unit, parity, NN, and search tests:** `cargo test -p fliptoons-core -p fliptoons-cli -p fliptoons-wasm` (`124/124` passing).
2. **Static Fair Play & bundle-size audit (`tools/extension_safety_check.py`):** Lexes extension JS sources (stripping comments without masking string literals) to reject action/network/DOM-mutation APIs (`bgaPerformAction`, `ajaxcall`, `XMLHttpRequest`, `WebSocket`, `sendBeacon`, `.click()`, `.submit()`, `dispatchEvent()`, `SharedArrayBuffer`, and non-local `fetch()`), checks MV3 + Firefox Gecko metadata, and enforces the bundle cap (`< 12.00 MB`).
3. **Node E2E fixture replay & latency gate (`tools/test_extension_e2e.js`):** Replays real BGA game fixtures through `extension/state_tracker.js` into the compiled SIMD128 WASM binary and asserts `0` parse errors, `0` panics, `100%` legal actions, `advise_instant < 20 ms`, `advise_search < 500 ms`, plus `5/5` state-tracker unit regressions.

## 2. Model Progression

| Model | Format & Size | Params | Mode Scope | `mc-ev` Benchmark (Pure NN, 240g/mode) | BGA Human Replay Metrics | Notes |
|---|---|---|---|---|---|---|
| **`FTN2 250M`** | `FTN2` `f16` (`652 KB`) | `326,090` | Season 2 | 2P `78.33% (+223.3)` · 3P `48.75% (+111.7)` · 4P `36.25% (+92.8)` | 24 S2 replays: Top-1 `45.13%`, Top-3 `76.67%`, NLL `5.9502` | Pure PPO baseline; plateaued after ~200M steps. CF `delta_wr`: `-1.46% ± 1.23%`. |
| **`FTN3` (Gen1 / Gen2)** | `FTN3` `f16` (`~1.4 MB`) | `694,090` | Season 2 | Gen1: 2P `75.00% (+190.8)` · 3P `49.58% (+117.5)` · 4P `42.92% (+141.3)`; Gen2: 2P `76.25% (+202.6)` · 3P `47.92% (+105.9)` · 4P `40.00% (+120.4)` | 24 S2 replays (Gen2): Top-1 `44.87%`, Top-3 `74.36%`, NLL `5.0064` | Pre-Flip `V_after` head (`R² = +0.962–0.963`, MAE `0.0268–0.0279`); saturated at `~+10–16 Elo` search lift. CF `delta_wr` (`Mid-PUCT v3`): `-2.53% ± 1.07%`. |
| **`FTN4 Base-Gen5-F7`** | `FTN4` `arch=1` `f16` (`1.77 MB`) | `886,867` | S1, S2, Combined | *(Evaluated via CRN H2H against prior champions)* | 148 `1600+` Elo (`N=2,222`): Top-1 `47.88%`, Top-3 `78.17%`, NLL **`2.3594`**, Brier `0.3489`, LogLoss `0.9722`, Final Mkt `43.55%` Top-1 | Adds closed-form `DeckSummary` (`R² = 0.9948`), FiLM mode conditioning, 7-slot Combined support, and horizon-mixture head. |
| **`FTN4 Base-Gen6-F7-TMax`** *(shipping)* | `FTN4` `arch=1` `f16` (`1.77 MB`) | `886,867` | S1, S2, Combined | Matched-search H2H vs `Base-Gen5-F7`: **2P Comb `154/280 (55.00%, +34.9 Elo)`**, **3P Comb `47/120 (39.17%, +43.9 Elo)`** (`Teacher-Max`), 4P Comb `20/80 (+0.0 Elo)` | 148 `1600+` Elo (`N=2,222`): NLL **`2.2987`** (`-0.0607`), Brier **`0.3466`**, LogLoss **`0.9692`**, Final Mkt **`44.25%`** Top-1 (`2.2929` NLL), `Pass` NLL `4.4670` | Distilled from deep `Teacher-Max` shards into the `1.77 MB` SIMD128-friendly shipping backbone. |

*Note on `FTN4` model capacity:* Larger `2.64M`-parameter checkpoints (`5.30 MB` `f16`) achieve slightly lower offline human replay NLL (`2.2410` on `1600+` replays), but run roughly `2×` slower per evaluation in single-threaded WASM. The `887K`-parameter `Base-Gen6-F7-TMax` model delivers the best strength-per-second for in-browser search.

## 3. Search Preset Comparison

All presets share a regime-split architecture with exact/MC Final-Market-Turn solving, cached non-revealing turn plans (~60% cache hit rate), and anytime progressive streaming.

| Preset | Routing & World Budget | Target Mode / Matchup | Result (CRN) | Elo & 95% CI | Est. WASM Latency (`2.75×`) |
|---|---|---|---|---|---|
| **`regime-r4-hybrid-max`** | 2P/4P: TwoRound `W=96` · 3P: PUCT `W=64, s=48` · R1–R3 `W=32` · Final opp `W=64` · `15s` cap | Baseline vs Raw NN (`Base 155M-CD` ref) | S2 mean / Comb mean | S2 `+22.2` / Comb `+35.4` (2P Comb `+49.0*`, `[+0.5, +97.4]`) | `5.55–13.65s` p95 across 2P/3P/4P (3P Comb in `hybrid-deep` gate: `~6.9–7.0s` mean / `~16.5–17.4s` p95) |
| **`regime-r4-teacher-max`** | R3+: 2P/3P PUCT `W=96, s=64` · 4P PUCT `W=64, s=32` · R1 `W=48` · Final `W=96` · `120s` cap | 2P Comb vs `hybrid-max` (`Base-Gen5-F7`, 120g); 3P Comb `Gen6-TMax` vs `Gen5` (`hybrid-max`, 120g) | `66/120 (55.00%)`; `47/120 (39.17%)` | `+34.9` `[-27.3, +97.0]`; **`+43.9`** | Offline teacher / high-budget preset (uncapped up to `120s` native) |
| **`regime-r4-hybrid-deep`** *(default extension Deep Search)* | `hybrid-max` in 2P/4P + 3P PUCT `W=96, s=64` + Final opp `W=96` + `120s` cap | 3P Comb `Gen6-TMax` vs `Gen5` (`hybrid-max`, 144g); 3P Comb `Gen6-TMax` vs `Gen6-TMax` (`hybrid-max`, 144g) | `51/144 (35.42%)`; `51/144 (35.42%)` | `+16.0` `[-43.0, +75.1]`; `+16.0` `[-43.0, +75.1]` | Hero `~10.8–11.0s` mean / `~26.5–26.8s` p95 (`+56%` vs `hybrid-max`, safe with anytime streaming) |

*Pooled 3P Combined note:* Combining `hybrid-deep` (`51/144`) and `Teacher-Max` (`47/120`) on `Base-Gen6-F7-TMax` against `Base-Gen5-F7` (`hybrid-max`) gives **`98/264` (`37.12%`, `+28.3 Elo`)**. Both `hybrid-deep` 3P cells have identical 95% Wilson CIs of `[28.08%, 43.51%]`.

## 4. Extension Runtime & Bundle Metrics (`v0.3.0`)

| Metric | Measured Value | Budget / Gate | Status |
|---|---|---|---|
| **Unpacked extension bundle** (`extension/`) | `3,242,397 B` (**`3.092 MB`**) | `< 12.000 MB` (`extension_safety_check.py`) | PASS |
| **Packaged release archive** (`fliptoons-bga-advisor-v0.3.0.zip`) | `2,082,201 B` (**`1.99 MB`**) | — | Verified |
| **Compiled WASM binary** (`extension/wasm/fliptoons_wasm_bg.wasm`) | `2,953,467 B` (`~2.82 MB`) | SIMD128 enabled | PASS |
| **WASM JS glue** (`extension/wasm/fliptoons_wasm.js`) | `14,807 B` | `wasm-bindgen 0.2.130` (`no-modules`) | PASS |
| **Embedded model weights** (`default.bin`) | `1.77 MB` (`FTN4 arch=1`, `f16`) | `886,867` params | PASS |
| **E2E fixture legality** (`tools/test_extension_e2e.js`) | **`81/81` (`100.0%`)** legal | `100%` required | PASS |
| **Tracker unit regressions** (`tools/test_extension_e2e.js`) | **`5/5`** passed | `5/5` required | PASS |
| **Instant pass latency** (`advise_instant`, Node E2E) | **`0.51 ms`** | `< 20 ms` max budget | PASS |
| **Search pass latency** (`advise_search`, Node E2E) | **`95.82 ms`** | `< 500 ms` max budget | PASS |
| **Rust workspace test suite** | **`124/124`** passed | `0` failures | PASS |
| **Static Fair Play audit** (`tools/extension_safety_check.py`) | `0` violations | `0` forbidden APIs / external fetches | PASS |
