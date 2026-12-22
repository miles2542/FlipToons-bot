# FlipToons Advisor Architecture

FlipToons Advisor is a browser-local game engine and neural-network-guided search advisor for **FlipToons** on Board Game Arena (BGA). Everything runs on the user's machine: a zero-dependency Rust rules engine and inference runtime (`fliptoons-core`) compiled to `wasm32` with SIMD128 (`fliptoons-wasm`), executed inside a dedicated Web Worker under a Manifest V3 (MV3) browser extension (`extension/`). No backend server, no external API calls, and no automated page interactions are involved.

```text
Workspace crates:
  crates/fliptoons-core   Pure-Rust rules engine, FTN2/FTN3/FTN4 networks, anytime search (0 deps)
  crates/fliptoons-wasm   wasm-bindgen bridge + chunked session API + embedded f16 weights
  crates/fliptoons-cli    Native CLI / evaluation / self-play harness
  crates/fliptoons-py     PyO3 bindings for PyTorch training and replay analysis
extension/                MV3 content scripts, MAIN-world observer, Web Worker, panel & overlay
tools/                    Static safety check, catalog validation, E2E test harness
```

## 1. System Overview & Dataflow

The extension splits its runtime across three isolated browser contexts: BGA's **MAIN** page world (to observe live game state), the extension's **isolated content-script world** (to manage advisor state, panel UI, and board overlays), and a **dedicated Web Worker** (to run SIMD128 WASM search off the main UI thread).

```mermaid
flowchart LR
    BGA["BGA Page (MAIN world)\ngamedatas / notifications / DOM"] --> PH["extension/page_hook.js\nRead-only observer"]
    PH --> ST["extension/state_tracker.js\nState reconstruction"]
    ST -->|"window.postMessage"| CB["extension/content_bridge.js\nIsolated-world bridge"]
    CB --> AC["extension/advisor_controller.js\nTurn lifecycle, settings, Plan B staging"]
    AC --> AP["extension/advisor_panel.js\nSide panel UI"]
    AC --> BO["extension/board_overlay.js\nShadow-DOM board highlights"]
    CB -->|"postMessage (advise / cancel)"| WK["extension/worker.js\nDedicated Web Worker"]
    WK -->|"search_start / search_step / search_cancel"| WASM["Rust SIMD128 WASM\nfliptoons-wasm + fliptoons-core"]
    WASM -->|"Fast & progressive Deep snapshots"| WK
    WK --> CB
```

On a live BGA table:

1. `extension/page_hook.js` (injected in `world: "MAIN"`) attaches to BGA's in-page game object and reads `gamedatas`, market/player card areas, turn notifications, and the player's clock element (`timeToThink_<pid>`).
2. `extension/state_tracker.js` maintains a canonical snapshot of the game state (season, round, phase/subphase, market slots, each seat's visible grid, deck counts, dismissed piles, and locked/spendable Fame) and emits `AdvisorStateInput` JSON payloads.
3. `extension/content_bridge.js` receives messages via `window.postMessage` (origin-checked against `window.location.origin`), forwards decision states to `advisor_controller.js`, translates search results into panel and board-overlay view models, and relays search requests/cancellations to `worker.js`.
4. `extension/worker.js` loads `extension/wasm/fliptoons_wasm.js` and `extension/wasm/fliptoons_wasm_bg.wasm` (2,953,467 bytes), initializes the embedded `FTN4` weights once, and drives chunked search sessions in `40 ms` slices (`CHUNK_SLICE_MS`), emitting progressive UI snapshots at most every `200 ms` (`PROGRESS_EMIT_INTERVAL_MS`).
5. `extension/advisor_controller.js` handles turn state, clock-pressure guarding (`CLOCK_PRESSURE_THRESHOLD_SEC = 10`), `Deep search: On | Off` mid-turn cancellation/restarts, and materiality gating before promoting a deeper search line (`MATERIALITY_WIN_PP = 2.0`, `MATERIALITY_FLIP_EV = 2.0`).

## 2. Pure-Rust Rules Engine (`fliptoons-core`)

`crates/fliptoons-core` has zero external dependencies (`Cargo.toml` has an empty `[dependencies]` section) so that the exact same deterministic rules engine compiles natively for self-play/training, via PyO3 for Python tooling, and to `wasm32-unknown-unknown` for the browser.

### 2.1 60-Card Catalog & Seasons

`crates/fliptoons-core/src/card.rs` defines `NUM_CARDS = 60`:

| Season | BGA `typeArg` range | Internal `CardId` range | Market slots | Slot prices |
| :--- | :--- | :--- | :--- | :--- |
| Season 1 (`Season::Season1`) | `1..=30` | `0..=29` | 5 (`SINGLE_SEASON_MARKET_SLOTS`) | `[3, 4, 7, 10, 15]` (`MARKET_PRICES_5`) |
| Season 2 (`Season::Season2`) | `101..=130` | `30..=59` | 5 (`SINGLE_SEASON_MARKET_SLOTS`) | `[3, 4, 7, 10, 15]` (`MARKET_PRICES_5`) |
| Combined (`Season::Combined`) | `1..=30`, `101..=130` | `0..=59` | 7 (`COMBINED_MARKET_SLOTS`) | `[3, 3, 4, 7, 10, 15, 15]` (`MARKET_PRICES_7`) |

Starter decks (6 cards each) are tracked via `StarterMode` (`Default`, `Season1`, `Season2`, `RandomPerPlayer`):
- **Season 1 starters:** Caterpillar ×2, Skunk, Dragonfly, Bee, Snail (`[1, 1, 2, 3, 4, 5]`).
- **Season 2 starters:** Ladybug, Mosquito ×2, Grasshopper, Spider, Firefly (`[101, 102, 102, 103, 104, 105]`).

Card tags (`CardTags`) encode structural immunities and synergies (`CANNOT_BE_FLIPPED`, `CANNOT_BE_DISMISSED`, `CANNOT_BE_RETURNED`, `FISH`).

### 2.2 Deterministic State Transitions & Subphases

`crates/fliptoons-core/src/state.rs` models the full turn loop through explicit `Phase` and `SubPhase` enums:

- **`Phase`:** `Flip`, `AfterFlip`, `CheckFame`, `Market`, `AfterMarket`, `Cleanup`, `FinalFlip`, `GameOver`.
- **`SubPhase`:** `None`, `MarketAction`, `CrowHire { seat, during_after_flip }`, `PantherDismiss { seat }`, `RaccoonHire { seat }`, `ButterflyDismiss { seat }`, `SkunkDismiss { seat }`, `HorseMarketCycle { seat, market_slot }`, `PigPlacement { seat, card }`, `AlligatorDismiss { seat, target_slot }`.
- **Key rules constants:** `FINAL_FLIP_THRESHOLD = 30`, `CRITICS_CHOICE_BONUS = 3`, `MIN_DECK_SIZE_FOR_MANUAL_DISMISS = 4`, `MAX_PLAYERS = 8`, `MAX_MARKET_SLOTS = 7`.
- **Fame split:** `PlayerState` separates locked Check Fame (`fame`, matching BGA's `fameChecked` and excluding Firefly's +2 bonus) from spendable Market Fame (`spendable_fame`, which includes Firefly +2 and Peacock on-hire bonuses).
- **Action space & undo:** `Action` covers market hires, grid dismissals (by `(slot_idx, depth)`), pass, undo, Crow free hire/skip, targeted dismissals (Panther/Skunk/Butterfly/Alligator), Raccoon hire from `(owner_seat, dismissed_idx)`, Horse keep/discard, and Pig placement (player deck or Toon deck). `UndoStack` tracks reversible market-turn entries (`Hired`, `Dismissed`).

### 2.3 BGA Parity & State Reconstruction

BGA's live server sends all player choices under generic `playerPerformAction` / `playerTurn` states, embedding the actual subphase inside `stateObj.args.action.{type, source, actionArgs}`. `extension/state_tracker.js` (`mapStateToPhaseSubphase`) maps each concrete action type (`CrowAction`, `DismissAction`, `RaccoonAction`, `HorseAction`, `PigAction`) and source card (`SKUNK`, `BUTTERFLY`, `ALLIGATOR`, etc.) directly to the corresponding engine `phase` and `subphase`.

Extra-row grid slots in BGA use negative indices in DOM location strings (e.g., `display-<playerId>--1` for slot `-1`). `parseDisplaySlot` handles the double-dash format across `-6..=5`, and `fliptoons-core::grid` (`bga_slot_to_idx` / `idx_to_bga_slot`) translates between BGA slot IDs and internal `0..12` array indices.

Because opponent deck order and the remaining Toon draw deck are hidden information on BGA, `state_tracker.js` tracks known card counts (`S1_TOON_COUNTS`, `S2_TOON_COUNTS`) and observed public zones so `fliptoons-core` can determinize valid unseen-card worlds during search.

## 3. Neural Network (`FTN4`)

The engine supports legacy `FTN2` and `FTN3` (`V3_EXPECTED_PARAMS = 694_090`) checkpoints in `crates/fliptoons-core/src/nn.rs` alongside the current **`FTN4`** architecture in `crates/fliptoons-core/src/nn_v4.rs`. `WasmNet::from_bytes` auto-detects `FTN4` by checking the 4-byte magic prefix `b"FTN4"`.

### 3.1 Input Representation (`ObsV4`)

Defined in `crates/fliptoons-core/src/rl_v4.rs`, `ObsV4` encodes a player-relative view of any `2P–8P` state across all 60 cards and up to 7 market slots:

- **`seat_cards`:** `[MAX_PLAYERS * 4 * 60]` count histograms over each seat's 4 zones (deck, face-up grid, face-down grid, dismissed pile).
- **`seat_scalars`:** `[MAX_PLAYERS * 32]` (`F_SEAT_SCALARS_V4 = 32`) including analytical flip-Fame moments computed by `crates/fliptoons-core/src/deck_summary.rs` (`FameMoments`: `mean_fame`, `std_fame`, `p_ge_30`, `k_draw`, `p_fd`) conditioned on table synergies (`DeckEvalContext`: Dog, Hen/Rooster, max opponent Camels, unseen Toon EV).
- **`mkt_cards` / `mkt_mask` / `mkt_scalars`:** up to `7` market slots (`MARKET_SLOTS_V4 = 7`), empty sentinel `60` (`EMPTY_CARD_ID_V4`), and `16` scalars per slot (`F_MKT_SCALARS_V4 = 16`).
- **`unseen_cards`:** `[60]` remaining unseen card counts.
- **`global_scalars`:** `[48]` (`F_GLOBAL_SCALARS_V4 = 48`), including final-flip flag, afterstate indicator (`GLOB_IS_AFTERSTATE_IDX = 7`), and 10-way subphase one-hot (`GLOB_SUBPHASE_START = 12`).
- **`obs_dismiss`:** `[60 * 4]` (`F_DISMISS_V4 = 4`) per-card dismiss-candidate features.

### 3.2 Network Topology

`PolicyValueNetV4` processes `ObsV4` in five stages:

1. **Card Embedding + Pooling:** Shared learned embeddings over the 60 card bins (`d_card`) are pooled into 4 zone summaries per seat plus 1 unseen-deck summary (`p_card`).
2. **Seat & Market Tokenization:** Each active seat becomes a `d_tok` token from `[5 * d_card + 32]` (`SEAT_IN_DIM = 272` on Base) with learned seat-position embeddings. Each occupied market slot becomes a `d_tok` token from `[d_card + 16]` (`MKT_IN_DIM = 64` on Base) with slot-position embeddings.
3. **Self-Attention Encoder:** `attn_layers` pre-norm multi-head self-attention + FFN blocks run over up to `MAX_TOKS_V4 = 15` tokens (`MAX_PLAYERS + MARKET_SLOTS_V4 = 8 + 7`).
4. **FiLM-Conditioned ResMLP Trunk:** `[5 * d_tok + d_card + 48]` (`TRUNK_IN_DIM = 416` on Base) is projected to `d_trunk`, modulated by a small FiLM MLP over `MODE_DIM = 8` mode flags (`FILM_HID = 16`), and passed through `res_blocks` residual blocks with LayerNorm.
5. **Dual Value Heads & Subphase-Gated Policy Heads:**
   - **`V_dec` head:** Predicts per-seat win probabilities at a decision node (`d_tok` attention-style readout combined with `d_trunk`).
   - **`V_after` head:** Predicts per-seat win probabilities after an action transitions to an afterstate. In `arch_variant = 1` (`FTN4_ARCH_PMF_MIXTURE`), it also emits a 3-mode × 32-bin Fame PMF mixture (`V_AFTER_PMF_MODES = 3`, `V_AFTER_PMF_BINS = 32`, `V_AFTER_PMF_OUT = 96`, covering `[0..62]` at bin width `2.0`).
   - **Factored Policy Heads (`NUM_ACTIONS_V4 = 147`):** Separate lightweight heads score only the active subphase's legal slice: market hires (`0..7`), grid dismiss targets (`7..67`), Raccoon card targets (`67..127`), Pig placements (`127..136`, including Toon deck at `135`), Raccoon pile choices (`136..144`), Horse keep/discard (`144..146`), and Pass (`146`).

### 3.3 `FTN4` Variants & `f16` Binary Format

Weights are stored in a little-endian `f16` binary container with a 64-byte header (`FTN4_HEADER_BYTES = 64`): magic `b"FTN4"`, version (`1`), `arch_variant` (`0` = standard, `1` = PMF mixture), `quant_dtype` (`0` = `f16`), fixed observation/action dimensions, architecture dimensions, `num_params`, and IEEE CRC-32 checksum over the payload. `PolicyValueNetV4::from_bytes` validates header fields, exact parameter count, byte length, and CRC-32 before loading.

| Config | `d_card` | `d_tok` | Attn (`L`/`H`) | `ffn_dim` | `d_trunk` | `res_blocks` | `d_v` | `arch_variant` | Exact Params | Binary Size (`64 + 2·P` bytes) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ftn4Config::base()` | 48 | 64 | 2 / 4 | 128 | 256 | 4 | 64 | `0` (Standard) | `879,856` | `1,759,776 B` (1.76 MB) |
| `Ftn4Config::base()` | 48 | 64 | 2 / 4 | 128 | 256 | 4 | 64 | `1` (PMF Mixture) | `886,867` | `1,773,798 B` (1.77 MB) |
| `Ftn4Config::large()` | 64 | 96 | 3 / 6 | 256 | 384 | 6 | 96 | `1` (PMF Mixture) | `2,651,779` | `5,303,622 B` (5.30 MB) |

*The currently bundled `crates/fliptoons-wasm/weights/default.bin` is `1,773,798` bytes (`Ftn4Config::base()`, `arch_variant = 1`).*

### 3.4 `wasm32` SIMD128 Inference

All `Ftn4Config` dimensions are required by `Ftn4Config::validate()` to be multiples of 4 so linear layers vectorize cleanly. Under `#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]`, `LinearV4::forward_batch_f32x4` executes an explicit `2-out × 4-batch` tiled `f32x4` GEMM using `core::arch::wasm32::*` intrinsics with pre-allocated scratch buffers (`NnScratchV4`, default `DEFAULT_SCRATCH_MAX_B = 64`), avoiding per-eval heap allocations during search.

## 4. Regime-Split Anytime Search

Search lives in `crates/fliptoons-core/src/search_v3.rs` (session orchestration, Flat Two-Round rollouts, control variates, Final-Market solver) and `crates/fliptoons-core/src/search_mcts.rs` (world-coupled Max-N PUCT).

### 4.1 Execution Stages & Regimes

Every search session (`SearchSessionV3`) runs in two phases:

1. **Fast Pass (`SearchV3Phase::Fast`):** Evaluates legal candidates with a quick batched network pass and baseline common-random-numbers (CRN) rollouts (`fast_worlds`, `fast_budget_ms`), emitting an immediate UI snapshot as soon as the Fast Pass completes.
2. **Deep Refinement (`SearchV3Phase::Deep`):** When `SearchV3Config::allows_deep()` is true, `SearchSessionV3` dispatches into one of three regimes based on round number, player count, and whether Final Flip is imminent (`p_any_triggers_30 >= trigger_p30_thresh`, default `0.15`):
   - **Regime 1 — Early Rounds (`round < deep_min_round` and low trigger risk):** Bounded current-round search over the top `regime1_max_cands` (6) candidates with `regime1_worlds` and limited opponent branching (`regime1_opp_branch = 3`).
   - **Regime 2 — Mid/Late Game (`round >= deep_min_round` or `p_any_triggers_30 >= 0.15`):**
     - **Two-Round Flat Rollouts (2P):** Evaluates candidates across determinized worlds with CRN rollouts crossing into the next round (`regime2_2p_worlds`).
     - **World-Coupled Max-N PUCT (3P/4P):** `PuctEnsemble` maintains one `MctsTree` per `(candidate, world)` pair and runs lockstep simulations (`run_lockstep_sims`), batching newly expanded `Decision` and `FlipChance` leaves into `MAX_NN_BATCH = 64` chunks. `select_top_b_actions` prunes each node to the top `B = 4` legal actions in regular market turns (or `B = 6` in Final Market / special subphases), while always keeping `Pass` and high-impact market hires (`Crow`, `Raccoon`, `Pig`) when legal.
   - **Regime 3 — Final Market (`is_final_market_turn`):**
     - **0 opponents left to act:** Exact permutation PMF dynamic programming when `unique_perms <= 1_024` (`EXACT_PERM_LIMIT`), otherwise CRN priority-key Monte Carlo flips (`FAST_FINAL_MC_FLIPS = 256`, escalating through `DEEP_FINAL_MC_STAGES = [1_024, 4_096]`), combined via `solve_independent_tie_dp` to produce exact win probabilities including Critic's Choice bonuses and tiebreakers.
     - **Opponents still to act:** Bounded current-round Max-N search across `final_opp_worlds`.

### 4.2 Control-Variate Variance Reduction

Rather than relying on raw noisy rollout outcomes, `search_v3.rs` (`deep_cv_mean`) applies a fixed-baseline control variate using the network's dual value heads (`V_dec` and `V_after`). With `cv_fixed = true` and shrinkage parameter `m0_crn = 8.0` over `w` deep worlds:

$$\hat{V} = \bar{V}_{\text{after}} + \frac{w}{w + m_0} \cdot \frac{1}{w} \sum_{i=1}^{w} \left(S_i - V_{\text{dec}, i}\right)$$

where $S_i$ is the deep rollout return for world $i$. The low-variance afterstate estimate anchors the mean, while the paired difference $S_i - V_{\text{dec}, i}$ measures the search surplus inside each CRN world.

### 4.3 Shipping Preset: `regime-r4-hybrid-deep`

When `Deep search: On` is active in the extension, `advisor_controller.js` requests the `regime-r4-hybrid-deep` preset (`SearchV3Config::regime_split_r4_hybrid_deep()`):

| Parameter | Value | Meaning |
| :--- | :---: | :--- |
| `max_budget_ms` | `120,000` (120 s) | Anytime cap (stops early if target worlds finish or user plays/cancels) |
| `fast_worlds` | `32` | Worlds evaluated in the Fast Pass |
| `deep_min_round` | `4` | Escalates to Regime 2 at Round 4+ (or earlier if `p_any_triggers_30 >= 0.15`) |
| `regime1_worlds` | `32` | Early-round bounded search worlds (`regime1_max_cands = 6`, `regime1_opp_branch = 3`) |
| `regime2_2p_worlds` | `96` | 2P Flat Two-Round rollout worlds |
| `regime2_mp_puct_worlds` / `sims` | `96` / `64` | 3P World-Coupled Max-N PUCT worlds and lockstep simulations |
| `regime2_4p_puct_worlds` / `sims` | `48` / `16` | 4P Mid-PUCT worlds and lockstep simulations |
| `final_opp_worlds` | `96` | Final-Market worlds when opponents still have actions remaining |
| `DEEP_WORLDS_PER_UNIT` | `2` | Progressive streaming step size (`+2` worlds per incremental batch) |

Other presets exposed in `crates/fliptoons-wasm/src/lib.rs` (`preset_v3_config`) include `regime-r4-hybrid`, `regime-r4-hybrid-max`, `regime-r4-puct-all`, `regime-r4-teacher-max`, `regime-r4-2r-w64`, `regime-r4-2r-w96`, `regime-r4-puct-w64-s48`, `regime-r4-w48`, `regime-r4-w64`, `regime-r3-w48`, plus legacy `fast` / `mid` / `deep`.

## 5. WASM Bridge & MV3 Extension

### 5.1 Chunked Session API (`fliptoons-wasm`)

Running a multi-second search synchronously in one WASM call would block cancellation until completion. `crates/fliptoons-wasm/src/lib.rs` exposes a stateful, session-scoped API stored in a `thread_local!` map (`SESSIONS`):

- `search_start(state_json, config_json) -> u32`: Parses state and preset config, creates a `SearchSessionV3`, and returns a monotonic `session_id`.
- `search_step(session_id, slice_ms) -> String`: Advances the session for up to `slice_ms`, returning JSON with `done`, `phase` (`"fast"` / `"deep"`), `progress` (`0..1`), and an updated `SearchAdvice` snapshot whenever the Fast Pass finishes or new deep worlds complete.
- `search_cancel(session_id)`: Immediately drops and frees the session from `SESSIONS` (no-op if already finished or unknown).

`extension/worker.js` calls `search_step` in `40 ms` slices (`CHUNK_SLICE_MS = 40`), yielding via `setTimeout` between slices so incoming `{ type: "cancel" }` or new `{ type: "advise" }` messages preempt active searches cleanly without leaking sessions.

### 5.2 Extension Controls, Mid-Turn Cancellation & Overlay Stabilization

- **MV3 Manifest (`extension/manifest.json`):** Declares `manifest_version: 3`, Firefox gecko compatibility (`id: "fliptoons-advisor@miles2542.local"`, `strict_min_version: "109.0"`), CSP `script-src 'self' 'wasm-unsafe-eval'; object-src 'self'`, and only the `downloads` permission (used by `background.js` for user-initiated debug JSON export).
- **`Deep search: On | Off` toggle (`extension/advisor_controller.js`):** Persisted under `ft_advisor_settings_v1`. Toggling mid-turn during an active hero decision immediately cancels the running worker session: turning it **Off** keeps the settled Plan A without waiting on deeper worlds; turning it **On** (when not under the 10-second clock guard) immediately starts a fresh `regime-r4-hybrid-deep` session (`120 s` anytime cap) for the current state.
- **Shadow-DOM Board Overlay (`extension/board_overlay.js`):** Renders non-interactive (`pointer-events: none`) card frames and step badges inside an isolated Shadow DOM host (`#ft-board-overlay-host`). To prevent visual jitter while BGA animates card moves or resizes panels, it tracks `ResizeObserver`, `MutationObserver` (dialogs/underlays), scroll/resize, and transition events; suppresses moving frames when displacement exceeds `VELOCITY_THRESHOLD_PX = 2` (capped at `VELOCITY_CAP_MS = 600`); and settles once positions remain within `STABLE_EPSILON_PX = 1` for `STABLE_FRAMES_REQUIRED = 2` consecutive frames (or after `SETTLE_TIMEOUT_MS = 800`).

### 5.3 Read-Only Verification (`tools/extension_safety_check.py`)

Because the extension only observes game state and displays suggestions, `tools/extension_safety_check.py` runs as a static audit over `extension/` to catch accidental side effects or network usage:

- Strips JS comments while respecting string/template literals, then rejects forbidden patterns including BGA action callers (`bgaPerformAction`, `.performAction(`, `ajaxcall`, `dojo.xhr*`), action endpoints (`actPerformAction`, `actConfirmActions`, `actUndoLast`, `actRestartTurn`, `actPass`), outbound APIs (`XMLHttpRequest`, `WebSocket`, `sendBeacon`, HTTP `POST`/`PUT`/`DELETE`/`PATCH`), synthetic DOM interactions (`.click()`, `.submit()`, `.requestSubmit()`, `.dispatchEvent()`), and `SharedArrayBuffer`.
- Disallows `fetch()` everywhere except extension-local WASM loading in `extension/worker.js` and `extension/wasm/fliptoons_wasm.js`.
- Validates `manifest.json` (`manifest_version: 3` and `browser_specific_settings.gecko.id`) and enforces a `12 MB` total bundle size ceiling (`MAX_BUNDLE_BYTES`).
