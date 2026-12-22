# FlipToons Advisor Architecture

FlipToons Advisor is a browser-local game engine, neural-network inference runtime, and regime-split anytime search advisor for **FlipToons** on Board Game Arena (BGA). The entire runtime executes locally on the user's machine: a zero-dependency pure-Rust rules engine and inference core (`fliptoons-core`) compiled to `wasm32-unknown-unknown` with SIMD128 (`fliptoons-wasm`), running inside a dedicated Web Worker under a Manifest V3 (MV3) browser extension (`extension/`). There is no backend server, no external network traffic, and no automated page interaction.

---

## 1. Workspace & Crate Map

The repository is a four-crate Cargo workspace (`resolver = "2"`, release profile `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`) paired with an MV3 extension, Python training/export scripts, and static/E2E verification tooling.

| Path | Role & Key Dependencies |
| :--- | :--- |
| `crates/fliptoons-core` | Pure-Rust deterministic rules engine, analytical `DeckSummary`, `ObsV4` encoder, `FTN2`/`FTN3`/`FTN4` neural network runtimes (with `wasm32::simd128` tiled GEMM), and regime-split anytime search (`search_v3`, `search_mcts`). **Zero external dependencies** (`[dependencies]` is empty). |
| `crates/fliptoons-wasm` | `wasm-bindgen = "=0.2.130"` (`cdylib`, `rlib`) bridge with `serde` / `serde_json`. Exposes the chunked session API (`search_start`, `search_step`, `search_cancel`) and embeds `crates/fliptoons-wasm/weights/default.bin` (`1,773,798 B` `FTN4` `f16`). |
| `crates/fliptoons-cli` | Native harness (`fliptoons-core`, `serde_json`). Subcommands: `parity`, `bench-flip`, `bench`, `solve`, `fuzz`, `diag-b2`, `diag-b5`, `diag-disagree`, `analyze-replays`, `diag-f1`, `diag-f3`, `diag-f6`. |
| `crates/fliptoons-py` | PyO3 (`0.23`, `abi3-py311`), `numpy = "0.23"`, `rayon = "1.10"` bindings (`vec_env_v4.rs`) exposing a parallelized 147-action RL environment that writes directly into pre-allocated NumPy buffers via disjoint slice pointers (`SyncPtr<T>`). |
| `extension/` | MV3 extension (`v0.3.0`): `MAIN`-world observer (`state_tracker.js`, `page_hook.js`), isolated-world UI/controller (`advisor_controller.js`, `board_overlay.js`, `advisor_panel.js`, `content_bridge.js`), Web Worker (`worker.js`), and downloads-only service worker (`background.js`). |
| `tools/` | `extension_safety_check.py` (comment-stripping static Fair Play lexer & bundle budget gate), `test_extension_e2e.js` (Node 18 fixture replay + SIMD128 WASM latency benchmark), `validate_catalog.py`, `bga_fliptoons_capture.user.js`. |
| `training/` | PyTorch model definitions (`model.py`, `model_v3.py`, `model_v4.py`), PPO/Reanalyze trainers (`train_ppo*.py`, `reanalyze_v3.py`, `reanalyze_v4.py`, `generate_reanalyze_shards_v4.py`), and `f16` exporters (`export_weights.py`, `export_weights_v4.py`). |

### `crates/fliptoons-core/src/` Module Index

| Module | Responsibility |
| :--- | :--- |
| `card.rs` | 60-card catalog (`NUM_CARDS = 60`), `CardId`, `CardTags`, `Season`, `StarterMode`, `OnFlipKind`, `CheckFameKind`, `AfterCheckFameKind`, `OnHireKind`, `OnDismissKind`, `AfterMarketKind`, `MarketCostKind`, `CardRegistry`. |
| `deck.rs` | Fixed-capacity stack-allocated `DeckBuf`, `DismissedPile`, `ToonDeck`, `CardInstance`. |
| `grid.rs` | `PlayerGrid` (`12` slots × `MAX_STACK = 12`), BGA slot mapping (`-6..=5` ↔ `0..12`), precomputed `ADJACENT_SLOTS`, column-above/below queries, lowest-rank face-up finder. |
| `flip.rs` | Zero-allocation `execute_player_flip`, recursive `resolve_placed_card_on_flip`, `PendingAfterFlip` queue, `score_player_grid`. |
| `state.rs` | `GameState`, `PlayerState`, `Phase`, `SubPhase`, `Action`, `IllegalActionReason`, `UndoStack` (depth 8), `PendingAfterMarket`, turn resolution & market refill/sorting. |
| `deck_summary.rs` | Incremental `DeckSummary` histograms, `DeckEvalContext`, closed-form `FameMoments` (`mean_fame`, `std_fame`, `p_ge_30`, `k_draw`, `p_fd`). |
| `rl.rs` / `rl_v4.rs` | Legacy (`FTN2`/`FTN3`) and current (`FTN4`) canonical observation encoders (`ObsV4`), 147-action legal mask (`fill_legal_action_mask_v4`), deterministic minimum-cost grid target resolver (`resolve_grid_target_v4`), 3-step `AfterMarket` dry-run (`dry_run_after_market`). |
| `nn.rs` / `nn_v4.rs` | `FTN2`/`FTN3` (`PolicyValueNet`) and `FTN4` (`PolicyValueNetV4`, `Ftn4Config`, `NnScratchV4`) inference runtimes, CRC-32 `f16` binary codec, `wasm32::simd128` `2-out × 4-batch` `f32x4` GEMM. |
| `search.rs` / `solver.rs` | Legacy search API (`SearchAdvice`, `SearchCandidateAdvice`, `SearchMode`), `is_final_market_turn`, `count_opponents_yet_to_act`, `sanitize_search_state`, `evaluate_deck_flip_ev`. |
| `search_v3.rs` | `SearchSessionV3`, `SearchV3Config` presets, Fast Pass, Regime 1/2/3 dispatch, Two-Round flat rollouts, control-variate estimator, Final-Market exact permutation PMF DP & CRN MC solver. |
| `search_mcts.rs` | World-coupled Max-N PUCT (`PuctEnsemble`, `MctsTree`), `select_top_b_actions` pruning & safety-net keeps, lockstep leaf batching, quadratic visit-weighted `root_q_hero`. |
| `bot.rs` / `eval.rs` / `rng.rs` | Bot wrappers (`RandomBot`, `McEvBot`, `NnBot`), CRN tournament evaluator (`elo_delta`), fuzz harness, `SplitRng` (`market_rng`, `flip_rng`) backed by `Xoshiro256PlusPlus` & `splitmix64`. |

---

## 2. End-to-End Runtime Dataflow & Message Protocol

The extension isolates execution across three browser contexts plus a background service worker used exclusively for user-triggered JSON exports.

```mermaid
flowchart LR
    BGA["BGA Page (MAIN world)<br/>gamedatas / notifications / DOM"] --> PH["extension/page_hook.js<br/>Read-only observer"]
    PH --> ST["extension/state_tracker.js<br/>FlipToonsStateTracker"]
    ST -->|"window.postMessage<br/>(source: fliptoons-advisor-page)"| CB["extension/content_bridge.js<br/>Isolated content script"]
    CB --> AC["extension/advisor_controller.js<br/>Turn lifecycle, clock guard, Plan B staging"]
    AC --> AP["extension/advisor_panel.js<br/>Side panel UI"]
    AC --> BO["extension/board_overlay.js<br/>Shadow-DOM board highlights"]
    CB -->|"Worker.postMessage<br/>(init / advise / cancel)"| WK["extension/worker.js<br/>Dedicated Web Worker"]
    WK -->|"search_start / search_step(40ms) / search_cancel"| WASM["Rust SIMD128 WASM<br/>fliptoons-wasm + fliptoons-core"]
    WASM -->|"Fast & progressive Deep snapshots<br/>(>= 200ms emit throttle)"| WK
    WK -->|"snapshot / ready / error"| CB
    AP -.->|"download_debug_json"| BG["extension/background.js<br/>downloads API only"]
```

### Cross-Context Protocols

- **MAIN world → Isolated world (`window.postMessage`):**
  - `extension/page_hook.js` (guarded by `window.__ftAdvisorPageHookLoaded`) attaches read-only to BGA's game object, extracts compact card objects (`{ id, type, typeArg, name, location, locationArg, flipped }`), player colors, seat context (`mySeat`, `heroPid`, `isSpectator`), and live think-clock readings from `#timeToThink_<pid>` (`MM:SS` or `HH:MM:SS`).
  - `extension/state_tracker.js` emits reconstructed `AdvisorStateInput` JSON payloads tagged with `MSG_SOURCE = "fliptoons-advisor-page"`.
  - `extension/content_bridge.js` origin-checks messages against `window.location.origin`, updates `advisor_controller.js`, maps action targets into `board_overlay.js` view models (`toBoardTarget`), and translates status into `advisor_panel.js` view models (`toPanelViewModel`, `SLOW_SEARCH_MS = 700`).
- **Isolated world ↔ Web Worker (`extension/worker.js`):**
  - **Inbound:**
    - `{ type: "init", glueUrl?, wasmUrl?, glueCode?, wasmBytes?, weightsUrl?, weightsBytes? }`
    - `{ type: "advise", reqId, state, stateJson, deepBudgetMs, fastBudgetMs?, preset? }`
    - `{ type: "cancel", reqId? }`
  - **Outbound:**
    - `{ type: "ready", info }` (`{ ok, params, weights_bytes, simd128 }`)
    - `{ type: "snapshot", reqId, phase: "fast" | "deep", progress: 0..1, done: bool, data }`
    - `{ type: "error", reqId, error }`
- **No `SharedArrayBuffer`:** All worker communication uses structured cloning / JSON strings to avoid requiring COOP/COEP headers on BGA pages.

---

## 3. Pure-Rust Rules Engine (`fliptoons-core`)

### 3.1 60-Card Catalog, Seasons & Starters (`card.rs`)

`NUM_CARDS = 60` (`SEASON1_OFFSET = 0`, `SEASON2_OFFSET = 30`). `CardId` is `#[repr(transparent)] struct CardId(u8)` with `CardId::NONE = CardId(255)`.

| Season | BGA `typeArg` | Internal `CardId` | Market Slots | Slot Prices |
| :--- | :---: | :---: | :---: | :--- |
| Season 1 (`Season::Season1`) | `1..=30` | `0..=29` | `5` (`SINGLE_SEASON_MARKET_SLOTS`) | `[3, 4, 7, 10, 15]` (`MARKET_PRICES_5`) |
| Season 2 (`Season::Season2`) | `101..=130` | `30..=59` | `5` (`SINGLE_SEASON_MARKET_SLOTS`) | `[3, 4, 7, 10, 15]` (`MARKET_PRICES_5`) |
| Combined (`Season::Combined`) | `1..=30`, `101..=130` | `0..=59` | `7` (`COMBINED_MARKET_SLOTS`) | `[3, 3, 4, 7, 10, 15, 15]` (`MARKET_PRICES_7`) |

- **Starter decks (`StarterMode`: `Default`, `Season1`, `Season2`, `RandomPerPlayer`):**
  - **Season 1 (6 cards):** `[CATERPILLAR, CATERPILLAR, SKUNK, DRAGONFLY, BEE, SNAIL]` (`typeArg`: `[1, 1, 2, 3, 4, 5]`).
  - **Season 2 (6 cards):** `[LADYBUG, MOSQUITO, MOSQUITO, GRASSHOPPER, SPIDER, FIREFLY]` (`typeArg`: `[101, 102, 102, 103, 104, 105]`).
  - `RandomPerPlayer` assigns each player independently (50/50) a full S1 or full S2 6-card starter deck; decks are never mixed within a single player. `Default` uses S2 starters for `Combined`.
- **Card tags (`CardTags(u8)` bitmask):**
  - `CANNOT_BE_FLIPPED` (`1 << 0`): Eagle, Rabbit, Elephant, Bull, Goldfish, Starfish, Clownfish, Swordfish, Shark.
  - `CANNOT_BE_DISMISSED` (`1 << 1`): Cat, Tiger, Opossum.
  - `CANNOT_BE_RETURNED` (`1 << 2`): Coyote, Zebra.
  - `FISH` (`1 << 3`): Goldfish, Starfish, Clownfish, Swordfish. **Shark** (`typeArg = 127`) explicitly has `FISH = false` (BGA-verified) and scores `+1` per *other* Fish card (`include_self: false`).

### 3.2 Key Rules Mechanics & Edge Cases

- **Core constants (`state.rs`):** `MAX_PLAYERS = 8`, `MAX_MARKET_SLOTS = 7`, `FINAL_FLIP_THRESHOLD = 30`, `CRITICS_CHOICE_BONUS = 3`, `MIN_DECK_SIZE_FOR_MANUAL_DISMISS = 4`.
- **Locked vs. spendable Fame (`PlayerState`):**
  - `fame`: Locked Check Fame total (matches BGA `fameChecked`, excludes Firefly `+2` Least-Fame bonus).
  - `spendable_fame`: Spendable Market Fame (includes Firefly `+2` and Peacock `+2` on-hire bonuses).
- **Verified card-specific quirks:**
  - **Vulture (`typeArg = 125`, `CardId(54)`):** `rank = 20`, `card_count = 1`, `base_fame = Some(6)`, `after_market = DismissLowestRankInGrid`.
  - **Rabbit (`typeArg = 14`, `CardId(13)`):** `CANNOT_BE_FLIPPED`, `on_flip = StackOnFirstRabbitOrFaceDown`. When stacked via **Snake** (`is_snake_stacked = true`), Rabbit stays stacked on Snake instead of jumping to another Rabbit or face-down card.
  - **Peacock (`typeArg = 24`, `CardId(23)`):** `on_hire = GainFameAndBonusAction { bonus_fame: Some(2), bonus_actions: 1 }`.
  - **Crab (`typeArg = 122`, `CardId(51)`):** `ReturnSelfIfMiddleColumn`; ends Flip immediately if the remaining deck is empty or contains only Crab cards (loop guard `consecutive_returns > deck.len() + 1`).
  - **Eagle / Swordfish (`FlipNextPlaced`, `FlipPreviousAndNext`):** Cards placed face-down on entry suppress their own `on_flip` trigger.
  - **Deferred post-flip triggers (`PendingAfterFlip`):** Queue of up to 8 interactive triggers queued during `execute_player_flip` (e.g., Mongoose dismissing Crow/Pig, or Snake stacking Horse/Butterfly/Panther/Raccoon/Pig): `CrowHire`, `HorseMarketCycle`, `ButterflyDismiss`, `PantherDismiss`, `RaccoonHire`, `PigPlacement(CardInstance)`.
  - **Pig (`typeArg = 23`, `CardId(22)`):** Excluded from `GameState::new_with_config` unless `config.include_pig = true`; `base_fame = Some(-1)`; placed into any player's deck or the Toon deck on both hire and dismiss.
  - **Dismiss costs (`MarketCostKind`):** Caterpillar `SelfDismissCost(3)`, Ladybug `AdjacentDismissCost(3)`, Rat `SameStackDismissDiscount(1)`.

### 3.3 BGA Grid Mapping (`grid.rs`)

`PlayerGrid` stores `NUM_GRID_SLOTS = 12` fixed `SlotStack`s (`MAX_STACK = 12` cards per stack). BGA slots `-6..=5` map bijectively via `idx = (slot + 6) as usize` (`bga_slot_to_idx` / `idx_to_bga_slot`):

| Internal `idx` | BGA `slot` | Row | Orthogonal Neighbors (`ADJACENT_SLOTS`) |
| :---: | :---: | :--- | :--- |
| `0, 1, 2` | `-6, -5, -4` | Extra row 2 | `0:[1,3]`, `1:[0,2,4]`, `2:[1,5]` |
| `3, 4, 5` | `-3, -2, -1` | Extra row 1 | `3:[0,4,6]`, `4:[1,3,5,7]`, `5:[2,4,8]` |
| `6, 7, 8` | `0, 1, 2` | Upper main (`MAIN_SLOT_START = 6`) | `6:[3,7,9]`, `7:[4,6,8,10]`, `8:[5,7,11]` |
| `9, 10, 11` | `3, 4, 5` | Lower main (`LOWER_ROW_START = 9`) | `9:[6,10]`, `10:[7,9,11]`, `11:[8,10]` |

In BGA DOM location strings (e.g., `display-<playerId>--1`), negative extra-row slots emit a double dash; `parseDisplaySlot` in `extension/state_tracker.js` parses the substring after the first `-` strictly within `-6..=5`.

### 3.4 Phases, Subphases & `UndoStack` (`state.rs`)

- **`Phase`:** `Flip`, `AfterFlip`, `CheckFame`, `Market`, `AfterMarket`, `Cleanup`, `FinalFlip`, `GameOver`.
- **`SubPhase`:** `None`, `MarketAction`, `CrowHire { seat, during_after_flip }`, `PantherDismiss { seat }`, `RaccoonHire { seat }`, `ButterflyDismiss { seat }`, `SkunkDismiss { seat }`, `HorseMarketCycle { seat, market_slot }`, `PigPlacement { seat, card }`, `AlligatorDismiss { seat, target_slot }`.
- **`PendingAfterMarket`:** Fixed buffer (cap 16) holding deferred `VultureDismiss { seat }` and `AlligatorDismiss { seat, target_slot }` triggers after Groundhog/Donkey self-dismissals.
- **`UndoStack`:** Fixed 8-entry stack storing reversible `MarketAction` mutations:
  - `UndoEntry::Hired { market_slot, card, prev_spendable_fame, prev_actions_remaining, prev_actions_performed }`
  - `UndoEntry::Dismissed { slot_idx, depth, grid_card, prev_spendable_fame, prev_actions_remaining, prev_actions_performed }`
- **Determinization & Split RNG:** `SplitRng` maintains independent `market_rng` and `flip_rng` streams (`Xoshiro256PlusPlus`). During search, unseen opponent deck orders and the remaining Toon draw deck are determinized from known deck-composition counts (`S1_TOON_COUNTS`, `S2_TOON_COUNTS` minus observed zones).

---

## 4. Analytical `DeckSummary` & `ObsV4` Representation

### 4.1 Closed-Form Flip-Fame Moments (`deck_summary.rs`)

`DeckSummary` maintains incremental `u8` histograms (`counts[60]`, `dismissed_counts[60]`) plus aggregate counters (`total_cards`, `unique_cards`, `dup_pairs`, `rank_lte_1`, `rank_lte_13`, `rank_gte_6`, `rank_gt_16`, `rank_gt_16_flippable`, `rank_gt_16_unflippable`, `odd_rank`, `odd_rank_flippable`, `odd_rank_unflippable`, `unflippable`, `fish_count`, `starters_in_deck`, `flip_1_enablers`, `flip_2_enablers`, `dismissed_total`, `dismissed_starters`, `dismissed_pairs`, `stacker_always`, `stacker_half`).

`DeckSummary::eval_fame_moments(&ctx, &registry)` computes `FameMoments { mean_fame, std_fame, p_ge_30, k_draw, p_fd }` in $O(D)$ time conditioned on table synergies (`DeckEvalContext`: `dog_in_market_or_other`, `hen_or_rooster_in_market_or_other`, `max_other_camels`, `e_unseen_toon_fame`, `has_unseen_toon`):

- **First-pass draw & face-down probability:**
  - $p_{\text{draw},0} = \min(6 / d, 1)$
  - $p_{\text{fd},0} = \text{clamp}\!\left(1 - \left(1 - \frac{1}{\max(d-1,1)}\right)^{p_{\text{draw},0}\,(0.83 f_1 + 1.67 f_2)},\; 0,\; 0.80\right)$
  - where $f_1 = \text{count}(\text{Eagle}, \text{Elephant}, \text{Starfish})$ and $f_2 = \text{count}(\text{Swordfish})$.
- **Calibration:** Correlates against empirical Monte Carlo Flip values at **`R² = 0.9948`**.
- **Incremental `without_market_slot` / `ctx_without_market_slot_mp`:** Recomputes `Dog`/`Hen`/`Rooster`/`Camel` table context cleanly when evaluating hypothetical market hires.

### 4.2 `ObsV4` Tensor Layout (`rl_v4.rs`)

Player-relative encoding supporting `2P–8P` across all 60 cards and up to 7 market slots:

| Field | Shape / Size | Notes |
| :--- | :---: | :--- |
| `seat_cards` | `[8 × 4 × 60]` (`u8`) | Per-seat count histograms over 4 zones: deck, face-up grid, face-down grid, dismissed pile. |
| `seat_scalars` | `[8 × 32]` (`f32`) | `F_SEAT_SCALARS_V4 = 32`; includes `FameMoments`, locked/spendable Fame, action counts, starter-season flag. |
| `mkt_cards` | `[7]` (`u8`) | `MARKET_SLOTS_V4 = 7`; empty slot sentinel `EMPTY_CARD_ID_V4 = 60`. |
| `mkt_mask` | `[7]` (`u8`) | `1` for occupied market slot, `0` otherwise. |
| `mkt_scalars` | `[7 × 16]` (`f32`) | `F_MKT_SCALARS_V4 = 16` per slot. |
| `unseen_cards` | `[60]` (`u8`) | Remaining unseen card counts. |
| `global_scalars` | `[48]` (`f32`) | `F_GLOBAL_SCALARS_V4 = 48`; includes `GLOB_FINAL_FLIP_IDX = 6`, `GLOB_IS_AFTERSTATE_IDX = 7`, 10-way subphase one-hot at `GLOB_SUBPHASE_START = 12`. |
| `obs_dismiss` | `[60 × 4]` (`f32`) | `F_DISMISS_V4 = 4` per-card dismiss-candidate features (uses 3-step `AfterMarketDryRun`). |
| `active_seats` | `u8` | Active player count (`2..=8`). |

`static_card_props_v4` generates a fixed `[60, 14]` matrix (`STATIC_CARD_PROPS_DIM_V4 = 14`): `[rank/25, base_fame/10, is_s1, is_s2, is_starter, cannot_flip, cannot_dismiss, has_on_flip, has_on_hire, has_on_dismiss, has_after_mkt, has_coupling, copy_count/6, is_positional_or_stacker]`. Coupling cards are `{Mongoose, Snake, Dog, Camel, Fox}`.

### 4.3 Canonical 147-Action Encoding (`NUM_ACTIONS_V4 = 147`)

| Action Slice | Constant | Count | Semantics |
| :---: | :--- | :---: | :--- |
| `0..7` | `ACT_MARKET_START_V4` | `7` | Hire from market slot `0..7` (or Crow free hire). |
| `7..67` | `ACT_GRID_TARGET_START_V4` | `60` | Grid dismiss/target by `CardId` (`resolve_grid_target_v4` picks the minimum-cost legal copy, tie-breaking by `auto_dismiss_priority_v4` for Donkey/Groundhog auto-dismisses, then `(slot_idx, depth)`). |
| `67..127` | `ACT_RACCOON_CARD_START_V4` | `60` | Raccoon step-2: hire `CardId` from selected dismissed pile. |
| `127..135` | `ACT_PIG_START_V4` | `8` | Pig placement into relative player seat `0..n`. |
| `135` | `ACT_PIG_TOON_DECK_V4` | `1` | Pig placement into Toon deck. |
| `136..144` | `ACT_RACCOON_PILE_START_V4` | `8` | Raccoon step-1: select relative seat's dismissed pile. |
| `144..146` | `ACT_HORSE_KEEP_V4` / `DISCARD` | `2` | Horse market cycle (`144` = keep, `145` = discard). |
| `146` | `ACT_PASS_V4` | `1` | Pass / Skip. |

---

## 5. Neural Network Architecture (`FTN2` → `FTN3` → `FTN4`)

`WasmNet::from_bytes` auto-detects `FTN4` by checking the 4-byte magic prefix `b"FTN4"`, falling back to legacy `FTN2`/`FTN3` (`crates/fliptoons-core/src/nn.rs`).

| Generation | Magic / Header | Key Architecture Milestones | Exact Params |
| :--- | :---: | :--- | :---: |
| **`FTN2`** | `b"FTN2"` / `32 B` | `D_SEAT=64`, `ATTN_HEADS=2`, `D_TRUNK=192`, `D_V=64`. Single decision value head. | `326,090` |
| **`FTN3`** | `b"FTN3"` / `32 B` | `V3_D_TOK=64`, `V3_ATTN_HEADS=4`, `V3_ATTN_LAYERS=2`, `V3_FFN_DIM=128`, `V3_D_TRUNK=256`, `V3_RES_BLOCKS=3`, `V3_NUM_TOKENS=13` (8 seats + 5 market). Added pre-Flip `V_after` head. | `694,090` |
| **`FTN4` (Base v0)** | `b"FTN4"` / `64 B` | Adds `CardEmbed` + PMA-1, 7-slot market (`MAX_TOKS_V4=15`), `DeckSummary` (`R²=0.9948`), FiLM conditioning, 147-action factored policy. | `879,856` |
| **`FTN4` (Base v1)** | `b"FTN4"` / `64 B` | Adds 3-mode × 32-bin Horizon-Mixture PMF head (`arch_variant=1`). **Shipping WASM weights.** | `886,867` |
| **`FTN4` (Large v1)** | `b"FTN4"` / `64 B` | Scaled width/depth (`d_card=64, d_tok=96, 3L/6H, ffn=256, d_trunk=384, 6 res blocks, d_v=96`). | `2,651,779` |

### 5.1 `PolicyValueNetV4` Topology (`nn_v4.rs`)

1. **Card Embedding + PMA-1 Pooling:** Learned card embeddings (`[60, d_card]`) + count embeddings (`[4, d_card]`) + pooling query (`[d_card]`) summarize each seat's 4 zones and the unseen deck (`[5 * d_card]`).
2. **Seat & Market Tokenization:**
   - Seat tokens: `[5 * d_card + 32]` (`SEAT_IN_DIM = 272` on Base) → Linear → LN → Linear → LN + learned seat-order embedding (`[8, d_tok]`).
   - Market tokens: `[d_card + 16]` (`MKT_IN_DIM = 64` on Base) → Linear → LN → Linear → LN + learned slot-order embedding (`[7, d_tok]`).
3. **Self-Attention Encoder:** `attn_layers` pre-norm multi-head self-attention (`d_head = d_tok / attn_heads`, `16` on both Base and Large) + FFN (`ffn_dim`) over up to `MAX_TOKS_V4 = 15` tokens.
4. **FiLM-Conditioned ResMLP Trunk:** Concatenates `[5 * d_tok + d_card + 48]` (`TRUNK_IN_DIM = 416` on Base) → Linear(`d_trunk`). A 2-layer FiLM MLP (`MODE_DIM = 8` mode flags indexed by `MODE_FILM_INDICES = [1, 2, 3, 4, 6, 8, 9, 10]`, `FILM_HID = 16`) produces `(gamma, beta)` (`2 * d_trunk`) modulation. Followed by `res_blocks` LayerNorm residual blocks + final LayerNorm.
5. **Dual Value Heads & Subphase-Gated Policy Heads:**
   - **`V_dec` head:** Combines seat-token projection (`d_tok → d_v`) and trunk projection (`d_trunk → d_v`) → scalar win-probability logit (`d_v → 1`).
   - **`V_after` head:** Same dual readout. Under `arch_variant = 1` (`FTN4_ARCH_PMF_MIXTURE`), additionally emits:
     - 3-mode × 32-bin Fame PMF mixture (`V_AFTER_PMF_MODES = 3`, `V_AFTER_PMF_BINS = 32`, `V_AFTER_PMF_OUT = 96`, covering `[0..62]` at bin width `2.0`).
     - Mode mixture logits (`d_trunk → 3`).
   - **Factored Policy Heads (`147` outputs):** Separate lightweight heads score only the active subphase's legal slice (inactive logits clamped to `INACTIVE_LOGIT = -1.0e9`): market hire (`0..7`), Crow hire (`0..7`), grid dismiss (`7..67`, augmented with `obs_dismiss` `[60 × 4]`), Raccoon card (`67..127`), Pig placement (`127..136`), Raccoon pile (`136..144`), Horse keep/discard (`144..146`), and Pass (`146`).

### 5.2 `FTN4` 64-Byte Binary Container & CRC-32

Little-endian `f16` payload preceded by `FTN4_HEADER_BYTES = 64`:

| Byte Offset | Type | Field |
| :---: | :---: | :--- |
| `0..4` | `[u8; 4]` | Magic `b"FTN4"` |
| `4..8` | `u32` | Format version (`FTN4_VERSION = 1`) |
| `8..12` | `u32` | `arch_variant` (`0` = Standard, `1` = PMF Mixture) |
| `12..16` | `u32` | `quant_dtype` (`0` = `f16`) |
| `16..20` | `u32` | `CARD_BINS_V4` (`60`) |
| `20..24` | `u32` | `MARKET_SLOTS_V4` (`7`) |
| `24..28` | `u32` | `NUM_ACTIONS_V4` (`147`) |
| `28..32` | `u32` | `d_card` |
| `32..36` | `u32` | `d_tok` |
| `36..40` | `u32` | `(attn_layers << 16) \| attn_heads` |
| `40..44` | `u32` | `ffn_dim` |
| `44..48` | `u32` | `d_trunk` |
| `48..52` | `u32` | `(res_blocks << 16) \| d_v` |
| `52..56` | `u32` | `(F_SEAT_SCALARS_V4 << 16) \| (F_MKT_SCALARS_V4 << 8) \| F_GLOBAL_SCALARS_V4` |
| `56..60` | `u32` | `num_params` |
| `60..64` | `u32` | IEEE 802.3 CRC-32 over bytes `64..` (`0` skips check) |

`PolicyValueNetV4::from_bytes` verifies header dimensions, `expected_param_count`, exact byte length (`64 + 2 * num_params`), and payload CRC-32 before unpacking weights.

| Config | `d_card` | `d_tok` | Attn (`L`/`H`) | `ffn_dim` | `d_trunk` | `res_blocks` | `d_v` | `arch_variant` | Params | File Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ftn4Config::base()` | 48 | 64 | 2 / 4 | 128 | 256 | 4 | 64 | `0` (Standard) | `879,856` | `1,759,776 B` (1.76 MB) |
| `Ftn4Config::base()` | 48 | 64 | 2 / 4 | 128 | 256 | 4 | 64 | `1` (PMF Mixture) | `886,867` | `1,773,798 B` (1.77 MB) |
| `Ftn4Config::large()` | 64 | 96 | 3 / 6 | 256 | 384 | 6 | 96 | `1` (PMF Mixture) | `2,651,779` | `5,303,622 B` (5.30 MB) |

### 5.3 `wasm32` SIMD128 Acceleration

`Ftn4Config::validate()` enforces that `d_card`, `d_tok`, `ffn_dim`, `d_trunk`, and `d_v` are positive multiples of `4`, and `d_tok % attn_heads == 0`. Under `#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]`, `LinearV4::forward_batch_f32x4` executes an explicit `2-out × 4-batch` tiled `f32x4` GEMM using `core::arch::wasm32::*` intrinsics. Pre-allocated `NnScratchV4` buffers (`DEFAULT_SCRATCH_MAX_B = 64`) eliminate per-evaluation heap allocations during search.

---

## 6. Regime-Split Anytime Search (`search_v3.rs` & `search_mcts.rs`)

### 6.1 Execution Stages & Three Regimes

`SearchSessionV3` executes in two progressive phases:

1. **Fast Pass (`SearchV3Phase::Fast`):** Evaluates legal root candidates with a batched NN pass and baseline CRN rollouts (`fast_worlds`, `fast_budget_ms`, `FAST_WORLDS_PER_UNIT = 4`), emitting an immediate UI snapshot as soon as the Fast Pass completes.
2. **Deep Refinement (`SearchV3Phase::Deep`):** Streams incremental progress (`DEEP_WORLDS_PER_UNIT = 2`, `PUCT_INIT_WORLDS_PER_UNIT = 4`). When `regime_split = true`, dispatches into one of three regimes:
   - **Regime 1 — Early Rounds (`round < deep_min_round` and `p_any_triggers_30 < trigger_p30_thresh`, default `0.15`):** Bounded current-round search over top `regime1_max_cands = 6` candidates across `regime1_worlds` with `regime1_opp_branch = 3`.
   - **Regime 2 — Mid/Late Game (`round >= deep_min_round` or `p_any_triggers_30 >= 0.15`):**
     - **2P Flat Two-Round Rollouts (`DeepAlgo::TwoRound`):** Evaluates candidates across determinized CRN worlds crossing into round `R + 1`.
     - **World-Coupled Max-N PUCT (`DeepAlgo::Puct`, `PuctEnsemble`):** Maintains one `MctsTree` per `(candidate, world)` pair and executes lockstep simulations (`MAX_NN_BATCH = 64` leaf batching, `MAX_SELECT_DEPTH = 128`, `PUCT_FINAL_LEAF_MC_FLIPS = 128`).
       - **`select_top_b_actions`:** Retains top `B = 4` legal actions on standard market turns (`B = 6` in Final Market or special subphases), while unconditionally keeping `Pass` and high-leverage market hires (`Crow`, `Raccoon`, `Pig`) when legal, then renormalizing priors (floor `1e-5`).
       - **`root_q_hero`:** Concentrates on top-visited root children with `visits >= 2/3 * max_visits` using quadratic visit weights (`visits²`) so exploratory low-visit edges do not bias the final value estimate.
   - **Regime 3 — Final Market (`is_final_market_turn`):**
     - **0 opponents left to act:** Exact permutation PMF dynamic programming when `unique_perms <= 1_024` (`EXACT_PERM_LIMIT`), else CRN priority-key Monte Carlo flips (`FAST_FINAL_MC_FLIPS = 256`, escalating via `DEEP_FINAL_MC_STAGES = [1_024, 4_096]`), combined via `solve_independent_tie_dp` with Critic's Choice (`+3`) and tiebreakers.
     - **Opponents still to act:** Bounded current-round Max-N search across `final_opp_worlds`.

### 6.2 Fixed-Baseline Control Variate

To suppress rollout variance while anchoring on the low-variance pre-Flip network estimate, `search_v3.rs` applies a shrinkage control variate (`cv_fixed = true`, `m0_crn = 8.0`) over $w$ deep CRN worlds:

$$\hat{V} = \bar{V}_{\text{after}} + \frac{w}{w + m_0} \cdot \frac{1}{w} \sum_{i=1}^{w} \left(S_i - V_{\text{dec}, i}\right)$$

where $S_i$ is the deep rollout return for world $i$. Paired differences $(S_i - V_{\text{dec}, i})$ isolate the search surplus inside each shared world.

### 6.3 Search Preset Matrix (`search_v3.rs` & `fliptoons-wasm`)

All presets are exposed through `preset_v3_config(name)` in `crates/fliptoons-wasm/src/lib.rs`:

| Preset | `max_budget_ms` | `deep_min_round` | `fast_worlds` | Regime 1 `W` | 2P Regime 2 | 3P Regime 2 | 4P Regime 2 | `final_opp_worlds` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `regime-r4-hybrid-deep` *(shipping Deep)* | `120,000` | `4` | `32` | `32` | 2R `W=96` | PUCT `W=96, s=64` | PUCT `W=48, s=16` | `96` |
| `regime-r4-teacher-max` | `120,000` | `3` | `32` | `48` | PUCT `W=96, s=64` | PUCT `W=96, s=64` | PUCT `W=64, s=32` | `96` |
| `regime-r4-puct-all` | `120,000` | `4` | `32` | `32` | PUCT `W=64, s=48` | PUCT `W=64, s=48` | PUCT `W=64, s=24` | `64` |
| `regime-r4-hybrid-max` | `15,000` | `4` | `32` | `32` | 2R `W=96` | PUCT `W=64, s=48` | PUCT `W=48, s=16` | `64` |
| `regime-r4-hybrid` | `15,000` | `4` | `24` | `24` | 2R `W=64` | PUCT `W=48, s=48` | 2R `W=64` | `48` |
| `regime-r4-2r-w96` | `15,000` | `4` | `32` | `32` | 2R `W=96` | 2R `W=96` | 2R `W=96` | `64` |
| `regime-r4-2r-w64` | `14,000` | `4` | `24` | `24` | 2R `W=64` | 2R `W=64` | 2R `W=64` | `48` |
| `regime-r4-puct-w64-s48` | `15,000` | `4` | `24` | `24` | 2R `W=64` | PUCT `W=64, s=48` | PUCT `W=64, s=48` | `48` |
| `regime-r4-w64` | `2,500` | `4` | `16` | `16` | 2R `W=64` | PUCT `W=48, s=16` | PUCT `W=48, s=16` | `32` |
| `regime-r4-w48` | `2,500` | `4` | `16` | `16` | 2R `W=48` | PUCT `W=32, s=16` | PUCT `W=32, s=16` | `32` |
| `regime-r3-w48` | `2,500` | `3` | `16` | `16` | 2R `W=48` | PUCT `W=32, s=16` | PUCT `W=32, s=16` | `32` |
| `fast` / `mid` / `deep` *(legacy)* | `400` / `2.5k` / `15k` | — | `24` / `16` / `24` | — | `max_deep_worlds`: `0` / `64` / `256` | — | — | — |

---

## 7. WASM Chunked Session API & MV3 Extension

### 7.1 Chunked Session API (`crates/fliptoons-wasm/src/lib.rs`)

Long-running searches are stored in a `thread_local!` map (`SESSIONS: HashMap<u32, ActiveSearchSession>`) so JavaScript can yield and preempt cleanly:

- `search_start(state_json, config_json) -> u32`: Parses `AdvisorStateInput` and preset config, builds `GameState`, instantiates `SearchSessionV3`, returns monotonic `session_id`.
- `search_step(session_id, slice_ms) -> String`: Advances the session up to `slice_ms`, returning `{ done, phase, progress, data? }`.
- `search_cancel(session_id)`: Immediately drops the session from `SESSIONS`.

`extension/worker.js` drives `search_step` with `CHUNK_SLICE_MS = 40`, `DEFAULT_FAST_BUDGET_MS = 350`, `FALLBACK_SEARCH_BUDGET_MS = 350`, and throttles outbound snapshot messages to `PROGRESS_EMIT_INTERVAL_MS = 200`, yielding via `setTimeout` between slices so `{ type: "cancel" }` or new `{ type: "advise" }` requests preempt immediately without leaking WASM memory.

### 7.2 Extension Lifecycle, Controls & Overlay Stabilization

- **Manifest (`extension/manifest.json`):** `manifest_version: 3`, `version: "0.3.0"`, Firefox gecko config (`id: "fliptoons-advisor@miles2542.local"`, `strict_min_version: "109.0"`, `data_collection_permissions.required: ["none"]`), CSP `script-src 'self' 'wasm-unsafe-eval'; object-src 'self'`, and sole permission `downloads` (used by `background.js` for user-initiated `download_debug_json` exports).
- **`extension/advisor_controller.js`:**
  - Persists settings under `ft_advisor_settings_v1` (`opponentTurns: "outlook" | "best" | "autofold"`, `boardHighlights: true`, `deepSearch: true`, `deepBudgetMs: 120000`, `followSeat: null`).
  - **Clock guard:** `CLOCK_PRESSURE_THRESHOLD_SEC = 10` suppresses deep escalation when the player's clock falls below 10 s.
  - **Plan A / Plan B materiality gating:** Deeper search lines are staged as Plan B and only promoted if they exceed `MATERIALITY_WIN_PP = 2.0` (win probability) or `MATERIALITY_FLIP_EV = 2.0` (flip EV), avoiding churn on saturated positions (`SATURATED_WIN_LOW = 0.05`, `SATURATED_WIN_HIGH = 0.95`).
  - **Mid-turn `Deep search: On | Off`:** Cancels any active worker session immediately; switching **Off** retains the settled Plan A, while switching **On** (outside the 10 s clock guard) starts a fresh `regime-r4-hybrid-deep` session.
- **`extension/board_overlay.js`:**
  - Renders non-interactive (`pointer-events: none`) double-ring card frames and top-edge `20×20 px` badges inside an isolated Shadow DOM host (`#ft-board-overlay-host`, `BASE_Z_INDEX = 9500`, `MODAL_Z_FLOOR = 10050`).
  - Stabilizes against BGA card animations and layout shifts using `VELOCITY_THRESHOLD_PX = 2`, `VELOCITY_CAP_MS = 600`, `STABLE_EPSILON_PX = 1`, `STABLE_FRAMES_REQUIRED = 2`, and `SETTLE_TIMEOUT_MS = 800`.
- **`extension/state_tracker.js`:**
  - `mapStateToPhaseSubphase` translates BGA's generic `playerPerformAction` / `playerTurn` wrapper via `stateObj.args.action.{type, source, actionArgs}` (`CrowAction`, `DismissAction` with `SKUNK`/`BUTTERFLY`/`ALLIGATOR`, `RaccoonAction`, `HorseAction`, `PigAction`) into exact engine `(phase, subphase)` tuples.

### 7.3 Verification Gates (`tools/`)

- **`tools/extension_safety_check.py`:** Comment-stripping JS lexer (respects `'`, `"`, and template literals) auditing `extension/` against:
  - BGA action callers (`bgaPerformAction`, `.performAction(`, `ajaxcall`, `dojo.xhr*`) and action endpoints (`actPerformAction`, `actConfirmActions`, `actUndoLast`, `actRestartTurn`, `actPass`).
  - Outbound network APIs (`XMLHttpRequest`, `WebSocket`, `sendBeacon`, HTTP `POST`/`PUT`/`DELETE`/`PATCH`, external/relative `fetch`).
  - Synthetic DOM triggers (`.click()`, `.submit()`, `.requestSubmit()`, `.dispatchEvent()`) and `SharedArrayBuffer`.
  - Dynamic `fetch()` is forbidden outside `extension/worker.js` and `extension/wasm/fliptoons_wasm.js`.
  - Validates `manifest_version == 3`, `browser_specific_settings.gecko.id`, and enforces `MAX_BUNDLE_BYTES = 12 * 1024 * 1024` (12 MB ceiling).
- **`tools/test_extension_e2e.js`:** Node 18 fixture replay loading `extension/state_tracker.js` and `extension/wasm/fliptoons_wasm_bg.wasm` directly. Replays every Market turn across `fixtures/games/*.json` and asserts `0` parse errors, `0` panics, `simd128 === true`, `100%` legal recommendations, `advise_instant < 20 ms`, and `advise_search < 500 ms`.
- **`fliptoons-cli parity`:** Replays captured BGA game fixtures and verifies exact agreement on `fameChecked`, `iconFame` (spendable Fame), `criticsChoice`, `finalFlip`, `marketSort`, `legalActions`, and `undo`.
