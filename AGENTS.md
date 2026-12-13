# fliptoons-bot

Solo project (`miles2542/FlipToons-bot`). Builds a portable, zero-GPU, read-only Board Game Arena (BGA) advisor for FlipToons playing at superhuman expected value across 2, 3, and 4+ players in Season 1, Season 2, and Combined S1+S2 (60/60 card catalog). Read-only Fair Play invariant: the extension and userscripts observe state and display advice only; they never click DOM elements, submit forms, dispatch synthetic events, or POST BGA game actions.

## Constraints & Invariants

- **Zero-GPU local runtime:** Ship as a self-contained Chrome/Firefox MV3 extension (`extension/`) or bundled ScriptCat userscript (`tools/build_userscript.py`) running single-threaded `wasm32-unknown-unknown` + SIMD128 in a Web Worker. No `SharedArrayBuffer` (BGA omits `COOP`/`COEP` headers), no GPU, no Python runtime, and no localhost server.
- **Model sizing & search budget:** Size models for maximum Elo ceiling rather than artificial file-size caps, and target progressive Fast -> Mid -> Deep anytime search up to ~13-15 s per turn via chunked, abortable worker slices (`search_start`/`search_step`/`search_cancel`). Note that `tools/extension_safety_check.py` still enforces `MAX_BUNDLE_BYTES = 2 MB` for the current embedded `FTN2` bundle until the extension upgrades to `FTN4`.
- **Locked WASM inference kernel:** Use `f32x4` SIMD128 with reusable `NnScratch` (`NnScratchV4` in `nn_v4.rs`). `W8A16` quantization is rejected due to weak speedup and value-head error.
- **Core portability boundary:** Keep `crates/fliptoons-core` at zero external dependencies and free of OS, filesystem, and threading calls so identical rules, neural forward pass, and search compile natively (`fliptoons-cli`, `fliptoons-py`) and to `wasm32`.
- **Multi-mode & variable player count:** Support 2P/3P/4P+ and all three game modes (Season 1, Season 2, Combined S1+S2 with `MAX_MARKET_SLOTS = 7` at `[3,3,4,7,10,15,15]` vs 5 slots at `[3,4,7,10,15]`) with zero-sum reward scaling $r_i = N \cdot p_i - 1$. Avoid hardcoded 2-player or 5-slot assumptions in encoders, search, or training.
- **Deterministic split RNG:** Keep market RNG and per-round flip RNG as independent `u64`-seeded `Xoshiro256PlusPlus` streams to enable Common Random Numbers (CRN) paired-seed evaluation.
- **DOM-first BGA parsing & read-only live testing:** BGA `gamedatas` lags live state and `notif_cardStacked` mutates card objects in place; cross-check live DOM/stock managers and index card metadata by ID. Live BGA testing (including dedicated `chrome-bga-profile`) is strictly read-only (tutorial, spectate, replay harvesting, ranking) and never plays against humans.

## How It Works

- **Engine & analytical features (`fliptoons-core`):** Pure-Rust 60-card registry (`CardId` 0..29 Season 1, 30..59 Season 2), deterministic flip/grid scorer, and $O(D)$ closed-form `DeckSummary` (`deck_summary.rs`) feeding `FTN4` observations (`rl_v4.rs`, 147 actions).
- **Neural stack (`FTN4` active, `FTN2`/`FTN3` legacy):** `FTN4` (`nn_v4.rs` + `training/model_v4.py`, `879,856` standard / `886,867` `K=3` horizon-mixture `f16` params with FiLM mode conditioning) trains via multi-mode Maskable PPO (`training/train_ppo_v4.py` + `VecEnvV4`) and exports `f16` weights (`export_weights_v4.py`) parity-tested against Rust. Legacy `FTN2`/`FTN3` (`rl.rs`, `nn.rs`) remain for the currently embedded WASM weights and `search_v3.rs`.
- **Search (`search_v3.rs`, `search_mcts.rs`, `solver.rs`):** Anytime search combining full-turn hero branching, CRN `V_after` control variates, Regime-Split presets (`regime-r4-w48`, `regime-r4-w64`, `regime-r3-w48`), World-Coupled Ensemble Max-N PUCT (`search_mcts.rs`), and an exact/MC Final-Market PMF DP solver.
- **Extension (`extension/` + `fliptoons-wasm`):** `page_hook.js` and `state_tracker.js` observe BGA state/notifications, `content_bridge.js` and `advisor_controller.js` drive chunked `worker.js` WASM sessions, and `board_overlay.js` and `advisor_panel.js` render read-only recommendations.

## Where Code Lives

- `crates/fliptoons-core/src/`: Rules (`card.rs`, `state.rs`, `flip.rs`, `grid.rs`, `deck.rs`, `rng.rs`), closed-form `deck_summary.rs`, `FTN4` (`rl_v4.rs`, `nn_v4.rs`), legacy `FTN2`/`FTN3` (`rl.rs`, `nn.rs`), and search (`search.rs`, `search_v3.rs`, `search_mcts.rs`, `solver.rs`).
- `crates/fliptoons-cli/src/`: `parity`, `bench-flip`, CRN `bench` (Wilson Elo CIs, regime-split presets), `analyze-replays`, `solve`, `fuzz`, and diagnostics (`diag-disagree`, `diag-b2`, `diag-b5`, `diag-f1`, `diag-f3`, `diag-f6`).
- `crates/fliptoons-py/src/`: Rayon-parallel zero-copy PyO3 environments (`lib.rs` legacy `VecEnv`; `vec_env_v4.rs` 147-action multi-mode `VecEnvV4`).
- `crates/fliptoons-wasm/src/`: `wasm-bindgen` (`=0.2.130`) bridge exposing chunked `search_start`/`search_step`/`search_cancel` and embedding `weights/default.bin`.
- `training/`: Active `FTN4` pipeline (`model_v4.py`, `train_ppo_v4.py`, `export_weights_v4.py`), legacy `v2`/`v3` (`model*.py`, `train_ppo*.py`, `reanalyze_v3.py`, `export_weights.py`), `run_cloud.sh`, and `training/tests/`.
- `extension/`: Self-contained MV3 Chrome/Firefox read-only advisor (`v0.2.0`) and generated `extension/wasm/` bindings.
- `tools/`: Fair Play & bundle audit (`extension_safety_check.py`), Node E2E fixture replay (`test_extension_e2e.js`), userscript/zip packager (`build_userscript.py`), lossless BGA capture userscript (`bga_fliptoons_capture.user.js`, `v0.4.1`), and `validate_catalog.py`.
- `fixtures/`: Verified 60/60 card catalogs (`catalog/cards_s1.json`, `cards_s2.json`), real BGA game captures (`games/`), and BGA client/DOM probe (`probes/`).
- `skills/`: Repo-local skills (`scriptcat-userscript`, `sctl`, `hck-orchestrate`, `hck-fleet`, `hck-repo-agents-md`, `hck-writing-for-agents`).

## Build, Test & Verify

- Rust workspace tests (skipping PyO3 crate): `cargo test -p fliptoons-core -p fliptoons-cli -p fliptoons-wasm`
- SIMD128 WASM build and glue (`wasm-bindgen-cli` must match `Cargo.lock` `0.2.130`):
  `RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown -p fliptoons-wasm && wasm-bindgen target/wasm32-unknown-unknown/release/fliptoons_wasm.wasm --out-dir extension/wasm --target no-modules --no-typescript`
- Extension and userscript gates: `python3 tools/extension_safety_check.py`, `node tools/test_extension_e2e.js`, and `node skills/scriptcat-userscript/scripts/check.mjs tools/bga_fliptoons_capture.user.js`
- Training and catalog checks: `pytest training/tests/` (includes PyTorch-vs-Rust `FTN4` parity) and `python3 tools/validate_catalog.py`
- Match verification to the affected layer: run BGA replay parity (`fliptoons-cli parity` / `analyze-replays`) for engine rule changes, CRN paired-seed tournaments (`fliptoons-cli bench`) for bot or search strength claims, and the static Fair Play plus E2E checks above for extension or userscript edits.

## Context Pointers

- `README.md` — open for end-user installation steps and release artifact layout.
- `.github/workflows/ci.yml` — open to verify CI Rust/Node/Python versions, `wasm-bindgen-cli` pin, and required gates.
- `skills/scriptcat-userscript/SKILL.md` — read before editing any `.user.js` file.
- `skills/sctl/SKILL.md` — read before running browser, CDP, or ScriptCat inspection via `sctl`.
- `skills/hck-writing-for-agents/SKILL.md` and `skills/hck-repo-agents-md/SKILL.md` — read before revising `AGENTS.md`, skills, or delegation briefs.
- `skills/hck-orchestrate/SKILL.md` and `skills/hck-fleet/SKILL.md` — read in orchestrator sessions before delegating multi-agent work.
