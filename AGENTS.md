# fliptoons-bot

Solo project (Miles, `miles2542`). Goal: build a portable, zero-GPU, read-only Board Game Arena (BGA) advisor/bot for FlipToons that plays at superhuman expected value across 2, 3, and 4+ players (Season 1, Season 2, and combined). Read-only Fair Play invariant: the extension/userscript observes state and displays advice only; it never clicks, submits forms, or POSTs BGA game actions.

## Constraints & Architecture Invariants

- **Zero-GPU portable runtime:** Ship as a single self-contained browser extension (or single `.user.js` with embedded WASM) requiring no GPU, no Python runtime, and no localhost server on a regular laptop. Bundle target `< 2 MB`, per-turn WASM inference `< 500 ms` single-threaded.
- **No `SharedArrayBuffer`:** BGA does not serve `COOP`/`COEP` headers; target single-threaded `wasm32-unknown-unknown` + SIMD128 in a Web Worker.
- **Core portability boundary:** `crates/fliptoons-core` must stay free of OS, filesystem, and threading dependencies so identical game rules, pure-Rust neural forward pass, and Expectimax search compile natively (multi-threaded in `fliptoons-py` / `fliptoons-cli`) and to `wasm32`.
- **Variable player count from Day 1:** Never hardcode 2-player assumptions into state tensors, opponent encoders, or reward scaling ($r_i = N \cdot p_i - 1$).
- **Deterministic split RNG:** Keep market RNG and per-round flip RNG as independent `u64`-seeded streams to support Common Random Numbers (CRN) paired-seed evaluation.
- **DOM-first BGA parsing:** BGA's `gamedatas` lags live state (and `notif_cardStacked` compresses card objects in place). Cross-check live DOM/stock managers and maintain card metadata by ID.

## Coding, Verification & Repo Hygiene

Extends Gemini Web's global preferences with coding-specific standards:

- **Smallest footprint, zero bloat:** Solve the real constraint with the smallest model that makes correct behavior unsurprising. Keep complexity at boundaries (BGA adapters, FFI, serialization); keep core rules and search clean. Never add unsolicited refactors, linters, formatters, or extra dependencies.
- **Verify before assuming:** Inspect live code, fixtures, and runtime structures before writing code. Never guess card IDs, notification payloads, or BGA DOM selectors.
- **Relentless verification at the highest affected layer:** Never claim a task is complete until verified against real execution — unit tests for pure logic, BGA fixture replay parity for engine changes, paired-seed CRN tournaments for bot strength, and static safety/metadata checks for browser scripts. Confirm tests actually exercise the target path and cannot pass vacuously (no zero-match runs, empty fixtures, or unexecuted assertions). Test contracts and invariants, not brittle implementation details.
- **Fix root causes, not symptoms:** When a command or test fails, inspect the underlying state before retrying; never loop on cosmetic tweaks. Audit adjacent call sites to prevent desync.
- **Comments & documentation:** Default to no comments. Add one (1–4 lines max) only for a non-obvious invariant, BGA quirk, or constraint the code cannot express. Never add new public markdown docs unless explicitly requested; update existing docs only when code makes them factually wrong.
- **Scratch & commit hygiene:** Keep all plans, research notes, handoff briefs, and temporary scripts inside `.scratch/` (excluded via `.git/info/exclude`, never `.gitignore`). Never leak internal orchestration tokens (wave/phase/task IDs, agent notes) into code, comments, commit messages, or public docs. Use atomic, scoped, plain-language commits (`fix(core): ...`) and stage explicit file paths. Destructive git commands (`reset --hard`, `clean -fd`, `restore .`, branch deletes) require explicit user approval.

## Environment & Tooling (Shared Linux Container)

- **Persistent path:** `/home/spark/repos/fliptoons-bot` persists across Gemini Web sessions.
- **Installed CLI:** `/home/spark/bin/rg`, `/home/spark/bin/fd`, `git`, `jq`, `node` (v18), `python3` (3.11). Rust (`1.100.1` + `wasm32-unknown-unknown`) is persisted in `/home/spark/.cargo` and `/home/spark/.rustup`. Prepend `export CARGO_HOME="$HOME/.cargo" RUSTUP_HOME="$HOME/.rustup" PATH="$HOME/.cargo/bin:$HOME/bin:$PATH"` before invoking `cargo`, `rustc`, `rg`, or `fd`.
- **Cloud compute CLIs (authenticated in `/home/spark`):** `/home/spark/bin/colab` (`google-colab-cli 0.8.1`, OAuth2 token persisted via `keyrings.alt`) and `/home/spark/.venv/bin/kaggle` (`Kaggle CLI 2.2.5`, token in `/home/spark/.kaggle/access_token`). Always stop Colab sessions (`colab stop -s <name>`) on completion to avoid burning CU.
- **Network:** HTTPS-only egress; external HTTP requests in shell scripts must set a standard `User-Agent`.

## Where Code Lives

- `crates/fliptoons-core/`: Pure-Rust rules engine (zero external deps, `wasm32`-clean, 3.43M Flips/sec).
- `crates/fliptoons-cli/`: Parity replay (`parity`) and Flip throughput benchmark (`bench-flip`).
- `crates/fliptoons-py/`: Multi-threaded zero-copy PyO3 `VecEnv` (~510k steps/sec) installed in `/home/spark/.venv`.
- `training/`: v2 PyTorch Maskable PPO (`train_ppo.py`), `model.py`, `FTN2` `f16` exporter (`export_weights.py`), cloud/local runner (`run_cloud.sh`), and `training/tests/`.
- `crates/fliptoons-wasm/`: SIMD128 `wasm32` advisor crate embedding `weights/default.bin` (~1.26 MB built).
- `extension/`: Self-contained MV3 Firefox/Chrome read-only BGA advisor extension (Web Worker + WASM + DOM/notif tracker + overlay).
- `tools/extension_safety_check.py` & `tools/test_extension_e2e.js`: Static Fair Play verifier and Node 18 WASM E2E fixture replay test.
- `tools/bga_fliptoons_capture.user.js`: Read-only ScriptCat userscript for lossless BGA gameplay capture (`v0.2.0`). Static check: `node skills/scriptcat-userscript/scripts/check.mjs tools/bga_fliptoons_capture.user.js`.
- `fixtures/catalog/`: Structured card catalogs (`cards_s1.json`, `cards_s2.json`) and `tools/validate_catalog.py` validator.
- `fixtures/games/`: Real completed BGA gameplay captures (`fliptoons_play_table_960577811.json`, `fliptoons_play_table_960578538.json` — both 2P Season 2).
- `fixtures/probes/`: BGA client JS & DOM/gamedatas probes (`fliptoons_probe_tutorial_701920431.json` — includes Season 1 tutorial `gamedatas` and full `fliptoons.js`).
- `skills/`: Repo-local skills (`scriptcat-userscript`, `sctl`, `hck-orchestrate`, `hck-fleet`, `hck-repo-agents-md`, `hck-writing-for-agents`).

## Child-Agent Orchestration & Handoff Protocol

Miles acts as co-overseer and meat proxy between the parent orchestrator session and child sessions sharing `/home/spark/repos/fliptoons-bot`.

- **Always read this file first**, then open only the context pointers relevant to your assigned ticket.
- **Write durable outputs to disk:** Put detailed investigation reports, parity diffs, or benchmark tables in `.scratch/handoffs/<ticket-slug>.md` instead of pasting walls of text into chat.
- **Return a tight proxy-ready summary:** End every child session with a concise report citing (1) exact files created/modified and commit SHA (if committed), (2) verification commands run and measured results (pass counts, parity %, timings, Elo/win-rate), (3) pointer to `.scratch/handoffs/<ticket-slug>.md` for details, and (4) any blockers, rule ambiguities, or adjacent bugs spotted.

## Context Pointers

- **Project goals, compute budget, rejected approaches:** `.scratch/project-brief.md` (read before proposing architecture or training changes).
- **Verified base rules, FAQ invariants, state/action/NN/search spec:** `.scratch/full-spec.md` (read before implementing `fliptoons-core`, `fliptoons-py`, or `fliptoons-wasm`).
- **Official rulebook PDF (base game):** `.scratch/FlipToons.pdf` (check when resolving any Season 1 rule ambiguity).
- **Userscript authoring & static checks:** `skills/scriptcat-userscript/SKILL.md` (read before editing any `.user.js` file).
- **Writing agent-facing docs or delegation briefs:** `skills/hck-writing-for-agents/SKILL.md`.
- **Orchestration workflow & model calibration:** `skills/hck-orchestrate/SKILL.md` and `skills/hck-fleet/SKILL.md` (orchestrator sessions only; adapted here to meat-proxied Gemini Web sessions sharing `/home/spark/repos/fliptoons-bot`).
- **Frozen v2 RL & Search architecture spec (Branch A 85-action, 290k SeatSelfAttn+ResMLP, V_vec, 1D PMF DP, Gumbel-CRN Expectimax):** `.scratch/rl-v2-spec.md` (authoritative for Tickets 4 & 5; supersedes `.scratch/full-spec.md` §3–§6).
- **Work breakdown & active ticket tracker:** `.scratch/roadmap.md` (read for current milestone, ticket dependencies, and acceptance thresholds).
