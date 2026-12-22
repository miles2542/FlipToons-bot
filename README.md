![FlipToons BGA Advisor](assets/og-card.png)

# FlipToons BGA Advisor

A lightweight browser extension that offers move suggestions while you play **FlipToons** on Board Game Arena (BGA). It runs an 887K-parameter neural network and anytime search engine directly in your browser using WebAssembly (SIMD128)—no server, no Python setup, no GPU, and nothing to configure.

## What It Does

- **Supports every FlipToons mode:** Season 1, Season 2, and Combined (2P, 3P, and 4P+).
- **Instant suggestions + optional Deep Search:** You get an immediate recommendation the moment it is your turn, plus a **Deep search: On | Off** toggle that streams progressively refined multi-step plans while you think.
- **Exact endgame math:** Switches automatically to an exact Final-Market-Turn solver when the end of the game is triggered, weighing tie-breaks and remaining opponent turns.
- **Runs 100% locally:** The entire rules engine, neural network weights (`~1.77 MB` embedded in WASM), and search logic live inside a single self-contained Web Worker inside the extension.

## Installing the Extension

### Firefox (Recommended)

- **Firefox Add-ons (AMO):** Install directly from the FlipToons BGA Advisor listing on `addons.mozilla.org` once published, or use the signed `.xpi` link provided in the release notes.
- **Temporary local install:** Open `about:debugging#/runtime/this-firefox`, click **Load Temporary Add-on…**, and select `extension/manifest.json` (or the release `.zip` directly).

### Chrome, Chromium, and Edge

1. Download `fliptoons-bga-advisor-v0.3.0.zip` from the repository's **Releases** page and verify its checksum against `SHA256SUMS.txt`.
2. Extract the archive to a folder you will keep.
3. Open `chrome://extensions` (or `edge://extensions`), enable **Developer mode**, click **Load unpacked**, and select the extracted folder (or `extension/` when building from source).

Once installed, open any FlipToons table or tutorial on `boardgamearena.com` and the advisor overlay will attach automatically.

## How It Works

Under the hood, the extension combines three pieces written in Rust and compiled to `wasm32` with SIMD128:

1. **A faithful FlipToons rules engine** (`crates/fliptoons-core`) covering all 60 Season 1 and Season 2 cards, verified at **99.74%** exact legal-action parity across 68 real high-Elo BGA replays (`100.00%` on Pure Season 2).
2. **A compact policy/value neural network** (`FTN4`, `886,867` parameters stored in `f16` inside the WASM binary). It evaluates board states, estimates win probabilities before and after card flips, and summarizes deck odds in closed form so it stays fast on a regular CPU.
3. **Regime-split anytime search** (`regime-r4-hybrid-deep`), pairing neural evaluations with multi-world rollouts (`TwoRound` in 2P/4P, deep `PUCT` in 3P, plus an exact Final-Market-Turn solver).

On our benchmark suite—including 148 high-Elo (`1600+`) BGA replays and paired-seed head-to-head arenas—the shipping model (`Base-Gen6-F7-TMax`) achieves `2.2987` mean NLL on strong human decisions and gains `+34.9 Elo` in 2P Combined and `+43.9 Elo` in 3P Combined (`Teacher-Max`) over the prior generation.

For deeper technical details, see:
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Engine, neural network, search, and extension architecture
- [`docs/TRAINING_ARC.md`](docs/TRAINING_ARC.md) — How the self-play and search-distillation pipeline evolved
- [`docs/EVALUATION_AND_BENCHMARKS.md`](docs/EVALUATION_AND_BENCHMARKS.md) — Evaluation methodology, replay parity, and full benchmark tables

## Fair Play & Privacy

The advisor is built as a **strictly passive, read-only observer**. It never clicks buttons, submits forms, dispatches synthetic events, or calls BGA action endpoints—it simply reads the visible game state and displays suggestions in an overlay. It also makes zero external network requests; the only `fetch()` calls allowed are for loading the extension's own bundled WASM file locally inside the Web Worker.

This invariant is enforced automatically by `tools/extension_safety_check.py`, which audits every JavaScript file under `extension/` (stripping comments without masking strings), verifies Manifest V3 and Firefox Gecko metadata, and enforces the bundle size cap (`3.092 MB` unpacked / `1.99 MB` zipped).

## Repository Layout

```text
crates/
  fliptoons-core/   # Pure-Rust, zero-dep, wasm32-clean rules engine, NN inference, and search
  fliptoons-cli/    # Parity verification, CRN paired-seed benchmarking, and replay analysis CLI
  fliptoons-py/     # PyO3 + NumPy batched environment bindings for RL training
  fliptoons-wasm/   # wasm-bindgen bridge embedding quantized weights for the browser extension
extension/          # Self-contained Chrome/Firefox MV3 extension (tracker, worker, overlay, WASM)
training/           # Self-play RL training, distillation, and weight exporters
tools/              # Fair Play static audit, Node E2E fixture replay, catalog validator, capture script
fixtures/           # Verified BGA card catalogs and real BGA game logs
```

## Build & Verification

### Prerequisites

- Rust (`stable`) with the `wasm32-unknown-unknown` target: `rustup target add wasm32-unknown-unknown`
- `wasm-bindgen-cli` matching `Cargo.lock` (`0.2.130`): `cargo install --locked wasm-bindgen-cli --version 0.2.130`
- Python 3 (for the static safety audit) and Node.js 18+ (for E2E fixture replay)

### Commands

```bash
# 1. Run Rust unit, parity, NN, and search tests (excluding PyO3 crate)
cargo test -p fliptoons-core -p fliptoons-cli -p fliptoons-wasm

# 2. Build the SIMD128 WASM binary and regenerate extension glue
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --target wasm32-unknown-unknown -p fliptoons-wasm
wasm-bindgen target/wasm32-unknown-unknown/release/fliptoons_wasm.wasm \
  --out-dir extension/wasm --target no-modules --no-typescript

# 3. Run the static Fair Play & bundle-size safety audit
python3 tools/extension_safety_check.py

# 4. Run the Node E2E BGA fixture replay & latency benchmark
node tools/test_extension_e2e.js
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
