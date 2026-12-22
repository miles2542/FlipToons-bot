# FlipToons BGA Advisor

Read-only, zero-GPU, local **SIMD128 WebAssembly** Expectimax + Neural Network advisor for **FlipToons** on Board Game Arena (BGA). Runs entirely inside a Manifest V3 browser extension Web Worker — no server, no Python runtime, no GPU, and no external network requests.

- **All modes supported:** Season 1, Season 2, and Combined (2P, 3P, 4P+).
- **Pure-Rust rules engine** (`fliptoons-core`) verified against real BGA game captures (~3.4M Flips/sec).
- **Neural Network + Anytime Search:** 887K-param `f16` attention + ResMLP policy/value network (`FTN4` format, ~1.77 MB embedded in WASM) paired with regime-split anytime search (`Deep search: On | Off`, progressive `+2`-world streaming) and an exact Final-Market-Turn solver.

## Fair Play Invariant

This project is strictly a **passive, read-only observer**. It never clicks DOM elements, submits forms, dispatches synthetic events, or calls BGA action endpoints (`bgaPerformAction`, `ajaxcall`, `fetch`, `XMLHttpRequest`, `WebSocket`, `sendBeacon`).

The invariant is mechanically enforced in CI and locally by `tools/extension_safety_check.py`, which lexes JS sources under `extension/` (stripping comments without masking strings), rejects all forbidden action/network/DOM-mutation APIs, validates MV3 + Firefox Gecko metadata, and enforces the bundle size cap (`~3.1 MB` current unpacked size).

## Repository Layout

```text
crates/
  fliptoons-core/   # Pure-Rust, zero-dep, wasm32-clean rules engine, NN inference, and Expectimax search
  fliptoons-cli/    # Parity verification, CRN paired-seed benchmarking, and Elo evaluation CLI
  fliptoons-py/     # PyO3 + NumPy batched environment bindings for RL training
  fliptoons-wasm/   # wasm-bindgen bridge embedding quantized weights for the browser extension
extension/          # Self-contained Chrome/Firefox MV3 extension (state tracker, page hook, worker, overlay, WASM)
training/           # Maskable PPO + PFSP self-play training loop, model definitions, and FTN2 weight exporter
tools/              # Fair Play static audit, Node E2E fixture replay benchmark, catalog validator, BGA capture userscript
fixtures/           # Verified BGA card catalogs (fixtures/catalog/) and real BGA game logs (fixtures/games/)
```

## Build & Verification

### Prerequisites

- Rust (`stable`) with the `wasm32-unknown-unknown` target: `rustup target add wasm32-unknown-unknown`
- `wasm-bindgen-cli` matching `Cargo.lock` (`0.2.130`): `cargo install --locked wasm-bindgen-cli --version 0.2.130`
- Python 3 (for the Fair Play safety audit) and Node.js 18+ (for E2E fixture replay)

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

## Installing the Extension

### From GitHub Releases (recommended for end users)

Download `fliptoons-bga-advisor-<version>.zip` (and optionally `bga_fliptoons_capture.user.js` for capturing real BGA games) from the repository's **Releases** page and verify against `SHA256SUMS.txt`.

### Loading Unpacked (from source or extracted release zip)

- **Chrome / Chromium / Edge:** Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `extension/` (or the extracted release directory).
- **Firefox:** Open `about:debugging#/runtime/this-firefox`, click **Load Temporary Add-on…**, and select `extension/manifest.json` (or the downloaded `.zip` directly).

Open any FlipToons table (or tutorial) on `boardgamearena.com` and the read-only advisor overlay attaches automatically.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
