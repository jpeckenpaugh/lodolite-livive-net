# lodolite web demo — PM contract

Status: authorised 2026-12-04
Owner: project manager
Related: `docs/TINY_BENCHMARK.md`, `docs/TINY_BENCHMARK_RESULTS.md`

## 1. Objective

Replace the current README-rendered page at <https://lodolite.livive.net/> with
a static, browser-native demo that runs `lodolite` benchmarks in WebAssembly:

- **Tiny 2.1** prompt runner using the virtual TPU for the linear layers;
- **array microbenchmarks** for GEMM and convolution, with live cycle,
  utilization, and virtual-time results;
- clear separation of deterministic virtual metrics from browser wall-clock.

The page must be usable from GitHub Pages with no build step at request time.

## 2. Decisions

### W1 — Static site at the repository root

Add `index.html` at the repository root. GitHub Pages currently renders
`README.md` through Jekyll; an `index.html` takes precedence. Keep `CNAME`
(pointing at `lodolite.livive.net`) unchanged. Put JavaScript, CSS, and the
compiled WASM under `web/`.

### W2 — Raw WASM, no wasm-bindgen

Create a `web/wasm` Rust crate with `crate-type = ["cdylib"]`, build for
`wasm32-unknown-unknown`, and export plain `extern "C"` functions. Do not add
`wasm-bindgen` or a JS package manager. The browser instantiates the module
directly and copies model bytes into exported memory.

The WASM crate may depend on:

- `lodolite` by path;
- `tiny-benchmark` by path for `forward`, `pack`, `quant`, and `reference`.

These are build-time dependencies only. The compiled `.wasm` is committed so
GitHub Pages needs no build.

### W3 — Model and scenario data are external

`TINY.BIN` and `scenarios.json` are **not committed**. The page fetches them at
runtime from:

- `https://tiny.livive.net/dos/TINY.BIN`
- `https://tiny.livive.net/scenarios.json`

The Tiny site has been verified to send `access-control-allow-origin: *`.
Provide a local file input fallback for the model if the fetch fails. The page
must show a clear licence/source note.

### W4 — Demo behaviour

Tiny 2.1 panel:

- scenario dropdown populated from `scenarios.json`; prompt is editable;
- `Run` calls `tiny_begin`, then streams characters through `tiny_next` so the
  browser can repaint between tokens;
- shows answer, generated tokens, accelerator cycles, virtual µs, useful MACs,
  compute-only and total utilization, and browser wall-clock separately;
- uses `lodolite` for the linear layers; attention/RMSNorm/softmax/ReLU and
  argmax stay in Rust on the host side of the WASM module.

Microbenchmark panel:

- GEMM 16³, 32³, 128³ with `gemm_i8_shadowed`;
- 3×3 valid convolution on 64×64 with `conv3x3`;
- optional streaming/shadowed comparison rows;
- each row shows cycles, virtual µs, useful MACs, U-compute, U-total, and
  browser wall-clock.

The page must label virtual time as deterministic and browser time as a noisy
host measurement. Never add them together.

### W5 — Build and deploy

Add `web/build.sh` that:

1. builds `web/wasm` for `wasm32-unknown-unknown` in release mode;
2. copies the resulting `.wasm` to `web/lodolite_web.wasm`;
3. optionally runs `wasm-opt -Oz` if available, with a size report.

The compiled WASM is committed. Test locally with `python3 -m http.server` from
the repository root. Deploy by committing and pushing `main`; GitHub Pages
rebuilds. Verify the live URL after push.

### W6 — Acceptance

1. `index.html` loads with no console errors from a local static server.
2. The WASM module loads; `tiny_load` accepts the 381,808-byte TINY.BIN.
3. The France scenario returns `"The capital of France is Paris."` and reports
   exact cycles/utilization.
4. Scenario dropdown, prompt editing, and streaming output work.
5. GEMM 16³/32³/128³ and conv 64×64 run and display metrics.
6. Model-fetch failure produces a clear message and a file-input fallback.
7. Root `cargo test`, `cargo test --release`, Clippy, and the four core benches
   are unaffected.
8. `web/wasm` builds reproducibly; the committed `.wasm` matches the source.
9. No model, scenario, or third-party data is committed.
10. The live page at <https://lodolite.livive.net/> serves the new demo.

## 3. Risks

| Risk | Mitigation |
|---|---|
| WASM simulator is slow in the browser | stream one token per frame; show progress; keep the demo to one sequence |
| Cross-origin model fetch fails | clear error + local file input fallback |
| `std` on `wasm32-unknown-unknown` pulls in unsupported APIs | use only `Vec`, `format`, `reference`, `pack`; no `Instant`/`fs` in the WASM path |
| GitHub Pages ignores root `index.html` or Jekyll overrides it | test locally; add `.nojekyll` if needed; verify live URL |
| WASM binary drifts from source | `web/build.sh` and a committed size/checksum note in `web/README.md` |
| Model licence | fetch from upstream; do not commit `TINY.BIN` |
| Misleading browser tok/s | label host measurement; keep virtual cycles separate |
