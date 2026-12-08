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

### W3 — Model and scenario data (bundled locally since 2026-12-08)

`TINY.BIN` and `scenarios.json` are committed under `web/data/` and fetched
same-origin from:

- `web/data/TINY.BIN`
- `web/data/scenarios.json`

This makes the demo reproducible offline and removes the cross-origin
dependency on `tiny.livive.net`. The Tiny 2.1 model data keeps its own ODbL /
CC BY-SA terms. Provide a local file input fallback for the model if the
same-origin fetch fails. The page must show a clear licence/source note.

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

Scaled-tile panel (v3):

- array-size selector for 4 × 4, 8 × 8, 16 × 16, 32 × 32, and 64 × 64;
- precision selector for INT2, Ternary, INT4, INT8, and INT16;
- “Run scaled tile” loads a synthetic weight tile and runs one compute wave,
  reporting load/compute/total cycles, virtual time, useful MACs, packed weight
  bytes, and compute/total utilization via `lodolite_run_scaled_gemm`.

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

## 4. Interrogation rulings (2026-12-04)

**Q1 — ABI.** Use static exported buffers with `*_ptr`/`*_cap` for model and
prompt, plus output and stats pointers. No `alloc`/`dealloc` ABI. Return stats as
a fixed `f64` array and errors as a pointer/length or numeric code. JS must
recreate typed-array views after any call that may grow memory.

**Q2 — data loading.** Fetch the two absolute `tiny.livive.net` URLs. Model
failure shows a clear error and a local file-input fallback. Scenario failure
falls back to the built-in France prompt and free-text editing, with a warning;
an optional scenarios file input is allowed but not required.

**Q3 — streaming.** `begin` validates/resets and copies the prompt; `next`
performs exactly one model step, including prompt steps, so the UI repaints
between steps. Stop means JS stops calling `next`; no mid-call abort. Prompt cap
is 96 bytes.

**Q4 — live France metric.** Display the token-by-token M1 totals:
2,859,006 total cycles, 5,718.012 virtual µs, 21,909,312 useful MACs,
U-compute 3.11%, U-total 2.99%. Show prefill/decode as one streaming aggregate;
the batched M2 numbers may appear only as static reference text.

**Q5 — benches.** Required rows: shadowed GEMM 16³/32³/128³ and tiled
`conv3x3` 64×64. Optional comparison rows: tiled/streamed GEMM and streamed
conv. No mesh. Fixed seeded synthetic inputs with a checksum. Host wall time is
a median of five after one warm-up for benches; France streams per-token and
total wall time.

**Q6 — design.** Dark monospace, distinct lodolite palette, responsive,
accessible. No chart library; tables and CSS bars only.

**Q7 — deployment.** Add root `.nojekyll`; assume Pages deploys from `main` root.
Commit the WASM and its lockfile. Keep `CNAME` unchanged.

**Q8 — build portability.** Documented sibling paths are acceptable. Record
`rustc`/`wasm-opt` versions, size, and SHA-256 in `web/README.md`.
`build.sh --check` enforces byte/hash equality on the pinned toolchain;
elsewhere behavioral agreement is acceptable.

**Q9 — performance.** Main thread, no Web Worker. Targets: WASM ≤ 500 KB,
load ≤ 2 s, France run ≤ 10 s, memory ≤ 64 MB. Use the existing
`benchmarks/tiny` API first; do not edit it. If France exceeds 10 s, stop and
report for PM approval of a trace-free entry point. Never call `Instant` inside
WASM; all wall time is measured in JS.

**Q10 — security.** Add a meta CSP limiting scripts to self and WASM eval,
connections to self and `https://tiny.livive.net`; no storage, telemetry, CDN,
or fonts. File input is local-only. Validate model size/magic/dimensions before
parsing; show errors, never trap.

## 5. File ownership

M3b owns `index.html`, `web/`, `.nojekyll`, and root `.gitignore` changes. It
must not edit `benchmarks/tiny/`, `src/`, `tests/`, or `docs/`.

## 6. Result (2026-12-04)

Local browser verification passed:

- WASM 37,859 bytes, SHA-256
  `af9b5479f11fbc30de70a37bac88cc4ce4a7a810a8407f28ae5c7f563bdfaaa5`;
  `web/build.sh --check` byte-identical.
- France output exactly `"The capital of France is Paris."` with the expected
  M1 totals (2,859,006 cycles / 5,718.012 µs / 21,909,312 MACs / 3.11% / 2.99%).
- 22 scenarios loaded; streaming output works; microbench rows all `PASS`.
- Console clean; model-fetch fallback tested with a local file.
- Browser host measurement: ~1.34–1.36 s total, ~0.67 s TTFT, ~45 tok/s;
  labeled as host wall-clock only.
- Live deployment verified at <https://lodolite.livive.net/>: page loads,
  WASM 37,859 B, model fetched, France returns the exact answer and M1 totals,
  microbench rows all PASS, console clean.

## 7. v3 scaled controls (2026-12-08)

- WASM rebuilt to 61,605 bytes, SHA-256
  `7796a027e83aeea07082ad04061a5a5b742f14a8c3dbd9de768c811c79b1e924`;
  `web/build.sh --check` byte-identical.
- Added array-size and precision selectors plus a scaled-tile run control. It
  calls `lodolite_set_dim`, `lodolite_set_precision`, and
  `lodolite_run_scaled_gemm`, and reports cycles, packed weight bytes, useful
  MACs, and utilization.
- Existing Tiny and microbenchmark flows were left unchanged. A human browser
  pass is still pending; `node web/smoke.mjs` passes and all legacy France and
  microbenchmark tuples are unchanged.
