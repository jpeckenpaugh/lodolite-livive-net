# Project manager log — Tiny 2.1 benchmark

Chronological record of decisions, sub-agent interrogations, and commits.
This log is durable; do not rewrite history, append entries.

## 2026-12-04 — bootstrap

- Scope accepted: run Tiny 2.1 (Rust/WASM reference) as an end-to-end benchmark
  on the `lodolite` virtual TPU.
- Created `docs/TINY_BENCHMARK.md` with the PM contract and decisions D1–D8.
- Provisional architecture: `benchmarks/tiny/` standalone crate; linear layers
  on `lodolite` via `gemm_i8_shadowed`; attention/norm/softmax host-side;
  per-row activation quantization; model data never committed.
- Next: bootstrap scoping sub-agent in interrogation mode. It must return
  questions before editing.

## 2026-12-04 — interrogation #1 and M1 authorisation

- Scoping sub-agent (`ses_dbfa704e3ffeL9JHUpjez6SpLq`) returned Q1–Q9 covering
  metrics, batching, quantization fallback, reference integration, eval data,
  path portability, model handling, packing, and cycle gates.
- PM rulings recorded in `docs/TINY_BENCHMARK.md` §7.
- Authorised M1: standalone `benchmarks/tiny/`, `tiny-core` path dependency,
  TNY2 loader, golden France control, per-row activation quantization, raw i32
  parity and exact shadowed cycle gates for the Tiny linear shapes.
- M1 does not include batching, mesh, attention-on-array, or expanded eval.
- No human-in-the-loop blocker at this stage.

## 2026-12-04 — M1 accepted, M2 scoped

- M1 implemented in commit `417c633`, tagged `tiny-m1`.
- Verified locally: France golden/CPU/accelerator all token-for-token; raw i32
  parity and shadowed cycle gates pass; root tests, Clippy and all four benches
  pass.
- M1 accelerator-only France totals: 2,859,006 cycles, 5,718.012 virtual µs,
  21,909,312 useful MACs, U-compute 3.11%, U-total 2.99%.
- Important result: per-row activation quantization is sufficient for the
  France scenario. No fallback needed at M1.
- M2 scope accepted: full-model orchestration, batched prefill per sequence,
  lockstep batched decode (22/128), scenario-file input, tail profiling, and the
  two-domain report. Deferred: mesh, on-array attention, QAT, expanded eval,
  memory model.
- Next: fresh M2 interrogation.

## 2026-12-04 — M2 interrogation and authorisation

- Fresh M2 sub-agent (`ses_dbf9c02d0ffed1LqwSC059PQjL`) returned Q1–Q10 on
  prefill/EOS, numeric contract, active-set compaction, batch-128 mapping,
  scenario parsing, failure handling, measurement protocol, tail profiling,
  report definitions, and dynamic-M cycle gates.
- PM rulings recorded in `docs/TINY_BENCHMARK.md` §10.1.
- Authorised M2: batched linear primitive, full-model CPU/golden control,
  per-sequence batched prefill, lockstep batched decode with compaction,
  scenario parser, CPU-path tail profile, and two-domain report.
- M2 must stop and report on the first token divergence; no silent tolerance.
- No human-in-the-loop blocker.

## 2026-12-04 — M2 accepted, results published

- M2 implemented in commit `76dede8`; tagged `tiny-m2`.
- Verified locally: 22/22 and 128/128 token match; 22/22 distinct accuracy;
  exact Q9 tuples for 825 / 1,350 / 4,000 calls; root tests, Clippy, fmt and
  the four existing benches pass.
- M2 accelerator-only: batch 1 prefill 86,307 cycles / decode 1,475,616;
  batch 22 prefill 1,757,382 / decode 1,863,696; batch 128 prefill 10,224,012 /
  decode 3,948,240. Follow-up `68644e3` removed dead prefill logits:
  prefill is now 83,688 / 1,704,048 / 9,913,728 for batch 1/22/128.
- Per-row activation quantization is sufficient for all 22 scenarios; no
  fallback needed.
- CPU tail profile: linear ~93%, attention ~4–5%, norm/softmax ~2–3%, Amdahl
  bound ~12.7–15.9×. Attention is not the first bottleneck on this workload.
- Published `docs/TINY_BENCHMARK_RESULTS.md` and a root README section.
- Accepted live M2.1 output (`--batch 22`): 22/22 token match and accuracy, all
  1,328 cycle tuples exact, prefill-only Table A has no logits row.
- Reporting follow-up `1d43735`: added `rel_l2` (6.85e-2) and demoted
  per-element `max_rel` (1.46e3) to a near-zero-sensitive diagnostic. No
  numerical path changed.
- Host wall-clock variance is large (batch-22 medians ~400–770 tok/s); results
  doc now reports ranges and reaffirms virtual cycles as the architecture
  metric.
- Next decision is product-level: mesh/throughput, expanded evaluation, or
  stop after live testing. No blocker.

## 2026-12-04 — M3 scope: expanded eval + browser demo

- User authorised M3 and requested a live browser demo at
  https://lodolite.livive.net/ using WASM.
- Created `docs/M3_EXPANDED_EVAL.md`: MIT-only `.txt` facts, external
  `--eval-dir`/`--eval-file`, chunked deterministic evaluation, training-set
  accuracy caveat.
- Created `docs/WEB_DEMO.md`: root `index.html`, `web/` static assets, raw
  `web/wasm` crate, runtime fetch of TINY.BIN/scenarios from tiny.livive.net,
  streaming Tiny runner and array microbenchmarks, separate virtual/host
  metrics, commit compiled WASM, verify live deployment.
- No human-in-the-loop blocker. Next: two fresh interrogation cycles (eval and
  web demo), then implementation.

## 2026-12-04 — M3 interrogation and authorisation

- Expanded-eval sub-agent (`ses_dbf7e25deffe4V753TaSPyBbvE`) returned Q1–Q10 on
  chunking, token match, accuracy normalizer, output, budget, parsing, labels,
  CLI, golden control, and edge cases.
- Web-demo sub-agent (`ses_dbf7e25ddffes0VVIOzEvGtOUf`) returned Q1–Q10 on WASM
  ABI, data loading, streaming, metrics, benches, design, deployment,
  reproducibility, performance, and security.
- Rulings appended to `docs/M3_EXPANDED_EVAL.md` §6 and `docs/WEB_DEMO.md` §4.
- Authorised both streams. M3a owns `benchmarks/tiny/`; M3b owns `index.html`,
  `web/`, `.nojekyll`, root `.gitignore`. Docs remain PM-owned.
- No human blocker. Deploy step will push main and verify the live URL.

## 2026-12-04 — M3a first full-corpus finding

- M3a (`53ffd8a`) parsed the MIT corpus: 15 files, 626 facts, 1,394 cases.
- First full run correctly stopped on a token divergence on `body.txt:5:q2`:
  CPU "We hear with our ears." vs accelerator "Our ears."; both are acceptable
  under `is_correct`, but strict token identity aborted.
- PM amendment: eval mode reports token match as a statistic and continues;
  CPU-vs-golden sample remains a hard gate; M2 batch mode stays strict.
- Next: adjust eval orchestration, rerun full corpus, record accuracy/token
  match.

## 2026-12-04 — M3 results and web demo

- M3a full MIT corpus run: 15 files, 626 facts, 1,394 cases, ~56 s.
  Accuracy 1,284/1,394 (92.11%), strict 1,281/1,394, token match 1,275/1,394.
  119 divergences; most are accepted paraphrases, two are genuine accelerator
  misses (`dos.txt:7:q1`, `more.txt:47:q2`). Label: training-set accuracy.
- M3b browser demo implemented (`d29c237`): raw WASM 37,859 B, France exact,
  microbench rows pass, local Chrome console clean, model fallback works.
- Fixed stale `github.com/jarad` links to the real
  `github.com/jpeckenpaugh` repository in `index.html`, `Cargo.toml`, and
  `web/README.md`.
- Pushed `main` (`77e3fa0`); GitHub Pages rebuilt. Verified live
  https://lodolite.livive.net/: new page served, WASM/model/scenarios load,
  France exact (2,859,006 cycles / 5,718.012 µs / 21,909,312 MACs / 3.11% /
  2.99%), 4 bench rows PASS, console clean.

## 2026-12-08 — v3 scaling implemented

- Scope: parameterized array edge lengths (`4/8/16/32/64`) and five precisions
  (INT2, Ternary, INT4, INT8, INT16). INT2 and INT16 were added beyond the
  original SOW during implementation and accepted. `docs/SOW-SCALING.md`
  corrected to the actual `3*DIM - 1` tile-compute formula.
- Core: `MacCore<P>`, `VirtualNpu<DIM,P>`, `BoundaryIn<DIM,P>`, `CoreState<P>`,
  and `LodoliteMesh<ROWS,COLS,DIM,P>`; per-instance cycle constants;
  `Counters::weight_bytes_loaded`; new `src/precision.rs`. The array `step()`
  uses an in-place reverse sweep instead of a whole-grid snapshot so `DIM=64`
  stays stack-safe.
- Drivers: all five scheduler entry points and both mesh drivers are generic.
  Historical `_i8` names retained. Convolution at `DIM < 9` is split into
  `ceil(9/DIM)` K residencies.
- Browser: rebuilt WASM (61,605 B) and added array-size/precision selectors plus
  a scaled-tile control. Committed artifact passes `web/build.sh --check`.
- Verification: `cargo fmt --check`, Clippy `-D warnings`, all 135 tests, native
  and `wasm32-unknown-unknown` builds, `web/build.sh --check`, and `make check`
  pass. `node web/smoke.mjs` reports unchanged France and legacy benchmark
  tuples.
- State: committed as the v3 scaling milestone; live deployment verification
  follows. No known blockers.

## 2026-12-08 — v3 committed and live

- Committed as `49f3e1a` (`feat: scale array dimensions and add INT2–INT16
  precision modes`) and pushed to `main`.
- GitHub Pages rebuilt. Verified <https://lodolite.livive.net/> serves the new
  array-size/precision/scaled-tile controls.
- Live `web/lodolite_web.wasm` SHA-256
  `7796a027e83aeea07082ad04061a5a5b742f14a8c3dbd9de768c811c79b1e924`
  matches the committed artifact; `web/build.sh --check` remains byte-identical.
- No known blockers; a human browser pass of the new scaled controls is the only
  remaining check.

## 2026-12-08 — fix bundled-data 404 and scaled-tile labels

- The offline-bundle commit (`4e3a9e7`) wrote `TINY.BIN` and `scenarios.json` to
  `web/data/` but the page fetched `./data/`, so the live demo 404'd and fell
  back to the local-file prompt. Fixed in `379df1c`: fetch same-origin
  `web/data/TINY.BIN` and `web/data/scenarios.json`; page and docs now describe
  the bundled layout.
- Fixed `c330b60`: the scaled-tile panel had U-compute and U-total labels
  reversed relative to the WASM stats array.
- Live verification (hard reload required because GitHub Pages caches assets for
  ~10 minutes): model fetched 381,808 B, 22 scenarios loaded, France returned
  `"The capital of France is Paris."`, no console errors. Scaled tile reports
  16×16 INT8 = 16/47/63 cycles, 256 B packed weights, U-compute 34.04% / U-total
  25.40%; 64×64 INT2 = 64/191/255 cycles, 1,024 B packed weights.

## 2026-12-08 — documentation drift sweep after v3

- Swept README, UI (`index.html`, `web/lodolite.js`, `web/README.md`), and docs
  for `INT8`/`16 × 16` claims. References that describe the **default**
  configuration, the Tiny 2.1 INT8 workload, or historical milestones were kept;
  claims presenting INT8/16×16 as the only capability were corrected.
- UI: page title/meta and hero now say “integer NPU” and name the selectable
  4–64 dimensions and INT2–INT16 precisions. The Tiny/microbench utilization
  helper is commented as default-array-only.
- `web/README.md`: refreshed the pinned WASM build record (61,605 bytes,
  `7796a027…b1e924`), source hash, new scaled ABI exports, and scaled stats
  layout.
- `docs/ARCHITECTURE.md`: generalized the top-level description and added a
  banner that v1–v2c figures are the default 16×16 INT8 special case.
- `docs/concept.md`: marked as the original v1–v2c record; corrected the
  snapshot-based step and 12-byte/core/~3 KB footprint claims; added Revision 02
  for v3.
- `docs/SOW-SCALING.md` and `README.md` now say “integer precision modes” rather
  than “sub-INT8”; `docs/DECISIONS.md` §2 cross-references §12.
- Gates: `make check` passes; WASM remains byte-identical.
