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
