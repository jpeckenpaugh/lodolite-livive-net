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
