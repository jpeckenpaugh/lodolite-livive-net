# Tiny 2.1 on lodolite — benchmark plan and PM contract

Status: **active / phase 0**
Owner: project manager
Last updated: 2026-12-04

This document is the authoritative scope for the Tiny 2.1 end-to-end benchmark
on the `lodolite` virtual TPU. If a sub-agent or implementer disagrees with this
document, raise it with the PM before changing code. `docs/DECISIONS.md`
remains authoritative for the `lodolite` core itself.

## 1. Objective

Run the existing Rust/WASM **Tiny 2.1** transformer (`tiny-core`) as a realistic
end-to-end workload on `lodolite`, and produce a deterministic report covering:

- accelerator-only linear-layer cycles and utilization;
- end-to-end tokens/s latency with attention, RMSNorm, softmax, ReLU and
  embedding on the host;
- batch-1 latency and batched/prefill throughput;
- token-for-token agreement with the Rust reference;
- answer accuracy on a larger evaluation set than the 22 web scenarios.

The benchmark is an integration benchmark. It must not replace the existing
synthetic `benches/*` microbenchmarks, which validate the array's exact cycle
laws.

## 2. Reference model facts (source of truth)

From `/Users/jarad/git/xbox-hv/tiny-rs` and
`/Users/jarad/git/tiny-rs-livive-net/dos/TINY.BIN`:

| Property | Value |
|---|---|
| Architecture | 4-layer decoder-only transformer |
| Width `D` | 96 |
| Heads / head width | 4 / 24 |
| FFN width `HID` | 256 |
| Vocab / context | 97 / 128 |
| Weights | 365,664 int8 values + 3,169 f32 row scales |
| Model file | 381,808 bytes, magic `TNY2` |
| Runtime math | int8 weights × f32 activations, f32 accumulate |
| KV cache | int8 per 96-vector + one f32 scale per vector |
| Output | greedy, one character per token |

Reference runtime entry points:

- `tiny-core/src/math.rs::matvec` — the hot loop.
- `tiny-core/src/model.rs::TinyModel::step` — full forward pass.
- `tiny-wasm/src/lib.rs` — one-token-at-a-time WASM state machine.

The web A/B baseline for context: Rust `~1,623` generated chars/s total,
`~3,444` chars/s decode, prompt `10.1 ms`, decode `9.0 ms` for the France
scenario. DOS is `8.85 s`. DOS is a historical comparison only, **not** a
performance peer.

## 3. PM decisions

### D1 — Golden reference is the Rust `tiny-core` implementation

All correctness claims compare against `tiny-core` on the same `TINY.BIN`.
DOS `TINY.EXE` is not a performance baseline and is not part of the acceptance
gate.

### D2 — v1 accelerates linear layers only

For the first implementation, q/k/v/o, f1/f2 and the final logits projection run
on `lodolite`. Attention, RMSNorm, softmax, ReLU, residuals, embedding lookup
and argmax stay on the host. The report must separate **accelerator-only** and
**end-to-end** numbers.

Rationale: linear layers are ~90% of MACs and map to `gemm_i8_shadowed` with no
new numeric error beyond activation quantization. The attention tail is the
main Amdahl risk and must be measured before it is optimized.

### D3 — Activation quantization is one symmetric scale per token row

For each activation row (token), quantize the whole 96- or 256-element vector
with one `sa[m]`. Tiny's weights already use one scale per output row `sw[n]`,
so the array's raw i32 accumulation is exact:

```text
y[m,n] = raw_i32[m,n] * sa[m] * sw[n]
```

This lets the benchmark reuse `gemm_i8_shadowed` unchanged. Per-16-element
activation scales are a later optimization and require a custom scaled driver
because the scale would vary inside the reduction.

### D4 — Benchmark is a separate crate, not a `lodolite` core change

Add `benchmarks/tiny/` as a standalone Cargo package in this repository. It may
depend on `lodolite` by path. For phase 0 it may depend on `tiny-core` by a
documented sibling path. Do not vendor `tiny-core` or `TINY.BIN` until the PM
has resolved licensing and portability.

`lodolite` itself keeps zero dependencies and `#![no_std]`. Any proposed core
change needs a measured justification plus the existing exact-cycle test gates.

### D5 — Model data is never committed to this repository

`TINY.BIN` is derived from ODbL / CC BY-SA data and is not MIT. The benchmark
takes a `--model` path or `TINY_BIN` environment variable. Tests that need the
model must skip with a clear message when it is absent. Do not add model bytes
to git.

### D6 — Batch-1 and batched modes are both required

Report at least:

- batch 1, single scenario (latency);
- batch 22, the web scenario set (throughput);
- batch 128 or larger (near-peak utilization).

Prefill and decode are reported separately. `gemm_i8_shadowed` is the reference
scheduler for linear layers; v2a/v1 may be shown for comparison.

### D7 — Determinism and measurement discipline

Virtual cycles and token output are exact and deterministic. Simulator
wall-clock time is noisy and must be reported separately, as a median of at
least five runs after warmup. Never mix virtual µs and host µs in one column.
Every chart must state whether it is accelerator-only or end-to-end.

### D8 — Human-in-the-loop is for live testing and feedback only

Sub-agents may make ordinary implementation decisions inside this contract.
Escalate to the PM only for a genuine blocker (missing license, unavailable
model, conflicting product decision). The PM escalates to the human only for an
unpassable blocker or a live-testing request.

## 4. Workstreams

### W0 — Interrogation and repository grounding (every new sub-agent)

Each new sub-agent receives this document plus the relevant file paths. Its
first response must be a list of open questions and assumptions, with file
references. It must not edit files before the PM answers.

### W1 — Reference harness and model loader

- Parse `TNY2` without duplicating the reference math incorrectly.
- Expose the same tokenizer/argmax semantics as `tiny-core`.
- Reproduce the France answer token-for-token.
- Provide a CPU reference path and a `--model` argument.

### W2 — Packing and scaled linear backend

- Pack each table from row-major `n × k` with per-row `sw[n]` into `k × n`
  tile order for `gemm_i8_shadowed`.
- Quantize activations per row; keep `sa[m]`.
- Call `gemm_i8_shadowed`; dequantize `raw * sa[m] * sw[n]`.
- Validate a single layer first, then the full model.
- Record exact cycles and useful MACs.

### W3 — Full-model orchestration

- Run q/k/v/o/f1/f2/logits through the backend.
- Keep attention, RMSNorm, softmax, ReLU, residuals and argmax on the host.
- Support prefill (M = prompt tokens) and batched decode (M = sequences).
- Compare against `tiny-core` and report the first divergence.

### W4 — Profiling and attention-tail analysis

- Instrument the Rust reference to split linear vs attention vs norm/softmax.
- Establish an end-to-end upper bound under Amdahl.
- Decide whether the tail must be vectorized, run on the array, or accepted.

### W5 — Report

- Standalone `cargo run --release` table, no external dependencies.
- Rows: accelerator-only, end-to-end batch 1/22/128, prefill/decode.
- Columns: cycles, virtual µs, useful MACs, U-compute, U-total, tok/s,
  TTFT, token match, answer accuracy, simulator wall time.
- Include the exact cycle assertions used by the existing benches.

### W6 — Optional follow-ups (only after W1–W5)

- Per-16-block activation scales.
- Mesh data-parallel across independent sequences.
- QK/AV on the array with `HD=24 -> 32` padding.
- QAT or retraining with `HD=16`.
- Weight SRAM/DMA and KV-cache memory model.

## 5. Acceptance criteria

1. `benchmarks/tiny` builds on stable Rust without modifying `lodolite`'s
   dependency graph.
2. With `sa = 1` and the same int8 inputs, the accelerator result matches a
   scalar i32 reference exactly.
3. With activation quantization enabled, the France scenario matches the
   `tiny-core` output token-for-token, and the full-model comparison reports
   the first mismatch if any.
4. Cycle counts for the linear layers match a hand-derived model for at least
   the 16³, 32³, 128³ shapes and for Tiny's 96/256 dimensions.
5. The report labels accelerator-only vs end-to-end and virtual vs host time.
6. No model data or third-party training data is committed to this repository.
7. Existing `cargo test`, `cargo test --release`, `cargo clippy --all-targets --
   -D warnings`, and the four existing benches continue to pass.

## 6. Risks and open questions

| Risk | Mitigation |
|---|---|
| Activation quantization changes answers | Per-row scales first; measure token match; QAT/per-block as fallback |
| Attention/softmax dominates after Amdahl | Profile early; report accelerator-only and end-to-end separately |
| `tiny-core` is an external path dependency | Phase 0 only; document setup; revisit vendoring/licensing before publishing |
| `TINY.BIN` license is ODbL/CC BY-SA | Never commit; require `--model`; document source |
| KV cache and weights exceed array memory | Keep host memory for v1; add a memory model only if claiming hardware |
| Batch-1 utilization is structurally low | Do not hide it; report batch-1 separately and use batch/prefill for throughput |
| `HD=24` wastes 25% if attention goes on-array | Keep attention host-side for v1; retrain/HD=16 is a later decision |
| Benchmark overstates gains vs DOS | Use Rust-WASM and optimized CPU int8 as baselines |

## 7. Immediate next action

Bootstrap one scoping sub-agent in interrogation mode. It must inspect:

- `docs/TINY_BENCHMARK.md` (this file)
- `src/scheduler.rs`, `src/array.rs`, `src/mac.rs`
- `/Users/jarad/git/xbox-hv/tiny-rs/tiny-core/src/{format,math,model,lib}.rs`
- `/Users/jarad/git/tiny-rs-livive-net/dos/TINY.BIN` metadata and README

It must return open questions and a proposed first milestone, not code.
