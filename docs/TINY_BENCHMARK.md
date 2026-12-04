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

## 7. Interrogation rulings (2026-12-04)

The scoping sub-agent returned questions Q1–Q9. PM rulings:

### Q1 — end-to-end metric

Two primary tables, never mixed:

- **A. Accelerator-only:** deterministic cycles, virtual µs, useful MACs,
  U-compute, U-total.
- **B. Host-measured hybrid:** whole-process wall-clock, TTFT, tokens/s, with
  the simulator time included and labelled as a host measurement.

Do not invent a "virtual end-to-end" number by adding host wall time to virtual
cycles. A modelled hybrid number is allowed only as an explicitly labelled
third table with its assumptions stated. For large batches, report deterministic
virtual cycles once and take host medians only for runs that fit a documented
time budget (batch 1 and 22; batch 128 may be a single labelled run).

### Q2 — batch semantics

- M1 does not implement batching.
- M2 decode is lockstep across independent sequences, each with its own KV cache
  and position ids; `M = number of active sequences`.
- M2 prefill is per sequence with `M = prompt_len` initially. Concatenating
  ragged prompts into one larger M for the linear layers is a later optimization
  and must not affect attention semantics.
- Batch 128 is formed deterministically by cycling the 22 scenarios.
- No padding is introduced in attention. Any linear-layer padding must be
  reported and excluded from useful MACs.

### Q3 — quantization acceptance

M1 must reproduce France with per-row activation quantization. If it diverges,
that is a finding to escalate to the PM, not a silent fallback. The harness must
report the first divergence by layer, position, table, and error. PM will then
choose between per-16-block scales, fixed-point emulation, or QAT. The 22-scenario
token-match gate applies to M2, not M1.

### Q4 — golden-reference integration

Reimplement the forward orchestration in `benchmarks/tiny/` using `tiny-core`'s
public `format` and `math` modules. Include a **CPU control path** that uses
`tiny_core::math::matvec` inside our orchestration and compares token-for-token
against `TinyModel::step`. This isolates host-replication errors from lodolite
errors. Do not edit or fork `tiny-core`. `tiny-core`'s own `#[cfg(test)]` model
include is not compiled when it is used as a dependency.

### Q5 — evaluation set

M1 uses the France prompt only. M2 reads the 22 scenarios through
`--scenarios <path>`; do not copy `scenarios.json` or third-party data into this
repository. A larger evaluation set is deferred until the PM names an
MIT-compatible source. Accuracy uses the same normalized acceptable-answer rule
as `scenarios.json` / `ab.js`.

### Q6 — path portability

Phase 0 accepts a documented local sibling checkout. `benchmarks/tiny/README.md`
must state the required paths:

- `lodolite`: `../..`
- `tiny-core`: `../../../xbox-hv/tiny-rs/tiny-core`
- model: supplied by `--model`/`TINY_BIN`, with the known local path documented

No absolute paths in committed `Cargo.toml`. Portable vendoring is a later
decision gated on licensing.

### Q7 — model and test availability

`--model` overrides `TINY_BIN`; there is no default path. A missing model makes
the benchmark executable exit non-zero with a clear message. Model-dependent
tests runtime-skip with a printed reason when neither is set; they must not fail
`cargo test`. `TINY.BIN` is never committed.

### Q8 — packing and scheduler scope

Transpose each Tiny table once at load into flat `k × n` order and keep `sw[n]`
separate. Exclude the one-time pack from accelerator cycles; include it in host
wall-clock. Main numbers use `gemm_i8_shadowed`. Tiled/streamed rows are optional
comparisons, not required for M1.

### Q9 — cycle gates

Confirmed for `gemm_i8_shadowed`:

```text
R = ceil(k/16) * ceil(n/16)
load = 16 + (R - 1)
compute = R * (m + 31)
total = 16 + R * (m + 31) + (R - 1)
useful_macs = m * n * k   (padding excluded from the real shape)
```

Assert these for the 16³, 32³, 128³ cubes and for Tiny's shapes:
q/k/v/o `m×96×96`, f1 `m×256×96`, f2 `m×96×256`, logits `m×97×96`.

## 8. Milestone M1 — reference harness and single-layer parity

Authorised scope:

- Create `benchmarks/tiny/` as a standalone package.
- Parse `TNY2` via `tiny-core::format`; validate the 381,808-byte file and
  dimensions.
- Load `--model`/`TINY_BIN` at runtime; never copy model bytes.
- Reproduce the France answer with `TinyModel::step` as the golden control.
- Transpose q/k/v/o/f1/f2/emb into flat `k×n` i8 buffers plus `sw[n]`.
- Implement per-row activation quantization `sa[m]` and call
  `gemm_i8_shadowed`.
- Validate raw i32 exactness with `sa=1` and exact cycle tuples for the four
  Tiny linear shapes.
- Run France with per-row quantization and report exact match or first
  divergence.

M1 exit criteria:

1. `benchmarks/tiny` builds and runs with the documented sibling paths.
2. Root `cargo test`, `cargo test --release`, Clippy, and the four existing
   benches are untouched and pass.
3. France golden output matches the known string from `tiny-core`.
4. With `sa=1`, every Tiny linear shape matches a scalar i32 reference exactly
   and the shadowed cycle tuple matches Q9.
5. France either matches token-for-token with per-row quantization or produces
   a first-divergence report for PM fallback.

M1 does not implement batching, mesh, QK/AV on the array, or an expanded eval
set.

## 9. Milestone M1 result (accepted)

Commit `417c633`, tag `tiny-m1`.

- `benchmarks/tiny/` standalone crate builds and runs.
- TNY2 validation: 381,808 bytes, D=96 L=4 H=4 HID=256; 365,664 int8 values,
  3,169 scales.
- Golden `TinyModel::step` and local CPU control both produce
  `"The capital of France is Paris."` token-for-token.
- Packing and `sa=1` raw i32 parity pass for 16³, 32³, 128³ and for
  q/k/v/o `m×96×96`, f1 `m×256×96`, f2 `m×96×256`, logits `m×97×96`.
- Shadowed cycle gates match Q9 exactly.
- France with per-row activation quantization matches token-for-token.
- M1 accelerator-only totals for France: load 109,182; compute 2,749,824;
  total 2,859,006; 21,909,312 useful MACs; 5,718.012 virtual µs;
  U-compute 3.11%, U-total 2.99%.
- Root tests, Clippy, and existing benches pass.

## 10. Milestone M2 — full-model end-to-end, batching, and tail profile

Authorised scope:

- Extend `benchmarks/tiny` from single-token M1 to full-model runs.
- Implement **batched prefill per sequence** (`M = prompt_len`) for the linear
  layers; attention remains per position on the host.
- Implement **lockstep batched decode** across independent sequences
  (`M = active sequences`) with independent KV caches and positions.
- Keep attention, RMSNorm, softmax, ReLU, residual, embedding lookup and argmax
  on the host.
- Add `--scenarios <path>` with a minimal deterministic parser for the existing
  `scenarios.json` question fields; do not copy the file into the repository.
  Support `--batch 1|22|128` where 128 cycles the parsed scenarios.
- Run the 22 scenarios and report token-for-token agreement with the CPU/golden
  path; report first divergence if any.
- Add a CPU-path tail profile splitting linear, attention, norm/softmax, and
  other host time. The profile must not alter results.
- Produce the two report tables from Q1: accelerator-only and host-measured.
  Include prefill and decode separately, TTFT, tokens/s, cycles, virtual µs,
  useful MACs, U-compute, U-total, token match, and host wall-clock.
- For batch 128, deterministic virtual cycles are mandatory; host wall-clock may
  be a single labelled run if a median would exceed the time budget.
- No changes outside `benchmarks/tiny/` and docs.

M2 exit criteria:

1. CPU control path matches `TinyModel::step` for all 22 scenarios.
2. Accelerated full model matches the CPU/golden path token-for-token on all 22
   scenarios, or reports the first divergence and stops for PM review.
3. Batched decode at batch 22 and 128 produces exactly the same tokens as
   sequential decode for the same prompts.
4. Batched prefill produces the same result as token-by-token prefill.
5. Cycle counts for every linear shape and M match Q9; report exact tuples.
6. The tail profile is reported and used to state an end-to-end Amdahl bound.
7. Root tests, Clippy, and existing benches still pass.
8. No model data, `scenarios.json`, or third-party evaluation data is committed.

M2 does not implement mesh execution, on-array attention, QAT, per-block
activation scales, a weight/KV memory model, or an expanded evaluation set.

### 10.1 M2 interrogation rulings

**Q1 — prefill boundary.** Prefill covers prompt tokens only (`M = prompt_len`).
The EOS token is the first batched decode step; TTFT is prefill + that EOS step.
Do not include EOS in the prefill matrices.

**Q2 — batched-prefill numeric contract.** The CPU control path must be
token-for-token identical to `TinyModel::step`. For the accelerator, token
identity is the gate; if a numeric difference exists but tokens match, report
max abs/rel error and continue. If tokens diverge, stop at the first mismatch
and report.

**Q3 — active-set semantics.** Compact finished sequences deterministically in
ascending original-slot order each decode step. `M` is the live count. No
padding and no masked dead slots. Useful MACs remain `m*n*k`.

**Q4 — batch 128 mapping.** Slot `i` maps to scenario `i % 22` (5 full cycles +
18 extra). Accuracy is credited per distinct scenario (22); token match and
cycle totals are per slot (128). Any token divergence in any slot stops the run
for PM review.

**Q5 — scenarios and batch 1.** The minimal parser reads `id`, `question`,
`expected`, and optional `category` from the `scenarios` array; it rejects
missing required fields with a non-zero exit. `--batch 1` without
`--scenarios` runs France; with `--scenarios` it runs scenario 0. `--batch 22`
runs all scenarios in file order.

**Q6 — failure handling.** A token divergence exits non-zero after printing the
first mismatch and stops the run. CPU-vs-golden divergence is a hard error
before any accelerator result is accepted. Print the report before exiting.

**Q7 — measurement protocol.** Batch 1 and 22: one warmup plus five measured
runs; batch 22 is one process with 22 independent sequences in lockstep, not 22
separate processes. Batch 128: one labelled run unless a median fits the budget.
Abort/reduce the run if a single measurement would exceed 10 minutes and label
the reduction. Simulator wall time is included only in the host-measured table.
Report TTFT, per-sequence tok/s and aggregate tok/s.

**Q8 — tail profile.** Profile the CPU control path only, with tracing disabled.
Use `Instant`, medians over the fixed scenario set, and include quantization /
dequantization in "linear"; exclude one-time packing. Profiling on/off must not
change outputs.

**Q9 — report definitions.** Accelerator table: per-shape and aggregate rows;
`virtual_us = total_cycles * 2 ns`; `U-compute = useful/(compute*256)`;
`U-total = useful/(total*256)`. Host table: TTFT, tok/s, token match, accuracy;
no virtual columns. Prefill and decode are separate row groups; never sum them
into a virtual end-to-end figure.

**Q10 — cycle assertions.** Assert the Q9 tuple for every observed `(m,n,k)`,
including the dynamic shrinking `M` during lockstep decode. Useful MACs are
`m*n*k` with no padding. Report per-table and aggregate tuples.

## 11. Deferred to M3+

- Mesh data-parallel decode across independent sequences.
- Tensor-parallel K-chain for latency.
- QK/AV on the array (`HD=24 -> 32` padding) and/or `HD=16` retraining.
- Per-16-block activation scales or QAT if accuracy requires it.
- Expanded evaluation set from an MIT-compatible source.
- Weight SRAM/DMA and KV-cache memory/bandwidth model.
- Portability/vendoring decision for `tiny-core` and `TINY.BIN`.

## 12. Immediate next action

Bootstrap a fresh M2 sub-agent in interrogation mode. It must inspect
`benchmarks/tiny`, `docs/TINY_BENCHMARK.md`, the existing `scenarios.json` and
`ab.js` scoring, and return open questions before editing. PM will answer, then
authorise M2 implementation and commit.
