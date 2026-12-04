# Tiny 2.1 benchmark for lodolite

Standalone phase-0 harness that runs the Rust Tiny 2.1 transformer with its
linear layers on the `lodolite` virtual NPU. This crate is intentionally
independent of the repository root package: it has its own `[workspace]` and
does not change lodolite's dependency graph.

## Required checkouts (phase 0)

From `benchmarks/tiny`:

| Dependency | Relative path | Notes |
|---|---|---|
| `lodolite` | `../..` | This repository's core library. |
| `tiny-core` | `../../../xbox-hv/tiny-rs/tiny-core` | Read-only golden reference. Never edited or forked. |
| `TINY.BIN` | supplied at runtime | Known local copy: `/Users/jarad/git/tiny-rs-livive-net/dos/TINY.BIN`. |
| `scenarios.json` | supplied at runtime | Known local copy: `/Users/jarad/git/tiny-rs-livive-net/scenarios.json`. Never committed here. |

No absolute paths appear in `Cargo.toml`. Portable vendoring is deferred until
the licensing/portability question is resolved by the PM.

## Model and scenarios

`TINY.BIN` is **never committed**. Pass it explicitly:

```sh
cargo run --release -- --model /Users/jarad/git/tiny-rs-livive-net/dos/TINY.BIN
```

or set `TINY_BIN`:

```sh
TINY_BIN=/path/to/TINY.BIN cargo run --release
```

`--model` overrides `TINY_BIN`. With neither set, the executable exits non-zero
with a clear message. Model-dependent tests skip with a printed reason when the
model is absent; they never fail `cargo test`.

`scenarios.json` is also never committed. The `--scenarios <path>` parser reads
only `id`, `question`, `expected`, and optional `category` from the `scenarios`
array. `--batch 1` without `--scenarios` uses the built-in France prompt;
`--batch 22` requires the scenario file and runs every entry in file order;
`--batch 128` maps slot `i` to scenario `i % N`.

```sh
# Batch 1: single France latency run
cargo run --release -- --model /path/to/TINY.BIN

# Batch 22: all scenarios in one lockstep process
cargo run --release -- --model /path/to/TINY.BIN \
  --scenarios /path/to/scenarios.json --batch 22

# Batch 128: 5 cycles over the 22 scenarios plus 18 extra slots
cargo run --release -- --model /path/to/TINY.BIN \
  --scenarios /path/to/scenarios.json --batch 128
```

## What M2 does

1. Parses `TNY2` through `tiny_core::format` and validates the 381,808-byte
   file and its 96/4/4/256 dimensions.
2. Reproduces each scenario with `TinyModel::step` as the golden control, and
   with a local token-by-token CPU control path using `tiny_core::math::matvec`.
   The CPU path must match the golden path token-for-token before any
   accelerator result is accepted.
3. Implements batched prefill per sequence (`M = prompt_len`) and lockstep
   batched decode (`M = live sequences`) in `src/batch.rs`.
4. Quantizes each activation row (`sa[m]`), calls `gemm_i8_shadowed` once per
   linear table per step, and dequantizes `raw * sa[m] * sw[n]`.
5. Keeps attention, RMSNorm, softmax, ReLU, residuals, embedding lookup, and
   argmax on the host.
6. Asserts the Q9 cycle tuple for every observed `(m, n, k)`, including the
   dynamic shrinking `M` during lockstep decode. Useful MACs are `m*n*k`.
7. Runs the 22 scenarios and the batch-128 slot mapping. Any token divergence
   prints the first mismatch and exits non-zero; no per-block or QAT fallback is
   attempted.
8. Profiles the CPU control path only, with tracing disabled, splitting linear,
   attention, norm/softmax, and other host time. The profile cannot change
   outputs.
9. Prints two separate report tables: accelerator-only (cycles, virtual µs,
   useful MACs, U-compute, U-total) and host-measured (wall clock, TTFT, tok/s,
   token match, accuracy).

M2 does **not** implement mesh execution, on-array attention, QAT, per-block
activation scales, expanded evaluation data, or a weight/KV memory model.

## Commands

```sh
cd benchmarks/tiny

# Build
cargo build --release

# Harness unit/parity tests
cargo test --release

# Clippy
cargo clippy --all-targets -- -D warnings

# Run one scenario (France)
cargo run --release -- --model /path/to/TINY.BIN

# Run all 22 scenarios and batch 128
cargo run --release -- --model /path/to/TINY.BIN \
  --scenarios /path/to/scenarios.json --batch 22
cargo run --release -- --model /path/to/TINY.BIN \
  --scenarios /path/to/scenarios.json --batch 128
```

## M3 expanded evaluation

M3 adds an evaluation mode over external, MIT-compatible `.txt` fact files. The
corpus and model are never copied into this repository.

```sh
# Evaluate every direct .txt child of a facts directory
cargo run --release -- \
  --model /path/to/TINY.BIN \
  --eval-dir /path/to/training/facts

# Evaluate one .txt file, or limit a smoke run
cargo run --release -- \
  --model /path/to/TINY.BIN \
  --eval-file /path/to/facts/body.txt \
  --eval-chunk 32 --eval-limit 50
```

Format: `# comment`, blank lines, and
`question | question => answer | answer`. Each question variant becomes a case;
every answer is acceptable. Comments and blank lines are skipped. A malformed
line aborts with `<path>:<line>: <reason>` and a non-zero exit.

- `--eval-dir` reads direct `.txt` children only, case-insensitive and
  non-recursive; `.tsv` and other formats are ignored.
- `--eval-file` reads exactly one `.txt` file.
- `--eval-chunk N` bounds concurrent cases/KV caches (default 32).
- `--eval-limit N` evaluates only the first N cases for a smoke run.
- `--eval-golden-sample N` checks the first N cases against
  `TinyModel::step` (default 22; `0` disables the check).
- `--eval-divergences N` caps printed accelerator-vs-CPU token divergence
  examples (default 10); the total token-match count is always reported.
- Eval mode is mutually exclusive with `--scenarios` and `--batch`.
- The CPU control path and the accelerator run independently for each chunk.
  Their outputs are compared afterwards; accelerator-vs-CPU token divergence is
  reported as a statistic and does not abort the evaluation. No numerical
  tolerance is added inside a forward pass.
- CPU-vs-`TinyModel::step` golden disagreement on the configured sample is still
  a hard error before accuracy is reported.
- The total wall-clock budget is 10 minutes. On overrun the harness prints a
  clearly labelled partial result and exits non-zero.
- Headline accuracy uses `scenarios::is_correct`; strict normalized exact
  equality is printed as a secondary diagnostic.
- Categories are the `.txt` file stems; case IDs are `<file>:<line>:q<variant>`.

The result is **training-set accuracy, not held-out generalisation**: the model
was trained on these facts. The corpus is not committed.

## Representative results

M3 expanded eval on the full external MIT fact set (`--eval-dir`, chunk 32):
1,394 cases across 15 files and 626 facts; accelerator accuracy
1,284/1,394 (92.11%); strict normalized exact 1,281/1,394 (91.89%);
accelerator-vs-CPU token match 1,275/1,394 (91.46%) with 119 reported
divergences; golden sample 22/22. This is **training-set accuracy, not held-out
generalisation**.

See `../../docs/TINY_BENCHMARK_RESULTS.md` for the measured M2 tables and
interpretation. Summary from the local M2 run:

- 22/22 scenarios and 128/128 batch slots matched the CPU/golden tokens; 22/22
  distinct scenarios were correct.
- Batch 1: prefill `83,688` cycles (48.18% U-total), decode `1,475,616` cycles
  (2.99% U-total); host-measured median `~47–53 tok/s` including the simulator.
- Batch 22: prefill `1,704,048` cycles (44.01% U-total), decode `1,863,696`
  cycles (23.11% U-total); host-measured medians `~400–770 tok/s` (host noise).
- Batch 128: prefill `9,913,728` cycles (44.01% U-total), decode `3,948,240`
  cycles (63.49% U-total); one labelled host run `~337–1,059 tok/s` (host noise).
- CPU-path tail profile: linear ~93%, attention/norm/softmax ~6%, Amdahl bound
  ~12.7–15.9×. Host wall-clock is simulator-dominated; virtual cycles are the
  architecture metric.

## Reporting rule

There are two distinct measurement domains and they are never added together:

- **Accelerator-only (Table A):** deterministic virtual cycles, virtual µs,
  useful MACs, U-compute and U-total. Prefill and decode are separate row
  groups and are never summed into a virtual end-to-end figure.
- **Host-measured hybrid (Table B):** whole-run wall clock including simulator
  time, TTFT, per-sequence and aggregate tokens/s, token match, and accuracy.
  Batch 1/22 use one warm-up plus five measured runs; batch 128 is a single
  labelled run unless a median fits the documented 10-minute budget.

Wall-clock measurements are not mixed with virtual cycles.

## Licensing note

The benchmark code is MIT. `TINY.BIN` is derived from ODbL / CC BY-SA data and
is not committed here. `tiny-core` is an external sibling checkout used only as
a phase-0 reference; it is not vendored. Do not copy the model, `tiny-core`
sources, `scenarios.json`, or any third-party evaluation data into this
repository.
