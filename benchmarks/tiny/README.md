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

No absolute paths appear in `Cargo.toml`. Portable vendoring is deferred until
the licensing/portability question is resolved by the PM.

## Model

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

## What phase 0 (M1) does

1. Parses `TNY2` through `tiny_core::format` and validates the 381,808-byte file
   and its 96/4/4/256 dimensions.
2. Reproduces the France answer with `TinyModel::step` as the golden control.
3. Reimplements the forward orchestration locally, with a CPU control path that
   uses `tiny_core::math::matvec`, and compares it token-for-token with
   `TinyModel::step`.
4. Transposes q/k/v/o/f1/f2/emb into flat `k × n` int8 buffers once at load,
   keeping each table's per-output-row scale `sw[n]`.
5. Quantizes activations per row (`sa[m]`) and calls
   `lodolite::gemm_i8_shadowed`.
6. With `sa = 1`, checks raw int32 results against a scalar reference and
   asserts the shadowed cycle tuples for the 16³, 32³, 128³ cubes and for
   q/k/v/o `m×96×96`, f1 `m×256×96`, f2 `m×96×256`, logits `m×97×96`.
7. Runs France with per-row activation quantization and reports either exact
   token match or the first divergence (layer, position, table, error).

M1 does **not** implement batching, mesh execution, on-array attention, or an
expanded evaluation set.

## Commands

```sh
cd benchmarks/tiny

# Build
cargo build --release

# Run the harness
cargo run --release -- --model /path/to/TINY.BIN

# Harness unit/parity tests
cargo test --release

# Optional model-dependent test
TINY_BIN=/path/to/TINY.BIN cargo test --release france -- --nocapture
```

## Reporting rule

There are two distinct measurement domains and they are never added together:

- **Accelerator-only:** deterministic virtual cycles, virtual µs, useful MACs,
  U-compute and U-total.
- **Host-measured hybrid:** whole-process wall clock, including simulator time,
  labelled as a host measurement.

Wall-clock measurements are not mixed with virtual cycles.

## Licensing note

The benchmark code is MIT. `TINY.BIN` is derived from ODbL / CC BY-SA data and
is not committed here. `tiny-core` is an external sibling checkout used only as
a phase-0 reference; it is not vendored. Do not copy the model, `tiny-core`
sources, `scenarios.json`, or any third-party evaluation data into this
repository.
