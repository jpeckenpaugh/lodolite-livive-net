# lodolite-livive-net

Deterministic, zero-allocation (`#![no_std]`) Rust simulation of a
weight-stationary systolic NPU clocked at 500 MHz. The default configuration is
a 256-core (16 × 16) INT8 array (0.256 TOPS); v3 generalizes the edge length to
`4, 8, 16, 32, 64` and the arithmetic to INT2, Ternary, INT4, INT8, and INT16.
Built as a transparent, cycle-accurate state machine to inspect integer
wavefronts, pipeline utilization, and quantization behavior.

The crate has **zero dependencies**, forbids `unsafe`, and every clock edge is a
pure state transition. Integration tests and benchmarks are separate crates and
may use `std`.

## Build, test, and benchmark

```sh
# Build the no_std library
cargo build

# Run unit + integration tests (debug and optimized)
cargo test
cargo test --release

# Lints and formatting
cargo fmt --check
cargo clippy --all-targets -- -D warnings

# Verify the portable no_std target
cargo build --target wasm32-unknown-unknown

# Run the manual workload benchmark table
cargo bench --bench workloads

# Run the v2a M-streaming U(T) and tiled-vs-streamed tables
cargo bench --bench streaming

# Run the v2b tiled-vs-streamed-vs-shadowed comparison
cargo bench --bench shadow

# Run the v2c streamed-vs-shadowed-vs-mesh and data-parallel conv tables
cargo bench --bench mesh
```

Benchmark targets are declared with `harness = false`. The workload table
covers a small dense GEMM, a 3×3 valid convolution, and a larger GEMM; the
streaming, shadow, and mesh tables are described below. All four harnesses
(`workloads`, `streaming`, `shadow`, `mesh`) validate every simulator result
against a naive scalar `i32` reference once before timing, warm up, and report
the median of five runs.

### Make targets

For convenience, the repository root has a `Makefile`:

```sh
make help          # list targets
make test          # debug tests
make test-release  # optimized tests
make lint          # fmt --check + clippy -D warnings
make bench         # all four core benchmark harnesses
make tiny          # Tiny 2.1 France, batch 1
make tiny-22       # Tiny 2.1, all 22 scenarios, lockstep batch
make tiny-128      # Tiny 2.1, 128 slots, lockstep batch
make tiny-eval     # MIT one-off fact evaluation
make web           # rebuild the browser WASM
make web-check     # verify committed WASM is byte-identical
make serve         # serve the repo at http://localhost:8000/
make check         # test + lint + web-check
```

Tiny targets default to the sibling checkouts under `../tiny-rs-livive-net`.
Override with `TINY_BIN=...`, `SCENARIOS=...`, or `FACTS=...`.

## Public constants

These are defined once in `src/lib.rs` and remain the defaults for a 16 × 16
INT8 array. Since v3, each `VirtualNpu<DIM, P>` exposes the same values as
associated constants for its own dimensions (`VirtualNpu::<DIM, P>::LOAD_CYCLES`,
etc.), and those are authoritative for non-default instances.

| Constant | Value | Meaning |
|---|---:|---|
| `DIM` | 16 | Default edge length of the square array (rows and columns) |
| `CLOCK_HZ` | 500,000,000 | Virtual clock frequency (500 MHz) |
| `CYCLE_NS` | 2.0 | Nanoseconds per virtual cycle |
| `MACS_PER_CYCLE` | 256 | Raw array MACs per tick (`DIM * DIM`) |
| `LOAD_CYCLES` | 16 | Ticks to shift a full weight tile into the array |
| `FILL_CYCLES` | 15 | Pipeline fill ticks for one compute wave (`DIM - 1`) |
| `COMPUTE_CYCLES` | 47 | Compute ticks per tile, including the output-pin stage (`3 * DIM - 1`) |
| `TILE_COMPUTE_CYCLES` | 47 | Alias of `COMPUTE_CYCLES` |
| `TILE_TOTAL_CYCLES` | 63 | Weight load + compute for one tile (`4 * DIM - 1`) |

## Architecture

The default simulated NPU is a 16 × 16 grid of identical `MacCore`
finite-state machines. Since v3 the grid is `DIM × DIM` and generic over
precision; the default `MacCore<Int8>` is 8 bytes and holds an INT8 activation
latch, a stationary INT8 weight, a shadow INT8 weight, and an `i32` partial-sum
accumulator.

- **Array row = reduction index `k`; column = output channel `n`.** Core
  `(k, n)` parks weight `B[k][n]` and the array computes
  `C[m][n] = Σ_k A[m][k] * B[k][n]`.
- **Activations flow west → east** as `i8` values. **Partial sums flow north →
  south** as `i32` values, exiting through a south output-pin register.
- **Weights load southward** with the north edge fed in reversed logical-row
  order, so after 16 ticks every core holds its final stationary weight.
- **Two-phase stepping.** `VirtualNpu::step` snapshots the entire core grid
  before committing any register, so no value can cross more than one wire in a
  tick. This makes wavefronts exactly inspectable.
- **Deskew rule.** After compute tick `t`, `south_outputs()[n]` holds `C[m][n]`
  for `m = t - 16 - n` when `0 <= m < 16`. The last useful output is ready after
  tick 46, hence 47 compute ticks per tile.
- **Telemetry.** Counters track total, load, compute, and stall cycles plus raw
  and useful MACs. `useful_macs` counts MACs (a full 16 × 16 × 16 tile is 4096,
  not 8192).

### Schedulers

> The v1–v2c sections below describe the **default 16 × 16 INT8** configuration.
> Their 16/31/47/63-tick figures are the `DIM = 16` special case of the v3
> formulas in “v3 — Scalable dimensions and precisions”; 256 in a utilization
> denominator means `DIM × DIM`.

`src/scheduler.rs` provides two allocation-free drivers over caller-owned
buffers:

- `gemm_i8(npu, a, b, c, m, n, k)` — row-major `m×k` by `k×n` into an `m×n`
  accumulator. Tiling order is K-tile → N-tile → M-tile, so each weight tile is
  loaded once and reused across all M tiles. Dimensions need not be multiples of
  16; out-of-range reads are zero and out-of-range writes are skipped.
- `conv3x3(npu, img, kernel, out, h, w)` — valid (no) padding, stride 1, 3×3
  convolution lowered to implicit `im2col`. `K = 9` is padded to 16 and `N = 1`
  to 16; one weight tile is loaded and output positions are processed in tiles
  of 16. The output is `(h - 2) × (w - 2)`, row-major.

Both schedulers reset the datapath before each tile's compute phase, leaving
stationary weights intact. They report only real (padding-excluded) MACs:
`valid_m × valid_n × valid_k` per GEMM tile and `valid_positions × 9` per
convolution tile, so a fully-populated 16 × 16 × 16 GEMM tile contributes 4096.

### v2a — M-streaming (additive)

v2a adds `gemm_i8_streamed` and `conv3x3_streamed` alongside the v1 API. The v1
`gemm_i8`/`conv3x3` implementations, their exact-cycle tests, and their behavior
are **untouched**; callers opt into streaming explicitly.

Instead of isolating every 16-row M tile, the streamed schedulers keep the
K-tile → N-tile order and push the entire **real** M dimension through the array
after one weight load and one datapath reset. There is no reset between output
rows, and M is never rounded up to a multiple of 16.

**Cycle law per weight residency.** One M-value stream forces one weight
residency:

- load: `16` cycles
- compute: `M + 31` cycles (15-tick fill + M rows + 16-tick drain)
- total: `M + 47` cycles

For a full stream of `M = 16T` rows (T M-tiles) this is `16T + 31` compute and
`16T + 47` total. The tiled v1 path on the same shape takes `16 + 47T` total,
because every tile pays an isolated fill/drain.

**Utilization laws.** Compute-only utilization counts only compute cycles:
`U_compute = useful / (compute_cycles × 256) = 16T / (16T + 31)`. Load-inclusive
utilization also charges the one-time weight load:
`U_total = useful / (total_cycles × 256) = 16T / (16T + 47)`. Compute-only
utilization is the right basis for comparing streams to the array's peak;
load-inclusive utilization is the right basis for end-to-end latency.

Checkpoints (N = 16, K = 16 unless noted):

| Case | M | Load | Compute | Total | Useful MACs | U-compute | U-total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T = 1` | 16 | 16 | 47 | 63 | 4,096 | 34.04% | 25.40% |
| `T = 16` | 256 | 16 | 287 | 303 | 65,536 | 89.20% | 84.49% |
| `T = 64` | 1,024 | 16 | 1,055 | 1,071 | 262,144 | 97.06% | 95.61% |
| conv 64×64 | 3,844 | 16 | 3,875 | 3,891 | 34,596 | 3.49% | 3.47% |

`cargo bench --bench streaming` prints two tables: the `U(T)` curve for
`T = 1,2,4,8,16,32,64` (including the theoretical `16T/(16T+31)` and
`16T/(16T+47)` values) and a tiled-vs-streamed comparison for 32³, 128³, and
3×3 valid convolution on 64×64. The benchmark validates every output against a
naive `i32` reference and asserts the exact cycle tuples before printing.

Cycle-derived utilization and virtual µs are exact; simulator wall-clock time is
noisy and is reported as a median of at least five runs after warmup. Treat the
sim/virtual ratio as a host-speed observation, not a hardware property.

### v2b — Shadow weights (additive)

v2b adds `gemm_i8_shadowed` alongside the v1 and v2a APIs. The existing
`gemm_i8`, `conv3x3`, `gemm_i8_streamed`, and `conv3x3_streamed`
implementations and their exact-cycle behavior are **untouched**; callers opt
into shadow preloading explicitly.

Each `MacCore` still occupies **8 bytes** and now carries a `shadow_weight: i8`
in previously unused padding. New control signals are `LoadShadow`,
`ComputeLoadShadow`, and `SwapWeight`; `ComputeLoadShadow` is a full compute
tick that additionally shifts in the next weight tile. The north weight bus is
reused for both active and shadow loads: row 0 reads `BoundaryIn::weight_north`
and rows below read the north neighbor's `weight` or `shadow_weight`. No new
`BoundaryIn` field is needed.

`gemm_i8_shadowed` keeps the v2a tiling order and bit-exact semantics, with
`R = ceil(K/16) * ceil(N/16)` weight residencies. The first residency performs
an explicit 16-tick `load_weight_tile`; every residency then streams `M + 31`
compute ticks. For each non-final residency the first 16 ticks preload the next
tile into the shadow registers while computing. A swap is allowed only **after**
all `M + 31` compute ticks (so `C[M-1][15]` and every other south capture is
complete), after the stream has drained (debug-asserted via a zero `psum`
grid), with a `reset_datapath()` before the one `swap_weights()` tick that
promotes the preloaded tile. Shadow ticks record no useful MACs; each
residency records `M * valid_n * valid_k`, so totals match v1/v2a exactly.

**Cycle law for `R` residencies.** `load = 16 + (R - 1)`,
`compute = R * (M + 31)`, and `total = 16 + R * (M + 31) + (R - 1)`. For `R = 1`
this is cycle-identical to `gemm_i8_streamed`.

Checkpoints (N = 16, K = 16):

| Case | R | M | Load | Compute | Total | Useful MACs | U-total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16³ | 1 | 16 | 16 | 47 | 63 | 4,096 | 25.40% |
| 32³ | 4 | 32 | 19 | 252 | 271 | 32,768 | 47.23% |
| 128³ | 64 | 128 | 79 | 10,176 | 10,255 | 2,097,152 | 79.88% |

Compute-only utilization is unchanged from v2a: shadow loading shifts weight
cost into ticks that already compute, so the useful MACs and compute-cycle
count stay the same. Only U-total improves. The savings over v2a are
`16(R - 1)` hidden load ticks minus the `R - 1` swap ticks that are charged as
load-class cycles, i.e. `15(R - 1)` cycles: 45 for 32³ and 945 for 128³. Each
swap itself still costs one load-class cycle; shadow loading is "free" only in
the sense that it shares compute ticks rather than adding new ones.

`cargo bench --bench shadow` reports the tiled, streamed, and shadowed cycle
counts, virtual µs, utilization, median simulator µs, and the total-cycle delta
versus tiled for 32³ and 128³. Like the other harnesses it validates all three
outputs against a naive scalar `i32` reference and asserts the exact counter
tuples before printing.

### v2c — Mesh, `north_psum`, and K-chain (additive)

v2c adds `BoundaryIn::north_psum`, `LodoliteMesh<2, 2>`, and the mesh
schedulers `gemm_i8_tensor_parallel` and `conv3x3_data_parallel` alongside the
existing v1/v2a/v2b APIs. A zero `north_psum` reproduces every earlier result
exactly, so the existing schedulers and their cycle tuples are untouched.

`LodoliteMesh<2, 2>` owns four independent 16 × 16 `VirtualNpu` tiles (1,024
cores total) and steps all of them on every global tick. Its peak is **512
GMAC/s = 1.024 TOPS** at 500 MHz, and the four grids plus counters occupy about
**8 KiB**. The mesh reports `MeshCounters` (global cycles, load, compute,
stagger, raw/useful MACs, and per-tile snapshots); every tile's
`total_cycles == mesh.cycles` and the summed tile `raw_macs` equals
`cycles × 4 × 256`.

- **Tensor parallelism (`gemm_i8_tensor_parallel`).** `K` is split across the
  two rows and `N` across the two columns. Each pass covers a 32-wide `K` slice
  and a 32-wide `N` slice with four 16 × 16 weight tiles loaded in parallel
  (16 ticks), then resets the four datapaths once. The upper row runs `M + 31`
  compute ticks; when a lower `K` half exists, the lower row stalls for **17
  strict ticks** before running its own `M + 31` ticks, so a chained pass spans
  `M + 48` compute ticks. The coordinator snapshots the upper
  `south_outputs()` before stepping any tile, so the lower north edge sees the
  registered previous-edge partial sum. Capture from the lower row after
  `step()` is `m = T - 33 - n`; the single-half upper row uses `m = T - 16 - n`.
  A `K = 32` pass therefore takes **64 ticks** (47 + 17), not 63 (47 + 16):
  strict pre-edge sampling means the lower tile starts at tick 17.
- **Data parallelism (`conv3x3_data_parallel`).** The `P = (h-2)(w-2)` valid
  output positions are split into four contiguous balanced chunks
  (`P/4 + (i < P%4)`). One kernel weight tile is loaded into all four tiles in
  parallel, and each tile streams `P_i + 31` ticks over its own positions;
  tiles that finish early stall. Nothing is reduced across tiles.

Checkpoints:

| Workload | Mode | Load | Compute | Stagger | Total | Useful MACs | U-total | Virtual |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128³ | streamed single | 1,024 | 10,176 | 0 | 11,200 | 2,097,152 | 73.14% | 22.400 µs |
| 128³ | shadowed single | 79 | 10,176 | 0 | 10,255 | 2,097,152 | 79.88% | 20.510 µs |
| 128³ | tensor mesh | 256 | 2,816 | 272 | 3,072 | 2,097,152 | 66.67% | 6.144 µs |
| conv 64×64 | streamed single | 16 | 3,875 | 0 | 3,891 | 34,596 | 3.47% | 7.782 µs |
| conv 64×64 | data-parallel mesh | 16 | 992 | 0 | 1,008 | 34,596 | 3.35% | 2.016 µs |

**Honest trade-offs.** K-chaining trades 4× the silicon and a 17-tick stagger
for **lower latency on one large GEMM**; it does not raise per-tile efficiency.
The v2b shadowed single tile reaches **79.88%** U-total at 128³ versus
**66.67%** for the mesh, because the mesh spends cycles on partial-sum handoff
and staggered fill. Measured against single-tile streaming, the mesh is about
**3.65×** faster at 128³. Data parallelism raises **throughput for independent
work** (conv 64×64: **≈3.86×**) rather than single-problem utilization; the
mesh U-total there is 3.35% versus 3.47% for one streamed tile. Effective GMAC/s
uses each configuration's own silicon width, so the 128³ mesh reaches about
341 GMAC/s useful versus 94 GMAC/s streamed and 102 GMAC/s shadowed.

`cargo bench --bench mesh` prints both tables with load, compute, stagger, and
total cycles, virtual µs, useful MACs, compute-only and total utilization,
effective GMAC/s, median simulator µs, and speedup versus single-tile
streaming. It validates every output and asserts every counter tuple before
timing, then prints the trade-off note above.

### v3 — Scalable dimensions and precisions

v3 makes the core types generic without changing the default behavior:

```rust
MacCore<P: Precision = Int8>
VirtualNpu<const DIM: usize = 16, P: Precision = Int8>
LodoliteMesh<const ROWS: usize, const COLS: usize, const DIM: usize = 16, P: Precision = Int8>
BoundaryIn<const DIM: usize = 16, P: Precision = Int8>
```

`DIM` may be `4, 8, 16, 32, 64`; the five precisions are INT2, Ternary, INT4,
INT8, and INT16. Element/accumulator registers come from the `Precision` trait
(`i8`/`i32` for the first four, `i16`/`i64` for INT16), and weight-load bandwidth
is modeled through `Counters::weight_bytes_loaded` using packed element size.

All five scheduler entry points (`gemm_i8`, `gemm_i8_streamed`,
`gemm_i8_shadowed`, `conv3x3`, `conv3x3_streamed`) are generic over `DIM` and
`P`; the historical `_i8` names are retained. Cycle formulas generalize
directly: one tile load is `DIM`, a tiled compute is `3*DIM - 1`, a streamed
residency is `M + 2*DIM - 1`, and the mesh K-chain stagger is `DIM + 1`. At
`DIM = 16` every figure reduces to the v1/v2 values above, and the existing
exact-cycle tests are unchanged.

For `DIM < 9` a 3 × 3 convolution is processed as `ceil(9 / DIM)` K residencies
(4 at DIM 4, 2 at DIM 8) so all nine taps fit; `DIM >= 9` remains a single
residency. `VirtualNpu::step` uses an in-place reverse sweep instead of a
whole-grid snapshot, preserving two-phase semantics while keeping the
`64 × 64` stack footprint bounded.

`tests/scaling.rs` covers every precision at every supported DIM through the
tiled, streamed, and shadowed GEMM and convolution paths, plus mesh parity at
non-default dimensions; `docs/DECISIONS.md` §12 is the authoritative contract.

## Live browser demo

<https://lodolite.livive.net/> runs the simulator in the browser via raw
WebAssembly (`web/`). The Tiny 2.1 panel streams a prompt/answer with the linear
layers on `lodolite`; the microbenchmark panel runs shadowed GEMM and tiled
convolution live, and the scaled panel runs a single load/compute tile at a
selectable array size (4–64) and precision (INT2–INT16). Model and scenario data
are bundled under `web/data/` and served same-origin. Virtual cycles are shown
separately from noisy browser wall-clock. Build with `web/build.sh`; see
`docs/WEB_DEMO.md`.

## End-to-end Tiny 2.1 benchmark

`benchmarks/tiny/` is a standalone integration benchmark that runs the Tiny 2.1
transformer with its linear layers on `lodolite`. It is independent of the root
package (`[workspace]` of its own) and does not change the crate's dependency
graph. The Rust `tiny-core` implementation is the golden reference; the model
file and scenario data stay external and are never committed.

```sh
cd benchmarks/tiny

# Batch 1 (France latency)
cargo run --release -- --model /path/to/TINY.BIN

# All 22 scenarios in one lockstep process
cargo run --release -- \
  --model /path/to/TINY.BIN \
  --scenarios /path/to/scenarios.json --batch 22

# 128 slots (cycles 22 scenarios), single labelled host run
cargo run --release -- \
  --model /path/to/TINY.BIN \
  --scenarios /path/to/scenarios.json --batch 128
```

The benchmark reports two separate domains: deterministic accelerator-only
cycles/virtual µs/utilization, and host-measured wall-clock/TTFT/tokens/s with
the simulator included. It validates token-for-token agreement with the CPU
reference before accepting accelerator results. See
`docs/TINY_BENCHMARK.md` for the contract and
`docs/TINY_BENCHMARK_RESULTS.md` for representative results.

Key finding: Tiny's batch-1 autoregressive decode is ~3% array utilization, as
expected for a single-row stream. Batched prefill and lockstep decode lift the
linear-layer utilization to ~44–64% while preserving token identity on all 22
scenarios. Per-output-row weight scales and per-token activation scales factor
out of the reduction, so the array's int8×int8→int32 accumulation is exact; the
only new numerical error is activation quantization.

## Deviations from `concept.md`

`docs/DECISIONS.md` is authoritative where it disagrees with `concept.md`. The
main deliberate deviations are:

1. **47 compute cycles** come from an explicit south output-pin register, not
   from 46 pipeline ticks. Reported total-cycle and virtual-time figures include
   weight load (one 16-tick tile load for A/B, 64 loads for C); compute-only
   figures are shown alongside them.
2. **`src/core.rs` is named `src/mac.rs`** so it does not shadow the `core`
   crate under `no_std`.
3. **Per-core footprint is 8 bytes** (not ~12); the full grid is about 2 KiB.
   The original "~12 bytes / ~3 KB" text was approximate.
4. **No saturation is implemented or reachable.** The specification's use of
   "saturation" is treated as exercising extreme values; the accumulator bound
   is `16 * 128 * 128 = 262_144`, which fits in `i32`.
5. **Scenario B uses valid padding** (62 × 62 output), which is what yields 241
   output tiles.
6. **Grayscale `u8 → i8` mapping is `p as i16 - 128`**, applied by the caller or
   benchmark.

See `docs/DECISIONS.md` for the full contract and rationale.
