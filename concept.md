# Concept: `lodolite` — Deterministic `#![no_std]` Virtual NPU (`16 × 16` Systolic Array)

> *Like holding a polished garden quartz sphere up to the light to examine the 3D crystalline structures suspended inside: `lodolite` turns an opaque hardware neural accelerator into a transparent, deterministic state machine where every register, wire, and diagonal wavefront is inspectable on every clock tick.*

---

## 1. Objective & Scope
Build **`lodolite`**, a cycle-accurate, bit-exact, zero-allocation (`#![no_std]`) Rust simulation of a minimal, low-power Neural Processing Unit (NPU) accelerator.

The target virtual silicon specification is a **256-core (`16 × 16`) weight-stationary systolic array** clocked virtually at **500 MHz** (**0.256 TOPS / 256 GOPS** at `INT8`). Rather than acting as an opaque black-box matrix library, `lodolite` models physical synchronous hardware logic as a pure Finite State Machine (FSM) to inspect `INT8` wavefront propagation, pipeline bubbles, weight-stationary amortization, and quantization overflow behavior—and to benchmark virtual hardware performance against host execution (e.g., Apple Silicon M4).

---

## 2. Core Architectural Principles
* **Deterministic Synchronous State Machine:** Every Processing Element (`MacCore`) is a pure, deterministic FSM (`Copy + Clone + Default`). Zero heap allocation (`alloc`), zero OS dependencies, zero `unsafe` code (`#[forbid(unsafe_code)]`), and no per-core control branching.
* **Strict Two-Phase Clock Step:** To mirror physical edge-triggered flip-flops and prevent data teleportation across wires within a single loop iteration, every global `step()` enforces two distinct phases:
  1. **Combinational Read Phase:** Snapshot the current output latches (`act_latch`, `psum_latch`) across all 256 cores.
  2. **Synchronous Clock Edge:** Mutate all 256 cores simultaneously using only the snapshotted outputs from their West (`c - 1`) and North (`r - 1`) neighbors (or array boundary edges).
* **Weight-Stationary Dataflow:**
  * **Weights ($w$):** Parked inside each core's local `i8` register across compute waves (`ControlSignal::LoadWeight` shifts weights top-to-bottom over 16 cycles).
  * **Activations ($a$):** Stream West $\rightarrow$ East (`i8`) across rows.
  * **Partial Sums ($p$):** Accumulate North $\rightarrow$ South (`i32` internal accumulator width to prevent overflow across 16-deep columns) and exit at the South edge (`row 15`).
* **L1-Resident Footprint:** At ~12 bytes per `MacCore`, the entire `16 × 16` systolic grid occupies **~3 KB** on the stack or `.bss`, ensuring 100% L1 data cache residency during host benchmarks and seamless compilation to WebAssembly (`wasm32-unknown-unknown`) if desired.

---

## 3. Dataflow & Timing Invariants (`16 × 16` Tile)
Multiplying an input activation tile $A_{16 \times 16}$ by stationary weights $B_{16 \times 16}$ requires **systolic skewing**: row $r$ of $A$ enters column `0` delayed by $r$ virtual clock cycles so activations and partial sums meet diagonally across the grid.

| Phase | Virtual Cycles | Hardware Operation |
| :--- | :--- | :--- |
| **Weight Load** | `16 cycles` | Shift $16 \times 16$ `i8` weight tile North $\rightarrow$ South into stationary registers. |
| **Pipeline Fill** | `15 cycles` | Diagonal wavefront propagates from `(0, 0)` to `(15, 15)`. |
| **Compute & Drain** | `32 cycles` | Full diagonal engagement (`16` cycles) + bottom-edge drain (`16` cycles). |
| **Total GEMM Tile** | **`47 cycles`** *(compute)* / **`63 cycles`** *(with load)* | Executes $16^3 = 4,096$ useful MACs ($8,192$ ops) per tile. |

* **Virtual Clock Accounting:** `1 cycle = 2.0 ns` (at `500 MHz`). Telemetry tracks **total virtual cycles** (including pipeline fill/drain bubbles and weight-reload overhead), **total raw MAC operations** (`cycles × 256`), **useful MACs**, and **effective array utilization** (`useful_macs / (cycles * 256)`).
* **Full Observability ("Crystal Inspection"):** Expose read-only inspection hooks (`core_state(r, c)`, activation/partial-sum grid snapshots per tick) so external visualizers, tests, or debugging harnesses can trace individual waves passing through the array without altering timing or state.

---

## 4. Repository & Crate Structure
Structure `lodolite` as a clean `#![no_std]` library crate with a `std` integration test and benchmark harness:

```text
lodolite/
├── Cargo.toml           # Zero runtime dependencies; std/criterion only in [dev-dependencies]
├── concept.md           # Architectural specification & invariants
├── src/
│   ├── lib.rs           # #![no_std] crate root, hardware constants (DIM=16, CLOCK_HZ=500_000_000)
│   ├── core.rs          # MacCore struct, ControlSignal enum (Stall, LoadWeight, Compute), tick()
│   ├── array.rs         # VirtualNpu [[MacCore; 16]; 16], two-phase step(), telemetry & grid inspection
│   └── scheduler.rs     # Systolic input skewer, output deskewer, and tiled GEMM / im2col driver
├── tests/
│   └── bit_exact.rs     # Verify systolic outputs against naive i32 reference GEMM
└── benches/
    └── workloads.rs     # Host wall-clock vs. virtual 500 MHz time benchmarks

```

---

## 5. Benchmark Scenarios & Metrics

Implement three deterministic benchmark workloads comparing **Host Wall-Clock Time** against **Virtual NPU Time (`cycles × 2.0 ns`)**:

1. **Scenario A — Single-Tile Edge Audio Frame (`16 × 16` GEMM):**
* 1 MFCC audio frame passed through a single dense layer (`1 tile`, `47` compute cycles = `94 ns` virtual time). Measures baseline state-machine step overhead and LLVM SIMD auto-vectorization.


2. **Scenario B — Spatial Edge-Detection Convolution (`3 × 3` Kernel on `64 × 64` Grayscale Image):**
* `im2col`-packed into `241` tiles of `16 × 16` (`~11,327` compute cycles = `22.65 µs` virtual time). Measures streaming throughput where a single stationary weight tile is loaded once and reused across all 241 tiles.


3. **Scenario C — Tiled Micro-MLP / Transformer FFN Layer (`128 × 128` `INT8` MatMul):**
* Decomposed into $8 \times 8 \times 8 = 512$ tiles (`24,064` compute cycles + `64` weight-tile reloads = `25,088` total cycles / `50.18 µs` virtual time). Measures **weight-stationary amortization** and real vs. theoretical peak (`256 GOPS`) utilization.



---

## 6. Acceptance Criteria for Implementation

1. **Strict `#![no_std]` & Safety:** Library crate compiles cleanly under `#![no_std]` and `#![forbid(unsafe_code)]` with zero runtime dependencies and zero compiler warnings.
2. **Bit-Exact Verification:** `tests/bit_exact.rs` confirms 100% numerical identity between `lodolite`'s skewed systolic execution and a standard $C = A \times B$ integer reference across randomized `i8` matrices, including extreme saturation boundaries (`-128` and `127`).
3. **Transparent Telemetry & Benchmark Report:** Running the benchmark suite outputs a clear comparison table reporting **Workload**, **Virtual Cycles**, **Virtual NPU Time (µs)**, **Host Wall-Clock Time (µs)**, **Effective GOPS**, and **Array Utilization (%)** across all three scenarios.




---

## Revision 01 — Scaling via Folding & Divide-and-Conquer

**Status:** **v2a, v2b, and v2c are implemented** — `gemm_i8_streamed` and `conv3x3_streamed` ship as additive APIs with the `U(T)` report in `benches/streaming.rs`; shadow weights ship as the additive `gemm_i8_shadowed` scheduler with its report in `benches/shadow.rs`; and the `LodoliteMesh<2, 2>` tensor/data-parallel drivers ship with `BoundaryIn::north_psum` and the report in `benches/mesh.rs`. The v1 specification in §1–§6 and its implemented baseline remain authoritative; the v2 acceptance criteria below are unchanged.

### 1. Scale Model & Reference Numbers

`TOPS` counts two operations per MAC; `GMAC/s` counts MACs. These units are not interchangeable.

| Configuration | Cores | MACs / cycle | GMAC/s @ 500 MHz | TOPS | Grid state |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single `VirtualNpu` (v1) | 256 | 256 | 128 | 0.256 | ~2 KiB |
| `LodoliteMesh<2, 2>` | 1,024 | 1,024 | 512 | 1.024 | ~8 KiB |

Rather than enlarging one systolic grid into a monolithic `32×32` block (which lengthens fill/drain and wastes lanes on small filters), scale `lodolite` with two complementary divide-and-conquer patterns.

### 2. Spatial Scaling — `LodoliteMesh<2, 2>`

Keep the verified `16×16` `VirtualNpu` intact and wrap four instances in a deterministic `LodoliteMesh<2, 2>` coordinator. Each tile retains its own two-phase `step()`; the coordinator sequences tiles in a fixed order so results remain bit-exact.

* **Tensor-Parallel Mode (large GEMMs):**
  * **N-split:** Split output channels across twin columns — `N ∈ [0, 16)` and `[16, 32)` — and broadcast the same West → East activations to both.
  * **K-chain:** Feed the upper tile's registered South output pins into the lower tile's North edge to reduce `K = 32` in one pass. This requires extending `BoundaryIn` with `north_psum: [i32; DIM]`; v1 hardcodes a zero North boundary.
  * **Timing:** The lower tile must start **17 ticks after** the upper tile so the registered `south_outputs()` arrives exactly when its row 0 needs it under strict pre-edge sampling. A `K = 32` pass therefore takes **64 ticks** (47 + 17-tick stagger), not 47. Once filled, a stream of M rows exits at roughly one C row per tick, approaching ~100% steady-state utilization; the first and last rows still pay fill/drain.
* **Data-Parallel Mode (small convolutions):** Dispatch independent filters or spatial patches to each quadrant. This raises aggregate throughput ~4×, but **does not improve per-tile utilization**; each quadrant retains its own internal padding.
* **Determinism:** Chained tiles must read the registered South output (previous-tick latch), never a same-tick combinational path.

### 3. Temporal Folding — Wave Chaining & Shadow Weights

Fold consecutive M-tiles across time on the *same* silicon so fill and drain overlap:

* **Back-to-Back Wave Streaming:** Stream tile `M+1` into row 0 at tick 16, behind tile `M`'s diagonal wavefront, instead of flushing for 47 ticks. For `T` consecutive M-tiles sharing one stationary weight tile, the stream costs `16T + 31` cycles (15-tick fill + 16-tick final drain).
* **Utilization law:** On a compute-only basis (weights already resident or shadow-preloaded), `U(T) = 4096T / (256 · (16T + 31)) = 16T / (16T + 31)`. This yields **34.0% at `T = 1`**, **89.2% at `T = 16`**, and **98.1% at `T = 100`** — so “~90%” is an asymptote for long streams, not a single-tile result. If the one-time 16-cycle load is also counted, the denominator becomes `16T + 47` (**84.5% at `T = 16`**); shadow preloading is what removes that term.
* **Prerequisite:** All `T` tiles must share the same `(K, N)` weight tile, and the scheduler must **not** call `reset_datapath()` between streamed tiles (only before the stream). Deskew is unchanged from v1.
* **Batch-1 caveat:** MLPerf Tiny models are batch-1; dense layers have `M = 1` and cannot amortize fill/drain. The ~90% figure applies to convolution/spatial streams and multi-row GEMMs. Reports must show the `U(T)` curve rather than a single number.
* **Shadow Weight Preload:** Add `shadow_weight: i8` to each `MacCore`; it fits the existing 2 padding bytes, so the core stays **8 bytes**. The next weight tile may shift down during active compute, but the actual swap may occur only when **no in-flight partial sums depend on the outgoing weights** — i.e. at a drained or staggered tile boundary. This hides the 16-cycle `LOAD_CYCLES` latency; it cannot swap weights mid-accumulation.

### 4. Benchmark Targets & Baselines

The correct performance class is **0.256 TOPS** for a single tile and **1.024 TOPS** for the mesh — comparable to an **Arm Ethos-U55** (`0.1–0.5 TOPS`) or **ST Neural-ART** (`0.6 TOPS`) micro-NPU. The workloads below are **shape-compatible proxies** until real weights, datasets, quantization, and accuracy gates are imported.

| Benchmark Model | Architecture & Size | `INT8` MACs / Inference | Ideal Latency, Single (µs) | Ideal Latency, Mesh (µs) | Why It Fits `lodolite` |
| --- | --- | ---: | ---: | ---: | --- |
| **1. MLPerf Tiny Keyword Spotting (DS-CNN)** | Depthwise-separable CNN (`38.6K` params, Google Speech Commands) | **~2.7 MMACs** | 21.1 | 5.3 | Exercises dense `1×1` pointwise GEMMs plus low-channel `3×3` depthwise layers. |
| **2. MLPerf Tiny Visual Wake Words (MobileNetV1 `0.25×`)** | `96×96×3` binary person detector (`~220K` params, `INT8`) | **~7.5 MMACs** | 58.6 | 14.6 | Showcases N-split tensor parallelism across `64`–`256`-channel bottleneck layers. |
| **3. Nano-Transformer / Tiny-Vocoder Block (`128`-dim)** | 2-layer `INT8` MLP / attention block (`d_model = 128`) | **~4.2–8.4 MMACs** | 32.8–65.6 | 8.2–16.4 | Square/rectangular GEMM workload for `U(T)` wave chaining and shadow-weight amortization. |

Ideal latencies assume 100% utilization. Realistic latency must divide by the achieved `U(T)`; for example, a single tile at the v1 isolated-tile utilization of 34.0% takes ~62 µs for 2.7 MMACs. The transformer MAC count depends strongly on sequence length and must be pinned per benchmark configuration.

**External baselines:** MLPerf Tiny v1.3/v1.4 published latency and duty-cycle figures (Cortex-M4F, Ethos-U55, Syntiant NDP120), OpenMV AE3 (dual Ethos-U55), naive scalar Rust `i32`, Apple Accelerate (`BNNS`/`vDSP`) on M4, and WebAssembly SIMD in-browser on `lodolite.livive.net`.

### 5. Metrics to Capture Side-by-Side

1. **Virtual-Silicon Latency (µs @ 500 MHz):** Compare exact cycle-derived latency against published microcontroller and micro-NPU tables, stating the utilization basis.
2. **Array Utilization (`useful_macs / raw_macs`):** Report both compute-only and load-inclusive bases (v1: 34.04% vs 25.40% for an isolated tile) and the `U(T)` streaming curve.
3. **Host Simulation Ratio (`wall_clock_ns / virtual_ns`):** Measures how close the zero-allocation Rust state machine runs to real-time 500 MHz hardware on M4 native ARM64 vs `wasm32-unknown-unknown`. v1 measures roughly **55–60× slower** than virtual silicon; the target is to reduce this ratio, not to assume it is below 1.
4. **Determinism:** Virtual cycles and outputs are exact; wall-clock metrics are noisy and must be reported as a median with variance.

### 6. v2 Acceptance Criteria

1. **Safety & portability preserved:** `#![no_std]`, `#![forbid(unsafe_code)]`, zero runtime dependencies, warning-free on stable; v1 gates continue to pass.
2. **North-psum boundary:** `BoundaryIn::north_psum` is implemented and unit-tested; a zero boundary reproduces v1 results exactly.
3. **K-chain bit-exactness:** A `K = 32` tensor-parallel pass matches a naive `i32` reference for full tiles, extreme values (`-128`, `127`), and non-multiple dimensions, using the 17-tick lower-tile stagger.
4. **M-stream scheduler:** Streaming `T = 1..=64` M-tiles through one weight tile is bit-exact, performs no inter-tile datapath reset, and emits a measured `U(T)` curve matching the compute-only `16T / (16T + 31)` model (and the `16T / (16T + 47)` model when the initial load is counted).
5. **Shadow weights:** Preload occurs during compute, the swap is proven safe at a drained/staggered boundary, results remain bit-exact, and `size_of::<MacCore>() == 8` is asserted.
6. **Mesh determinism:** Tensor-parallel and data-parallel modes produce identical results across repeated runs and match per-tile reference executions.
7. **Reporting:** The benchmark suite reports ideal and utilization-adjusted latency, both cycle bases, simulator throughput, and the host simulation ratio; MLPerf proxies are explicitly labeled.
8. **Documentation:** `docs/DECISIONS.md` and `README.md` are updated to match the accepted v2 interfaces.

