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
