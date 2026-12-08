# lodolite — Implementation Decisions (PM Rulings)

Authoritative contract for all implementers. Derived from `concept.md` after
interrogation. Where this document disagrees with `concept.md`, **this document
wins**; deviations are deliberate and listed in §8.

## 1. Crate layout & build

- Package name `lodolite`, manifest at repo root (`/Users/jarad/git/lodolite-livive-net/Cargo.toml`).
- `edition = "2021"`, `rust-version = "1.70"`, `license = "MIT"`, **zero dependencies** and **zero dev-dependencies**.
- `src/lib.rs` starts with `#![no_std]`, `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`.
  No `std` feature. Integration tests (`tests/`) and benches are separate crates and may use `std`.
- Spec's `src/core.rs` is renamed **`src/mac.rs`** to avoid shadowing the `core` crate under `no_std`.
- `.gitignore` contains `/target`; commit `Cargo.lock`.

## 2. Constants (`src/lib.rs`, default 16 × 16 INT8 configuration)

> These crate-level constants remain the default-instance values. Since v3, use
> the per-instance associated constants on `VirtualNpu<DIM, P>` for non-default
> arrays; see §12.

```rust
pub const DIM: usize = 16;
pub const CLOCK_HZ: u64 = 500_000_000;
pub const CYCLE_NS: f64 = 2.0;
pub const MACS_PER_CYCLE: u64 = 256;   // DIM * DIM
pub const LOAD_CYCLES: u64 = 16;       // DIM
pub const FILL_CYCLES: u64 = 15;       // DIM - 1
pub const COMPUTE_CYCLES: u64 = 47;    // 3*DIM - 1, incl. output-pin stage
pub const TILE_COMPUTE_CYCLES: u64 = 47;
pub const TILE_TOTAL_CYCLES: u64 = 63; // LOAD + COMPUTE (4*DIM - 1)
```

## 3. Dataflow & index orientation

- **Array row = reduction index `k`; array column = output channel `n`.** Core `(k, n)` parks weight `B[k][n]`.
- Computed product: `C[m][n] = Σ_{k=0..15} A[m][k] * B[k][n]`. `A` is `M×K`, `B` is `K×N`, `C` is `M×N`.
- At compute tick `t` (0-based from compute start), boundary input to array row `k` is:
  `west[k] = A[m][k]` where `m = t - k`, for `0 <= m < 16`; otherwise `0`.
  (Equivalently: the stream for row `k` is column `k` of `A`, delayed by `k` ticks.)
- PE `(k, n)` performs its product at `t = m + k + n`; the partial sum for `(m, n)` reaches row 15 at `t = m + n + 15` and the **south output register at `t = m + n + 16`**.
- Deskew rule: after calling `step()` for tick `t`, `south_outputs()[n]` holds `C[m][n]` for `m = t - 16 - n` when `0 <= m < 16`.
- Last useful output `C[15][15]` is readable after tick `t = 46`. **Compute spans ticks `0..=46` = 47 steps.**

## 4. `MacCore` (`src/mac.rs`)

```rust
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MacCore {
    pub act_latch: i8,
    pub weight: i8,
    pub psum: i32,       // psum IS the accumulator and the south-neighbor-readable latch
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ControlSignal { #[default] Stall, LoadWeight, Compute }

impl MacCore {
    pub const fn new() -> Self; // all zero
    /// Pure FSM tick. Inputs are the *previous* tick's snapshots from neighbors.
    pub fn tick(&mut self, ctrl: ControlSignal, west_act: i8, north_psum: i32, north_weight: i8);
}
```

Per-signal semantics (exclusive; no overlap):
- `Stall`: no register changes.
- `LoadWeight`: `weight = north_weight`; `act_latch` and `psum` unchanged.
- `Compute`: `act_latch = west_act`; `psum = north_psum + (west_act as i32) * (weight as i32)`.
- No saturation, no requantization. Max `|psum| = 16 * 128 * 128 = 262_144`, fits `i32`. Document this bound.
- `Default` means all-zero; zero weights are valid. No per-core `loaded` flag.

## 5. `VirtualNpu` (`src/array.rs`)

```rust
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoundaryIn { pub west: [i8; DIM], pub weight_north: [i8; DIM] }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreState { pub row: usize, pub col: usize, pub act_latch: i8, pub weight: i8, pub psum: i32 }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub total_cycles: u64, pub load_cycles: u64, pub compute_cycles: u64,
    pub stall_cycles: u64, pub raw_macs: u64, pub useful_macs: u64,
}

pub struct VirtualNpu { /* private: cores, south_out, east_out, counters */ }

impl VirtualNpu {
    pub const fn new() -> Self;
    pub fn step(&mut self, ctrl: ControlSignal, input: BoundaryIn);
    pub fn south_outputs(&self) -> [i32; DIM];
    pub fn east_outputs(&self) -> [i8; DIM];
    pub fn core_state(&self, row: usize, col: usize) -> CoreState; // panics if out of bounds
    pub fn activation_grid(&self) -> [[i8; DIM]; DIM];
    pub fn psum_grid(&self) -> [[i32; DIM]; DIM];
    pub fn counters(&self) -> Counters;
    pub fn reset_counters(&mut self);
    pub fn record_useful(&mut self, macs: u64);
    pub fn reset_datapath(&mut self); // zero act_latch + psum grid, south_out, east_out; keep weights + counters
    pub fn virtual_time_ns(&self) -> u64;            // total_cycles * 2
    pub fn utilization_ppm(&self) -> u64;            // useful_macs * 1e6 / raw_macs (0 if raw == 0)
    pub fn compute_utilization_ppm(&self) -> u64;    // useful_macs * 1e6 / (compute_cycles * 256)
}
impl Default for VirtualNpu { /* new() */ }
```

Two-phase `step()` is mandatory:
1. **Snapshot** the entire `cores` grid (`let snap = self.cores;` — 2 KiB stack, `Copy`).
2. **Commit** all writes using only `snap` + `input`.
3. Compute phase, for each `(r, c)`:
   - `west_act = if c == 0 { input.west[r] } else { snap[r][c-1].act_latch }`
   - `north_psum = if r == 0 { 0 } else { snap[r-1][c].psum }`
   - `north_weight = if r == 0 { input.weight_north[c] } else { snap[r-1][c].weight }`
   - call `self.cores[r][c].tick(ctrl, west_act, north_psum, north_weight)`
4. On `Compute` only: `south_out[c] = snap[DIM-1][c].psum` (output-pin stage, hence the 47th tick); `east_out[r] = self.cores[r][DIM-1].act_latch` after commit (debug only).
5. Every `step()` increments `total_cycles`, exactly one of `load/compute/stall_cycles`, and `raw_macs += 256`.

All counters `u64`. No per-core control branching (uniform edge predicates are fine).

**Weight-load reversal:** the caller feeds `weight_north` so that row `r` settles on original `B[r]`.
At load tick `t` (`0..16`), the scheduler passes **logical row `DIM-1-t`**. After 16 ticks core `(r, c)` holds `B[r][c]`.
Provide a helper on `VirtualNpu` if useful, e.g. `load_weight_tile(&mut self, w: &[[i8; DIM]; DIM])`.

## 6. Scheduler (`src/scheduler.rs`, no allocation, caller-owned buffers)

```rust
/// Row-major a: m×k, b: k×n, c: m×n. `c` must be zeroed by caller; results accumulate into it.
pub fn gemm_i8(npu: &mut VirtualNpu, a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize);

/// Valid (no) padding, stride 1, 3×3. `img` is h×w row-major i8 (grayscale already centered p-128),
/// `out` is (h-2)×(w-2) row-major i32, zeroed by caller. Accumulates.
pub fn conv3x3(npu: &mut VirtualNpu, img: &[i8], kernel: &[i8; 9], out: &mut [i32], h: usize, w: usize);
```

- Tiling: `ceil(M/16) × ceil(N/16) × ceil(K/16)`; loop order **K-tile → N-tile → M-tile** so each `B` tile loads once and is reused across all M tiles. Out-of-range reads return `0`; out-of-range writes are skipped. No padding buffers materialized.
- Per tile: 16 `LoadWeight` steps (reverse row order per §5), then `npu.reset_datapath()`, then 47 `Compute` steps; capture via deskew rule in §3; `npu.record_useful(valid_m * valid_n * valid_k)` per completed tile (real MACs, **excluding padding**). The datapath reset isolates tiles so intermediate state never depends on prior tiles.
- `conv3x3` is im2col on the fly: `A[m][kk] = img[(m/w_out + kk/3) * w + (m%w_out + kk%3)]`, `B[kk][0] = kernel[kk]`, `K=9` padded to 16, `N=1` padded to 16. Output positions `m = 0..(h-2)*(w-2)`.
- Stack scratch: skew staging uses fixed local arrays only (`[[i8; 16]; 16]` max); document stack usage. Never `alloc`.
- `useful_macs` counts MACs, not ops: a 16×16×16 tile = 4096, not 8192.

## 7. Verification & benchmarks

- `tests/bit_exact.rs`: naive `i32` triple-loop reference; compare element-by-element for:
  all-zero, identity, all-127, all-(-128), checkerboard ±127, mixed extremes, and ≥16 fixed-seed
  xorshift cases; sizes 16³, 32³, and non-multiples (e.g. 17×19×23). Also array-level skew/deskew
  test and `conv3x3` vs naive conv test. Deterministic seeds only; no dependencies.
- `benches/workloads.rs` with `[[bench]] harness = false`; manual warmup + median of ≥5 runs via
  `std::time::Instant`; `core::hint::black_box`. Prints the report table to stdout.
- **Metrics:** `Effective GOPS = useful_macs * 2 / host_reference_seconds / 1e9` where the host
  reference is a naive scalar `i32` kernel on the same inputs (release build);
  `Utilization (%) = useful_macs / (total_cycles * 256) * 100`. Also report `Sim GOPS =
  useful_macs * 2 / simulator_seconds / 1e9` for the state-machine execution itself.
- **Scenario definitions** (report both compute and total cycles):
  - **A** 16×16×16 dense: compute 47, total 63, useful 4,096, virtual 126 ns.
  - **B** conv 3×3 valid on 64×64, N=1, K=9→16: 241 tiles, compute 11,327, loads 16 (one weight tile), total 11,343, useful 3,844×9 = 34,596 (padding excluded), virtual 22.686 µs.
  - **C** 128×128×128: 512 tiles, compute 24,064, 64 loads = 1,024, total 25,088, useful 2,097,152, virtual 50.176 µs.
- Report rows must show: Workload, Tiles, Compute Cycles, Total Cycles, Virtual NPU Time (µs),
  Host Reference (µs), Simulator (µs), Effective GOPS, Sim GOPS, Utilization (%), Compute Util (%).

## 8. Deliberate deviations from `concept.md` (approved by human)

1. Compute is derived as 47 via the explicit `south_out` output-pin register. Reported
   virtual times and total-cycle figures **include** weight load (one 16-tick tile load for
   A/B, 64 loads for C); compute-only cycle figures are reported alongside them.
2. `src/core.rs` → `src/mac.rs`.
3. Per-core footprint is 8 bytes (not ~12); the grid is ~2 KiB. The "~12 bytes / ~3 KB" text is approximate.
4. No saturation is reachable or implemented (spec's use of "saturation" is treated as "extreme values").
5. Scenario B uses valid padding (62×62 output), which is what yields 241 tiles.
6. Grayscale `u8 → i8` mapping is `p as i16 - 128`, applied by the caller/bench.

## 9. v2a — M-streaming scheduler (accepted)

Additive API; the v1 `gemm_i8`/`conv3x3` implementations and their exact-cycle tests remain unchanged.

```rust
pub fn gemm_i8_streamed(npu: &mut VirtualNpu, a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize);
pub fn conv3x3_streamed(npu: &mut VirtualNpu, img: &[i8], kernel: &[i8; 9], out: &mut [i32], h: usize, w: usize);
```

Semantics:

- Loop order is **K-tile → N-tile → one continuous M stream**. A weight change forces a new stream.
- Per `(k_tile, n_tile)`: load the weight tile (16 ticks), call `reset_datapath()` **once**, then run a single compute loop of **`M + 31` ticks** where `M` is the number of *real* output rows (never rounded up to 16). No `reset_datapath` between rows.
- West input at tick `t`: row `kk` receives `A[(t - kk)][k_tile*16 + kk]` when `0 <= t - kk < M`, else `0`.
- Capture after each `step()`: for `n in 0..16`, `m = t - 16 - n`; if `0 <= m < M` and `n_tile*16 + n < N`, accumulate `south_outputs()[n]` into `C[m*N + n_tile*16 + n]`. Each `(t, n)` yields exactly one `(m, n)`, so no duplicates.
- Cycle accounting per residency: **load 16, compute `M + 31`, total `M + 47`**. For `M = 16T`: compute `16T + 31`, total `16T + 47`.
- The array self-drains: after the final `M + 31` tick every `psum` is zero, so valid outputs cannot be contaminated by the previous stream. The per-residency reset is for isolation/observability, not correctness.
- `useful_macs`: record once per residency as `M * valid_n * valid_k`, where `valid_n = min(16, N - n_tile*16)` and `valid_k = min(16, K - k_tile*16)`. Summed over all residencies this is exactly `M*N*K` (padding excluded).
- `conv3x3_streamed`: `M = (h-2)*(w-2)` real positions, `K = 9` padded to 16, `N = 1` padded to 16; compute `M + 31`, total `M + 47`, useful `M * 9`; only column 0 is captured.
- Buffers, accumulation-into-caller, panic and `no_std` contracts are identical to v1. No `alloc`.

Checkpoints (N = 16, K = 16, one residency):

| Case | M | Load | Compute | Total | Useful MACs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16×16×16 | 16 | 16 | 47 | 63 | 4,096 |
| 32×16×16 | 32 | 16 | 63 | 79 | 8,192 |
| T = 16 stream | 256 | 16 | 287 | 303 | 65,536 |
| T = 64 stream | 1,024 | 16 | 1,055 | 1,071 | 262,144 |
| conv 64×64 | 3,844 | 16 | 3,875 | 3,891 | 34,596 |

- Utilization bases: compute-only `useful / (compute_cycles * 256)`; load-inclusive `useful / (total_cycles * 256)`. The `16T/(16T+31)` and `16T/(16T+47)` laws describe these respectively for a full `M = 16T` stream.
- `benches/streaming.rs` (`harness = false`) reports `T = 1,2,4,8,16,32,64` with tiled-vs-streamed comparison; cycle-derived utilization is exact, wall-clock is median-of-≥5.
- `tests/streaming.rs` asserts the counter tuples and bit-exact equivalence to the naive reference for `T = 1..=64`, non-multiple `M`, `K > 16`, `N > 16`, extreme values, and `conv3x3_streamed` on non-square images.

## 10. v2b — Shadow weights (accepted)

Additive scheduler, but an intentional interface extension: `MacCore` gains a public field, `ControlSignal` gains variants, and `VirtualNpu` gains helpers. External exhaustive matches/struct literals must be updated.

### 10.1 Registers and FSM

```rust
pub struct MacCore {
    pub act_latch: i8,
    pub weight: i8,
    pub shadow_weight: i8, // NEW; fits existing padding, core stays 8 bytes
    pub psum: i32,
}
```

- `MacCore::tick_with_shadow(ctrl, west_act, north_psum, north_weight, north_shadow)` is the full FSM.
- `MacCore::tick(...)` remains as a v1-compatible wrapper with `north_shadow = 0`; it `debug_assert!`s that `ctrl` is not a shadow variant.
- New signals, exclusive per tick:
  - `LoadShadow`: `shadow_weight = north_shadow`; `act_latch`, `weight`, `psum` unchanged.
  - `ComputeLoadShadow`: `act_latch = west_act`; `psum = north_psum + west_act * weight`; `shadow_weight = north_shadow`. **This is a compute tick and MUST drive the south output-pin stage.**
  - `SwapWeight`: `weight = shadow_weight`; all other registers unchanged. Costs one cycle.
- `ControlSignal::is_compute()` returns true for `Compute` and `ComputeLoadShadow`. `VirtualNpu::step` uses it for the south output-pin/east-output block and for `compute_cycles`; the array must not gate the pin on `== Compute` alone.
- `BoundaryIn::weight_north` is the single **north weight bus**. On `LoadWeight` it feeds `weight`; on `LoadShadow`/`ComputeLoadShadow` it feeds `shadow_weight`. No new `BoundaryIn` field. Row 0 reads `input.weight_north[c]`; row `r > 0` reads `snap[r-1][c].shadow_weight`.
- Shadow shift is safe on any tick because compute never reads `shadow_weight`. It uses the same reversed-row feed as active loading: at shift tick `t` (`0..16`) present logical row `DIM-1-t`, so after 16 ticks core `(r,c)` holds `w[r][c]`.

### 10.2 Helpers and reset semantics

- `load_shadow_tile(&[[i8; DIM]; DIM])`: 16 `LoadShadow` ticks, reversed feed.
- `swap_weights()`: one `SwapWeight` tick.
- `shadow_grid() -> [[i8; DIM]; DIM]` for inspection; do **not** add shadow to `CoreState`.
- `reset_datapath()` clears `act_latch`, `psum`, `south_out`, `east_out` but **preserves** `weight` and `shadow_weight`.
- `load_weight_tile` leaves `shadow_weight` untouched.

### 10.3 Counters (no new fields)

- `load_cycles` = load-side ticks: `LoadWeight`, `LoadShadow`, `SwapWeight`.
- `compute_cycles` = `Compute` + `ComputeLoadShadow`.
- `stall_cycles` = `Stall`; `total_cycles` = the sum. Document `load_cycles` as weight-pipeline ticks rather than "number of loads".

### 10.4 `gemm_i8_shadowed`

```rust
pub fn gemm_i8_shadowed(npu: &mut VirtualNpu, a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize);
```

- Same tiling order and semantics as `gemm_i8_streamed`; `R = k_tiles * n_tiles` residencies, indexed `r = 0..R` with `k_tile = r / n_tiles`, `n_tile = r % n_tiles`.
- First residency: explicit `load_weight_tile` (16 ticks). Each residency then runs one `M + 31` compute stream.
- If a next residency exists, preload its weight tile into shadow during the **first 16 compute ticks** (`ComputeLoadShadow`, logical row `DIM-1-t`); feed the next tile directly from `b` with out-of-range reads as zero. Remaining ticks use plain `Compute`.
- **Swap boundary:** all `M + 31` compute ticks (and therefore every south capture) must complete first. Then assert the psum grid is zero. If another residency follows, call `reset_datapath()` and finally `swap_weights()` (one tick); on the final residency, skip the reset so the output pins remain visible, matching `gemm_i8_streamed`. Never swap before `C[M-1][15]` has been captured, and never reuse sticky `act_latch` with new weights.
- `useful_macs` is recorded once per residency as `M * valid_n * valid_k`; shadow ticks record nothing.
- `R = 1` performs no preload/swap and is exactly cycle-identical to `gemm_i8_streamed`.
- Partial `M`, `N > 16`, `K > 16`, and out-of-range shadow rows zero-fill; behavior must be bit-exact against the naive reference.

Cycle accounting for `R` residencies: `compute = R * (M + 31)`, `load = 16 + (R - 1)`, `total = 16 + R*(M + 31) + (R - 1)`.

| Case | R | M | Load | Compute | Total | Useful | U-total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16³ | 1 | 16 | 16 | 47 | 63 | 4,096 | 25.40% |
| 32³ | 4 | 32 | 19 | 252 | 271 | 32,768 | 47.23% |
| 128³ | 64 | 128 | 79 | 10,176 | 10,255 | 2,097,152 | 79.88% |

The gain over v2a is `16(R-1)` hidden load ticks minus `R-1` charged swaps = `15(R-1)` cycles (45 for 32³, 945 for 128³). U-compute is unchanged; only U-total improves.

### 10.5 Verification

- `tests/shadow.rs`: 8-byte `MacCore`; reversed 16-tick shadow settle; `ComputeLoadShadow` equals `Compute` on `act/psum/weight` while updating only shadow; `reset_datapath` preserves weights and shadow; `load_weight_tile` preserves shadow; swap-before-drain is demonstrably wrong; swap-instead-of-final-tick loses `C[M-1][15]`; `R = 1` parity with `gemm_i8_streamed`; bit-exactness for 32³/128³, non-multiple `M`, `N > 16`, `K > 16`, extremes; counter tuples above; repeated runs identical; useful MACs never double-counted.
- `benches/shadow.rs` (harness=false): tiled vs streamed vs shadowed for 32³ and 128³, showing load/compute/swap/total cycles, virtual time, utilization, simulator time, and cycle savings. Uses the same validation-before-timing discipline.
- README and `concept.md` status updated to v2b implemented (at that milestone v2c was still proposed; it is now implemented per §11).

## 11. v2c — Mesh, north-psum, and K-chain (accepted)

### 11.1 `BoundaryIn::north_psum`

- Add `pub north_psum: [i32; DIM]` (breaks struct literals; update with `..Default::default()`).
- In `step()`, row 0 uses `input.north_psum[c]` for compute signals (`Compute` and `ComputeLoadShadow`); rows `r > 0` use `snap[r-1][c].psum`. Non-compute signals ignore it.
- A zero `north_psum` reproduces every v1/v2a/v2b result exactly.
- Worst-case accumulator bound becomes `32 * 128 * 128 = 524_288` for a K=32 chain; still `i32`.

### 11.2 `LodoliteMesh<ROWS, COLS>`

```rust
pub struct LodoliteMesh<const ROWS: usize, const COLS: usize> { /* four VirtualNpu tiles + mesh counters */ }
impl<const R: usize, const C: usize> LodoliteMesh<R, C> {
    pub fn new() -> Self;                 // core::array::from_fn; not const
    pub fn tile(&self, row: usize, col: usize) -> &VirtualNpu;
}
impl Default for LodoliteMesh<R, C>;
impl LodoliteMesh<2, 2> {
    pub fn counters(&self) -> MeshCounters;
    pub fn reset_counters(&mut self);
    pub fn gemm_i8_tensor_parallel(&mut self, a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize);
    pub fn conv3x3_data_parallel(&mut self, img: &[i8], kernel: &[i8; 9], out: &mut [i32], h: usize, w: usize);
}
```

```rust
pub struct MeshCounters {
    pub cycles: u64,          // global coordinator ticks
    pub load_cycles: u64,     // 16 per pass (all four tiles loaded in parallel)
    pub compute_cycles: u64,  // cycles - load_cycles
    pub stagger_cycles: u64,  // 17 per chained pass (lower row waiting)
    pub raw_macs: u64,        // cycles * 4 * 256
    pub useful_macs: u64,
    pub tiles: [Counters; 4], // row-major per-tile snapshots
}
```

Every tile is stepped **every** global tick (`Compute` or `Stall`), so each tile's `total_cycles == mesh.cycles` and `raw_macs == sum(tile.raw_macs) == cycles*1024`. Do not derive mesh utilization from summed load ticks.

### 11.3 Tensor-parallel K-chain timing (strict two-phase)

Both tiles are clocked simultaneously and sample pre-edge values. The lower tile therefore starts **17 ticks** after the upper tile (not 16): at global tick `T`, the lower edge sees the upper pin latched at `T-1`, whose deskew label is `T-17-n`.

- A chained pass (K covering both halves) spans `M + 48` compute ticks: upper `M+31` (`0..M+30`), lower stalls `0..16`, then runs `M+31` (`17..M+47`). Last output `C[M-1][15]` is captured at tick `M+47`.
- Capture from the lower row after `step()`: `m = T - 33 - n`. Capture from the upper row (single-half pass): `m = T - 16 - n`.
- A pass with no valid lower K-half uses `M+31` and no stagger.
- Per pass: 16 parallel load ticks + the compute span. For 128³: 4 K-passes × 4 N-passes = 16 passes; `16*(16 + 128 + 48) = 16*192 = 3,072` cycles; `load=256`, `compute=2,816`, `stagger=272`; useful `2,097,152`; U-total **66.67%**.

The coordinator must snapshot the upper `south_outputs()` **before** stepping any tile each tick, then feed those pins to the lower row. This is the registered previous-edge value, not a same-tick path. Tests must prove that starting the lower row one tick earlier corrupts the result.

### 11.4 Tensor-parallel driver

- Loop `k_pass` in steps of 32 and `n_pass` in steps of 32. For each pass, build the four 16×16 weight tiles (`k0..k0+32`, `n0..n0+32`), zero-filling out of range.
- Load all four tiles in parallel for 16 global ticks (`LoadWeight` per tile), then reset all four datapaths once.
- Upper row computes `A[m][k0+kk]`; lower row computes `A[m][k0+16+kk]` with `north_psum` from the upper pins. Right column handles `n0+16..`.
- Capture only the final row: lower if the pass is chained, otherwise upper. Columns map to `n0 + col*16 + nn`.
- Record `M * valid_n * valid_k` on each active tile; aggregate equals `M*N*K` for the pass.
- `useful_macs` must never count upper partials as products.

### 11.5 Data-parallel 3×3 convolution

- Partition the `P = (h-2)*(w-2)` valid output positions into four contiguous balanced chunks: `P/4 + (i < P%4)`.
- Load the same kernel weight tile into all four tiles in parallel (16 ticks), reset once.
- Each tile `i` runs one `P_i + 31` stream over its chunk (positions mapped back to the full image); tiles that finish early `Stall`.
- Capture each chunk's `out[start + src]` exactly once. Mesh compute span is `max_i(P_i + 31)`; 64×64 gives `16 + 992 = 1,008` cycles, useful `34,596`, U-total ≈3.35%, speedup ≈3.86× over single-tile streamed conv. Tiles are independent; no cross-tile reduction.

### 11.6 Honesty constraints

- Mesh peak is 512 GMAC/s = 1.024 TOPS (2 ops/MAC).
- K-chaining trades 4× silicon for lower latency on one large GEMM; it does **not** beat v2b shadowed per-tile utilization (128³: 66.67% mesh vs 79.88% single-tile). Report both.
- Data parallelism raises throughput for independent work; it does not improve single-problem utilization. Report speedup and U side by side.
- Docs must state the 17-tick stagger cost (concept Revision 01's “63 ticks / 16-tick stagger” is corrected to **64 ticks / 17-tick stagger** for M=16).

### 11.7 Verification

- `tests/mesh.rs`: zero `north_psum` regression; direct K=32 chain vs naive; column-alignment test (B nonzero in one column/row); negative one-tick-early stagger test; M/N/K sweeps including 1,15,16,17,31,32,33,47,64; extremes; 128³ output + exact 3,072 cycles; conv non-square/non-divisible/tiny; repeated-run determinism; per-tile and mesh counter invariants; useful `M*N*K` / `positions*9`; mesh `size_of` ≈8 KiB.
- `benches/mesh.rs` (harness=false): single streamed vs single shadowed vs tensor mesh for 128³, and streamed vs data-parallel conv for 64×64; cycle/µs/U/speedup columns; validate outputs before timing.
- README, `concept.md` Revision 01 (63→64, 16→17 stagger, status v2c implemented), and this section updated.

## 12. v3 — Scalable dimensions and precisions (accepted 2026-12-08)

Additive in spirit, but the core types gain generic parameters. The default
parameters keep every existing 16 × 16 INT8 call site source-compatible.

### 12.1 Type parameters and defaults

```rust
pub struct MacCore<P: Precision = Int8>;
pub struct VirtualNpu<const DIM: usize = 16, P: Precision = Int8>;
pub struct LodoliteMesh<const ROWS: usize, const COLS: usize, const DIM: usize = 16, P: Precision = Int8>;
pub struct BoundaryIn<const DIM: usize = 16, P: Precision = Int8>;
pub struct CoreState<P: Precision = Int8>;
```

`DIM` is `VirtualNpu`'s array edge length; `P` selects element and accumulator
types. The crate-level constants (`DIM`, `MACS_PER_CYCLE`, `LOAD_CYCLES`,
`COMPUTE_CYCLES`, `TILE_TOTAL_CYCLES`) remain as the **default 16 × 16 INT8**
values for backward compatibility. Per-instance constants are authoritative:

| Constant | Formula (DIM) | DIM=16 |
| --- | --- | ---: |
| `VirtualNpu::MACS_PER_CYCLE` | `DIM * DIM` | 256 |
| `VirtualNpu::LOAD_CYCLES` | `DIM` | 16 |
| `VirtualNpu::FILL_CYCLES` | `DIM - 1` | 15 |
| `VirtualNpu::COMPUTE_CYCLES` | `3 * DIM - 1` | 47 |
| `VirtualNpu::TILE_TOTAL_CYCLES` | `4 * DIM - 1` | 63 |

Supported `DIM` values in tests and the WASM ABI are `4, 8, 16, 32, 64`.

### 12.2 Precisions

`src/precision.rs` defines the `Precision` trait and five markers. Each marker
provides `Elem`, `Acc`, `NAME`, `BITS`, `MIN_VAL`, `MAX_VAL`, `ZERO`,
`ZERO_ACC`, `mac`, `clamp`, `elem_to_i64`, `acc_to_i64`, `acc_from_i64`, and
`packed_bytes`.

| Kind | Range | `Elem` | `Acc` | Packing |
| --- | --- | --- | --- | ---: |
| `Int2` | `[-2, 1]` | `i8` | `i32` | 4 / byte |
| `Ternary` | `{-1, 0, +1}` | `i8` | `i32` | 4 / byte |
| `Int4` | `[-8, 7]` | `i8` | `i32` | 2 / byte |
| `Int8` | `[-128, 127]` | `i8` | `i32` | 1 / byte |
| `Int16` | `[-32768, 32767]` | `i16` | `i64` | 2 bytes |

`Ternary` is modeled by integer multiplication for parity; it does not change
the simulator's FSM. `VirtualNpu` counts packed bytes shifted by weight-load and
shadow-load ticks in `Counters::weight_bytes_loaded`
(`DIM * P::packed_bytes(DIM)` per loaded row, so `DIM * DIM` elements total).

### 12.3 Array stepping

`VirtualNpu<DIM, P>::step` keeps strict two-phase semantics but no longer copies
the whole grid every tick. It writes in a reverse sweep (bottom-to-top,
right-to-left) so every core reads only untouched pre-edge values, and captures
the bottom-row partial sums into `south_out` before the sweep overwrites them.
This preserves every v1/v2 cycle-accurate result while avoiding a `DIM × DIM`
stack snapshot at `DIM = 64`.

### 12.4 Scheduler API

All five drivers are generic and accept element/accumulator slices:

```rust
pub fn gemm_i8<const DIM: usize, P: Precision>(npu: &mut VirtualNpu<DIM, P>, a: &[P::Elem], b: &[P::Elem], c: &mut [P::Acc], m: usize, n: usize, k: usize);
pub fn gemm_i8_streamed<const DIM: usize, P: Precision>(/* same shape */);
pub fn gemm_i8_shadowed<const DIM: usize, P: Precision>(/* same shape */);
pub fn conv3x3<const DIM: usize, P: Precision>(npu: &mut VirtualNpu<DIM, P>, img: &[P::Elem], kernel: &[P::Elem; 9], out: &mut [P::Acc], h: usize, w: usize);
pub fn conv3x3_streamed<const DIM: usize, P: Precision>(/* same shape */);
```

The historical `_i8` names are retained for source compatibility; the
implementation is precision-generic. Call sites that use an untyped
`VirtualNpu::new()` immediately before a scheduler call now need an explicit
annotation (`VirtualNpu::<16, Int8>::new()`); in-repo call sites were updated.

Cycle accounting generalizes every §6/§9/§10 result:

- Tiled GEMM: `load = kt*nt*DIM`, `compute = mt*kt*nt*(3*DIM-1)`.
- Streamed GEMM per residency: `DIM + (M + 2*DIM-1)`.
- Shadowed GEMM for `R` residencies: `DIM + (R-1) + R*(M + 2*DIM-1)`.
- Streamed conv per K residency: `DIM + (P + 2*DIM-1)`.

At `DIM = 16` these reduce exactly to the previously recorded 16/31/47/63
figures, and the existing exact-cycle tests are unchanged.

### 12.5 Convolution when DIM < 9

A 3 × 3 kernel has 9 taps. For `DIM < 9` the convolution cannot hold all taps in
one weight residency, so `conv3x3`, `conv3x3_streamed`, and the mesh
data-parallel driver process `ceil(9 / DIM)` K residencies, accumulating each
residency's partial convolution into the caller's output. For `DIM >= 9` this is
exactly one residency and matches the pre-v3 behavior and cycle counts. The
total `useful_macs` remains `positions * 9` in all cases.

### 12.6 Mesh

`counters`, `reset_counters`, `gemm_i8_tensor_parallel`, and
`conv3x3_data_parallel` are generic over `DIM`/`P`; `raw_macs` uses
`cycles * 4 * DIM * DIM`; the K-chain stagger generalizes to `DIM + 1` ticks and
the chained span to `M + 3*DIM`.

### 12.7 WASM ABI

The browser bridge adds:

| Export | Meaning |
| --- | --- |
| `lodolite_set_dim(u32)` / `lodolite_get_dim()` | `4/8/16/32/64`, other values rejected |
| `lodolite_set_precision(u32)` / `lodolite_get_precision()` | `0..4` = INT2, Ternary, INT4, INT8, INT16 |
| `lodolite_run_scaled_gemm(m,k,n)` | synthetic single-tile load + one compute wave; writes 8 stats |
| `lodolite_weight_bytes_loaded()` | packed weight bytes from the last scaled run |

`index.html` / `web/lodolite.js` add array-size and precision selectors and a
“Run scaled tile” control. Existing Tiny and microbenchmark flows are
untouched.

### 12.8 Verification

- `tests/scaling.rs`: every precision × `DIM ∈ {4,8,16,32,64}` through tiled,
  streamed, and shadowed GEMM plus tiled/streamed conv, with non-multiple
  `M/N/K`, exact cycle tuples, packed-byte accounting, useful MACs, and mesh
  parity at non-default dimensions.
- Existing v1/v2a/v2b/v2c exact-cycle and bit-exact tests remain unchanged.
- Gates: `cargo fmt --check`, Clippy `-D warnings`, `cargo test --workspace
  --all-targets`, `cargo build --target wasm32-unknown-unknown`,
  `web/build.sh --check`, and `make check`.
