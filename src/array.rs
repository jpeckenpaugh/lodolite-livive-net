//! The `16 × 16` weight-stationary systolic array.
//!
//! [`VirtualNpu`] owns the 256 [`MacCore`]s plus the south output-pin register
//! and the east debug outputs. [`VirtualNpu::step`] performs a strict
//! two-phase clock edge: it snapshots the whole grid first, then commits every
//! register from the snapshot only.

use crate::mac::{ControlSignal, MacCore};
use crate::precision::{Int8, Precision};
use crate::CYCLE_NS;

/// Boundary inputs presented to the north and west edges of the array.
///
/// `west[k]` feeds array row `k` (the reduction index); `weight_north[n]`
/// feeds array column `n` (the output channel); `north_psum[n]` supplies the
/// incoming partial sum for column `n` at the north edge (row 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryIn<const DIM: usize = 16, P: Precision = Int8> {
    /// Activations entering the west edge, indexed by array row (`k`).
    pub west: [P::Elem; DIM],
    /// Weights entering the north edge, indexed by array column (`n`).
    pub weight_north: [P::Elem; DIM],
    /// Partial sums entering the north edge, indexed by array column (`n`).
    ///
    /// Row 0 adds `north_psum[n]` on compute signals instead of starting from
    /// zero. This is how a second tile is chained below a first one in a
    /// K-split mesh. Non-compute signals ignore this field. Leaving it zero
    /// reproduces the standalone-array behavior exactly.
    pub north_psum: [P::Acc; DIM],
}

impl<const DIM: usize, P: Precision> Default for BoundaryIn<DIM, P> {
    fn default() -> Self {
        Self {
            west: [P::ZERO; DIM],
            weight_north: [P::ZERO; DIM],
            north_psum: [P::ZERO_ACC; DIM],
        }
    }
}

/// Read-only snapshot of a single core's registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreState<P: Precision = Int8> {
    /// Array row (`k`, the reduction index).
    pub row: usize,
    /// Array column (`n`, the output channel).
    pub col: usize,
    /// Latched western activation.
    pub act_latch: P::Elem,
    /// Stationary weight.
    pub weight: P::Elem,
    /// Partial-sum accumulator.
    pub psum: P::Acc,
}

/// Cumulative telemetry counters. All counters are 64-bit and never reset
/// implicitly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Total number of [`VirtualNpu::step`] calls.
    pub total_cycles: u64,
    /// Weight-pipeline ticks: [`ControlSignal::LoadWeight`],
    /// [`ControlSignal::LoadShadow`], and [`ControlSignal::SwapWeight`].
    ///
    /// This counts pipeline ticks, not the number of tile loads.
    pub load_cycles: u64,
    /// Ticks that perform a compute step: [`ControlSignal::Compute`] and
    /// [`ControlSignal::ComputeLoadShadow`].
    pub compute_cycles: u64,
    /// Ticks executed with [`ControlSignal::Stall`].
    pub stall_cycles: u64,
    /// Raw array MAC operations: `256` per tick, regardless of signal.
    pub raw_macs: u64,
    /// MAC operations reported as useful by the caller via
    /// [`VirtualNpu::record_useful`].
    pub useful_macs: u64,
    /// Packed weight bytes shifted into the array during `LoadWeight` / `LoadShadow` ticks.
    pub weight_bytes_loaded: u64,
}

/// A cycle-accurate `DIM × DIM` weight-stationary systolic array.
///
/// The grid lives entirely on the stack or in `.bss`; the simulation performs
/// no heap allocation.
pub struct VirtualNpu<const DIM: usize = 16, P: Precision = Int8> {
    cores: [[MacCore<P>; DIM]; DIM],
    south_out: [P::Acc; DIM],
    east_out: [P::Elem; DIM],
    counters: Counters,
}

impl<const DIM: usize, P: Precision> VirtualNpu<DIM, P> {
    /// Edge length of this array.
    pub const DIM: usize = DIM;
    /// Raw multiply-accumulate operations per cycle (`DIM * DIM`).
    pub const MACS_PER_CYCLE: u64 = (DIM * DIM) as u64;
    /// Cycles required to shift a full weight tile into the array (`DIM`).
    pub const LOAD_CYCLES: u64 = DIM as u64;
    /// Pipeline fill cycles for one compute wave (`DIM - 1`).
    pub const FILL_CYCLES: u64 = (DIM - 1) as u64;
    /// Compute ticks for one tile, including the output-pin stage (`3 * DIM - 1`).
    pub const COMPUTE_CYCLES: u64 = (3 * DIM - 1) as u64;
    /// Total ticks for one tile including weight load (`4 * DIM - 1`).
    pub const TILE_TOTAL_CYCLES: u64 = (4 * DIM - 1) as u64;

    /// Creates an array with all cores, outputs, and counters zeroed.
    pub const fn new() -> Self {
        Self {
            cores: [[MacCore::new(); DIM]; DIM],
            south_out: [P::ZERO_ACC; DIM],
            east_out: [P::ZERO; DIM],
            counters: Counters {
                total_cycles: 0,
                load_cycles: 0,
                compute_cycles: 0,
                stall_cycles: 0,
                raw_macs: 0,
                useful_macs: 0,
                weight_bytes_loaded: 0,
            },
        }
    }

    /// Advances the whole array by one clock tick.
    ///
    /// This is a strict two-phase step: the entire `cores` grid is snapshotted
    /// before any mutation, and every core commits using only that snapshot
    /// plus `input`. Per-cell read rules (for array row `r`, column `c`):
    ///
    /// - `west_act = input.west[r]` at `c == 0`, else
    ///   `snap[r][c - 1].act_latch`;
    /// - `north_psum = input.north_psum[c]` at `r == 0`, else
    ///   `snap[r - 1][c].psum`;
    /// - `north_weight = input.weight_north[c]` at `r == 0`, else
    ///   `snap[r - 1][c].weight`;
    /// - `north_shadow = input.weight_north[c]` at `r == 0`, else
    ///   `snap[r - 1][c].shadow_weight`.
    ///
    /// On any compute signal ([`ControlSignal::is_compute`]: `Compute` and
    /// `ComputeLoadShadow`), the south output-pin register latches the
    /// **previous** tick's row-15 snapshot (`south_out[c] =
    /// snap[DIM - 1][c].psum`) and the east debug outputs latch the
    /// just-committed east edge activations.
    ///
    /// Each call increments [`Counters::total_cycles`], exactly one of
    /// [`Counters::load_cycles`], [`Counters::compute_cycles`], or
    /// [`Counters::stall_cycles`], and adds `256` to [`Counters::raw_macs`].
    pub fn step(&mut self, ctrl: ControlSignal, input: BoundaryIn<DIM, P>) {
        if ctrl.is_compute() {
            // Output-pin stage: read the pre-edge bottom-row accumulator before
            // the in-place reverse sweep overwrites `self.cores[DIM - 1]`.
            for (out, src) in self.south_out.iter_mut().zip(self.cores[DIM - 1].iter()) {
                *out = src.psum;
            }
        }

        // In-place reverse sweep (bottom-to-top, right-to-left) preserves
        // strict two-phase synchronous semantics without a stack-allocated
        // grid snapshot, keeping `DIM = 64` safe on WASM/embedded stacks.
        for r in (0..DIM).rev() {
            for c in (0..DIM).rev() {
                let west_act = if c == 0 {
                    input.west[r]
                } else {
                    self.cores[r][c - 1].act_latch
                };
                let (north_psum, north_weight, north_shadow) = if r == 0 {
                    (
                        input.north_psum[c],
                        input.weight_north[c],
                        input.weight_north[c],
                    )
                } else {
                    let north = &self.cores[r - 1][c];
                    (north.psum, north.weight, north.shadow_weight)
                };
                self.cores[r][c].tick_with_shadow(
                    ctrl,
                    west_act,
                    north_psum,
                    north_weight,
                    north_shadow,
                );
            }
        }

        if ctrl.is_compute() {
            for (out, row) in self.east_out.iter_mut().zip(self.cores.iter()) {
                *out = row[DIM - 1].act_latch;
            }
        }

        self.counters.total_cycles += 1;
        match ctrl {
            ControlSignal::Stall => self.counters.stall_cycles += 1,
            ControlSignal::LoadWeight | ControlSignal::LoadShadow => {
                self.counters.load_cycles += 1;
                self.counters.weight_bytes_loaded += P::packed_bytes(DIM);
            }
            ControlSignal::SwapWeight => {
                self.counters.load_cycles += 1;
            }
            ControlSignal::Compute | ControlSignal::ComputeLoadShadow => {
                self.counters.compute_cycles += 1;
            }
        }
        self.counters.raw_macs += Self::MACS_PER_CYCLE;
    }

    /// Returns the south output-pin register.
    ///
    /// After a compute tick `t`, index `n` holds `C[m][n]` for
    /// `m = t - DIM - n` whenever `0 <= m < DIM` (the deskew rule).
    pub fn south_outputs(&self) -> [P::Acc; DIM] {
        self.south_out
    }

    /// Returns the east edge activation latches (debug/observability only).
    pub fn east_outputs(&self) -> [P::Elem; DIM] {
        self.east_out
    }

    /// Returns a snapshot of the core at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= DIM` or `col >= DIM`.
    pub fn core_state(&self, row: usize, col: usize) -> CoreState<P> {
        let core = &self.cores[row][col];
        CoreState {
            row,
            col,
            act_latch: core.act_latch,
            weight: core.weight,
            psum: core.psum,
        }
    }

    /// Returns a full snapshot of the activation-latch grid, indexed
    /// `[row][col]`.
    pub fn activation_grid(&self) -> [[P::Elem; DIM]; DIM] {
        let mut grid = [[P::ZERO; DIM]; DIM];
        for (r, grid_row) in grid.iter_mut().enumerate() {
            for (c, cell) in grid_row.iter_mut().enumerate() {
                *cell = self.cores[r][c].act_latch;
            }
        }
        grid
    }

    /// Returns a full snapshot of the shadow-weight grid, indexed `[row][col]`.
    pub fn shadow_grid(&self) -> [[P::Elem; DIM]; DIM] {
        let mut grid = [[P::ZERO; DIM]; DIM];
        for (r, grid_row) in grid.iter_mut().enumerate() {
            for (c, cell) in grid_row.iter_mut().enumerate() {
                *cell = self.cores[r][c].shadow_weight;
            }
        }
        grid
    }

    /// Returns a full snapshot of the partial-sum grid, indexed `[row][col]`.
    pub fn psum_grid(&self) -> [[P::Acc; DIM]; DIM] {
        let mut grid = [[P::ZERO_ACC; DIM]; DIM];
        for (r, grid_row) in grid.iter_mut().enumerate() {
            for (c, cell) in grid_row.iter_mut().enumerate() {
                *cell = self.cores[r][c].psum;
            }
        }
        grid
    }

    /// Returns the cumulative telemetry counters.
    pub fn counters(&self) -> Counters {
        self.counters
    }

    /// Resets every telemetry counter to zero without touching array state.
    pub fn reset_counters(&mut self) {
        self.counters = Counters::default();
    }

    /// Adds `macs` useful multiply-accumulate operations to the telemetry.
    pub fn record_useful(&mut self, macs: u64) {
        self.counters.useful_macs += macs;
    }

    /// Clears the datapath (activation latches, partial sums, output registers)
    /// while leaving both active and shadow weights, and telemetry, untouched.
    ///
    /// Call this before the compute phase of each tile so that tile boundaries
    /// are isolated and intermediate array state is independent of prior tiles.
    pub fn reset_datapath(&mut self) {
        for row in self.cores.iter_mut() {
            for core in row.iter_mut() {
                core.act_latch = P::ZERO;
                core.psum = P::ZERO_ACC;
            }
        }
        self.south_out = [P::ZERO_ACC; DIM];
        self.east_out = [P::ZERO; DIM];
    }

    /// Returns total virtual elapsed time in nanoseconds (`cycles * 2`).
    pub fn virtual_time_ns(&self) -> u64 {
        self.counters.total_cycles * CYCLE_NS as u64
    }

    /// Returns overall utilization in parts per million:
    /// `useful_macs * 1e6 / raw_macs`, or `0` when `raw_macs == 0`.
    pub fn utilization_ppm(&self) -> u64 {
        let raw = self.counters.raw_macs;
        (self.counters.useful_macs * 1_000_000)
            .checked_div(raw)
            .unwrap_or(0)
    }

    /// Returns compute-only utilization in parts per million:
    /// `useful_macs * 1e6 / (compute_cycles * 256)`, or `0` when the
    /// denominator is zero.
    pub fn compute_utilization_ppm(&self) -> u64 {
        let denom = self.counters.compute_cycles * Self::MACS_PER_CYCLE;
        (self.counters.useful_macs * 1_000_000)
            .checked_div(denom)
            .unwrap_or(0)
    }

    /// Loads a full weight tile into the stationary registers.
    ///
    /// Feeds the north edge in reversed logical-row order, as the scheduler
    /// does: at tick `t` (`0..DIM`) the boundary receives logical row
    /// `DIM - 1 - t`. After `DIM` ticks core `(r, c)` holds `w[r][c]`.
    pub fn load_weight_tile(&mut self, w: &[[P::Elem; DIM]; DIM]) {
        for t in 0..DIM {
            let logical = DIM - 1 - t;
            let input = BoundaryIn {
                west: [P::ZERO; DIM],
                weight_north: w[logical],
                ..Default::default()
            };
            self.step(ControlSignal::LoadWeight, input);
        }
    }

    /// Loads a full weight tile into the shadow registers.
    ///
    /// Feeds the north edge in reversed logical-row order: at tick `t`
    /// (`0..DIM`) the boundary receives logical row `DIM - 1 - t`. After `DIM`
    /// ticks core `(r, c)` holds `w[r][c]` in `shadow_weight`; active weights,
    /// activations, and partial sums are untouched.
    pub fn load_shadow_tile(&mut self, w: &[[P::Elem; DIM]; DIM]) {
        for t in 0..DIM {
            let logical = DIM - 1 - t;
            let input = BoundaryIn {
                west: [P::ZERO; DIM],
                weight_north: w[logical],
                ..Default::default()
            };
            self.step(ControlSignal::LoadShadow, input);
        }
    }

    /// Promotes every shadow weight to the active weight register.
    ///
    /// Costs exactly one [`ControlSignal::SwapWeight`] tick and leaves all
    /// other registers (including the shadow itself) unchanged.
    pub fn swap_weights(&mut self) {
        self.step(ControlSignal::SwapWeight, BoundaryIn::default());
    }
}

impl<const DIM: usize, P: Precision> Default for VirtualNpu<DIM, P> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precision::Int8;
    use crate::{COMPUTE_CYCLES, DIM, LOAD_CYCLES, MACS_PER_CYCLE, TILE_TOTAL_CYCLES};

    fn sample_weights() -> [[i8; DIM]; DIM] {
        let mut w = [[0i8; DIM]; DIM];
        for (r, row) in w.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                // Mix of signs and magnitudes, including zero and extremes.
                *v = match (r + c) % 5 {
                    0 => 0,
                    1 => 127,
                    2 => -128,
                    3 => (r as i8) - 8,
                    _ => (c as i8) * 3 - 20,
                };
            }
        }
        w
    }

    #[test]
    fn weight_load_reversal_settles_correctly() {
        let w = sample_weights();
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.load_weight_tile(&w);
        for (r, row) in w.iter().enumerate() {
            for (c, &expected) in row.iter().enumerate() {
                assert_eq!(npu.core_state(r, c).weight, expected, "({r},{c})");
            }
        }
        assert_eq!(npu.counters().load_cycles, LOAD_CYCLES);
        assert_eq!(npu.counters().total_cycles, LOAD_CYCLES);
    }

    #[test]
    fn single_tile_gemm_matches_reference_and_deskew() {
        let mut a = [[0i8; DIM]; DIM];
        let mut b = [[0i8; DIM]; DIM];
        for (m, row) in a.iter_mut().enumerate() {
            for (k, v) in row.iter_mut().enumerate() {
                *v = ((m * 7 + k * 13 + 3) % 255) as i32 as i8;
            }
        }
        for (k, row) in b.iter_mut().enumerate() {
            for (n, v) in row.iter_mut().enumerate() {
                *v = ((k * 11 + n * 5 + 200) % 256) as i32 as i8;
            }
        }

        // Naive i32 reference: C[m][n] = sum_k A[m][k] * B[k][n].
        let mut expected = [[0i32; DIM]; DIM];
        for (m, exp_row) in expected.iter_mut().enumerate() {
            for (n, e) in exp_row.iter_mut().enumerate() {
                let mut acc = 0i32;
                for k in 0..DIM {
                    acc += (a[m][k] as i32) * (b[k][n] as i32);
                }
                *e = acc;
            }
        }

        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.load_weight_tile(&b);

        let mut actual = [[0i32; DIM]; DIM];
        for t in 0..COMPUTE_CYCLES as usize {
            let mut input = BoundaryIn::default();
            for (k, west) in input.west.iter_mut().enumerate() {
                let m = t as isize - k as isize;
                *west = if (0..DIM as isize).contains(&m) {
                    a[m as usize][k]
                } else {
                    0
                };
            }
            npu.step(ControlSignal::Compute, input);

            let outs = npu.south_outputs();
            for (n, &val) in outs.iter().enumerate() {
                let m = t as isize - DIM as isize - n as isize;
                if (0..DIM as isize).contains(&m) {
                    actual[m as usize][n] = val;
                }
            }
        }

        assert_eq!(actual, expected);
        assert_eq!(npu.counters().compute_cycles, COMPUTE_CYCLES);
        assert_eq!(npu.counters().total_cycles, TILE_TOTAL_CYCLES);
        assert_eq!(npu.counters().raw_macs, TILE_TOTAL_CYCLES * MACS_PER_CYCLE);
    }

    #[test]
    #[should_panic]
    fn core_state_out_of_bounds_panics() {
        let npu = VirtualNpu::<DIM, Int8>::new();
        let _ = npu.core_state(DIM, 0);
    }

    #[test]
    fn counters_increment_per_signal() {
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        let zero = Counters::default();
        assert_eq!(npu.counters(), zero);

        npu.step(ControlSignal::Stall, BoundaryIn::default());
        let c = npu.counters();
        assert_eq!((c.total_cycles, c.stall_cycles, c.raw_macs), (1, 1, 256));
        assert_eq!((c.load_cycles, c.compute_cycles), (0, 0));

        npu.step(ControlSignal::LoadWeight, BoundaryIn::default());
        let c = npu.counters();
        assert_eq!((c.total_cycles, c.load_cycles, c.raw_macs), (2, 1, 512));

        npu.step(ControlSignal::Compute, BoundaryIn::default());
        let c = npu.counters();
        assert_eq!((c.total_cycles, c.compute_cycles, c.raw_macs), (3, 1, 768));

        npu.record_useful(4096);
        assert_eq!(npu.counters().useful_macs, 4096);
        assert_eq!(npu.virtual_time_ns(), 6);

        npu.reset_counters();
        assert_eq!(npu.counters(), zero);
        assert_eq!(npu.utilization_ppm(), 0);
        assert_eq!(npu.compute_utilization_ppm(), 0);
    }

    #[test]
    fn utilization_matches_definition() {
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.record_useful(4096);
        for _ in 0..COMPUTE_CYCLES {
            npu.step(ControlSignal::Compute, BoundaryIn::default());
        }
        // raw = 47 * 256 = 12032; useful = 4096.
        assert_eq!(npu.utilization_ppm(), 4096 * 1_000_000 / (47 * 256));
        assert_eq!(npu.compute_utilization_ppm(), 4096 * 1_000_000 / (47 * 256));
    }

    #[test]
    fn shadow_load_reversal_settles_correctly() {
        let w = sample_weights();
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.load_shadow_tile(&w);
        assert_eq!(npu.shadow_grid(), w);
        // Active weights are untouched by a shadow load.
        for r in 0..DIM {
            for c in 0..DIM {
                assert_eq!(npu.core_state(r, c).weight, 0, "({r},{c})");
            }
        }
        assert_eq!(npu.counters().load_cycles, LOAD_CYCLES);
        assert_eq!(npu.counters().total_cycles, LOAD_CYCLES);
    }

    #[test]
    fn swap_promotes_shadow_to_active() {
        let w = sample_weights();
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.load_shadow_tile(&w);
        npu.swap_weights();
        for (r, row) in w.iter().enumerate() {
            for (c, &expected) in row.iter().enumerate() {
                assert_eq!(npu.core_state(r, c).weight, expected, "({r},{c})");
            }
        }
        assert_eq!(npu.shadow_grid(), w, "swap must leave shadow unchanged");
        assert_eq!(npu.counters().load_cycles, LOAD_CYCLES + 1);
    }

    #[test]
    fn reset_preserves_weight_and_shadow() {
        let active = sample_weights();
        let shadow = {
            let mut s = sample_weights();
            for (r, row) in s.iter_mut().enumerate() {
                for (c, v) in row.iter_mut().enumerate() {
                    *v = (r as i8).wrapping_mul(3).wrapping_add(c as i8);
                }
            }
            s
        };
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.load_weight_tile(&active);
        npu.load_shadow_tile(&shadow);
        npu.step(ControlSignal::Compute, BoundaryIn::default());

        npu.reset_datapath();

        for (r, row) in active.iter().enumerate() {
            for (c, &expected) in row.iter().enumerate() {
                assert_eq!(npu.core_state(r, c).weight, expected, "weight ({r},{c})");
                assert_eq!(npu.core_state(r, c).act_latch, 0);
                assert_eq!(npu.core_state(r, c).psum, 0);
            }
        }
        assert_eq!(npu.shadow_grid(), shadow);
        assert_eq!(npu.south_outputs(), [0; DIM]);
        assert_eq!(npu.east_outputs(), [0; DIM]);
    }

    #[test]
    fn load_weight_tile_preserves_shadow() {
        let shadow = sample_weights();
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.load_shadow_tile(&shadow);
        let active = {
            let mut w = sample_weights();
            for row in w.iter_mut() {
                for v in row.iter_mut() {
                    *v = v.wrapping_neg();
                }
            }
            w
        };
        npu.load_weight_tile(&active);
        assert_eq!(npu.shadow_grid(), shadow);
        for (r, row) in active.iter().enumerate() {
            for (c, &expected) in row.iter().enumerate() {
                assert_eq!(npu.core_state(r, c).weight, expected, "({r},{c})");
            }
        }
    }

    #[test]
    fn compute_load_shadow_drives_south_output_pin() {
        let mut weight = [[0i8; DIM]; DIM];
        for row in weight.iter_mut() {
            for cell in row.iter_mut() {
                *cell = 3;
            }
        }
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.load_weight_tile(&weight);
        npu.reset_datapath();

        // Stream 16 rows of activations, all equal to 2, using overlapped
        // compute ticks. C[15][15] = 16 * 3 * 2 = 96.
        let mut shadow = [[0i8; DIM]; DIM];
        for (r, row) in shadow.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = (r + c) as i8;
            }
        }
        let mut last = [0i32; DIM];
        for tick in 0..COMPUTE_CYCLES as usize {
            let mut input = BoundaryIn::default();
            for (k, west) in input.west.iter_mut().enumerate() {
                let m = tick as isize - k as isize;
                if (0..DIM as isize).contains(&m) {
                    *west = 2;
                }
            }
            let ctrl = if tick < DIM {
                input.weight_north = shadow[DIM - 1 - tick];
                ControlSignal::ComputeLoadShadow
            } else {
                ControlSignal::Compute
            };
            npu.step(ctrl, input);
            last = npu.south_outputs();
        }
        assert_eq!(last[15], 96, "ComputeLoadShadow must clock the output pin");
        assert_eq!(npu.shadow_grid(), shadow);
    }

    #[test]
    fn counters_map_new_signals() {
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.step(ControlSignal::LoadWeight, BoundaryIn::default());
        npu.step(ControlSignal::LoadShadow, BoundaryIn::default());
        npu.step(ControlSignal::SwapWeight, BoundaryIn::default());
        npu.step(ControlSignal::Compute, BoundaryIn::default());
        npu.step(ControlSignal::ComputeLoadShadow, BoundaryIn::default());
        npu.step(ControlSignal::Stall, BoundaryIn::default());

        let c = npu.counters();
        assert_eq!(c.load_cycles, 3);
        assert_eq!(c.compute_cycles, 2);
        assert_eq!(c.stall_cycles, 1);
        assert_eq!(c.total_cycles, 6);
        assert_eq!(
            c.total_cycles,
            c.load_cycles + c.compute_cycles + c.stall_cycles
        );
        assert_eq!(c.raw_macs, 6 * MACS_PER_CYCLE);
    }

    #[test]
    fn zero_north_psum_reproduces_v1() {
        // A standalone array with an explicit zero north bus must produce the
        // ordinary v1 deskewed `16 × 16 × 16` result.
        let mut a = [[0i8; DIM]; DIM];
        let mut b = [[0i8; DIM]; DIM];
        for (m, row) in a.iter_mut().enumerate() {
            for (k, cell) in row.iter_mut().enumerate() {
                *cell = ((m * 3 + k * 5) % 17) as i8 - 8;
            }
        }
        for (k, row) in b.iter_mut().enumerate() {
            for (n, cell) in row.iter_mut().enumerate() {
                *cell = ((k * 7 + n * 11) % 13) as i8 - 6;
            }
        }
        let mut expected = [[0i32; DIM]; DIM];
        for (m, exp_row) in expected.iter_mut().enumerate() {
            for (n, value) in exp_row.iter_mut().enumerate() {
                for k in 0..DIM {
                    *value += (a[m][k] as i32) * (b[k][n] as i32);
                }
            }
        }

        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.load_weight_tile(&b);
        let mut actual = [[0i32; DIM]; DIM];
        for tick in 0..COMPUTE_CYCLES as usize {
            let mut input = BoundaryIn {
                north_psum: [0; DIM],
                ..Default::default()
            };
            for (k, west) in input.west.iter_mut().enumerate() {
                let m = tick as isize - k as isize;
                if (0..DIM as isize).contains(&m) {
                    *west = a[m as usize][k];
                }
            }
            npu.step(ControlSignal::Compute, input);
            for (n, &value) in npu.south_outputs().iter().enumerate() {
                let m = tick as isize - DIM as isize - n as isize;
                if (0..DIM as isize).contains(&m) {
                    actual[m as usize][n] = value;
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(BoundaryIn::<DIM, Int8>::default().north_psum, [0; DIM]);
    }

    #[test]
    fn direct_north_psum_injection_accumulates() {
        let mut weight = [[0i8; DIM]; DIM];
        for row in weight.iter_mut() {
            for cell in row.iter_mut() {
                *cell = 3;
            }
        }
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        npu.load_weight_tile(&weight);

        let mut injected = [0i32; DIM];
        for (c, value) in injected.iter_mut().enumerate() {
            *value = 100 + c as i32;
        }
        let input = BoundaryIn {
            north_psum: injected,
            ..Default::default()
        };
        npu.step(ControlSignal::Compute, input);

        // Row 0 adds the injected partial sum directly (west is zero).
        for (c, &expected) in injected.iter().enumerate() {
            assert_eq!(npu.core_state(0, c).psum, expected, "row 0 column {c}");
        }
    }

    #[test]
    fn snapshot_prevents_same_tick_north_psum_teleport() {
        let mut npu = VirtualNpu::<DIM, Int8>::new();
        let first = [11i32; DIM];
        npu.step(
            ControlSignal::Compute,
            BoundaryIn {
                north_psum: first,
                ..Default::default()
            },
        );
        // Row 1 must not see this tick's injected value; it still holds zero.
        for (c, &expected) in first.iter().enumerate() {
            assert_eq!(npu.core_state(0, c).psum, expected);
            assert_eq!(npu.core_state(1, c).psum, 0, "teleported at column {c}");
        }

        let second = [22i32; DIM];
        npu.step(
            ControlSignal::Compute,
            BoundaryIn {
                north_psum: second,
                ..Default::default()
            },
        );
        // Row 1 sees the *previous* tick's row-0 value, not the new edge value.
        for (c, &edge) in second.iter().enumerate() {
            assert_eq!(npu.core_state(0, c).psum, edge);
            assert_eq!(npu.core_state(1, c).psum, first[c], "column {c}");
        }
    }
}
