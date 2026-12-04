//! The `16 × 16` weight-stationary systolic array.
//!
//! [`VirtualNpu`] owns the 256 [`MacCore`]s plus the south output-pin register
//! and the east debug outputs. [`VirtualNpu::step`] performs a strict
//! two-phase clock edge: it snapshots the whole grid first, then commits every
//! register from the snapshot only.

use crate::mac::{ControlSignal, MacCore};
use crate::{CYCLE_NS, DIM, MACS_PER_CYCLE};

/// Boundary inputs presented to the north and west edges of the array.
///
/// `west[k]` feeds array row `k` (the reduction index); `weight_north[n]`
/// feeds array column `n` (the output channel).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoundaryIn {
    /// Activations entering the west edge, indexed by array row (`k`).
    pub west: [i8; DIM],
    /// Weights entering the north edge, indexed by array column (`n`).
    pub weight_north: [i8; DIM],
}

/// Read-only snapshot of a single core's registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreState {
    /// Array row (`k`, the reduction index).
    pub row: usize,
    /// Array column (`n`, the output channel).
    pub col: usize,
    /// Latched western activation.
    pub act_latch: i8,
    /// Stationary weight.
    pub weight: i8,
    /// Partial-sum accumulator.
    pub psum: i32,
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
}

/// A cycle-accurate `16 × 16` weight-stationary `INT8` systolic array.
///
/// The grid is roughly 2 KiB and lives entirely on the stack or in `.bss`; the
/// simulation performs no heap allocation.
pub struct VirtualNpu {
    cores: [[MacCore; DIM]; DIM],
    south_out: [i32; DIM],
    east_out: [i8; DIM],
    counters: Counters,
}

impl VirtualNpu {
    /// Creates an array with all cores, outputs, and counters zeroed.
    pub const fn new() -> Self {
        Self {
            cores: [[MacCore::new(); DIM]; DIM],
            south_out: [0; DIM],
            east_out: [0; DIM],
            counters: Counters {
                total_cycles: 0,
                load_cycles: 0,
                compute_cycles: 0,
                stall_cycles: 0,
                raw_macs: 0,
                useful_macs: 0,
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
    /// - `north_psum = 0` at `r == 0`, else `snap[r - 1][c].psum`;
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
    pub fn step(&mut self, ctrl: ControlSignal, input: BoundaryIn) {
        // Phase 1: combinational snapshot of every output latch.
        let snap = self.cores;

        // Phase 2: synchronous clock edge, reading only `snap` + `input`.
        for (r, snap_row) in snap.iter().enumerate() {
            let north_row = if r == 0 { None } else { Some(&snap[r - 1]) };
            for (c, core) in self.cores[r].iter_mut().enumerate() {
                let west_act = if c == 0 {
                    input.west[r]
                } else {
                    snap_row[c - 1].act_latch
                };
                let north_psum = north_row.map_or(0, |row| row[c].psum);
                let north_weight = north_row.map_or(input.weight_north[c], |row| row[c].weight);
                let north_shadow =
                    north_row.map_or(input.weight_north[c], |row| row[c].shadow_weight);
                core.tick_with_shadow(ctrl, west_act, north_psum, north_weight, north_shadow);
            }
        }

        if ctrl.is_compute() {
            // Output-pin stage: read the pre-edge row-15 accumulator, which is
            // why a tile needs a 47th compute tick. `ComputeLoadShadow` is a
            // compute tick and must drive this stage too.
            for (out, src) in self.south_out.iter_mut().zip(snap[DIM - 1].iter()) {
                *out = src.psum;
            }
            for (out, row) in self.east_out.iter_mut().zip(self.cores.iter()) {
                *out = row[DIM - 1].act_latch;
            }
        }

        self.counters.total_cycles += 1;
        match ctrl {
            ControlSignal::Stall => self.counters.stall_cycles += 1,
            ControlSignal::LoadWeight | ControlSignal::LoadShadow | ControlSignal::SwapWeight => {
                self.counters.load_cycles += 1;
            }
            ControlSignal::Compute | ControlSignal::ComputeLoadShadow => {
                self.counters.compute_cycles += 1;
            }
        }
        self.counters.raw_macs += MACS_PER_CYCLE;
    }

    /// Returns the south output-pin register.
    ///
    /// After a compute tick `t`, index `n` holds `C[m][n]` for
    /// `m = t - DIM - n` whenever `0 <= m < DIM` (the deskew rule).
    pub fn south_outputs(&self) -> [i32; DIM] {
        self.south_out
    }

    /// Returns the east edge activation latches (debug/observability only).
    pub fn east_outputs(&self) -> [i8; DIM] {
        self.east_out
    }

    /// Returns a snapshot of the core at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= DIM` or `col >= DIM`.
    pub fn core_state(&self, row: usize, col: usize) -> CoreState {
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
    pub fn activation_grid(&self) -> [[i8; DIM]; DIM] {
        let mut grid = [[0i8; DIM]; DIM];
        for (r, grid_row) in grid.iter_mut().enumerate() {
            for (c, cell) in grid_row.iter_mut().enumerate() {
                *cell = self.cores[r][c].act_latch;
            }
        }
        grid
    }

    /// Returns a full snapshot of the shadow-weight grid, indexed `[row][col]`.
    pub fn shadow_grid(&self) -> [[i8; DIM]; DIM] {
        let mut grid = [[0i8; DIM]; DIM];
        for (r, grid_row) in grid.iter_mut().enumerate() {
            for (c, cell) in grid_row.iter_mut().enumerate() {
                *cell = self.cores[r][c].shadow_weight;
            }
        }
        grid
    }

    /// Returns a full snapshot of the partial-sum grid, indexed `[row][col]`.
    pub fn psum_grid(&self) -> [[i32; DIM]; DIM] {
        let mut grid = [[0i32; DIM]; DIM];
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
                core.act_latch = 0;
                core.psum = 0;
            }
        }
        self.south_out = [0; DIM];
        self.east_out = [0; DIM];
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
        let denom = self.counters.compute_cycles * MACS_PER_CYCLE;
        (self.counters.useful_macs * 1_000_000)
            .checked_div(denom)
            .unwrap_or(0)
    }

    /// Loads a full weight tile into the stationary registers.
    ///
    /// Feeds the north edge in reversed logical-row order, as the scheduler
    /// does: at tick `t` (`0..16`) the boundary receives logical row
    /// `DIM - 1 - t`. After 16 ticks core `(r, c)` holds `w[r][c]`.
    pub fn load_weight_tile(&mut self, w: &[[i8; DIM]; DIM]) {
        for t in 0..DIM {
            let logical = DIM - 1 - t;
            let input = BoundaryIn {
                west: [0; DIM],
                weight_north: w[logical],
            };
            self.step(ControlSignal::LoadWeight, input);
        }
    }

    /// Loads a full weight tile into the shadow registers.
    ///
    /// Feeds the north edge in reversed logical-row order: at tick `t`
    /// (`0..16`) the boundary receives logical row `DIM - 1 - t`. After 16
    /// ticks core `(r, c)` holds `w[r][c]` in `shadow_weight`; active weights,
    /// activations, and partial sums are untouched.
    pub fn load_shadow_tile(&mut self, w: &[[i8; DIM]; DIM]) {
        for t in 0..DIM {
            let logical = DIM - 1 - t;
            let input = BoundaryIn {
                west: [0; DIM],
                weight_north: w[logical],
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

impl Default for VirtualNpu {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{COMPUTE_CYCLES, LOAD_CYCLES, TILE_TOTAL_CYCLES};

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
        let mut npu = VirtualNpu::new();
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

        let mut npu = VirtualNpu::new();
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
        let npu = VirtualNpu::new();
        let _ = npu.core_state(DIM, 0);
    }

    #[test]
    fn counters_increment_per_signal() {
        let mut npu = VirtualNpu::new();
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
        let mut npu = VirtualNpu::new();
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
        let mut npu = VirtualNpu::new();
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
        let mut npu = VirtualNpu::new();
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
        let mut npu = VirtualNpu::new();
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
        let mut npu = VirtualNpu::new();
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
        let mut npu = VirtualNpu::new();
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
        let mut npu = VirtualNpu::new();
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
}
