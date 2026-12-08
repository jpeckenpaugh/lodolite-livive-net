//! A small mesh of [`VirtualNpu`] tiles with global coordination.
//!
//! [`LodoliteMesh`] owns a `ROWS × COLS` grid of independent arrays and steps
//! all of them on every global tick. Two drivers are provided for the `2 × 2`
//! configuration:
//!
//! - [`LodoliteMesh::gemm_i8_tensor_parallel`] splits the reduction dimension
//!   (`K`) across the two rows and chains the upper partial sums into the lower
//!   row through [`BoundaryIn::north_psum`], while the two columns cover
//!   adjacent output channels (`N`).
//! - [`LodoliteMesh::conv3x3_data_parallel`] partitions independent output
//!   positions across the four tiles and reduces nothing across them.
//!
//! The mesh performs no allocation and stores only the four arrays plus a
//! handful of cycle counters.

use crate::array::{BoundaryIn, Counters, VirtualNpu};
use crate::mac::ControlSignal;
use crate::precision::{Int8, Precision};

/// Global telemetry for a `2 × 2` mesh.
///
/// `cycles` counts global coordinator ticks. Every tile is stepped on every
/// tick (with [`ControlSignal::Compute`] or [`ControlSignal::Stall`]), so each
/// tile's [`Counters::total_cycles`] equals [`MeshCounters::cycles`] and
/// `raw_macs` is exactly `cycles * 4 * DIM * DIM`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshCounters {
    /// Global coordinator ticks.
    pub cycles: u64,
    /// Tick slots spent loading weights (`DIM` per pass, all four tiles in
    /// parallel).
    pub load_cycles: u64,
    /// Tick slots spent in the compute span (`cycles - load_cycles`).
    pub compute_cycles: u64,
    /// Tick slots in which a chained lower row was waiting to start
    /// (`DIM + 1` per chained pass).
    pub stagger_cycles: u64,
    /// Raw array MAC operations: `cycles * 4 * DIM * DIM`.
    pub raw_macs: u64,
    /// Sum of the useful MAC counts reported by the four tiles.
    pub useful_macs: u64,
    /// Per-tile counter snapshots in row-major order.
    pub tiles: [Counters; 4],
}

/// A `ROWS × COLS` mesh of independent `DIM × DIM` systolic arrays.
///
/// The tiles share only a global clock and the coordinator's cycle counters;
/// all data movement between tiles is explicit through
/// [`BoundaryIn::north_psum`]. The `2 × 2` `16 × 16` `INT8` instance is roughly 8 KiB.
pub struct LodoliteMesh<
    const ROWS: usize,
    const COLS: usize,
    const DIM: usize = 16,
    P: Precision = Int8,
> {
    tiles: [[VirtualNpu<DIM, P>; COLS]; ROWS],
    cycles: u64,
    load_cycles: u64,
    compute_cycles: u64,
    stagger_cycles: u64,
}

impl<const ROWS: usize, const COLS: usize, const DIM: usize, P: Precision>
    LodoliteMesh<ROWS, COLS, DIM, P>
{
    /// Creates a mesh with every tile and counter zeroed.
    ///
    /// This is not a `const fn` because it uses [`core::array::from_fn`].
    pub fn new() -> Self {
        Self {
            tiles: core::array::from_fn(|_| core::array::from_fn(|_| VirtualNpu::new())),
            cycles: 0,
            load_cycles: 0,
            compute_cycles: 0,
            stagger_cycles: 0,
        }
    }

    /// Returns the tile at `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= ROWS` or `col >= COLS`.
    pub fn tile(&self, row: usize, col: usize) -> &VirtualNpu<DIM, P> {
        &self.tiles[row][col]
    }

    /// Resets the global cycle counters to zero without touching tile state.
    fn reset_global_counters(&mut self) {
        self.cycles = 0;
        self.load_cycles = 0;
        self.compute_cycles = 0;
        self.stagger_cycles = 0;
    }

    /// Steps every tile once and advances the global cycle counter.
    #[allow(dead_code)]
    fn step_all(&mut self, ctrl: ControlSignal, inputs: &[[BoundaryIn<DIM, P>; COLS]; ROWS]) {
        for (row, input_row) in inputs.iter().enumerate() {
            for (col, input) in input_row.iter().enumerate() {
                self.tiles[row][col].step(ctrl, *input);
            }
        }
        self.cycles += 1;
        if ctrl.is_compute() {
            self.compute_cycles += 1;
        } else {
            self.load_cycles += 1;
        }
    }

    fn reset_datapaths(&mut self) {
        for row in self.tiles.iter_mut() {
            for tile in row.iter_mut() {
                tile.reset_datapath();
            }
        }
    }
}

impl<const ROWS: usize, const COLS: usize, const DIM: usize, P: Precision> Default
    for LodoliteMesh<ROWS, COLS, DIM, P>
{
    fn default() -> Self {
        Self::new()
    }
}

/// Builds a `DIM × DIM` weight tile from `b` (row-major `k × n`).
///
/// Rows `k_base..k_base+DIM` and columns `n_base..n_base+DIM` are copied;
/// indices outside `k × n` are zero-filled.
fn weight_tile<const DIM: usize, P: Precision>(
    b: &[P::Elem],
    n: usize,
    k: usize,
    k_base: usize,
    n_base: usize,
) -> [[P::Elem; DIM]; DIM] {
    let mut tile = [[P::ZERO; DIM]; DIM];
    for (kk, row) in tile.iter_mut().enumerate() {
        let k_index = k_base + kk;
        if k_index >= k {
            continue;
        }
        for (nn, cell) in row.iter_mut().enumerate() {
            let n_index = n_base + nn;
            if n_index < n {
                *cell = b[k_index * n + n_index];
            }
        }
    }
    tile
}

impl<const DIM: usize, P: Precision> LodoliteMesh<2, 2, DIM, P> {
    /// Returns the mesh telemetry.
    pub fn counters(&self) -> MeshCounters {
        let tiles = [
            self.tiles[0][0].counters(),
            self.tiles[0][1].counters(),
            self.tiles[1][0].counters(),
            self.tiles[1][1].counters(),
        ];
        let useful_macs = tiles.iter().map(|tile| tile.useful_macs).sum();
        MeshCounters {
            cycles: self.cycles,
            load_cycles: self.load_cycles,
            compute_cycles: self.compute_cycles,
            stagger_cycles: self.stagger_cycles,
            raw_macs: self.cycles * 4 * VirtualNpu::<DIM, P>::MACS_PER_CYCLE,
            useful_macs,
            tiles,
        }
    }

    /// Resets the global counters and every tile counter to zero.
    pub fn reset_counters(&mut self) {
        self.reset_global_counters();
        for row in self.tiles.iter_mut() {
            for tile in row.iter_mut() {
                tile.reset_counters();
            }
        }
    }

    /// Tensor-parallel GEMM with the reduction dimension split in two.
    ///
    /// Row-major `a`: `m×k`, `b`: `k×n`, `c`: `m×n`. `c` must be zeroed by the
    /// caller; results accumulate into it. This matches the accumulation,
    /// out-of-range read, and panic contracts of [`crate::gemm_i8`].
    ///
    /// The driver loops over `2 * DIM`-wide `K` passes and `2 * DIM`-wide `N`
    /// passes. For each pass it builds four `DIM × DIM` weight tiles, loads all
    /// four in parallel for `DIM` global ticks, resets their datapaths, and then
    /// runs a compute span. Upper tiles cover the first `K` half and lower tiles
    /// the second; the left and right columns cover adjacent `N` halves.
    ///
    /// When both `K` halves are present the pass is *chained*: the upper row
    /// runs `m + 2*DIM - 1` compute ticks, the lower row stalls for `DIM + 1`
    /// ticks, then runs its own `m + 2*DIM - 1` ticks. The coordinator snapshots
    /// the upper [`VirtualNpu::south_outputs`] before stepping any tile, so the
    /// lower north edge sees the registered previous-edge partial sum. The full
    /// pass therefore spans `m + 3*DIM` global compute ticks. Without a valid
    /// lower half the span is `m + 2*DIM - 1` and no stagger is charged.
    ///
    /// Each pass records `m * valid_n * valid_k` useful MACs on each tile,
    /// where `valid_*` are that tile's real (non-padding) extents. Summed over
    /// the pass and over all passes this is exactly `m * n * k`; upper
    /// partials are never counted as products.
    ///
    /// # Panics
    ///
    /// Panics if `a`, `b`, or `c` is too short for the declared dimensions.
    /// Values `m == 0`, `n == 0`, or `k == 0` return immediately.
    pub fn gemm_i8_tensor_parallel(
        &mut self,
        a: &[P::Elem],
        b: &[P::Elem],
        c: &mut [P::Acc],
        m: usize,
        n: usize,
        k: usize,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }

        let mut k0 = 0;
        while k0 < k {
            let mut n0 = 0;
            while n0 < n {
                let weights = [
                    weight_tile::<DIM, P>(b, n, k, k0, n0),
                    weight_tile::<DIM, P>(b, n, k, k0, n0 + DIM),
                    weight_tile::<DIM, P>(b, n, k, k0 + DIM, n0),
                    weight_tile::<DIM, P>(b, n, k, k0 + DIM, n0 + DIM),
                ];

                // DIM parallel weight-load ticks. All four tiles are clocked.
                for tick in 0..DIM {
                    let logical = DIM - 1 - tick;
                    let mut inputs = [[BoundaryIn::default(); 2]; 2];
                    for (index, weight) in weights.iter().enumerate() {
                        inputs[index / 2][index % 2] = BoundaryIn {
                            west: [P::ZERO; DIM],
                            weight_north: weight[logical],
                            ..Default::default()
                        };
                    }
                    self.step_all(ControlSignal::LoadWeight, &inputs);
                }
                self.reset_datapaths();

                let has_lower = k0 + DIM < k;
                let upper_span = m + 2 * DIM - 1;
                let span = if has_lower { m + 3 * DIM } else { upper_span };

                for tick in 0..span {
                    // Registered previous-edge snapshot: must happen before any
                    // tile is stepped this tick.
                    let upper_pins = [
                        self.tiles[0][0].south_outputs(),
                        self.tiles[0][1].south_outputs(),
                    ];

                    let mut upper_west = [P::ZERO; DIM];
                    for (kk, west) in upper_west.iter_mut().enumerate() {
                        let src = tick as isize - kk as isize;
                        if src >= 0 && (src as usize) < m && k0 + kk < k {
                            *west = a[src as usize * k + k0 + kk];
                        }
                    }
                    let mut lower_west = [P::ZERO; DIM];
                    let lower_tick = tick as isize - DIM as isize - 1;
                    for (kk, west) in lower_west.iter_mut().enumerate() {
                        let src = lower_tick - kk as isize;
                        if src >= 0 && (src as usize) < m && k0 + DIM + kk < k {
                            *west = a[src as usize * k + k0 + DIM + kk];
                        }
                    }

                    let upper_ctrl = if tick < upper_span {
                        ControlSignal::Compute
                    } else {
                        ControlSignal::Stall
                    };
                    let lower_ctrl = if has_lower && tick > DIM && tick < DIM + 1 + upper_span {
                        ControlSignal::Compute
                    } else {
                        ControlSignal::Stall
                    };

                    let mut inputs = [[BoundaryIn::default(); 2]; 2];
                    for col in 0..2 {
                        inputs[0][col] = BoundaryIn {
                            west: upper_west,
                            ..Default::default()
                        };
                        inputs[1][col] = BoundaryIn {
                            west: lower_west,
                            north_psum: upper_pins[col],
                            ..Default::default()
                        };
                    }

                    // Step the upper row first, then the lower row, but with
                    // the same pre-tick `upper_pins` snapshot. Each tile is
                    // stepped exactly once per global tick.
                    for (col, input) in inputs[0].iter().enumerate() {
                        self.tiles[0][col].step(upper_ctrl, *input);
                    }
                    for (col, input) in inputs[1].iter().enumerate() {
                        self.tiles[1][col].step(lower_ctrl, *input);
                    }
                    self.cycles += 1;
                    self.compute_cycles += 1;
                    if has_lower && tick < DIM + 1 {
                        self.stagger_cycles += 1;
                    }

                    // Capture only the final row of the chain.
                    if has_lower {
                        for (col, tile) in self.tiles[1].iter().enumerate() {
                            let outputs = tile.south_outputs();
                            for (nn, &value) in outputs.iter().enumerate() {
                                let src = tick as isize - (2 * DIM + 1) as isize - nn as isize;
                                if src >= 0 && (src as usize) < m {
                                    let n_index = n0 + col * DIM + nn;
                                    if n_index < n {
                                        let index = src as usize * n + n_index;
                                        c[index] = c[index] + value;
                                    }
                                }
                            }
                        }
                    } else {
                        for (col, tile) in self.tiles[0].iter().enumerate() {
                            let outputs = tile.south_outputs();
                            for (nn, &value) in outputs.iter().enumerate() {
                                let src = tick as isize - DIM as isize - nn as isize;
                                if src >= 0 && (src as usize) < m {
                                    let n_index = n0 + col * DIM + nn;
                                    if n_index < n {
                                        let index = src as usize * n + n_index;
                                        c[index] = c[index] + value;
                                    }
                                }
                            }
                        }
                    }
                }

                let valid_k_upper = (k - k0).min(DIM);
                let valid_k_lower = k.saturating_sub(k0 + DIM).min(DIM);
                let valid_n_left = (n - n0).min(DIM);
                let valid_n_right = n.saturating_sub(n0 + DIM).min(DIM);
                let useful = [
                    (m as u64) * (valid_n_left as u64) * (valid_k_upper as u64),
                    (m as u64) * (valid_n_right as u64) * (valid_k_upper as u64),
                    (m as u64) * (valid_n_left as u64) * (valid_k_lower as u64),
                    (m as u64) * (valid_n_right as u64) * (valid_k_lower as u64),
                ];
                for (index, &macs) in useful.iter().enumerate() {
                    self.tiles[index / 2][index % 2].record_useful(macs);
                }

                n0 += 2 * DIM;
            }
            k0 += 2 * DIM;
        }
    }

    /// Data-parallel valid `3 × 3` convolution.
    ///
    /// Valid (no) padding, stride 1. `img` is `h×w` row-major grayscale
    /// (centered by `p - 128`); `out` is `(h-2)×(w-2)` row-major, zeroed by the
    /// caller. Results accumulate. The buffer, panic, and `no_std` contracts
    /// match [`crate::conv3x3`].
    ///
    /// The `P = (h-2)*(w-2)` output positions are split into four contiguous
    /// balanced chunks (`P/4 + (i < P%4)`). The 9 kernel taps are tiled into
    /// `ceil(9 / DIM)` weight residencies. For each residency the same kernel
    /// weight slice is loaded into all four tiles in parallel for `DIM` ticks,
    /// then each tile streams its own positions (`P_i + 2*DIM - 1` ticks) and
    /// accumulates. Tiles that finish early stall. Each residency's mesh span
    /// is `max_i(P_i + 2*DIM - 1)` and each tile records `P_i * valid_taps`
    /// useful MACs; nothing is reduced across tiles. The total is `P * 9`.
    ///
    /// Images smaller than `3 × 3` produce no output and leave the mesh
    /// untouched.
    ///
    /// # Panics
    ///
    /// Panics if `img` is shorter than `h * w` or `out` is shorter than
    /// `(h - 2) * (w - 2)` for images of at least `3 × 3`.
    pub fn conv3x3_data_parallel(
        &mut self,
        img: &[P::Elem],
        kernel: &[P::Elem; 9],
        out: &mut [P::Acc],
        h: usize,
        w: usize,
    ) {
        if h < 3 || w < 3 {
            return;
        }

        let out_w = w - 2;
        let positions = (h - 2) * out_w;

        let base = positions / 4;
        let remainder = positions % 4;
        let mut starts = [0usize; 4];
        let mut lengths = [0usize; 4];
        let mut cursor = 0;
        let mut span = 0;
        for index in 0..4 {
            let length = base + usize::from(index < remainder);
            starts[index] = cursor;
            lengths[index] = length;
            cursor += length;
            if length > 0 {
                span = span.max(length + 2 * DIM - 1);
            }
        }

        let k_tiles = (9 + DIM - 1) / DIM;
        for k_tile in 0..k_tiles {
            let mut weight = [[P::ZERO; DIM]; DIM];
            for (kk, row) in weight.iter_mut().enumerate() {
                let tap = k_tile * DIM + kk;
                if tap < 9 {
                    row[0] = kernel[tap];
                }
            }

            // Load the same kernel tile into all four tiles in parallel.
            for tick in 0..DIM {
                let logical = DIM - 1 - tick;
                let input = BoundaryIn {
                    west: [P::ZERO; DIM],
                    weight_north: weight[logical],
                    ..Default::default()
                };
                let inputs = [[input; 2]; 2];
                self.step_all(ControlSignal::LoadWeight, &inputs);
            }
            self.reset_datapaths();

            for tick in 0..span {
                for index in 0..4 {
                    let row = index / 2;
                    let col = index % 2;
                    let start = starts[index];
                    let length = lengths[index];
                    let compute = tick < length + 2 * DIM - 1;

                    let mut input = BoundaryIn::default();
                    if compute {
                        for (kk, west) in input.west.iter_mut().enumerate() {
                            let src = tick as isize - kk as isize;
                            let tap = k_tile * DIM + kk;
                            if tap < 9 && src >= 0 && (src as usize) < length {
                                let position = start + src as usize;
                                let image_row = position / out_w + tap / 3;
                                let image_col = position % out_w + tap % 3;
                                if image_row < h && image_col < w {
                                    *west = img[image_row * w + image_col];
                                }
                            }
                        }
                    }

                    let ctrl = if compute {
                        ControlSignal::Compute
                    } else {
                        ControlSignal::Stall
                    };
                    self.tiles[row][col].step(ctrl, input);

                    if compute {
                        let src = tick as isize - DIM as isize;
                        if src >= 0 && (src as usize) < length {
                            let index = start + src as usize;
                            out[index] = out[index] + self.tiles[row][col].south_outputs()[0];
                        }
                    }
                }
                self.cycles += 1;
                self.compute_cycles += 1;
            }

            let valid_taps = (9 - k_tile * DIM).min(DIM);
            for (index, &length) in lengths.iter().enumerate() {
                let row = index / 2;
                let col = index % 2;
                self.tiles[row][col].record_useful((length * valid_taps) as u64);
            }
        }
    }
}
