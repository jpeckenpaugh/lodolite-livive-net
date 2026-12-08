//! Tile scheduling for GEMM and 3×3 convolution workloads.
//!
//! Both schedulers drive a caller-supplied [`VirtualNpu<DIM, P>`] and use only
//! fixed-size stack scratch (`[[P::Elem; DIM]; DIM]` plus a [`BoundaryIn`]); no
//! heap allocation is performed. All result buffers are owned by the caller and
//! must be pre-zeroed when accumulation from zero is desired.
//!
//! The tiled v1 entry points use loop order **K-tile → N-tile → M-tile**, so a
//! weight tile is loaded once and reused by every M tile. Each tile performs
//! [`VirtualNpu::<DIM, P>::LOAD_CYCLES`] weight-load ticks, a datapath reset,
//! then [`VirtualNpu::<DIM, P>::COMPUTE_CYCLES`] compute ticks.
//!
//! The v2a `*_streamed` entry points keep the **K-tile → N-tile** order but
//! stream the entire real M dimension through the array continuously after a
//! single weight load and datapath reset, running `M + 2*DIM - 1` compute ticks
//! per residency instead of rounding M up to `DIM`-row tiles.
//!
//! The public function names retain the historical `_i8` suffix for backward
//! compatibility; they are generic over both the array edge length `DIM` and
//! the [`Precision`] `P`, so they work for every supported precision.

use crate::array::{BoundaryIn, VirtualNpu};
use crate::mac::ControlSignal;
use crate::precision::Precision;

/// Integer ceiling division of `value` by `DIM`.
#[inline]
const fn ceil_div<const DIM: usize>(value: usize) -> usize {
    (value + DIM - 1) / DIM
}

/// Row-major a: m×k, b: k×n, c: m×n. `c` must be zeroed by caller; results accumulate into it.
///
/// The computation is tiled into `DIM × DIM` weight tiles with loop order
/// K-tile → N-tile → M-tile. Out-of-range reads are treated as zero and
/// out-of-range writes are skipped, so `m`, `n`, and `k` need not be multiples
/// of `DIM`.
///
/// Each tile contributes its number of **real** multiply-accumulate operations
/// (valid `m × n × k` elements, excluding padding) to
/// [`crate::Counters::useful_macs`].
///
/// # Panics
///
/// Panics if `a`, `b`, or `c` is too short for the declared dimensions
/// (`m * k`, `k * n`, and `m * n` elements respectively).
pub fn gemm_i8<const DIM: usize, P: Precision>(
    npu: &mut VirtualNpu<DIM, P>,
    a: &[P::Elem],
    b: &[P::Elem],
    c: &mut [P::Acc],
    m: usize,
    n: usize,
    k: usize,
) {
    let m_tiles = ceil_div::<DIM>(m);
    let n_tiles = ceil_div::<DIM>(n);
    let k_tiles = ceil_div::<DIM>(k);

    for k_tile in 0..k_tiles {
        for n_tile in 0..n_tiles {
            // Stage this K×N tile into the stationary weight grid.
            let mut weight = [[P::ZERO; DIM]; DIM];
            for (kk, row) in weight.iter_mut().enumerate() {
                let k_index = k_tile * DIM + kk;
                for (nn, cell) in row.iter_mut().enumerate() {
                    let n_index = n_tile * DIM + nn;
                    if k_index < k && n_index < n {
                        *cell = b[k_index * n + n_index];
                    }
                }
            }
            npu.load_weight_tile(&weight);

            for m_tile in 0..m_tiles {
                npu.reset_datapath();

                for tick in 0..VirtualNpu::<DIM, P>::COMPUTE_CYCLES as usize {
                    let mut input = BoundaryIn::default();
                    for (kk, west) in input.west.iter_mut().enumerate() {
                        let src = tick as isize - kk as isize;
                        if (0..DIM as isize).contains(&src) {
                            let row = m_tile * DIM + src as usize;
                            let col = k_tile * DIM + kk;
                            if row < m && col < k {
                                *west = a[row * k + col];
                            }
                        }
                    }
                    npu.step(ControlSignal::Compute, input);

                    let outputs = npu.south_outputs();
                    for (nn, &value) in outputs.iter().enumerate() {
                        let src = tick as isize - DIM as isize - nn as isize;
                        if (0..DIM as isize).contains(&src) {
                            let row = m_tile * DIM + src as usize;
                            let col = n_tile * DIM + nn;
                            if row < m && col < n {
                                c[row * n + col] = c[row * n + col] + value;
                            }
                        }
                    }
                }

                let valid_m = (m - m_tile * DIM).min(DIM);
                let valid_n = (n - n_tile * DIM).min(DIM);
                let valid_k = (k - k_tile * DIM).min(DIM);
                npu.record_useful((valid_m * valid_n * valid_k) as u64);
            }
        }
    }
}

/// Valid (no) padding, stride 1, 3×3. `img` is h×w row-major grayscale (already
/// centered by `p - 128`), `out` is (h-2)×(w-2) row-major, zeroed by caller.
/// Accumulates.
///
/// The convolution is lowered to an implicit `im2col` GEMM with `K = 9` tiled
/// into `ceil(9 / DIM)` weight residencies and `N = 1` padded to [`DIM`]. Each
/// residency loads one weight tile, then output positions are processed in
/// tiles of `DIM`; only array column 0 is captured. Each tile contributes its
/// number of real MACs (valid positions × the real kernel taps in that
/// residency) to [`crate::Counters::useful_macs`], so the total is exactly
/// `positions * 9`.
///
/// Images smaller than `3 × 3` produce no output and leave the NPU untouched.
///
/// # Panics
///
/// Panics if `img` is shorter than `h * w` or `out` is shorter than
/// `(h - 2) * (w - 2)` for images of at least `3 × 3`.
pub fn conv3x3<const DIM: usize, P: Precision>(
    npu: &mut VirtualNpu<DIM, P>,
    img: &[P::Elem],
    kernel: &[P::Elem; 9],
    out: &mut [P::Acc],
    h: usize,
    w: usize,
) {
    if h < 3 || w < 3 {
        return;
    }

    let out_h = h - 2;
    let out_w = w - 2;
    let positions = out_h * out_w;
    let k_tiles = ceil_div::<DIM>(9);

    for k_tile in 0..k_tiles {
        // B tile: column 0 holds the kernel taps for this K slice, all other
        // rows and columns are zero padding.
        let mut weight = [[P::ZERO; DIM]; DIM];
        for (kk, row) in weight.iter_mut().enumerate() {
            let tap = k_tile * DIM + kk;
            if tap < 9 {
                row[0] = kernel[tap];
            }
        }
        npu.load_weight_tile(&weight);

        for tile in 0..ceil_div::<DIM>(positions) {
            npu.reset_datapath();

            for tick in 0..VirtualNpu::<DIM, P>::COMPUTE_CYCLES as usize {
                let mut input = BoundaryIn::default();
                for (kk, west) in input.west.iter_mut().enumerate() {
                    let src = tick as isize - kk as isize;
                    let tap = k_tile * DIM + kk;
                    if (0..DIM as isize).contains(&src) {
                        let m = tile * DIM + src as usize;
                        if m < positions && tap < 9 {
                            let row = m / out_w + tap / 3;
                            let col = m % out_w + tap % 3;
                            if row < h && col < w {
                                *west = img[row * w + col];
                            }
                        }
                    }
                }
                npu.step(ControlSignal::Compute, input);

                // Only output channel 0 carries the real convolution value.
                let src = tick as isize - DIM as isize;
                if (0..DIM as isize).contains(&src) {
                    let m = tile * DIM + src as usize;
                    if m < positions {
                        out[m] = out[m] + npu.south_outputs()[0];
                    }
                }
            }

            let valid_positions = (positions - tile * DIM).min(DIM);
            let valid_taps = (9 - k_tile * DIM).min(DIM);
            npu.record_useful((valid_positions * valid_taps) as u64);
        }
    }
}

/// Streams the whole real `M` dimension through the array per weight residency.
///
/// Row-major `a`: `m×k`, `b`: `k×n`, `c`: `m×n`. `c` must be zeroed by the
/// caller; results accumulate into it. This is the v2a streaming companion to
/// [`gemm_i8`] and leaves that tiled function's behavior untouched.
///
/// The loop order is **K-tile → N-tile**, and each residency performs one
/// `DIM`-tick weight load, one [`VirtualNpu::reset_datapath`], then a single
/// continuous compute loop of `m + 2*DIM - 1` ticks. M is never rounded up to a
/// multiple of [`DIM`], and there is no reset between output rows: the array
/// self-drains after the final wavefront. Out-of-range reads are treated as
/// zero and out-of-range writes are skipped.
///
/// Each residency records `m * valid_n * valid_k` real multiply-accumulate
/// operations (padding excluded), so the total is exactly `m * n * k`.
///
/// # Panics
///
/// Panics if `a`, `b`, or `c` is too short for the declared dimensions
/// (`m * k`, `k * n`, and `m * n` elements respectively). Values `m == 0`,
/// `n == 0`, or `k == 0` return immediately.
pub fn gemm_i8_streamed<const DIM: usize, P: Precision>(
    npu: &mut VirtualNpu<DIM, P>,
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

    let n_tiles = ceil_div::<DIM>(n);
    let k_tiles = ceil_div::<DIM>(k);

    for k_tile in 0..k_tiles {
        for n_tile in 0..n_tiles {
            let mut weight = [[P::ZERO; DIM]; DIM];
            for (kk, row) in weight.iter_mut().enumerate() {
                let k_index = k_tile * DIM + kk;
                for (nn, cell) in row.iter_mut().enumerate() {
                    let n_index = n_tile * DIM + nn;
                    if k_index < k && n_index < n {
                        *cell = b[k_index * n + n_index];
                    }
                }
            }
            npu.load_weight_tile(&weight);
            npu.reset_datapath();

            // One continuous stream: M output rows plus 2*DIM - 1 tail ticks.
            for tick in 0..m + 2 * DIM - 1 {
                let mut input = BoundaryIn::default();
                for (kk, west) in input.west.iter_mut().enumerate() {
                    let src = tick as isize - kk as isize;
                    if (0..m as isize).contains(&src) {
                        let col = k_tile * DIM + kk;
                        if col < k {
                            *west = a[src as usize * k + col];
                        }
                    }
                }
                npu.step(ControlSignal::Compute, input);

                let outputs = npu.south_outputs();
                for (nn, &value) in outputs.iter().enumerate() {
                    let src = tick as isize - DIM as isize - nn as isize;
                    if (0..m as isize).contains(&src) {
                        let col = n_tile * DIM + nn;
                        if col < n {
                            let index = src as usize * n + col;
                            c[index] = c[index] + value;
                        }
                    }
                }
            }

            let valid_n = (n - n_tile * DIM).min(DIM);
            let valid_k = (k - k_tile * DIM).min(DIM);
            npu.record_useful((m * valid_n * valid_k) as u64);
        }
    }
}

/// Streams the real `M` dimension while overlapping the next weight load.
///
/// Row-major `a`: `m×k`, `b`: `k×n`, `c`: `m×n`. `c` must be zeroed by the
/// caller; results accumulate into it. This is the v2b shadow-weight companion
/// to [`gemm_i8_streamed`]; the v1/v2a functions are unchanged.
///
/// The tile order and bit-exact semantics match [`gemm_i8_streamed`]: there are
/// `R = ceil(k/DIM) * ceil(n/DIM)` weight residencies, indexed `r` with
/// `k_tile = r / n_tiles` and `n_tile = r % n_tiles`. The first residency
/// performs an explicit `DIM`-tick [`VirtualNpu::load_weight_tile`] followed by a
/// datapath reset; every residency then streams `m + 2*DIM - 1` compute ticks.
///
/// During the first `DIM` ticks of every non-final residency the signal is
/// [`ControlSignal::ComputeLoadShadow`], and the north weight bus carries the
/// **next** tile's reversed logical row (`DIM - 1 - t`). This hides the load
/// behind computation. After all `m + 2*DIM - 1` compute ticks (so every south
/// capture, including `C[m-1][DIM-1]`, is complete), the datapath is reset and,
/// if another residency follows, one [`VirtualNpu::swap_weights`] tick
/// promotes the preloaded tile.
///
/// Each residency records `m * valid_n * valid_k` real multiply-accumulate
/// operations (padding excluded), so the total is exactly `m * n * k`; shadow
/// ticks record nothing.
///
/// Cycle accounting for `R` residencies is `load = DIM + (R - 1)`,
/// `compute = R * (m + 2*DIM - 1)`, and
/// `total = DIM + R * (m + 2*DIM - 1) + (R - 1)`. For `R = 1` this is exactly
/// the [`gemm_i8_streamed`] cycle shape.
///
/// # Panics
///
/// Panics if `a`, `b`, or `c` is too short for the declared dimensions
/// (`m * k`, `k * n`, and `m * n` elements respectively). Values `m == 0`,
/// `n == 0`, or `k == 0` return immediately.
pub fn gemm_i8_shadowed<const DIM: usize, P: Precision>(
    npu: &mut VirtualNpu<DIM, P>,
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

    let n_tiles = ceil_div::<DIM>(n);
    let k_tiles = ceil_div::<DIM>(k);
    let residencies = k_tiles * n_tiles;

    for r in 0..residencies {
        let k_tile = r / n_tiles;
        let n_tile = r % n_tiles;

        if r == 0 {
            let mut weight = [[P::ZERO; DIM]; DIM];
            for (kk, row) in weight.iter_mut().enumerate() {
                let k_index = k_tile * DIM + kk;
                for (nn, cell) in row.iter_mut().enumerate() {
                    let n_index = n_tile * DIM + nn;
                    if k_index < k && n_index < n {
                        *cell = b[k_index * n + n_index];
                    }
                }
            }
            npu.load_weight_tile(&weight);
        }
        npu.reset_datapath();

        let next_k_tile = (r + 1) / n_tiles;
        let next_n_tile = (r + 1) % n_tiles;
        let has_next = r + 1 < residencies;

        // One continuous stream: M output rows plus 2*DIM - 1 tail ticks.
        for tick in 0..m + 2 * DIM - 1 {
            let mut input = BoundaryIn::default();
            for (kk, west) in input.west.iter_mut().enumerate() {
                let src = tick as isize - kk as isize;
                if (0..m as isize).contains(&src) {
                    let col = k_tile * DIM + kk;
                    if col < k {
                        *west = a[src as usize * k + col];
                    }
                }
            }

            let preload = has_next && tick < DIM;
            if preload {
                let logical = DIM - 1 - tick;
                let next_k_index = next_k_tile * DIM + logical;
                if next_k_index < k {
                    for (nn, cell) in input.weight_north.iter_mut().enumerate() {
                        let next_n_index = next_n_tile * DIM + nn;
                        if next_n_index < n {
                            *cell = b[next_k_index * n + next_n_index];
                        }
                    }
                }
            }

            let ctrl = if preload {
                ControlSignal::ComputeLoadShadow
            } else {
                ControlSignal::Compute
            };
            npu.step(ctrl, input);

            let outputs = npu.south_outputs();
            for (nn, &value) in outputs.iter().enumerate() {
                let src = tick as isize - DIM as isize - nn as isize;
                if (0..m as isize).contains(&src) {
                    let col = n_tile * DIM + nn;
                    if col < n {
                        let index = src as usize * n + col;
                        c[index] = c[index] + value;
                    }
                }
            }
        }

        let valid_n = (n - n_tile * DIM).min(DIM);
        let valid_k = (k - k_tile * DIM).min(DIM);
        npu.record_useful((m * valid_n * valid_k) as u64);

        // Every capture is complete; the stream has fully drained. Only when a
        // next residency will be swapped in do we reset the datapath, then
        // promote the preloaded tile. On the final residency the output pins
        // are left visible, matching `gemm_i8_streamed`.
        debug_assert_eq!(
            npu.psum_grid(),
            [[P::ZERO_ACC; DIM]; DIM],
            "stream did not drain before the swap boundary"
        );
        if has_next {
            npu.reset_datapath();
            npu.swap_weights();
        }
    }
}

/// Streams every real output position of a valid 3×3 convolution continuously.
///
/// Valid (no) padding, stride 1, 3×3. `img` is `h×w` row-major grayscale
/// (already centered by `p - 128`); `out` is `(h-2)×(w-2)` row-major, zeroed by
/// the caller. Results accumulate. This is the v2a streaming companion to
/// [`conv3x3`] and leaves that tiled function's behavior untouched.
///
/// The convolution is lowered to an implicit `im2col` GEMM with `K = 9` tiled
/// into `ceil(9 / DIM)` weight residencies and `N = 1` padded to [`DIM`]. Each
/// residency loads one weight tile, resets the datapath once, and runs a single
/// `positions + 2*DIM - 1` compute stream, where
/// `positions = (h - 2) * (w - 2)`. Only array column 0 is captured. Each
/// residency records `positions * valid_taps` real MACs (kernel padding
/// excluded), so the total is exactly `positions * 9`.
///
/// Images smaller than `3 × 3` produce no output and leave the NPU untouched.
///
/// # Panics
///
/// Panics if `img` is shorter than `h * w` or `out` is shorter than
/// `(h - 2) * (w - 2)` for images of at least `3 × 3`.
pub fn conv3x3_streamed<const DIM: usize, P: Precision>(
    npu: &mut VirtualNpu<DIM, P>,
    img: &[P::Elem],
    kernel: &[P::Elem; 9],
    out: &mut [P::Acc],
    h: usize,
    w: usize,
) {
    if h < 3 || w < 3 {
        return;
    }

    let out_h = h - 2;
    let out_w = w - 2;
    let positions = out_h * out_w;
    let k_tiles = ceil_div::<DIM>(9);

    for k_tile in 0..k_tiles {
        let mut weight = [[P::ZERO; DIM]; DIM];
        for (kk, row) in weight.iter_mut().enumerate() {
            let tap = k_tile * DIM + kk;
            if tap < 9 {
                row[0] = kernel[tap];
            }
        }
        npu.load_weight_tile(&weight);
        npu.reset_datapath();

        for tick in 0..positions + 2 * DIM - 1 {
            let mut input = BoundaryIn::default();
            for (kk, west) in input.west.iter_mut().enumerate() {
                let src = tick as isize - kk as isize;
                let tap = k_tile * DIM + kk;
                if (0..positions as isize).contains(&src) && tap < 9 {
                    let m = src as usize;
                    let row = m / out_w + tap / 3;
                    let col = m % out_w + tap % 3;
                    if row < h && col < w {
                        *west = img[row * w + col];
                    }
                }
            }
            npu.step(ControlSignal::Compute, input);

            // Only output channel 0 carries the real convolution value.
            let src = tick as isize - DIM as isize;
            if (0..positions as isize).contains(&src) {
                out[src as usize] = out[src as usize] + npu.south_outputs()[0];
            }
        }

        let valid_taps = (9 - k_tile * DIM).min(DIM);
        npu.record_useful((positions * valid_taps) as u64);
    }
}
