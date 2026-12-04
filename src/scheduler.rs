//! Tile scheduling for GEMM and 3×3 convolution workloads.
//!
//! Both schedulers drive a caller-supplied [`VirtualNpu`] and use only
//! fixed-size stack scratch (`[[i8; DIM]; DIM]` plus a [`BoundaryIn`]); no heap
//! allocation is performed. All result buffers are owned by the caller and must
//! be pre-zeroed when accumulation from zero is desired.
//!
//! The tiled v1 entry points use loop order **K-tile → N-tile → M-tile**, so a
//! weight tile is loaded once and reused by every M tile. Each tile performs
//! [`crate::LOAD_CYCLES`] weight-load ticks, a datapath reset, then
//! [`crate::COMPUTE_CYCLES`] compute ticks.
//!
//! The v2a `*_streamed` entry points keep the **K-tile → N-tile** order but
//! stream the entire real M dimension through the array continuously after a
//! single weight load and datapath reset, running `M + 31` compute ticks per
//! residency instead of rounding M up to 16-row tiles.

use crate::array::{BoundaryIn, VirtualNpu};
use crate::mac::ControlSignal;
use crate::{COMPUTE_CYCLES, DIM};

/// Integer ceiling division of `value` by [`DIM`].
#[inline]
const fn ceil_div(value: usize) -> usize {
    (value + DIM - 1) / DIM
}

/// Row-major a: m×k, b: k×n, c: m×n. `c` must be zeroed by caller; results accumulate into it.
///
/// The computation is tiled into `16 × 16` weight tiles with loop order
/// K-tile → N-tile → M-tile. Out-of-range reads are treated as zero and
/// out-of-range writes are skipped, so `m`, `n`, and `k` need not be multiples
/// of [`DIM`].
///
/// Each tile contributes its number of **real** multiply-accumulate operations
/// (valid `m × n × k` elements, excluding padding) to
/// [`crate::Counters::useful_macs`].
///
/// # Panics
///
/// Panics if `a`, `b`, or `c` is too short for the declared dimensions
/// (`m * k`, `k * n`, and `m * n` elements respectively).
pub fn gemm_i8(
    npu: &mut VirtualNpu,
    a: &[i8],
    b: &[i8],
    c: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    let m_tiles = ceil_div(m);
    let n_tiles = ceil_div(n);
    let k_tiles = ceil_div(k);

    for k_tile in 0..k_tiles {
        for n_tile in 0..n_tiles {
            // Stage this K×N tile into the stationary weight grid.
            let mut weight = [[0i8; DIM]; DIM];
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

                for tick in 0..COMPUTE_CYCLES as usize {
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
                                c[row * n + col] += value;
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

/// Valid (no) padding, stride 1, 3×3. `img` is h×w row-major i8 (grayscale already centered p-128),
/// `out` is (h-2)×(w-2) row-major i32, zeroed by caller. Accumulates.
///
/// The convolution is lowered to an implicit `im2col` GEMM with `K = 9` padded
/// to [`DIM`] and `N = 1` padded to [`DIM`]. A single weight tile is loaded, then
/// output positions are processed in tiles of 16; only array column 0 is
/// captured. Each tile contributes its number of real MACs (valid positions ×
/// the 9 real kernel taps) to [`crate::Counters::useful_macs`].
///
/// Images smaller than `3 × 3` produce no output and leave the NPU untouched.
///
/// # Panics
///
/// Panics if `img` is shorter than `h * w` or `out` is shorter than
/// `(h - 2) * (w - 2)` for images of at least `3 × 3`.
pub fn conv3x3(
    npu: &mut VirtualNpu,
    img: &[i8],
    kernel: &[i8; 9],
    out: &mut [i32],
    h: usize,
    w: usize,
) {
    if h < 3 || w < 3 {
        return;
    }

    let out_h = h - 2;
    let out_w = w - 2;
    let positions = out_h * out_w;

    // B tile: column 0 holds the 9 kernel taps, the K rows 9..16 and all other
    // columns are zero padding.
    let mut weight = [[0i8; DIM]; DIM];
    for (cell, &tap) in weight.iter_mut().zip(kernel.iter()) {
        cell[0] = tap;
    }
    npu.load_weight_tile(&weight);

    for tile in 0..ceil_div(positions) {
        npu.reset_datapath();

        for tick in 0..COMPUTE_CYCLES as usize {
            let mut input = BoundaryIn::default();
            for (kk, west) in input.west.iter_mut().enumerate() {
                let src = tick as isize - kk as isize;
                if (0..DIM as isize).contains(&src) {
                    let m = tile * DIM + src as usize;
                    if m < positions && kk < 9 {
                        let row = m / out_w + kk / 3;
                        let col = m % out_w + kk % 3;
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
                    out[m] += npu.south_outputs()[0];
                }
            }
        }

        let valid_positions = (positions - tile * DIM).min(DIM);
        npu.record_useful((valid_positions * 9) as u64);
    }
}

/// Streams the whole real `M` dimension through the array per weight residency.
///
/// Row-major `a`: `m×k`, `b`: `k×n`, `c`: `m×n`. `c` must be zeroed by the
/// caller; results accumulate into it. This is the v2a streaming companion to
/// [`gemm_i8`] and leaves that tiled function's behavior untouched.
///
/// The loop order is **K-tile → N-tile**, and each residency performs one
/// 16-tick weight load, one [`VirtualNpu::reset_datapath`], then a single
/// continuous compute loop of `m + 31` ticks. M is never rounded up to a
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
pub fn gemm_i8_streamed(
    npu: &mut VirtualNpu,
    a: &[i8],
    b: &[i8],
    c: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let n_tiles = ceil_div(n);
    let k_tiles = ceil_div(k);

    for k_tile in 0..k_tiles {
        for n_tile in 0..n_tiles {
            let mut weight = [[0i8; DIM]; DIM];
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
                            c[src as usize * n + col] += value;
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
/// `R = ceil(k/16) * ceil(n/16)` weight residencies, indexed `r` with
/// `k_tile = r / n_tiles` and `n_tile = r % n_tiles`. The first residency
/// performs an explicit 16-tick [`VirtualNpu::load_weight_tile`] followed by a
/// datapath reset; every residency then streams `m + 31` compute ticks.
///
/// During the first 16 ticks of every non-final residency the signal is
/// [`ControlSignal::ComputeLoadShadow`], and the north weight bus carries the
/// **next** tile's reversed logical row (`DIM - 1 - t`). This hides the load
/// behind computation. After all `m + 31` compute ticks (so every south
/// capture, including `C[m-1][15]`, is complete), the datapath is reset and,
/// if another residency follows, one [`VirtualNpu::swap_weights`] tick
/// promotes the preloaded tile.
///
/// Each residency records `m * valid_n * valid_k` real multiply-accumulate
/// operations (padding excluded), so the total is exactly `m * n * k`; shadow
/// ticks record nothing.
///
/// Cycle accounting for `R` residencies is `load = 16 + (R - 1)`,
/// `compute = R * (m + 31)`, and
/// `total = 16 + R * (m + 31) + (R - 1)`. For `R = 1` this is exactly the
/// [`gemm_i8_streamed`] cycle shape.
///
/// # Panics
///
/// Panics if `a`, `b`, or `c` is too short for the declared dimensions
/// (`m * k`, `k * n`, and `m * n` elements respectively). Values `m == 0`,
/// `n == 0`, or `k == 0` return immediately.
pub fn gemm_i8_shadowed(
    npu: &mut VirtualNpu,
    a: &[i8],
    b: &[i8],
    c: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let n_tiles = ceil_div(n);
    let k_tiles = ceil_div(k);
    let residencies = k_tiles * n_tiles;

    for r in 0..residencies {
        let k_tile = r / n_tiles;
        let n_tile = r % n_tiles;

        if r == 0 {
            let mut weight = [[0i8; DIM]; DIM];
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
                        c[src as usize * n + col] += value;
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
            [[0i32; DIM]; DIM],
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
/// Valid (no) padding, stride 1, 3×3. `img` is `h×w` row-major `i8` (grayscale
/// already centered by `p - 128`); `out` is `(h-2)×(w-2)` row-major `i32`,
/// zeroed by the caller. Results accumulate. This is the v2a streaming
/// companion to [`conv3x3`] and leaves that tiled function's behavior
/// untouched.
///
/// The convolution is lowered to an implicit `im2col` GEMM with `K = 9` padded
/// to [`DIM`] and `N = 1` padded to [`DIM`]. One weight tile is loaded, the
/// datapath is reset once, and a single `positions + 31` compute stream runs,
/// where `positions = (h - 2) * (w - 2)`. Only array column 0 is captured.
/// The residency records `positions * 9` real MACs (kernel padding excluded).
///
/// Images smaller than `3 × 3` produce no output and leave the NPU untouched.
///
/// # Panics
///
/// Panics if `img` is shorter than `h * w` or `out` is shorter than
/// `(h - 2) * (w - 2)` for images of at least `3 × 3`.
pub fn conv3x3_streamed(
    npu: &mut VirtualNpu,
    img: &[i8],
    kernel: &[i8; 9],
    out: &mut [i32],
    h: usize,
    w: usize,
) {
    if h < 3 || w < 3 {
        return;
    }

    let out_h = h - 2;
    let out_w = w - 2;
    let positions = out_h * out_w;

    let mut weight = [[0i8; DIM]; DIM];
    for (cell, &tap) in weight.iter_mut().zip(kernel.iter()) {
        cell[0] = tap;
    }
    npu.load_weight_tile(&weight);
    npu.reset_datapath();

    for tick in 0..positions + 2 * DIM - 1 {
        let mut input = BoundaryIn::default();
        for (kk, west) in input.west.iter_mut().enumerate() {
            let src = tick as isize - kk as isize;
            if (0..positions as isize).contains(&src) && kk < 9 {
                let m = src as usize;
                let row = m / out_w + kk / 3;
                let col = m % out_w + kk % 3;
                if row < h && col < w {
                    *west = img[row * w + col];
                }
            }
        }
        npu.step(ControlSignal::Compute, input);

        // Only output channel 0 carries the real convolution value.
        let src = tick as isize - DIM as isize;
        if (0..positions as isize).contains(&src) {
            out[src as usize] += npu.south_outputs()[0];
        }
    }

    npu.record_useful((positions * 9) as u64);
}
