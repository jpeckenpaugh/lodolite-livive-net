//! Bit-exact integration tests for the v2c mesh drivers and `north_psum`.
//!
//! This test crate may use `std`. Randomness is a deterministic fixed-seed
//! xorshift implemented locally; there are no dependencies. References are
//! local naive `i32` loops.

use lodolite::{
    gemm_i8, gemm_i8_shadowed, gemm_i8_streamed, BoundaryIn, ControlSignal, LodoliteMesh,
    VirtualNpu, DIM,
};
use std::mem::size_of;

// ---------------------------------------------------------------------------
// Deterministic helpers and naive references.
// ---------------------------------------------------------------------------

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn random_bytes(len: usize, seed: u64) -> Vec<i8> {
    let mut state = seed;
    (0..len)
        .map(|_| (xorshift(&mut state) & 0xff) as u8 as i8)
        .collect()
}

fn naive_gemm(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> Vec<i32> {
    let mut c = vec![0i32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0i32;
            for ki in 0..k {
                acc += (a[mi * k + ki] as i32) * (b[ki * n + ni] as i32);
            }
            c[mi * n + ni] = acc;
        }
    }
    c
}

fn naive_conv(img: &[i8], kernel: &[i8; 9], h: usize, w: usize) -> Vec<i32> {
    let out_h = h - 2;
    let out_w = w - 2;
    let mut out = vec![0i32; out_h * out_w];
    for row in 0..out_h {
        for col in 0..out_w {
            let mut acc = 0i32;
            for (tap, &weight) in kernel.iter().enumerate() {
                let image_row = row + tap / 3;
                let image_col = col + tap % 3;
                acc += (img[image_row * w + image_col] as i32) * (weight as i32);
            }
            out[row * out_w + col] = acc;
        }
    }
    out
}

fn run_tensor(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> (Vec<i32>, LodoliteMesh<2, 2>) {
    let mut c = vec![0i32; m * n];
    let mut mesh = LodoliteMesh::<2, 2, 16, lodolite::Int8>::new();
    mesh.gemm_i8_tensor_parallel(a, b, &mut c, m, n, k);
    (c, mesh)
}

fn assert_tensor(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) {
    let expected = naive_gemm(a, b, m, n, k);
    let (actual, mesh) = run_tensor(a, b, m, n, k);
    assert_eq!(actual, expected, "output mismatch for {m}x{n}x{k}");

    let counters = mesh.counters();
    assert_eq!(
        counters.useful_macs,
        (m * n * k) as u64,
        "useful MACs for {m}x{n}x{k}"
    );
    assert_eq!(
        counters.raw_macs,
        counters.cycles * 4 * 256,
        "mesh raw MACs for {m}x{n}x{k}"
    );
    assert_eq!(
        counters.compute_cycles + counters.load_cycles,
        counters.cycles,
        "mesh cycle partition for {m}x{n}x{k}"
    );
    let mut useful = 0u64;
    for tile in &counters.tiles {
        assert_eq!(
            tile.total_cycles, counters.cycles,
            "tile cycle mismatch for {m}x{n}x{k}"
        );
        assert_eq!(tile.raw_macs, counters.cycles * 256);
        assert_eq!(
            tile.total_cycles,
            tile.load_cycles + tile.compute_cycles + tile.stall_cycles
        );
        useful += tile.useful_macs;
    }
    assert_eq!(useful, counters.useful_macs);
}

// ---------------------------------------------------------------------------
// Zero-north regression: v1/v2a/v2b stay unchanged.
// ---------------------------------------------------------------------------

#[test]
fn zero_north_regression_single_tile_functions_unchanged() {
    let (m, n, k) = (17usize, 19usize, 23usize);
    let a = random_bytes(m * k, 0x1000);
    let b = random_bytes(k * n, 0x1001);
    let expected = naive_gemm(&a, &b, m, n, k);

    let mut c = vec![0i32; m * n];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8(&mut npu, &a, &b, &mut c, m, n, k);
    assert_eq!(c, expected, "v1 tiled result changed");

    let mut c = vec![0i32; m * n];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8_streamed(&mut npu, &a, &b, &mut c, m, n, k);
    assert_eq!(c, expected, "v2a streamed result changed");

    let mut c = vec![0i32; m * n];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8_shadowed(&mut npu, &a, &b, &mut c, m, n, k);
    assert_eq!(c, expected, "v2b shadowed result changed");
    assert_eq!(
        BoundaryIn::<16, lodolite::Int8>::default().north_psum,
        [0; DIM]
    );

    // A mesh pass with no lower K half is a single-tile-style pass.
    let (mesh_out, _) = run_tensor(&a, &b, m, 16, 16);
    let mut streamed = vec![0i32; m * 16];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8_streamed(&mut npu, &a, &b, &mut streamed, m, 16, 16);
    assert_eq!(mesh_out, streamed, "upper-only mesh pass differs from v2a");
}

// ---------------------------------------------------------------------------
// Bit-exact tensor-parallel GEMM.
// ---------------------------------------------------------------------------

#[test]
fn tensor_matches_naive_cubes() {
    for &(m, n, k, seed) in &[
        (16usize, 16usize, 16usize, 0x2000u64),
        (16, 32, 32, 0x2001),
        (32, 32, 32, 0x2002),
    ] {
        let a = random_bytes(m * k, seed);
        let b = random_bytes(k * n, seed + 1);
        assert_tensor(&a, &b, m, n, k);
    }
}

#[test]
fn tensor_matches_naive_128_cube() {
    let a = random_bytes(128 * 128, 0x2100);
    let b = random_bytes(128 * 128, 0x2101);
    assert_tensor(&a, &b, 128, 128, 128);
}

#[test]
fn tensor_matches_naive_dimension_sweep() {
    let cases = [
        (1usize, 1usize, 1usize),
        (1, 16, 16),
        (15, 15, 15),
        (16, 17, 31),
        (17, 31, 33),
        (31, 32, 47),
        (32, 33, 64),
        (33, 47, 32),
        (47, 64, 33),
        (64, 64, 64),
        (16, 64, 16),
        (64, 16, 64),
        (17, 16, 16),
        (16, 17, 16),
        (15, 33, 17),
        (33, 15, 49),
    ];
    for (index, &(m, n, k)) in cases.iter().enumerate() {
        let seed = 0x2200 + index as u64 * 2;
        let a = random_bytes(m * k, seed);
        let b = random_bytes(k * n, seed + 1);
        assert_tensor(&a, &b, m, n, k);
    }
}

#[test]
fn tensor_fixed_seeds_and_extremes() {
    let (m, n, k) = (33usize, 35usize, 39usize);
    let b = random_bytes(k * n, 0x2300);
    let len = m * k;
    let extremes = [-128i8, -127, -1, 0, 1, 127];

    let patterns: Vec<Vec<i8>> = vec![
        vec![127i8; len],
        vec![-128i8; len],
        vec![0i8; len],
        (0..len)
            .map(|i| if (i / k + i % k) % 2 == 0 { 127 } else { -128 })
            .collect(),
        (0..len)
            .map(|i| extremes[(i * 7 + i / k) % extremes.len()])
            .collect(),
    ];
    for a in &patterns {
        assert_tensor(a, &b, m, n, k);
    }

    for seed in 0..4u64 {
        let m = 16 + seed as usize * 9;
        let n = 32 + seed as usize * 5;
        let k = 32 + seed as usize * 7;
        let a = random_bytes(m * k, 0x2400 + seed);
        let b = random_bytes(k * n, 0x2500 + seed);
        assert_tensor(&a, &b, m, n, k);
    }
}

#[test]
fn tensor_column_alignment_maps_rows_and_columns() {
    let (m, n, k) = (16usize, 32usize, 32usize);
    let a = random_bytes(m * k, 0x2600);

    for &(k_index, n_index) in &[(5usize, 5usize), (5, 20), (20, 5), (20, 20)] {
        let mut b = vec![0i8; k * n];
        b[k_index * n + n_index] = 5;

        let expected = naive_gemm(&a, &b, m, n, k);
        let (actual, _) = run_tensor(&a, &b, m, n, k);
        assert_eq!(actual, expected, "single-entry GEMM ({k_index},{n_index})");

        for mi in 0..m {
            for ni in 0..n {
                let want = if ni == n_index {
                    (a[mi * k + k_index] as i32) * 5
                } else {
                    0
                };
                assert_eq!(
                    actual[mi * n + ni],
                    want,
                    "entry ({k_index},{n_index}) landed wrong at ({mi},{ni})"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Negative timing proof: the 17-tick stagger is required.
// ---------------------------------------------------------------------------

/// Replicates the coordinator for a single chained `K = 32`, `N = 32` pass,
/// parameterised by when the lower row starts. `lower_start == 17` is the
/// contract; 16 and 18 are deliberately wrong.
fn manual_tensor_pass(
    a: &[i8],
    b: &[i8],
    m: usize,
    n: usize,
    k: usize,
    lower_start: usize,
) -> Vec<i32> {
    let mut tiles: [VirtualNpu; 4] =
        core::array::from_fn(|_| VirtualNpu::<16, lodolite::Int8>::new());
    let build = |k_base: usize, n_base: usize| {
        let mut tile = [[0i8; DIM]; DIM];
        for (kk, row) in tile.iter_mut().enumerate() {
            for (nn, cell) in row.iter_mut().enumerate() {
                if k_base + kk < k && n_base + nn < n {
                    *cell = b[(k_base + kk) * n + n_base + nn];
                }
            }
        }
        tile
    };
    let weights = [build(0, 0), build(0, 16), build(16, 0), build(16, 16)];

    for tick in 0..DIM {
        let logical = DIM - 1 - tick;
        for (index, weight) in weights.iter().enumerate() {
            tiles[index].step(
                ControlSignal::LoadWeight,
                BoundaryIn {
                    west: [0; DIM],
                    weight_north: weight[logical],
                    ..Default::default()
                },
            );
        }
    }
    for tile in tiles.iter_mut() {
        tile.reset_datapath();
    }

    let upper_span = m + 2 * DIM - 1;
    let span = lower_start + upper_span;
    let mut c = vec![0i32; m * n];
    for tick in 0..span {
        let upper_pins = [tiles[0].south_outputs(), tiles[1].south_outputs()];

        let mut upper_west = [0i8; DIM];
        for (kk, west) in upper_west.iter_mut().enumerate() {
            let src = tick as isize - kk as isize;
            if src >= 0 && (src as usize) < m && kk < k {
                *west = a[src as usize * k + kk];
            }
        }
        let tau = tick as isize - lower_start as isize;
        let mut lower_west = [0i8; DIM];
        for (kk, west) in lower_west.iter_mut().enumerate() {
            let src = tau - kk as isize;
            if src >= 0 && (src as usize) < m && 16 + kk < k {
                *west = a[src as usize * k + 16 + kk];
            }
        }

        let upper_ctrl = if tick < upper_span {
            ControlSignal::Compute
        } else {
            ControlSignal::Stall
        };
        let lower_ctrl = if tick >= lower_start && tick - lower_start < upper_span {
            ControlSignal::Compute
        } else {
            ControlSignal::Stall
        };
        for tile in tiles.iter_mut().take(2) {
            tile.step(
                upper_ctrl,
                BoundaryIn {
                    west: upper_west,
                    ..Default::default()
                },
            );
        }
        for (col, tile) in tiles.iter_mut().enumerate().skip(2) {
            tile.step(
                lower_ctrl,
                BoundaryIn {
                    west: lower_west,
                    north_psum: upper_pins[col - 2],
                    ..Default::default()
                },
            );
        }

        for (col, tile) in tiles.iter().enumerate().skip(2) {
            let outputs = tile.south_outputs();
            for (nn, &value) in outputs.iter().enumerate() {
                let src = tick as isize - (lower_start + DIM) as isize - nn as isize;
                if src >= 0 && (src as usize) < m {
                    let n_index = (col - 2) * DIM + nn;
                    if n_index < n {
                        c[src as usize * n + n_index] += value;
                    }
                }
            }
        }
    }
    c
}

#[test]
fn lower_start_of_seventeen_is_required() {
    let (m, n, k) = (16usize, 32usize, 32usize);
    let a = random_bytes(m * k, 0x2700);
    let b = random_bytes(k * n, 0x2701);
    let expected = naive_gemm(&a, &b, m, n, k);

    assert_eq!(
        manual_tensor_pass(&a, &b, m, n, k, 17),
        expected,
        "17-tick stagger must be correct"
    );
    assert_ne!(
        manual_tensor_pass(&a, &b, m, n, k, 16),
        expected,
        "starting the lower row one tick early must corrupt the result"
    );
    assert_ne!(
        manual_tensor_pass(&a, &b, m, n, k, 18),
        expected,
        "starting the lower row one tick late must corrupt the result"
    );
}

// ---------------------------------------------------------------------------
// Exact mesh cycle accounting.
// ---------------------------------------------------------------------------

#[test]
fn tensor_partial_passes_charge_stagger_only_when_chained() {
    // Includes K=16 (no lower), K=17/33 (one chained half), N=17/33, and
    // non-multiple M. Each case is checked against an independent span model:
    // per 32-wide K/N pass, load 16; chained passes span M+48 and charge 17
    // stagger ticks, otherwise the pass spans M+31 and charges none.
    let cases = [
        (15usize, 15usize, 15usize),
        (16, 16, 16),
        (17, 16, 16),
        (16, 17, 16),
        (16, 16, 17),
        (16, 33, 16),
        (17, 17, 33),
        (33, 33, 17),
        (31, 33, 33),
        (7, 7, 7),
    ];
    for (index, &(m, n, k)) in cases.iter().enumerate() {
        let seed = 0x2a00 + index as u64 * 2;
        let a = random_bytes(m * k, seed);
        let b = random_bytes(k * n, seed + 1);
        assert_tensor(&a, &b, m, n, k);

        let (_, mesh) = run_tensor(&a, &b, m, n, k);
        let c = mesh.counters();

        let mut expected_cycles = 0u64;
        let mut expected_stagger = 0u64;
        let mut expected_passes = 0u64;
        let mut k0 = 0usize;
        while k0 < k {
            let has_lower = k0 + DIM < k;
            let mut n0 = 0usize;
            while n0 < n {
                expected_cycles += 16
                    + if has_lower {
                        (m + 48) as u64
                    } else {
                        (m + 31) as u64
                    };
                if has_lower {
                    expected_stagger += 17;
                }
                expected_passes += 1;
                n0 += 2 * DIM;
            }
            k0 += 2 * DIM;
        }
        assert_eq!(c.cycles, expected_cycles, "cycles for {m}x{n}x{k}");
        assert_eq!(
            c.stagger_cycles, expected_stagger,
            "stagger for {m}x{n}x{k}"
        );
        assert_eq!(
            c.load_cycles,
            16 * expected_passes,
            "load ticks for {m}x{n}x{k}"
        );
        assert_eq!(c.compute_cycles + c.load_cycles, c.cycles);
        assert_eq!(c.raw_macs, c.cycles * 1024);
        assert_eq!(c.useful_macs, (m * n * k) as u64);
    }
}

#[test]
fn tensor_exact_cycle_counters() {
    for &(dim, total, load, compute, stagger, useful) in &[
        (32usize, 96u64, 16u64, 80u64, 17u64, 32_768u64),
        (128, 3_072, 256, 2_816, 272, 2_097_152),
    ] {
        let a = random_bytes(dim * dim, 0x2800 + dim as u64);
        let b = random_bytes(dim * dim, 0x2900 + dim as u64);
        let (_, mesh) = run_tensor(&a, &b, dim, dim, dim);
        let c = mesh.counters();
        assert_eq!(c.cycles, total, "total cycles {dim}^3");
        assert_eq!(c.load_cycles, load, "load cycles {dim}^3");
        assert_eq!(c.compute_cycles, compute, "compute cycles {dim}^3");
        assert_eq!(c.stagger_cycles, stagger, "stagger cycles {dim}^3");
        assert_eq!(c.useful_macs, useful, "useful MACs {dim}^3");
        assert_eq!(c.raw_macs, total * 1024, "raw MACs {dim}^3");
        for tile in &c.tiles {
            assert_eq!(tile.total_cycles, total, "tile total cycles {dim}^3");
        }
    }
}

// ---------------------------------------------------------------------------
// Data-parallel convolution.
// ---------------------------------------------------------------------------

#[test]
fn conv_data_parallel_64_cube_exact() {
    let (h, w) = (64usize, 64usize);
    let img = random_bytes(h * w, 0x3000);
    let kernel: [i8; 9] = [3, -5, 7, -11, 13, -17, 19, -23, 29];
    let expected = naive_conv(&img, &kernel, h, w);

    let mut out = vec![0i32; expected.len()];
    let mut mesh = LodoliteMesh::<2, 2, 16, lodolite::Int8>::new();
    mesh.conv3x3_data_parallel(&img, &kernel, &mut out, h, w);
    assert_eq!(out, expected, "64x64 conv mismatch");

    let c = mesh.counters();
    assert_eq!(c.cycles, 1_008, "total cycles");
    assert_eq!(c.load_cycles, 16, "load cycles");
    assert_eq!(c.compute_cycles, 992, "compute cycles");
    assert_eq!(c.stagger_cycles, 0, "no stagger for data parallel");
    assert_eq!(c.useful_macs, 34_596, "useful MACs");
    assert_eq!(c.raw_macs, 1_008 * 1024);
    for tile in &c.tiles {
        assert_eq!(tile.total_cycles, c.cycles);
        assert_eq!(tile.raw_macs, c.cycles * 256);
    }
}

#[test]
fn conv_data_parallel_balanced_chunks_and_span() {
    // Check the contiguous balanced partition, per-tile useful MACs, and the
    // mesh span = max_i(P_i + 31) directly from the counters for divisible and
    // non-divisible position counts (including chunks of length zero).
    for &(h, w) in &[(64usize, 64usize), (5, 19), (19, 5), (3, 3), (4, 4), (7, 8)] {
        let positions = (h - 2) * (w - 2);
        let img = random_bytes(h * w, 0x3500 + positions as u64);
        let kernel = [2i8, -3, 5, -7, 11, -13, 17, -19, 23];
        let expected = naive_conv(&img, &kernel, h, w);
        let mut out = vec![0i32; positions];
        let mut mesh = LodoliteMesh::<2, 2, 16, lodolite::Int8>::new();
        mesh.conv3x3_data_parallel(&img, &kernel, &mut out, h, w);
        assert_eq!(out, expected, "{h}x{w} conv mismatch");

        let base = positions / 4;
        let remainder = positions % 4;
        let lengths: Vec<usize> = (0..4).map(|i| base + usize::from(i < remainder)).collect();
        assert_eq!(lengths.iter().sum::<usize>(), positions);
        assert!(lengths.iter().max().unwrap() - lengths.iter().min().unwrap() <= 1);

        let span = lengths
            .iter()
            .filter(|&&length| length > 0)
            .map(|&length| length + 31)
            .max()
            .unwrap();
        let c = mesh.counters();
        assert_eq!(c.load_cycles, 16, "{h}x{w} load");
        assert_eq!(c.compute_cycles, span as u64, "{h}x{w} span");
        assert_eq!(c.cycles, 16 + span as u64, "{h}x{w} cycles");
        assert_eq!(c.stagger_cycles, 0, "{h}x{w} must not charge stagger");
        assert_eq!(c.useful_macs, (positions * 9) as u64, "{h}x{w} useful");

        let mut useful = 0u64;
        for (tile_index, tile) in c.tiles.iter().enumerate() {
            let length = lengths[tile_index];
            let expected_compute = (length + 31).min(span);
            assert_eq!(
                tile.useful_macs,
                (length * 9) as u64,
                "{h}x{w} tile {tile_index} useful"
            );
            assert_eq!(
                tile.compute_cycles, expected_compute as u64,
                "{h}x{w} tile {tile_index} compute"
            );
            assert_eq!(
                tile.total_cycles, c.cycles,
                "{h}x{w} tile {tile_index} total"
            );
            useful += tile.useful_macs;
        }
        assert_eq!(useful, c.useful_macs, "{h}x{w} useful not double-counted");
    }
}

#[test]
fn conv_data_parallel_non_square_and_non_divisible() {
    for &(h, w, seed) in &[
        (64usize, 61usize, 0x3100u64),
        (5, 19, 0x3101),
        (19, 5, 0x3102),
        (7, 8, 0x3103),
        (3, 3, 0x3104),
    ] {
        let img = random_bytes(h * w, seed);
        let kernel = [(-3i8), 5, -7, 11, -13, 17, -19, 23, -29];
        let expected = naive_conv(&img, &kernel, h, w);
        let mut out = vec![0i32; expected.len()];
        let mut mesh = LodoliteMesh::<2, 2, 16, lodolite::Int8>::new();
        mesh.conv3x3_data_parallel(&img, &kernel, &mut out, h, w);
        assert_eq!(out, expected, "{h}x{w} conv mismatch");

        let positions = (h - 2) * (w - 2);
        let c = mesh.counters();
        assert_eq!(c.useful_macs, (positions * 9) as u64, "{h}x{w} useful");
        assert_eq!(c.load_cycles, 16, "{h}x{w} load");
        assert_eq!(
            c.compute_cycles,
            c.cycles - c.load_cycles,
            "{h}x{w} compute"
        );
        assert_eq!(c.raw_macs, c.cycles * 1024);
        for tile in &c.tiles {
            assert_eq!(tile.total_cycles, c.cycles, "{h}x{w} tile cycles");
        }
    }
}

#[test]
fn conv_data_parallel_tiny_is_noop() {
    let kernel = [1i8; 9];
    for &(h, w) in &[(2usize, 5usize), (5, 2), (1, 1), (0, 9)] {
        let img = random_bytes(h * w, 0x3200);
        let mut out = [0i32; 4];
        let mut mesh = LodoliteMesh::<2, 2, 16, lodolite::Int8>::new();
        mesh.conv3x3_data_parallel(&img, &kernel, &mut out, h, w);
        assert_eq!(out, [0; 4], "{h}x{w} must not write output");
        assert_eq!(mesh.counters().cycles, 0, "{h}x{w} must not tick");
    }
}

// ---------------------------------------------------------------------------
// Determinism and footprint.
// ---------------------------------------------------------------------------

#[test]
fn mesh_runs_are_deterministic() {
    let (m, n, k) = (33usize, 47usize, 41usize);
    let a = random_bytes(m * k, 0x3300);
    let b = random_bytes(k * n, 0x3301);
    let mut mesh = LodoliteMesh::<2, 2, 16, lodolite::Int8>::new();

    let mut first = vec![0i32; m * n];
    mesh.gemm_i8_tensor_parallel(&a, &b, &mut first, m, n, k);
    let first_counters = mesh.counters();

    mesh.reset_counters();
    let mut second = vec![0i32; m * n];
    mesh.gemm_i8_tensor_parallel(&a, &b, &mut second, m, n, k);
    let second_counters = mesh.counters();

    assert_eq!(first, second, "GEMM outputs differ between runs");
    assert_eq!(first_counters, second_counters, "GEMM counters differ");

    let (h, w) = (40usize, 37usize);
    let img = random_bytes(h * w, 0x3302);
    let kernel = [7i8, -3, 5, -11, 13, -17, 19, -23, 2];
    mesh.reset_counters();
    let mut first = vec![0i32; (h - 2) * (w - 2)];
    mesh.conv3x3_data_parallel(&img, &kernel, &mut first, h, w);
    let first_counters = mesh.counters();

    mesh.reset_counters();
    let mut second = vec![0i32; (h - 2) * (w - 2)];
    mesh.conv3x3_data_parallel(&img, &kernel, &mut second, h, w);
    let second_counters = mesh.counters();

    assert_eq!(first, second, "conv outputs differ between runs");
    assert_eq!(first_counters, second_counters, "conv counters differ");
}

#[test]
fn conv_data_parallel_accumulates_into_prefilled_out() {
    let (h, w) = (9usize, 11usize);
    let img = random_bytes(h * w, 0x3400);
    let kernel = [1i8, 2, 3, -4, -5, -6, 7, 8, 9];
    let expected = naive_conv(&img, &kernel, h, w);

    let mut out: Vec<i32> = (0..expected.len()).map(|i| i as i32 * 5 - 17).collect();
    let bias = out.clone();
    let mut mesh = LodoliteMesh::<2, 2, 16, lodolite::Int8>::new();
    mesh.conv3x3_data_parallel(&img, &kernel, &mut out, h, w);
    for (index, (&got, (&want, &bias))) in
        out.iter().zip(expected.iter().zip(bias.iter())).enumerate()
    {
        assert_eq!(got, want + bias, "accumulation at {index}");
    }
}

#[test]
fn mesh_is_about_eight_kibibytes() {
    let size = size_of::<LodoliteMesh<2, 2>>();
    assert!(
        (8 * 1024..=9 * 1024).contains(&size),
        "2x2 mesh footprint {size} bytes is not about 8 KiB"
    );
    assert_eq!(size, 4 * size_of::<VirtualNpu>() + 32);
}
