//! Bit-exact integration tests for the v2a M-streaming schedulers.
//!
//! These tests are a separate crate and may use `std`. All randomness is a
//! deterministic fixed-seed xorshift implemented locally; there are no
//! dependencies. References are local naive `i32` triple loops.

use lodolite::{
    conv3x3_streamed, gemm_i8, gemm_i8_streamed, BoundaryIn, ControlSignal, VirtualNpu,
    COMPUTE_CYCLES, DIM, LOAD_CYCLES,
};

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
    if h < 3 || w < 3 {
        return Vec::new();
    }
    let out_h = h - 2;
    let out_w = w - 2;
    let mut out = vec![0i32; out_h * out_w];
    for y in 0..out_h {
        for x in 0..out_w {
            let mut acc = 0i32;
            for ky in 0..3 {
                for kx in 0..3 {
                    acc += (img[(y + ky) * w + (x + kx)] as i32) * (kernel[ky * 3 + kx] as i32);
                }
            }
            out[y * out_w + x] = acc;
        }
    }
    out
}

fn run_gemm(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> (Vec<i32>, VirtualNpu) {
    let mut c = vec![0i32; m * n];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8_streamed(&mut npu, a, b, &mut c, m, n, k);
    (c, npu)
}

fn assert_gemm(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) {
    let expected = naive_gemm(a, b, m, n, k);
    let (actual, _) = run_gemm(a, b, m, n, k);
    assert_eq!(actual.len(), expected.len(), "length for {m}x{n}x{k}");
    for (index, (got, want)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got, want, "mismatch at element {index} ({m}x{n}x{k})");
    }
}

// ---------------------------------------------------------------------------
// Bit-exact equivalence across the M-stream length sweep.
// ---------------------------------------------------------------------------

#[test]
fn gemm_streamed_exact_for_every_t_1_to_64() {
    for t in 1..=64usize {
        let m = 16 * t;
        let a = random_bytes(m * 16, 0x1000 + t as u64);
        let b = random_bytes(16 * 16, 0x2000 + t as u64);
        assert_gemm(&a, &b, m, 16, 16);
    }
}

#[test]
fn gemm_streamed_non_multiple_m() {
    for &m in &[1usize, 15, 17, 31, 33] {
        let a = random_bytes(m * 16, 0x3000 + m as u64);
        let b = random_bytes(16 * 16, 0x4000 + m as u64);
        assert_gemm(&a, &b, m, 16, 16);
    }
}

#[test]
fn gemm_streamed_k_sweep() {
    for &k in &[1usize, 16, 17, 23, 32] {
        let m = 48usize;
        let n = 16usize;
        let a = random_bytes(m * k, 0x5000 + k as u64);
        let b = random_bytes(k * n, 0x6000 + k as u64);
        assert_gemm(&a, &b, m, n, k);
    }
}

#[test]
fn gemm_streamed_n_sweep() {
    for &n in &[1usize, 16, 17, 32] {
        let m = 33usize;
        let k = 16usize;
        let a = random_bytes(m * k, 0x7000 + n as u64);
        let b = random_bytes(k * n, 0x8000 + n as u64);
        assert_gemm(&a, &b, m, n, k);
    }
}

#[test]
fn gemm_streamed_extreme_patterns() {
    let len = 32 * 16;
    let b = random_bytes(16 * 16, 0x9001);

    // All 127.
    assert_gemm(&vec![127i8; len], &b, 32, 16, 16);
    // All -128.
    assert_gemm(&vec![-128i8; len], &b, 32, 16, 16);
    // All zero.
    assert_gemm(&vec![0i8; len], &b, 32, 16, 16);

    // Checkerboard +/-127.
    let checker: Vec<i8> = (0..len)
        .map(|i| {
            if (i / 16 + i % 16) % 2 == 0 {
                127
            } else {
                -127
            }
        })
        .collect();
    assert_gemm(&checker, &b, 32, 16, 16);

    // Mixed extremes.
    let extremes = [-128i8, -127, -1, 0, 1, 127];
    let mixed: Vec<i8> = (0..len)
        .map(|i| extremes[(i * 7 + i / 16) % extremes.len()])
        .collect();
    assert_gemm(&mixed, &b, 32, 16, 16);
}

#[test]
fn gemm_streamed_fixed_seeds() {
    for seed in 0..4u64 {
        let m = 16 * (seed as usize + 1);
        let n = 16;
        let k = 16;
        let a = random_bytes(m * k, 0xa000 + seed);
        let b = random_bytes(k * n, 0xb000 + seed);
        assert_gemm(&a, &b, m, n, k);
    }
}

// ---------------------------------------------------------------------------
// Exact cycle accounting.
// ---------------------------------------------------------------------------

#[test]
fn gemm_streamed_counter_tuples() {
    for &t in &[1usize, 2, 3, 7, 16, 32, 64] {
        let m = 16 * t;
        let a = random_bytes(m * 16, 0xc000 + t as u64);
        let b = random_bytes(16 * 16, 0xd000 + t as u64);
        let (_, npu) = run_gemm(&a, &b, m, 16, 16);
        let counters = npu.counters();
        let total = (m + 47) as u64;
        assert_eq!(counters.load_cycles, 16, "load T={t}");
        assert_eq!(counters.compute_cycles, (m + 31) as u64, "compute T={t}");
        assert_eq!(counters.total_cycles, total, "total T={t}");
        assert_eq!(counters.useful_macs, 4096 * t as u64, "useful T={t}");
        assert_eq!(counters.raw_macs, 256 * total, "raw T={t}");
    }
}

#[test]
fn gemm_streamed_32_cube_counters_and_output() {
    let a = random_bytes(32 * 32, 0xe000);
    let b = random_bytes(32 * 32, 0xe001);
    let expected = naive_gemm(&a, &b, 32, 32, 32);
    let (actual, npu) = run_gemm(&a, &b, 32, 32, 32);
    assert_eq!(actual, expected);
    let counters = npu.counters();
    assert_eq!(counters.compute_cycles, 252);
    assert_eq!(counters.load_cycles, 64);
    assert_eq!(counters.total_cycles, 316);
    assert_eq!(counters.useful_macs, 32_768);
    assert_eq!(counters.raw_macs, 316 * 256);
}

#[test]
fn gemm_streamed_128_cube_counters_and_output() {
    let a = random_bytes(128 * 128, 0xf000);
    let b = random_bytes(128 * 128, 0xf001);
    let expected = naive_gemm(&a, &b, 128, 128, 128);
    let (actual, npu) = run_gemm(&a, &b, 128, 128, 128);
    assert_eq!(actual, expected);
    let counters = npu.counters();
    assert_eq!(counters.compute_cycles, 10_176);
    assert_eq!(counters.load_cycles, 1_024);
    assert_eq!(counters.total_cycles, 11_200);
    assert_eq!(counters.useful_macs, 2_097_152);
    assert_eq!(counters.raw_macs, 11_200 * 256);
}

#[test]
fn gemm_streamed_16_cube_matches_v1_tile_shape() {
    // A single 16-row residency reproduces the v1 single-tile cycle shape.
    let a = random_bytes(16 * 16, 0x1100);
    let b = random_bytes(16 * 16, 0x1101);
    let (_, npu) = run_gemm(&a, &b, 16, 16, 16);
    let counters = npu.counters();
    assert_eq!(counters.compute_cycles, COMPUTE_CYCLES);
    assert_eq!(counters.load_cycles, LOAD_CYCLES);
    assert_eq!(counters.total_cycles, 63);
    assert_eq!(counters.useful_macs, 4096);
}

// ---------------------------------------------------------------------------
// Convolution.
// ---------------------------------------------------------------------------

#[test]
fn conv_streamed_64_square_counters_and_output() {
    let img = random_bytes(64 * 64, 0x1200);
    let kernel = [1i8, -2, 3, -4, 5, -6, 7, -8, 9];
    let expected = naive_conv(&img, &kernel, 64, 64);
    let mut out = vec![0i32; 62 * 62];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3_streamed(&mut npu, &img, &kernel, &mut out, 64, 64);
    assert_eq!(out, expected);
    let counters = npu.counters();
    assert_eq!(counters.compute_cycles, 3_875);
    assert_eq!(counters.load_cycles, 16);
    assert_eq!(counters.total_cycles, 3_891);
    assert_eq!(counters.useful_macs, 34_596);
    assert_eq!(counters.raw_macs, 3_891 * 256);
}

#[test]
fn conv_streamed_non_square_and_minimal_images() {
    let kernel = [3i8, -5, 7, 11, -13, 17, -19, 23, -29];
    for &(h, w, seed) in &[
        (3usize, 7usize, 0x1300u64),
        (7, 3, 0x1301),
        (19, 5, 0x1302),
        (5, 19, 0x1303),
        (3, 3, 0x1304),
        (4, 4, 0x1305),
    ] {
        let img = random_bytes(h * w, seed);
        let expected = naive_conv(&img, &kernel, h, w);
        let mut out = vec![0i32; (h - 2) * (w - 2)];
        let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
        conv3x3_streamed(&mut npu, &img, &kernel, &mut out, h, w);
        assert_eq!(out, expected, "conv {h}x{w}");
        assert_eq!(
            npu.counters().useful_macs,
            ((h - 2) * (w - 2) * 9) as u64,
            "useful conv {h}x{w}"
        );
        assert_eq!(npu.counters().load_cycles, 16);
        assert_eq!(
            npu.counters().compute_cycles,
            ((h - 2) * (w - 2) + 31) as u64
        );
        assert_eq!(npu.counters().total_cycles, ((h - 2) * (w - 2) + 47) as u64);
    }
}

#[test]
fn conv_streamed_tiny_images_are_noops() {
    let kernel = [1i8; 9];
    for &(h, w) in &[(2usize, 5usize), (5, 2), (2, 2), (1, 1)] {
        let img = vec![7i8; h * w];
        let mut out = [0i32; 4];
        let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
        conv3x3_streamed(&mut npu, &img, &kernel, &mut out, h, w);
        assert_eq!(out, [0; 4]);
        assert_eq!(npu.counters().total_cycles, 0, "no-op {h}x{w}");
    }
}

#[test]
fn conv_streamed_extreme_image() {
    let kernel = [127i8, -128, 127, -128, 127, -128, 127, -128, 127];
    let h = 9usize;
    let w = 11usize;
    let img: Vec<i8> = (0..h * w)
        .map(|i| if (i / w + i % w) % 2 == 0 { 127 } else { -128 })
        .collect();
    let expected = naive_conv(&img, &kernel, h, w);
    let mut out = vec![0i32; (h - 2) * (w - 2)];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3_streamed(&mut npu, &img, &kernel, &mut out, h, w);
    assert_eq!(out, expected);
}

// ---------------------------------------------------------------------------
// Drain, isolation, accumulation, and padding accounting.
// ---------------------------------------------------------------------------

#[test]
fn completed_stream_self_drains_psum_grid() {
    let m = 37usize;
    let n = 16usize;
    let k = 16usize;
    let a = random_bytes(m * k, 0x1400);
    let b = random_bytes(k * n, 0x1401);
    let (_, npu) = run_gemm(&a, &b, m, n, k);
    assert_eq!(
        npu.psum_grid(),
        [[0i32; DIM]; DIM],
        "array must self-drain after the final tick"
    );
}

#[test]
fn conv_completed_stream_self_drains_psum_grid() {
    let img = random_bytes(19 * 5, 0x1500);
    let kernel = [1i8, -2, 3, -4, 5, -6, 7, -8, 9];
    let mut out = vec![0i32; 17 * 3];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3_streamed(&mut npu, &img, &kernel, &mut out, 19, 5);
    assert_eq!(npu.psum_grid(), [[0i32; DIM]; DIM]);
}

#[test]
fn repeated_stream_on_same_npu_is_identical() {
    let m = 37usize;
    let n = 17usize;
    let k = 23usize;
    let a = random_bytes(m * k, 0x1600);
    let b = random_bytes(k * n, 0x1601);
    let expected = naive_gemm(&a, &b, m, n, k);

    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();

    let mut first = vec![0i32; m * n];
    gemm_i8_streamed(&mut npu, &a, &b, &mut first, m, n, k);
    let first_counters = npu.counters();
    assert_eq!(first, expected);

    npu.reset_counters();

    let mut second = vec![0i32; m * n];
    gemm_i8_streamed(&mut npu, &a, &b, &mut second, m, n, k);
    let second_counters = npu.counters();

    assert_eq!(second, first, "stale state leaked between streams");
    assert_eq!(
        second_counters, first_counters,
        "counters must be reproducible"
    );
}

#[test]
fn gemm_streamed_accumulates_into_prefilled_c() {
    let m = 18usize;
    let n = 21usize;
    let k = 20usize;
    let a = random_bytes(m * k, 0x1700);
    let b = random_bytes(k * n, 0x1701);
    let base = naive_gemm(&a, &b, m, n, k);

    let mut c: Vec<i32> = (0..m * n).map(|i| (i as i32) * 7 - 500).collect();
    let bias = c.clone();
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8_streamed(&mut npu, &a, &b, &mut c, m, n, k);
    for i in 0..m * n {
        assert_eq!(c[i], base[i] + bias[i], "accumulate at {i}");
    }
}

#[test]
fn gemm_streamed_useful_macs_exclude_padding() {
    for &(m, n, k, seed) in &[
        (33usize, 17usize, 23usize, 0x1800u64),
        (15, 1, 1, 0x1801),
        (1, 32, 17, 0x1802),
        (17, 31, 32, 0x1803),
        (40, 40, 9, 0x1804),
    ] {
        let a = random_bytes(m * k, seed);
        let b = random_bytes(k * n, seed + 1);
        let (_, npu) = run_gemm(&a, &b, m, n, k);
        assert_eq!(
            npu.counters().useful_macs,
            (m * n * k) as u64,
            "useful must equal real m*n*k for {m}x{n}x{k}"
        );
        let counters = npu.counters();
        assert_eq!(counters.raw_macs, counters.total_cycles * 256);
        assert!(npu.utilization_ppm() <= 1_000_000);
        assert!(npu.compute_utilization_ppm() <= 1_000_000);
    }
}

#[test]
fn gemm_streamed_zero_dimensions_are_noops() {
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let mut c = [0i32; 4];
    gemm_i8_streamed(&mut npu, &[], &[], &mut c, 0, 16, 16);
    gemm_i8_streamed(&mut npu, &[], &[], &mut c, 16, 0, 16);
    gemm_i8_streamed(&mut npu, &[], &[], &mut c, 16, 16, 0);
    assert_eq!(npu.counters().total_cycles, 0);
    assert_eq!(c, [0; 4]);
}

// ---------------------------------------------------------------------------
// Adversarial gaps: combined non-multiples, wide N/K, cross-checks with v1,
// and exact self-drain timing.
// ---------------------------------------------------------------------------

/// Builds the stationary weight tile for a plain `K = 16, N = 16` residency.
fn weight_tile(b: &[i8]) -> [[i8; DIM]; DIM] {
    let mut w = [[0i8; DIM]; DIM];
    for (kk, row) in w.iter_mut().enumerate() {
        for (nn, cell) in row.iter_mut().enumerate() {
            *cell = b[kk * DIM + nn];
        }
    }
    w
}

/// Drives one `K = 16, N = 16` stream without calling `reset_datapath`.
/// The caller is responsible for loading weights and resetting once.
fn drive_residency_no_reset(npu: &mut VirtualNpu, a: &[i8], m: usize) -> Vec<i32> {
    let mut out = vec![0i32; m * DIM];
    for tick in 0..m + 2 * DIM - 1 {
        let mut input = BoundaryIn::default();
        for (kk, west) in input.west.iter_mut().enumerate() {
            let src = tick as isize - kk as isize;
            if (0..m as isize).contains(&src) {
                *west = a[src as usize * DIM + kk];
            }
        }
        npu.step(ControlSignal::Compute, input);

        let outputs = npu.south_outputs();
        for (nn, &value) in outputs.iter().enumerate() {
            let src = tick as isize - DIM as isize - nn as isize;
            if (0..m as isize).contains(&src) {
                out[src as usize * DIM + nn] += value;
            }
        }
    }
    out
}

#[test]
fn gemm_streamed_non_multiple_m_with_wide_n_and_k() {
    for &(m, n, k, seed) in &[
        (1usize, 37usize, 41usize, 0x1a00u64),
        (33, 37, 41, 0x1a01),
        (17, 32, 33, 0x1a02),
        (31, 48, 17, 0x1a03),
        (15, 33, 47, 0x1a04),
    ] {
        let a = random_bytes(m * k, seed);
        let b = random_bytes(k * n, seed + 1);
        assert_gemm(&a, &b, m, n, k);
        let (_, npu) = run_gemm(&a, &b, m, n, k);
        assert_eq!(
            npu.counters().useful_macs,
            (m * n * k) as u64,
            "useful must be m*n*k for {m}x{n}x{k}"
        );
        assert_eq!(
            npu.counters().raw_macs,
            npu.counters().total_cycles * 256,
            "raw MACs for {m}x{n}x{k}"
        );
    }
}

#[test]
fn gemm_streamed_extremes_with_wide_n_and_k() {
    let m = 33usize;
    let n = 37usize;
    let k = 41usize;
    let b = random_bytes(k * n, 0x1b00);
    let len = m * k;
    let extremes = [-128i8, -127, -1, 0, 1, 127];

    let patterns: Vec<Vec<i8>> = vec![
        vec![127i8; len],
        vec![-128i8; len],
        (0..len)
            .map(|i| if (i / k + i % k) % 2 == 0 { 127 } else { -128 })
            .collect(),
        (0..len)
            .map(|i| extremes[(i * 7 + i / k) % extremes.len()])
            .collect(),
    ];

    for (index, a) in patterns.iter().enumerate() {
        assert_gemm(a, &b, m, n, k);
        let (_, npu) = run_gemm(a, &b, m, n, k);
        assert_eq!(
            npu.counters().useful_macs,
            (m * n * k) as u64,
            "wide-extreme pattern {index}"
        );
    }
}

#[test]
fn gemm_streamed_matches_tiled_random_dimension_sweep() {
    for seed in 0..24u64 {
        let m = 1 + (seed as usize * 13 % 37);
        let n = 1 + (seed as usize * 7 % 35);
        let k = 1 + (seed as usize * 11 % 41);
        let a = random_bytes(m * k, seed * 5 + 11);
        let b = random_bytes(k * n, seed * 5 + 12);
        let expected = naive_gemm(&a, &b, m, n, k);

        let mut streamed = vec![0i32; m * n];
        let mut npu_s = VirtualNpu::<16, lodolite::Int8>::new();
        gemm_i8_streamed(&mut npu_s, &a, &b, &mut streamed, m, n, k);

        let mut tiled = vec![0i32; m * n];
        let mut npu_t = VirtualNpu::<16, lodolite::Int8>::new();
        gemm_i8(&mut npu_t, &a, &b, &mut tiled, m, n, k);

        assert_eq!(streamed, expected, "streamed seed {seed} ({m}x{n}x{k})");
        assert_eq!(tiled, expected, "tiled seed {seed} ({m}x{n}x{k})");
        let useful = (m * n * k) as u64;
        assert_eq!(npu_s.counters().useful_macs, useful);
        assert_eq!(npu_t.counters().useful_macs, useful);
    }
}

#[test]
fn v1_tiled_128_cube_cycle_counts_unchanged() {
    let (m, n, k) = (128usize, 128usize, 128usize);
    let a = random_bytes(m * k, 0x1c00);
    let b = random_bytes(k * n, 0x1c01);
    let mut out = vec![0i32; m * n];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8(&mut npu, &a, &b, &mut out, m, n, k);
    assert_eq!(out, naive_gemm(&a, &b, m, n, k));
    let counters = npu.counters();
    assert_eq!(
        (
            counters.load_cycles,
            counters.compute_cycles,
            counters.total_cycles,
            counters.useful_macs
        ),
        (1_024, 24_064, 25_088, 2_097_152),
        "v1 tiled 128^3 counters drifted"
    );
}

#[test]
fn stream_drains_exactly_at_m_plus_31_ticks() {
    let m = 23usize;
    let a = vec![1i8; m * DIM];
    let b = vec![1i8; DIM * DIM];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    npu.load_weight_tile(&weight_tile(&b));
    npu.reset_datapath();

    // Exactly M + 30 ticks: the final output row is still in flight, so some
    // row-15 accumulator must be non-zero.
    for tick in 0..m + 2 * DIM - 2 {
        let mut input = BoundaryIn::default();
        for (kk, west) in input.west.iter_mut().enumerate() {
            let src = tick as isize - kk as isize;
            if (0..m as isize).contains(&src) {
                *west = a[src as usize * DIM + kk];
            }
        }
        npu.step(ControlSignal::Compute, input);
    }
    assert_ne!(
        npu.psum_grid(),
        [[0i32; DIM]; DIM],
        "psum must still be live one tick before the final drain"
    );

    // Tick M + 31: the wavefront has fully left the array.
    npu.step(ControlSignal::Compute, BoundaryIn::default());
    assert_eq!(npu.psum_grid(), [[0i32; DIM]; DIM], "psum not drained");
    assert_eq!(
        npu.activation_grid(),
        [[0i8; DIM]; DIM],
        "activation latches not drained"
    );
}

#[test]
fn second_residency_needs_no_reset_between_different_weights() {
    let m1 = 21usize;
    let m2 = 34usize;
    let a1 = random_bytes(m1 * DIM, 0x1d00);
    let b1 = random_bytes(DIM * DIM, 0x1d01);
    let a2 = random_bytes(m2 * DIM, 0x1d02);
    let b2 = random_bytes(DIM * DIM, 0x1d03);

    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    npu.load_weight_tile(&weight_tile(&b1));
    npu.reset_datapath();
    let out1 = drive_residency_no_reset(&mut npu, &a1, m1);
    assert_eq!(out1, naive_gemm(&a1, &b1, m1, DIM, DIM));
    assert_eq!(npu.psum_grid(), [[0i32; DIM]; DIM]);
    assert_eq!(npu.activation_grid(), [[0i8; DIM]; DIM]);

    // Deliberately load different weights and do NOT reset the datapath: the
    // previous stream must have drained completely.
    npu.load_weight_tile(&weight_tile(&b2));
    let out2 = drive_residency_no_reset(&mut npu, &a2, m2);
    assert_eq!(out2, naive_gemm(&a2, &b2, m2, DIM, DIM));
}

#[test]
fn conv_streamed_64_last_row_is_captured() {
    let h = 64usize;
    let w = 64usize;
    let img = random_bytes(h * w, 0x1e00);
    let kernel = [3i8, -5, 7, 11, -13, 17, -19, 23, -29];
    let expected = naive_conv(&img, &kernel, h, w);
    let out_w = w - 2;
    let mut out = vec![0i32; (h - 2) * out_w];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3_streamed(&mut npu, &img, &kernel, &mut out, h, w);

    assert_eq!(out, expected);
    let last_row = (h - 3) * out_w;
    assert_eq!(
        &out[last_row..],
        &expected[last_row..],
        "final output row was dropped or shifted"
    );
    assert_eq!(out[out.len() - 1], expected[expected.len() - 1]);
    assert_eq!(npu.counters().compute_cycles, (out.len() + 31) as u64);
    assert_eq!(npu.counters().total_cycles, (out.len() + 47) as u64);
}
