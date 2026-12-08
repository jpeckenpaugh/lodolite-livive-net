//! Bit-exact integration tests for the scheduler and the systolic array.
//!
//! These tests are a separate crate and may use `std`. All randomness is a
//! deterministic fixed-seed xorshift; there are no dependencies.

use lodolite::{
    conv3x3, gemm_i8, BoundaryIn, ControlSignal, VirtualNpu, COMPUTE_CYCLES, DIM, LOAD_CYCLES,
    TILE_TOTAL_CYCLES,
};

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
    gemm_i8(&mut npu, a, b, &mut c, m, n, k);
    (c, npu)
}

fn assert_gemm(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) {
    let expected = naive_gemm(a, b, m, n, k);
    let (actual, _) = run_gemm(a, b, m, n, k);
    assert_eq!(actual.len(), expected.len());
    for (index, (got, want)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got, want, "mismatch at element {index} ({m}x{n}x{k})");
    }
}

#[test]
fn gemm_random_16_cube() {
    for seed in 1..=4u64 {
        let a = random_bytes(16 * 16, seed * 2);
        let b = random_bytes(16 * 16, seed * 2 + 1);
        assert_gemm(&a, &b, 16, 16, 16);
    }
}

#[test]
fn gemm_random_32_cube() {
    for seed in 11..=13u64 {
        let a = random_bytes(32 * 32, seed);
        let b = random_bytes(32 * 32, seed + 100);
        assert_gemm(&a, &b, 32, 32, 32);
    }
}

#[test]
fn gemm_non_multiples() {
    assert_gemm(
        &random_bytes(17 * 23, 21),
        &random_bytes(23 * 19, 22),
        17,
        19,
        23,
    );
    assert_gemm(
        &random_bytes(20 * 9, 23),
        &random_bytes(9 * 20, 24),
        20,
        20,
        9,
    );
}

#[test]
fn gemm_random_seeds() {
    for seed in 0..16u64 {
        let m = 16 + (seed as usize % 5);
        let n = 16 + ((seed as usize * 3) % 7);
        let k = 16 + ((seed as usize * 5) % 9);
        let a = random_bytes(m * k, seed + 1000);
        let b = random_bytes(k * n, seed + 2000);
        assert_gemm(&a, &b, m, n, k);
    }
}

#[test]
fn gemm_special_patterns() {
    let len = 16 * 16;

    // All zero.
    assert_gemm(&vec![0i8; len], &vec![0i8; len], 16, 16, 16);

    // Identity B.
    let a = random_bytes(len, 31);
    let mut identity = vec![0i8; len];
    for i in 0..16 {
        identity[i * 16 + i] = 1;
    }
    assert_gemm(&a, &identity, 16, 16, 16);

    // All 127.
    assert_gemm(&vec![127i8; len], &vec![127i8; len], 16, 16, 16);

    // All -128.
    assert_gemm(&vec![-128i8; len], &vec![-128i8; len], 16, 16, 16);

    // Checkerboard ±127.
    let checker: Vec<i8> = (0..len)
        .map(|i| {
            if (i / 16 + i % 16) % 2 == 0 {
                127
            } else {
                -127
            }
        })
        .collect();
    assert_gemm(&checker, &checker, 16, 16, 16);

    // Mixed extremes.
    let extremes = [-128i8, -127, -1, 0, 1, 127];
    let mixed: Vec<i8> = (0..len)
        .map(|i| extremes[(i * 7 + i / 16) % extremes.len()])
        .collect();
    assert_gemm(&mixed, &mixed, 16, 16, 16);
}

#[test]
fn gemm_cycle_counts_16_cube() {
    let a = random_bytes(16 * 16, 41);
    let b = random_bytes(16 * 16, 42);
    let (_, npu) = run_gemm(&a, &b, 16, 16, 16);
    let counters = npu.counters();
    assert_eq!(counters.compute_cycles, 47);
    assert_eq!(counters.compute_cycles, COMPUTE_CYCLES);
    assert_eq!(counters.total_cycles, 63);
    assert_eq!(counters.load_cycles, LOAD_CYCLES);
    assert_eq!(counters.useful_macs, 4096);
}

#[test]
fn gemm_cycle_counts_32_cube() {
    let a = random_bytes(32 * 32, 43);
    let b = random_bytes(32 * 32, 44);
    let (_, npu) = run_gemm(&a, &b, 32, 32, 32);
    let counters = npu.counters();
    let tiles = 8u64;
    assert_eq!(counters.compute_cycles, tiles * 47);
    assert_eq!(counters.load_cycles, 4 * LOAD_CYCLES);
    assert_eq!(counters.total_cycles, 4 * 16 + tiles * 47);
    assert_eq!(counters.useful_macs, tiles * 4096);
}

#[test]
fn conv_cycle_counts_64_square() {
    let img = random_bytes(64 * 64, 51);
    let kernel = [1i8, -2, 3, -4, 5, -6, 7, -8, 9];
    let mut out = vec![0i32; 62 * 62];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3(&mut npu, &img, &kernel, &mut out, 64, 64);
    let counters = npu.counters();
    let tiles = 241u64;
    assert_eq!(counters.compute_cycles, tiles * COMPUTE_CYCLES);
    assert_eq!(counters.compute_cycles, 11_327);
    assert_eq!(counters.load_cycles, LOAD_CYCLES);
    assert_eq!(counters.total_cycles, 16 + tiles * 47);
    assert_eq!(counters.total_cycles, 11_343);
    assert_eq!(counters.useful_macs, 62 * 62 * 9);
}

#[test]
fn conv_matches_naive_64_square() {
    let img = random_bytes(64 * 64, 61);
    let kernel = [1i8, -2, 3, -4, 5, -6, 7, -8, 9];
    let expected = naive_conv(&img, &kernel, 64, 64);
    let mut out = vec![0i32; 62 * 62];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3(&mut npu, &img, &kernel, &mut out, 64, 64);
    assert_eq!(out.len(), expected.len());
    for (index, (got, want)) in out.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got, want, "conv mismatch at output {index}");
    }
}

#[test]
fn conv_matches_naive_tiny_image() {
    let img = random_bytes(4 * 5, 71);
    let kernel = [-128i8, 127, 0, 3, -3, 9, -9, 1, 2];
    let expected = naive_conv(&img, &kernel, 4, 5);
    let mut out = vec![0i32; 2 * 3];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3(&mut npu, &img, &kernel, &mut out, 4, 5);
    assert_eq!(out, expected);
}

#[test]
fn conv_small_images_are_noops() {
    let kernel = [1i8; 9];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let mut out = [0i32; 4];
    conv3x3(&mut npu, &[1, 2, 3, 4], &kernel, &mut out, 2, 2);
    assert_eq!(out, [0; 4]);
    assert_eq!(npu.counters().total_cycles, 0);
}

#[test]
fn array_skew_deskew_matches_reference() {
    let a = random_bytes(DIM * DIM, 81);
    let b = random_bytes(DIM * DIM, 82);
    let expected = naive_gemm(&a, &b, DIM, DIM, DIM);

    let mut weight = [[0i8; DIM]; DIM];
    for (kk, row) in weight.iter_mut().enumerate() {
        for (nn, cell) in row.iter_mut().enumerate() {
            *cell = b[kk * DIM + nn];
        }
    }

    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    npu.load_weight_tile(&weight);

    let mut actual = [[0i32; DIM]; DIM];
    for tick in 0..COMPUTE_CYCLES as usize {
        let mut input = BoundaryIn::default();
        for (kk, west) in input.west.iter_mut().enumerate() {
            let src = tick as isize - kk as isize;
            if (0..DIM as isize).contains(&src) {
                *west = a[src as usize * DIM + kk];
            }
        }
        npu.step(ControlSignal::Compute, input);

        let outputs = npu.south_outputs();
        for (nn, &value) in outputs.iter().enumerate() {
            let src = tick as isize - DIM as isize - nn as isize;
            if (0..DIM as isize).contains(&src) {
                actual[src as usize][nn] = value;
            }
        }
    }

    for (m, (got_row, want_row)) in actual.iter().zip(expected.chunks(DIM)).enumerate() {
        for (n, (&got, &want)) in got_row.iter().zip(want_row.iter()).enumerate() {
            assert_eq!(got, want, "skew/deskew mismatch at ({m}, {n})");
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware-level guarantees: two-phase snapshot, weight reversal, tile
// isolation. These use only the public `VirtualNpu` surface.
// ---------------------------------------------------------------------------

#[test]
fn snapshot_prevents_west_activation_teleport() {
    // If `step` read already-committed neighbours, a row's activation would
    // ripple across all 16 columns in a single tick. With the mandated
    // snapshot only column 0 may see the west boundary input.
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let mut weights = [[1i8; DIM]; DIM];
    weights[0][0] = 1;
    npu.load_weight_tile(&weights);
    npu.reset_datapath();

    let mut input = BoundaryIn::default();
    for (r, w) in input.west.iter_mut().enumerate() {
        *w = (r as i8) + 1;
    }
    npu.step(ControlSignal::Compute, input);

    let acts = npu.activation_grid();
    for (r, row) in acts.iter().enumerate() {
        assert_eq!(row[0], (r as i8) + 1, "west edge row {r}");
        for (c, &act) in row.iter().enumerate().skip(1) {
            assert_eq!(act, 0, "teleported to ({r},{c})");
        }
    }
}

#[test]
fn snapshot_prevents_north_psum_teleport() {
    // With a snapshot, row 0's fresh psum must not be visible to row 1 on the
    // same tick. Without it, row 1 (west activation 0) would inherit row 0's
    // product.
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let weights = [[1i8; DIM]; DIM];
    npu.load_weight_tile(&weights);
    npu.reset_datapath();

    let mut input = BoundaryIn::default();
    input.west[0] = 5;
    npu.step(ControlSignal::Compute, input);

    let psums = npu.psum_grid();
    assert_eq!(psums[0][0], 5);
    assert_eq!(psums[1][0], 0, "row 0 psum teleported into row 1");
}

#[test]
fn weight_load_holds_logical_matrix_not_transpose() {
    // Deliberately non-symmetric: w[r][c] depends on both indices.
    let mut w = [[0i8; DIM]; DIM];
    for (r, row) in w.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = ((r as i32 * 37 - c as i32 * 11 + 5) % 251 - 125) as i8;
        }
    }
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    npu.load_weight_tile(&w);
    for (r, row) in w.iter().enumerate() {
        for (c, &expected) in row.iter().enumerate() {
            assert_eq!(npu.core_state(r, c).weight, expected, "core ({r},{c})");
        }
    }
    // Spot-check that a transpose would actually be detected.
    assert_ne!(w[1][7], w[7][1]);
}

#[test]
fn reset_datapath_clears_state_but_keeps_weights() {
    let mut w = [[0i8; DIM]; DIM];
    for (r, row) in w.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = (r as i8).wrapping_mul(3).wrapping_add(c as i8);
        }
    }
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    npu.load_weight_tile(&w);
    let mut input = BoundaryIn::default();
    input.west[0] = 9;
    npu.step(ControlSignal::Compute, input);
    npu.reset_datapath();

    assert_eq!(npu.psum_grid(), [[0i32; DIM]; DIM]);
    assert_eq!(npu.activation_grid(), [[0i8; DIM]; DIM]);
    assert_eq!(npu.south_outputs(), [0i32; DIM]);
    for (r, row) in w.iter().enumerate() {
        for (c, &expected) in row.iter().enumerate() {
            assert_eq!(npu.core_state(r, c).weight, expected);
        }
    }
}

#[test]
fn repeated_gemm_on_same_npu_is_identical() {
    let m = 37;
    let n = 23;
    let k = 29;
    let a = random_bytes(m * k, 0x5eed);
    let b = random_bytes(k * n, 0x5eee);
    let expected = naive_gemm(&a, &b, m, n, k);

    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    for _ in 0..3 {
        let mut c = vec![0i32; m * n];
        gemm_i8(&mut npu, &a, &b, &mut c, m, n, k);
        assert_eq!(c, expected, "stale state leaked between runs");
    }
    let counters = npu.counters();
    assert_eq!(counters.useful_macs, 3 * (m * n * k) as u64);
}

// ---------------------------------------------------------------------------
// Adversarial correctness sweep.
// ---------------------------------------------------------------------------

fn assert_useful_macs(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) {
    let (_, npu) = run_gemm(a, b, m, n, k);
    assert_eq!(
        npu.counters().useful_macs,
        (m * n * k) as u64,
        "useful MACs must exclude padding for {m}x{n}x{k}"
    );
    let counters = npu.counters();
    assert_eq!(counters.raw_macs, counters.total_cycles * 256);
    assert!(npu.utilization_ppm() <= 1_000_000);
}

#[test]
fn gemm_unit_dimensions() {
    assert_gemm(&[7], &[-3], 1, 1, 1);
    assert_gemm(
        &random_bytes(16, 101),
        &random_bytes(16 * 16, 102),
        1,
        16,
        16,
    );
    assert_gemm(
        &random_bytes(16 * 16, 103),
        &random_bytes(16, 104),
        16,
        1,
        16,
    );
    assert_gemm(&random_bytes(16, 105), &random_bytes(16, 106), 16, 16, 1);
}

#[test]
fn gemm_k9_and_k17() {
    let a = random_bytes(19 * 9, 201);
    let b = random_bytes(9 * 23, 202);
    assert_gemm(&a, &b, 19, 23, 9);
    assert_useful_macs(&a, &b, 19, 23, 9);

    let a = random_bytes(18 * 17, 203);
    let b = random_bytes(17 * 21, 204);
    assert_gemm(&a, &b, 18, 21, 17);
    assert_useful_macs(&a, &b, 18, 21, 17);
}

#[test]
fn gemm_non_square_dimensions() {
    for &(m, n, k, seed) in &[
        (1, 40, 40, 301u64),
        (40, 1, 40, 302),
        (40, 40, 1, 303),
        (3, 31, 7, 304),
        (31, 3, 7, 305),
        (17, 33, 19, 306),
        (33, 17, 19, 307),
    ] {
        let a = random_bytes(m * k, seed);
        let b = random_bytes(k * n, seed + 1);
        assert_gemm(&a, &b, m, n, k);
        assert_useful_macs(&a, &b, m, n, k);
    }
}

#[test]
fn gemm_random_dimension_sweep_1_to_40() {
    for seed in 0..64u64 {
        let m = 1 + (seed as usize * 11 % 40);
        let n = 1 + (seed as usize * 17 % 40);
        let k = 1 + (seed as usize * 23 % 40);
        let a = random_bytes(m * k, seed * 3 + 1);
        let b = random_bytes(k * n, seed * 3 + 2);
        assert_gemm(&a, &b, m, n, k);
        assert_useful_macs(&a, &b, m, n, k);
    }
}

#[test]
fn gemm_all_min_128_hits_exact_accumulator_bound() {
    let len = DIM * DIM;
    let a = vec![-128i8; len];
    let b = vec![-128i8; len];
    let (c, npu) = run_gemm(&a, &b, DIM, DIM, DIM);
    let bound = 262_144i32;
    for (index, &value) in c.iter().enumerate() {
        assert_eq!(value, bound, "element {index}");
    }
    // The final capture is still present in the south output pin after the
    // last compute tick (`south_out[15] = C[15][15]`), while the live row-15
    // psum has already advanced to the next (out-of-range) wavefront. This
    // pins down that the output stage reads the *previous* tick's psum.
    assert_eq!(npu.south_outputs()[DIM - 1], bound);
    assert_eq!(npu.psum_grid()[DIM - 1][DIM - 1], 0);
    assert_eq!(npu.counters().total_cycles, TILE_TOTAL_CYCLES);
}

#[test]
fn gemm_accumulates_into_prefilled_c() {
    let m = 18;
    let n = 21;
    let k = 20;
    let a = random_bytes(m * k, 401);
    let b = random_bytes(k * n, 402);
    let base = naive_gemm(&a, &b, m, n, k);

    let mut c: Vec<i32> = (0..m * n).map(|i| (i as i32) * 7 - 500).collect();
    let bias = c.clone();
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8(&mut npu, &a, &b, &mut c, m, n, k);
    for i in 0..m * n {
        assert_eq!(c[i], base[i] + bias[i], "accumulate at {i}");
    }
}

#[test]
fn conv_non_square_and_minimal_images() {
    let kernel = [3i8, -5, 7, 11, -13, 17, -19, 23, -29];
    for &(h, w, seed) in &[
        (3usize, 3usize, 501u64),
        (3, 7, 502),
        (7, 3, 503),
        (5, 19, 504),
        (19, 5, 505),
        (4, 4, 506),
    ] {
        let img = random_bytes(h * w, seed);
        let expected = naive_conv(&img, &kernel, h, w);
        let mut out = vec![0i32; (h - 2) * (w - 2)];
        let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
        conv3x3(&mut npu, &img, &kernel, &mut out, h, w);
        assert_eq!(out, expected, "conv {h}x{w}");
        assert_eq!(npu.counters().useful_macs, ((h - 2) * (w - 2) * 9) as u64);
    }
}

#[test]
fn metrics_are_physically_bounded() {
    let img = random_bytes(64 * 64, 601);
    let kernel = [1i8, -2, 3, -4, 5, -6, 7, -8, 9];
    let mut out = vec![0i32; 62 * 62];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3(&mut npu, &img, &kernel, &mut out, 64, 64);
    let counters = npu.counters();
    assert_eq!(counters.raw_macs, counters.total_cycles * 256);
    assert_eq!(counters.useful_macs, 62 * 62 * 9);
    assert!(npu.utilization_ppm() <= 1_000_000);
    assert!(npu.compute_utilization_ppm() <= 1_000_000);
    // Scenario B is ~1.19% utilized.
    assert_eq!(npu.utilization_ppm(), 11_914);
}
