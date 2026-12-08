//! Bit-exact integration tests for v2b shadow-weight GEMM scheduling.
//!
//! This tests crate may use `std`. Randomness is a deterministic fixed-seed
//! xorshift implemented locally; there are no dependencies. References are
//! local naive `i32` triple loops.

use lodolite::{
    gemm_i8_shadowed, gemm_i8_streamed, BoundaryIn, ControlSignal, MacCore, VirtualNpu, DIM,
    LOAD_CYCLES,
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

fn run_shadow(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> (Vec<i32>, VirtualNpu) {
    let mut c = vec![0i32; m * n];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8_shadowed(&mut npu, a, b, &mut c, m, n, k);
    (c, npu)
}

fn assert_shadow_gemm(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) {
    let expected = naive_gemm(a, b, m, n, k);
    let (actual, npu) = run_shadow(a, b, m, n, k);
    assert_eq!(actual.len(), expected.len(), "length for {m}x{n}x{k}");
    for (index, (got, want)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got, want, "mismatch at element {index} ({m}x{n}x{k})");
    }
    let counters = npu.counters();
    assert_eq!(
        counters.total_cycles,
        counters.load_cycles + counters.compute_cycles + counters.stall_cycles,
        "counter partition for {m}x{n}x{k}"
    );
    assert_eq!(
        counters.raw_macs,
        counters.total_cycles * 256,
        "raw MACs for {m}x{n}x{k}"
    );
    assert_eq!(
        counters.useful_macs,
        (m * n * k) as u64,
        "useful MACs must exclude padding and double-counting for {m}x{n}x{k}"
    );
}

/// Builds the `16×16` `B` tile for the residency `(k_tile, n_tile)`.
fn tile(b: &[i8], n: usize, k: usize, k_tile: usize, n_tile: usize) -> [[i8; DIM]; DIM] {
    let mut w = [[0i8; DIM]; DIM];
    for (kk, row) in w.iter_mut().enumerate() {
        let k_index = k_tile * DIM + kk;
        for (nn, cell) in row.iter_mut().enumerate() {
            let n_index = n_tile * DIM + nn;
            if k_index < k && n_index < n {
                *cell = b[k_index * n + n_index];
            }
        }
    }
    w
}

// ---------------------------------------------------------------------------
// MacCore registers and FSM.
// ---------------------------------------------------------------------------

#[test]
fn mac_core_is_eight_bytes_with_shadow() {
    assert_eq!(size_of::<MacCore>(), 8);
}

#[test]
fn shadow_load_reversal_settles_all_rows() {
    let mut w = [[0i8; DIM]; DIM];
    for (r, row) in w.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = (r as i8).wrapping_mul(11).wrapping_add(c as i8);
        }
    }
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    assert_eq!(npu.shadow_grid(), [[0i8; DIM]; DIM]);
    npu.load_shadow_tile(&w);
    assert_eq!(npu.shadow_grid(), w);
    assert_eq!(npu.counters().load_cycles, LOAD_CYCLES);
    assert_eq!(npu.counters().total_cycles, LOAD_CYCLES);
}

#[test]
fn compute_load_shadow_matches_compute_but_updates_shadow() {
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    // A single leftmost core: feed it directly through the boundary.
    for _ in 0..DIM {
        npu.step(ControlSignal::LoadWeight, BoundaryIn::default());
    }
    // Explicitly drive one core through both signals with identical inputs.
    // `npu` is only used to keep the test exercising the public array path.
    let mut a = MacCore::<lodolite::Int8>::new();
    let mut b = MacCore::<lodolite::Int8>::new();
    a.weight = 5;
    b.weight = 5;
    a.act_latch = 2;
    b.act_latch = 2;
    a.psum = 100;
    b.psum = 100;
    a.tick_with_shadow(ControlSignal::Compute, -7, 100, 0, 0);
    b.tick_with_shadow(ControlSignal::ComputeLoadShadow, -7, 100, 0, 42);
    assert_eq!(a.act_latch, b.act_latch);
    assert_eq!(a.psum, b.psum);
    assert_eq!(a.weight, b.weight);
    assert_eq!(b.shadow_weight, 42);
    assert_eq!(a.psum, 100 + (-7 * 5));
}

#[test]
fn reset_preserves_weight_and_shadow() {
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let w = tile(&random_bytes(DIM * DIM, 0x0100), DIM, DIM, 0, 0);
    let mut s = [[0i8; DIM]; DIM];
    for (r, row) in s.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = ((r * 3 + c * 5) % 251) as i8;
        }
    }
    npu.load_weight_tile(&w);
    npu.load_shadow_tile(&s);
    npu.step(ControlSignal::Compute, BoundaryIn::default());
    npu.reset_datapath();

    assert_eq!(npu.shadow_grid(), s);
    for (r, row) in w.iter().enumerate() {
        for (c, &expected) in row.iter().enumerate() {
            let core = npu.core_state(r, c);
            assert_eq!(core.weight, expected, "weight ({r},{c})");
            assert_eq!(core.act_latch, 0);
            assert_eq!(core.psum, 0);
        }
    }
    assert_eq!(npu.south_outputs(), [0; DIM]);
}

#[test]
fn load_weight_tile_preserves_shadow() {
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let s = tile(&random_bytes(DIM * DIM, 0x0200), DIM, DIM, 0, 0);
    npu.load_shadow_tile(&s);
    let w = tile(&random_bytes(DIM * DIM, 0x0201), DIM, DIM, 0, 0);
    npu.load_weight_tile(&w);
    assert_eq!(npu.shadow_grid(), s);
    for (r, row) in w.iter().enumerate() {
        for (c, &expected) in row.iter().enumerate() {
            assert_eq!(npu.core_state(r, c).weight, expected, "({r},{c})");
        }
    }
}

// ---------------------------------------------------------------------------
// Bit-exact equivalence.
// ---------------------------------------------------------------------------

#[test]
fn shadowed_matches_naive_16_cube() {
    let a = random_bytes(16 * 16, 0x0300);
    let b = random_bytes(16 * 16, 0x0301);
    assert_shadow_gemm(&a, &b, 16, 16, 16);
}

#[test]
fn shadowed_matches_naive_32_cube() {
    let a = random_bytes(32 * 32, 0x0400);
    let b = random_bytes(32 * 32, 0x0401);
    assert_shadow_gemm(&a, &b, 32, 32, 32);
}

#[test]
fn shadowed_matches_naive_128_cube() {
    let a = random_bytes(128 * 128, 0x0500);
    let b = random_bytes(128 * 128, 0x0501);
    assert_shadow_gemm(&a, &b, 128, 128, 128);
}

#[test]
fn shadowed_non_multiple_m() {
    for &m in &[1usize, 15, 17, 31, 33] {
        let a = random_bytes(m * 16, 0x0600 + m as u64);
        let b = random_bytes(16 * 16, 0x0700 + m as u64);
        assert_shadow_gemm(&a, &b, m, 16, 16);
    }
}

#[test]
fn shadowed_wide_n_and_k() {
    for &(m, n, k, seed) in &[
        (33usize, 37usize, 41usize, 0x0800u64),
        (17, 32, 33, 0x0801),
        (31, 48, 17, 0x0802),
        (15, 33, 47, 0x0803),
    ] {
        let a = random_bytes(m * k, seed);
        let b = random_bytes(k * n, seed + 1);
        assert_shadow_gemm(&a, &b, m, n, k);
    }
}

#[test]
fn shadowed_extreme_patterns() {
    let m = 32usize;
    let k = 16usize;
    let n = 16usize;
    let b = random_bytes(k * n, 0x0900);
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
        assert_shadow_gemm(a, &b, m, n, k);
    }
}

#[test]
fn shadowed_fixed_seeds() {
    for seed in 0..6u64 {
        let m = 16 * (seed as usize + 1);
        let n = 16 + (seed as usize % 2) * 16;
        let k = 16 + (seed as usize % 3) * 16;
        let a = random_bytes(m * k, 0x0a00 + seed);
        let b = random_bytes(k * n, 0x0b00 + seed);
        assert_shadow_gemm(&a, &b, m, n, k);
    }
}

#[test]
fn shadowed_r1_is_cycle_and_bit_identical_to_streamed() {
    let a = random_bytes(16 * 16, 0x0c00);
    let b = random_bytes(16 * 16, 0x0c01);

    let mut c_shadow = vec![0i32; 16 * 16];
    let mut npu_shadow = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8_shadowed(&mut npu_shadow, &a, &b, &mut c_shadow, 16, 16, 16);

    let mut c_stream = vec![0i32; 16 * 16];
    let mut npu_stream = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8_streamed(&mut npu_stream, &a, &b, &mut c_stream, 16, 16, 16);

    assert_eq!(c_shadow, c_stream);
    assert_eq!(npu_shadow.counters(), npu_stream.counters());
    // The final residency must leave the output pins visible, as streamed does.
    assert_eq!(npu_shadow.south_outputs(), npu_stream.south_outputs());
    assert_eq!(npu_shadow.east_outputs(), npu_stream.east_outputs());
    let counters = npu_shadow.counters();
    assert_eq!(
        (
            counters.load_cycles,
            counters.compute_cycles,
            counters.total_cycles
        ),
        (16, 47, 63)
    );
}

// ---------------------------------------------------------------------------
// Exact cycle accounting.
// ---------------------------------------------------------------------------

#[test]
fn shadowed_exact_counter_tuples() {
    for &(dim, load, compute, total, useful) in &[
        (16usize, 16u64, 47u64, 63u64, 4_096u64),
        (32, 19, 252, 271, 32_768),
        (128, 79, 10_176, 10_255, 2_097_152),
    ] {
        let a = random_bytes(dim * dim, 0x0d00 + dim as u64);
        let b = random_bytes(dim * dim, 0x0e00 + dim as u64);
        let (_, npu) = run_shadow(&a, &b, dim, dim, dim);
        let c = npu.counters();
        assert_eq!(c.load_cycles, load, "load {dim}^3");
        assert_eq!(c.compute_cycles, compute, "compute {dim}^3");
        assert_eq!(c.total_cycles, total, "total {dim}^3");
        assert_eq!(c.stall_cycles, 0, "stall {dim}^3");
        assert_eq!(c.useful_macs, useful, "useful {dim}^3");
        assert_eq!(c.raw_macs, 256 * total, "raw {dim}^3");
        assert_eq!(
            c.total_cycles,
            c.load_cycles + c.compute_cycles + c.stall_cycles
        );
    }
}

#[test]
fn shadowed_repeated_runs_are_identical_and_not_double_counted() {
    let (m, n, k) = (33usize, 37usize, 41usize);
    let a = random_bytes(m * k, 0x0f00);
    let b = random_bytes(k * n, 0x0f01);
    let expected = naive_gemm(&a, &b, m, n, k);

    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let mut first = vec![0i32; m * n];
    gemm_i8_shadowed(&mut npu, &a, &b, &mut first, m, n, k);
    let first_counters = npu.counters();
    assert_eq!(first, expected);
    assert_eq!(first_counters.useful_macs, (m * n * k) as u64);

    npu.reset_counters();
    let mut second = vec![0i32; m * n];
    gemm_i8_shadowed(&mut npu, &a, &b, &mut second, m, n, k);
    let second_counters = npu.counters();
    assert_eq!(second, first, "stale state leaked between runs");
    assert_eq!(second, expected);
    assert_eq!(second_counters, first_counters, "counters not reproducible");
    assert_eq!(
        second_counters.useful_macs,
        (m * n * k) as u64,
        "useful MACs were double-counted"
    );
}

#[test]
fn shadowed_accumulates_into_prefilled_c() {
    let (m, n, k) = (18usize, 21usize, 20usize);
    let a = random_bytes(m * k, 0x1000);
    let b = random_bytes(k * n, 0x1001);
    let base = naive_gemm(&a, &b, m, n, k);

    let mut c: Vec<i32> = (0..m * n).map(|i| (i as i32) * 3 - 400).collect();
    let bias = c.clone();
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8_shadowed(&mut npu, &a, &b, &mut c, m, n, k);
    for i in 0..m * n {
        assert_eq!(c[i], base[i] + bias[i], "accumulate at {i}");
    }
}

#[test]
fn shadowed_zero_dimensions_are_noops() {
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let mut c = [0i32; 4];
    gemm_i8_shadowed(&mut npu, &[], &[], &mut c, 0, 16, 16);
    gemm_i8_shadowed(&mut npu, &[], &[], &mut c, 16, 0, 16);
    gemm_i8_shadowed(&mut npu, &[], &[], &mut c, 16, 16, 0);
    assert_eq!(npu.counters().total_cycles, 0);
    assert_eq!(c, [0; 4]);
}

// ---------------------------------------------------------------------------
// Negative safety: early swap and missing final capture.
// ---------------------------------------------------------------------------

/// Drives one `16×16×16` stream with all-ones operands, optionally swapping in
/// a new all-twos weight tile mid-stream and optionally skipping the final
/// compute tick. Returns the captured `C`.
fn adversarial_stream(mid_swap: bool, skip_final: bool) -> Vec<i32> {
    let m = 16usize;
    let n = 16usize;
    let k = 16usize;
    let a = vec![1i8; m * k];
    let b1 = vec![1i8; k * n];
    let b2 = vec![2i8; k * n];

    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    npu.load_weight_tile(&tile(&b1, n, k, 0, 0));
    npu.reset_datapath();

    let mut c = vec![0i32; m * n];
    for tick in 0..m + 2 * DIM - 1 {
        if skip_final && tick + 1 == m + 2 * DIM - 1 {
            // Replace the tick that would pin `C[15][15]` with a swap.
            npu.swap_weights();
            break;
        }
        if mid_swap && tick == 20 {
            npu.load_shadow_tile(&tile(&b2, n, k, 0, 0));
            npu.swap_weights();
        }

        let mut input = BoundaryIn::default();
        for (kk, west) in input.west.iter_mut().enumerate() {
            let src = tick as isize - kk as isize;
            if (0..m as isize).contains(&src) {
                *west = a[src as usize * k + kk];
            }
        }
        npu.step(ControlSignal::Compute, input);

        let outputs = npu.south_outputs();
        for (nn, &value) in outputs.iter().enumerate() {
            let src = tick as isize - DIM as isize - nn as isize;
            if (0..m as isize).contains(&src) {
                c[src as usize * n + nn] += value;
            }
        }
    }
    c
}

#[test]
fn swapping_before_the_last_product_corrupts_output() {
    let expected = naive_gemm(&vec![1i8; 256], &vec![1i8; 256], 16, 16, 16);
    let corrupted = adversarial_stream(true, false);
    assert_ne!(
        corrupted, expected,
        "a mid-stream swap must not produce the correct result"
    );
    assert_ne!(
        corrupted[15 * 16 + 15],
        expected[15 * 16 + 15],
        "C[15][15] must be corrupted by a swap before its products complete"
    );
}

#[test]
fn skipping_the_final_compute_tick_loses_last_output() {
    let expected = naive_gemm(&vec![1i8; 256], &vec![1i8; 256], 16, 16, 16);
    let missing = adversarial_stream(false, true);
    assert_ne!(missing, expected, "missing final tick must lose output");
    assert_eq!(
        missing[15 * 16 + 15],
        0,
        "C[15][15] must not be captured without its pin tick"
    );
    assert_eq!(expected[15 * 16 + 15], 16);
}

// ---------------------------------------------------------------------------
// Shadow observability across the preload window.
// ---------------------------------------------------------------------------

#[test]
fn compute_load_shadow_pins_outputs_identically_during_live_stream() {
    // Drive two identical streams: one uses plain `Compute` throughout, the
    // other switches to `ComputeLoadShadow` while valid output rows are being
    // pinned. The output-pin/east-output stages must be identical every tick.
    let m = 16usize;
    let n = 16usize;
    let k = 16usize;
    let a = vec![1i8; m * k];
    let b = vec![1i8; k * n];

    let mut shadow = [[0i8; DIM]; DIM];
    for (r, row) in shadow.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = ((r * 19 + c * 7 + 3) % 251) as i8;
        }
    }

    let mut plain = VirtualNpu::<16, lodolite::Int8>::new();
    plain.load_weight_tile(&tile(&b, n, k, 0, 0));
    plain.reset_datapath();
    let mut overlapped = VirtualNpu::<16, lodolite::Int8>::new();
    overlapped.load_weight_tile(&tile(&b, n, k, 0, 0));
    overlapped.reset_datapath();

    let mut valid_outputs = 0usize;
    for tick in 0..m + 2 * DIM - 1 {
        let mut input = BoundaryIn::default();
        for (kk, west) in input.west.iter_mut().enumerate() {
            let src = tick as isize - kk as isize;
            if (0..m as isize).contains(&src) {
                *west = a[src as usize * k + kk];
            }
        }
        plain.step(ControlSignal::Compute, input);

        // Overlap a shadow shift with every tick that can pin a real output
        // (`tick >= 16`), feeding the same reversed logical-row pattern as the
        // scheduler.
        let overlap = tick >= DIM;
        if overlap {
            input.weight_north = shadow[DIM - 1 - ((tick - DIM) % DIM)];
        }
        overlapped.step(
            if overlap {
                ControlSignal::ComputeLoadShadow
            } else {
                ControlSignal::Compute
            },
            input,
        );

        assert_eq!(
            plain.south_outputs(),
            overlapped.south_outputs(),
            "south pin diverged at tick {tick}"
        );
        assert_eq!(
            plain.east_outputs(),
            overlapped.east_outputs(),
            "east output diverged at tick {tick}"
        );
        assert_eq!(
            plain.psum_grid(),
            overlapped.psum_grid(),
            "compute state diverged at tick {tick}"
        );
        assert_eq!(
            plain.activation_grid(),
            overlapped.activation_grid(),
            "activation state diverged at tick {tick}"
        );

        let t = tick as isize;
        for (nn, &value) in plain.south_outputs().iter().enumerate() {
            let src = t - DIM as isize - nn as isize;
            if (0..m as isize).contains(&src) && value != 0 {
                valid_outputs += 1;
            }
        }
    }

    assert!(
        valid_outputs > 0,
        "test did not exercise any live overlapped output"
    );
    assert_eq!(overlapped.south_outputs()[DIM - 1], 16);
}

#[test]
fn partial_shadow_feed_does_not_settle() {
    let mut w = [[0i8; DIM]; DIM];
    for (r, row) in w.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = ((r * 13 + c * 29 + 7) % 251) as i8;
        }
    }

    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    for t in 0..DIM - 1 {
        let logical = DIM - 1 - t;
        npu.step(
            ControlSignal::LoadShadow,
            BoundaryIn {
                west: [0; DIM],
                weight_north: w[logical],
                ..Default::default()
            },
        );
    }

    let partial = npu.shadow_grid();
    assert_ne!(partial, w, "a partial feed must not settle the tile");
    // Logical row 0 has not been presented yet, so the bottom core is empty;
    // every other core holds the row presented one tick earlier.
    assert_eq!(partial[DIM - 1], [0; DIM]);
    for r in 0..DIM - 1 {
        assert_eq!(partial[r], w[r + 1], "row {r} after partial feed");
    }

    npu.step(
        ControlSignal::LoadShadow,
        BoundaryIn {
            west: [0; DIM],
            weight_north: w[0],
            ..Default::default()
        },
    );
    assert_eq!(npu.shadow_grid(), w, "final tick must complete the settle");
}

#[test]
fn shadow_snapshot_prevents_same_tick_teleport() {
    let mut w = [[0i8; DIM]; DIM];
    for (r, row) in w.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = ((r as i8).wrapping_mul(17)).wrapping_add(c as i8);
        }
    }
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    npu.load_shadow_tile(&w);
    let before = npu.shadow_grid();

    let mut x = [0i8; DIM];
    let mut y = [0i8; DIM];
    for c in 0..DIM {
        x[c] = 100 + c as i8;
        y[c] = -100 - c as i8;
    }

    npu.step(
        ControlSignal::ComputeLoadShadow,
        BoundaryIn {
            west: [0; DIM],
            weight_north: x,
            ..Default::default()
        },
    );
    let after_first = npu.shadow_grid();
    assert_eq!(after_first[0], x, "row 0 takes the boundary row");
    // Every row shifts down by exactly one; in particular row 1 must see the
    // *previous tick's* row 0, not the boundary value presented this tick.
    for r in 1..DIM {
        assert_eq!(
            after_first[r],
            before[r - 1],
            "shadow teleported into row {r} in one tick"
        );
    }
    assert_ne!(after_first[1], x, "same-tick teleport into row 1");

    npu.step(
        ControlSignal::ComputeLoadShadow,
        BoundaryIn {
            west: [0; DIM],
            weight_north: y,
            ..Default::default()
        },
    );
    let after_second = npu.shadow_grid();
    assert_eq!(after_second[0], y);
    assert_eq!(after_second[1], x, "row 1 must see row 0's previous value");
    for r in 2..DIM {
        assert_eq!(after_second[r], before[r - 2]);
    }
}

/// Feeds one preload window exactly as `gemm_i8_shadowed` does for the
/// residency `(k_tile, n_tile)`, zero-filling rows/columns past `k`/`n`.
fn preload_window(
    npu: &mut VirtualNpu,
    b: &[i8],
    n: usize,
    k: usize,
    k_tile: usize,
    n_tile: usize,
) {
    for tick in 0..DIM {
        let logical = DIM - 1 - tick;
        let mut weight_north = [0i8; DIM];
        let k_index = k_tile * DIM + logical;
        if k_index < k {
            for (nn, cell) in weight_north.iter_mut().enumerate() {
                let n_index = n_tile * DIM + nn;
                if n_index < n {
                    *cell = b[k_index * n + n_index];
                }
            }
        }
        npu.step(
            ControlSignal::ComputeLoadShadow,
            BoundaryIn {
                west: [0; DIM],
                weight_north,
                ..Default::default()
            },
        );
    }
}

#[test]
fn partial_next_tiles_zero_fill_shadow_columns_and_rows() {
    let (n, k) = (17usize, 17usize);
    let b = random_bytes(k * n, 0x1200);

    // Next residency differs only in N: column 0 is real, 1..15 are padding.
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    preload_window(&mut npu, &b, n, k, 0, 1);
    let grid = npu.shadow_grid();
    for (r, row) in grid.iter().enumerate() {
        assert_eq!(row[0], b[r * n + 16], "real column, row {r}");
        for (c, &cell) in row.iter().enumerate().skip(1) {
            assert_eq!(cell, 0, "padded N column {c}, row {r}");
        }
    }

    // Next residency differs only in K: only logical row 0 (k index 16) is
    // real, so active shadow rows are zero-filled.
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    preload_window(&mut npu, &b, n, k, 1, 0);
    let grid = npu.shadow_grid();
    for (c, &cell) in grid[0].iter().enumerate() {
        assert_eq!(cell, b[16 * n + c], "real k row, column {c}");
    }
    for (r, row) in grid.iter().enumerate().skip(1) {
        for (c, &cell) in row.iter().enumerate() {
            assert_eq!(cell, 0, "padded K row {r}, column {c}");
        }
    }
}

#[test]
fn shadowed_extremes_across_swap_boundaries() {
    // R > 1 so the preload/swap path is exercised with saturated values.
    for &(m, n, k, seed) in &[
        (16usize, 32usize, 32usize, 0x1300u64),
        (1, 32, 32, 0x1301),
        (17, 33, 33, 0x1302),
    ] {
        let b = random_bytes(k * n, seed);
        let len = m * k;
        let patterns: Vec<Vec<i8>> = vec![
            vec![127i8; len],
            vec![-128i8; len],
            (0..len)
                .map(|i| if (i / k + i % k) % 2 == 0 { 127 } else { -128 })
                .collect(),
        ];
        for a in &patterns {
            assert_shadow_gemm(a, &b, m, n, k);
        }
    }
}

#[test]
fn reset_then_swap_without_stream_promotes_shadow() {
    let mut active = [[0i8; DIM]; DIM];
    let mut shadow = [[0i8; DIM]; DIM];
    for (r, (active_row, shadow_row)) in active.iter_mut().zip(shadow.iter_mut()).enumerate() {
        for (c, (active_cell, shadow_cell)) in
            active_row.iter_mut().zip(shadow_row.iter_mut()).enumerate()
        {
            *active_cell = (r as i8).wrapping_sub(c as i8);
            *shadow_cell = (c as i8).wrapping_mul(5).wrapping_sub(r as i8);
        }
    }
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    npu.load_weight_tile(&active);
    npu.load_shadow_tile(&shadow);
    npu.reset_datapath();
    npu.swap_weights();
    for (r, row) in shadow.iter().enumerate() {
        for (c, &expected) in row.iter().enumerate() {
            assert_eq!(npu.core_state(r, c).weight, expected, "({r},{c})");
            assert_eq!(npu.core_state(r, c).act_latch, 0);
            assert_eq!(npu.core_state(r, c).psum, 0);
        }
    }
    assert_eq!(npu.shadow_grid(), shadow);
}

#[test]
fn shadow_grid_starts_zero_and_holds_next_tile_after_preload() {
    let (n, k) = (32usize, 32usize);
    let b = random_bytes(k * n, 0x1100);
    let first = tile(&b, n, k, 0, 0);
    let next = tile(&b, n, k, 0, 1);

    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    assert_eq!(npu.shadow_grid(), [[0i8; DIM]; DIM]);

    npu.load_weight_tile(&first);
    npu.reset_datapath();
    assert_eq!(npu.shadow_grid(), [[0i8; DIM]; DIM]);

    // First 16 ticks of the first residency preload the next `(k, n)` tile.
    for tick in 0..DIM {
        let input = BoundaryIn {
            west: [0; DIM],
            weight_north: next[DIM - 1 - tick],
            ..Default::default()
        };
        npu.step(ControlSignal::ComputeLoadShadow, input);
    }

    assert_eq!(
        npu.shadow_grid(),
        next,
        "preload window must settle the entire next tile"
    );
    // Active weights are still the first tile until the swap boundary.
    for (r, row) in first.iter().enumerate() {
        for (c, &expected) in row.iter().enumerate() {
            assert_eq!(npu.core_state(r, c).weight, expected, "({r},{c})");
        }
    }
}
