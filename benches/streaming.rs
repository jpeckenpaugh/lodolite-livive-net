//! Manual v2a streaming benchmark harness (no external dependencies).
//!
//! Run with `cargo bench --bench streaming`. Every workload is validated once
//! against a naive scalar `i32` host reference before timing, exact virtual
//! cycle tuples are asserted, and simulator wall-clock time is reported as the
//! median of five runs after a warmup.

use core::hint::black_box;
use std::time::{Duration, Instant};

use lodolite::{
    conv3x3, conv3x3_streamed, gemm_i8, gemm_i8_streamed, Counters, VirtualNpu, CYCLE_NS,
    MACS_PER_CYCLE,
};

const RUNS: usize = 5;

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

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn timed<T>(mut f: impl FnMut() -> T) -> Duration {
    let start = Instant::now();
    let value = f();
    let elapsed = start.elapsed();
    drop(black_box(value));
    elapsed
}

fn bench<T>(mut f: impl FnMut() -> T) -> Duration {
    for _ in 0..2 {
        drop(black_box(f()));
    }
    let mut samples = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        samples.push(timed(&mut f));
    }
    median(&mut samples)
}

fn run_gemm_tiled(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> (Vec<i32>, Counters) {
    let mut out = vec![0i32; m * n];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8(&mut npu, a, b, &mut out, m, n, k);
    (out, npu.counters())
}

fn run_gemm_streamed(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> (Vec<i32>, Counters) {
    let mut out = vec![0i32; m * n];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8_streamed(&mut npu, a, b, &mut out, m, n, k);
    (out, npu.counters())
}

fn run_conv_tiled(img: &[i8], kernel: &[i8; 9], h: usize, w: usize) -> (Vec<i32>, Counters) {
    let mut out = vec![0i32; (h - 2) * (w - 2)];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3(&mut npu, img, kernel, &mut out, h, w);
    (out, npu.counters())
}

fn run_conv_streamed(img: &[i8], kernel: &[i8; 9], h: usize, w: usize) -> (Vec<i32>, Counters) {
    let mut out = vec![0i32; (h - 2) * (w - 2)];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3_streamed(&mut npu, img, kernel, &mut out, h, w);
    (out, npu.counters())
}

fn utilization(useful: u64, cycles: u64) -> f64 {
    useful as f64 / (cycles * MACS_PER_CYCLE) as f64 * 100.0
}

fn virtual_us(cycles: u64) -> f64 {
    cycles as f64 * CYCLE_NS / 1_000.0
}

fn table1() {
    println!("Table 1 — U(T) curve (M = 16T, N = 16, K = 16, one weight residency)");
    println!(
        "{:>3} {:>5} {:>10} {:>7} {:>8} {:>7} {:>10} {:>9} {:>10} {:>10} {:>10} {:>11} {:>9}",
        "T",
        "M",
        "TiledTot",
        "Load",
        "Compute",
        "Total",
        "Virt us",
        "Useful",
        "U-comp %",
        "U-tot %",
        "Sim us",
        "Sim/Virt",
        "Theory",
    );

    let sizes = [1usize, 2, 4, 8, 16, 32, 64];
    for &t in &sizes {
        let m = 16 * t;
        let a = random_bytes(m * 16, 0x2000 + t as u64);
        let b = random_bytes(16 * 16, 0x3000 + t as u64);
        let expected = naive_gemm(&a, &b, m, 16, 16);

        let (tiled_out, tiled) = run_gemm_tiled(&a, &b, m, 16, 16);
        assert_eq!(tiled_out, expected, "tiled mismatch at T={t}");

        let (streamed_out, streamed) = run_gemm_streamed(&a, &b, m, 16, 16);
        assert_eq!(streamed_out, expected, "streamed mismatch at T={t}");

        // Exact cycle tuples: tiled is one load plus T isolated 47-tick tiles.
        let tiled_total = 16 + 47 * t as u64;
        assert_eq!(tiled.load_cycles, 16, "tiled load T={t}");
        assert_eq!(tiled.compute_cycles, 47 * t as u64, "tiled compute T={t}");
        assert_eq!(tiled.total_cycles, tiled_total, "tiled total T={t}");
        assert_eq!(tiled.useful_macs, 4096 * t as u64, "tiled useful T={t}");

        // Streamed: one load, one continuous M + 31 stream.
        assert_eq!(streamed.load_cycles, 16, "streamed load T={t}");
        assert_eq!(
            streamed.compute_cycles,
            (m + 31) as u64,
            "streamed compute T={t}"
        );
        assert_eq!(
            streamed.total_cycles,
            (m + 47) as u64,
            "streamed total T={t}"
        );
        assert_eq!(
            streamed.useful_macs,
            4096 * t as u64,
            "streamed useful T={t}"
        );

        let sim = bench(|| {
            let mut out = vec![0i32; m * 16];
            let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
            gemm_i8_streamed(&mut npu, black_box(&a), black_box(&b), &mut out, m, 16, 16);
            (npu.counters(), out)
        });
        let sim_us = sim.as_secs_f64() * 1e6;
        let virt_us = virtual_us(streamed.total_cycles);
        let compute_u = utilization(streamed.useful_macs, streamed.compute_cycles);
        let total_u = utilization(streamed.useful_macs, streamed.total_cycles);
        let theory_compute = 16.0 * t as f64 / (16.0 * t as f64 + 31.0) * 100.0;
        let theory_total = 16.0 * t as f64 / (16.0 * t as f64 + 47.0) * 100.0;

        println!(
            "{:>3} {:>5} {:>10} {:>7} {:>8} {:>7} {:>10} {:>9} {:>10} {:>10} {:>10} {:>11} {:>9}",
            t,
            m,
            tiled_total,
            streamed.load_cycles,
            streamed.compute_cycles,
            streamed.total_cycles,
            format!("{virt_us:.3}"),
            streamed.useful_macs,
            format!("{compute_u:.2}"),
            format!("{total_u:.2}"),
            format!("{sim_us:.2}"),
            format!("{:.2}", sim_us / virt_us),
            format!("{theory_compute:.2}/{theory_total:.2}"),
        );
    }
    println!();
}

struct GemmCase {
    name: &'static str,
    m: usize,
    n: usize,
    k: usize,
    seed: u64,
    tiled: (u64, u64, u64, u64),
    streamed: (u64, u64, u64, u64),
}

fn gemm_case(case: &GemmCase) {
    let a = random_bytes(case.m * case.k, case.seed);
    let b = random_bytes(case.k * case.n, case.seed + 1);
    let expected = naive_gemm(&a, &b, case.m, case.n, case.k);

    let (tiled_out, tc) = run_gemm_tiled(&a, &b, case.m, case.n, case.k);
    assert_eq!(tiled_out, expected, "{} tiled mismatch", case.name);
    assert_eq!(
        (
            tc.load_cycles,
            tc.compute_cycles,
            tc.total_cycles,
            tc.useful_macs
        ),
        case.tiled,
        "{} tiled counters",
        case.name
    );

    let (streamed_out, sc) = run_gemm_streamed(&a, &b, case.m, case.n, case.k);
    assert_eq!(streamed_out, expected, "{} streamed mismatch", case.name);
    assert_eq!(
        (
            sc.load_cycles,
            sc.compute_cycles,
            sc.total_cycles,
            sc.useful_macs
        ),
        case.streamed,
        "{} streamed counters",
        case.name
    );

    let tiled_sim = bench(|| {
        let mut out = vec![0i32; case.m * case.n];
        let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
        gemm_i8(
            &mut npu,
            black_box(&a),
            black_box(&b),
            &mut out,
            case.m,
            case.n,
            case.k,
        );
        (npu.counters(), out)
    });
    let streamed_sim = bench(|| {
        let mut out = vec![0i32; case.m * case.n];
        let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
        gemm_i8_streamed(
            &mut npu,
            black_box(&a),
            black_box(&b),
            &mut out,
            case.m,
            case.n,
            case.k,
        );
        (npu.counters(), out)
    });

    print_row(case.name, "tiled", &tc, tiled_sim);
    print_row(case.name, "streamed", &sc, streamed_sim);
}

fn conv_case(name: &'static str, h: usize, w: usize, seed: u64) {
    let pixels: Vec<u8> = {
        let mut state = seed;
        (0..h * w)
            .map(|_| (xorshift(&mut state) & 0xff) as u8)
            .collect()
    };
    let img: Vec<i8> = pixels.iter().map(|&p| (p as i16 - 128) as i8).collect();
    let kernel = [1i8, -2, 3, -4, 5, -6, 7, -8, 9];
    let expected = naive_conv(&img, &kernel, h, w);
    let positions = (h - 2) * (w - 2);
    let tiles = (positions + 15) / 16;
    let tiled_expected = (
        16,
        tiles as u64 * 47,
        16 + tiles as u64 * 47,
        positions as u64 * 9,
    );
    let streamed_expected = (
        16,
        (positions + 31) as u64,
        (positions + 47) as u64,
        positions as u64 * 9,
    );

    let (tiled_out, tc) = run_conv_tiled(&img, &kernel, h, w);
    assert_eq!(tiled_out, expected, "{name} tiled mismatch");
    assert_eq!(
        (
            tc.load_cycles,
            tc.compute_cycles,
            tc.total_cycles,
            tc.useful_macs
        ),
        tiled_expected,
        "{name} tiled counters"
    );

    let (streamed_out, sc) = run_conv_streamed(&img, &kernel, h, w);
    assert_eq!(streamed_out, expected, "{name} streamed mismatch");
    assert_eq!(
        (
            sc.load_cycles,
            sc.compute_cycles,
            sc.total_cycles,
            sc.useful_macs
        ),
        streamed_expected,
        "{name} streamed counters"
    );

    let tiled_sim = bench(|| {
        let mut out = vec![0i32; positions];
        let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
        conv3x3(&mut npu, black_box(&img), &kernel, &mut out, h, w);
        (npu.counters(), out)
    });
    let streamed_sim = bench(|| {
        let mut out = vec![0i32; positions];
        let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
        conv3x3_streamed(&mut npu, black_box(&img), &kernel, &mut out, h, w);
        (npu.counters(), out)
    });

    print_row(name, "tiled", &tc, tiled_sim);
    print_row(name, "streamed", &sc, streamed_sim);
}

fn print_row(workload: &str, mode: &str, counters: &Counters, sim: Duration) {
    let sim_us = sim.as_secs_f64() * 1e6;
    println!(
        "{:<12} {:<9} {:>8} {:>11} {:>10} {:>10} {:>11} {:>10} {:>9} {:>9}",
        workload,
        mode,
        counters.load_cycles,
        counters.compute_cycles,
        counters.total_cycles,
        format!("{:.3}", virtual_us(counters.total_cycles)),
        counters.useful_macs,
        format!(
            "{:.2}",
            utilization(counters.useful_macs, counters.compute_cycles)
        ),
        format!(
            "{:.2}",
            utilization(counters.useful_macs, counters.total_cycles)
        ),
        format!("{sim_us:.2}"),
    );
}

fn table2() {
    println!("Table 2 — tiled vs streamed workloads");
    println!(
        "{:<12} {:<9} {:>8} {:>11} {:>10} {:>10} {:>11} {:>10} {:>9} {:>9}",
        "Workload",
        "Mode",
        "Load Cyc",
        "Compute Cyc",
        "Total Cyc",
        "Virt us",
        "Useful MACs",
        "U-comp %",
        "U-tot %",
        "Sim us",
    );

    let cases = [
        GemmCase {
            name: "32^3",
            m: 32,
            n: 32,
            k: 32,
            seed: 0x4000,
            tiled: (64, 376, 440, 32_768),
            streamed: (64, 252, 316, 32_768),
        },
        GemmCase {
            name: "128^3",
            m: 128,
            n: 128,
            k: 128,
            seed: 0x4100,
            tiled: (1_024, 24_064, 25_088, 2_097_152),
            streamed: (1_024, 10_176, 11_200, 2_097_152),
        },
    ];

    for case in &cases {
        gemm_case(case);
    }
    conv_case("conv 64x64", 64, 64, 0x4200);
    println!();
}

fn main() {
    table1();
    table2();
}
