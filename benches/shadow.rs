//! Manual v2b shadow-weight benchmark harness (no external dependencies).
//!
//! Run with `cargo bench --bench shadow`. For 32³ and 128³ GEMMs the tiled,
//! streamed, and shadowed schedulers are validated once against a naive scalar
//! `i32` host reference, their exact cycle tuples are asserted, and simulator
//! wall-clock time is then reported as the median of five runs after warmup.

use core::hint::black_box;
use std::time::{Duration, Instant};

use lodolite::{
    gemm_i8, gemm_i8_shadowed, gemm_i8_streamed, Counters, VirtualNpu, CYCLE_NS, MACS_PER_CYCLE,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Tiled,
    Streamed,
    Shadowed,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::Tiled => "tiled",
            Mode::Streamed => "streamed",
            Mode::Shadowed => "shadowed",
        }
    }
}

fn run_mode(a: &[i8], b: &[i8], case: &Case, mode: Mode) -> (Vec<i32>, Counters) {
    let mut out = vec![0i32; case.m * case.n];
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    match mode {
        Mode::Tiled => gemm_i8(&mut npu, a, b, &mut out, case.m, case.n, case.k),
        Mode::Streamed => gemm_i8_streamed(&mut npu, a, b, &mut out, case.m, case.n, case.k),
        Mode::Shadowed => gemm_i8_shadowed(&mut npu, a, b, &mut out, case.m, case.n, case.k),
    }
    (out, npu.counters())
}

fn counter_tuple(c: &Counters) -> (u64, u64, u64, u64) {
    (
        c.load_cycles,
        c.compute_cycles,
        c.total_cycles,
        c.useful_macs,
    )
}

fn utilization(useful: u64, cycles: u64) -> f64 {
    useful as f64 / (cycles * MACS_PER_CYCLE) as f64 * 100.0
}

fn virtual_us(cycles: u64) -> f64 {
    cycles as f64 * CYCLE_NS / 1_000.0
}

struct Case {
    name: &'static str,
    m: usize,
    n: usize,
    k: usize,
    seed: u64,
    residues: u64,
    tiled: (u64, u64, u64, u64),
    streamed: (u64, u64, u64, u64),
    shadowed: (u64, u64, u64, u64),
}

fn print_row(workload: &str, mode: Mode, counters: &Counters, sim: Duration, tiled_total: u64) {
    let sim_us = sim.as_secs_f64() * 1e6;
    let delta = counters.total_cycles as i64 - tiled_total as i64;
    println!(
        "{:<9} {:<9} {:>8} {:>11} {:>10} {:>10} {:>11} {:>9} {:>9} {:>9} {:>9}",
        workload,
        mode.label(),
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
        format!("{delta:+}"),
    );
}

fn run_case(case: &Case) {
    let a = random_bytes(case.m * case.k, case.seed);
    let b = random_bytes(case.k * case.n, case.seed + 1);
    let expected = naive_gemm(&a, &b, case.m, case.n, case.k);

    // Validate all three schedulers once before any timing.
    let modes = [Mode::Tiled, Mode::Streamed, Mode::Shadowed];
    for mode in modes {
        let (out, counters) = run_mode(&a, &b, case, mode);
        assert_eq!(
            out,
            expected,
            "{} {} output mismatch",
            case.name,
            mode.label()
        );
        let want = match mode {
            Mode::Tiled => case.tiled,
            Mode::Streamed => case.streamed,
            Mode::Shadowed => case.shadowed,
        };
        assert_eq!(
            counter_tuple(&counters),
            want,
            "{} {} counter tuple",
            case.name,
            mode.label()
        );
    }

    for mode in modes {
        let sim = bench(|| {
            let mut out = vec![0i32; case.m * case.n];
            let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
            match mode {
                Mode::Tiled => gemm_i8(
                    &mut npu,
                    black_box(&a),
                    black_box(&b),
                    &mut out,
                    case.m,
                    case.n,
                    case.k,
                ),
                Mode::Streamed => gemm_i8_streamed(
                    &mut npu,
                    black_box(&a),
                    black_box(&b),
                    &mut out,
                    case.m,
                    case.n,
                    case.k,
                ),
                Mode::Shadowed => gemm_i8_shadowed(
                    &mut npu,
                    black_box(&a),
                    black_box(&b),
                    &mut out,
                    case.m,
                    case.n,
                    case.k,
                ),
            }
            (npu.counters(), out)
        });
        let (_, counters) = run_mode(&a, &b, case, mode);
        print_row(case.name, mode, &counters, sim, case.tiled.2);
    }
}

fn main() {
    println!("v2b shadow-weight benchmark — tiled vs streamed vs shadowed");
    println!(
        "{:<9} {:<9} {:>8} {:>11} {:>10} {:>10} {:>11} {:>9} {:>9} {:>9} {:>9}",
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
        "dTotal",
    );

    let cases = [
        Case {
            name: "32^3",
            m: 32,
            n: 32,
            k: 32,
            seed: 0x5100,
            residues: 4,
            tiled: (64, 376, 440, 32_768),
            streamed: (64, 252, 316, 32_768),
            shadowed: (19, 252, 271, 32_768),
        },
        Case {
            name: "128^3",
            m: 128,
            n: 128,
            k: 128,
            seed: 0x5200,
            residues: 64,
            tiled: (1_024, 24_064, 25_088, 2_097_152),
            streamed: (1_024, 10_176, 11_200, 2_097_152),
            shadowed: (79, 10_176, 10_255, 2_097_152),
        },
    ];

    for case in &cases {
        run_case(case);
    }

    println!();
    for case in &cases {
        let hidden = 15 * (case.residues - 1);
        let u_stream = utilization(case.streamed.3, case.streamed.2);
        let u_shadow = utilization(case.shadowed.3, case.shadowed.2);
        let u_tiled = utilization(case.tiled.3, case.tiled.2);
        println!(
            "{} (R={}): hidden load savings 15*(R-1) = {} cycles; U-total {:.2}% (tiled) / {:.2}% (streamed) -> {:.2}% (shadowed), +{:.2} pts vs streamed.",
            case.name,
            case.residues,
            hidden,
            u_tiled,
            u_stream,
            u_shadow,
            u_shadow - u_stream,
        );
    }
}
