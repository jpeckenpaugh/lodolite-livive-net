//! Manual benchmark harness (no external dependencies).
//!
//! Run with `cargo bench --bench workloads`. Each workload is validated once
//! against a naive scalar `i32` host reference, then both the reference and the
//! simulator are timed with a warmup plus the median of five runs.

use core::hint::black_box;
use std::time::{Duration, Instant};

use lodolite::{conv3x3, gemm_i8, VirtualNpu, COMPUTE_CYCLES, CYCLE_NS, MACS_PER_CYCLE};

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

struct Row {
    workload: &'static str,
    tiles: u64,
    compute_cycles: u64,
    total_cycles: u64,
    useful_macs: u64,
    host_seconds: f64,
    sim_seconds: f64,
}

impl Row {
    fn print(&self) {
        let virtual_us = self.total_cycles as f64 * CYCLE_NS / 1_000.0;
        let host_us = self.host_seconds * 1e6;
        let sim_us = self.sim_seconds * 1e6;
        let effective_gops = self.useful_macs as f64 * 2.0 / self.host_seconds / 1e9;
        let sim_gops = self.useful_macs as f64 * 2.0 / self.sim_seconds / 1e9;
        let utilization =
            self.useful_macs as f64 / (self.total_cycles * MACS_PER_CYCLE) as f64 * 100.0;
        let compute_util =
            self.useful_macs as f64 / (self.compute_cycles * MACS_PER_CYCLE) as f64 * 100.0;

        println!(
            "{:<20} {:>6} {:>11} {:>11} {:>11} {:>12} {:>11} {:>10} {:>10} {:>8} {:>11}",
            self.workload,
            self.tiles,
            self.compute_cycles,
            self.total_cycles,
            format!("{virtual_us:.3}"),
            format!("{host_us:.3}"),
            format!("{sim_us:.3}"),
            format!("{effective_gops:.2}"),
            format!("{sim_gops:.2}"),
            format!("{utilization:.2}"),
            format!("{compute_util:.2}"),
        );
    }
}

fn gemm_row(workload: &'static str, m: usize, n: usize, k: usize, seed: u64) -> Row {
    let a = random_bytes(m * k, seed);
    let b = random_bytes(k * n, seed + 1);
    let expected = naive_gemm(&a, &b, m, n, k);

    let mut checked_out = vec![0i32; m * n];
    let mut checked_npu = VirtualNpu::<16, lodolite::Int8>::new();
    gemm_i8(&mut checked_npu, &a, &b, &mut checked_out, m, n, k);
    assert_eq!(checked_out, expected, "{workload}: simulator != reference");
    let checked = checked_npu.counters();

    let host = bench(|| naive_gemm(black_box(&a), black_box(&b), m, n, k));

    let sim = bench(|| {
        let mut out = vec![0i32; m * n];
        let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
        gemm_i8(&mut npu, black_box(&a), black_box(&b), &mut out, m, n, k);
        (npu.counters(), out)
    });

    Row {
        workload,
        tiles: checked.compute_cycles / COMPUTE_CYCLES,
        compute_cycles: checked.compute_cycles,
        total_cycles: checked.total_cycles,
        useful_macs: checked.useful_macs,
        host_seconds: host.as_secs_f64(),
        sim_seconds: sim.as_secs_f64(),
    }
}

fn conv_row(workload: &'static str, h: usize, w: usize, seed: u64) -> Row {
    // Deterministic u8 pixels mapped to centered i8 via `p - 128`.
    let pixels: Vec<u8> = {
        let mut state = seed;
        (0..h * w)
            .map(|_| (xorshift(&mut state) & 0xff) as u8)
            .collect()
    };
    let img: Vec<i8> = pixels.iter().map(|&p| (p as i16 - 128) as i8).collect();
    let kernel = [1i8, -2, 3, -4, 5, -6, 7, -8, 9];
    let expected = naive_conv(&img, &kernel, h, w);

    let mut checked_out = vec![0i32; (h - 2) * (w - 2)];
    let mut checked_npu = VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3(&mut checked_npu, &img, &kernel, &mut checked_out, h, w);
    assert_eq!(checked_out, expected, "{workload}: simulator != reference");
    let checked = checked_npu.counters();

    let host = bench(|| naive_conv(black_box(&img), &kernel, h, w));

    let sim = bench(|| {
        let mut out = vec![0i32; (h - 2) * (w - 2)];
        let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
        conv3x3(&mut npu, black_box(&img), &kernel, &mut out, h, w);
        (npu.counters(), out)
    });

    Row {
        workload,
        tiles: checked.compute_cycles / COMPUTE_CYCLES,
        compute_cycles: checked.compute_cycles,
        total_cycles: checked.total_cycles,
        useful_macs: checked.useful_macs,
        host_seconds: host.as_secs_f64(),
        sim_seconds: sim.as_secs_f64(),
    }
}

fn main() {
    println!(
        "{:<20} {:>6} {:>11} {:>11} {:>11} {:>12} {:>11} {:>10} {:>10} {:>8} {:>11}",
        "Workload",
        "Tiles",
        "Compute Cyc",
        "Total Cyc",
        "Virt NPU us",
        "Host Ref us",
        "Simulator",
        "Eff GOPS",
        "Sim GOPS",
        "Util %",
        "Cmp Util %",
    );

    let rows = [
        gemm_row("A 16x16x16", 16, 16, 16, 0x1234_5678),
        conv_row("B conv3x3 64x64", 64, 64, 0x9abc_def0),
        gemm_row("C 128x128x128", 128, 128, 128, 0x0fed_cba9),
    ];

    for row in &rows {
        row.print();
    }
}
