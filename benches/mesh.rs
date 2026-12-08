//! Manual v2c mesh benchmark harness (no external dependencies).
//!
//! Run with `cargo bench --bench mesh`. A 128³ GEMM is run through the single
//! streamed, single shadowed, and `LodoliteMesh<2, 2>` tensor-parallel
//! schedulers, and a 64×64 valid 3×3 convolution through the single streamed
//! and mesh data-parallel schedulers. Every output is validated once against a
//! naive scalar `i32` host reference and every exact counter tuple is asserted
//! before timing. Simulator wall-clock time is the median of five runs after
//! warmup.

use core::hint::black_box;
use std::time::{Duration, Instant};

use lodolite::{
    conv3x3_streamed, gemm_i8_shadowed, gemm_i8_streamed, LodoliteMesh, CYCLE_NS, MACS_PER_CYCLE,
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

/// Normalised cycle/accounting row shared by the single-tile and mesh modes.
#[derive(Clone, Copy)]
struct Row {
    load: u64,
    compute: u64,
    stagger: u64,
    total: u64,
    useful: u64,
    /// Raw MACs across all silicon in use (tile count differs for the mesh).
    raw: u64,
}

impl Row {
    fn utilization(&self) -> f64 {
        if self.raw == 0 {
            0.0
        } else {
            self.useful as f64 / self.raw as f64 * 100.0
        }
    }

    fn compute_utilization(&self) -> f64 {
        if self.compute == 0 || self.raw == 0 {
            return 0.0;
        }
        // `raw / total` is the per-tick array width (256 × active tiles), so
        // this stays correct for both single-tile and mesh modes.
        let per_tick = self.raw as f64 / self.total as f64;
        self.useful as f64 / (self.compute as f64 * per_tick) * 100.0
    }

    fn virtual_us(&self) -> f64 {
        self.total as f64 * CYCLE_NS / 1_000.0
    }

    /// Useful GMAC/s at 500 MHz: useful MACs divided by virtual seconds.
    fn effective_gmacs(&self) -> f64 {
        self.useful as f64 / (self.total as f64 * CYCLE_NS)
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Streamed,
    Shadowed,
    Mesh,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::Streamed => "streamed",
            Mode::Shadowed => "shadowed",
            Mode::Mesh => "mesh",
        }
    }
}

fn run_gemm(a: &[i8], b: &[i8], case: &Case, mode: Mode) -> (Vec<i32>, Row) {
    let mut out = vec![0i32; case.m * case.n];
    match mode {
        Mode::Streamed => {
            let mut npu = lodolite::VirtualNpu::<16, lodolite::Int8>::new();
            gemm_i8_streamed(&mut npu, a, b, &mut out, case.m, case.n, case.k);
            let c = npu.counters();
            (
                out,
                Row {
                    load: c.load_cycles,
                    compute: c.compute_cycles,
                    stagger: 0,
                    total: c.total_cycles,
                    useful: c.useful_macs,
                    raw: c.total_cycles * MACS_PER_CYCLE,
                },
            )
        }
        Mode::Shadowed => {
            let mut npu = lodolite::VirtualNpu::<16, lodolite::Int8>::new();
            gemm_i8_shadowed(&mut npu, a, b, &mut out, case.m, case.n, case.k);
            let c = npu.counters();
            (
                out,
                Row {
                    load: c.load_cycles,
                    compute: c.compute_cycles,
                    stagger: 0,
                    total: c.total_cycles,
                    useful: c.useful_macs,
                    raw: c.total_cycles * MACS_PER_CYCLE,
                },
            )
        }
        Mode::Mesh => {
            let mut mesh = LodoliteMesh::<2, 2>::new();
            mesh.gemm_i8_tensor_parallel(a, b, &mut out, case.m, case.n, case.k);
            let c = mesh.counters();
            (
                out,
                Row {
                    load: c.load_cycles,
                    compute: c.compute_cycles,
                    stagger: c.stagger_cycles,
                    total: c.cycles,
                    useful: c.useful_macs,
                    raw: c.raw_macs,
                },
            )
        }
    }
}

fn print_row(workload: &str, mode: Mode, row: &Row, sim: Duration, streamed_total: u64) {
    let speedup = streamed_total as f64 / row.total as f64;
    println!(
        "{:<9} {:<9} {:>8} {:>11} {:>11} {:>10} {:>10} {:>11} {:>9} {:>9} {:>12} {:>9} {:>10}",
        workload,
        mode.label(),
        row.load,
        row.compute,
        row.stagger,
        row.total,
        format!("{:.3}", row.virtual_us()),
        row.useful,
        format!("{:.2}", row.compute_utilization()),
        format!("{:.2}", row.utilization()),
        format!("{:.2}", row.effective_gmacs()),
        format!("{:.2}", sim.as_secs_f64() * 1e6),
        format!("{speedup:.2}x"),
    );
}

struct Case {
    name: &'static str,
    m: usize,
    n: usize,
    k: usize,
    seed: u64,
    streamed: (u64, u64, u64, u64),
    shadowed: (u64, u64, u64, u64),
    mesh: (u64, u64, u64, u64, u64),
}

fn run_gemm_case(case: &Case) {
    let a = random_bytes(case.m * case.k, case.seed);
    let b = random_bytes(case.k * case.n, case.seed + 1);
    let expected = naive_gemm(&a, &b, case.m, case.n, case.k);

    // Validate every mode and assert its exact counter tuple once.
    for mode in [Mode::Streamed, Mode::Shadowed, Mode::Mesh] {
        let (out, row) = run_gemm(&a, &b, case, mode);
        assert_eq!(
            out,
            expected,
            "{} {} output mismatch",
            case.name,
            mode.label()
        );
        let want = match mode {
            Mode::Streamed => (
                case.streamed.0,
                case.streamed.1,
                case.streamed.2,
                case.streamed.3,
                0,
            ),
            Mode::Shadowed => (
                case.shadowed.0,
                case.shadowed.1,
                case.shadowed.2,
                case.shadowed.3,
                0,
            ),
            Mode::Mesh => case.mesh,
        };
        assert_eq!(
            (row.load, row.compute, row.total, row.useful, row.stagger),
            want,
            "{} {} counter tuple",
            case.name,
            mode.label()
        );
        if let Mode::Mesh = mode {
            // Mesh raw MACs must be cycles * four tiles * 256.
            assert_eq!(row.raw, row.total * 4 * MACS_PER_CYCLE);
        }
    }

    let streamed_total = case.streamed.2;
    for mode in [Mode::Streamed, Mode::Shadowed, Mode::Mesh] {
        let sim = bench(|| run_gemm(&a, &b, case, mode));
        let (_, row) = run_gemm(&a, &b, case, mode);
        print_row(case.name, mode, &row, sim, streamed_total);
    }
}

fn run_conv_case() {
    let (h, w) = (64usize, 64usize);
    let pixels: Vec<u8> = {
        let mut state = 0x6000u64;
        (0..h * w)
            .map(|_| (xorshift(&mut state) & 0xff) as u8)
            .collect()
    };
    let img: Vec<i8> = pixels.iter().map(|&p| (p as i16 - 128) as i8).collect();
    let kernel = [1i8, -2, 3, -4, 5, -6, 7, -8, 9];
    let expected = naive_conv(&img, &kernel, h, w);
    let positions = (h - 2) * (w - 2);

    // Streamed single tile.
    let mut out = vec![0i32; positions];
    let mut npu = lodolite::VirtualNpu::<16, lodolite::Int8>::new();
    conv3x3_streamed(&mut npu, &img, &kernel, &mut out, h, w);
    assert_eq!(out, expected, "conv streamed mismatch");
    let c = npu.counters();
    assert_eq!(
        (
            c.load_cycles,
            c.compute_cycles,
            c.total_cycles,
            c.useful_macs
        ),
        (16, 3_875, 3_891, 34_596),
        "conv streamed counter tuple"
    );
    let streamed = Row {
        load: c.load_cycles,
        compute: c.compute_cycles,
        stagger: 0,
        total: c.total_cycles,
        useful: c.useful_macs,
        raw: c.total_cycles * MACS_PER_CYCLE,
    };

    // Data-parallel mesh.
    let mut mesh_out = vec![0i32; positions];
    let mut mesh = LodoliteMesh::<2, 2>::new();
    mesh.conv3x3_data_parallel(&img, &kernel, &mut mesh_out, h, w);
    assert_eq!(mesh_out, expected, "conv mesh mismatch");
    let mc = mesh.counters();
    assert_eq!(
        (
            mc.load_cycles,
            mc.compute_cycles,
            mc.cycles,
            mc.useful_macs,
            mc.stagger_cycles
        ),
        (16, 992, 1_008, 34_596, 0),
        "conv mesh counter tuple"
    );
    assert_eq!(mc.raw_macs, 1_008 * 1024, "conv mesh raw MACs");
    for tile in &mc.tiles {
        assert_eq!(tile.total_cycles, mc.cycles, "conv mesh tile total cycles");
        assert_eq!(tile.raw_macs, mc.cycles * 256, "conv mesh tile raw MACs");
    }
    let mesh_row = Row {
        load: mc.load_cycles,
        compute: mc.compute_cycles,
        stagger: mc.stagger_cycles,
        total: mc.cycles,
        useful: mc.useful_macs,
        raw: mc.raw_macs,
    };

    let streamed_sim = bench(|| {
        let mut out = vec![0i32; positions];
        let mut npu = lodolite::VirtualNpu::<16, lodolite::Int8>::new();
        conv3x3_streamed(&mut npu, black_box(&img), &kernel, &mut out, h, w);
        (npu.counters(), out)
    });
    let mesh_sim = bench(|| {
        let mut out = vec![0i32; positions];
        let mut mesh = LodoliteMesh::<2, 2>::new();
        mesh.conv3x3_data_parallel(&img, &kernel, &mut out, h, w);
        (mesh.counters(), out)
    });

    print_row(
        "conv64",
        Mode::Streamed,
        &streamed,
        streamed_sim,
        streamed.total,
    );
    print_row("conv64", Mode::Mesh, &mesh_row, mesh_sim, streamed.total);
}

fn main() {
    println!("v2c mesh benchmark — streamed vs shadowed vs tensor-parallel mesh (128^3)");
    println!(
        "{:<9} {:<9} {:>8} {:>11} {:>11} {:>10} {:>10} {:>11} {:>9} {:>9} {:>12} {:>9} {:>10}",
        "Workload",
        "Mode",
        "Load Cyc",
        "Compute Cyc",
        "Stagger Cyc",
        "Total Cyc",
        "Virt us",
        "Useful MACs",
        "U-comp %",
        "U-tot %",
        "Eff GMAC/s",
        "Sim us",
        "Speedup",
    );

    let case = Case {
        name: "128^3",
        m: 128,
        n: 128,
        k: 128,
        seed: 0x6100,
        streamed: (1_024, 10_176, 11_200, 2_097_152),
        shadowed: (79, 10_176, 10_255, 2_097_152),
        mesh: (256, 2_816, 3_072, 2_097_152, 272),
    };
    run_gemm_case(&case);
    println!();

    println!("conv 64x64 — single streamed vs data-parallel mesh");
    println!(
        "{:<9} {:<9} {:>8} {:>11} {:>11} {:>10} {:>10} {:>11} {:>9} {:>9} {:>12} {:>9} {:>10}",
        "Workload",
        "Mode",
        "Load Cyc",
        "Compute Cyc",
        "Stagger Cyc",
        "Total Cyc",
        "Virt us",
        "Useful MACs",
        "U-comp %",
        "U-tot %",
        "Eff GMAC/s",
        "Sim us",
        "Speedup",
    );
    run_conv_case();

    println!();
    println!("Honesty note:");
    println!(
        "  K-chaining trades 4x silicon and a 17-tick strict stagger for lower latency on one"
    );
    println!(
        "  large GEMM; it does not raise per-tile efficiency. At 128^3 the shadowed single tile"
    );
    println!(
        "  reaches 79.88% U-total versus 66.67% for the mesh. Data parallelism raises throughput"
    );
    println!("  for independent work (conv 64x64: ~3.86x), not single-problem utilization.");
}
