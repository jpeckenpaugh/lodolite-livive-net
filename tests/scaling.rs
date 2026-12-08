use core::mem::size_of;
use lodolite::{
    conv3x3, conv3x3_streamed, gemm_i8, gemm_i8_shadowed, gemm_i8_streamed, BoundaryIn,
    ControlSignal, Int16, Int2, Int4, Int8, LodoliteMesh, MacCore, Precision, Ternary, VirtualNpu,
};

// ---------------------------------------------------------------------------
// Generic reference helpers for the scheduler and mesh parity matrix.
// ---------------------------------------------------------------------------

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn values<P: Precision>(len: usize, seed: u64) -> Vec<P::Elem> {
    let mut state = seed | 1;
    let span = (P::MAX_VAL - P::MIN_VAL + 1) as u64;
    (0..len)
        .map(|_| {
            let offset = (xorshift(&mut state) % span) as i32;
            P::clamp(P::MIN_VAL + offset)
        })
        .collect()
}

fn kernel<P: Precision>(seed: u64) -> [P::Elem; 9] {
    values::<P>(9, seed).try_into().unwrap()
}

fn ceil_div(value: usize, dim: usize) -> usize {
    (value + dim - 1) / dim
}

fn naive_gemm<P: Precision>(
    a: &[P::Elem],
    b: &[P::Elem],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<i64> {
    let mut c = vec![0i64; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0i64;
            for ki in 0..k {
                acc += P::elem_to_i64(a[mi * k + ki]) * P::elem_to_i64(b[ki * n + ni]);
            }
            c[mi * n + ni] = acc;
        }
    }
    c
}

fn naive_conv<P: Precision>(
    img: &[P::Elem],
    kernel: &[P::Elem; 9],
    h: usize,
    w: usize,
) -> Vec<i64> {
    if h < 3 || w < 3 {
        return Vec::new();
    }
    let out_h = h - 2;
    let out_w = w - 2;
    let mut out = vec![0i64; out_h * out_w];
    for y in 0..out_h {
        for x in 0..out_w {
            let mut acc = 0i64;
            for (tap, &weight) in kernel.iter().enumerate() {
                let image_row = y + tap / 3;
                let image_col = x + tap % 3;
                acc += P::elem_to_i64(img[image_row * w + image_col]) * P::elem_to_i64(weight);
            }
            out[y * out_w + x] = acc;
        }
    }
    out
}

fn assert_accs<P: Precision>(got: &[P::Acc], want: &[i64], context: &str) {
    assert_eq!(got.len(), want.len(), "length mismatch: {context}");
    for (index, (got, &want)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            P::acc_to_i64(*got),
            want,
            "value mismatch at {index}: {context}"
        );
    }
}

// ---------------------------------------------------------------------------
// Scheduler parity and exact accounting for every DIM × precision.
// ---------------------------------------------------------------------------

fn check_tiled_gemm<const DIM: usize, P: Precision>(m: usize, n: usize, k: usize, seed: u64) {
    let a = values::<P>(m * k, seed);
    let b = values::<P>(k * n, seed ^ 0x9E37_79B9_7F4A_7C15);
    let expected = naive_gemm::<P>(&a, &b, m, n, k);
    let mut c = vec![P::ZERO_ACC; m * n];

    let mut npu = VirtualNpu::<DIM, P>::new();
    gemm_i8(&mut npu, &a, &b, &mut c, m, n, k);
    assert_accs::<P>(&c, &expected, &format!("tiled gemm {m}x{n}x{k} DIM={DIM}"));

    let counters = npu.counters();
    let m_tiles = ceil_div(m, DIM) as u64;
    let n_tiles = ceil_div(n, DIM) as u64;
    let k_tiles = ceil_div(k, DIM) as u64;
    let loads = k_tiles * n_tiles;
    let load = loads * DIM as u64;
    let compute = m_tiles * loads * VirtualNpu::<DIM, P>::COMPUTE_CYCLES;
    assert_eq!(
        counters.load_cycles, load,
        "tiled load {m}x{n}x{k} DIM={DIM}"
    );
    assert_eq!(
        counters.compute_cycles, compute,
        "tiled compute {m}x{n}x{k}"
    );
    assert_eq!(counters.total_cycles, load + compute, "tiled total");
    assert_eq!(counters.stall_cycles, 0);
    assert_eq!(counters.useful_macs, (m * n * k) as u64);
    assert_eq!(
        counters.weight_bytes_loaded,
        loads * DIM as u64 * P::packed_bytes(DIM),
        "tiled weight bytes"
    );
}

fn check_streamed_gemm<const DIM: usize, P: Precision>(m: usize, n: usize, k: usize, seed: u64) {
    let a = values::<P>(m * k, seed);
    let b = values::<P>(k * n, seed ^ 0xA5A5_A5A5_A5A5_A5A5);
    let expected = naive_gemm::<P>(&a, &b, m, n, k);
    let mut c = vec![P::ZERO_ACC; m * n];

    let mut npu = VirtualNpu::<DIM, P>::new();
    gemm_i8_streamed(&mut npu, &a, &b, &mut c, m, n, k);
    assert_accs::<P>(
        &c,
        &expected,
        &format!("streamed gemm {m}x{n}x{k} DIM={DIM}"),
    );

    let counters = npu.counters();
    let residencies = ceil_div(k, DIM) as u64 * ceil_div(n, DIM) as u64;
    let compute = residencies * (m + 2 * DIM - 1) as u64;
    let load = residencies * DIM as u64;
    assert_eq!(counters.load_cycles, load, "streamed load");
    assert_eq!(counters.compute_cycles, compute, "streamed compute");
    assert_eq!(counters.total_cycles, load + compute, "streamed total");
    assert_eq!(counters.stall_cycles, 0);
    assert_eq!(counters.useful_macs, (m * n * k) as u64);
    assert_eq!(
        counters.weight_bytes_loaded,
        load * P::packed_bytes(DIM),
        "streamed weight bytes"
    );
}

fn check_shadowed_gemm<const DIM: usize, P: Precision>(m: usize, n: usize, k: usize, seed: u64) {
    let a = values::<P>(m * k, seed);
    let b = values::<P>(k * n, seed ^ 0x0123_4567_89AB_CDEF);
    let expected = naive_gemm::<P>(&a, &b, m, n, k);
    let mut c = vec![P::ZERO_ACC; m * n];

    let mut npu = VirtualNpu::<DIM, P>::new();
    gemm_i8_shadowed(&mut npu, &a, &b, &mut c, m, n, k);
    assert_accs::<P>(
        &c,
        &expected,
        &format!("shadowed gemm {m}x{n}x{k} DIM={DIM}"),
    );

    let counters = npu.counters();
    let residencies = ceil_div(k, DIM) as u64 * ceil_div(n, DIM) as u64;
    assert!(residencies > 1, "shadowed check must have R > 1");
    let compute = residencies * (m + 2 * DIM - 1) as u64;
    let load = DIM as u64 + (residencies - 1);
    assert_eq!(counters.load_cycles, load, "shadowed load");
    assert_eq!(counters.compute_cycles, compute, "shadowed compute");
    assert_eq!(counters.total_cycles, load + compute, "shadowed total");
    assert_eq!(counters.stall_cycles, 0);
    assert_eq!(counters.useful_macs, (m * n * k) as u64);
}

fn check_conv<const DIM: usize, P: Precision>(h: usize, w: usize, seed: u64) {
    let img = values::<P>(h * w, seed);
    let kernel = kernel::<P>(seed ^ 0xDEAD_BEEF_CAFE_F00D);
    let expected = naive_conv::<P>(&img, &kernel, h, w);
    let positions = ((h - 2) * (w - 2)) as u64;

    // Tiled conv.
    let mut out = vec![P::ZERO_ACC; expected.len()];
    let mut npu = VirtualNpu::<DIM, P>::new();
    conv3x3(&mut npu, &img, &kernel, &mut out, h, w);
    assert_accs::<P>(&out, &expected, &format!("tiled conv {h}x{w}"));
    let counters = npu.counters();
    let k_tiles = ceil_div(9, DIM) as u64;
    let tiles = ceil_div((h - 2) * (w - 2), DIM) as u64;
    let load = k_tiles * DIM as u64;
    let compute = k_tiles * tiles * VirtualNpu::<DIM, P>::COMPUTE_CYCLES;
    assert_eq!(counters.load_cycles, load, "tiled conv load");
    assert_eq!(counters.compute_cycles, compute, "tiled conv compute");
    assert_eq!(counters.total_cycles, load + compute, "tiled conv total");
    assert_eq!(counters.useful_macs, positions * 9);
    assert_eq!(counters.weight_bytes_loaded, load * P::packed_bytes(DIM));

    // Streamed conv.
    let mut out = vec![P::ZERO_ACC; expected.len()];
    let mut npu = VirtualNpu::<DIM, P>::new();
    conv3x3_streamed(&mut npu, &img, &kernel, &mut out, h, w);
    assert_accs::<P>(&out, &expected, &format!("streamed conv {h}x{w}"));
    let counters = npu.counters();
    let compute = k_tiles * (positions + (2 * DIM - 1) as u64);
    let load = k_tiles * DIM as u64;
    assert_eq!(counters.load_cycles, load, "streamed conv load");
    assert_eq!(counters.compute_cycles, compute, "streamed conv compute");
    assert_eq!(counters.total_cycles, load + compute, "streamed conv total");
    assert_eq!(counters.stall_cycles, 0);
    assert_eq!(counters.useful_macs, positions * 9);
    assert_eq!(counters.weight_bytes_loaded, load * P::packed_bytes(DIM));
}

fn exercise_scheduler<const DIM: usize, P: Precision>() {
    let cases = [
        (1, DIM + 1, DIM + 1),
        (DIM - 1, DIM + 1, DIM + 1),
        (DIM + 1, DIM + 1, DIM + 1),
    ];
    for (index, &(m, n, k)) in cases.iter().enumerate() {
        let seed = 0x5A00 + index as u64 * 16;
        check_tiled_gemm::<DIM, P>(m, n, k, seed);
        check_streamed_gemm::<DIM, P>(m, n, k, seed + 1);
    }
    let (m, n, k) = cases[2];
    check_shadowed_gemm::<DIM, P>(m, n, k, 0x5B00);

    // Two small images cover positions below and above DIM, both non-multiples.
    check_conv::<DIM, P>(5, 5, 0x5C00);
    check_conv::<DIM, P>(3, DIM + 3, 0x5D00);
}

macro_rules! scheduler_matrix {
    ($name:ident, $prec:ty) => {
        #[test]
        fn $name() {
            exercise_scheduler::<4, $prec>();
            exercise_scheduler::<8, $prec>();
            exercise_scheduler::<16, $prec>();
            exercise_scheduler::<32, $prec>();
            exercise_scheduler::<64, $prec>();
        }
    };
}

scheduler_matrix!(scheduler_int2_all_dims, Int2);
scheduler_matrix!(scheduler_ternary_all_dims, Ternary);
scheduler_matrix!(scheduler_int4_all_dims, Int4);
scheduler_matrix!(scheduler_int8_all_dims, Int8);
scheduler_matrix!(scheduler_int16_all_dims, Int16);

// ---------------------------------------------------------------------------
// Mesh parity at non-default DIM and precision.
// ---------------------------------------------------------------------------

fn check_mesh<const DIM: usize, P: Precision>() {
    let (m, n, k) = (DIM + 3, 2 * DIM + 2, 2 * DIM + 1);
    let a = values::<P>(m * k, 0x6A00 + DIM as u64);
    let b = values::<P>(k * n, 0x6B00 + DIM as u64);
    let expected = naive_gemm::<P>(&a, &b, m, n, k);
    let mut c = vec![P::ZERO_ACC; m * n];

    let mut mesh = LodoliteMesh::<2, 2, DIM, P>::new();
    mesh.gemm_i8_tensor_parallel(&a, &b, &mut c, m, n, k);
    assert_accs::<P>(&c, &expected, "mesh tensor gemm");
    let counters = mesh.counters();
    assert_eq!(counters.useful_macs, (m * n * k) as u64);
    assert_eq!(
        counters.raw_macs,
        counters.cycles * 4 * VirtualNpu::<DIM, P>::MACS_PER_CYCLE
    );
    assert_eq!(
        counters.compute_cycles + counters.load_cycles,
        counters.cycles
    );
    for tile in &counters.tiles {
        assert_eq!(tile.total_cycles, counters.cycles);
    }

    let (h, w) = (2 * DIM + 3, 2 * DIM + 1);
    let img = values::<P>(h * w, 0x6C00 + DIM as u64);
    let kernel = kernel::<P>(0x6D00 + DIM as u64);
    let expected = naive_conv::<P>(&img, &kernel, h, w);
    let positions = (h - 2) * (w - 2);
    let mut out = vec![P::ZERO_ACC; positions];
    let mut mesh = LodoliteMesh::<2, 2, DIM, P>::new();
    mesh.conv3x3_data_parallel(&img, &kernel, &mut out, h, w);
    assert_accs::<P>(&out, &expected, "mesh data-parallel conv");
    let counters = mesh.counters();
    assert_eq!(counters.useful_macs, (positions * 9) as u64);
    assert_eq!(counters.stagger_cycles, 0);
    assert_eq!(
        counters.raw_macs,
        counters.cycles * 4 * VirtualNpu::<DIM, P>::MACS_PER_CYCLE
    );
    for tile in &counters.tiles {
        assert_eq!(tile.total_cycles, counters.cycles);
    }
}

#[test]
fn mesh_parity_dim8_int8() {
    check_mesh::<8, Int8>();
}

#[test]
fn mesh_parity_dim8_int4() {
    check_mesh::<8, Int4>();
}

#[test]
fn mesh_parity_dim4_int2() {
    check_mesh::<4, Int2>();
}

fn run_single_tile_gemm<const DIM: usize, P: Precision>() {
    let mut npu = VirtualNpu::<DIM, P>::new();
    let mut a = [[P::ZERO; DIM]; DIM];
    let mut b = [[P::ZERO; DIM]; DIM];

    for r in 0..DIM {
        for c in 0..DIM {
            let av = ((r * 7 + c * 3) % 13) as i32 - 6;
            let bv = ((r * 5 + c * 11) % 15) as i32 - 7;
            a[r][c] = P::clamp(av);
            b[r][c] = P::clamp(bv);
        }
    }

    let mut expected = [[0i64; DIM]; DIM];
    for m in 0..DIM {
        for n in 0..DIM {
            let mut sum = 0i64;
            for k in 0..DIM {
                sum += P::elem_to_i64(a[m][k]) * P::elem_to_i64(b[k][n]);
            }
            expected[m][n] = sum;
        }
    }

    npu.load_weight_tile(&b);
    assert_eq!(
        npu.counters().load_cycles,
        VirtualNpu::<DIM, P>::LOAD_CYCLES
    );
    assert_eq!(
        npu.counters().weight_bytes_loaded,
        (DIM as u64) * P::packed_bytes(DIM)
    );

    npu.reset_datapath();
    let mut actual = [[0i64; DIM]; DIM];
    for t in 0..VirtualNpu::<DIM, P>::COMPUTE_CYCLES as usize {
        let mut west = [P::ZERO; DIM];
        for (k, slot) in west.iter_mut().enumerate() {
            let m = t as isize - k as isize;
            if (0..DIM as isize).contains(&m) {
                *slot = a[m as usize][k];
            }
        }
        npu.step(
            ControlSignal::Compute,
            BoundaryIn {
                west,
                ..Default::default()
            },
        );
        let south = npu.south_outputs();
        for (n, &val) in south.iter().enumerate() {
            let m = t as isize - DIM as isize - n as isize;
            if (0..DIM as isize).contains(&m) {
                actual[m as usize][n] = P::acc_to_i64(val);
            }
        }
    }

    assert_eq!(actual, expected);
    assert_eq!(
        npu.counters().total_cycles,
        VirtualNpu::<DIM, P>::TILE_TOTAL_CYCLES
    );
}

macro_rules! test_precision_dim_matrix {
    ($name:ident, $prec:ty) => {
        #[test]
        fn $name() {
            run_single_tile_gemm::<4, $prec>();
            run_single_tile_gemm::<8, $prec>();
            run_single_tile_gemm::<16, $prec>();
            run_single_tile_gemm::<32, $prec>();
            run_single_tile_gemm::<64, $prec>();
        }
    };
}

test_precision_dim_matrix!(gemm_int2_all_dims, Int2);
test_precision_dim_matrix!(gemm_ternary_all_dims, Ternary);
test_precision_dim_matrix!(gemm_int4_all_dims, Int4);
test_precision_dim_matrix!(gemm_int8_all_dims, Int8);
test_precision_dim_matrix!(gemm_int16_all_dims, Int16);

#[test]
fn core_sizes_match_precision() {
    assert_eq!(size_of::<MacCore<Int2>>(), 8);
    assert_eq!(size_of::<MacCore<Ternary>>(), 8);
    assert_eq!(size_of::<MacCore<Int4>>(), 8);
    assert_eq!(size_of::<MacCore<Int8>>(), 8);
    assert_eq!(size_of::<MacCore<Int16>>(), 16);
}

#[test]
fn int16_accumulator_exceeds_i32_without_overflow() {
    let mut core = MacCore::<Int16>::new();
    core.weight = i16::MAX;
    let mut acc = 0i64;
    for _ in 0..4 {
        core.tick(ControlSignal::Compute, i16::MAX, acc, 0);
        acc = core.psum;
    }
    let expected = 4i64 * (i16::MAX as i64) * (i16::MAX as i64);
    assert_eq!(acc, expected);
    assert!(acc > i32::MAX as i64);
}
