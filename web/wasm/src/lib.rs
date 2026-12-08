//! Raw WebAssembly bridge for the lodolite browser demo.
//!
//! No wasm-bindgen and no allocator crossing the ABI. The host copies model
//! bytes and the prompt into fixed static buffers via the exported pointers,
//! then calls the plain `extern "C"` functions below. All wall-clock timing is
//! the host's job; this module only reports deterministic simulator counters.

#![allow(clippy::missing_safety_doc)]

use core::cell::UnsafeCell;

use lodolite::{
    conv3x3, conv3x3_streamed, gemm_i8, gemm_i8_shadowed, gemm_i8_streamed, Int16, Int2, Int4,
    Int8, Precision, PrecisionKind, Ternary, VirtualNpu,
};
use tiny_benchmark::forward::{argmax, step, Backend, State};
use tiny_benchmark::pack::PackedModel;
use tiny_core::format::ModelWeights;
use tiny_core::model::encode_byte;
use tiny_core::{CTX, D, H, HID, L, VOCAB};

const MODEL_CAP: usize = 381_808;
const PROMPT_CAP: usize = 96;
const OUTPUT_CAP: usize = 128;

const PHASE_IDLE: u32 = 0;
const PHASE_PROMPT: u32 = 1;
const PHASE_EOS: u32 = 2;
const PHASE_DECODE: u32 = 3;
const PHASE_DONE: u32 = 4;
const PHASE_ERROR: u32 = 5;

// Error codes returned by exports and stored in stats[6].
const ERR_BAD_SIZE: u32 = 1;
const ERR_BAD_HEADER: u32 = 2;
const ERR_PARSE: u32 = 3;
const ERR_PACK: u32 = 4;
const ERR_NOT_LOADED: u32 = 5;
const ERR_BAD_PROMPT: u32 = 6;
const ERR_STEP: u32 = 7;
const ERR_BAD_BENCH: u32 = 10;

static mut MODEL_BUF: [u8; MODEL_CAP] = [0; MODEL_CAP];
static mut PROMPT_BUF: [u8; PROMPT_CAP] = [0; PROMPT_CAP];

struct Machine {
    weights: Option<ModelWeights<'static>>,
    packed: Option<PackedModel>,
    state: Option<State>,
    npu: VirtualNpu,
    prompt: [u8; PROMPT_CAP],
    prompt_len: usize,
    prompt_index: usize,
    pos: usize,
    phase: u32,
    output: [u8; OUTPUT_CAP],
    output_len: usize,
    generated: usize,
    last_token: usize,
    last_score: [f32; VOCAB],
    error: u32,
    stats: [f64; 8],
    bench_stats: [f64; 8],
    dim: u32,
    precision: PrecisionKind,
}

impl Machine {
    const fn new() -> Self {
        Self {
            weights: None,
            packed: None,
            state: None,
            npu: VirtualNpu::<16, Int8>::new(),
            prompt: [0; PROMPT_CAP],
            prompt_len: 0,
            prompt_index: 0,
            pos: 0,
            phase: PHASE_IDLE,
            output: [0; OUTPUT_CAP],
            output_len: 0,
            generated: 0,
            last_token: 1,
            last_score: [0.0; VOCAB],
            error: 0,
            stats: [0.0; 8],
            bench_stats: [0.0; 8],
            dim: 16,
            precision: PrecisionKind::Int8,
        }
    }
}

struct Global(UnsafeCell<Machine>);

// wasm32 is single-threaded and every export is called from the host's one JS
// thread. This mirrors the raw state-machine pattern used by tiny-wasm.
unsafe impl Sync for Global {}

static GLOBAL: Global = Global(UnsafeCell::new(Machine::new()));

fn machine() -> &'static mut Machine {
    unsafe { &mut *GLOBAL.0.get() }
}

fn refresh_stats(m: &mut Machine) {
    let c = m.npu.counters();
    m.stats = [
        c.load_cycles as f64,
        c.compute_cycles as f64,
        c.total_cycles as f64,
        c.useful_macs as f64,
        m.generated as f64,
        m.phase as f64,
        m.error as f64,
        m.output_len as f64,
    ];
}

fn fail(m: &mut Machine, code: u32) -> i32 {
    m.error = code;
    m.phase = PHASE_ERROR;
    refresh_stats(m);
    -(code as i32)
}

fn model_slice(len: usize) -> &'static [u8] {
    unsafe { core::slice::from_raw_parts(core::ptr::addr_of!(MODEL_BUF) as *const u8, len) }
}

fn prompt_slice(len: usize) -> &'static [u8] {
    unsafe { core::slice::from_raw_parts(core::ptr::addr_of!(PROMPT_BUF) as *const u8, len) }
}

fn step_once(m: &mut Machine, tok: usize) -> Result<[f32; VOCAB], String> {
    let pos = m.pos;
    let weights = m.weights.as_ref().ok_or_else(|| "model not loaded".to_string())?;
    let packed = m.packed.as_ref().ok_or_else(|| "model not packed".to_string())?;
    let state = m.state.as_mut().ok_or_else(|| "state missing".to_string())?;
    let mut backend = Backend::Accel {
        packed,
        npu: &mut m.npu,
    };
    let result = step(weights, &mut backend, state, tok, pos)?;
    Ok(result.score)
}

fn do_load(len: usize) -> i32 {
    let m = machine();
    m.error = 0;
    if len != MODEL_CAP {
        return fail(m, ERR_BAD_SIZE);
    }
    let src = model_slice(len);
    if &src[..4] != b"TNY2" {
        return fail(m, ERR_BAD_HEADER);
    }
    let d = u16::from_le_bytes([src[4], src[5]]) as usize;
    let l = u16::from_le_bytes([src[6], src[7]]) as usize;
    let h = u16::from_le_bytes([src[8], src[9]]) as usize;
    let hid = u16::from_le_bytes([src[10], src[11]]) as usize;
    if (d, l, h, hid) != (D, L, H, HID) {
        return fail(m, ERR_BAD_HEADER);
    }

    // Leak one immutable copy so ModelWeights can borrow it for 'static.
    // The host loads a model at most once per page in normal use.
    let owned: &'static [u8] = Box::leak(src.to_vec().into_boxed_slice());
    let weights = match ModelWeights::from_bytes(owned) {
        Ok(weights) => weights,
        Err(_) => return fail(m, ERR_PARSE),
    };
    let packed = match PackedModel::from_weights(&weights) {
        Ok(packed) => packed,
        Err(_) => return fail(m, ERR_PACK),
    };

    m.weights = Some(weights);
    m.packed = Some(packed);
    m.state = Some(State::new());
    m.npu = VirtualNpu::new();
    m.prompt_len = 0;
    m.prompt_index = 0;
    m.pos = 0;
    m.phase = PHASE_IDLE;
    m.output_len = 0;
    m.generated = 0;
    m.last_token = 1;
    m.last_score = [0.0; VOCAB];
    refresh_stats(m);
    0
}

fn do_begin(len: usize) -> i32 {
    let m = machine();
    if m.weights.is_none() || m.packed.is_none() {
        return fail(m, ERR_NOT_LOADED);
    }
    if len > PROMPT_CAP {
        return fail(m, ERR_BAD_PROMPT);
    }
    m.prompt[..len].copy_from_slice(prompt_slice(len));
    m.prompt_len = len;
    m.prompt_index = 0;
    m.pos = 0;
    m.output_len = 0;
    m.generated = 0;
    m.last_token = 1;
    m.last_score = [0.0; VOCAB];
    m.phase = if len == 0 { PHASE_EOS } else { PHASE_PROMPT };
    m.error = 0;
    m.state = Some(State::new());
    m.npu.reset_counters();
    m.npu.reset_datapath();
    refresh_stats(m);
    0
}

fn do_next() -> i32 {
    let m = machine();
    if m.error != 0 {
        return -(m.error as i32);
    }

    match m.phase {
        PHASE_PROMPT => {
            let i = m.prompt_index;
            let tok = encode_byte(m.prompt[i]);
            match step_once(m, tok) {
                Ok(_) => {
                    m.pos += 1;
                    m.prompt_index += 1;
                    if m.prompt_index >= m.prompt_len {
                        m.phase = PHASE_EOS;
                    }
                    refresh_stats(m);
                    1
                }
                Err(_) => fail(m, ERR_STEP),
            }
        }
        PHASE_EOS | PHASE_DECODE => {
            if m.pos >= CTX {
                m.phase = PHASE_DONE;
                refresh_stats(m);
                return 0;
            }
            if m.phase == PHASE_EOS {
                match step_once(m, 1) {
                    Ok(score) => {
                        m.pos += 1;
                        m.last_score = score;
                        m.phase = PHASE_DECODE;
                    }
                    Err(_) => return fail(m, ERR_STEP),
                }
            }
            if m.pos >= CTX {
                m.phase = PHASE_DONE;
                refresh_stats(m);
                return 0;
            }
            let best = argmax(&m.last_score);
            if best <= 1 || m.output_len >= OUTPUT_CAP {
                m.phase = PHASE_DONE;
                refresh_stats(m);
                return 0;
            }
            let ch = (best as u8) + 30;
            m.output[m.output_len] = ch;
            m.output_len += 1;
            m.generated += 1;
            m.last_token = best;
            match step_once(m, best) {
                Ok(score) => {
                    m.pos += 1;
                    m.last_score = score;
                }
                Err(_) => return fail(m, ERR_STEP),
            }
            refresh_stats(m);
            ch as i32
        }
        _ => 0,
    }
}

fn xorshift(state: &mut u64) -> i8 {
    let mut s = *state;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    *state = s;
    (s & 0xff) as u8 as i8
}

fn random_bytes(len: usize, seed: u64) -> Vec<i8> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(xorshift(&mut state));
    }
    out
}

fn set_bench_error(m: &mut Machine, code: u32) -> i32 {
    m.bench_stats = [0.0, 0.0, 0.0, 0.0, 0.0, code as f64, 0.0, 0.0];
    -(code as i32)
}

fn store_bench(m: &mut Machine, npu: &VirtualNpu, checksum: i64, mode: u32) {
    let c = npu.counters();
    m.bench_stats = [
        c.load_cycles as f64,
        c.compute_cycles as f64,
        c.total_cycles as f64,
        c.useful_macs as f64,
        checksum as f64,
        0.0,
        mode as f64,
        m.bench_stats[7],
    ];
}

fn do_bench_gemm(mode: u32, m: usize, n: usize, k: usize) -> i32 {
    let machine = machine();
    machine.bench_stats = [0.0; 8];
    if mode > 2 || m == 0 || n == 0 || k == 0 || m > 256 || n > 256 || k > 256 {
        return set_bench_error(machine, ERR_BAD_BENCH);
    }
    let seed = 0x9E37_79B9_7F4A_7C15u64
        ^ ((m as u64) << 32)
        ^ ((n as u64) << 16)
        ^ (k as u64);
    let a = random_bytes(m * k, seed);
    let b = random_bytes(k * n, seed ^ 0xA5A5_A5A5_A5A5_A5A5);
    let mut c = vec![0_i32; m * n];
    let mut npu = VirtualNpu::<16, Int8>::new();
    match mode {
        0 => gemm_i8(&mut npu, &a, &b, &mut c, m, n, k),
        1 => gemm_i8_streamed(&mut npu, &a, &b, &mut c, m, n, k),
        _ => gemm_i8_shadowed(&mut npu, &a, &b, &mut c, m, n, k),
    }
    let checksum = c.iter().map(|&v| v as i64).sum::<i64>();
    store_bench(machine, &npu, checksum, mode);
    0
}

fn do_bench_conv(mode: u32, h: usize, w: usize) -> i32 {
    let machine = machine();
    machine.bench_stats = [0.0; 8];
    if mode > 1 || h < 3 || w < 3 || h > 256 || w > 256 {
        return set_bench_error(machine, ERR_BAD_BENCH);
    }
    let seed = 0xC0FF_EE00_1234_5678u64 ^ ((h as u64) << 32) ^ (w as u64);
    let img = random_bytes(h * w, seed);
    let taps = random_bytes(9, seed ^ 0x1234_5678_9ABC_DEF0);
    let mut kernel = [0_i8; 9];
    kernel.copy_from_slice(&taps);
    let mut out = vec![0_i32; (h - 2) * (w - 2)];
    let mut npu = VirtualNpu::<16, Int8>::new();
    match mode {
        0 => conv3x3(&mut npu, &img, &kernel, &mut out, h, w),
        _ => conv3x3_streamed(&mut npu, &img, &kernel, &mut out, h, w),
    }
    let checksum = out.iter().map(|&v| v as i64).sum::<i64>();
    store_bench(machine, &npu, checksum, mode);
    0
}

// ---------------------------------------------------------------------------
// Exported ABI
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn lodolite_model_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(MODEL_BUF) as *mut u8
}

#[no_mangle]
pub extern "C" fn lodolite_model_cap() -> u32 {
    MODEL_CAP as u32
}

#[no_mangle]
pub extern "C" fn lodolite_input_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(PROMPT_BUF) as *mut u8
}

#[no_mangle]
pub extern "C" fn lodolite_input_cap() -> u32 {
    PROMPT_CAP as u32
}

#[no_mangle]
pub extern "C" fn lodolite_load(len: u32) -> i32 {
    do_load(len as usize)
}

#[no_mangle]
pub extern "C" fn lodolite_begin(len: u32) -> i32 {
    do_begin(len as usize)
}

#[no_mangle]
pub extern "C" fn lodolite_next() -> i32 {
    do_next()
}

#[no_mangle]
pub extern "C" fn lodolite_output_ptr() -> *const u8 {
    machine().output.as_ptr()
}

#[no_mangle]
pub extern "C" fn lodolite_output_len() -> u32 {
    machine().output_len as u32
}

/// Stats layout: load, compute, total cycles, useful MACs, generated tokens,
/// phase, error code, output length.
#[no_mangle]
pub extern "C" fn lodolite_stats_ptr() -> *const f64 {
    machine().stats.as_ptr()
}

/// Bench stats layout: load, compute, total cycles, useful MACs, checksum,
/// error code, mode, reserved.
#[no_mangle]
pub extern "C" fn lodolite_bench_stats_ptr() -> *const f64 {
    machine().bench_stats.as_ptr()
}

#[no_mangle]
pub extern "C" fn lodolite_bench_gemm(mode: u32, m: u32, n: u32, k: u32) -> i32 {
    do_bench_gemm(mode, m as usize, n as usize, k as usize)
}

#[no_mangle]
pub extern "C" fn lodolite_bench_conv(mode: u32, h: u32, w: u32) -> i32 {
    do_bench_conv(mode, h as usize, w as usize)
}

#[no_mangle]
pub extern "C" fn lodolite_last_error() -> u32 {
    machine().error
}

#[no_mangle]
pub extern "C" fn lodolite_reset() -> i32 {
    *machine() = Machine::new();
    0
}

// ---------------------------------------------------------------------------
// Native tests. Run with TINY_BIN set, e.g.
//   TINY_BIN=/path/to/TINY.BIN cargo test --release -- --test-threads=1
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn lodolite_set_dim(dim: u32) -> u32 {
    if matches!(dim, 4 | 8 | 16 | 32 | 64) {
        machine().dim = dim;
        0
    } else {
        1
    }
}

#[no_mangle]
pub extern "C" fn lodolite_get_dim() -> u32 {
    machine().dim
}

#[no_mangle]
pub extern "C" fn lodolite_set_precision(prec: u32) -> u32 {
    let kind = match prec {
        0 => PrecisionKind::Int2,
        1 => PrecisionKind::Ternary,
        2 => PrecisionKind::Int4,
        3 => PrecisionKind::Int8,
        4 => PrecisionKind::Int16,
        _ => return 1,
    };
    machine().precision = kind;
    0
}

#[no_mangle]
pub extern "C" fn lodolite_get_precision() -> u32 {
    match machine().precision {
        PrecisionKind::Int2 => 0,
        PrecisionKind::Ternary => 1,
        PrecisionKind::Int4 => 2,
        PrecisionKind::Int8 => 3,
        PrecisionKind::Int16 => 4,
    }
}

/// Packed weight bytes loaded by the most recent
/// [`lodolite_run_scaled_gemm`] call (zero before the first call).
#[no_mangle]
pub extern "C" fn lodolite_weight_bytes_loaded() -> f64 {
    machine().bench_stats[4]
}

fn run_scaled_tile<const DIM: usize, P: Precision>(m: usize, k: usize, n: usize) -> [f64; 8] {
    let mut npu = VirtualNpu::<DIM, P>::new();
    let w = [[P::clamp(1); DIM]; DIM];
    npu.load_weight_tile(&w);
    npu.reset_datapath();
    for _ in 0..VirtualNpu::<DIM, P>::COMPUTE_CYCLES {
        npu.step(
            lodolite::ControlSignal::Compute,
            lodolite::BoundaryIn::default(),
        );
    }
    npu.record_useful((m * k * n) as u64);
    let c = npu.counters();
    [
        c.load_cycles as f64,
        c.compute_cycles as f64,
        c.total_cycles as f64,
        c.useful_macs as f64,
        c.weight_bytes_loaded as f64,
        VirtualNpu::<DIM, P>::MACS_PER_CYCLE as f64,
        npu.utilization_ppm() as f64 / 10_000.0,
        npu.compute_utilization_ppm() as f64 / 10_000.0,
    ]
}

fn dispatch_dim<P: Precision>(dim: u32, m: usize, k: usize, n: usize) -> [f64; 8] {
    match dim {
        4 => run_scaled_tile::<4, P>(m, k, n),
        8 => run_scaled_tile::<8, P>(m, k, n),
        16 => run_scaled_tile::<16, P>(m, k, n),
        32 => run_scaled_tile::<32, P>(m, k, n),
        64 => run_scaled_tile::<64, P>(m, k, n),
        _ => [0.0; 8],
    }
}

#[no_mangle]
pub extern "C" fn lodolite_run_scaled_gemm(m: u32, k: u32, n: u32) -> u32 {
    let st = machine();
    let (m, k, n) = (m as usize, k as usize, n as usize);
    st.bench_stats = match st.precision {
        PrecisionKind::Int2 => dispatch_dim::<Int2>(st.dim, m, k, n),
        PrecisionKind::Ternary => dispatch_dim::<Ternary>(st.dim, m, k, n),
        PrecisionKind::Int4 => dispatch_dim::<Int4>(st.dim, m, k, n),
        PrecisionKind::Int8 => dispatch_dim::<Int8>(st.dim, m, k, n),
        PrecisionKind::Int16 => dispatch_dim::<Int16>(st.dim, m, k, n),
    };
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    fn lock() -> MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn copy_model(bytes: &[u8]) {
        let ptr = lodolite_model_ptr();
        assert!(bytes.len() <= MODEL_CAP);
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        }
    }

    fn france() -> Option<(String, [f64; 8])> {
        let path = match std::env::var("TINY_BIN") {
            Ok(path) => path,
            Err(_) => {
                eprintln!("skipping model-dependent test: set TINY_BIN");
                return None;
            }
        };
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        copy_model(&bytes);
        assert_eq!(lodolite_load(bytes.len() as u32), 0, "load failed");
        let prompt = b"What is the capital of France?";
        let input = lodolite_input_ptr();
        unsafe {
            core::ptr::copy_nonoverlapping(prompt.as_ptr(), input, prompt.len());
        }
        assert_eq!(lodolite_begin(prompt.len() as u32), 0, "begin failed");
        let mut out = String::new();
        loop {
            let rc = lodolite_next();
            if rc == 0 {
                break;
            }
            if rc == 1 {
                continue;
            }
            assert!(rc > 1, "unexpected error code {rc}");
            out.push((rc as u8) as char);
        }
        let stats = unsafe { core::slice::from_raw_parts(lodolite_stats_ptr(), 8) };
        Some((out, stats.try_into().unwrap()))
    }

    #[test]
    fn france_matches_m1_totals() {
        let _guard = lock();
        let Some((out, stats)) = france() else {
            return;
        };
        assert_eq!(out, "The capital of France is Paris.");
        assert_eq!(stats[0] as u64, 109_182, "load cycles");
        assert_eq!(stats[1] as u64, 2_749_824, "compute cycles");
        assert_eq!(stats[2] as u64, 2_859_006, "total cycles");
        assert_eq!(stats[3] as u64, 21_909_312, "useful MACs");
        let u_compute = stats[3] / (stats[1] * 256.0);
        let u_total = stats[3] / (stats[2] * 256.0);
        assert!((u_compute * 100.0 - 3.11).abs() < 0.01, "U-compute {u_compute}");
        assert!((u_total * 100.0 - 2.99).abs() < 0.01, "U-total {u_total}");
    }

    #[test]
    fn rejects_bad_model() {
        let _guard = lock();
        let mut small = vec![0_u8; MODEL_CAP - 1];
        copy_model(&small);
        assert_eq!(lodolite_load(small.len() as u32), -1);
        small.push(0);
        copy_model(&small);
        assert_eq!(lodolite_load(MODEL_CAP as u32), -2);
        small[..4].copy_from_slice(b"TNY2");
        copy_model(&small);
        assert_eq!(lodolite_load(MODEL_CAP as u32), -2);
    }

    fn bench(mode: u32, m: usize, n: usize, k: usize) -> [f64; 8] {
        assert_eq!(do_bench_gemm(mode, m, n, k), 0);
        let stats = unsafe { core::slice::from_raw_parts(lodolite_bench_stats_ptr(), 8) };
        stats.try_into().unwrap()
    }

    #[test]
    fn gemm_tuples() {
        let _guard = lock();
        for &(size, load, compute, total, useful) in &[
            (16_usize, 16, 47, 63, 4_096),
            (32, 19, 252, 271, 32_768),
            (128, 79, 10_176, 10_255, 2_097_152),
        ] {
            let s = bench(2, size, size, size);
            assert_eq!(
                (s[0] as u64, s[1] as u64, s[2] as u64, s[3] as u64),
                (load, compute, total, useful),
                "shadowed {size}^3"
            );
        }
        let s = bench(0, 32, 32, 32);
        assert_eq!((s[0] as u64, s[1] as u64, s[2] as u64, s[3] as u64), (64, 376, 440, 32_768));
        let s = bench(1, 32, 32, 32);
        assert_eq!((s[0] as u64, s[1] as u64, s[2] as u64, s[3] as u64), (64, 252, 316, 32_768));
    }

    #[test]
    fn conv_tuples() {
        let _guard = lock();
        assert_eq!(do_bench_conv(0, 64, 64), 0);
        let s = unsafe { core::slice::from_raw_parts(lodolite_bench_stats_ptr(), 8) };
        assert_eq!(
            (s[0] as u64, s[1] as u64, s[2] as u64, s[3] as u64),
            (16, 11_327, 11_343, 34_596),
            "tiled conv"
        );
        assert_eq!(do_bench_conv(1, 64, 64), 0);
        let s = unsafe { core::slice::from_raw_parts(lodolite_bench_stats_ptr(), 8) };
        assert_eq!(
            (s[0] as u64, s[1] as u64, s[2] as u64, s[3] as u64),
            (16, 3_875, 3_891, 34_596),
            "streamed conv"
        );
    }
}
