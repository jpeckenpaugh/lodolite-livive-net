//! Batched full-model orchestration.
//!
//! The M1 single-token path in [`crate::forward`] is deliberately preserved.
//! This module adds batched linear primitives beside it:
//!
//! - prefill one sequence with `M = prompt_len` for every linear layer;
//! - lockstep decode across independent sequences with `M = live count`;
//! - host attention / RMSNorm / softmax / ReLU / residual / embedding / argmax;
//! - one `gemm_i8_shadowed` call per linear table per step;
//! - per-call Q9 cycle-tuple assertions.

use std::time::{Duration, Instant};

use tiny_core::format::ModelWeights;
use tiny_core::math::{matvec, quantize_row, rmsnorm, safe_exp};
use tiny_core::model::{encode_byte, KvCache};
use tiny_core::{CTX, D, H, HD, HID, L, VOCAB};

use lodolite::{gemm_i8_shadowed, VirtualNpu};

use crate::forward::{argmax, as_d, cpu_table, packed_table, TableKind};
use crate::pack::PackedModel;
use crate::profile::{Phase as ProfilePhase, Profile};
use crate::scenarios::Scenario;

/// Which part of the run a linear call belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RunPhase {
    Prefill,
    Decode,
}

impl RunPhase {
    pub fn label(self) -> &'static str {
        match self {
            RunPhase::Prefill => "prefill",
            RunPhase::Decode => "decode",
        }
    }
}

/// One asserted linear-layer cycle observation.
#[derive(Clone, Debug)]
pub struct CycleRecord {
    pub phase: RunPhase,
    pub layer: Option<usize>,
    pub table: &'static str,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub load: u64,
    pub compute: u64,
    pub total: u64,
    pub useful: u64,
}

/// Aggregated accelerator counters for one correctness run.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub records: Vec<CycleRecord>,
    pub tuples_checked: u64,
}

/// Linear-layer engine.
pub enum Engine<'a> {
    /// Host reference: `tiny_core::math::matvec` row by row.
    Cpu,
    /// Virtual NPU: per-row activation quantization + one shadowed GEMM.
    Accel {
        packed: &'a PackedModel,
        npu: &'a mut VirtualNpu,
    },
}

impl Engine<'_> {
    pub fn is_accel(&self) -> bool {
        matches!(self, Engine::Accel { .. })
    }

    #[allow(clippy::too_many_arguments)]
    fn linear(
        &mut self,
        weights: &ModelWeights<'_>,
        layer: usize,
        kind: TableKind,
        x: &[f32],
        m: usize,
        phase: RunPhase,
        records: &mut Vec<CycleRecord>,
        prof: &mut Profile,
    ) -> Result<Vec<f32>, String> {
        match self {
            Engine::Cpu => {
                let table = cpu_table(weights, layer, kind);
                if x.len() != m * table.cols {
                    return Err(format!(
                        "{kind:?}: expected {} activations for M={m}, got {}",
                        m * table.cols,
                        x.len()
                    ));
                }
                let mut y = vec![0.0_f32; m * table.rows];
                let timer = prof.start();
                for row in 0..m {
                    matvec(
                        table,
                        &x[row * table.cols..(row + 1) * table.cols],
                        &mut y[row * table.rows..(row + 1) * table.rows],
                    );
                }
                prof.stop(ProfilePhase::Linear, timer);
                Ok(y)
            }
            Engine::Accel { packed, npu } => {
                let table = packed_table(packed, layer, kind);
                if x.len() != m * table.k {
                    return Err(format!(
                        "{kind:?}: expected {} activations for M={m}, got {}",
                        m * table.k,
                        x.len()
                    ));
                }
                let mut a = vec![0_i8; m * table.k];
                let mut sa = vec![0.0_f32; m];
                let timer = prof.start();
                for row in 0..m {
                    let (q, s) = crate::quant::quantize_row(&x[row * table.k..(row + 1) * table.k]);
                    a[row * table.k..(row + 1) * table.k].copy_from_slice(&q);
                    sa[row] = s;
                }
                prof.stop(ProfilePhase::Linear, timer);

                let mut c = vec![0_i32; m * table.n];
                let before = npu.counters();
                gemm_i8_shadowed(npu, &a, &table.b, &mut c, m, table.n, table.k);
                let after = npu.counters();
                let got = (
                    after.load_cycles - before.load_cycles,
                    after.compute_cycles - before.compute_cycles,
                    after.total_cycles - before.total_cycles,
                    after.useful_macs - before.useful_macs,
                );
                let want = crate::parity::expected_cycles(m, table.n, table.k);
                if got != want {
                    return Err(format!(
                        "cycle tuple mismatch for {} M={m} N={} K={}: got {:?}, expected {:?}",
                        kind.name(),
                        table.n,
                        table.k,
                        got,
                        want
                    ));
                }
                records.push(CycleRecord {
                    phase,
                    layer: if kind == TableKind::Logits {
                        None
                    } else {
                        Some(layer)
                    },
                    table: kind.name(),
                    m,
                    n: table.n,
                    k: table.k,
                    load: got.0,
                    compute: got.1,
                    total: got.2,
                    useful: got.3,
                });

                let timer = prof.start();
                let mut y = vec![0.0_f32; m * table.n];
                for row in 0..m {
                    let s = sa[row];
                    for n in 0..table.n {
                        y[row * table.n + n] = c[row * table.n + n] as f32 * s * table.sw[n];
                    }
                }
                prof.stop(ProfilePhase::Linear, timer);
                Ok(y)
            }
        }
    }
}

/// Mutable per-sequence inference state.
pub struct SeqState {
    pub slot: usize,
    pub kv: KvCache,
    /// Position of `last_token`, i.e. the next position to consume.
    pub pos: usize,
    pub last_token: usize,
    pub prompt_len: usize,
    pub finished: bool,
}

impl SeqState {
    fn new(slot: usize, prompt_len: usize) -> Self {
        Self {
            slot,
            kv: KvCache::new(),
            pos: 0,
            last_token: 1,
            prompt_len,
            finished: false,
        }
    }
}

/// Encode a question exactly like `TinyModel::think_greedy`.
pub fn prompt_tokens(question: &str) -> Vec<usize> {
    question.bytes().map(encode_byte).collect()
}

fn as_d_mut(x: &mut [f32]) -> Result<&mut [f32; D], String> {
    let len = x.len();
    x.try_into()
        .map_err(|_| format!("expected {D} activations, got {len}"))
}

#[allow(clippy::too_many_arguments)]
fn attention_row(
    q: &[f32],
    out: &mut [f32],
    kv: &KvCache,
    layer: usize,
    p: usize,
    prof: &mut Profile,
) -> Result<(), String> {
    let att_div = libm::sqrtf(HD as f32);
    let mut bs = vec![0.0_f32; p + 1];

    for h in 0..H {
        let h_off = h * HD;
        let timer = prof.start();
        let mut big = -1e30_f32;
        for (j, slot) in bs.iter_mut().enumerate().take(p + 1) {
            let kp = &kv.k[layer][j][h_off..h_off + HD];
            let mut s = 0.0_f32;
            for i in 0..HD {
                s += q[h_off + i] * (kp[i] as f32);
            }
            s = s * kv.ks[layer][j] / att_div;
            *slot = s;
            if s > big {
                big = s;
            }
        }
        prof.stop(ProfilePhase::Attention, timer);

        let timer = prof.start();
        let mut sum = 0.0_f32;
        for slot in bs.iter_mut().take(p + 1) {
            let e = safe_exp(*slot - big);
            *slot = e;
            sum += e;
        }
        prof.stop(ProfilePhase::NormSoftmax, timer);

        let timer = prof.start();
        for i in 0..HD {
            out[h_off + i] = 0.0;
        }
        for (j, &w) in bs.iter().enumerate().take(p + 1) {
            if w == 0.0 {
                continue;
            }
            let vp = &kv.v[layer][j][h_off..h_off + HD];
            let s = w * kv.vs[layer][j] / sum;
            for i in 0..HD {
                out[h_off + i] += s * (vp[i] as f32);
            }
        }
        prof.stop(ProfilePhase::Attention, timer);
    }
    Ok(())
}

/// Batched prefill for one sequence, `M = prompt_len`.
#[allow(clippy::too_many_arguments)]
pub fn prefill(
    engine: &mut Engine<'_>,
    weights: &ModelWeights<'_>,
    state: &mut SeqState,
    tokens: &[usize],
    records: &mut Vec<CycleRecord>,
    prof: &mut Profile,
) -> Result<(), String> {
    let m = tokens.len();
    if m == 0 {
        return Err("empty prompt".to_string());
    }
    if m > CTX {
        return Err(format!("prompt of {m} tokens exceeds CTX={CTX}"));
    }
    if state.pos != 0 {
        return Err("prefill requires a fresh sequence".to_string());
    }

    let mut bx = vec![0.0_f32; m * D];
    let timer = prof.start();
    for (p, &tok) in tokens.iter().enumerate() {
        if tok >= VOCAB {
            return Err(format!("token {tok} out of bounds"));
        }
        let emb_row = weights.emb.row_bytes(tok);
        let emb_scale = weights.emb.row_scale(tok);
        let pos_row = weights.pos.row_bytes(p);
        let pos_scale = weights.pos.row_scale(p);
        for i in 0..D {
            bx[p * D + i] =
                (emb_row[i] as i8 as f32) * emb_scale + (pos_row[i] as i8 as f32) * pos_scale;
        }
    }
    prof.stop(ProfilePhase::Other, timer);

    let mut bh = vec![0.0_f32; m * D];
    for l in 0..L {
        let layer = &weights.layers[l];
        let timer = prof.start();
        for row in 0..m {
            rmsnorm(
                as_d(&bx[row * D..(row + 1) * D])?,
                &layer.g1,
                as_d_mut(&mut bh[row * D..(row + 1) * D])?,
            );
        }
        prof.stop(ProfilePhase::NormSoftmax, timer);

        let q = engine.linear(
            weights,
            l,
            TableKind::Q,
            &bh,
            m,
            RunPhase::Prefill,
            records,
            prof,
        )?;
        let k = engine.linear(
            weights,
            l,
            TableKind::K,
            &bh,
            m,
            RunPhase::Prefill,
            records,
            prof,
        )?;
        let v = engine.linear(
            weights,
            l,
            TableKind::V,
            &bh,
            m,
            RunPhase::Prefill,
            records,
            prof,
        )?;

        let mut ba = vec![0.0_f32; m * D];
        for row in 0..m {
            let timer = prof.start();
            let k_row = as_d(&k[row * D..(row + 1) * D])?;
            state.kv.ks[l][row] = quantize_row(k_row, &mut state.kv.k[l][row]);
            let v_row = as_d(&v[row * D..(row + 1) * D])?;
            state.kv.vs[l][row] = quantize_row(v_row, &mut state.kv.v[l][row]);
            prof.stop(ProfilePhase::Attention, timer);
            attention_row(
                &q[row * D..(row + 1) * D],
                &mut ba[row * D..(row + 1) * D],
                &state.kv,
                l,
                row,
                prof,
            )?;
        }

        let o = engine.linear(
            weights,
            l,
            TableKind::O,
            &ba,
            m,
            RunPhase::Prefill,
            records,
            prof,
        )?;
        let timer = prof.start();
        for i in 0..m * D {
            bx[i] += o[i];
        }
        prof.stop(ProfilePhase::Other, timer);

        let timer = prof.start();
        for row in 0..m {
            rmsnorm(
                as_d(&bx[row * D..(row + 1) * D])?,
                &layer.g2,
                as_d_mut(&mut bh[row * D..(row + 1) * D])?,
            );
        }
        prof.stop(ProfilePhase::NormSoftmax, timer);

        let f1 = engine.linear(
            weights,
            l,
            TableKind::F1,
            &bh,
            m,
            RunPhase::Prefill,
            records,
            prof,
        )?;
        let mut bm = vec![0.0_f32; m * HID];
        let timer = prof.start();
        for i in 0..m * HID {
            if f1[i] < 0.0 {
                bm[i] = 0.0;
            } else {
                bm[i] = f1[i];
            }
        }
        prof.stop(ProfilePhase::NormSoftmax, timer);

        let f2 = engine.linear(
            weights,
            l,
            TableKind::F2,
            &bm,
            m,
            RunPhase::Prefill,
            records,
            prof,
        )?;
        let timer = prof.start();
        for i in 0..m * D {
            bx[i] += f2[i];
        }
        prof.stop(ProfilePhase::Other, timer);
    }

    // The final RMSNorm + logits projection are intentionally not computed
    // here. The first decode step consumes EOS and produces the first score;
    // prefill only needs to leave the KV cache and position ready for it.
    state.pos = m;
    state.last_token = 1; // EOS is the first decode token.
    state.prompt_len = m;
    Ok(())
}

/// One lockstep decode step across the live sequences.
#[allow(clippy::too_many_arguments)]
pub fn decode_step(
    engine: &mut Engine<'_>,
    weights: &ModelWeights<'_>,
    seqs: &mut [SeqState],
    records: &mut Vec<CycleRecord>,
    prof: &mut Profile,
) -> Result<Vec<[f32; VOCAB]>, String> {
    let m = seqs.len();
    if m == 0 {
        return Ok(Vec::new());
    }

    let mut bx = vec![0.0_f32; m * D];
    let timer = prof.start();
    for (row, state) in seqs.iter().enumerate() {
        if state.pos >= CTX {
            return Err(format!(
                "slot {}: position {} out of bounds",
                state.slot, state.pos
            ));
        }
        let tok = state.last_token;
        if tok >= VOCAB {
            return Err(format!("token {tok} out of bounds"));
        }
        let p = state.pos;
        let emb_row = weights.emb.row_bytes(tok);
        let emb_scale = weights.emb.row_scale(tok);
        let pos_row = weights.pos.row_bytes(p);
        let pos_scale = weights.pos.row_scale(p);
        for i in 0..D {
            bx[row * D + i] =
                (emb_row[i] as i8 as f32) * emb_scale + (pos_row[i] as i8 as f32) * pos_scale;
        }
    }
    prof.stop(ProfilePhase::Other, timer);

    let mut bh = vec![0.0_f32; m * D];
    for l in 0..L {
        let layer = &weights.layers[l];
        let timer = prof.start();
        for row in 0..m {
            rmsnorm(
                as_d(&bx[row * D..(row + 1) * D])?,
                &layer.g1,
                as_d_mut(&mut bh[row * D..(row + 1) * D])?,
            );
        }
        prof.stop(ProfilePhase::NormSoftmax, timer);

        let q = engine.linear(
            weights,
            l,
            TableKind::Q,
            &bh,
            m,
            RunPhase::Decode,
            records,
            prof,
        )?;
        let k = engine.linear(
            weights,
            l,
            TableKind::K,
            &bh,
            m,
            RunPhase::Decode,
            records,
            prof,
        )?;
        let v = engine.linear(
            weights,
            l,
            TableKind::V,
            &bh,
            m,
            RunPhase::Decode,
            records,
            prof,
        )?;

        let mut ba = vec![0.0_f32; m * D];
        for row in 0..m {
            let p = seqs[row].pos;
            let timer = prof.start();
            {
                let state = &mut seqs[row];
                let k_row = as_d(&k[row * D..(row + 1) * D])?;
                state.kv.ks[l][p] = quantize_row(k_row, &mut state.kv.k[l][p]);
                let v_row = as_d(&v[row * D..(row + 1) * D])?;
                state.kv.vs[l][p] = quantize_row(v_row, &mut state.kv.v[l][p]);
            }
            prof.stop(ProfilePhase::Attention, timer);
            attention_row(
                &q[row * D..(row + 1) * D],
                &mut ba[row * D..(row + 1) * D],
                &seqs[row].kv,
                l,
                p,
                prof,
            )?;
        }

        let o = engine.linear(
            weights,
            l,
            TableKind::O,
            &ba,
            m,
            RunPhase::Decode,
            records,
            prof,
        )?;
        let timer = prof.start();
        for i in 0..m * D {
            bx[i] += o[i];
        }
        prof.stop(ProfilePhase::Other, timer);

        let timer = prof.start();
        for row in 0..m {
            rmsnorm(
                as_d(&bx[row * D..(row + 1) * D])?,
                &layer.g2,
                as_d_mut(&mut bh[row * D..(row + 1) * D])?,
            );
        }
        prof.stop(ProfilePhase::NormSoftmax, timer);

        let f1 = engine.linear(
            weights,
            l,
            TableKind::F1,
            &bh,
            m,
            RunPhase::Decode,
            records,
            prof,
        )?;
        let mut bm = vec![0.0_f32; m * HID];
        let timer = prof.start();
        for i in 0..m * HID {
            if f1[i] < 0.0 {
                bm[i] = 0.0;
            } else {
                bm[i] = f1[i];
            }
        }
        prof.stop(ProfilePhase::NormSoftmax, timer);

        let f2 = engine.linear(
            weights,
            l,
            TableKind::F2,
            &bm,
            m,
            RunPhase::Decode,
            records,
            prof,
        )?;
        let timer = prof.start();
        for i in 0..m * D {
            bx[i] += f2[i];
        }
        prof.stop(ProfilePhase::Other, timer);
    }

    let timer = prof.start();
    for row in 0..m {
        rmsnorm(
            as_d(&bx[row * D..(row + 1) * D])?,
            &weights.gf,
            as_d_mut(&mut bh[row * D..(row + 1) * D])?,
        );
    }
    prof.stop(ProfilePhase::NormSoftmax, timer);
    let logits = engine.linear(
        weights,
        0,
        TableKind::Logits,
        &bh,
        m,
        RunPhase::Decode,
        records,
        prof,
    )?;

    let mut scores = vec![[0.0_f32; VOCAB]; m];
    for row in 0..m {
        scores[row].copy_from_slice(&logits[row * VOCAB..(row + 1) * VOCAB]);
    }
    Ok(scores)
}

/// Wall-clock timings for one host-measured run.
#[derive(Clone, Copy, Debug, Default)]
pub struct RunTiming {
    pub total_s: f64,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub ttft_s: f64,
    pub generated: usize,
    pub truncated: bool,
}

/// Result of a single-engine run.
pub struct RunResult {
    pub outputs: Vec<Vec<u8>>,
    pub m_history: Vec<usize>,
    pub timing: RunTiming,
}

pub struct PairResult {
    pub cpu_outputs: Vec<Vec<u8>>,
    pub acc_outputs: Vec<Vec<u8>>,
    pub divergence: Option<Divergence>,
    pub metrics: Metrics,
    pub m_history: Vec<usize>,
    pub max_abs: f32,
    pub max_rel: f32,
    pub rel_l2: f32,
    pub truncated: bool,
}

#[derive(Clone, Debug)]
pub struct Divergence {
    pub slot: usize,
    pub scenario_id: String,
    pub generated_index: usize,
    pub input_position: usize,
    pub expected_token: usize,
    pub actual_token: usize,
    pub max_abs: f32,
    pub max_rel: f32,
    pub rel_l2: f32,
    pub m: usize,
}

fn new_states(slots: &[usize], prompts: &[Vec<usize>]) -> Vec<SeqState> {
    slots
        .iter()
        .enumerate()
        .map(|(index, &scenario_index)| SeqState::new(index, prompts[scenario_index].len()))
        .collect()
}

/// Run prefill then lockstep decode on a single engine.
pub fn run_engine(
    engine: &mut Engine<'_>,
    weights: &ModelWeights<'_>,
    slots: &[usize],
    scenarios: &[Scenario],
    records: &mut Vec<CycleRecord>,
    prof: &mut Profile,
    time_budget: Option<Duration>,
) -> Result<RunResult, String> {
    let started = Instant::now();
    let prompts: Vec<Vec<usize>> = scenarios
        .iter()
        .map(|s| prompt_tokens(&s.question))
        .collect();
    let mut states = new_states(slots, &prompts);
    let mut outputs = vec![Vec::new(); slots.len()];
    let mut m_history = Vec::new();
    let mut truncated = false;

    for state in &mut states {
        let scenario_index = slots[state.slot];
        prefill(
            engine,
            weights,
            state,
            &prompts[scenario_index],
            records,
            prof,
        )?;
    }
    let prefill_s = started.elapsed().as_secs_f64();

    let mut ttft_s = prefill_s;
    let mut first_step = true;
    loop {
        if states.is_empty() {
            break;
        }
        if let Some(budget) = time_budget {
            if started.elapsed() > budget {
                truncated = true;
                break;
            }
        }
        m_history.push(states.len());
        let scores = decode_step(engine, weights, &mut states, records, prof)?;
        if first_step {
            ttft_s = started.elapsed().as_secs_f64();
            first_step = false;
        }
        for (row, state) in states.iter_mut().enumerate() {
            state.pos += 1;
            let best = argmax(&scores[row]);
            if best <= 1 {
                state.finished = true;
            } else {
                outputs[state.slot].push((best as u8) + 30);
                state.last_token = best;
            }
            if state.pos >= CTX {
                state.finished = true;
            }
        }
        states.retain(|state| !state.finished);
    }

    let total_s = started.elapsed().as_secs_f64();
    let generated = outputs.iter().map(Vec::len).sum();
    Ok(RunResult {
        outputs,
        m_history,
        timing: RunTiming {
            total_s,
            prefill_s,
            decode_s: (total_s - prefill_s).max(0.0),
            ttft_s,
            generated,
            truncated,
        },
    })
}

/// Run CPU and accelerator in lockstep and compare every emitted token.
#[allow(clippy::too_many_arguments)]
pub fn run_pair(
    weights: &ModelWeights<'_>,
    packed: &PackedModel,
    npu: &mut VirtualNpu,
    slots: &[usize],
    scenarios: &[Scenario],
    time_budget: Option<Duration>,
) -> Result<PairResult, String> {
    let started = Instant::now();
    let prompts: Vec<Vec<usize>> = scenarios
        .iter()
        .map(|s| prompt_tokens(&s.question))
        .collect();
    let mut cpu_states = new_states(slots, &prompts);
    let mut acc_states = new_states(slots, &prompts);
    let mut cpu_outputs = vec![Vec::new(); slots.len()];
    let mut acc_outputs = vec![Vec::new(); slots.len()];
    let mut metrics = Metrics::default();
    let mut prof = Profile::disabled();
    let mut cpu_engine = Engine::Cpu;
    let mut acc_engine = Engine::Accel { packed, npu };
    let mut m_history = Vec::new();
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut rel_l2 = 0.0_f32;
    let mut truncated = false;
    let mut divergence = None;
    let mut records = Vec::new();

    for index in 0..cpu_states.len() {
        let scenario_index = slots[cpu_states[index].slot];
        prefill(
            &mut cpu_engine,
            weights,
            &mut cpu_states[index],
            &prompts[scenario_index],
            &mut records,
            &mut prof,
        )?;
        prefill(
            &mut acc_engine,
            weights,
            &mut acc_states[index],
            &prompts[scenario_index],
            &mut records,
            &mut prof,
        )?;
    }

    'outer: loop {
        if cpu_states.is_empty() {
            break;
        }
        if let Some(budget) = time_budget {
            if started.elapsed() > budget {
                truncated = true;
                break;
            }
        }
        if cpu_states.len() != acc_states.len() {
            return Err(format!(
                "live-set mismatch: CPU {} vs accelerator {}",
                cpu_states.len(),
                acc_states.len()
            ));
        }
        let m = cpu_states.len();
        m_history.push(m);
        let cpu_scores = decode_step(
            &mut cpu_engine,
            weights,
            &mut cpu_states,
            &mut records,
            &mut prof,
        )?;
        let acc_scores = decode_step(
            &mut acc_engine,
            weights,
            &mut acc_states,
            &mut records,
            &mut prof,
        )?;

        for row in 0..m {
            let (abs, rel, l2) = score_error(&cpu_scores[row], &acc_scores[row]);
            if abs > max_abs {
                max_abs = abs;
            }
            if rel > max_rel {
                max_rel = rel;
            }
            if l2 > rel_l2 {
                rel_l2 = l2;
            }
            let expected = argmax(&cpu_scores[row]);
            let actual = argmax(&acc_scores[row]);
            if expected != actual {
                let slot = cpu_states[row].slot;
                let scenario_index = slots[slot];
                divergence = Some(Divergence {
                    slot,
                    scenario_id: scenarios[scenario_index].id.clone(),
                    generated_index: cpu_outputs[slot].len(),
                    input_position: cpu_states[row].pos,
                    expected_token: expected,
                    actual_token: actual,
                    max_abs: abs,
                    max_rel: rel,
                    rel_l2: l2,
                    m,
                });
                break 'outer;
            }
        }

        for row in 0..m {
            cpu_states[row].pos += 1;
            acc_states[row].pos += 1;
            let cpu_best = argmax(&cpu_scores[row]);
            cpu_states[row].finished = cpu_best <= 1 || cpu_states[row].pos >= CTX;
            acc_states[row].finished = cpu_states[row].finished;
            if cpu_best > 1 {
                cpu_outputs[cpu_states[row].slot].push((cpu_best as u8) + 30);
                acc_outputs[acc_states[row].slot].push((cpu_best as u8) + 30);
                cpu_states[row].last_token = cpu_best;
                acc_states[row].last_token = cpu_best;
            }
        }
        cpu_states.retain(|state| !state.finished);
        acc_states.retain(|state| !state.finished);
    }

    metrics.records = records;
    metrics.tuples_checked = metrics.records.len() as u64;
    Ok(PairResult {
        cpu_outputs,
        acc_outputs,
        divergence,
        metrics,
        m_history,
        max_abs,
        max_rel,
        rel_l2,
        truncated,
    })
}

fn score_error(a: &[f32; VOCAB], b: &[f32; VOCAB]) -> (f32, f32, f32) {
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut sum_sq_diff = 0.0_f64;
    let mut sum_sq_ref = 0.0_f64;
    for i in 0..VOCAB {
        let diff = a[i] - b[i];
        let d = diff.abs();
        if d > max_abs {
            max_abs = d;
        }
        let denom = a[i].abs().max(1e-6);
        let rel = d / denom;
        if rel > max_rel {
            max_rel = rel;
        }
        sum_sq_diff += (diff as f64) * (diff as f64);
        sum_sq_ref += (a[i] as f64) * (a[i] as f64);
    }
    let safe_denom = sum_sq_ref.max(1e-12);
    let rel_l2 = (sum_sq_diff / safe_denom).sqrt() as f32;
    (max_abs, max_rel, rel_l2)
}

/// CPU-only run used by the tail profile.
pub fn run_cpu_profile(
    weights: &ModelWeights<'_>,
    slots: &[usize],
    scenarios: &[Scenario],
    prof: &mut Profile,
) -> Result<Vec<Vec<u8>>, String> {
    let mut records = Vec::new();
    let mut engine = Engine::Cpu;
    let result = run_engine(
        &mut engine,
        weights,
        slots,
        scenarios,
        &mut records,
        prof,
        None,
    )?;
    Ok(result.outputs)
}

/// Aggregate record sums for one `(phase, table)` pair.
#[derive(Clone, Copy, Debug, Default)]
pub struct TableTotals {
    pub calls: u64,
    pub load: u64,
    pub compute: u64,
    pub total: u64,
    pub useful: u64,
    pub m_min: usize,
    pub m_max: usize,
}

pub fn aggregate(records: &[CycleRecord]) -> Vec<(RunPhase, &'static str, TableTotals)> {
    let mut keys: Vec<(RunPhase, &'static str)> = Vec::new();
    for r in records {
        let key = (r.phase, r.table);
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    keys.sort();
    keys.into_iter()
        .map(|key| {
            let mut totals = TableTotals::default();
            let mut first = true;
            for r in records.iter().filter(|r| (r.phase, r.table) == key) {
                totals.calls += 1;
                totals.load += r.load;
                totals.compute += r.compute;
                totals.total += r.total;
                totals.useful += r.useful;
                if first {
                    totals.m_min = r.m;
                    totals.m_max = r.m;
                    first = false;
                } else {
                    totals.m_min = totals.m_min.min(r.m);
                    totals.m_max = totals.m_max.max(r.m);
                }
            }
            (key.0, key.1, totals)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_encoding_matches_reference() {
        assert_eq!(prompt_tokens("A"), vec![encode_byte(b'A')]);
        assert_eq!(prompt_tokens("A")[0], 35);
    }

    #[test]
    fn scoring_error_is_zero_for_identical_scores() {
        let a = [0.5_f32; VOCAB];
        let (abs, rel, rel_l2) = score_error(&a, &a);
        assert_eq!(abs, 0.0);
        assert_eq!(rel, 0.0);
        assert_eq!(rel_l2, 0.0);
    }

    #[test]
    fn rel_l2_is_finite_for_near_zero_reference() {
        let a = [1e-30_f32; VOCAB];
        let mut b = [0.0_f32; VOCAB];
        b[0] = 1e-30;
        let (abs, _rel, rel_l2) = score_error(&a, &b);
        assert!(abs.is_finite());
        assert!(rel_l2.is_finite());
        assert!(rel_l2 >= 0.0);
        assert_eq!(score_error(&a, &a).2, 0.0);
    }
}
