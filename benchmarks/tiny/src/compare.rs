//! Lockstep CPU-versus-accelerator France comparison.

use tiny_core::format::ModelWeights;
use tiny_core::model::encode_byte;
use tiny_core::CTX;

use lodolite::{Counters, VirtualNpu};

use crate::forward::{argmax, step, Backend, State, TableTrace};
use crate::pack::PackedModel;
use crate::reference;
use crate::FRANCE_PROMPT;

/// Per-table numerical difference at the divergence step.
#[derive(Clone, Debug)]
pub struct TableError {
    pub layer: Option<usize>,
    pub name: &'static str,
    pub max_abs: f32,
    pub max_rel: f32,
}

/// First generated-token mismatch.
#[derive(Clone, Debug)]
pub struct Divergence {
    /// Input position whose forward pass produced the differing scores.
    pub input_position: usize,
    /// Zero-based index in the generated answer.
    pub generated_index: usize,
    pub expected_token: usize,
    pub actual_token: usize,
    pub errors: Vec<TableError>,
}

/// Result of the M1 France run.
pub struct CompareReport {
    pub golden: Vec<u8>,
    pub cpu: Vec<u8>,
    pub accel: Vec<u8>,
    pub cpu_matches_golden: bool,
    pub divergence: Option<Divergence>,
    pub counters: Counters,
}

/// Run the golden reference, our CPU control path, and the accelerator in
/// lockstep. The accelerator and CPU consume exactly the same token stream
/// until the first divergence.
pub fn france(
    bytes: &[u8],
    weights: &ModelWeights<'_>,
    packed: &PackedModel,
) -> Result<CompareReport, String> {
    let golden = reference::golden_france(bytes)?;

    let mut cpu_state = State::new();
    let mut acc_state = State::new();
    let mut cpu_backend = Backend::Cpu;
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let mut acc_backend = Backend::Accel {
        packed,
        npu: &mut npu,
    };

    let mut p = 0;
    for byte in FRANCE_PROMPT.bytes() {
        let tok = encode_byte(byte);
        step(weights, &mut cpu_backend, &mut cpu_state, tok, p)?;
        step(weights, &mut acc_backend, &mut acc_state, tok, p)?;
        p += 1;
    }

    let cpu_eos = step(weights, &mut cpu_backend, &mut cpu_state, 1, p)?;
    let acc_eos = step(weights, &mut acc_backend, &mut acc_state, 1, p)?;
    p += 1;

    let mut cpu_score = cpu_eos.score;
    let mut acc_score = acc_eos.score;
    let mut last_cpu_trace = cpu_eos.trace;
    let mut last_acc_trace = acc_eos.trace;

    let mut cpu_out = Vec::new();
    let mut acc_out = Vec::new();
    let mut divergence = None;

    while p < CTX {
        let cpu_best = argmax(&cpu_score);
        let acc_best = argmax(&acc_score);

        if cpu_best != acc_best {
            divergence = Some(Divergence {
                input_position: p - 1,
                generated_index: cpu_out.len(),
                expected_token: cpu_best,
                actual_token: acc_best,
                errors: diff_traces(&last_cpu_trace, &last_acc_trace)?,
            });
            break;
        }
        if cpu_best <= 1 {
            break;
        }

        let ch = (cpu_best as u8) + 30;
        cpu_out.push(ch);
        acc_out.push(ch);

        let cpu_step = step(weights, &mut cpu_backend, &mut cpu_state, cpu_best, p)?;
        let acc_step = step(weights, &mut acc_backend, &mut acc_state, cpu_best, p)?;
        cpu_score = cpu_step.score;
        acc_score = acc_step.score;
        last_cpu_trace = cpu_step.trace;
        last_acc_trace = acc_step.trace;
        p += 1;
    }

    let counters = npu.counters();
    let cpu_matches_golden = golden == cpu_out;

    Ok(CompareReport {
        golden,
        cpu: cpu_out,
        accel: acc_out,
        cpu_matches_golden,
        divergence,
        counters,
    })
}

fn diff_traces(cpu: &[TableTrace], accel: &[TableTrace]) -> Result<Vec<TableError>, String> {
    if cpu.len() != accel.len() {
        return Err(format!(
            "trace length mismatch: CPU {} tables, accelerator {} tables",
            cpu.len(),
            accel.len()
        ));
    }
    let mut errors = Vec::with_capacity(cpu.len());
    for (c, a) in cpu.iter().zip(accel.iter()) {
        if c.name != a.name || c.layer != a.layer || c.values.len() != a.values.len() {
            return Err(format!(
                "trace shape mismatch: CPU {}/{:?} vs accelerator {}/{:?}",
                c.name, c.layer, a.name, a.layer
            ));
        }
        let mut max_abs = 0.0_f32;
        let mut max_rel = 0.0_f32;
        for (&cv, &av) in c.values.iter().zip(a.values.iter()) {
            let d = (cv - av).abs();
            if d > max_abs {
                max_abs = d;
            }
            let denom = cv.abs().max(1e-6);
            let rel = d / denom;
            if rel > max_rel {
                max_rel = rel;
            }
        }
        errors.push(TableError {
            layer: c.layer,
            name: c.name,
            max_abs,
            max_rel,
        });
    }
    Ok(errors)
}
