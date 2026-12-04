//! Human-readable report tables for the Tiny 2.1 M2 benchmark.

use crate::batch::{aggregate, CycleRecord, Metrics, RunPhase};

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut copy = values.to_vec();
    copy.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    copy[copy.len() / 2]
}

fn min(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

fn max(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

/// Samples for one host-measured configuration.
#[derive(Clone, Debug, Default)]
pub struct HostSamples {
    pub total_ms: Vec<f64>,
    pub prefill_ms: Vec<f64>,
    pub decode_ms: Vec<f64>,
    pub ttft_ms: Vec<f64>,
    pub aggregate_tok_s: Vec<f64>,
    pub per_sequence_tok_s: Vec<f64>,
    pub generated: Vec<usize>,
    pub truncated: bool,
}

impl HostSamples {
    pub fn push(
        &mut self,
        total_s: f64,
        prefill_s: f64,
        decode_s: f64,
        ttft_s: f64,
        generated: usize,
        per_seq: &[f64],
    ) {
        self.total_ms.push(total_s * 1e3);
        self.prefill_ms.push(prefill_s * 1e3);
        self.decode_ms.push(decode_s * 1e3);
        self.ttft_ms.push(ttft_s * 1e3);
        if decode_s > 0.0 {
            self.aggregate_tok_s.push(generated as f64 / decode_s);
        }
        self.generated.push(generated);
        self.per_sequence_tok_s.extend_from_slice(per_seq);
    }

    pub fn runs(&self) -> usize {
        self.total_ms.len()
    }
}

/// One row of the host-measured table.
pub struct HostRow<'a> {
    pub label: &'a str,
    pub samples: &'a HostSamples,
    pub tokens: usize,
    pub token_match: &'a str,
    pub accuracy: &'a str,
    pub note: &'a str,
}

pub fn print_accelerator_table(records: &[CycleRecord]) {
    println!("Table A — accelerator-only (deterministic virtual cycles; host time excluded)");
    println!(
        "  {:<8} {:<8} {:>6} {:>7} {:>11} {:>11} {:>11} {:>13} {:>9} {:>8}",
        "phase",
        "table",
        "calls",
        "M",
        "load",
        "compute",
        "total",
        "useful MACs",
        "virt us",
        "U-comp"
    );
    let rows = aggregate(records);
    for (phase, table, t) in &rows {
        let compute_denom = t.compute * lodolite::MACS_PER_CYCLE;
        let u_compute = if compute_denom == 0 {
            0.0
        } else {
            t.useful as f64 / compute_denom as f64 * 100.0
        };
        let m_range = if t.m_min == t.m_max {
            format!("{}", t.m_min)
        } else {
            format!("{}-{}", t.m_min, t.m_max)
        };
        println!(
            "  {:<8} {:<8} {:>6} {:>7} {:>11} {:>11} {:>11} {:>13} {:>9.3} {:>7.2}%",
            phase.label(),
            table,
            t.calls,
            m_range,
            t.load,
            t.compute,
            t.total,
            t.useful,
            t.total as f64 * lodolite::CYCLE_NS / 1_000.0,
            u_compute
        );
    }
    println!();
    println!("  Aggregate by phase (cycles and useful MACs are summed over that phase only):");
    for phase in [RunPhase::Prefill, RunPhase::Decode] {
        let mut load = 0_u64;
        let mut compute = 0_u64;
        let mut total = 0_u64;
        let mut useful = 0_u64;
        for r in records.iter().filter(|r| r.phase == phase) {
            load += r.load;
            compute += r.compute;
            total += r.total;
            useful += r.useful;
        }
        if total == 0 {
            continue;
        }
        let u_compute = useful as f64 / (compute * lodolite::MACS_PER_CYCLE) as f64 * 100.0;
        let u_total = useful as f64 / (total * lodolite::MACS_PER_CYCLE) as f64 * 100.0;
        println!(
            "  {:<8} load={} compute={} total={} virtual_us={:.3} useful={} U-compute={:.2}% U-total={:.2}%",
            phase.label(),
            load,
            compute,
            total,
            total as f64 * lodolite::CYCLE_NS / 1_000.0,
            useful,
            u_compute,
            u_total
        );
    }
    println!("  (Prefill and decode are never summed into a virtual end-to-end figure.)");
}

pub fn print_cycle_assertions(metrics: &Metrics) {
    let mut m_min = usize::MAX;
    let mut m_max = 0_usize;
    for r in &metrics.records {
        m_min = m_min.min(r.m);
        m_max = m_max.max(r.m);
    }
    if metrics.records.is_empty() {
        println!("Cycle assertions: no accelerator calls recorded");
    } else {
        println!(
            "Cycle assertions: {} per-call tuples checked against Q9; all match (observed M {}..={}).",
            metrics.tuples_checked, m_min, m_max
        );
    }
}

pub fn print_host_table(rows: &[HostRow<'_>]) {
    println!("Table B — host-measured hybrid (simulator and all host work included; not comparable to cycles)");
    println!(
        "  {:<18} {:>4} {:>10} {:>10} {:>10} {:>9} {:>9} {:>9} {:>8} {:>7} {:>7}  note",
        "config",
        "runs",
        "total ms",
        "TTFT ms",
        "decode ms",
        "tok/s",
        "seq min",
        "seq max",
        "tokens",
        "match",
        "acc"
    );
    for row in rows {
        let s = row.samples;
        let decode = median(&s.decode_ms);
        let agg = median(&s.aggregate_tok_s);
        let per_seq = if s.per_sequence_tok_s.is_empty() {
            f64::NAN
        } else {
            median(&s.per_sequence_tok_s)
        };
        let _ = decode;
        println!(
            "  {:<18} {:>4} {:>10.1} {:>10.1} {:>10.1} {:>9.1} {:>9.1} {:>9.1} {:>8} {:>7} {:>7}  {}",
            row.label,
            s.runs(),
            median(&s.total_ms),
            median(&s.ttft_ms),
            median(&s.decode_ms),
            agg,
            if per_seq.is_finite() { min(&s.per_sequence_tok_s) } else { f64::NAN },
            if per_seq.is_finite() { max(&s.per_sequence_tok_s) } else { f64::NAN },
            row.tokens,
            row.token_match,
            row.accuracy,
            row.note
        );
    }
}
