//! Parity and exact-cycle checks for `gemm_i8_shadowed`.

use lodolite::{gemm_i8_shadowed, Counters, VirtualNpu};
use tiny_core::format::{ModelWeights, Table};
use tiny_core::{D, HID, VOCAB};

use crate::pack::{PackedModel, PackedTable};

/// Expected `(load, compute, total, useful)` counters for the shadowed
/// scheduler, per the PM's Q9 ruling.
pub fn expected_cycles(m: usize, n: usize, k: usize) -> (u64, u64, u64, u64) {
    let residencies = ceil_div(k) * ceil_div(n);
    let load = 16 + (residencies as u64 - 1);
    let compute = residencies as u64 * (m as u64 + 31);
    let total = 16 + residencies as u64 * (m as u64 + 31) + (residencies as u64 - 1);
    (load, compute, total, (m * n * k) as u64)
}

fn ceil_div(value: usize) -> usize {
    value.div_ceil(16)
}

fn tuple(counters: &Counters) -> (u64, u64, u64, u64) {
    (
        counters.load_cycles,
        counters.compute_cycles,
        counters.total_cycles,
        counters.useful_macs,
    )
}

/// Run all M1 parity checks: packed transposes, raw int32 equality, and exact
/// cycle tuples for the required cube and Tiny shapes.
pub fn run(weights: &ModelWeights<'_>, packed: &PackedModel) -> Result<Vec<String>, String> {
    packed.validate(weights)?;
    let mut lines = vec!["packed transposes match the TNY2 tables".to_string()];

    for &(label, size) in &[("16^3", 16_usize), ("32^3", 32), ("128^3", 128)] {
        lines.push(check_synthetic(
            label,
            size,
            size,
            size,
            0x5100 + size as u64,
        )?);
    }

    for m in [1_usize, 8] {
        lines.push(check_synthetic(
            &format!("q/k/v/o m={m}"),
            m,
            D,
            D,
            0x6000 + m as u64,
        )?);
        lines.push(check_synthetic(
            &format!("f1 m={m}"),
            m,
            HID,
            D,
            0x6100 + m as u64,
        )?);
        lines.push(check_synthetic(
            &format!("f2 m={m}"),
            m,
            D,
            HID,
            0x6200 + m as u64,
        )?);
        lines.push(check_synthetic(
            &format!("logits m={m}"),
            m,
            VOCAB,
            D,
            0x6300 + m as u64,
        )?);
    }

    // Exercise the real packed tables, including the transpose order. A raw
    // int32 GEMM with an arbitrary int8 activation row is exactly what sa = 1
    // means.
    let layer0 = &weights.layers[0];
    let packed0 = &packed.layers[0];
    lines.push(check_real("layer0 wq", &packed0.wq, &layer0.wq, 1, 0x7100)?);
    lines.push(check_real("layer0 f1", &packed0.f1, &layer0.f1, 1, 0x7101)?);
    lines.push(check_real("layer0 f2", &packed0.f2, &layer0.f2, 1, 0x7102)?);
    lines.push(check_real(
        "logits(emb)",
        &packed.logits,
        &weights.emb,
        1,
        0x7103,
    )?);

    Ok(lines)
}

fn check_synthetic(label: &str, m: usize, n: usize, k: usize, seed: u64) -> Result<String, String> {
    let a = random_bytes(m * k, seed);
    let b = random_bytes(k * n, seed + 1);
    let expected = naive_gemm(&a, &b, m, n, k);

    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let mut c = vec![0_i32; m * n];
    gemm_i8_shadowed(&mut npu, &a, &b, &mut c, m, n, k);

    if c != expected {
        return Err(format!("{label}: raw int32 mismatch"));
    }
    let got = tuple(&npu.counters());
    let want = expected_cycles(m, n, k);
    if got != want {
        return Err(format!("{label}: cycles {got:?} != expected {want:?}"));
    }
    Ok(format!(
        "{label}: raw i32 exact, load/compute/total/useful = {}/{}/{}/{}",
        got.0, got.1, got.2, got.3
    ))
}

fn check_real(
    label: &str,
    packed: &PackedTable,
    source: &Table<'_>,
    m: usize,
    seed: u64,
) -> Result<String, String> {
    let a = random_bytes(m * packed.k, seed);
    let mut expected = vec![0_i32; m * packed.n];
    for mi in 0..m {
        for ni in 0..packed.n {
            let row = source.row_bytes(ni);
            let mut acc = 0_i32;
            for ki in 0..packed.k {
                acc += (a[mi * packed.k + ki] as i32) * (row[ki] as i8 as i32);
            }
            expected[mi * packed.n + ni] = acc;
        }
    }

    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let actual = packed.raw_gemm(&a, m, &mut npu);
    if actual != expected {
        return Err(format!("{label}: packed GEMM differs from source table"));
    }
    let got = tuple(&npu.counters());
    let want = expected_cycles(m, packed.n, packed.k);
    if got != want {
        return Err(format!("{label}: cycles {got:?} != expected {want:?}"));
    }
    Ok(format!(
        "{label}: source-table raw i32 exact, load/compute/total/useful = {}/{}/{}/{}",
        got.0, got.1, got.2, got.3
    ))
}

fn naive_gemm(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> Vec<i32> {
    let mut c = vec![0_i32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0_i32;
            for ki in 0..k {
                acc += (a[mi * k + ki] as i32) * (b[ki * n + ni] as i32);
            }
            c[mi * n + ni] = acc;
        }
    }
    c
}

fn random_bytes(len: usize, seed: u64) -> Vec<i8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.push((state & 0xff) as u8 as i8);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_cycles_match_q9() {
        for size in [16_usize, 32, 128] {
            let label = format!("{size}^3");
            check_synthetic(&label, size, size, size, 0x5100 + size as u64).unwrap();
        }
    }

    #[test]
    fn tiny_shapes_are_exact() {
        for m in [1_usize, 8] {
            check_synthetic("q", m, D, D, 0x6000 + m as u64).unwrap();
            check_synthetic("f1", m, HID, D, 0x6100 + m as u64).unwrap();
            check_synthetic("f2", m, D, HID, 0x6200 + m as u64).unwrap();
            check_synthetic("logits", m, VOCAB, D, 0x6300 + m as u64).unwrap();
        }
    }
}
