//! One-time packing of Tiny tables into flat `k × n` order.
//!
//! The model file stores each table row-major as `n × k` with one f32 scale per
//! output row (`sw[n]`). The systolic array wants `B[k][n]`, so each table is
//! transposed once at load. Packing is deliberately excluded from accelerator
//! cycle counts and included in host wall-clock where applicable.

use tiny_core::format::{ModelWeights, Table};
use tiny_core::{D, HID, VOCAB};

use lodolite::{gemm_i8_shadowed, VirtualNpu};

/// A table packed for the array, with its per-output-row scales.
#[derive(Clone, Debug)]
pub struct PackedTable {
    /// Reduction dimension (`k`).
    pub k: usize,
    /// Output-channel dimension (`n`).
    pub n: usize,
    /// Flat row-major `k × n` int8 weights: `b[k_index * n + n_index]`.
    pub b: Vec<i8>,
    /// Per-output-row scale `sw[n]`.
    pub sw: Vec<f32>,
}

impl PackedTable {
    /// Transpose one reference table into `k × n` order.
    pub fn from_table(table: &Table<'_>) -> Self {
        let n = table.rows;
        let k = table.cols;
        let mut b = vec![0_i8; k * n];
        let mut sw = vec![0.0_f32; n];
        for ni in 0..n {
            let row = table.row_bytes(ni);
            sw[ni] = table.row_scale(ni);
            for ki in 0..k {
                b[ki * n + ni] = row[ki] as i8;
            }
        }
        Self { k, n, b, sw }
    }

    /// Run `m × k` int8 activations through `gemm_i8_shadowed`, returning raw
    /// int32 accumulators in `m × n` order.
    pub fn raw_gemm(&self, a: &[i8], m: usize, npu: &mut VirtualNpu) -> Vec<i32> {
        let mut c = vec![0_i32; m * self.n];
        gemm_i8_shadowed(npu, a, &self.b, &mut c, m, self.n, self.k);
        c
    }

    /// Accelerated linear layer for one activation row (`m = 1`).
    ///
    /// Quantizes the row to int8 with a single `sa`, runs the shadowed
    /// scheduler, then dequantizes with `raw * sa * sw[n]`.
    pub fn linear(&self, x: &[f32], npu: &mut VirtualNpu) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.k);
        let (a, sa) = crate::quant::quantize_row(x);
        let raw = self.raw_gemm(&a, 1, npu);
        raw.iter()
            .enumerate()
            .map(|(n, &v)| v as f32 * sa * self.sw[n])
            .collect()
    }
}

/// Packed q/k/v/o/f1/f2 for one transformer layer.
#[derive(Clone, Debug)]
pub struct PackedLayer {
    pub wq: PackedTable,
    pub wk: PackedTable,
    pub wv: PackedTable,
    pub wo: PackedTable,
    pub f1: PackedTable,
    pub f2: PackedTable,
}

/// Every linear table used by the forward pass.
#[derive(Clone, Debug)]
pub struct PackedModel {
    pub layers: Vec<PackedLayer>,
    /// Final logits projection, i.e. the transposed embedding table.
    pub logits: PackedTable,
}

impl PackedModel {
    /// Pack the whole model once.
    pub fn from_weights(weights: &ModelWeights<'_>) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(weights.layers.len());
        for (index, layer) in weights.layers.iter().enumerate() {
            let wq = checked_table(&layer.wq, D, D, index, "wq")?;
            let wk = checked_table(&layer.wk, D, D, index, "wk")?;
            let wv = checked_table(&layer.wv, D, D, index, "wv")?;
            let wo = checked_table(&layer.wo, D, D, index, "wo")?;
            let f1 = checked_table(&layer.f1, HID, D, index, "f1")?;
            let f2 = checked_table(&layer.f2, D, HID, index, "f2")?;
            layers.push(PackedLayer {
                wq,
                wk,
                wv,
                wo,
                f1,
                f2,
            });
        }
        let logits = checked_table(&weights.emb, VOCAB, D, 0, "logits(emb)")?;
        Ok(Self { layers, logits })
    }

    /// Check that every packed buffer is the exact transpose of its source
    /// table and that scales were copied unchanged.
    pub fn validate(&self, weights: &ModelWeights<'_>) -> Result<(), String> {
        if self.layers.len() != weights.layers.len() {
            return Err("packed layer count does not match reference".into());
        }
        for (index, (packed, source)) in self.layers.iter().zip(weights.layers.iter()).enumerate() {
            check_transpose(&packed.wq, &source.wq, index, "wq")?;
            check_transpose(&packed.wk, &source.wk, index, "wk")?;
            check_transpose(&packed.wv, &source.wv, index, "wv")?;
            check_transpose(&packed.wo, &source.wo, index, "wo")?;
            check_transpose(&packed.f1, &source.f1, index, "f1")?;
            check_transpose(&packed.f2, &source.f2, index, "f2")?;
        }
        check_transpose(&self.logits, &weights.emb, 0, "logits(emb)")?;
        Ok(())
    }
}

fn checked_table(
    table: &Table<'_>,
    expected_n: usize,
    expected_k: usize,
    layer: usize,
    name: &str,
) -> Result<PackedTable, String> {
    if table.rows != expected_n || table.cols != expected_k {
        return Err(format!(
            "layer {layer} {name}: expected {expected_n}x{expected_k}, got {}x{}",
            table.rows, table.cols
        ));
    }
    Ok(PackedTable::from_table(table))
}

fn check_transpose(
    packed: &PackedTable,
    source: &Table<'_>,
    layer: usize,
    name: &str,
) -> Result<(), String> {
    if packed.n != source.rows || packed.k != source.cols {
        return Err(format!(
            "layer {layer} {name}: packed shape {}x{} != source {}x{}",
            packed.k, packed.n, source.rows, source.cols
        ));
    }
    for ni in 0..packed.n {
        if packed.sw[ni] != source.row_scale(ni) {
            return Err(format!(
                "layer {layer} {name}: scale mismatch at row {ni}: {} != {}",
                packed.sw[ni],
                source.row_scale(ni)
            ));
        }
        let row = source.row_bytes(ni);
        for (ki, &byte) in row.iter().take(packed.k).enumerate() {
            let expected = byte as i8;
            let got = packed.b[ki * packed.n + ni];
            if got != expected {
                return Err(format!(
                    "layer {layer} {name}: transpose mismatch at [k={ki}, n={ni}]: {got} != {expected}"
                ));
            }
        }
    }
    Ok(())
}
