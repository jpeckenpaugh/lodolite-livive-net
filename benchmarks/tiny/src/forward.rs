//! Forward orchestration with a swappable linear-layer backend.
//!
//! Attention, RMSNorm, softmax, ReLU, residuals, embedding lookup and argmax
//! stay host-side. Only q/k/v/o/f1/f2/logits go through `Backend`.

use tiny_core::format::{ModelWeights, Table};
use tiny_core::math::{matvec, quantize_row, rmsnorm, safe_exp};
use tiny_core::model::{KvCache, Scratch};
use tiny_core::{CTX, D, H, HD, HID, L, VOCAB};

use lodolite::VirtualNpu;

use crate::pack::{PackedModel, PackedTable};

/// Mutable per-sequence inference state.
pub struct State {
    pub kv: KvCache,
    pub scratch: Scratch,
    pub att_div: f32,
}

impl State {
    pub fn new() -> Self {
        Self {
            kv: KvCache::new(),
            scratch: Scratch::new(),
            att_div: libm::sqrtf(HD as f32),
        }
    }
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

/// One linear table in execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableKind {
    Q,
    K,
    V,
    O,
    F1,
    F2,
    Logits,
}

impl TableKind {
    pub fn name(self) -> &'static str {
        match self {
            TableKind::Q => "wq",
            TableKind::K => "wk",
            TableKind::V => "wv",
            TableKind::O => "wo",
            TableKind::F1 => "f1",
            TableKind::F2 => "f2",
            TableKind::Logits => "logits",
        }
    }
}

/// Intermediate values from one linear layer.
#[derive(Clone, Debug)]
pub struct TableTrace {
    pub layer: Option<usize>,
    pub name: &'static str,
    pub values: Vec<f32>,
}

/// Output of one forward step.
pub struct StepResult {
    pub score: [f32; VOCAB],
    pub trace: Vec<TableTrace>,
}

/// Which engine computes the linear layers.
pub enum Backend<'a> {
    /// Host reference: `tiny_core::math::matvec`.
    Cpu,
    /// Virtual NPU: per-row activation quantization + `gemm_i8_shadowed`.
    Accel {
        packed: &'a PackedModel,
        npu: &'a mut VirtualNpu,
    },
}

/// Run one token step. Mirrors `TinyModel::step` line-for-line, with the
/// matvec calls routed through `backend`.
#[allow(clippy::needless_range_loop)]
pub fn step(
    weights: &ModelWeights<'_>,
    backend: &mut Backend<'_>,
    state: &mut State,
    tok: usize,
    p: usize,
) -> Result<StepResult, String> {
    if tok >= VOCAB {
        return Err(format!("token {tok} out of bounds"));
    }
    if p >= CTX {
        return Err(format!("position {p} out of bounds"));
    }

    let State {
        kv,
        scratch,
        att_div,
    } = state;
    let Scratch {
        bx,
        bh,
        bq,
        bt,
        ba,
        bm,
        bs,
        layer_act,
    } = scratch;

    let emb_row = weights.emb.row_bytes(tok);
    let emb_scale = weights.emb.row_scale(tok);
    let pos_row = weights.pos.row_bytes(p);
    let pos_scale = weights.pos.row_scale(p);

    for i in 0..D {
        bx[i] = (emb_row[i] as i8 as f32) * emb_scale + (pos_row[i] as i8 as f32) * pos_scale;
    }

    let mut trace = Vec::with_capacity(L * 6 + 1);

    for l in 0..L {
        let layer = &weights.layers[l];
        rmsnorm(bx, &layer.g1, bh);

        let q = linear(weights, backend, l, TableKind::Q, &bh[..])?;
        bq.copy_from_slice(&q);
        trace.push(TableTrace {
            layer: Some(l),
            name: TableKind::Q.name(),
            values: q,
        });

        let k_out = linear(weights, backend, l, TableKind::K, &bh[..])?;
        let k_row = as_d(&k_out)?;
        kv.ks[l][p] = quantize_row(k_row, &mut kv.k[l][p]);
        trace.push(TableTrace {
            layer: Some(l),
            name: TableKind::K.name(),
            values: k_out,
        });

        let v_out = linear(weights, backend, l, TableKind::V, &bh[..])?;
        let v_row = as_d(&v_out)?;
        kv.vs[l][p] = quantize_row(v_row, &mut kv.v[l][p]);
        trace.push(TableTrace {
            layer: Some(l),
            name: TableKind::V.name(),
            values: v_out,
        });

        for h in 0..H {
            let h_off = h * HD;
            let mut big = -1e30_f32;
            for j in 0..=p {
                let kp = &kv.k[l][j][h_off..h_off + HD];
                let mut s = 0.0_f32;
                for i in 0..HD {
                    s += bq[h_off + i] * (kp[i] as f32);
                }
                s = s * kv.ks[l][j] / *att_div;
                bs[j] = s;
                if s > big {
                    big = s;
                }
            }
            let mut sum = 0.0_f32;
            for j in 0..=p {
                let e = safe_exp(bs[j] - big);
                bs[j] = e;
                sum += e;
            }
            for i in 0..HD {
                ba[h_off + i] = 0.0;
            }
            for j in 0..=p {
                let w = bs[j];
                if w == 0.0 {
                    continue;
                }
                let vp = &kv.v[l][j][h_off..h_off + HD];
                let s = w * kv.vs[l][j] / sum;
                for i in 0..HD {
                    ba[h_off + i] += s * (vp[i] as f32);
                }
            }
        }

        let o = linear(weights, backend, l, TableKind::O, &ba[..])?;
        trace.push(TableTrace {
            layer: Some(l),
            name: TableKind::O.name(),
            values: o.clone(),
        });
        for i in 0..D {
            bx[i] += o[i];
        }

        rmsnorm(bx, &layer.g2, bh);
        let f1 = linear(weights, backend, l, TableKind::F1, &bh[..])?;
        let mut s = 0.0_f32;
        for i in 0..HID {
            if f1[i] < 0.0 {
                bm[i] = 0.0;
            } else {
                bm[i] = f1[i];
                s += f1[i];
            }
        }
        layer_act[l] = s / (HID as f32);
        trace.push(TableTrace {
            layer: Some(l),
            name: TableKind::F1.name(),
            values: f1,
        });

        let f2 = linear(weights, backend, l, TableKind::F2, &bm[..])?;
        trace.push(TableTrace {
            layer: Some(l),
            name: TableKind::F2.name(),
            values: f2.clone(),
        });
        for i in 0..D {
            bx[i] += f2[i];
        }
    }

    rmsnorm(bx, &weights.gf, bh);
    let logits = linear(weights, backend, 0, TableKind::Logits, &bh[..])?;
    let mut score = [0.0_f32; VOCAB];
    score.copy_from_slice(&logits);
    trace.push(TableTrace {
        layer: None,
        name: TableKind::Logits.name(),
        values: logits,
    });

    // `bt` is retained for parity with the reference scratch layout; the
    // orchestration above uses local outputs instead.
    let _ = bt;

    Ok(StepResult { score, trace })
}

fn linear(
    weights: &ModelWeights<'_>,
    backend: &mut Backend<'_>,
    layer: usize,
    kind: TableKind,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    match backend {
        Backend::Cpu => {
            let table = cpu_table(weights, layer, kind);
            if x.len() != table.cols {
                return Err(format!(
                    "{kind:?} expected {} activations, got {}",
                    table.cols,
                    x.len()
                ));
            }
            let mut y = vec![0.0_f32; table.rows];
            matvec(table, x, &mut y);
            Ok(y)
        }
        Backend::Accel { packed, npu } => {
            let table: &PackedTable = packed_table(packed, layer, kind);
            if x.len() != table.k {
                return Err(format!(
                    "{kind:?} expected {} activations, got {}",
                    table.k,
                    x.len()
                ));
            }
            Ok(table.linear(x, npu))
        }
    }
}

pub(crate) fn cpu_table<'a>(
    weights: &'a ModelWeights<'a>,
    layer: usize,
    kind: TableKind,
) -> &'a Table<'a> {
    if kind == TableKind::Logits {
        return &weights.emb;
    }
    let l = &weights.layers[layer];
    match kind {
        TableKind::Q => &l.wq,
        TableKind::K => &l.wk,
        TableKind::V => &l.wv,
        TableKind::O => &l.wo,
        TableKind::F1 => &l.f1,
        TableKind::F2 => &l.f2,
        TableKind::Logits => unreachable!(),
    }
}

pub(crate) fn packed_table(packed: &PackedModel, layer: usize, kind: TableKind) -> &PackedTable {
    if kind == TableKind::Logits {
        return &packed.logits;
    }
    let l = &packed.layers[layer];
    match kind {
        TableKind::Q => &l.wq,
        TableKind::K => &l.wk,
        TableKind::V => &l.wv,
        TableKind::O => &l.wo,
        TableKind::F1 => &l.f1,
        TableKind::F2 => &l.f2,
        TableKind::Logits => unreachable!(),
    }
}

pub(crate) fn as_d(x: &[f32]) -> Result<&[f32; D], String> {
    x.try_into()
        .map_err(|_| format!("expected {D} activations, got {}", x.len()))
}

/// Reference argmax: first index wins ties, matching `TinyModel`.
pub fn argmax(score: &[f32; VOCAB]) -> usize {
    let mut best = 0;
    for i in 1..VOCAB {
        if score[i] > score[best] {
            best = i;
        }
    }
    best
}
