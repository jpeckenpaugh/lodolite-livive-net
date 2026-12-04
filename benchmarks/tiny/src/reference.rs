//! Golden Tiny 2.1 reference and the host CPU control path.

use tiny_core::format::ModelWeights;
use tiny_core::model::{encode_byte, TinyModel};
use tiny_core::{CTX, VOCAB};

use crate::forward::{argmax, step, Backend, State};
use crate::FRANCE_PROMPT;

/// Run the real `tiny-core` state machine on an arbitrary prompt.
pub fn golden_prompt(bytes: &[u8], prompt: &str) -> Result<Vec<u8>, String> {
    let mut model =
        TinyModel::from_bytes(bytes).map_err(|e| format!("tiny-core parse failed: {e:?}"))?;
    let mut out = [0_u8; CTX];
    let n = model
        .think_greedy(prompt, &mut out)
        .map_err(|e| format!("tiny-core inference failed: {e:?}"))?;
    Ok(out[..n].to_vec())
}

/// Run the real `tiny-core` state machine on France.
pub fn golden_france(bytes: &[u8]) -> Result<Vec<u8>, String> {
    golden_prompt(bytes, FRANCE_PROMPT)
}

/// Run our CPU orchestration (which calls `tiny_core::math::matvec`).
pub fn cpu_france(weights: &ModelWeights<'_>) -> Result<Vec<u8>, String> {
    let mut state = State::new();
    let mut backend = Backend::Cpu;
    generate(weights, &mut backend, &mut state, FRANCE_PROMPT)
}

/// Greedy generation with the same prompt/EOS semantics as
/// `TinyModel::think_greedy`.
pub fn generate(
    weights: &ModelWeights<'_>,
    backend: &mut Backend<'_>,
    state: &mut State,
    prompt: &str,
) -> Result<Vec<u8>, String> {
    let mut p = 0;
    for byte in prompt.bytes() {
        let tok = encode_byte(byte);
        step(weights, backend, state, tok, p)?;
        p += 1;
    }

    let mut result = step(weights, backend, state, 1, p)?;
    p += 1;

    let mut out = Vec::new();
    while p < CTX {
        let best = argmax(&result.score);
        if best <= 1 {
            break;
        }
        out.push((best as u8) + 30);
        result = step(weights, backend, state, best, p)?;
        p += 1;
    }
    Ok(out)
}

/// Diagnostic: compare our CPU control output with the golden state machine.
pub fn cpu_matches_golden(bytes: &[u8], weights: &ModelWeights<'_>) -> Result<bool, String> {
    let golden = golden_france(bytes)?;
    let cpu = cpu_france(weights)?;
    Ok(golden == cpu)
}

/// Convenience for callers that only need `VOCAB`.
pub fn vocab() -> usize {
    VOCAB
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn france_model_parity_if_available() {
        let path = match std::env::var("TINY_BIN") {
            Ok(path) => path,
            Err(_) => {
                eprintln!("skipping model-dependent test: set TINY_BIN to run it");
                return;
            }
        };
        let bytes =
            std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read TINY_BIN={path}: {e}"));
        let weights = ModelWeights::from_bytes(&bytes).expect("valid TNY2");
        let golden = golden_france(&bytes).expect("golden inference");
        let cpu = cpu_france(&weights).expect("CPU control inference");
        assert_eq!(golden, cpu, "CPU control must match TinyModel::step");
    }
}
