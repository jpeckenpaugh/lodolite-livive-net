use std::time::Instant;

use tiny_core::format::ModelWeights;
use tiny_core::{CTX, D, H, HD, HID, L, VOCAB};

use tiny_benchmark::compare;
use tiny_benchmark::pack::PackedModel;
use tiny_benchmark::parity;
use tiny_benchmark::reference;
use tiny_benchmark::{FRANCE_ANSWER, FRANCE_PROMPT};

const EXPECTED_BYTES: usize = 381_808;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let started = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        return Ok(());
    }

    let model_path = parse_model_path(&args)?;
    println!("model: {model_path}");
    let bytes = std::fs::read(&model_path)
        .map_err(|e| format!("failed to read model {model_path}: {e}"))?;
    validate(&bytes)?;
    let weights =
        ModelWeights::from_bytes(&bytes).map_err(|e| format!("TNY2 parse failed: {e:?}"))?;

    println!(
        "shape: D={D} L={L} H={H} HD={HD} HID={HID} VOCAB={VOCAB} CTX={CTX}; {} bytes",
        bytes.len()
    );
    println!(
        "weights: {} int8 values, {} f32 row scales",
        weight_values(&weights),
        scale_values(&weights)
    );

    println!();
    println!("== golden reference ==");
    let golden = reference::golden_france(&bytes)?;
    let golden_text = String::from_utf8_lossy(&golden);
    println!("prompt: {FRANCE_PROMPT:?}");
    println!("TinyModel::step output: {golden_text:?}");
    if golden != FRANCE_ANSWER.as_bytes() {
        return Err(format!(
            "golden France output differs from the known reference: got {golden_text:?}"
        ));
    }

    println!();
    println!("== CPU control path ==");
    let cpu = reference::cpu_france(&weights)?;
    let cpu_text = String::from_utf8_lossy(&cpu);
    println!("local orchestration (tiny_core::math::matvec): {cpu_text:?}");
    if cpu != golden {
        return Err("CPU control path does not match TinyModel::step token-for-token".into());
    }
    println!("CPU control matches TinyModel::step token-for-token");

    println!();
    println!("== packing ==");
    let pack_start = Instant::now();
    let packed = PackedModel::from_weights(&weights)?;
    let pack_time = pack_start.elapsed();
    println!(
        "packed {} layers + logits into flat k x n in {:.3} ms (excluded from accelerator cycles)",
        packed.layers.len(),
        pack_time.as_secs_f64() * 1e3
    );

    println!();
    println!("== parity and exact cycles (sa = 1) ==");
    for line in parity::run(&weights, &packed)? {
        println!("PASS  {line}");
    }

    println!();
    println!("== France with per-row activation quantization ==");
    let compare_start = Instant::now();
    let report = compare::france(&bytes, &weights, &packed)?;
    let compare_wall = compare_start.elapsed();

    if !report.cpu_matches_golden {
        return Err("CPU control path diverged during the lockstep France run".into());
    }

    let accel_text = String::from_utf8_lossy(&report.accel);
    println!("accelerator output: {accel_text:?}");

    match &report.divergence {
        None => {
            println!("RESULT: exact token-for-token match with the CPU/golden reference");
        }
        Some(divergence) => {
            println!("RESULT: FIRST DIVERGENCE (PM fallback decision required)");
            println!(
                "  input position {} (generated index {}): expected token {:?}, got {:?}",
                divergence.input_position,
                divergence.generated_index,
                token_char(divergence.expected_token),
                token_char(divergence.actual_token)
            );
            println!();
            println!("  per-table difference at the divergence step:");
            println!(
                "  {:<8} {:<8} {:>12} {:>12}",
                "layer", "table", "max_abs", "max_rel"
            );
            let mut worst: Option<&compare::TableError> = None;
            for error in &divergence.errors {
                println!(
                    "  {:<8} {:<8} {:>12.6e} {:>12.6e}",
                    error
                        .layer
                        .map(|l| l.to_string())
                        .unwrap_or_else(|| "-".to_string()),
                    error.name,
                    error.max_abs,
                    error.max_rel
                );
                let replace = match worst {
                    None => true,
                    Some(w) => error.max_abs > w.max_abs,
                };
                if replace {
                    worst = Some(error);
                }
            }
            if let Some(worst) = worst {
                println!(
                    "  largest absolute error: table {} (layer {:?}), max_abs={:.6e}, max_rel={:.6e}",
                    worst.name, worst.layer, worst.max_abs, worst.max_rel
                );
            }
            if let Some(logits) = divergence.errors.iter().find(|e| e.name == "logits") {
                println!(
                    "  final logits: max_abs={:.6e}, max_rel={:.6e}",
                    logits.max_abs, logits.max_rel
                );
            }
            println!("  no per-block/QAT fallback attempted");
        }
    }

    println!();
    println!("== accelerator-only counters ==");
    let c = &report.counters;
    let virtual_us = c.total_cycles as f64 * lodolite::CYCLE_NS / 1_000.0;
    println!(
        "cycles: load={} compute={} total={}",
        c.load_cycles, c.compute_cycles, c.total_cycles
    );
    println!(
        "useful MACs: {}; virtual time: {:.3} us at 500 MHz",
        c.useful_macs, virtual_us
    );
    println!(
        "utilization: U-compute={:.2}%, U-total={:.2}%",
        ppm(c.useful_macs, c.compute_cycles * lodolite::MACS_PER_CYCLE),
        ppm(c.useful_macs, c.total_cycles * lodolite::MACS_PER_CYCLE)
    );
    println!(
        "host wall-clock (golden + CPU control + accelerator, lockstep): {:.3} ms",
        compare_wall.as_secs_f64() * 1e3
    );
    println!(
        "host wall-clock (whole M1 harness): {:.3} ms",
        started.elapsed().as_secs_f64() * 1e3
    );

    println!();
    if report.divergence.is_some() {
        println!("M1 exit: divergence reported; stopping for PM review (no fallback).");
    } else {
        println!("M1 exit: France matched token-for-token.");
    }
    Ok(())
}

fn parse_model_path(args: &[String]) -> Result<String, String> {
    let mut model = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                let path = args
                    .get(i + 1)
                    .ok_or_else(|| "--model requires a path".to_string())?;
                model = Some(path.clone());
                i += 2;
            }
            other => return Err(format!("unknown argument {other:?}; try --help")),
        }
    }
    if let Some(path) = model {
        return Ok(path);
    }
    std::env::var("TINY_BIN").map_err(|_| {
        "no model: pass --model <path> or set TINY_BIN (TINY.BIN is never committed)".to_string()
    })
}

fn validate(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() != EXPECTED_BYTES {
        return Err(format!(
            "expected a {EXPECTED_BYTES}-byte TNY2 file, got {} bytes",
            bytes.len()
        ));
    }
    if bytes.len() < 12 || &bytes[..4] != b"TNY2" {
        return Err("missing TNY2 magic".into());
    }
    let d = u16::from_le_bytes([bytes[4], bytes[5]]);
    let l = u16::from_le_bytes([bytes[6], bytes[7]]);
    let h = u16::from_le_bytes([bytes[8], bytes[9]]);
    let hid = u16::from_le_bytes([bytes[10], bytes[11]]);
    if (d as usize, l as usize, h as usize, hid as usize) != (D, L, H, HID) {
        return Err(format!(
            "unexpected dimensions: D={d} L={l} H={h} HID={hid}"
        ));
    }
    Ok(())
}

fn weight_values(weights: &ModelWeights<'_>) -> usize {
    let mut total = weights.emb.rows * weights.emb.cols + weights.pos.rows * weights.pos.cols;
    for layer in &weights.layers {
        for table in [
            &layer.wq, &layer.wk, &layer.wv, &layer.wo, &layer.f1, &layer.f2,
        ] {
            total += table.rows * table.cols;
        }
    }
    total
}

fn scale_values(weights: &ModelWeights<'_>) -> usize {
    let mut total = weights.emb.rows + weights.pos.rows;
    for layer in &weights.layers {
        for table in [
            &layer.wq, &layer.wk, &layer.wv, &layer.wo, &layer.f1, &layer.f2,
        ] {
            total += table.rows;
        }
    }
    total
}

fn token_char(token: usize) -> String {
    if token <= 1 {
        format!("<eos:{token}>")
    } else {
        ((token as u8) + 30).to_string()
    }
}

fn ppm(useful: u64, raw: u64) -> f64 {
    if raw == 0 {
        0.0
    } else {
        useful as f64 / raw as f64 * 100.0
    }
}

fn print_help() {
    println!(
        "tiny-benchmark — Tiny 2.1 M1 harness\n\
         \n\
         Usage:\n\
           cargo run --release -- --model <TINY.BIN>\n\
           TINY_BIN=<TINY.BIN> cargo run --release\n\
         \n\
         --model overrides TINY_BIN. There is no default model path. The model\n\
         file is never committed. See README.md for the required sibling\n\
         checkouts of lodolite and tiny-core."
    );
}
