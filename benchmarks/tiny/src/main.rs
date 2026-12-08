use std::time::{Duration, Instant};

use tiny_core::format::ModelWeights;
use tiny_core::{CTX, D, H, HD, HID, L, VOCAB};

use lodolite::VirtualNpu;

use tiny_benchmark::batch::{self, Engine};
use tiny_benchmark::eval::{self, EvalOptions};
use tiny_benchmark::pack::PackedModel;
use tiny_benchmark::parity;
use tiny_benchmark::profile::{Phase as ProfilePhase, Profile};
use tiny_benchmark::reference;
use tiny_benchmark::report::{self, HostRow, HostSamples};
use tiny_benchmark::scenarios::{self, Scenario};
use tiny_benchmark::{FRANCE_ANSWER, FRANCE_PROMPT};

const EXPECTED_BYTES: usize = 381_808;
const MEASURE_RUNS: usize = 5;
const MAX_SINGLE_RUN: Duration = Duration::from_secs(600);
const PATH_BUDGET: Duration = Duration::from_secs(600);

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

struct Args {
    model: Option<String>,
    scenarios: Option<String>,
    batch: usize,
    eval_dir: Option<String>,
    eval_file: Option<String>,
    eval_chunk: usize,
    eval_limit: Option<usize>,
    eval_golden_sample: usize,
    eval_divergences: usize,
}

fn run() -> Result<(), String> {
    let started = Instant::now();
    let args = parse_args(std::env::args().skip(1).collect())?;

    if args.eval_dir.is_some() || args.eval_file.is_some() {
        return run_eval_mode(&args, started);
    }

    let model_path = resolve_model_path(args.model.clone())?;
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

    let pack_start = Instant::now();
    let packed = PackedModel::from_weights(&weights)?;
    println!(
        "packing: flat k x n tables in {:.3} ms (excluded from accelerator cycles and tail profile)",
        pack_start.elapsed().as_secs_f64() * 1e3
    );

    println!();
    println!("== M1 parity and exact cycle gates ==");
    for line in parity::run(&weights, &packed)? {
        println!("PASS  {line}");
    }

    let (scenario_list, scenario_source) = load_scenarios(&args)?;
    let slots = make_slots(args.batch, scenario_list.len())?;
    let distinct = distinct_indices(&slots);
    println!();
    println!(
        "== scenarios: {} distinct, {} slots (batch {}), source {} ==",
        distinct.len(),
        slots.len(),
        args.batch,
        scenario_source
    );

    println!();
    println!("== golden reference and token-by-token CPU control ==");
    let mut sequential_cpu = vec![Vec::new(); scenario_list.len()];
    for &index in &distinct {
        let scenario = &scenario_list[index];
        let golden = reference::golden_prompt(&bytes, &scenario.question)?;
        let cpu = reference::generate(
            &weights,
            &mut tiny_benchmark::forward::Backend::Cpu,
            &mut tiny_benchmark::forward::State::new(),
            &scenario.question,
        )?;
        if golden != cpu {
            return Err(format!(
                "CPU control path diverged from TinyModel::step on scenario {} before accelerator run",
                scenario.id
            ));
        }
        println!(
            "  {:<22} golden={:?} cpu={:?} MATCH",
            scenario.id,
            String::from_utf8_lossy(&golden),
            String::from_utf8_lossy(&cpu)
        );
        sequential_cpu[index] = cpu;
    }

    println!();
    println!("== batched prefill + lockstep decode: CPU vs accelerator ==");
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();
    let pair_start = Instant::now();
    let pair = batch::run_pair(
        &weights,
        &packed,
        &mut npu,
        &slots,
        &scenario_list,
        Some(PATH_BUDGET),
    )?;
    let pair_wall = pair_start.elapsed();
    println!(
        "  decode steps: {}; M range {}..{}; pair wall-clock {:.3} ms",
        pair.m_history.len(),
        pair.m_history.iter().copied().min().unwrap_or(0),
        pair.m_history.iter().copied().max().unwrap_or(0),
        pair_wall.as_secs_f64() * 1e3
    );
    if pair.truncated {
        return Err(format!(
            "accelerator/CPU correctness run exceeded the {} s budget; reduced run is not accepted",
            PATH_BUDGET.as_secs()
        ));
    }

    // Batched CPU must match token-by-token CPU for every slot.
    let mut cpu_batch_mismatch = None;
    for (slot, output) in pair.cpu_outputs.iter().enumerate() {
        let expected = &sequential_cpu[slots[slot]];
        if output != expected {
            cpu_batch_mismatch = Some(format!(
                "slot {slot} ({}) batched CPU {:?} != token-by-token CPU {:?}",
                scenario_list[slots[slot]].id,
                String::from_utf8_lossy(output),
                String::from_utf8_lossy(expected)
            ));
            break;
        }
    }
    if let Some(message) = cpu_batch_mismatch {
        return Err(message);
    }
    println!(
        "  batched prefill/decode CPU path matches token-by-token CPU for all {} slots",
        slots.len()
    );

    // Accelerator must match CPU token-for-token.
    let mut acc_mismatch = None;
    for (slot, output) in pair.acc_outputs.iter().enumerate() {
        if output != &pair.cpu_outputs[slot] {
            acc_mismatch = Some(format!("slot {slot} accelerator tokens differ from CPU"));
            break;
        }
    }

    report::print_accelerator_table(&pair.metrics.records);
    println!();
    report::print_cycle_assertions(&pair.metrics);
    println!(
        "  accelerator-vs-CPU logits when tokens match: max_abs={:.6e}, rel_l2={:.6e}",
        pair.max_abs, pair.rel_l2
    );
    println!(
        "  diagnostic (sensitive to near-zero values): max_rel={:.6e}",
        pair.max_rel
    );

    if let Some(divergence) = &pair.divergence {
        println!();
        println!("RESULT: FIRST TOKEN DIVERGENCE (stopping for PM review; no fallback)");
        println!(
            "  scenario {} slot {}: generated index {}, input position {}, M={}",
            divergence.scenario_id,
            divergence.slot,
            divergence.generated_index,
            divergence.input_position,
            divergence.m
        );
        println!(
            "  expected token {:?} ({}), got {:?} ({}); score max_abs={:.6e}, rel_l2={:.6e}",
            token_char(divergence.expected_token),
            divergence.expected_token,
            token_char(divergence.actual_token),
            divergence.actual_token,
            divergence.max_abs,
            divergence.rel_l2
        );
        println!(
            "  diagnostic (sensitive to near-zero values): max_rel={:.6e}",
            divergence.max_rel
        );
        let total_s = started.elapsed().as_secs_f64();
        println!(
            "  host wall-clock before divergence: {:.3} ms; whole process {:.3} ms",
            pair_wall.as_secs_f64() * 1e3,
            total_s * 1e3
        );
        return Err(format!(
            "token divergence on scenario {} slot {} at generated index {}",
            divergence.scenario_id, divergence.slot, divergence.generated_index
        ));
    }
    if let Some(message) = acc_mismatch {
        return Err(message);
    }
    println!(
        "  RESULT: accelerator matches CPU token-for-token on all {} slots",
        slots.len()
    );

    // Accuracy is credited once per distinct scenario.
    let mut correct = 0_usize;
    for &index in &distinct {
        let slot = slots.iter().position(|&s| s == index).unwrap();
        let answer = String::from_utf8_lossy(&pair.acc_outputs[slot]).to_string();
        let ok = scenarios::is_correct(&answer, &scenario_list[index].expected);
        if ok {
            correct += 1;
        }
        println!(
            "  accuracy {:<22} {} answer={:?}",
            scenario_list[index].id,
            if ok { "PASS" } else { "MISS" },
            answer
        );
    }
    let accuracy = format!("{correct}/{}", distinct.len());
    let match_label = format!("{}/{}", slots.len(), slots.len());

    println!();
    println!("== host-measured runs (simulator time included) ==");
    println!(
        "  warm-up: the CPU/accelerator correctness pass above; batch 1/22 use {} measured runs, batch 128 uses one labelled run unless a median fits the budget",
        MEASURE_RUNS
    );
    let measured_runs = if args.batch == 128 { 1 } else { MEASURE_RUNS };
    let mut samples = HostSamples::default();
    for run_index in 0..measured_runs {
        let mut records = Vec::new();
        let mut prof = Profile::disabled();
        let mut engine = Engine::Accel {
            packed: &packed,
            npu: &mut npu,
        };
        let result = batch::run_engine(
            &mut engine,
            &weights,
            &slots,
            &scenario_list,
            &mut records,
            &mut prof,
            Some(MAX_SINGLE_RUN),
        )?;
        if result.timing.truncated {
            samples.truncated = true;
            println!(
                "  run {} truncated at the {} s budget; labelled as a reduced run",
                run_index + 1,
                MAX_SINGLE_RUN.as_secs()
            );
        }
        for (slot, output) in result.outputs.iter().enumerate() {
            if output != &pair.acc_outputs[slot] {
                return Err(format!(
                    "measured run {} slot {slot} produced different tokens than the correctness pass",
                    run_index + 1
                ));
            }
        }
        let decode_s = result.timing.decode_s;
        let per_seq: Vec<f64> = result
            .outputs
            .iter()
            .map(|o| {
                if decode_s > 0.0 {
                    o.len() as f64 / decode_s
                } else {
                    0.0
                }
            })
            .collect();
        samples.push(
            result.timing.total_s,
            result.timing.prefill_s,
            decode_s,
            result.timing.ttft_s,
            result.timing.generated,
            &per_seq,
        );
        println!(
            "  run {}: total {:.3} ms, TTFT {:.3} ms, decode {:.3} ms, {} tokens, {:.1} tok/s",
            run_index + 1,
            result.timing.total_s * 1e3,
            result.timing.ttft_s * 1e3,
            decode_s * 1e3,
            result.timing.generated,
            if decode_s > 0.0 {
                result.timing.generated as f64 / decode_s
            } else {
                0.0
            }
        );
    }
    let note = if samples.truncated {
        "single labelled reduced run (10 min budget)"
    } else if measured_runs == 1 {
        "single labelled run"
    } else {
        "median of 5 after warm-up"
    };
    let host_rows = [HostRow {
        label: match args.batch {
            1 => "batch 1",
            22 => "batch 22",
            _ => "batch 128",
        },
        samples: &samples,
        tokens: samples.generated.first().copied().unwrap_or(0),
        token_match: &match_label,
        accuracy: &accuracy,
        note,
    }];
    report::print_host_table(&host_rows);

    println!();
    let profile_slots: Vec<usize> = if scenario_list.len() > 22 {
        (0..22).collect()
    } else {
        (0..scenario_list.len()).collect()
    };
    println!(
        "== CPU-path tail profile ({} scenarios; tracing off; packing excluded) ==",
        profile_slots.len()
    );
    let mut profiles = Vec::new();
    for _ in 0..MEASURE_RUNS {
        let mut prof = Profile::enabled();
        let outputs = batch::run_cpu_profile(&weights, &profile_slots, &scenario_list, &mut prof)?;
        for (slot, output) in outputs.iter().enumerate() {
            let expected = &sequential_cpu[profile_slots[slot]];
            if output != expected {
                return Err(format!(
                    "tail-profile CPU run changed the output of scenario {}",
                    scenario_list[profile_slots[slot]].id
                ));
            }
        }
        profiles.push(prof);
    }
    let profile = Profile::median(profiles);
    let total_ms = profile.total_ns() as f64 / 1e6;
    println!("  median over {} CPU-path runs:", MEASURE_RUNS);
    for (label, phase) in [
        ("linear", ProfilePhase::Linear),
        ("attention", ProfilePhase::Attention),
        ("norm/softmax", ProfilePhase::NormSoftmax),
        ("other", ProfilePhase::Other),
    ] {
        let ns = match phase {
            ProfilePhase::Linear => profile.linear_ns,
            ProfilePhase::Attention => profile.attention_ns,
            ProfilePhase::NormSoftmax => profile.norm_softmax_ns,
            ProfilePhase::Other => profile.other_ns,
        };
        println!(
            "  {:<12} {:>10.3} ms {:>7.2}%",
            label,
            ns as f64 / 1e6,
            profile.fraction(phase) * 100.0
        );
    }
    println!("  total {:.3} ms", total_ms);
    let linear_fraction = profile.fraction(ProfilePhase::Linear);
    let tail_fraction = 1.0 - linear_fraction;
    let amdahl = if tail_fraction > 0.0 {
        1.0 / tail_fraction
    } else {
        f64::INFINITY
    };
    println!(
        "  Amdahl bound (CPU path): linear={:.2}%, tail={:.2}%, maximum end-to-end speed-up if all linear host time went to zero: {:.3}x",
        linear_fraction * 100.0,
        tail_fraction * 100.0,
        amdahl
    );
    println!("  Note: this is a host-wall bound, not a virtual cycle count; the two domains are not added.");

    println!();
    println!(
        "== M2 summary: batch {}, {} slots, token match {}, accuracy {}, divergence none ==",
        args.batch,
        slots.len(),
        match_label,
        accuracy
    );
    println!(
        "whole-process wall-clock (including load, packing, golden, CPU, simulator, profile): {:.3} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    println!("M2 exit: all executed gates passed.");
    Ok(())
}

fn run_eval_mode(args: &Args, started: Instant) -> Result<(), String> {
    let corpus = match (&args.eval_dir, &args.eval_file) {
        (Some(path), None) => eval::parse_eval_dir(path)?,
        (None, Some(path)) => eval::parse_eval_file(path)?,
        _ => return Err("eval mode requires exactly one of --eval-dir or --eval-file".to_string()),
    };
    println!(
        "eval corpus: {} file(s), {} fact(s), {} case(s)",
        corpus.paths.len(),
        corpus.facts,
        corpus.cases.len()
    );

    let model_path = resolve_model_path(args.model.clone())?;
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

    let pack_start = Instant::now();
    let packed = PackedModel::from_weights(&weights)?;
    println!(
        "packing: flat k x n tables in {:.3} ms (excluded from accelerator cycles)",
        pack_start.elapsed().as_secs_f64() * 1e3
    );

    println!();
    println!("== M1 parity and exact cycle gates ==");
    for line in parity::run(&weights, &packed)? {
        println!("PASS  {line}");
    }

    let options = EvalOptions {
        chunk_size: args.eval_chunk,
        limit: args.eval_limit,
        golden_sample: args.eval_golden_sample,
        divergence_limit: args.eval_divergences,
    };
    println!();
    println!("== M3 expanded eval progress ==");
    println!(
        "budget: {} s total; chunk size: {} concurrent cases; golden sample: {}; divergence examples: {}",
        eval::EVAL_BUDGET_SECS,
        args.eval_chunk,
        args.eval_golden_sample,
        args.eval_divergences
    );
    eval::run_eval(&bytes, &weights, &packed, &corpus, options)?;

    println!();
    println!(
        "whole-process wall-clock (load, packing, golden, CPU, simulator): {:.3} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}

fn parse_args(args: Vec<String>) -> Result<Args, String> {
    let mut model = None;
    let mut scenarios = None;
    let mut batch = 1_usize;
    let mut batch_given = false;
    let mut eval_dir = None;
    let mut eval_file = None;
    let mut eval_chunk = 32_usize;
    let mut eval_limit = None;
    let mut eval_golden_sample = 22_usize;
    let mut eval_divergences = 10_usize;
    let mut eval_option_given = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            "--model" => {
                model = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "--model requires a path".to_string())?
                        .clone(),
                );
                i += 2;
            }
            "--scenarios" => {
                scenarios = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "--scenarios requires a path".to_string())?
                        .clone(),
                );
                i += 2;
            }
            "--batch" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--batch requires 1, 22, or 128".to_string())?;
                batch = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --batch value {value:?}"))?;
                batch_given = true;
                i += 2;
            }
            "--eval-dir" => {
                eval_dir = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "--eval-dir requires a path".to_string())?
                        .clone(),
                );
                eval_option_given = true;
                i += 2;
            }
            "--eval-file" => {
                eval_file = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "--eval-file requires a path".to_string())?
                        .clone(),
                );
                eval_option_given = true;
                i += 2;
            }
            "--eval-chunk" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--eval-chunk requires a positive integer".to_string())?;
                eval_chunk = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --eval-chunk value {value:?}"))?;
                if eval_chunk == 0 {
                    return Err("--eval-chunk must be greater than zero".to_string());
                }
                eval_option_given = true;
                i += 2;
            }
            "--eval-limit" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--eval-limit requires a positive integer".to_string())?;
                let limit = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --eval-limit value {value:?}"))?;
                if limit == 0 {
                    return Err("--eval-limit must be greater than zero".to_string());
                }
                eval_limit = Some(limit);
                eval_option_given = true;
                i += 2;
            }
            "--eval-golden-sample" => {
                let value = args.get(i + 1).ok_or_else(|| {
                    "--eval-golden-sample requires a non-negative integer".to_string()
                })?;
                eval_golden_sample = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --eval-golden-sample value {value:?}"))?;
                eval_option_given = true;
                i += 2;
            }
            "--eval-divergences" => {
                let value = args.get(i + 1).ok_or_else(|| {
                    "--eval-divergences requires a non-negative integer".to_string()
                })?;
                eval_divergences = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --eval-divergences value {value:?}"))?;
                eval_option_given = true;
                i += 2;
            }
            other => return Err(format!("unknown argument {other:?}; try --help")),
        }
    }

    let eval_mode = eval_dir.is_some() || eval_file.is_some();
    if eval_dir.is_some() && eval_file.is_some() {
        return Err("--eval-dir and --eval-file are mutually exclusive".to_string());
    }
    if eval_mode && scenarios.is_some() {
        return Err("eval mode cannot be combined with --scenarios".to_string());
    }
    if eval_mode && batch_given {
        return Err("--batch cannot be used in eval mode".to_string());
    }
    if !eval_mode && eval_option_given {
        return Err(
            "--eval-chunk, --eval-limit, and --eval-golden-sample require --eval-dir or --eval-file"
                .to_string(),
        );
    }
    if !eval_mode && !matches!(batch, 1 | 22 | 128) {
        return Err(format!("--batch must be 1, 22, or 128 (got {batch})"));
    }
    Ok(Args {
        model,
        scenarios,
        batch,
        eval_dir,
        eval_file,
        eval_chunk,
        eval_limit,
        eval_golden_sample,
        eval_divergences,
    })
}

fn resolve_model_path(arg: Option<String>) -> Result<String, String> {
    if let Some(path) = arg {
        return Ok(path);
    }
    std::env::var("TINY_BIN").map_err(|_| {
        "no model: pass --model <path> or set TINY_BIN (TINY.BIN is never committed)".to_string()
    })
}

fn load_scenarios(args: &Args) -> Result<(Vec<Scenario>, String), String> {
    if let Some(path) = &args.scenarios {
        let parsed = scenarios::parse_file(path)?;
        if args.batch == 22 && parsed.len() != 22 {
            return Err(format!(
                "--batch 22 expects the 22-scenario file, but {path} contains {} scenarios",
                parsed.len()
            ));
        }
        return Ok((parsed, path.clone()));
    }
    if args.batch != 1 {
        return Err(format!(
            "--batch {} requires --scenarios <path> (no scenario data is committed)",
            args.batch
        ));
    }
    Ok((
        vec![Scenario {
            id: "capital-france".to_string(),
            question: FRANCE_PROMPT.to_string(),
            expected: vec![FRANCE_ANSWER.to_string(), "Paris.".to_string()],
            category: Some("countries".to_string()),
        }],
        "built-in France fallback".to_string(),
    ))
}

fn make_slots(batch: usize, scenario_count: usize) -> Result<Vec<usize>, String> {
    match batch {
        1 => Ok(vec![0]),
        22 => Ok((0..scenario_count).collect()),
        128 => {
            if scenario_count == 0 {
                return Err("cannot build batch 128 from an empty scenario set".to_string());
            }
            Ok((0..128).map(|i| i % scenario_count).collect())
        }
        _ => Err(format!("unsupported batch {batch}")),
    }
}

fn distinct_indices(slots: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    for &slot in slots {
        if !out.contains(&slot) {
            out.push(slot);
        }
    }
    out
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

fn token_char(token: usize) -> String {
    if token <= 1 {
        format!("<eos:{token}>")
    } else {
        ((token as u8) + 30).to_string()
    }
}

fn print_help() {
    println!(
        "tiny-benchmark — Tiny 2.1 M2 harness and M3 expanded eval\n\
         \n\
         Usage:\n\
           cargo run --release -- --model <TINY.BIN> [--scenarios <scenarios.json>] [--batch 1|22|128]\n\
           cargo run --release -- --model <TINY.BIN> --eval-dir <facts dir> [--eval-chunk 32] [--eval-limit N] [--eval-golden-sample 22]\n\
           cargo run --release -- --model <TINY.BIN> --eval-file <facts.txt> [--eval-chunk 32] [--eval-limit N] [--eval-golden-sample 22]\n\
           TINY_BIN=<TINY.BIN> cargo run --release\n\
         \n\
         --model overrides TINY_BIN. There is no default model path.\n\
         --batch 1 without --scenarios runs the built-in France scenario.\n\
         --batch 22 requires --scenarios and runs all entries in file order.\n\
         --batch 128 maps slot i to scenario i % N and is a single labelled run.\n\
         \n\
         M3 expanded eval:\n\
         --eval-dir reads direct .txt children only (case-insensitive, non-recursive).\n\
         --eval-file reads one .txt file. .tsv and other formats are rejected.\n\
         --eval-chunk sets concurrent cases per chunk (default 32).\n\
         --eval-limit evaluates only the first N cases for a smoke run.\n\
         --eval-golden-sample checks the first N cases against TinyModel::step (default 22; 0 disables).\n\
         --eval-divergences caps printed accelerator-vs-CPU token divergence examples (default 10).\n\
         Eval mode is mutually exclusive with --scenarios and --batch. The total wall-clock budget is 10 minutes; an overrun prints a labelled partial result and exits non-zero.\n\
         Eval reports training-set accuracy, not held-out generalisation. The model and corpus are never committed."
    );
}
