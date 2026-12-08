//! M3 expanded evaluation over MIT-compatible fact files.
//!
//! The corpus is external and never committed. The parser accepts only the
//! documented `question | question => answer | answer` format and evaluates
//! cases in deterministic chunks. The CPU control path and the accelerator run
//! independently; their outputs are compared afterwards and token divergence is
//! reported as a statistic rather than aborting the evaluation.

use std::collections::HashSet;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use tiny_core::format::ModelWeights;
use tiny_core::CTX;

use lodolite::VirtualNpu;

use crate::batch::{self, CycleRecord, Engine};
use crate::pack::PackedModel;
use crate::profile::Profile;
use crate::reference;
use crate::scenarios::{self, Scenario};

/// Documented total wall-clock budget for one evaluation run.
pub const EVAL_BUDGET_SECS: u64 = 600;

/// One question variant from an external fact line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalCase {
    pub id: String,
    pub question: String,
    pub expected: Vec<String>,
    pub category: String,
    pub source_path: String,
    pub source_line: usize,
    pub variant: usize,
}

/// A parsed corpus plus the paths it came from.
#[derive(Clone, Debug)]
pub struct EvalCorpus {
    pub paths: Vec<String>,
    pub cases: Vec<EvalCase>,
    pub facts: usize,
}

/// A parse error that must be reported as `<path>:<line>: <reason>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalParseError {
    pub path: String,
    pub line: usize,
    pub reason: String,
}

impl EvalParseError {
    fn new(path: &str, line: usize, reason: impl Into<String>) -> Self {
        Self {
            path: path.to_string(),
            line,
            reason: reason.into(),
        }
    }
}

impl fmt::Display for EvalParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.path, self.line, self.reason)
    }
}

impl std::error::Error for EvalParseError {}

/// Evaluation options from the CLI.
#[derive(Clone, Copy, Debug)]
pub struct EvalOptions {
    pub chunk_size: usize,
    pub limit: Option<usize>,
    pub golden_sample: usize,
    pub divergence_limit: usize,
}

/// One evaluated case.
#[derive(Clone, Debug)]
pub struct CaseResult {
    pub id: String,
    pub category: String,
    pub answer: Vec<u8>,
    pub correct: bool,
    pub strict: bool,
    pub token_match: bool,
}

/// One reported accelerator-vs-CPU token divergence.
#[derive(Clone, Debug)]
pub struct TokenDivergence {
    pub id: String,
    pub category: String,
    pub cpu_answer: String,
    pub accel_answer: String,
    pub first_diff: Option<usize>,
}

/// Accelerator cycle totals for the whole evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct CycleTotals {
    pub calls: u64,
    pub load: u64,
    pub compute: u64,
    pub total: u64,
    pub useful: u64,
}

impl CycleTotals {
    fn add(&mut self, records: &[CycleRecord]) {
        for record in records {
            self.calls += 1;
            self.load += record.load;
            self.compute += record.compute;
            self.total += record.total;
            self.useful += record.useful;
        }
    }
}

/// Final or partial evaluation report.
#[derive(Clone, Debug)]
pub struct EvalReport {
    pub paths: Vec<String>,
    pub files: usize,
    pub total_cases: usize,
    pub facts: usize,
    pub evaluated: usize,
    pub limit: Option<usize>,
    pub chunk_size: usize,
    pub golden_sample: usize,
    pub golden_checked: usize,
    pub divergence_limit: usize,
    pub divergences: Vec<TokenDivergence>,
    pub results: Vec<CaseResult>,
    pub cycles: CycleTotals,
    pub partial: Option<String>,
}

impl EvalReport {
    fn correct(&self) -> usize {
        self.results.iter().filter(|result| result.correct).count()
    }

    fn strict_correct(&self) -> usize {
        self.results.iter().filter(|result| result.strict).count()
    }

    fn token_match(&self) -> usize {
        self.results
            .iter()
            .filter(|result| result.token_match)
            .count()
    }

    fn generated_tokens(&self) -> usize {
        self.results.iter().map(|result| result.answer.len()).sum()
    }

    fn print(&self) {
        println!();
        if let Some(reason) = &self.partial {
            println!("== M3 expanded eval — PARTIAL RESULT ==");
            println!("partial: {reason}");
        } else {
            println!("== M3 expanded eval ==");
        }
        println!("corpus (external; not committed to this repository):");
        for path in &self.paths {
            println!("  {path}");
        }
        println!(
            "files: {}; facts: {}; cases parsed: {}; cases evaluated: {}",
            self.files, self.facts, self.total_cases, self.evaluated
        );
        if let Some(limit) = self.limit {
            println!("limit: {limit} case(s)");
        }
        println!(
            "chunk size: {} concurrent cases; golden sample: {} (checked {})",
            self.chunk_size, self.golden_sample, self.golden_checked
        );
        let token_matches = self.token_match();
        let divergences = self.evaluated.saturating_sub(token_matches);
        println!(
            "token match (accelerator vs CPU control): {token_matches}/{}",
            self.evaluated
        );
        if self.evaluated == 0 {
            println!("token divergences: n/a");
        } else {
            let divergence_rate = divergences as f64 / self.evaluated as f64 * 100.0;
            println!(
                "token divergences: {divergences}/{} ({divergence_rate:.2}%)",
                self.evaluated
            );
        }
        if !self.divergences.is_empty() {
            println!(
                "first {} of {} token divergence(s) (accelerator vs CPU; cap --eval-divergences={}):",
                self.divergences.len(),
                divergences,
                self.divergence_limit
            );
            for divergence in &self.divergences {
                println!(
                    "  {} [{}]: first_diff={:?} cpu={:?} accel={:?}",
                    divergence.id,
                    divergence.category,
                    divergence.first_diff,
                    divergence.cpu_answer,
                    divergence.accel_answer
                );
            }
        } else if divergences > 0 {
            println!(
                "first token divergence examples: none printed (--eval-divergences={})",
                self.divergence_limit
            );
        } else {
            println!("first token divergence examples: none");
        }
        println!("generated tokens: {}", self.generated_tokens());

        let correct = self.correct();
        let strict = self.strict_correct();
        if self.evaluated == 0 {
            println!("accuracy (scenarios::is_correct): n/a");
            println!("strict normalized exact (diagnostic): n/a");
        } else {
            let accuracy = correct as f64 / self.evaluated as f64 * 100.0;
            let strict_accuracy = strict as f64 / self.evaluated as f64 * 100.0;
            println!(
                "accuracy (scenarios::is_correct): {correct}/{} ({accuracy:.2}%)",
                self.evaluated
            );
            println!(
                "strict normalized exact (diagnostic): {strict}/{} ({strict_accuracy:.2}%)",
                self.evaluated
            );
        }

        let cycles = &self.cycles;
        let virtual_us = cycles.total as f64 * lodolite::CYCLE_NS / 1_000.0;
        let compute_denom = cycles.compute * lodolite::MACS_PER_CYCLE;
        let total_denom = cycles.total * lodolite::MACS_PER_CYCLE;
        let u_total = if total_denom == 0 {
            0.0
        } else {
            cycles.useful as f64 / total_denom as f64 * 100.0
        };
        println!(
            "accelerator cycles: calls={} load={} compute={} total={} virtual_us={virtual_us:.3} useful_macs={} U-total={u_total:.2}%",
            cycles.calls, cycles.load, cycles.compute, cycles.total, cycles.useful
        );
        if compute_denom == 0 {
            println!("accelerator U-compute: n/a");
        } else {
            println!(
                "accelerator U-compute: {:.2}%",
                cycles.useful as f64 / compute_denom as f64 * 100.0
            );
        }

        println!();
        println!("per-category:");
        println!(
            "  {:<16} {:>6} {:>8} {:>9} {:>8}",
            "category", "cases", "correct", "accuracy", "token"
        );
        let mut rows: Vec<(String, usize, usize, usize)> = Vec::new();
        for result in &self.results {
            if let Some(row) = rows.iter_mut().find(|row| row.0 == result.category) {
                row.1 += 1;
                row.2 += result.correct as usize;
                row.3 += result.token_match as usize;
            } else {
                rows.push((
                    result.category.clone(),
                    1,
                    result.correct as usize,
                    result.token_match as usize,
                ));
            }
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        for (category, cases, correct, token) in rows {
            let accuracy = if cases == 0 {
                0.0
            } else {
                correct as f64 / cases as f64 * 100.0
            };
            println!(
                "  {category:<16} {cases:>6} {correct:>8} {accuracy:>8.2}% {token:>7}/{cases}"
            );
        }

        println!();
        println!("NOTE: the corpus is external MIT data and is not committed to this repository.");
        println!(
            "NOTE: training-set accuracy, not held-out generalisation; the model was trained on these facts."
        );
        if let Some(reason) = &self.partial {
            println!("PARTIAL RESULT: {reason}");
        }
    }
}

struct EvalFailure {
    message: String,
    report: Option<Box<EvalReport>>,
}

impl EvalFailure {
    fn hard(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            report: None,
        }
    }

    fn partial(message: impl Into<String>, report: EvalReport) -> Self {
        Self {
            message: message.into(),
            report: Some(Box::new(report)),
        }
    }
}

/// Parse a single eval text. `path_label` is used for error context and file
/// naming; it does not need to exist on disk.
pub fn parse_eval_text(path_label: &str, text: &str) -> Result<Vec<EvalCase>, EvalParseError> {
    let file = Path::new(path_label)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(path_label)
        .to_string();
    let category = Path::new(path_label)
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or(&file)
        .to_string();

    let mut cases = Vec::new();
    for (index, raw_line) in text.split('\n').enumerate() {
        let line_no = index + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let separator_count = trimmed.matches("=>").count();
        if separator_count == 0 {
            return Err(EvalParseError::new(
                path_label,
                line_no,
                "missing `=>` separator",
            ));
        }
        if separator_count > 1 {
            return Err(EvalParseError::new(
                path_label,
                line_no,
                "multiple `=>` separators",
            ));
        }
        let (question_side, answer_side) = trimmed
            .split_once("=>")
            .expect("separator count checked above");
        let question_side = question_side.trim();
        let answer_side = answer_side.trim();
        if question_side.is_empty() {
            return Err(EvalParseError::new(
                path_label,
                line_no,
                "empty question side",
            ));
        }
        if answer_side.is_empty() {
            return Err(EvalParseError::new(
                path_label,
                line_no,
                "empty answer side",
            ));
        }

        let questions: Vec<String> = question_side
            .split('|')
            .map(|part| part.trim().to_string())
            .collect();
        let answers: Vec<String> = answer_side
            .split('|')
            .map(|part| part.trim().to_string())
            .collect();
        if questions.iter().any(|question| question.is_empty()) {
            return Err(EvalParseError::new(
                path_label,
                line_no,
                "empty question variant",
            ));
        }
        if answers.iter().any(|answer| answer.is_empty()) {
            return Err(EvalParseError::new(
                path_label,
                line_no,
                "empty answer variant",
            ));
        }

        for (variant_index, question) in questions.iter().enumerate() {
            if question.len() > CTX {
                return Err(EvalParseError::new(
                    path_label,
                    line_no,
                    format!("question is {} bytes, exceeds CTX={CTX}", question.len()),
                ));
            }
            let variant = variant_index + 1;
            cases.push(EvalCase {
                id: format!("{file}:{line_no}:q{variant}"),
                question: question.clone(),
                expected: answers.clone(),
                category: category.clone(),
                source_path: path_label.to_string(),
                source_line: line_no,
                variant,
            });
        }
    }
    Ok(cases)
}

fn is_txt_file(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("txt"))
}

fn read_eval_text(path: &str) -> Result<String, EvalParseError> {
    let bytes = std::fs::read(path).map_err(|error| {
        EvalParseError::new(path, 0, format!("failed to read eval file: {error}"))
    })?;
    String::from_utf8(bytes).map_err(|error| {
        let valid_up_to = error.utf8_error().valid_up_to();
        let line = 1 + error.as_bytes()[..valid_up_to]
            .iter()
            .filter(|byte| **byte == b'\n')
            .count();
        EvalParseError::new(path, line, "input is not valid UTF-8")
    })
}

fn count_facts(cases: &[EvalCase]) -> usize {
    let mut facts = HashSet::new();
    for case in cases {
        facts.insert((case.source_path.clone(), case.source_line));
    }
    facts.len()
}

fn corpus_from_cases(paths: Vec<String>, cases: Vec<EvalCase>) -> EvalCorpus {
    let facts = count_facts(&cases);
    EvalCorpus {
        paths,
        cases,
        facts,
    }
}

/// Parse one external `.txt` fact file.
pub fn parse_eval_file(path: &str) -> Result<EvalCorpus, String> {
    if !is_txt_file(Path::new(path)) {
        return Err(format!(
            "eval file {path} is not a .txt file; only MIT .txt facts are accepted"
        ));
    }
    let text = read_eval_text(path).map_err(|error| error.to_string())?;
    let cases = parse_eval_text(path, &text).map_err(|error| error.to_string())?;
    if cases.is_empty() {
        return Err(format!("eval file {path} contains no cases"));
    }
    Ok(corpus_from_cases(vec![path.to_string()], cases))
}

/// Parse direct `.txt` children of a directory, sorted deterministically.
pub fn parse_eval_dir(path: &str) -> Result<EvalCorpus, String> {
    let entries = std::fs::read_dir(path)
        .map_err(|error| format!("failed to read eval directory {path}: {error}"))?;
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry =
            entry.map_err(|error| format!("failed to read eval directory {path}: {error}"))?;
        let file_type = entry.file_type().map_err(|error| {
            format!(
                "failed to inspect eval directory entry {}: {error}",
                entry.path().display()
            )
        })?;
        if !file_type.is_file() {
            continue;
        }
        let file_path = entry.path();
        if is_txt_file(&file_path) {
            files.push(file_path);
        }
    }
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()).then_with(|| a.cmp(b)));
    if files.is_empty() {
        return Err(format!("eval directory {path} contains no .txt files"));
    }

    let mut paths = Vec::with_capacity(files.len());
    let mut cases = Vec::new();
    for file in files {
        let file_path = file.to_string_lossy().to_string();
        let text = read_eval_text(&file_path).map_err(|error| error.to_string())?;
        let file_cases = parse_eval_text(&file_path, &text).map_err(|error| error.to_string())?;
        paths.push(file_path);
        cases.extend(file_cases);
    }
    if cases.is_empty() {
        return Err(format!("eval directory {path} contains no cases"));
    }
    Ok(corpus_from_cases(paths, cases))
}

fn chunk_slices(cases: &[EvalCase], chunk_size: usize) -> Vec<&[EvalCase]> {
    if chunk_size == 0 {
        return Vec::new();
    }
    cases.chunks(chunk_size).collect()
}

fn strict_correct(answer: &str, expected: &[String]) -> bool {
    let normalized = scenarios::normalize(answer);
    if normalized.is_empty() {
        return false;
    }
    expected.iter().any(|candidate| {
        let candidate = scenarios::normalize(candidate);
        !candidate.is_empty() && normalized == candidate
    })
}

fn make_report(
    corpus: &EvalCorpus,
    options: &EvalOptions,
    results: Vec<CaseResult>,
    cycles: CycleTotals,
    golden_checked: usize,
    divergences: Vec<TokenDivergence>,
    partial: Option<String>,
) -> EvalReport {
    let effective_limit = options.limit.map(|limit| limit.min(corpus.cases.len()));
    EvalReport {
        paths: corpus.paths.clone(),
        files: corpus.paths.len(),
        total_cases: corpus.cases.len(),
        facts: corpus.facts,
        evaluated: results.len(),
        limit: effective_limit,
        chunk_size: options.chunk_size,
        golden_sample: options.golden_sample,
        golden_checked,
        divergence_limit: options.divergence_limit,
        divergences,
        results,
        cycles,
        partial,
    }
}

fn budget_exceeded(budget: Option<Duration>, started: Instant) -> bool {
    match budget {
        Some(budget) => started.elapsed() >= budget,
        None => false,
    }
}

fn first_difference(cpu: &[u8], accel: &[u8]) -> Option<usize> {
    for (index, (left, right)) in cpu.iter().zip(accel.iter()).enumerate() {
        if left != right {
            return Some(index);
        }
    }
    if cpu.len() == accel.len() {
        None
    } else {
        Some(cpu.len().min(accel.len()))
    }
}

/// Run evaluation and print the report. A correctness error prints no accuracy
/// report; a budget overrun prints a clearly labelled partial report.
pub fn run_eval(
    bytes: &[u8],
    weights: &ModelWeights<'_>,
    packed: &PackedModel,
    corpus: &EvalCorpus,
    options: EvalOptions,
) -> Result<(), String> {
    match evaluate_corpus(
        bytes,
        weights,
        packed,
        corpus,
        &options,
        Some(Duration::from_secs(EVAL_BUDGET_SECS)),
        true,
    ) {
        Ok(report) => {
            report.print();
            Ok(())
        }
        Err(failure) => {
            if let Some(report) = failure.report {
                report.print();
            }
            Err(failure.message)
        }
    }
}

fn evaluate_corpus(
    bytes: &[u8],
    weights: &ModelWeights<'_>,
    packed: &PackedModel,
    corpus: &EvalCorpus,
    options: &EvalOptions,
    budget: Option<Duration>,
    progress: bool,
) -> Result<EvalReport, EvalFailure> {
    if options.chunk_size == 0 {
        return Err(EvalFailure::hard(
            "eval chunk size must be greater than zero",
        ));
    }
    let planned = options
        .limit
        .map(|limit| limit.min(corpus.cases.len()))
        .unwrap_or(corpus.cases.len());
    if planned == 0 {
        return Err(EvalFailure::hard("no eval cases selected"));
    }
    let cases = &corpus.cases[..planned];
    let chunks = chunk_slices(cases, options.chunk_size);
    let total_chunks = chunks.len();
    let started = Instant::now();
    let mut results = Vec::with_capacity(planned);
    let mut divergences = Vec::new();
    let mut cycles = CycleTotals::default();
    let mut golden_checked = 0_usize;
    let mut npu = VirtualNpu::<16, lodolite::Int8>::new();

    for (chunk_index, chunk) in chunks.into_iter().enumerate() {
        if budget_exceeded(budget, started) {
            let message = format!(
                "10-minute total budget exceeded before chunk {}/{}; partial result",
                chunk_index + 1,
                total_chunks
            );
            return Err(EvalFailure::partial(
                message.clone(),
                make_report(
                    corpus,
                    options,
                    results,
                    cycles,
                    golden_checked,
                    divergences,
                    Some(message),
                ),
            ));
        }

        let first_case = chunk_index * options.chunk_size + 1;
        let last_case = first_case + chunk.len() - 1;
        if progress {
            println!(
                "  eval chunk {}/{}: cases {}..{} ({} cases)",
                chunk_index + 1,
                total_chunks,
                first_case,
                last_case,
                chunk.len()
            );
            let _ = std::io::stdout().flush();
        }

        let remaining = budget.map(|budget| budget.saturating_sub(started.elapsed()));
        if remaining.is_some_and(|remaining| remaining.is_zero()) {
            let message = format!(
                "10-minute total budget exceeded before chunk {}/{}; partial result",
                chunk_index + 1,
                total_chunks
            );
            return Err(EvalFailure::partial(
                message.clone(),
                make_report(
                    corpus,
                    options,
                    results,
                    cycles,
                    golden_checked,
                    divergences,
                    Some(message),
                ),
            ));
        }

        let scenarios: Vec<Scenario> = chunk
            .iter()
            .map(|case| Scenario {
                id: case.id.clone(),
                question: case.question.clone(),
                expected: case.expected.clone(),
                category: Some(case.category.clone()),
            })
            .collect();
        let slots: Vec<usize> = (0..chunk.len()).collect();
        let chunk_started = Instant::now();
        let mut prof = Profile::disabled();
        let mut cpu_engine = Engine::Cpu;
        let mut cpu_records = Vec::new();
        let cpu_result = batch::run_engine(
            &mut cpu_engine,
            weights,
            &slots,
            &scenarios,
            &mut cpu_records,
            &mut prof,
            remaining,
        )
        .map_err(EvalFailure::hard)?;
        if cpu_result.timing.truncated {
            let message = format!(
                "10-minute total budget exceeded during CPU control chunk {}/{}; partial result",
                chunk_index + 1,
                total_chunks
            );
            return Err(EvalFailure::partial(
                message.clone(),
                make_report(
                    corpus,
                    options,
                    results,
                    cycles,
                    golden_checked,
                    divergences,
                    Some(message),
                ),
            ));
        }

        let remaining = budget.map(|budget| budget.saturating_sub(started.elapsed()));
        let mut acc_engine = Engine::Accel {
            packed,
            npu: &mut npu,
        };
        let mut acc_records = Vec::new();
        let acc_result = batch::run_engine(
            &mut acc_engine,
            weights,
            &slots,
            &scenarios,
            &mut acc_records,
            &mut prof,
            remaining,
        )
        .map_err(EvalFailure::hard)?;
        if acc_result.timing.truncated {
            let message = format!(
                "10-minute total budget exceeded during accelerator chunk {}/{}; partial result",
                chunk_index + 1,
                total_chunks
            );
            return Err(EvalFailure::partial(
                message.clone(),
                make_report(
                    corpus,
                    options,
                    results,
                    cycles,
                    golden_checked,
                    divergences,
                    Some(message),
                ),
            ));
        }
        if cpu_result.outputs.len() != chunk.len() || acc_result.outputs.len() != chunk.len() {
            return Err(EvalFailure::hard(format!(
                "internal output count mismatch in chunk {}/{}: CPU {}, accelerator {}, cases {}",
                chunk_index + 1,
                total_chunks,
                cpu_result.outputs.len(),
                acc_result.outputs.len(),
                chunk.len()
            )));
        }

        cycles.add(&acc_records);

        for (local, case) in chunk.iter().enumerate() {
            let global_index = chunk_index * options.chunk_size + local;
            let cpu_answer = &cpu_result.outputs[local];
            if global_index < options.golden_sample {
                let golden =
                    reference::golden_prompt(bytes, &case.question).map_err(EvalFailure::hard)?;
                if golden != *cpu_answer {
                    return Err(EvalFailure::hard(format!(
                        "golden mismatch for case {}: CPU control {:?} != TinyModel::step {:?}",
                        case.id,
                        String::from_utf8_lossy(cpu_answer),
                        String::from_utf8_lossy(&golden)
                    )));
                }
                golden_checked += 1;
            }

            let acc_answer = &acc_result.outputs[local];
            let token_match = cpu_answer == acc_answer;
            if !token_match && divergences.len() < options.divergence_limit {
                divergences.push(TokenDivergence {
                    id: case.id.clone(),
                    category: case.category.clone(),
                    cpu_answer: String::from_utf8_lossy(cpu_answer).to_string(),
                    accel_answer: String::from_utf8_lossy(acc_answer).to_string(),
                    first_diff: first_difference(cpu_answer, acc_answer),
                });
            }
            let answer = acc_answer.clone();
            let answer_text = String::from_utf8_lossy(&answer);
            results.push(CaseResult {
                id: case.id.clone(),
                category: case.category.clone(),
                correct: scenarios::is_correct(&answer_text, &case.expected),
                strict: strict_correct(&answer_text, &case.expected),
                token_match,
                answer,
            });
        }

        if progress {
            println!(
                "    done in {:.0} ms; {}/{} correct so far",
                chunk_started.elapsed().as_secs_f64() * 1e3,
                results.iter().filter(|result| result.correct).count(),
                results.len()
            );
            let _ = std::io::stdout().flush();
        }

        if budget_exceeded(budget, started) {
            let message = format!(
                "10-minute total budget exceeded after chunk {}/{}; partial result",
                chunk_index + 1,
                total_chunks
            );
            return Err(EvalFailure::partial(
                message.clone(),
                make_report(
                    corpus,
                    options,
                    results,
                    cycles,
                    golden_checked,
                    divergences,
                    Some(message),
                ),
            ));
        }
    }

    Ok(make_report(
        corpus,
        options,
        results,
        cycles,
        golden_checked,
        divergences,
        None,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(test_name: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("tiny-eval-test-{}-{test_name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        path
    }

    #[test]
    fn parses_question_variants_and_answers() {
        let sample = "# comment\nwhat is a | what is b => A | B\n\nhow many => 5 | five\n";
        let cases = parse_eval_text("body.txt", sample).expect("parse");
        assert_eq!(cases.len(), 3);
        assert_eq!(cases[0].id, "body.txt:2:q1");
        assert_eq!(cases[1].id, "body.txt:2:q2");
        assert_eq!(cases[0].category, "body");
        assert_eq!(cases[0].expected, vec!["A".to_string(), "B".to_string()]);
        assert_eq!(cases[2].id, "body.txt:4:q1");
    }

    #[test]
    fn skips_comments_and_blank_lines_and_accepts_crlf() {
        let sample = "# comment\r\n\r\nq => a\r\nq2 => b\r\n";
        let cases = parse_eval_text("x.txt", sample).expect("parse");
        assert_eq!(cases.len(), 2);
        assert_eq!(cases[0].id, "x.txt:3:q1");
        assert_eq!(cases[1].id, "x.txt:4:q1");
    }

    #[test]
    fn rejects_malformed_lines_with_path_and_line() {
        let missing = parse_eval_text("facts.txt", "question\n").expect_err("missing separator");
        assert_eq!(missing.to_string(), "facts.txt:1: missing `=>` separator");

        let multiple =
            parse_eval_text("facts.txt", "q => a => b\n").expect_err("multiple separators");
        assert!(multiple
            .to_string()
            .contains("facts.txt:1: multiple `=>` separators"));

        let empty_question =
            parse_eval_text("facts.txt", " | q => a\n").expect_err("empty question");
        assert!(empty_question
            .to_string()
            .contains("empty question variant"));

        let empty_answer = parse_eval_text("facts.txt", "q => \n").expect_err("empty answer");
        assert!(empty_answer.to_string().contains("empty answer side"));
    }

    #[test]
    fn rejects_questions_longer_than_context() {
        let question = "a".repeat(CTX + 1);
        let error = parse_eval_text("facts.txt", &format!("{question} => answer\n"))
            .expect_err("overlong question");
        assert!(error.to_string().contains("exceeds CTX"));
    }

    #[test]
    fn keeps_duplicate_variants_but_ids_are_unique() {
        let cases = parse_eval_text("x.txt", "q | q => a\n").expect("parse");
        assert_eq!(cases.len(), 2);
        assert_ne!(cases[0].id, cases[1].id);
    }

    #[test]
    fn directory_parser_is_non_recursive_and_ignores_tsv() {
        let dir = temp_dir("dir-filter");
        std::fs::write(dir.join("b.txt"), "q => a\n").expect("write b");
        std::fs::write(dir.join("a.TXT"), "q => a\nq2 => b\n").expect("write a");
        std::fs::write(dir.join("ignored.tsv"), "q\ta\n").expect("write tsv");
        std::fs::write(dir.join("ignored.json"), "{}\n").expect("write json");
        std::fs::create_dir_all(dir.join("nested")).expect("nested");
        std::fs::write(dir.join("nested/c.txt"), "q => a\n").expect("write nested");

        let corpus = parse_eval_dir(dir.to_str().expect("utf8 path")).expect("parse dir");
        assert_eq!(corpus.paths.len(), 2);
        assert_eq!(corpus.cases.len(), 3);
        assert_eq!(corpus.facts, 3);
        assert!(corpus.paths[0].ends_with("a.TXT"));
        assert!(corpus.paths[1].ends_with("b.txt"));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn chunks_cover_every_case_in_order() {
        let sample = "q => a\nq2 => a\nq3 => a\nq4 => a\nq5 => a\n";
        let cases = parse_eval_text("x.txt", sample).expect("parse");
        let chunks = chunk_slices(&cases, 2);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].len(), 2);
        assert_eq!(chunks[1].len(), 2);
        assert_eq!(chunks[2].len(), 1);
        assert_eq!(chunks[0][0].id, "x.txt:1:q1");
        assert_eq!(chunks[2][0].id, "x.txt:5:q1");
    }

    #[test]
    fn first_difference_handles_same_prefix_and_length_mismatch() {
        assert_eq!(first_difference(b"abc", b"abc"), None);
        assert_eq!(first_difference(b"abc", b"abd"), Some(2));
        assert_eq!(first_difference(b"abc", b"ab"), Some(2));
        assert_eq!(first_difference(b"ab", b"abc"), Some(2));
    }

    #[test]
    fn strict_equality_differs_from_prefix_rule() {
        let expected = vec!["Paris.".to_string()];
        assert!(strict_correct("Paris.", &expected));
        assert!(!strict_correct("Paris. Extra", &expected));
        assert!(scenarios::is_correct("Paris. Extra", &expected));
    }

    #[test]
    fn chunked_eval_matches_unchunked_if_model_available() {
        let path = match std::env::var("TINY_BIN") {
            Ok(path) => path,
            Err(_) => {
                eprintln!("skipping model-dependent eval test: set TINY_BIN to run it");
                return;
            }
        };
        let bytes =
            std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read TINY_BIN={path}: {e}"));
        let weights = ModelWeights::from_bytes(&bytes).expect("valid TNY2");
        let packed = PackedModel::from_weights(&weights).expect("pack model");
        let cases = vec![
            EvalCase {
                id: "control.txt:1:q1".to_string(),
                question: crate::FRANCE_PROMPT.to_string(),
                expected: vec![crate::FRANCE_ANSWER.to_string(), "Paris.".to_string()],
                category: "control".to_string(),
                source_path: "control.txt".to_string(),
                source_line: 1,
                variant: 1,
            },
            EvalCase {
                id: "control.txt:2:q1".to_string(),
                question: "What is 2 + 2?".to_string(),
                expected: vec!["The answer is 4.".to_string()],
                category: "control".to_string(),
                source_path: "control.txt".to_string(),
                source_line: 2,
                variant: 1,
            },
        ];
        let corpus = EvalCorpus {
            paths: vec!["control.txt".to_string()],
            cases,
            facts: 2,
        };
        let one = EvalOptions {
            chunk_size: 1,
            limit: None,
            golden_sample: 2,
            divergence_limit: 10,
        };
        let two = EvalOptions {
            chunk_size: 2,
            limit: None,
            golden_sample: 2,
            divergence_limit: 10,
        };
        let single = evaluate_corpus(&bytes, &weights, &packed, &corpus, &one, None, false)
            .unwrap_or_else(|failure| panic!("{}", failure.message));
        let batched = evaluate_corpus(&bytes, &weights, &packed, &corpus, &two, None, false)
            .unwrap_or_else(|failure| panic!("{}", failure.message));

        assert_eq!(single.evaluated, 2);
        assert_eq!(batched.evaluated, 2);
        assert_eq!(single.golden_checked, 2);
        assert_eq!(batched.golden_checked, 2);
        for (left, right) in single.results.iter().zip(batched.results.iter()) {
            assert_eq!(left.id, right.id);
            assert_eq!(left.answer, right.answer);
            assert_eq!(left.correct, right.correct);
            assert_eq!(left.strict, right.strict);
            assert_eq!(left.token_match, right.token_match);
        }
        assert_eq!(single.correct(), batched.correct());
        assert_eq!(single.token_match(), batched.token_match());
    }
}
