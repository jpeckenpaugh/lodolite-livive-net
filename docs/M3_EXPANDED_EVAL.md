# M3 — expanded evaluation set (PM contract)

Status: authorised 2026-12-04
Owner: project manager
Related: `docs/TINY_BENCHMARK.md`, `docs/TINY_BENCHMARK_RESULTS.md`

## 1. Objective

Extend `benchmarks/tiny` beyond the 22 web scenarios with a repeatable
evaluation mode over a larger, **MIT-compatible** question/answer corpus, while
keeping model and corpus data external.

The goal is a credibility check for the M1/M2 result, not a new model or a
training run.

## 2. Data policy

- Use only the MIT-licensed one-off fact files under
  `/Users/jarad/git/tiny-rs-livive-net/training/facts/*.txt`.
- Do **not** use `geo2.tsv`, `geo3.tsv`, or `elements.tsv` (ODbL / CC BY-SA).
- Do not copy the corpus into this repository.
- The benchmark takes `--eval-dir <path>` or `--eval-file <path>`.
- `.txt` format: `# comment`, `question | question => answer | answer`.
  Each question variant becomes a case; every answer is acceptable.

## 3. Behaviour

Add an evaluation mode alongside the existing scenario/batch modes:

```sh
cargo run --release -- \
  --model /path/to/TINY.BIN \
  --eval-dir /path/to/training/facts
```

- Parse `.txt` files only; ignore `.tsv` and other formats.
- Skip comments and blank lines; reject malformed lines with file/line context.
- Report total cases, token-for-token match against the CPU/golden path for a
  configurable sample (default all if practical), and normalized answer
  accuracy.
- Use the existing `scenarios::is_correct` normalisation/acceptable-answer rule.
- Evaluate in deterministic chunks to bound KV-cache memory. Chunk size is a
  CLI option or a fixed documented value; order must be deterministic.
- Keep the accelerator path used for results; optionally report the CPU/golden
  baseline for comparison.
- The output must state the corpus path(s), number of cases, and that the data
  is not committed.

## 4. Acceptance

1. `--eval-dir` and `--eval-file` parse the MIT `.txt` facts and ignore `.tsv`.
2. A malformed line reports file and line and exits non-zero.
3. Evaluation reports N cases, correct/N accuracy, and token match where run.
4. Chunked evaluation produces the same answers as unchunked for a small
   control set.
5. The 22-scenario/batch modes are unchanged.
6. Root tests, Clippy, and the four core benches pass.
7. No corpus or model data is committed.
8. A representative run on the MIT-only fact set is recorded in the results
   document, with the accuracy caveat that the model was trained on these facts
   and the set is not held out.

## 5. Notes

The facts are training data, not a held-out benchmark. The result should be
labeled **training-set accuracy**, not generalisation accuracy. A held-out set
would require new generated paraphrases and is out of scope for M3.
