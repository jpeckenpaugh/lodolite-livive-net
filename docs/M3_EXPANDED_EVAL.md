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

## 6. Interrogation rulings (2026-12-04)

**Q1 — chunking.** Add `--eval-chunk N`, default `32`, independent of
`--batch`. It bounds concurrent cases/KV caches, not total tokens. Reject
`--batch` in eval mode.

**Q2 — token match.** Use `batch::run_pair` for every chunk so accelerator output
is compared token-for-token with the CPU control path for every case. No
sampling by default. An optional `--eval-token-sample N` may be added only if a
run proves too slow, and must be labelled.

**Q3 — accuracy.** Headline is `scenarios::is_correct`; also print strict
normalized exact equality as a secondary diagnostic. Do not hide the prefix
semantics.

**Q4 — output.** Print a separate `M3 expanded eval` block with per-category
rows and an aggregate. Console only; no JSON/CSV. Include corpus paths, file and
case counts, chunk size, correct/N, accuracy, token-match count, generated
tokens, and an accelerator cycle summary.

**Q5 — performance.** Default is the full MIT corpus (`--eval-dir`); provide
`--eval-limit N` for smoke runs. Print per-chunk progress. Use a documented
10-minute total budget; if exceeded, print a clearly labelled partial result and
exit non-zero. Do not silently truncate.

**Q6 — malformed lines.** First malformed line aborts with
`<path>:<line>: <reason>`. Require exactly one `=>`; trim; reject empty
question/answer variants; skip blank lines and lines whose first non-space
character is `#`; accept CRLF; keep duplicate question variants.

**Q7 — labels.** Category is the `.txt` file stem. Case ID is
`<file>:<line>:q<variant>`; report per-category counts and accuracy.

**Q8 — CLI.** `--eval-dir` and `--eval-file` are mutually exclusive with each
other and with `--scenarios`; `--eval-file` is a single path. `--eval-dir` reads
direct `.txt` children only (case-insensitive extension), non-recursively;
ignore `.tsv` and other formats.

**Q9 — golden control.** Run `reference::golden_prompt` on the first
`--eval-golden-sample` cases (default 22); a CPU-vs-golden mismatch is a hard
error before accuracy is reported. Use CPU control for the token-match
comparison on all cases.

**Q10 — edge cases.** Empty/unreadable/non-UTF8 corpus, missing path, and
questions longer than `CTX` are hard errors with path/line context.
`--eval-limit N` supports smoke runs.

## 7. Amendment after first full-corpus run (2026-12-04)

The first M3a full-corpus run stopped on a genuine accelerator-vs-CPU token
difference on a new fact (`body.txt:5:q2`): the CPU chose `"We hear with our
ears."` and the accelerator chose `"Our ears."`. Both are acceptable under the
answer scorer, but the strict token-identity gate aborted the evaluation.

PM ruling:

- In **eval mode**, an accelerator-vs-CPU token divergence is a **reported
  statistic**, not a fatal gate. Evaluate the CPU control path and the
  accelerator independently per chunk (or use a tolerant lockstep variant),
  compare outputs afterwards, count matches, and report the first few
  divergences.
- The accelerator output is scored with `scenarios::is_correct`; token-match
  count is reported alongside accuracy.
- CPU-vs-`TinyModel::step` golden agreement on the configured sample remains a
  hard error before reporting accuracy.
- The existing M2 scenario/batch modes keep their strict token-identity gate.
- No numerical tolerance is added inside a forward pass; only the evaluation
  reporting policy changes.

## 8. Result (2026-12-04)

Full MIT corpus run (15 files, 626 facts, 1,394 cases) completed in ~56 s:

- golden sample: 22/22;
- accuracy: 1,284/1,394 (92.11%);
- strict normalized exact: 1,281/1,394 (91.89%);
- accelerator-vs-CPU token match: 1,275/1,394 (91.46%);
- 119 divergences, mostly accepted paraphrases; two cases where the accelerator
  answer was wrong and the CPU answer was right.

Label this **training-set accuracy**, not generalisation. See
`docs/TINY_BENCHMARK_RESULTS.md` for details.
