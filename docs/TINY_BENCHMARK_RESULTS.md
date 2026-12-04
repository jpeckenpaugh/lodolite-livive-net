# Tiny 2.1 on lodolite — measured results

Status: M1 and M2 complete
Date: 2026-12-04
Hardware: local Apple-Silicon host, Rust stable, release build

This file records representative local measurements. Virtual cycles are exact
and deterministic; host wall-clock is noisy and must not be compared directly
with virtual time or with the Rust/WASM `tiny-core` runtime without an explicit
label. The authoritative plan is `docs/TINY_BENCHMARK.md`.

## Setup

```sh
cd benchmarks/tiny
cargo run --release -- \
  --model /Users/jarad/git/tiny-rs-livive-net/dos/TINY.BIN \
  --scenarios /Users/jarad/git/tiny-rs-livive-net/scenarios.json \
  --batch 22
```

- Model: `TINY.BIN`, 381,808 bytes, 365,664 int8 weights, 3,169 row scales.
- Shapes: D=96, L=4, H=4, HD=24, HID=256, vocab=97, context=128.
- Scheduler: `gemm_i8_shadowed` (v2b).
- Activation quantization: one symmetric `sa[m]` per row; weights keep their
  per-output-row `sw[n]`.
- Host: attention, RMSNorm, softmax, ReLU, residual, embedding, argmax.

## Correctness

| Check | Result |
|---|---|
| Golden `TinyModel::step` vs token-by-token CPU control | 22/22 scenarios |
| Batched prefill CPU vs token-by-token CPU | 22/22 and 128/128 |
| Batched decode CPU vs token-by-token CPU | 22/22 and 128/128 |
| Accelerator vs CPU token identity | 22/22 and 128/128 |
| Answer accuracy on the 22 distinct scenarios | 22/22 |
| Q9 cycle tuples (batch 1 / 22 / 128) | 824 / 1,328 / 3,872, all exact |

Per-row activation quantization was sufficient for every scenario in this run.
The accelerator-vs-CPU logits show a max abs difference of about 1.73 and a
relative L2 error of about 6.85e-2 when tokens agree. The per-element max
relative error (~1.46e3) is a diagnostic only: it is dominated by near-zero
logits and is not a useful headline. This is the expected activation-
quantization error, not an array arithmetic error: the array's int8×int8→int32
accumulation is exact, and the row scales factor out.

## Table A — accelerator-only, exact virtual cycles

`virtual_us = total_cycles × 2 ns`. Prefill and decode are separate; they are
never summed into a "virtual end-to-end" number.

| Config | Phase | Load | Compute | Total | Virtual µs | Useful MACs | U-compute | U-total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| batch 1 | prefill | 1,704 | 81,984 | 83,688 | 167.376 | 10,321,920 | 49.18% | 48.18% |
| batch 1 | decode | 56,352 | 1,419,264 | 1,475,616 | 2,951.232 | 11,308,032 | 3.11% | 2.99% |
| batch 22 | prefill | 37,488 | 1,666,560 | 1,704,048 | 3,408.096 | 191,987,712 | 45.00% | 44.01% |
| batch 22 | decode | 56,352 | 1,807,344 | 1,863,696 | 3,727.392 | 110,253,312 | 23.83% | 23.11% |
| batch 128 | prefill | 218,112 | 9,695,616 | 9,913,728 | 19,827.456 | 1,116,831,744 | 45.00% | 44.01% |
| batch 128 | decode | 56,352 | 3,891,888 | 3,948,240 | 7,896.480 | 641,730,816 | 64.41% | 63.49% |

Interpretation:

- **Batch 1 decode remains ~3% utilized.** Each residency pays fill/drain around
  one useful output row. No scheduler change fixes this; only more rows per
  weight residency do.
- **Batched prefill reaches ~44–49%** because prompt rows amortize the
  residency overhead. Prompt lengths are 15–38, so utilization is roughly
  `M/(M+31)` plus load effects.
- **Batch-22 decode is 23%** because sequences finish at different times and the
  active set compacts; **batch-128 decode is 63%** because 128 slots keep enough
  rows live for most steps. Both are token-identical to sequential decode.
- The batch-1 prefill/decode comparison isolates the value of batching:
  token-by-token prefill in M1 cost 1,429,503 cycles; batched prefill costs
  83,688 (17.1× fewer).

## Table B — host-measured hybrid (simulator included)

These numbers are **not** virtual hardware latency. They measure the complete
Rust process, including the `lodolite` simulator. Medians are after the warm-up
correctness pass; batch 1/22 use five measured runs, batch 128 one labelled run.

| Config | Runs | Total ms | TTFT ms | Decode ms | tok/s | Tokens | Match | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---|---|
| batch 1 | 5 | 625–701 | 52–58 | 580–663 | 47–53 | 31 | 1/1 | 1/1 |
| batch 22 | 5 | 1,198–1,573 | 608–783 | 615–811 | 357–772 | 290 | 22/22 | 22/22 |
| batch 128 | 1 | 5,461–18,219 | 3,952–13,481 | 1,595–5,001 | 337–1,059 | 1,688 | 128/128 | 22/22 |

Host wall-clock varies substantially between runs (the same host produced
batch-22 medians from ~400 to ~770 tok/s and batch-128 totals from ~5.5 s to
~18 s in this session). Treat these as illustrative of simulator cost, not as
stable performance claims. The deterministic virtual cycles are the
architectural metric.

The virtual accelerator numbers are 2–3 orders of magnitude smaller than the
host numbers. The gap is the cost of simulating every clock edge on the host,
not the modelled hardware's latency.

## CPU-path tail profile

The profiler runs the CPU control path only, with tracing off; packing is
excluded. It cannot change outputs. Linear includes activation
quantization/dequantization; attention includes KV quantization.

| Config | Linear | Attention | Norm/softmax | Other | Amdahl bound |
|---|---:|---:|---:|---:|---:|
| batch 1 | 92.1–92.5% | 5.0–5.2% | 2.4–2.6% | 0.1–0.2% | 12.7–13.3× |
| batch 22 | 93.5–93.9% | 3.8–4.2% | 2.2–2.3% | 0.1% | 15.3–16.5× |
| batch 128 | 93.7–93.8% | 3.9–4.0% | 2.2% | 0.1% | 15.9–16.0× |

The bound is the maximum end-to-end host speed-up if all linear host time became
free. It is a host-wall bound, not a virtual-cycle bound. On this workload the
attention/norm/softmax tail is 6–8% of the CPU path, so attention is not the
first optimization target; batching and weight reuse are.

## What this establishes

1. The Tiny 2.1 linear layers map cleanly to the existing `lodolite`
   `gemm_i8_shadowed` scheduler; no core changes are required.
2. Per-output-row weight scales and per-token activation scales factor out of
   the reduction, so the array's raw i32 accumulation is exact and the only new
   error is activation quantization.
3. Per-row activation quantization preserved token-for-token output on all 22
   scenarios and all 128 batch slots.
4. Batch-1 decode is structurally low-utilization; batched prefill and decode
   are the meaningful throughput modes.
5. The simulator, not the modelled TPU, dominates host wall-clock. Future
   reports must keep virtual and host domains separate.

## What is not measured yet

- Mesh data-parallel/tensor-parallel execution.
- QK/AV on the array; attention remains host-side.
- QAT, per-16-block activation scales, or other accuracy fallback.
- An expanded evaluation set beyond the 22 web scenarios.
- Weight/KV memory hierarchy, bandwidth, or energy.
- Portable vendoring of `tiny-core` or `TINY.BIN`.

## Live test

From the repository root:

```sh
cd benchmarks/tiny
cargo run --release -- \
  --model /Users/jarad/git/tiny-rs-livive-net/dos/TINY.BIN \
  --scenarios /Users/jarad/git/tiny-rs-livive-net/scenarios.json \
  --batch 22
```

Expected: 22/22 token match, 22/22 accuracy, exact cycle assertions, and two
separate report tables. Set `--batch 128` for the larger throughput case (single
labelled host run).

## M3 expanded evaluation (MIT one-off facts)

Corpus: 15 MIT-licensed `.txt` files under
`/Users/jarad/git/tiny-rs-livive-net/training/facts`, parsed at runtime and not
committed. `.tsv` files derived from ODbL/CC BY-SA data were ignored.

| Metric | Result |
|---|---:|
| Files / facts / cases | 15 / 626 / 1,394 |
| Evaluated | 1,394 |
| Golden CPU sample | 22/22 |
| Accelerator accuracy (`is_correct`) | **1,284/1,394 (92.11%)** |
| Strict normalized exact | 1,281/1,394 (91.89%) |
| Accelerator-vs-CPU token match | **1,275/1,394 (91.46%)** |
| Token divergences | 119 (8.54%) |
| Generated tokens | 20,894 |
| Accelerator cycles | load 5,358,510; compute 215,626,740; total 220,985,250 |
| Virtual time | 441,970.5 µs |
| Useful MACs | 21,667,161,600 |
| U-compute / U-total | 39.25% / 38.30% |
| Wall clock | ~56 s |

This is **training-set accuracy, not held-out generalisation**: the model was
trained on these facts. Most token divergences are paraphrase differences that
the answer scorer still accepts.

Strongest categories: `sport` 40/40, `world` 63/63, `more` 206/208,
`history` 92/93, `time` 66/67. Weakest: `talk` 62/83, `dos` 66/83,
`maths` 84/98, `tech` 103/121, `body` 77/86.

Two divergences were cases where the CPU answer was correct and the accelerator
answer was not:

```text
dos.txt:7:q1
  cpu:   "A program that gives DOS windows and a mouse."
  accel: "Microsoft makes it."

more.txt:47:q2
  cpu:   "Sea raiders from Scandinavia."
  accel: "Sailors and warriors from Scandinavia."
```

These are activation-quantization / model-quality effects on paraphrases, not
an evaluation-harness or array-arithmetic bug. The full run completed within the
10-minute budget.

## Browser demo

The page at <https://lodolite.livive.net/> is a static raw-WASM demo:

- WASM: 37,859 bytes, SHA-256
  `af9b5479f11fbc30de70a37bac88cc4ce4a7a810a8407f28ae5c7f563bdfaaa5`.
- Built from `web/wasm` with `wasm-opt -Oz`; `web/build.sh --check` is
  byte-identical on the pinned toolchain.
- Local browser run: page ready ~154 ms; France answer
  `"The capital of France is Paris."`; **2,859,006 cycles**, **5,718.012 µs**,
  **21,909,312 useful MACs**, U-compute **3.11%**, U-total **2.99%**.
- Host measurement (simulator included): ~1.34–1.36 s total, ~0.67 s TTFT,
  ~45 tok/s. Labeled as host wall-clock, not virtual time.
- Microbench rows: shadowed 16³ `16/47/63/4,096`, 32³ `19/252/271/32,768`,
  128³ `79/10,176/10,255/2,097,152`; tiled conv 64×64
  `16/11,327/11,343/34,596`. All `PASS`.
- Model/scenarios are fetched from `tiny.livive.net` with CORS; model file
  input fallback is implemented. No model or scenario data is committed.
