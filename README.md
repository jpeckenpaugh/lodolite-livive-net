<p align="center">
  <a href="https://www.livive.net/">
    <img src="docs/assets/livive-banner.png" alt="Livive — interactive portfolio of games, AI/ML, vision, language, and dev tools" width="100%">
  </a>
</p>

# lodolite-livive-net

A deterministic, zero-allocation `#![no_std]` Rust simulator of a weight-stationary
systolic NPU. Parameterize array edges from 4×4 to 64×64 and INT2 through INT16
arithmetic, then inspect every wavefront, stall, and MAC in the browser.

[![CI](https://github.com/jpeckenpaugh/lodolite-livive-net/actions/workflows/ci.yml/badge.svg)](https://github.com/jpeckenpaugh/lodolite-livive-net/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-lodolite.livive.net-blue.svg)](https://lodolite.livive.net/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

**▶ [Try it in the browser](https://lodolite.livive.net/)** — run Tiny 2.1, GEMM
and convolution microbenchmarks, and scaled array/precision tiles on committed WebAssembly.

<p align="center">
  <a href="https://lodolite.livive.net/">
    <img src="docs/assets/lodolite-npu.jpg" alt="Lodolite 16x16 INT8 weight-stationary systolic array NPU" width="100%">
  </a>
</p>
<p align="center"><sub><a href="https://lodolite.livive.net/">Run the live simulator</a> · <a href="https://www.livive.net/p/lodolite-livive-net/">Livive project page</a></sub></p>

## What it is

- **Cycle-accurate, pure state machine.** Every clock edge is a deterministic
  state transition — the same weights and inputs always produce the same cycles,
  wavefronts, and utilization numbers.
- **`no_std` and allocation-free.** Zero dependencies, no heap, no OS, and
  `#![forbid(unsafe_code)]`; the core builds for native and `wasm32` targets.
- **Scalable v3 arrays.** Default 16×16 INT8 at 500 MHz (256 MACs/cycle,
  0.256 TOPS), with parameterized edges of 4, 8, 16, 32, and 64 and INT2,
  Ternary, INT4, INT8, and INT16 precision modes.
- **Multiple dataflows.** Tiled, M-streaming, shadowed-weight, and mesh /
  data-parallel schedulers for GEMM and 3×3 valid convolution, with per-run
  load, compute, stall, useful-MAC, and utilization counters.
- **Verified end to end.** Bit-exact and scaling suites, streaming/shadow/mesh
  integration tests, four benchmark harnesses, and a Tiny 2.1 evaluation that
  runs in the browser through a raw WASM module.

## Quick start

```sh
cargo test                    # unit, integration, and doc tests
cargo test --release          # optimized test suite
cargo fmt --check             # formatting
cargo clippy --all-targets -- -D warnings
```

Run the browser demo locally:

```sh
make serve                    # serves http://localhost:8000/
```

Other entry points:

```sh
make help                     # list every target
make bench                    # workload, streaming, shadow, and mesh tables
make web-check                # verify the committed WASM is byte-identical
make check                    # test + lint + web-check
```

## Documentation

| Doc | Contents |
| --- | --- |
| [Architecture & benchmarks](docs/ARCHITECTURE.md) | public constants, systolic dataflow, scheduler generations, benchmark tables |
| [Concept](docs/concept.md) | original design record and motivation |
| [Design decisions](docs/DECISIONS.md) | authoritative implementation contract and PM rulings |
| [Scaling & precision](docs/SOW-SCALING.md) | parameterized dimensions and INT2–INT16 modes |
| [Web demo](docs/WEB_DEMO.md) | static/WASM architecture, panels, build and deploy contract |
| [Tiny 2.1 benchmark](docs/TINY_BENCHMARK.md) | benchmark plan and evaluation contract |
| [Benchmark results](docs/TINY_BENCHMARK_RESULTS.md) | measured cycles, utilization, and scenario results |
| [Expanded evaluation](docs/M3_EXPANDED_EVAL.md) | M3 fact-evaluation set and acceptance criteria |
| [Project log](docs/PM_LOG.md) | chronological decisions and implementation history |

## Project layout

```
src/                      no_std NPU core: array, MAC, schedulers, precision, mesh
benches/                  workload, streaming, shadow, and mesh Criterion benches
benchmarks/tiny/          Tiny 2.1 benchmark crate and scenario runner
web/                      browser demo assets, WASM crate, and committed binary
docs/                     architecture, contracts, benchmark results, and images
config/                   default run configuration
docker/                   reproducible build environment
tests/                    bit-exact, scaling, streaming, shadow, and mesh suites
lodalite-sql-livive-net/  SQL/analytics companion (git submodule)
```

## License

MIT © 2026 Jarad Peckenpaugh. See [LICENSE](LICENSE).

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/lodolite-livive-net)](https://getaiatlas.com/projects/jpeckenpaugh/lodolite-livive-net)
