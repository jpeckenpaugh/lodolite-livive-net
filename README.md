[![Livive](docs/assets/livive-banner.png)](https://www.livive.net/)

# lodolite-livive-net

Deterministic, zero-allocation (`#![no_std]`) Rust simulation of a weight-stationary systolic NPU clocked at 500 MHz. The default array is 16 × 16 INT8 (256 MACs/cycle, 0.256 TOPS), and v3 adds parameterized edge lengths (4, 8, 16, 32, 64) and INT2/Ternary/INT4/INT8/INT16 precision modes. Built as a transparent, cycle-accurate state machine to inspect wavefronts, pipeline utilization, and quantization behavior.

- **Zero dependencies**, forbids `unsafe`, and every clock edge is a pure state transition.
- **Live web demo:** [lodolite.livive.net](https://lodolite.livive.net/)

<p align="center">
  <img src="docs/assets/lodolite-npu.jpg" alt="Lodolite 16x16 INT8 Weight-Stationary Systolic Array NPU" width="24%" />
  <img src="docs/assets/lodolite-ekc-cube.jpg" alt="Lodolite AI - Empirical Knowledge Compilation" width="24%" />
  <img src="docs/assets/lodolite-lightcone.jpg" alt="Lodolite Wavefront Lightcone" width="24%" />
  <img src="docs/assets/lodolite-knowledge-execution.jpg" alt="Lodolite Knowledge Execution" width="24%" />
</p>

## Quickstart

```sh
# Build the no_std library
cargo build

# Run all tests and benchmarks
cargo test --workspace --all-targets

# Format & lint
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings

# Verify portable no_std WASM target
cargo build --target wasm32-unknown-unknown
```

### Make targets & configuration

Run settings are stored in [`config/default.toml`](config/default.toml) and can be overridden on the command line:

```sh
make help          # list all targets
make check         # test + lint + web-check
make bench         # run all four benchmark harnesses
make serve         # serve the web demo at http://localhost:8000/
```

### Docker

```sh
docker compose -f docker/compose.yaml build
```

## Documentation

- [Architecture & Benchmarks](docs/ARCHITECTURE.md) — Public constants, systolic array dataflow, and benchmark tables
- [Concept](docs/concept.md) — Design concept and background
- [Design Decisions](docs/DECISIONS.md) — Architectural decision log
- [Scaling & Precision](docs/SOW-SCALING.md) — Parameterized dimensions and integer precision modes
- [Tiny Benchmark](docs/TINY_BENCHMARK.md) & [Results](docs/TINY_BENCHMARK_RESULTS.md) — Tiny 2.1 evaluation
- [Web Demo](docs/WEB_DEMO.md) — Browser WASM demo guide

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/lodolite-livive-net)](https://getaiatlas.com/projects/jpeckenpaugh/lodolite-livive-net)
