# lodolite browser demo

Static page: root `index.html` plus `web/lodolite.css`, `web/lodolite.js`, and
the committed raw WASM `web/lodolite_web.wasm`.

The page has no build step at request time and no npm dependency. `TINY.BIN`
and `scenarios.json` are bundled under `web/data/` and fetched same-origin, so
the demo works offline.

## Build

```sh
./web/build.sh          # build, optional wasm-opt, copy, report size + SHA-256
./web/build.sh --check  # rebuild and fail unless byte-identical
```

The build uses a documented sibling checkout:

- `lodolite`: `../..` (this repository)
- `tiny-benchmark`: `../../benchmarks/tiny`
- `tiny-core`: `../../../xbox-hv/tiny-rs/tiny-core`

`web/wasm` is a standalone crate (`[workspace]` of its own) with
`crate-type = ["cdylib"]` and plain `extern "C"` exports. It does not use
`wasm-bindgen`, and the host copies model/prompt bytes into static exported
buffers.

## Pinned build record

| Item | Value |
|---|---|
| Target | `wasm32-unknown-unknown` |
| Rust | `rustc 1.99.1 (58cf8f9c3 2026-10-13)` |
| `wasm-opt` | `wasm-opt version 133` (`-Oz --all-features`) |
| Committed WASM size | 61,605 bytes |
| Committed WASM SHA-256 | `7796a027e83aeea07082ad04061a5a5b742f14a8c3dbd9de768c811c79b1e924` |
| `web/wasm/src/lib.rs` SHA-256 | `cebf35cb4cf24825ab74f7dc5210ae00b6a07a5cb453f93e13a7a333b873be75` |
| `web/wasm/Cargo.toml` SHA-256 | `b357dfdfedc5315d0c080dc9c536eec84c7f9337e680cfbe241eb187590a501c` |

`web/build.sh --check` passed on this machine after the committed artifact was
written. Elsewhere, byte equality depends on the same Rust and Binaryen
versions; behavioral agreement is the fallback expectation.

## ABI

Stats are a fixed `f64` array. Recreate typed-array views after any call that
may grow memory (`lodolite_load`, `lodolite_begin`, `lodolite_next`,
benchmarks).

Tiny stats: `[load, compute, total cycles, useful MACs, generated tokens, phase,
error code, output length]`.

Bench stats: `[load, compute, total cycles, useful MACs, checksum, error code,
mode, reserved]`.

Scaled-tile stats (after `lodolite_run_scaled_gemm`):
`[load, compute, total cycles, useful MACs, packed weight bytes, MACs/cycle,
U-total %, U-compute %]`. Element and accumulator registers remain integer; the
array edge and precision are selected with `lodolite_set_dim` and
`lodolite_set_precision`.

Key exports:

```text
lodolite_model_ptr        lodolite_model_cap
lodolite_input_ptr        lodolite_input_cap
lodolite_load             lodolite_begin
lodolite_next             lodolite_output_ptr/len
lodolite_stats_ptr        lodolite_bench_stats_ptr
lodolite_bench_gemm       lodolite_bench_conv
lodolite_set_dim          lodolite_get_dim
lodolite_set_precision    lodolite_get_precision
lodolite_run_scaled_gemm  lodolite_weight_bytes_loaded
lodolite_last_error       lodolite_reset
```

Errors are negative return codes or `stats[6]`; the page maps them to readable
messages. The model is validated for exact size, `TNY2` magic and dimensions
before parsing, so bad files are reported instead of trapping.

## Verification

```sh
# Native ABI/unit checks, including France totals and bench tuples.
cd web/wasm
TINY_BIN=/path/to/TINY.BIN cargo test --release -- --test-threads=1

# Committed-WASM smoke test without a browser.
cd ../..
TINY_BIN=/path/to/TINY.BIN node web/smoke.mjs

# Static page. Open http://localhost:8000/ and check the browser console.
python3 -m http.server 8000
```

Expected France output: `The capital of France is Paris.`
Expected M1 token-by-token totals: 2,859,006 total cycles, 5,718.012 virtual µs,
21,909,312 useful MACs, U-compute 3.11%, U-total 2.99%.

Required benchmark tuples (load/compute/total/useful):

- shadowed GEMM 16³: 16 / 47 / 63 / 4,096
- shadowed GEMM 32³: 19 / 252 / 271 / 32,768
- shadowed GEMM 128³: 79 / 10,176 / 10,255 / 2,097,152
- tiled conv 64×64: 16 / 11,327 / 11,343 / 34,596

Optional comparisons: tiled GEMM 32³ `64/376/440/32,768`, streamed GEMM 32³
`64/252/316/32,768`, streamed conv 64×64 `16/3,875/3,891/34,596`.

## Data and licence

`TINY.BIN` and `scenarios.json` are committed under `web/data/` for offline
reproducibility. The Tiny 2.1 model data carries its own ODbL / CC BY-SA terms; see
<https://github.com/jpeckenpaugh/tiny-rs-livive-net>. lodolite code is MIT.
