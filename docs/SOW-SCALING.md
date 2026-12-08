# Statement of Work: Scaling Array Dimensions & Integer Precision Modes

**Repository:** `lodolite-livive-net`  
**Status:** Accepted — committed (`49f3e1a`) and deployed  

## 1. Objective
Extend `lodolite-livive-net` from a fixed `16 × 16` `INT8` systolic array simulator to support:
1. **Parameterized array dimensions** (`const DIM: usize`) across `4 × 4`, `8 × 8`, `16 × 16`, `32 × 32`, and `64 × 64`.
2. **Integer precision modes** (`INT2`, `Ternary`, `INT4`, `INT8`, and `INT16`), while preserving `#![no_std]` zero-allocation guarantees. The default remains `16 × 16` INT8.

---

## 2. Scope of Work

### Phase 1: Parameterized Array Dimensions (`const DIM: usize`)
- Refactor `VirtualNpu`, `Mesh`, and `scheduler` to be generic over `const DIM: usize = 16` (keeping `16 × 16` as the default).
- Derive `LOAD_CYCLES = DIM as u64` and `COMPUTE_CYCLES = (3 * DIM - 1) as u64` from `DIM` instead of hardcoded `16` and `47`. The `3 * DIM - 1` form includes the output-pin stage mandated by `docs/DECISIONS.md` §3; the original `2 * DIM - 1` text here was a drafting error. Streamed compute remains `M + 2 * DIM - 1`.
- Add parameterized test suites verifying cycle-accurate wavefronts, tiling, and `Mesh` execution at `DIM ∈ {4, 8, 16, 32, 64}`.

### Phase 2: Integer Precision Modes
- Extend `src/mac.rs` and precision configuration to support:
  - **`INT16`** (`[-32768, 32767]`, 2 bytes per element, `i64` accumulator)
  - **`INT8`** (`[-128, 127]`, baseline)
  - **`INT4`** (`[-8, 7]`, 2 weights packed per byte)
  - **`TERNARY`** (`{-1, 0, +1}`, 2-bit packing, multiplier-free conditional add/sub/skip)
  - **`INT2`** (`[-2, 1]`, 2-bit packing)
- `INT16` and `INT2` were added during implementation beyond the original
  INT4/Ternary scope; they are accepted as part of this work.
- Keep integer accumulation: `i32` for INT2/Ternary/INT4/INT8 and `i64` for INT16.
- Model weight-load bandwidth savings for packed sub-INT8 modes and add tests comparing cycle counts and numerical parity against naive reference implementations.

---

## 3. Out of Scope
- Floating-point MACs (`FP8`, `BF16`, `FP16`, `FP32`)
- RTL/Verilog generation or hardware synthesis
- Benchmarking against external simulators or physical NPUs

---

## 4. Acceptance Criteria
- `cargo fmt --check` passes
- `cargo clippy --workspace --all-targets -- -D warnings` passes
- `cargo test --workspace --all-targets` passes across all tested `DIM` sizes and precision modes
- `cargo build --target wasm32-unknown-unknown` builds cleanly (`#![no_std]`)

## 5. Verification record (2026-12-08)

All criteria met on the working tree:

- `cargo fmt --check`, Clippy (`-D warnings`), and the full test suite pass
  (**135 tests**: 26 lib, 25 bit-exact, 16 mesh, 15 scaling, 26 shadow,
  27 streaming, plus the doc test).
- Native and `wasm32-unknown-unknown` builds pass; `web/build.sh --check`
  reports a byte-identical committed WASM (61,605 B).
- `make check` passes end to end.
- `tests/scaling.rs` exercises every precision at `DIM ∈ {4, 8, 16, 32, 64}`
  through tiled, streamed, and shadowed GEMM plus tiled/streamed convolution,
  asserting bit-exact output, exact cycle tuples, useful MACs, and packed
  weight bytes. Mesh parity is covered at non-default dimensions.
- The browser demo exposes array-size and precision selectors plus a scaled
  single-tile run wired to the new WASM ABI.

Committed as `49f3e1a` and pushed to `main`. GitHub Pages serves the new
scaled controls; the live WASM matches the committed artifact
(SHA-256 `7796a027…b1e924`). Remaining: a human browser pass. No known blockers.
