#!/usr/bin/env node
// Raw-ABI smoke test for the committed browser WASM.
//
//   TINY_BIN=/path/to/TINY.BIN node web/smoke.mjs
//
// No npm dependencies. This validates the same exports the page uses, including
// the static-buffer copy path, the streaming state machine, and every required
// microbenchmark tuple.

import { readFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const wasmPath = join(here, "lodolite_web.wasm");
const modelPath = process.env.TINY_BIN || "/Users/jarad/git/tiny-rs-livive-net/dos/TINY.BIN";

const MODEL_BYTES = 381808;
const FRANCE = "What is the capital of France?";

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function fmt(n) {
  return Number(n).toLocaleString("en-US");
}

function main() {
  assert(existsSync(wasmPath), `missing ${wasmPath}; run web/build.sh`);
  assert(existsSync(modelPath), `missing model ${modelPath}; set TINY_BIN`);

  const wasm = readFileSync(wasmPath);
  const model = readFileSync(modelPath);
  console.log(`wasm: ${fmt(wasm.length)} bytes (${wasmPath})`);
  console.log(`model: ${fmt(model.length)} bytes (${modelPath})`);
  assert(model.length === MODEL_BYTES, `model is ${model.length} bytes, expected ${MODEL_BYTES}`);

  const instance = new WebAssembly.Instance(new WebAssembly.Module(wasm), {});
  const e = instance.exports;
  const memory = e.memory;

  const view = (ptr, len) => new Uint8Array(memory.buffer, ptr, len);
  const stats = () => new Float64Array(memory.buffer, e.lodolite_stats_ptr(), 8);
  const bench = () => new Float64Array(memory.buffer, e.lodolite_bench_stats_ptr(), 8);

  assert(e.lodolite_model_cap() === MODEL_BYTES, "unexpected model cap");
  assert(e.lodolite_input_cap() === 96, "unexpected prompt cap");

  // Bad model rejection.
  view(e.lodolite_model_ptr(), 4).set([0, 1, 2, 3]);
  assert(e.lodolite_load(MODEL_BYTES - 1) === -1, "short model should fail with -1");
  assert(e.lodolite_load(MODEL_BYTES) === -2, "bad magic should fail with -2");

  // Real model.
  view(e.lodolite_model_ptr(), model.length).set(model);
  const load = e.lodolite_load(model.length);
  assert(load === 0, `lodolite_load returned ${load} (error ${e.lodolite_last_error()})`);
  console.log("load: accepted 381,808-byte TNY2");

  // France, streaming one step per call.
  const prompt = Buffer.from(FRANCE, "ascii");
  view(e.lodolite_input_ptr(), prompt.length).set(prompt);
  assert(e.lodolite_begin(prompt.length) === 0, "lodolite_begin failed");
  let out = "";
  let steps = 0;
  let promptSteps = 0;
  for (;;) {
    const rc = e.lodolite_next();
    steps += 1;
    if (rc === 0) break;
    assert(rc > 0, `step error ${rc}`);
    if (rc === 1) {
      promptSteps += 1;
      continue;
    }
    out += String.fromCharCode(rc);
    assert(steps < 1000, "runaway generation");
  }
  assert(out === "The capital of France is Paris.", `France output was ${JSON.stringify(out)}`);

  const st = Array.from(stats());
  const [loadC, computeC, totalC, useful, generated] = st;
  assert(loadC === 109182, `load cycles ${loadC}`);
  assert(computeC === 2749824, `compute cycles ${computeC}`);
  assert(totalC === 2859006, `total cycles ${totalC}`);
  assert(useful === 21909312, `useful MACs ${useful}`);
  assert(generated === 31, `generated ${generated}`);
  assert(promptSteps === prompt.length, `prompt steps ${promptSteps} != ${prompt.length}`);
  const uComp = (useful / (computeC * 256)) * 100;
  const uTotal = (useful / (totalC * 256)) * 100;
  assert(Math.abs(uComp - 3.11) < 0.01, `U-compute ${uComp}`);
  assert(Math.abs(uTotal - 2.99) < 0.01, `U-total ${uTotal}`);
  console.log(`France: ${JSON.stringify(out)}`);
  console.log(`  steps=${steps} prompt=${promptSteps} generated=${generated}`);
  console.log(`  load=${fmt(loadC)} compute=${fmt(computeC)} total=${fmt(totalC)}`);
  console.log(`  virtual=${(totalC * 0.002).toFixed(3)} µs macs=${fmt(useful)} U=${uComp.toFixed(2)}%/${uTotal.toFixed(2)}%`);

  // Required microbenchmarks.
  const gemm = (mode, m, n, k) => {
    assert(e.lodolite_bench_gemm(mode, m, n, k) === 0, "gemm bench failed");
    return Array.from(bench());
  };
  const conv = (mode, h, w) => {
    assert(e.lodolite_bench_conv(mode, h, w) === 0, "conv bench failed");
    return Array.from(bench());
  };
  const check = (label, got, want) => {
    const tuple = got.slice(0, 4);
    assert(tuple.every((v, i) => v === want[i]), `${label}: got ${tuple} want ${want}`);
    console.log(`  ${label.padEnd(22)} load/compute/total/useful = ${tuple.map(fmt).join("/")} checksum=${fmt(got[4])}`);
  };

  console.log("benchmarks:");
  check("shadowed 16^3", gemm(2, 16, 16, 16), [16, 47, 63, 4096]);
  check("shadowed 32^3", gemm(2, 32, 32, 32), [19, 252, 271, 32768]);
  check("shadowed 128^3", gemm(2, 128, 128, 128), [79, 10176, 10255, 2097152]);
  check("tiled conv 64x64", conv(0, 64, 64), [16, 11327, 11343, 34596]);

  // Optional comparisons.
  check("tiled 32^3", gemm(0, 32, 32, 32), [64, 376, 440, 32768]);
  check("streamed 32^3", gemm(1, 32, 32, 32), [64, 252, 316, 32768]);
  check("streamed conv 64x64", conv(1, 64, 64), [16, 3875, 3891, 34596]);

  // Deterministic checksum across repeated calls.
  const a = gemm(2, 32, 32, 32);
  const b = gemm(2, 32, 32, 32);
  assert(a[4] === b[4], "checksum changed between identical runs");

  console.log(`wasm memory: ${fmt(memory.buffer.byteLength)} bytes`);
  console.log("smoke: OK");
}

try {
  main();
} catch (error) {
  console.error(`smoke: FAILED: ${error.message}`);
  process.exit(1);
}
