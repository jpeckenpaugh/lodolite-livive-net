"use strict";

(() => {
  const MODEL_URL = "web/data/TINY.BIN";
  const SCENARIOS_URL = "web/data/scenarios.json";
  const WASM_URL = "web/lodolite_web.wasm";
  const MODEL_BYTES = 381808;
  const PROMPT_CAP = 96;
  const CTX = 128;

  const FRANCE = {
    id: "capital-france",
    category: "countries",
    question: "What is the capital of France?",
    expected: ["The capital of France is Paris.", "Paris."],
  };

  const $ = (id) => document.getElementById(id);

  const S = {
    exports: null,
    memory: null,
    modelLoaded: false,
    modelSource: "",
    scenarios: [],
    running: false,
    stop: false,
    startAt: 0,
    firstCharAt: 0,
    lastCharAt: 0,
    benchResults: new Map(),
    benchBusy: false,
  };

  const intFmt = new Intl.NumberFormat("en-US");
  const usFmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 });
  const msFmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

  function log(message) {
    const el = $("log");
    const line = `[${new Date().toLocaleTimeString()}] ${message}`;
    el.textContent += `${line}\n`;
    const lines = el.textContent.split("\n");
    if (lines.length > 240) el.textContent = lines.slice(-220).join("\n");
    el.scrollTop = el.scrollHeight;
  }

  function setPill(id, text, cls = "") {
    const el = $(id);
    el.textContent = text;
    el.className = `pill ${cls}`.trim();
  }

  function u8(ptr, len) {
    // Recreate every time: lodolite_load/packing can grow memory and detach
    // previously created views.
    return new Uint8Array(S.memory.buffer, ptr, len);
  }

  function stats() {
    return new Float64Array(S.memory.buffer, S.exports.lodolite_stats_ptr(), 8);
  }

  function benchStats() {
    return new Float64Array(S.memory.buffer, S.exports.lodolite_bench_stats_ptr(), 8);
  }

  const PRECISION_NAMES = ["INT2", "Ternary", "INT4", "INT8", "INT16"];

  function runScaledTile() {
    if (!S.exports || S.benchBusy || S.running) return;
    const dim = Number($("scaled-dim").value);
    const precision = Number($("scaled-precision").value);
    if (S.exports.lodolite_set_dim(dim) !== 0
      || S.exports.lodolite_set_precision(precision) !== 0) {
      $("scaled-note").textContent = "Unsupported array size or precision.";
      return;
    }
    const rc = S.exports.lodolite_run_scaled_gemm(dim, dim, dim);
    if (rc !== 0) {
      $("scaled-note").textContent = `Scaled benchmark failed with code ${rc}.`;
      return;
    }
    const st = benchStats();
    const weightBytes = S.exports.lodolite_weight_bytes_loaded();
    const name = PRECISION_NAMES[precision] || `precision ${precision}`;
    $("scaled-note").textContent =
      `${dim} × ${dim} ${name} edge cube: load ${fmtInt(st[0])} · compute ${fmtInt(st[1])}`
      + ` · total ${fmtInt(st[2])} cycles (${fmtUsFromCycles(st[2])})`
      + ` · useful ${fmtInt(st[3])} MACs · packed weights ${fmtInt(weightBytes)} B`
      + ` · U-compute ${st[7].toFixed(2)}% · U-total ${st[6].toFixed(2)}%`;
    log(`scaled ${dim}x${dim} ${name}: ${fmtInt(st[2])} cycles, ${fmtInt(weightBytes)} weight bytes`);
  }

  function fmtInt(n) {
    return Number.isFinite(n) ? intFmt.format(Math.round(n)) : "—";
  }

  function fmtUsFromCycles(cycles) {
    return `${usFmt.format(cycles * 0.002)} µs`;
  }

  function fmtMs(ms) {
    return `${msFmt.format(ms)} ms`;
  }

  function fmtWall(ms) {
    if (ms < 0.1) return "<0.1 ms";
    return ms < 1 ? `${(ms * 1000).toFixed(0)} µs` : fmtMs(ms);
  }

  // Tiny and legacy microbenchmark rows run on the default 16x16 array.
  // Scaled-tile rows read utilization from the WASM stats array instead.
  function pct(useful, cycles) {
    if (!cycles) return "—";
    return `${((useful / (cycles * 256)) * 100).toFixed(2)}%`;
  }

  function codeMessage(code) {
    switch (code) {
      case 1: return "Model must be exactly 381,808 bytes.";
      case 2: return "Model magic or dimensions are not TNY2 / 96x4x4x256.";
      case 3: return "TNY2 parser rejected the model.";
      case 4: return "Packing the model tables failed.";
      case 5: return "Load a model before running Tiny 2.1.";
      case 6: return "Prompt exceeds the 96-byte cap.";
      case 7: return "Model step failed (position or token out of bounds).";
      case 10: return "Unsupported benchmark shape.";
      default: return `Unknown error ${code}.`;
    }
  }

  function setModelError(message, warn = false) {
    const el = $("model-error");
    el.hidden = false;
    el.className = `notice${warn ? " warn" : ""}`;
    el.textContent = message;
  }

  function clearModelError() {
    const el = $("model-error");
    el.hidden = true;
    el.textContent = "";
    el.className = "notice";
  }

  function setRunState(label, cls) {
    const el = $("run-state");
    el.textContent = label;
    el.className = `state ${cls}`.trim();
  }

  function setProgress(percent, label) {
    const clamped = Math.max(0, Math.min(100, percent));
    $("progress-bar").style.width = `${clamped}%`;
    const bar = $("progress-bar").parentElement;
    bar.setAttribute("aria-valuenow", String(Math.round(clamped)));
    $("progress-label").textContent = label;
  }

  function setRunningUi(running) {
    $("run").disabled = running || !S.modelLoaded;
    $("stop").disabled = !running;
    $("scenario").disabled = running || S.scenarios.length === 0;
    $("prompt").disabled = running;
    $("bench-run").disabled = running || !S.exports;
    $("scaled-run").disabled = running || !S.exports;
  }

  async function instantiateWasm() {
    let instance;
    try {
      const res = await fetch(WASM_URL, { cache: "no-cache" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      ({ instance } = await WebAssembly.instantiateStreaming(res, {}));
    } catch (streamError) {
      log(`streaming instantiate failed (${streamError}); retrying with bytes`);
      const res = await fetch(WASM_URL, { cache: "no-cache" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const bytes = await res.arrayBuffer();
      ({ instance } = await WebAssembly.instantiate(bytes, {}));
    }
    S.exports = instance.exports;
    S.memory = S.exports.memory;
    const required = [
      "lodolite_model_ptr",
      "lodolite_model_cap",
      "lodolite_input_ptr",
      "lodolite_input_cap",
      "lodolite_load",
      "lodolite_begin",
      "lodolite_next",
      "lodolite_output_ptr",
      "lodolite_output_len",
      "lodolite_stats_ptr",
      "lodolite_bench_stats_ptr",
      "lodolite_bench_gemm",
      "lodolite_bench_conv",
      "lodolite_set_dim",
      "lodolite_get_dim",
      "lodolite_set_precision",
      "lodolite_get_precision",
      "lodolite_weight_bytes_loaded",
      "lodolite_run_scaled_gemm",
      "lodolite_last_error",
    ];
    for (const name of required) {
      if (!(name in S.exports)) throw new Error(`missing WASM export ${name}`);
    }
    if (S.exports.lodolite_model_cap() !== MODEL_BYTES) {
      throw new Error(`unexpected model cap ${S.exports.lodolite_model_cap()}`);
    }
    setPill("wasm-status", "wasm: ready", "ok");
    setPill("build-status", "raw wasm32", "");
    log(`wasm ready; model cap ${MODEL_BYTES} bytes; prompt cap ${S.exports.lodolite_input_cap()}`);
  }

  function loadModelBytes(bytes, source) {
    if (bytes.length !== MODEL_BYTES) {
      throw new Error(`expected ${MODEL_BYTES} bytes, got ${bytes.length}`);
    }
    const ptr = S.exports.lodolite_model_ptr();
    u8(ptr, bytes.length).set(bytes);
    const rc = S.exports.lodolite_load(bytes.length);
    if (rc !== 0) {
      const code = S.exports.lodolite_last_error() || -rc;
      throw new Error(codeMessage(code));
    }
    S.modelLoaded = true;
    S.modelSource = source;
    setPill("model-status", `model: ${source} 381,808 B`, "ok");
    clearModelError();
    setRunningUi(false);
    log(`model loaded from ${source}; TNY2 381,808 bytes accepted`);
  }

  async function fetchModel() {
    setPill("model-status", "model: fetching", "warn");
    log(`fetching ${MODEL_URL}`);
    const res = await fetch(MODEL_URL, { cache: "no-cache", mode: "cors" });
    if (!res.ok) throw new Error(`TINY.BIN HTTP ${res.status}`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    loadModelBytes(bytes, "fetched");
  }

  async function loadLocalModel(file) {
    try {
      clearModelError();
      const bytes = new Uint8Array(await file.arrayBuffer());
      loadModelBytes(bytes, `local:${file.name}`);
    } catch (error) {
      S.modelLoaded = false;
      setPill("model-status", "model: rejected", "err");
      setModelError(`Could not load ${file.name}: ${error.message}`);
      setRunningUi(false);
      log(`local model error: ${error.message}`);
    }
  }

  function populateScenarios() {
    const select = $("scenario");
    select.textContent = "";
    for (const scenario of S.scenarios) {
      const option = document.createElement("option");
      option.value = scenario.id;
      option.textContent = `${scenario.category ? `${scenario.category} · ` : ""}${scenario.question}`;
      select.appendChild(option);
    }
    select.disabled = S.running || S.scenarios.length === 0;
    if (S.scenarios.length > 0) {
      select.value = S.scenarios[0].id;
      $("prompt").value = S.scenarios[0].question;
    }
  }

  async function fetchScenarios() {
    try {
      const res = await fetch(SCENARIOS_URL, { cache: "no-cache", mode: "cors" });
      if (!res.ok) throw new Error(`scenarios.json HTTP ${res.status}`);
      const data = await res.json();
      if (!Array.isArray(data.scenarios) || data.scenarios.length === 0) {
        throw new Error("scenarios array missing or empty");
      }
      S.scenarios = data.scenarios.filter(
        (s) => s && typeof s.id === "string" && typeof s.question === "string" && Array.isArray(s.expected)
      );
      if (S.scenarios.length === 0) throw new Error("no usable scenarios");
      populateScenarios();
      log(`loaded ${S.scenarios.length} scenarios from tiny.livive.net`);
    } catch (error) {
      S.scenarios = [FRANCE];
      populateScenarios();
      setModelError(
        `Scenario fetch failed (${error.message}). Using the built-in France prompt; you can edit it freely.`,
        true
      );
      log(`scenario fallback: ${error.message}`);
    }
  }

  function updateTinyMetrics() {
    if (!S.exports) return;
    const st = stats();
    const load = st[0];
    const compute = st[1];
    const total = st[2];
    const useful = st[3];
    const generated = st[4];
    $("t-tokens").textContent = fmtInt(generated);
    $("t-load").textContent = fmtInt(load);
    $("t-compute").textContent = fmtInt(compute);
    $("t-total").textContent = fmtInt(total);
    $("t-vus").textContent = fmtUsFromCycles(total);
    $("t-macs").textContent = fmtInt(useful);
    $("t-ucomp").textContent = pct(useful, compute);
    $("t-utotal").textContent = pct(useful, total);
  }

  function updateHostMetrics(endAt) {
    const wall = endAt - S.startAt;
    const ttft = S.firstCharAt ? S.firstCharAt - S.startAt : 0;
    const decode = S.firstCharAt && S.lastCharAt ? Math.max(0, S.lastCharAt - S.firstCharAt) : 0;
    const st = S.exports ? stats() : null;
    const generated = st ? st[4] : 0;
    $("t-wall").textContent = fmtMs(wall);
    $("t-ttft").textContent = ttft ? fmtMs(ttft) : "—";
    $("t-decode").textContent = decode ? fmtMs(decode) : "—";
    $("t-tps").textContent = decode > 0 && generated > 1
      ? `${((generated - 1) / (decode / 1000)).toFixed(1)} tok/s`
      : "—";
  }

  function sleepZero() {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }

  async function runTiny() {
    if (!S.modelLoaded || S.running) return;
    const prompt = $("prompt").value;
    const promptBytes = new TextEncoder().encode(prompt).slice(0, PROMPT_CAP);
    if (promptBytes.length === PROMPT_CAP && new TextEncoder().encode(prompt).length > PROMPT_CAP) {
      log("prompt truncated to the 96-byte cap");
    }

    const inputPtr = S.exports.lodolite_input_ptr();
    u8(inputPtr, promptBytes.length).set(promptBytes);
    const begin = S.exports.lodolite_begin(promptBytes.length);
    if (begin !== 0) {
      const code = S.exports.lodolite_last_error() || -begin;
      setModelError(codeMessage(code));
      log(`begin failed: ${codeMessage(code)}`);
      return;
    }

    S.running = true;
    S.stop = false;
    S.startAt = performance.now();
    S.firstCharAt = 0;
    S.lastCharAt = 0;
    $("answer").textContent = "";
    $("answer").classList.remove("empty");
    clearModelError();
    setRunningUi(true);
    setRunState("running", "run");
    setProgress(0, "starting");
    updateTinyMetrics();
    updateHostMetrics(S.startAt);
    log(`begin: ${promptBytes.length} prompt bytes; streaming one model step per turn`);

    let promptProgress = 0;
    let completed = false;
    let errorCode = 0;

    while (!S.stop) {
      const rc = S.exports.lodolite_next();
      if (rc === 0) {
        completed = true;
        break;
      }
      if (rc < 0) {
        errorCode = -rc;
        break;
      }
      const now = performance.now();
      if (rc > 1) {
        if (!S.firstCharAt) S.firstCharAt = now;
        S.lastCharAt = now;
        $("answer").textContent += String.fromCharCode(rc);
        const answer = $("answer");
        answer.scrollTop = answer.scrollHeight;
      } else {
        promptProgress += 1;
      }

      updateTinyMetrics();
      const st = stats();
      if (promptProgress < promptBytes.length) {
        setProgress(
          (promptProgress / Math.max(1, promptBytes.length)) * 100,
          `prefill ${promptProgress}/${promptBytes.length}`
        );
      } else {
        const generated = st[4];
        setProgress((generated / CTX) * 100, `decode ${fmtInt(generated)}/${CTX}`);
      }
      await sleepZero();
    }

    const endAt = performance.now();
    S.running = false;
    setRunningUi(false);
    updateTinyMetrics();
    updateHostMetrics(endAt);
    setProgress(100, completed ? "complete" : S.stop ? "stopped" : "error");

    const st = stats();
    const generated = st[4];
    if (errorCode) {
      setRunState("error", "err");
      setModelError(codeMessage(errorCode));
      log(`run error: ${codeMessage(errorCode)}`);
      return;
    }
    setRunState(completed ? "done" : "stopped", completed ? "done" : "idle");

    const isFrance = prompt === FRANCE.question;
    const exact = completed && isFrance && st[0] === 109182 && st[1] === 2749824
      && st[2] === 2859006 && st[3] === 21909312;
    const check = $("t-check");
    if (exact) {
      check.textContent = "PASS · exact M1 France totals: 2,859,006 cycles · 5,718.012 µs · 21,909,312 MACs · 3.11% / 2.99%.";
      check.style.color = "var(--green)";
    } else if (isFrance && completed) {
      check.textContent = `France totals differ from the M1 reference (${fmtInt(st[2])} cycles, ${fmtInt(st[3])} MACs).`;
      check.style.color = "var(--amber)";
    } else {
      check.textContent = "France reference: 2,859,006 cycles · 5,718.012 µs · 21,909,312 MACs · 3.11% / 2.99%. Edited or shortened prompts have their own totals.";
      check.style.color = "";
    }
    log(`run ${completed ? "complete" : "stopped"}: ${generated} chars, ${fmtInt(st[2])} cycles, ${fmtUsFromCycles(st[2])}`);
  }

  function ceilDiv(n, d) {
    return Math.ceil(n / d);
  }

  function expected(row) {
    if (row.kind === "gemm") {
      const kt = ceilDiv(row.k, 16);
      const nt = ceilDiv(row.n, 16);
      const mt = ceilDiv(row.m, 16);
      const useful = row.m * row.n * row.k;
      if (row.mode === 2) {
        const r = kt * nt;
        const load = 16 + (r - 1);
        const compute = r * (row.m + 31);
        return { load, compute, total: load + compute, useful };
      }
      if (row.mode === 1) {
        const r = kt * nt;
        const load = 16 * r;
        const compute = r * (row.m + 31);
        return { load, compute, total: load + compute, useful };
      }
      const load = 16 * kt * nt;
      const compute = 47 * kt * nt * mt;
      return { load, compute, total: load + compute, useful };
    }
    const positions = (row.h - 2) * (row.w - 2);
    const useful = positions * 9;
    if (row.mode === 1) {
      const load = 16;
      const compute = positions + 31;
      return { load, compute, total: load + compute, useful };
    }
    const load = 16;
    const compute = 47 * ceilDiv(positions, 16);
    return { load, compute, total: load + compute, useful };
  }

  const REQUIRED_ROWS = [
    { id: "gemm16", label: "GEMM 16³", scheduler: "gemm_i8_shadowed", kind: "gemm", mode: 2, m: 16, n: 16, k: 16 },
    { id: "gemm32", label: "GEMM 32³", scheduler: "gemm_i8_shadowed", kind: "gemm", mode: 2, m: 32, n: 32, k: 32 },
    { id: "gemm128", label: "GEMM 128³", scheduler: "gemm_i8_shadowed", kind: "gemm", mode: 2, m: 128, n: 128, k: 128 },
    { id: "conv64", label: "conv 3×3 valid 64×64", scheduler: "conv3x3", kind: "conv", mode: 0, h: 64, w: 64 },
  ];

  const OPTIONAL_ROWS = [
    { id: "gemm16t", label: "GEMM 16³", scheduler: "gemm_i8 (tiled)", kind: "gemm", mode: 0, m: 16, n: 16, k: 16 },
    { id: "gemm32t", label: "GEMM 32³", scheduler: "gemm_i8 (tiled)", kind: "gemm", mode: 0, m: 32, n: 32, k: 32 },
    { id: "gemm128t", label: "GEMM 128³", scheduler: "gemm_i8 (tiled)", kind: "gemm", mode: 0, m: 128, n: 128, k: 128 },
    { id: "gemm16s", label: "GEMM 16³", scheduler: "gemm_i8_streamed", kind: "gemm", mode: 1, m: 16, n: 16, k: 16 },
    { id: "gemm32s", label: "GEMM 32³", scheduler: "gemm_i8_streamed", kind: "gemm", mode: 1, m: 32, n: 32, k: 32 },
    { id: "gemm128s", label: "GEMM 128³", scheduler: "gemm_i8_streamed", kind: "gemm", mode: 1, m: 128, n: 128, k: 128 },
    { id: "conv64s", label: "conv 3×3 valid 64×64", scheduler: "conv3x3_streamed", kind: "conv", mode: 1, h: 64, w: 64 },
  ];

  function callBench(row) {
    if (row.kind === "gemm") {
      return S.exports.lodolite_bench_gemm(row.mode, row.m, row.n, row.k);
    }
    return S.exports.lodolite_bench_conv(row.mode, row.h, row.w);
  }

  function median(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  }

  function runBenchRow(row) {
    const rc = callBench(row);
    if (rc !== 0) throw new Error(codeMessage(-rc));
    const warm = benchStats();
    const want = expected(row);
    const samples = [];
    let last = null;
    let checksum = null;
    for (let i = 0; i < 5; i += 1) {
      const t0 = performance.now();
      const r = callBench(row);
      const t1 = performance.now();
      if (r !== 0) throw new Error(codeMessage(-r));
      samples.push(t1 - t0);
      last = Array.from(benchStats());
      if (checksum === null) checksum = last[4];
      else if (checksum !== last[4]) throw new Error("checksum changed between runs");
    }
    const got = {
      load: last[0],
      compute: last[1],
      total: last[2],
      useful: last[3],
      checksum,
      wall: median(samples),
    };
    got.ok = got.load === want.load && got.compute === want.compute
      && got.total === want.total && got.useful === want.useful
      && warm[4] === checksum;
    got.want = want;
    return got;
  }

  function cell(text, className = "") {
    const td = document.createElement("td");
    td.textContent = text;
    if (className) td.className = className;
    return td;
  }

  function renderBenchRows() {
    const body = $("bench-body");
    body.textContent = "";
    const compare = $("bench-compare").checked;
    const rows = compare ? [...REQUIRED_ROWS, ...OPTIONAL_ROWS] : REQUIRED_ROWS;
    if (rows.length === 0) {
      const tr = document.createElement("tr");
      const td = cell("Run the benches to populate this table.", "empty");
      td.colSpan = 11;
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }
    for (const row of rows) {
      const result = S.benchResults.get(row.id);
      const tr = document.createElement("tr");
      tr.appendChild(cell(row.label, `workload${row.id.endsWith("t") || row.id.endsWith("s") ? " optional" : ""}`));
      tr.appendChild(cell(row.scheduler, "sched"));
      if (!result) {
        for (let i = 0; i < 8; i += 1) tr.appendChild(cell("—", "num"));
        tr.appendChild(cell("pending", "optional"));
      } else {
        const want = result.want;
        tr.appendChild(cell(fmtInt(result.load), "num"));
        tr.appendChild(cell(fmtInt(result.compute), "num"));
        tr.appendChild(cell(fmtInt(result.total), "num"));
        tr.appendChild(cell(fmtUsFromCycles(result.total), "num"));
        tr.appendChild(cell(fmtInt(result.useful), "num"));
        tr.appendChild(cell(pct(result.useful, result.compute), "num"));
        tr.appendChild(cell(pct(result.useful, result.total), "num"));
        tr.appendChild(cell(fmtWall(result.wall), "num"));
        const check = result.ok ? "PASS" : `FAIL want ${want.total}`;
        const checkCell = cell(check, result.ok ? "good" : "bad");
        checkCell.title = `checksum ${result.checksum}`;
        tr.appendChild(checkCell);
      }
      body.appendChild(tr);
    }
  }

  async function runBenches() {
    if (!S.exports || S.benchBusy || S.running) return;
    S.benchBusy = true;
    $("bench-run").disabled = true;
    $("bench-run").textContent = "Running…";
    const compare = $("bench-compare").checked;
    const rows = compare ? [...REQUIRED_ROWS, ...OPTIONAL_ROWS] : REQUIRED_ROWS;
    S.benchResults.clear();
    renderBenchRows();
    try {
      for (const row of rows) {
        await sleepZero();
        log(`bench ${row.label} / ${row.scheduler}`);
        S.benchResults.set(row.id, runBenchRow(row));
        renderBenchRows();
      }
      const failed = rows.filter((r) => !S.benchResults.get(r.id)?.ok);
      if (failed.length) {
        log(`bench complete: ${failed.length} row(s) did not match expected tuples`);
      } else {
        log(`bench complete: ${rows.length} row(s) match expected deterministic tuples`);
      }
    } catch (error) {
      log(`bench error: ${error.message}`);
      $("bench-note").textContent = `Bench error: ${error.message}`;
    } finally {
      S.benchBusy = false;
      $("bench-run").disabled = S.running;
      $("bench-run").textContent = "Run benches";
    }
  }

  function resetTiny() {
    if (S.running) S.stop = true;
    if (S.modelLoaded) {
      S.exports.lodolite_begin(0);
    }
    S.firstCharAt = 0;
    S.lastCharAt = 0;
    $("answer").textContent = "The answer will stream here.";
    $("answer").classList.add("empty");
    setRunState("idle", "idle");
    setProgress(0, "waiting");
    $("t-tokens").textContent = "—";
    $("t-load").textContent = "—";
    $("t-compute").textContent = "—";
    $("t-total").textContent = "—";
    $("t-vus").textContent = "—";
    $("t-macs").textContent = "—";
    $("t-ucomp").textContent = "—";
    $("t-utotal").textContent = "—";
    $("t-wall").textContent = "—";
    $("t-ttft").textContent = "—";
    $("t-decode").textContent = "—";
    $("t-tps").textContent = "—";
    const check = $("t-check");
    check.textContent = "France reference: 2,859,006 cycles · 5,718.012 µs · 21,909,312 MACs · 3.11% / 2.99%.";
    check.style.color = "";
    log("reset");
  }

  function wireEvents() {
    $("scenario").addEventListener("change", () => {
      const id = $("scenario").value;
      const scenario = S.scenarios.find((s) => s.id === id);
      if (scenario) $("prompt").value = scenario.question;
    });
    $("prompt").addEventListener("input", () => {
      const selected = S.scenarios.find((s) => s.id === $("scenario").value);
      if (selected && $("prompt").value !== selected.question) {
        $("t-check").textContent = "Edited prompt: the displayed totals will differ from the France reference.";
        $("t-check").style.color = "var(--muted)";
      }
    });
    $("run").addEventListener("click", () => {
      runTiny().catch((error) => {
        S.running = false;
        setRunningUi(false);
        setRunState("error", "err");
        setModelError(error.message);
        log(`run exception: ${error.message}`);
      });
    });
    $("stop").addEventListener("click", () => {
      S.stop = true;
      $("stop").disabled = true;
      log("stop requested; finishing the current step");
    });
    $("reset").addEventListener("click", resetTiny);
    $("choose-model").addEventListener("click", () => $("model-file").click());
    $("model-file").addEventListener("change", (event) => {
      const file = event.target.files && event.target.files[0];
      if (file) loadLocalModel(file);
    });
    $("bench-run").addEventListener("click", runBenches);
    $("bench-compare").addEventListener("change", renderBenchRows);
    $("scaled-run").addEventListener("click", runScaledTile);
    $("clear-log").addEventListener("click", () => { $("log").textContent = ""; });
  }

  async function main() {
    wireEvents();
    log("lodolite web demo boot");
    try {
      await instantiateWasm();
    } catch (error) {
      setPill("wasm-status", "wasm: failed", "err");
      setModelError(`WASM failed to load: ${error.message}`);
      log(`wasm error: ${error.message}`);
      return;
    }

    try {
      await fetchScenarios();
    } catch (error) {
      log(`scenario boot error: ${error.message}`);
    }

    try {
      await fetchModel();
    } catch (error) {
      S.modelLoaded = false;
      setPill("model-status", "model: fetch failed", "err");
      setModelError(
        `Could not fetch ${MODEL_URL} (${error.message}). Use “Load local TINY.BIN” to pick the 381,808-byte model file.`,
      );
      log(`model fetch error: ${error.message}; file-input fallback enabled`);
    }

    setRunningUi(false);
    $("bench-run").disabled = !S.exports;
    renderBenchRows();
  }

  main();
})();
