// web/worker.js -- Web Worker hosting alien_candle.wasm (0 host imports, WASM v128 SIMD).
// Keeps all LLM inference, GGUF parsing, tokenization, and benchmarks off the UI main thread.
const enc = new TextEncoder();
const dec = new TextDecoder();

let e = null;
let wasmMeta = null;

function alloc(sz) {
  const n = Math.max(1, sz | 0);
  const p = e.alien_wasm_alloc(n);
  if (p <= 0) throw new Error(`alien_wasm_alloc(${n}) failed`);
  return { p, n };
}

function free(buf) {
  e.alien_wasm_free(buf.p, buf.n);
}

function withBytes(u8, fn) {
  const a = alloc(u8.length);
  try {
    new Uint8Array(e.memory.buffer, a.p, u8.length).set(u8);
    return fn(a.p, u8.length);
  } finally {
    free(a);
  }
}

function withI32s(arr, fn) {
  const len = arr.length;
  const bytes = new Uint8Array(Math.max(4, len * 4));
  const dv = new DataView(bytes.buffer);
  for (let i = 0; i < len; i++) dv.setInt32(i * 4, arr[i] | 0, true);
  const a = alloc(bytes.length);
  try {
    new Uint8Array(e.memory.buffer, a.p, bytes.length).set(bytes);
    return fn(a.p, len);
  } finally {
    free(a);
  }
}

function lastError() {
  try {
    const p = e.alien_last_error ? e.alien_last_error() : 0;
    if (!p) return '';
    const u8 = new Uint8Array(e.memory.buffer, p, Math.min(256, e.memory.buffer.byteLength - p));
    const z = u8.indexOf(0);
    return dec.decode(z >= 0 ? u8.subarray(0, z) : u8);
  } catch {
    return '';
  }
}

function readUtf8(fnCall, initCap = 1024) {
  let cap = Math.max(1, initCap);
  for (let attempt = 0; attempt < 5; attempt++) {
    const a = alloc(cap);
    try {
      const rc = fnCall(a.p, cap);
      if (rc === -6) {
        cap = Math.max(cap + 1, e.ac_wasm_last_needed());
        continue;
      }
      if (rc < 0) throw new Error(`WASM call failed (rc=${rc}) ${lastError()}`);
      return dec.decode(new Uint8Array(e.memory.buffer, a.p, rc));
    } finally {
      free(a);
    }
  }
  throw new Error('Exceeded -6 buffer resize retries');
}

function readI32s(fnCall, initCap = 128) {
  let cap = Math.max(1, initCap);
  for (let attempt = 0; attempt < 5; attempt++) {
    const a = alloc(cap * 4);
    try {
      const rc = fnCall(a.p, cap);
      if (rc === -6) {
        cap = Math.max(cap + 1, Math.ceil(e.ac_wasm_last_needed() / 4));
        continue;
      }
      if (rc < 0) throw new Error(`WASM encode failed (rc=${rc}) ${lastError()}`);
      const dv = new DataView(e.memory.buffer, a.p, rc * 4);
      const out = new Array(rc);
      for (let i = 0; i < rc; i++) out[i] = dv.getInt32(i * 4, true);
      return out;
    } finally {
      free(a);
    }
  }
  throw new Error('Exceeded encode -6 resize retries');
}

function modelInfo() {
  return JSON.parse(readUtf8((p, c) => e.ac_wasm_model_info(p, c), 512));
}

function runBenchJson(suiteId, param) {
  const t0 = performance.now();
  const json = JSON.parse(readUtf8((p, c) => e.ac_wasm_run_kernel_bench(suiteId, param, p, c), 4096));
  const dtMs = performance.now() - t0;
  return { json, dtMs };
}

const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
};

async function initWasm() {
  const t0 = performance.now();
  const resp = await fetch('./alien_candle.wasm');
  if (!resp.ok) throw new Error(`Failed to fetch alien_candle.wasm: HTTP ${resp.status}`);
  const bytes = await resp.arrayBuffer();
  const mod = await WebAssembly.compile(bytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) throw new Error(`Unexpected host imports: ${imports.length}`);
  const inst = await WebAssembly.instantiate(mod, {});
  e = inst.exports;
  const coldMs = performance.now() - t0;
  wasmMeta = {
    abi: e.ac_wasm_abi_version(),
    rawBytes: bytes.byteLength,
    imports: imports.length,
    coldMs: Number(coldMs.toFixed(2)),
    memoryBytes: e.memory.buffer.byteLength,
  };
  return { wasmMeta, info: modelInfo() };
}

function encodePrompt(promptText, fallbackIds) {
  const info = modelInfo();
  if (info.has_tokenizer && promptText && promptText.length > 0) {
    const u8 = enc.encode(promptText);
    const ids = readI32s((op, oc) => withBytes(u8, (ip, il) => e.ac_wasm_encode(ip, il, op, oc)), 128);
    if (ids.length > 0) return ids;
  }
  return fallbackIds && fallbackIds.length > 0 ? fallbackIds : [1, 2, 3, 4];
}

function decodeIds(ids) {
  return readUtf8((op, oc) => withI32s(ids, (ip, il) => e.ac_wasm_decode(ip, il, op, oc)), Math.max(64, ids.length * 16));
}

function handleMessage(msg) {
  const { id, cmd } = msg;
  if (cmd === 'init') {
    initWasm()
      .then((res) => postMessage({ id, ok: true, res }))
      .catch((err) => postMessage({ id, ok: false, err: err.message }));
    return;
  }
  try {
    if (cmd === 'initSynthetic') {
      const { vocab, hidden, inter, layers, heads, kvHeads, quantMode, seed } = msg;
      const t0 = performance.now();
      const rc = e.ac_wasm_init_synthetic(vocab, hidden, inter, layers, heads, kvHeads, quantMode, seed);
      if (rc !== 0) throw new Error(`init_synthetic rc=${rc} ${lastError()}`);
      postMessage({ id, ok: true, res: { loadMs: Number((performance.now() - t0).toFixed(2)), info: modelInfo() } });
    } else if (cmd === 'loadGguf') {
      const u8 = new Uint8Array(msg.buffer);
      const t0 = performance.now();
      const rc = withBytes(u8, (p, n) => e.ac_wasm_load_gguf(p, n, msg.quantMode || 0));
      if (rc !== 0) throw new Error(`load_gguf rc=${rc} ${lastError()}`);
      postMessage({ id, ok: true, res: { loadMs: Number((performance.now() - t0).toFixed(2)), info: modelInfo() } });
    } else if (cmd === 'loadTokenizer') {
      const u8 = new Uint8Array(msg.buffer);
      const t0 = performance.now();
      const vocab = withBytes(u8, (p, n) => e.ac_wasm_load_tokenizer(p, n));
      if (vocab < 0) throw new Error(`load_tokenizer rc=${vocab} ${lastError()}`);
      postMessage({ id, ok: true, res: { vocab, loadMs: Number((performance.now() - t0).toFixed(2)), info: modelInfo() } });
    } else if (cmd === 'resetKv') {
      const rc = e.ac_wasm_reset_kv();
      if (rc !== 0) throw new Error(`reset_kv rc=${rc}`);
      postMessage({ id, ok: true, res: { info: modelInfo() } });
    } else if (cmd === 'generate') {
      const { promptText, fallbackIds, maxTokens, temp, topK, topP, minP, repeatPenalty, seed } = msg;
      const rcRst = e.ac_wasm_reset_kv();
      if (rcRst !== 0) throw new Error(`reset_kv rc=${rcRst}`);
      const ids = encodePrompt(promptText, fallbackIds);
      const tm = Math.round(temp * 1000);
      const pm = Math.round(topP * 1000);
      const mm = Math.round(minP * 1000);
      const rm = Math.round(repeatPenalty * 1000);

      const tPf0 = performance.now();
      let tok = withI32s(ids, (p, n) => e.ac_wasm_prefill(p, n, tm, topK | 0, pm, mm, rm, seed | 0));
      const prefillMs = performance.now() - tPf0;
      if (tok < 0) throw new Error(`prefill rc=${tok} ${lastError()}`);

      const genIds = [tok];
      const tDec0 = performance.now();
      const firstPiece = decodeIds([tok]);
      postMessage({
        id,
        stream: true,
        promptIds: ids,
        tok,
        piece: firstPiece,
        step: 1,
        prefillMs: Number(prefillMs.toFixed(2)),
        decodeTokS: 0,
      });

      for (let i = 1; i < maxTokens; i++) {
        tok = e.ac_wasm_step(tok, tm, topK | 0, pm, mm, rm, -1);
        if (tok < 0) throw new Error(`step rc=${tok} ${lastError()}`);
        genIds.push(tok);
        const dt = Math.max(0.001, performance.now() - tDec0);
        const piece = decodeIds([tok]);
        postMessage({
          id,
          stream: true,
          tok,
          piece,
          step: i + 1,
          prefillMs: Number(prefillMs.toFixed(2)),
          decodeTokS: Number(((i * 1000) / dt).toFixed(2)),
        });
      }
      const totalDecMs = Math.max(0.001, performance.now() - tDec0);
      postMessage({
        id,
        ok: true,
        res: {
          promptIds: ids,
          genIds,
          text: decodeIds(genIds),
          prefillMs: Number(prefillMs.toFixed(2)),
          decodeMs: Number(totalDecMs.toFixed(2)),
          tokS: Number(((genIds.length * 1000) / (prefillMs + totalDecMs)).toFixed(2)),
          decodeTokS: Number((((genIds.length - 1) * 1000) / totalDecMs).toFixed(2)),
          info: modelInfo(),
        },
      });
    } else if (cmd === 'specDecode') {
      const { promptText, fallbackIds, maxNew, draftK } = msg;
      const ids = encodePrompt(promptText, fallbackIds);
      const t0 = performance.now();
      const json = JSON.parse(
        readUtf8((op, oc) => withI32s(ids, (ip, il) => e.ac_wasm_spec_decode_ngram(ip, il, maxNew, draftK, op, oc)), 2048)
      );
      const dtMs = performance.now() - t0;
      postMessage({
        id,
        ok: true,
        res: {
          ...json,
          text: decodeIds(json.tokens),
          totalMs: Number(dtMs.toFixed(2)),
          tokS: Number(((json.tokens.length * 1000) / Math.max(0.001, dtMs)).toFixed(2)),
        },
      });
    } else if (cmd === 'tokenize') {
      const u8 = enc.encode(msg.text || '');
      const tEnc0 = performance.now();
      const ids = readI32s((op, oc) => withBytes(u8, (ip, il) => e.ac_wasm_encode(ip, il, op, oc)), 128);
      const encMs = Math.max(0.001, performance.now() - tEnc0);
      const tDec0 = performance.now();
      const back = decodeIds(ids);
      const decMs = Math.max(0.001, performance.now() - tDec0);
      const pieces = ids.slice(0, 200).map((tid) => ({ id: tid, text: decodeIds([tid]) }));
      postMessage({
        id,
        ok: true,
        res: {
          inputBytes: u8.length,
          ids,
          pieces,
          roundtripOk: back === (msg.text || ''),
          encMs: Number(encMs.toFixed(3)),
          encMbS: Number(((u8.length / 1e6) / (encMs / 1000)).toFixed(2)),
          decMs: Number(decMs.toFixed(3)),
          decMtokS: Number(((ids.length / 1e6) / (decMs / 1000)).toFixed(2)),
        },
      });
    } else if (cmd === 'runBenchmarks') {
      const progress = (pct, label) => postMessage({ id, progress: true, pct, label });
      const quantNames = ['F32', 'Q8_0', 'Q4_LUT', 'Q4_LUT+FWHT64', 'Ternary-1.58b'];
      const syntheticLlama = [];
      for (let qm = 0; qm <= 4; qm++) {
        progress(5 + qm * 8, `SyntheticLlama ${quantNames[qm]}...`);
        runBenchJson(0, qm);
        const ts = [];
        let last = null;
        for (let r = 0; r < 2; r++) {
          const x = runBenchJson(0, qm);
          ts.push(x.dtMs);
          last = x.json;
        }
        const ms = median(ts);
        syntheticLlama.push({
          mode: quantNames[qm],
          total_ms: Number(ms.toFixed(2)),
          tok_s: Number((16000 / ms).toFixed(2)),
          weight_bytes: last.weight_bytes,
          cos_vs_f32: Number(last.cos_vs_f32.toFixed(5)),
        });
      }
      const f32B = syntheticLlama[0].weight_bytes;
      for (const r of syntheticLlama) r.compression_x = Number((f32B / r.weight_bytes).toFixed(2));

      progress(50, 'GGUF K-quants (Q8_0 / Q6_K / Q4_K / Q4_0)...');
      const ggufQuants = [[0, 'F32'], [1, 'F16'], [8, 'Q8_0'], [14, 'Q6_K'], [12, 'Q4_K'], [2, 'Q4_0']].map(([tc, name]) => {
        runBenchJson(1, tc);
        const x = runBenchJson(1, tc);
        return {
          name,
          bytes: x.json.bytes,
          compression_x: Number(x.json.compression_x.toFixed(2)),
          rmse: Number(x.json.rmse.toExponential(3)),
          matmul_max_diff: Number(x.json.matmul_max_diff.toExponential(3)),
          roundtrip_us: Number((x.dtMs * 1000).toFixed(1)),
        };
      });

      progress(65, 'Persistent-trie (pvec) KV scaling...');
      const pvecKv = [64, 256, 1024, 4096].map((S) => {
        runBenchJson(2, S);
        const x = runBenchJson(2, S);
        return { seq_len: S, total_ms: Number(x.dtMs.toFixed(3)), us_per_tok: Number(((x.dtMs * 1000) / S).toFixed(2)) };
      });

      progress(80, 'O(1) Window+Sink vs Exact SDPA...');
      const sdpa = [64, 256, 1024, 2048].map((L) => {
        const ex = runBenchJson(3, L);
        const wn = runBenchJson(4, L);
        return {
          seq_len: L,
          exact_ms: Number(ex.dtMs.toFixed(3)),
          window_ms: Number(wn.dtMs.toFixed(3)),
          speedup_x: Number((ex.dtMs / Math.max(0.001, wn.dtMs)).toFixed(2)),
        };
      });

      progress(92, 'O(V) 256-bin Histogram vs Partial-Select Top-K...');
      const topk = [16, 64, 200, 1000].map((k) => {
        const h = runBenchJson(5, k);
        const p = runBenchJson(6, k);
        return {
          k,
          hist256_ms: Number(h.dtMs.toFixed(2)),
          partial_select_ms: Number(p.dtMs.toFixed(2)),
          winner: h.dtMs <= p.dtMs ? 'hist256' : 'partial-select',
        };
      });

      progress(98, 'Lossless Suffix N-gram SpecDecode...');
      const sp = runBenchJson(8, 4);
      progress(100, 'Done!');
      postMessage({
        id,
        ok: true,
        res: {
          userAgent: navigator.userAgent,
          synthetic_llama: syntheticLlama,
          gguf_quants: ggufQuants,
          pvec_kv_scaling: pvecKv,
          sdpa_scaling: sdpa,
          topk_scaling: topk,
          spec_decode: { ...sp.json, total_ms: Number(sp.dtMs.toFixed(2)) },
        },
      });
    } else if (cmd === 'modelInfo') {
      postMessage({ id, ok: true, res: modelInfo() });
    } else {
      throw new Error(`Unknown worker cmd: ${cmd}`);
    }
  } catch (err) {
    postMessage({ id, ok: false, err: err.message || String(err) });
  }
}

self.onmessage = (ev) => handleMessage(ev.data);
