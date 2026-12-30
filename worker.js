// web/worker.js -- Web Worker hosting alien_candle.wasm (0 host imports, v128 SIMD)
// and WebGpuLlamaEngine (19 WGSL kernels). Runs ALL model loading, OPFS caching,
// chunked GGUF streaming, BPE/SentencePiece tokenization, and multi-turn chat off the UI thread.
import { OpfsModelCache } from './opfs_cache.js';
import { WebGpuLlamaEngine, isWebGpuAvailable, MAX_MAX_SEQ } from './webgpu_engine.js';
import {
  buildGgufTokenizer,
  detectChatTemplate,
  formatChat,
  formatChatTurn,
  getStopTokenIds,
} from './gguf_tokenizer.js';

export { formatChat };

const enc = new TextEncoder();
const dec = new TextDecoder();
const opfsCache = new OpfsModelCache();
const CHUNK_BYTES = 4 * 1024 * 1024; // 4 MiB chunked WASM ingest staging buffer

let e = null;
let wasmMeta = null;
let webgpuEngine = null;
let workerWebGpuReady = false;
let activeBackend = 'wasm'; // 'wasm' | 'webgpu'
let requestedBackend = 'auto'; // 'auto' | 'wasm' | 'webgpu'
let ggufTok = null;
let lastLoadedSource = null; // { kind: 'url', url, label, quantMode } | null
let abortRequested = false;
let requestedMaxSeq = 8192;
let isSyntheticModel = true;
let activeConstraintSpec = null; // string | null
let vocabSyncedToFsm = false;
let vocabSyncKey = '';
let fsmExports = null;
let fsmMeta = null;
let fsmLoadPromise = null;

function clampRequestedMaxSeq(val) {
  const n = Number(val) | 0;
  if (!Number.isFinite(n) || n <= 0) return 8192;
  return Math.max(256, Math.min(MAX_MAX_SEQ, n));
}

// Fast GPT-2 ByteLevel unicode-to-byte reverse table for decoding raw GGUF vocab pieces.
const GPT2_UNI_TO_BYTE = (() => {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  }
  const m = new Map();
  for (let i = 0; i < bs.length; i++) m.set(String.fromCharCode(cs[i]), bs[i]);
  return m;
})();

function ggufPieceToBytes(tok, piece, id) {
  if (typeof piece !== 'string') return new Uint8Array(0);
  if (tok && tok.mode === 'gpt2') {
    if (tok.specialSet && tok.specialSet.has(piece)) return enc.encode(piece);
    const out = new Uint8Array(piece.length);
    for (let i = 0; i < piece.length; i++) {
      const ch = piece[i];
      const bv = GPT2_UNI_TO_BYTE.get(ch);
      if (bv === undefined) return enc.encode(piece);
      out[i] = bv;
    }
    return out;
  }
  if (piece === '<s>' || piece === '</s>') return new Uint8Array(0);
  if (piece.length === 6 && piece.startsWith('<0x') && piece.endsWith('>')) {
    const bv = parseInt(piece.slice(3, 5), 16);
    if (Number.isFinite(bv)) return new Uint8Array([bv]);
  }
  return enc.encode(piece.replaceAll('\u2581', ' ').replaceAll('<0x0A>', '\n'));
}

// Compact LE binary vocab packer: [u32 count, (u16 byteLen, utf8Bytes...)*].
function encodeVocabBin(tokens, tokHelper = null) {
  const count = tokens.length;
  const encoded = new Array(count);
  let total = 4;
  for (let i = 0; i < count; i++) {
    const t = tokens[i];
    let u;
    if (t instanceof Uint8Array) u = t;
    else if (tokHelper) u = ggufPieceToBytes(tokHelper, t, i);
    else u = enc.encode(String(t ?? ''));
    if (u.length > 65535) u = u.subarray(0, 65535);
    encoded[i] = u;
    total += 2 + u.length;
  }
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, count >>> 0, true);
  let off = 4;
  for (let i = 0; i < count; i++) {
    const u = encoded[i];
    dv.setUint16(off, u.length, true);
    off += 2;
    out.set(u, off);
    off += u.length;
  }
  return out;
}

function fsmAlloc(sz) {
  const n = Math.max(1, sz | 0);
  const p = fsmExports.alien_wasm_alloc(n) >>> 0;
  if (p === 0) throw new Error(`FSM alien_wasm_alloc(${n}) failed`);
  return { p, n };
}

function fsmFree(buf) {
  fsmExports.alien_wasm_free(buf.p, buf.n);
}

function fsmWithBytes(u8, fn) {
  const a = fsmAlloc(u8.length);
  try {
    new Uint8Array(fsmExports.memory.buffer, a.p, u8.length).set(u8);
    return fn(a.p, u8.length);
  } finally {
    fsmFree(a);
  }
}

function fsmLastError() {
  try {
    const p = fsmExports?.alien_last_error ? (fsmExports.alien_last_error() >>> 0) : 0;
    if (!p) return '';
    const u8 = new Uint8Array(fsmExports.memory.buffer, p, Math.min(256, fsmExports.memory.buffer.byteLength - p));
    const z = u8.indexOf(0);
    return dec.decode(z >= 0 ? u8.subarray(0, z) : u8);
  } catch {
    return '';
  }
}

function fsmReadBytes(fnCall, initCap = 1024) {
  let cap = Math.max(1, initCap);
  for (let attempt = 0; attempt < 6; attempt++) {
    const a = fsmAlloc(cap);
    try {
      const rc = fnCall(a.p, cap);
      if (rc === -6) {
        cap = Math.max(cap + 1, fsmExports.ac_fsm_last_needed());
        continue;
      }
      if (rc < 0) throw new Error(`FSM call failed (rc=${rc}) ${fsmLastError()}`);
      return new Uint8Array(fsmExports.memory.buffer, a.p, rc).slice();
    } finally {
      fsmFree(a);
    }
  }
  throw new Error('FSM exceeded -6 buffer resize retries');
}

function fsmReadUtf8(fnCall, initCap = 1024) {
  return dec.decode(fsmReadBytes(fnCall, initCap));
}

async function ensureFsmWasm() {
  if (fsmExports) return fsmExports;
  if (fsmLoadPromise) return fsmLoadPromise;
  fsmLoadPromise = (async () => {
    const t0 = performance.now();
    const resp = await fetch('./alien_candle_fsm.wasm');
    if (!resp.ok) throw new Error(`Failed to fetch alien_candle_fsm.wasm: HTTP ${resp.status}`);
    const bytes = await resp.arrayBuffer();
    const mod = await WebAssembly.compile(bytes);
    const imports = WebAssembly.Module.imports(mod);
    if (imports.length !== 0) throw new Error(`Unexpected FSM host imports: ${imports.length}`);
    const inst = await WebAssembly.instantiate(mod, {});
    fsmExports = inst.exports;
    fsmMeta = {
      abi: fsmExports.ac_fsm_abi_version(),
      rawBytes: bytes.byteLength,
      imports: imports.length,
      coldMs: Number((performance.now() - t0).toFixed(2)),
    };
    vocabSyncedToFsm = false;
    vocabSyncKey = '';
    return fsmExports;
  })();
  try {
    return await fsmLoadPromise;
  } catch (err) {
    fsmLoadPromise = null;
    throw err;
  }
}

function hasConstraintExports() {
  return Boolean(
    fsmExports &&
    typeof fsmExports.ac_fsm_set_vocab_bin === 'function' &&
    typeof fsmExports.ac_fsm_compile_json === 'function' &&
    typeof fsmExports.ac_fsm_clear === 'function' &&
    typeof fsmExports.ac_fsm_reset === 'function' &&
    typeof fsmExports.ac_fsm_mask === 'function' &&
    typeof fsmExports.ac_fsm_advance === 'function' &&
    typeof fsmExports.ac_fsm_stats === 'function'
  );
}

async function syncVocabToFsm(force = false) {
  await ensureFsmWasm();
  const tokens = webgpuEngine?.header?.vocab?.tokens || ggufTok?.tokens || null;
  if (!tokens || tokens.length === 0) {
    return { synced: false, count: 0, reason: 'no_vocab_loaded' };
  }
  const key = `${activeBackend}:${tokens.length}:${tokens[0] || ''}:${tokens[tokens.length - 1] || ''}`;
  if (!force && vocabSyncedToFsm && vocabSyncKey === key) {
    return { synced: true, count: tokens.length, cached: true };
  }
  const bin = encodeVocabBin(tokens, ggufTok);
  const rc = fsmWithBytes(bin, (p, n) => fsmExports.ac_fsm_set_vocab_bin(p, n));
  if (rc < 0) throw new Error(`ac_fsm_set_vocab_bin failed (rc=${rc}) ${fsmLastError()}`);
  vocabSyncedToFsm = true;
  vocabSyncKey = key;
  return { synced: true, count: rc, bytes: bin.byteLength };
}

function readConstraintMaskRaw() {
  if (!hasConstraintExports()) return new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0]);
  return fsmReadBytes((p, cap) => fsmExports.ac_fsm_mask(p, cap), 1024);
}

function readConstraintMask() {
  const raw = readConstraintMaskRaw();
  if (raw.byteLength < 8) return { kind: 0 };
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const kind = dv.getUint32(0, true);
  const count = dv.getUint32(4, true);
  if (kind === 1) {
    const avail = Math.min(count, (raw.byteLength - 8) >>> 2);
    const ids = new Uint32Array(avail);
    for (let i = 0; i < avail; i++) ids[i] = dv.getUint32(8 + i * 4, true);
    return { kind: 1, ids };
  }
  if (kind === 2) {
    const nWords = (raw.byteLength - 8) >>> 2;
    const words = new Uint32Array(nWords);
    for (let i = 0; i < nWords; i++) words[i] = dv.getUint32(8 + i * 4, true);
    return { kind: 2, words, validCount: count };
  }
  return { kind: 0 };
}

function readConstraintStats() {
  if (!hasConstraintExports()) return { active: false };
  try {
    return JSON.parse(fsmReadUtf8((p, cap) => fsmExports.ac_fsm_stats(p, cap), 256));
  } catch {
    return { active: false };
  }
}

async function applyConstraintSpecJson(specJson) {
  await ensureFsmWasm();
  const s = typeof specJson === 'string' ? specJson.trim() : JSON.stringify(specJson);
  if (!s) throw new Error('Empty constraint JSON spec');
  if (webgpuEngine?.header?.vocab?.tokens || ggufTok?.tokens?.length) {
    await syncVocabToFsm(false);
  }
  const u8 = enc.encode(s);
  const rc = fsmWithBytes(u8, (p, n) => fsmExports.ac_fsm_compile_json(p, n));
  if (rc < 0) throw new Error(`ac_fsm_compile_json failed (rc=${rc}) ${fsmLastError()}`);
  activeConstraintSpec = s;
  const stats = readConstraintStats();
  const mask = readConstraintMask();
  return { ok: true, stats, maskKind: mask.kind, fsmMeta };
}

function clearConstraintSpec() {
  activeConstraintSpec = null;
  if (hasConstraintExports()) {
    try { fsmExports.ac_fsm_clear(); } catch { /* ignore */ }
  }
  return { ok: true, stats: { active: false } };
}

function isCacheableUrl(url) {
  if (!url || typeof url !== 'string') return false;
  if (url.startsWith('data:') || url.startsWith('blob:')) return false;
  return true;
}

function alloc(sz) {
  const n = Math.max(1, sz | 0);
  const p = e.alien_wasm_alloc(n) >>> 0;
  if (p === 0) throw new Error(`alien_wasm_alloc(${n}) failed (WASM linear memory limit reached)`);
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
    const p = e.alien_last_error ? (e.alien_last_error() >>> 0) : 0;
    if (!p) return '';
    const u8 = new Uint8Array(e.memory.buffer, p, Math.min(256, e.memory.buffer.byteLength - p));
    const z = u8.indexOf(0);
    return dec.decode(z >= 0 ? u8.subarray(0, z) : u8);
  } catch {
    return '';
  }
}

function readBytes(fnCall, initCap = 1024) {
  let cap = Math.max(1, initCap);
  for (let attempt = 0; attempt < 6; attempt++) {
    const a = alloc(cap);
    try {
      const rc = fnCall(a.p, cap);
      if (rc === -6) {
        cap = Math.max(cap + 1, e.ac_wasm_last_needed());
        continue;
      }
      if (rc < 0) throw new Error(`WASM call failed (rc=${rc}) ${lastError()}`);
      return new Uint8Array(e.memory.buffer, a.p, rc).slice();
    } finally {
      free(a);
    }
  }
  throw new Error('Exceeded -6 buffer resize retries');
}

function readUtf8(fnCall, initCap = 1024) {
  return dec.decode(readBytes(fnCall, initCap));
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

function hasChunkedIngest() {
  return Boolean(
    e &&
    typeof e.ac_wasm_gguf_begin === 'function' &&
    typeof e.ac_wasm_gguf_chunk === 'function' &&
    typeof e.ac_wasm_gguf_finish === 'function'
  );
}

function loadGgufIntoWasmChunked(u8, qm, onProgress) {
  const total = u8.byteLength;
  if (!hasChunkedIngest()) {
    const rc = withBytes(u8, (p, n) => e.ac_wasm_load_gguf(p, n, qm));
    if (rc !== 0) throw new Error(`load_gguf rc=${rc} (quantMode=${qm}) ${lastError()}`);
    return;
  }
  const rcB = e.ac_wasm_gguf_begin(total);
  if (rcB !== 0) throw new Error(`gguf_begin(${total}) rc=${rcB} ${lastError()}`);

  const stageSz = Math.min(CHUNK_BYTES, total);
  const stage = alloc(stageSz);
  try {
    let off = 0;
    while (off < total) {
      const n = Math.min(CHUNK_BYTES, total - off);
      new Uint8Array(e.memory.buffer, stage.p, n).set(u8.subarray(off, off + n));
      const rcC = e.ac_wasm_gguf_chunk(stage.p, n);
      if (rcC < 0) throw new Error(`gguf_chunk(${off}, ${n}) rc=${rcC} ${lastError()}`);
      off += n;
      onProgress?.(off, total);
    }
  } finally {
    free(stage);
  }
  const rcF = e.ac_wasm_gguf_finish(qm);
  if (rcF !== 0) throw new Error(`gguf_finish(qmode=${qm}) rc=${rcF} ${lastError()}`);
}

function modelInfo() {
  if (activeBackend === 'webgpu' && webgpuEngine?.header) {
    const gi = webgpuEngine.getInfo();
    return {
      ...gi,
      backend: 'webgpu',
      isSynthetic: false,
      has_gguf_vocab: Boolean(ggufTok),
      has_tokenizer: false,
      recommended_template: ggufTok?.recommendedTemplate || detectChatTemplate(webgpuEngine.header),
      tokenizer_source: ggufTok?.source || 'fallback',
      hasKvSnapshot: false,
      hasConstraints: hasConstraintExports(),
      constraintActive: Boolean(activeConstraintSpec),
    };
  }
  const raw = JSON.parse(readUtf8((p, c) => e.ac_wasm_model_info(p, c), 512));
  const recTpl = ggufTok?.recommendedTemplate || 'raw';
  return {
    ...raw,
    backend: 'wasm',
    isSynthetic: isSyntheticModel,
    recommended_template: raw.has_tokenizer ? recTpl : recTpl,
    tokenizer_source: currentTokenizerSource(raw),
    hasKvSnapshot: Boolean(
      typeof e.ac_wasm_kv_save_snapshot === 'function' &&
      typeof e.ac_wasm_kv_load_snapshot === 'function'
    ),
    hasConstraints: true,
    constraintActive: Boolean(activeConstraintSpec),
    fsmLoaded: Boolean(fsmExports),
    fsmMeta,
  };
}

function currentTokenizerSource(info) {
  if (activeBackend !== 'webgpu' && info?.has_tokenizer) return 'hf-bpe';
  if (ggufTok) return ggufTok.source;
  return 'fallback';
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
  workerWebGpuReady = await isWebGpuAvailable();
  const coldMs = performance.now() - t0;
  wasmMeta = {
    abi: e.ac_wasm_abi_version(),
    rawBytes: bytes.byteLength,
    imports: imports.length,
    coldMs: Number(coldMs.toFixed(2)),
    memoryBytes: e.memory.buffer.byteLength,
    chunkedIngest: hasChunkedIngest(),
    webgpuAvailable: workerWebGpuReady,
    hasKvSnapshot: Boolean(
      typeof e.ac_wasm_kv_save_snapshot === 'function' &&
      typeof e.ac_wasm_kv_load_snapshot === 'function'
    ),
    opfsSupported: opfsCache.isSupported(),
  };
  return { wasmMeta, info: modelInfo() };
}

async function fetchArrayBufferWithProgress(url, onProgress) {
  const t0 = performance.now();
  let resp;
  try {
    resp = await fetch(url, { mode: 'cors' });
  } catch (err) {
    throw new Error(`CORS or network error fetching ${url}. Use the Download button and drag-and-drop locally. (${err.message})`);
  }
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
  const total = parseInt(resp.headers.get('content-length') || '0', 10) || 0;
  if (!resp.body || !resp.body.getReader) {
    const ab = await resp.arrayBuffer();
    const dlMs = performance.now() - t0;
    onProgress?.(ab.byteLength, total || ab.byteLength, 100);
    return { u8: new Uint8Array(ab), dlMs };
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastEmit = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastEmit > 60 || (total > 0 && loaded >= total)) {
      lastEmit = now;
      const pct = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 50;
      onProgress?.(loaded, total, pct);
    }
  }
  const out = new Uint8Array(loaded);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.byteLength;
  }
  onProgress?.(loaded, total || loaded, 100);
  return { u8: out, dlMs: performance.now() - t0 };
}

function chooseTargetBackend(pref) {
  const p = String(pref || requestedBackend || 'auto').toLowerCase();
  if (p === 'wasm') return 'wasm';
  if (p === 'webgpu') return workerWebGpuReady ? 'webgpu' : 'wasm';
  return workerWebGpuReady ? 'webgpu' : 'wasm';
}

async function loadGgufBytesAsync(u8, quantMode, backendPref, onProgress, maxSeqOverride = null) {
  const t0 = performance.now();
  const qm = quantMode === undefined || quantMode === null ? 5 : (quantMode | 0);
  if (maxSeqOverride !== null && maxSeqOverride !== undefined) {
    requestedMaxSeq = clampRequestedMaxSeq(maxSeqOverride);
  }
  let target = chooseTargetBackend(backendPref);
  let fallbackReason = null;

  if (target === 'webgpu') {
    try {
      if (!webgpuEngine) {
        webgpuEngine = new WebGpuLlamaEngine({ maxSeq: requestedMaxSeq });
        await webgpuEngine.init();
      }
      onProgress?.(94, 'Uploading quantized tensors to WebGPU VRAM…');
      await webgpuEngine.loadGguf(u8, (pct, name) => {
        if (pct % 25 === 0 || pct === 100) {
          onProgress?.(90 + Math.round(pct * 0.09), `WebGPU upload ${pct}% (${name})`);
        }
      }, { maxSeq: requestedMaxSeq });
      ggufTok = buildGgufTokenizer(webgpuEngine.header);
      activeBackend = 'webgpu';
      isSyntheticModel = false;
      vocabSyncedToFsm = false;
      try {
        if (ggufTok?.tokens?.length) await syncVocabToFsm(true);
      } catch {
        // Defer sync error until user activates a constraint.
      }
      if (activeConstraintSpec) {
        try { applyConstraintSpecJson(activeConstraintSpec); } catch { activeConstraintSpec = null; }
      }
      const info = modelInfo();
      return {
        loadMs: Number((performance.now() - t0).toFixed(2)),
        bytes: u8.byteLength,
        quantMode: qm,
        backend: 'webgpu',
        isSynthetic: false,
        fallbackReason: null,
        info,
        hasGgufSp: Boolean(ggufTok?.hasSp),
        tokenizerSource: ggufTok?.source || 'fallback',
        recommendedTemplate: info.recommended_template,
      };
    } catch (err) {
      if (String(backendPref || requestedBackend).toLowerCase() === 'webgpu') {
        fallbackReason = `WebGPU unavailable/failed (${err.message}) — fell back to Pure WASM`;
      } else {
        fallbackReason = `Auto fallback to Pure WASM (${err.message})`;
      }
      target = 'wasm';
    }
  }

  // Free any prior WebGPU VRAM when switching to WASM.
  if (webgpuEngine) {
    try { webgpuEngine.dispose(); } catch { /* ignore */ }
    webgpuEngine = null;
  }

  activeBackend = 'wasm';
  isSyntheticModel = false;
  vocabSyncedToFsm = false;
  onProgress?.(95, `Streaming ${(u8.byteLength / 1e6).toFixed(1)} MB into WASM (qmode=${qm})…`);
  loadGgufIntoWasmChunked(u8, qm, (done, total) => {
    const pct = 90 + Math.round((done / Math.max(1, total)) * 9);
    onProgress?.(pct, `WASM chunk ingest: ${(done / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`);
  });
  const info = modelInfo();
  ggufTok = info.has_gguf_vocab ? buildGgufTokenizer(u8) : null;
  if (ggufTok?.tokens?.length) {
    try { await syncVocabToFsm(true); } catch { /* defer */ }
  }
  if (activeConstraintSpec) {
    try { applyConstraintSpecJson(activeConstraintSpec); } catch { activeConstraintSpec = null; }
  }
  const infoFinal = modelInfo();
  return {
    loadMs: Number((performance.now() - t0).toFixed(2)),
    bytes: u8.byteLength,
    quantMode: qm,
    backend: 'wasm',
    isSynthetic: false,
    fallbackReason,
    info: infoFinal,
    hasGgufSp: Boolean(ggufTok?.hasSp),
    tokenizerSource: currentTokenizerSource(infoFinal),
    recommendedTemplate: infoFinal.recommended_template,
  };
}

function loadTokenizerBytes(u8) {
  const t0 = performance.now();
  const vocab = withBytes(u8, (p, n) => e.ac_wasm_load_tokenizer(p, n));
  if (vocab < 0) throw new Error(`load_tokenizer rc=${vocab} ${lastError()}`);
  ggufTok = null;
  const info = modelInfo();
  return {
    vocab,
    loadMs: Number((performance.now() - t0).toFixed(2)),
    bytes: u8.byteLength,
    info,
    tokenizerSource: currentTokenizerSource(info),
  };
}

function encodePrompt(promptText, fallbackIds, opts = {}) {
  if (activeBackend === 'wasm') {
    const rawInfo = JSON.parse(readUtf8((p, c) => e.ac_wasm_model_info(p, c), 512));
    if (rawInfo.has_tokenizer && promptText && promptText.length > 0) {
      const u8 = enc.encode(promptText);
      const ids = readI32s((op, oc) => withBytes(u8, (ip, il) => e.ac_wasm_encode(ip, il, op, oc)), 128);
      if (ids.length > 0) return { ids, source: 'hf-bpe', useGgufTok: false };
    }
  }
  if (ggufTok) {
    const ids = ggufTok.encode(promptText || '', opts);
    return { ids, source: ggufTok.source, useGgufTok: true };
  }
  const fb = fallbackIds && fallbackIds.length > 0 ? fallbackIds : [1, 2, 3, 4];
  return { ids: fb, source: 'fallback', useGgufTok: false };
}

function decodeIds(ids) {
  if (ggufTok && (activeBackend === 'webgpu' || !JSON.parse(readUtf8((p, c) => e.ac_wasm_model_info(p, c), 512)).has_tokenizer)) {
    return ggufTok.decode(ids);
  }
  return readUtf8((op, oc) => withI32s(ids, (ip, il) => e.ac_wasm_decode(ip, il, op, oc)), Math.max(64, ids.length * 16));
}

function makePieceDecoder(useGgufTok) {
  if (useGgufTok && ggufTok) {
    const sd = ggufTok.createStreamDecoder({ skipSpecial: false });
    return {
      push: (tid) => sd.push(tid),
      flush: () => sd.flush(),
    };
  }
  return {
    push: (tid) => decodeIds([tid]),
    flush: () => '',
  };
}

function findStopTrim(accum, stopStrings) {
  let best = -1;
  for (const s of stopStrings) {
    if (!s) continue;
    const idx = accum.indexOf(s);
    if (idx >= 0 && (best < 0 || idx < best)) best = idx;
  }
  return best;
}

async function runGenerationLoop(id, {
  formattedPrompt,
  chatTemplate,
  fallbackIds,
  maxTokens,
  temp,
  topK,
  topP,
  minP,
  repeatPenalty,
  seed,
  resetKvFlag,
  stopStrings,
  addBos,
  emitStream = true,
  useConstraint = Boolean(activeConstraintSpec),
}) {
  abortRequested = false;
  const tpl = String(chatTemplate || 'raw').toLowerCase();
  const stopList = Array.isArray(stopStrings)
    ? stopStrings
    : (tpl === 'llama3'
      ? ['<|eot_id|>', '<|end_of_text|>', '<|eom_id|>']
      : (tpl === 'chatml' ? ['<|im_end|>', '<|endoftext|>', '</s>'] : []));
  const stopIds = new Set(ggufTok ? getStopTokenIds(ggufTok, tpl) : []);

  const encRes = encodePrompt(formattedPrompt, fallbackIds, addBos !== undefined ? { addBos } : {});
  const ids = encRes.ids;
  const decoder = makePieceDecoder(encRes.useGgufTok);
  const useGpu = activeBackend === 'webgpu' && webgpuEngine?.header;
  const applyMask = Boolean(useConstraint && activeConstraintSpec && hasConstraintExports());

  if (resetKvFlag) {
    if (useGpu) webgpuEngine.resetKv();
    else {
      const rcRst = e.ac_wasm_reset_kv();
      if (rcRst !== 0) throw new Error(`reset_kv rc=${rcRst}`);
    }
    if (applyMask) {
      try { fsmExports.ac_fsm_reset(); } catch { /* ignore */ }
    }
  }

  const samplerOpts = {
    temperature: temp,
    topK: topK | 0,
    topP,
    minP,
    repeatPenalty,
    seed: seed | 0,
  };
  const tm = Math.round(temp * 1000);
  const pm = Math.round(topP * 1000);
  const mm = Math.round(minP * 1000);
  const rm = Math.round(repeatPenalty * 1000);

  let totalMaskMs = 0;
  let maskSteps = 0;
  const fetchGpuMask = () => {
    if (!applyMask) return null;
    const tM0 = performance.now();
    const mask = readConstraintMask();
    totalMaskMs += performance.now() - tM0;
    maskSteps++;
    return mask.kind ? mask : null;
  };
  const fetchRawMask = () => {
    if (!applyMask) return null;
    const tM0 = performance.now();
    const raw = readConstraintMaskRaw();
    totalMaskMs += performance.now() - tM0;
    maskSteps++;
    return raw;
  };
  const advanceActiveMask = (tid) => {
    if (!applyMask) return 0;
    const tM0 = performance.now();
    const rc = fsmExports.ac_fsm_advance(tid | 0);
    totalMaskMs += performance.now() - tM0;
    return rc;
  };

  const tPf0 = performance.now();
  let tok;
  if (useGpu) {
    const allowedMask = fetchGpuMask();
    tok = await webgpuEngine.prefill(ids, allowedMask ? { ...samplerOpts, allowedMask } : samplerOpts);
  } else if (applyMask && typeof e.ac_wasm_prefill_masked === 'function') {
    const rawMask = fetchRawMask();
    tok = withI32s(ids, (p, n) => withBytes(rawMask, (mp, mn) =>
      e.ac_wasm_prefill_masked(p, n, mp, mn, tm, topK | 0, pm, mm, rm, seed | 0)));
    if (tok < 0) throw new Error(`prefill_masked rc=${tok} ${lastError()}`);
  } else {
    tok = withI32s(ids, (p, n) => e.ac_wasm_prefill(p, n, tm, topK | 0, pm, mm, rm, seed | 0));
    if (tok < 0) throw new Error(`prefill rc=${tok} ${lastError()}`);
  }
  const prefillMs = performance.now() - tPf0;

  const genIds = [];
  let accum = '';
  let stoppedBy = null;
  const tDec0 = performance.now();

  for (let i = 0; i < maxTokens; i++) {
    if (abortRequested) { stoppedBy = 'abort'; break; }
    if (i > 0) {
      if (useGpu) {
        const allowedMask = fetchGpuMask();
        tok = await webgpuEngine.step(tok, allowedMask ? { ...samplerOpts, seed: -1, allowedMask } : { ...samplerOpts, seed: -1 });
      } else if (applyMask && typeof e.ac_wasm_step_masked === 'function') {
        const rawMask = fetchRawMask();
        tok = withBytes(rawMask, (mp, mn) =>
          e.ac_wasm_step_masked(tok, mp, mn, tm, topK | 0, pm, mm, rm, -1));
        if (tok < 0) throw new Error(`step_masked rc=${tok} ${lastError()}`);
      } else {
        tok = e.ac_wasm_step(tok, tm, topK | 0, pm, mm, rm, -1);
        if (tok < 0) throw new Error(`step rc=${tok} ${lastError()}`);
      }
    }
    if (stopIds.has(tok) && i >= 0) {
      stoppedBy = 'eos';
      break;
    }
    if (applyMask) {
      advanceActiveMask(tok);
    }
    genIds.push(tok);
    const piece = decoder.push(tok);
    accum += piece;
    const stopIdx = findStopTrim(accum, stopList);
    const dt = Math.max(0.001, performance.now() - tDec0);
    const decTokS = genIds.length > 1 ? Number((((genIds.length - 1) * 1000) / dt).toFixed(2)) : 0;

    if (stopIdx >= 0) {
      const clean = accum.slice(0, stopIdx);
      stoppedBy = 'stop_string';
      if (emitStream) {
        postMessage({
          id,
          stream: true,
          promptIds: i === 0 ? ids : undefined,
          tok,
          piece: '',
          fullText: clean,
          step: genIds.length,
          prefillMs: Number(prefillMs.toFixed(2)),
          decodeTokS: decTokS,
          backend: activeBackend,
          tokenizerSource: encRes.source,
        });
      }
      accum = clean;
      break;
    }

    if (emitStream) {
      postMessage({
        id,
        stream: true,
        promptIds: i === 0 ? ids : undefined,
        tok,
        piece,
        fullText: accum,
        step: genIds.length,
        prefillMs: Number(prefillMs.toFixed(2)),
        decodeTokS: decTokS,
        backend: activeBackend,
        tokenizerSource: encRes.source,
      });
    }
  }

  const tail = decoder.flush();
  if (tail && !stoppedBy) accum += tail;
  const totalDecMs = Math.max(0.001, performance.now() - tDec0);
  const decCount = Math.max(0, genIds.length - 1);
  const stats = applyMask ? readConstraintStats() : null;
  const maskUsPerTok = maskSteps > 0 ? Number(((totalMaskMs * 1000) / maskSteps).toFixed(1)) : 0;
  return {
    promptIds: ids,
    formattedPrompt,
    chatTemplate: tpl,
    genIds,
    text: accum,
    stoppedBy,
    backend: activeBackend,
    prefillMs: Number(prefillMs.toFixed(2)),
    decodeMs: Number(totalDecMs.toFixed(2)),
    tokS: Number(((Math.max(1, genIds.length) * 1000) / (prefillMs + totalDecMs)).toFixed(2)),
    decodeTokS: decCount > 0 ? Number(((decCount * 1000) / totalDecMs).toFixed(2)) : 0,
    tokenizerSource: encRes.source,
    constraintStats: stats,
    maskUsPerTok,
    info: modelInfo(),
  };
}

function handleMessage(msg) {
  const { id, cmd } = msg;
  if (cmd === 'abort') {
    abortRequested = true;
    postMessage({ id, ok: true, res: { aborted: true } });
    return;
  }
  if (cmd === 'setBackendPref') {
    requestedBackend = String(msg.backend || 'auto').toLowerCase();
    postMessage({
      id,
      ok: true,
      res: { requestedBackend, activeBackend, workerWebGpuReady },
    });
    return;
  }
  if (cmd === 'init') {
    initWasm()
      .then((res) => postMessage({ id, ok: true, res }))
      .catch((err) => postMessage({ id, ok: false, err: err.message }));
    return;
  }
  if (cmd === 'loadGgufUrl') {
    const label = msg.label || 'model.gguf';
    const url = msg.url;
    const pref = msg.backend || requestedBackend;
    const useCache = msg.useCache !== false && opfsCache.isSupported() && isCacheableUrl(url);
    (async () => {
      let u8 = null;
      let dlMs = 0;
      let cacheHit = false;
      if (useCache) {
        const tC0 = performance.now();
        const cached = await opfsCache.get(url);
        if (cached && cached.byteLength > 0) {
          u8 = cached;
          dlMs = performance.now() - tC0;
          cacheHit = true;
          postMessage({
            id,
            progress: true,
            phase: 'cache',
            loaded: u8.byteLength,
            total: u8.byteLength,
            pct: 88,
            label: `OPFS Cache HIT: ${label} (${(u8.byteLength / 1e6).toFixed(2)} MB) in ${dlMs.toFixed(1)} ms`,
          });
        }
      }
      if (!u8) {
        const fetched = await fetchArrayBufferWithProgress(url, (loaded, total, pct) => {
          postMessage({
            id,
            progress: true,
            phase: 'download',
            loaded,
            total,
            pct: Math.round(pct * 0.88),
            label: total > 0
              ? `Downloading ${label}: ${(loaded / 1e6).toFixed(2)} / ${(total / 1e6).toFixed(2)} MB (${pct}%)`
              : `Downloading ${label}: ${(loaded / 1e6).toFixed(2)} MB`,
          });
        });
        u8 = fetched.u8;
        dlMs = fetched.dlMs;
        if (useCache) {
          await opfsCache.put(url, u8);
        }
      }
      lastLoadedSource = { kind: 'url', url, label, quantMode: msg.quantMode ?? 5 };
      const loadedRes = await loadGgufBytesAsync(u8, msg.quantMode ?? 5, pref, (pct, text) => {
        postMessage({ id, progress: true, phase: 'parse', loaded: u8.byteLength, total: u8.byteLength, pct, label: text });
      }, msg.maxSeq);
      postMessage({ id, progress: true, phase: 'done', loaded: u8.byteLength, total: u8.byteLength, pct: 100, label: `Ready: ${label} [${loadedRes.backend.toUpperCase()}]${cacheHit ? ' (OPFS cache)' : ''}` });
      postMessage({ id, ok: true, res: { dlMs: Number(dlMs.toFixed(1)), cacheHit, ...loadedRes } });
    })().catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'loadGguf') {
    const u8 = msg.buffer instanceof Uint8Array ? msg.buffer : new Uint8Array(msg.buffer);
    const pref = msg.backend || requestedBackend;
    lastLoadedSource = null;
    loadGgufBytesAsync(u8, msg.quantMode ?? 5, pref, (pct, label) => {
      postMessage({ id, progress: true, phase: 'parse', loaded: u8.byteLength, total: u8.byteLength, pct, label });
    }, msg.maxSeq)
      .then((res) => postMessage({ id, ok: true, res }))
      .catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'switchBackend') {
    requestedBackend = String(msg.backend || 'auto').toLowerCase();
    if (!lastLoadedSource || lastLoadedSource.kind !== 'url') {
      postMessage({ id, ok: true, res: { switched: false, requestedBackend, activeBackend, workerWebGpuReady } });
      return;
    }
    const { url, label, quantMode } = lastLoadedSource;
    (async () => {
      let u8 = opfsCache.isSupported() && isCacheableUrl(url) ? await opfsCache.get(url) : null;
      if (!u8) {
        const fetched = await fetchArrayBufferWithProgress(url, (loaded, total, pct) => {
          postMessage({ id, progress: true, phase: 'download', loaded, total, pct: Math.round(pct * 0.88), label: `Reloading ${label}: ${pct}%` });
        });
        u8 = fetched.u8;
      }
      const loadedRes = await loadGgufBytesAsync(u8, quantMode, requestedBackend, (pct, text) => {
        postMessage({ id, progress: true, phase: 'parse', loaded: u8.byteLength, total: u8.byteLength, pct, label: text });
      });
      postMessage({ id, ok: true, res: { switched: true, requestedBackend, ...loadedRes } });
    })().catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'loadTokenizerUrl') {
    const label = msg.label || 'tokenizer.json';
    const url = msg.url;
    const useCache = msg.useCache !== false && opfsCache.isSupported() && isCacheableUrl(url);
    (async () => {
      let u8 = null;
      let dlMs = 0;
      let cacheHit = false;
      if (useCache) {
        const tC0 = performance.now();
        const cached = await opfsCache.get(url);
        if (cached && cached.byteLength > 0) {
          u8 = cached;
          dlMs = performance.now() - tC0;
          cacheHit = true;
          postMessage({ id, progress: true, phase: 'cache', loaded: u8.byteLength, total: u8.byteLength, pct: 92, label: `OPFS Cache HIT: ${label}` });
        }
      }
      if (!u8) {
        const fetched = await fetchArrayBufferWithProgress(url, (loaded, total, pct) => {
          postMessage({
            id,
            progress: true,
            phase: 'download',
            loaded,
            total,
            pct,
            label: total > 0
              ? `Downloading ${label}: ${(loaded / 1e6).toFixed(2)} / ${(total / 1e6).toFixed(2)} MB (${pct}%)`
              : `Downloading ${label}: ${(loaded / 1e6).toFixed(2)} MB`,
          });
        });
        u8 = fetched.u8;
        dlMs = fetched.dlMs;
        if (useCache) await opfsCache.put(url, u8);
      }
      const loadedRes = loadTokenizerBytes(u8);
      postMessage({ id, progress: true, phase: 'done', loaded: u8.byteLength, total: u8.byteLength, pct: 100, label: `Ready: ${label}${cacheHit ? ' (OPFS cache)' : ''}` });
      postMessage({ id, ok: true, res: { dlMs: Number(dlMs.toFixed(1)), cacheHit, ...loadedRes } });
    })().catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'chatTurn') {
    const {
      userText,
      systemPrompt,
      chatTemplate,
      isFirstTurn,
      maxTokens = 128,
      temp = 0.0,
      topK = 40,
      topP = 0.9,
      minP = 0.0,
      repeatPenalty = 1.05,
      seed = 42,
    } = msg;
    const tpl = String(chatTemplate || ggufTok?.recommendedTemplate || 'chatml').toLowerCase();
    const formattedPrompt = formatChatTurn('user', userText || '', tpl, Boolean(isFirstTurn), systemPrompt || '');
    const addBos = tpl === 'llama3' ? false : (isFirstTurn ? undefined : false);
    runGenerationLoop(id, {
      formattedPrompt,
      chatTemplate: tpl,
      fallbackIds: msg.fallbackIds,
      maxTokens,
      temp,
      topK,
      topP,
      minP,
      repeatPenalty,
      seed,
      resetKvFlag: Boolean(isFirstTurn),
      stopStrings: msg.stopStrings,
      addBos,
    })
      .then((res) => postMessage({ id, ok: true, res }))
      .catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'generate') {
    const {
      promptText, chatMessages, chatTemplate, fallbackIds,
      maxTokens, temp, topK, topP, minP, repeatPenalty, seed,
    } = msg;
    const tpl = String(chatTemplate || 'raw').toLowerCase();
    const formattedPrompt = Array.isArray(chatMessages) && chatMessages.length > 0
      ? formatChat(chatMessages, tpl === 'raw' ? 'raw' : tpl)
      : (tpl === 'chatml' || tpl === 'llama3'
        ? formatChat([{ role: 'user', content: promptText || '' }], tpl)
        : (promptText || ''));
    const addBos = tpl === 'llama3' ? false : undefined;
    runGenerationLoop(id, {
      formattedPrompt,
      chatTemplate: tpl,
      fallbackIds,
      maxTokens,
      temp,
      topK,
      topP,
      minP,
      repeatPenalty,
      seed,
      resetKvFlag: msg.resetKv !== false,
      stopStrings: msg.stopStrings,
      addBos,
    })
      .then((res) => postMessage({ id, ok: true, res }))
      .catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'setMaxKv') {
    requestedMaxSeq = clampRequestedMaxSeq(msg.maxSeq);
    if (activeBackend === 'webgpu' && webgpuEngine?.header && typeof webgpuEngine.setMaxSeq === 'function') {
      webgpuEngine.setMaxSeq(requestedMaxSeq);
    }
    postMessage({ id, ok: true, res: { requestedMaxSeq, info: modelInfo() } });
    return;
  }
  if (cmd === 'setConstraint') {
    applyConstraintSpecJson(msg.specJson ?? msg.spec)
      .then((res) => postMessage({ id, ok: true, res }))
      .catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'rollbackConstraint') {
    ensureFsmWasm()
      .then(() => {
        const rc = fsmExports.ac_fsm_rollback((msg.steps ?? 1) | 0);
        if (rc < 0) throw new Error(`ac_fsm_rollback rc=${rc} ${fsmLastError()}`);
        postMessage({ id, ok: true, res: { undoDepth: rc, stats: readConstraintStats() } });
      })
      .catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'injectSymbols') {
    ensureFsmWasm()
      .then(() => {
        const payload = enc.encode(typeof msg.payload === 'string' ? msg.payload : JSON.stringify(msg.payload || {}));
        const rc = fsmWithBytes(payload, (p, n) => fsmExports.ac_fsm_inject_symbols_json(p, n));
        if (rc < 0) throw new Error(`ac_fsm_inject_symbols_json rc=${rc} ${fsmLastError()}`);
        postMessage({ id, ok: true, res: { staleWarning: rc === 1, stats: readConstraintStats() } });
      })
      .catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'verifyDraftTree') {
    ensureFsmWasm()
      .then(() => {
        const toks = Int32Array.from(msg.tokens || []);
        const pars = Int32Array.from(msg.parents || []);
        if (toks.length === 0 || toks.length !== pars.length) throw new Error('Invalid draft tree');
        const tb = fsmAlloc(toks.byteLength);
        const pb = fsmAlloc(pars.byteLength);
        const ob = fsmAlloc(toks.byteLength);
        try {
          new Uint8Array(fsmExports.memory.buffer, tb.p, toks.byteLength).set(new Uint8Array(toks.buffer));
          new Uint8Array(fsmExports.memory.buffer, pb.p, pars.byteLength).set(new Uint8Array(pars.buffer));
          const rc = fsmExports.ac_fsm_verify_draft_tree(tb.p, pb.p, toks.length, ob.p, toks.length);
          if (rc < 0) throw new Error(`ac_fsm_verify_draft_tree rc=${rc}`);
          const dv = new DataView(fsmExports.memory.buffer, ob.p, rc * 4);
          const out = new Array(rc);
          for (let i = 0; i < rc; i++) out[i] = dv.getInt32(i * 4, true) === 1;
          postMessage({ id, ok: true, res: { accepted: out } });
        } finally {
          fsmFree(tb); fsmFree(pb); fsmFree(ob);
        }
      })
      .catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'clearConstraint') {
    postMessage({ id, ok: true, res: clearConstraintSpec() });
    return;
  }
  if (cmd === 'getConstraintStats') {
    postMessage({ id, ok: true, res: readConstraintStats() });
    return;
  }
  if (cmd === 'compareConstrained') {
    const {
      specJson,
      spec,
      promptText = '',
      systemPrompt = '',
      chatTemplate = 'chatml',
      fallbackIds,
      maxTokens = 96,
      temp = 0.0,
      topK = 40,
      topP = 0.9,
      minP = 0.0,
      repeatPenalty = 1.05,
      seed = 42,
    } = msg;
    const prevSpec = activeConstraintSpec;
    const tpl = String(chatTemplate || ggufTok?.recommendedTemplate || 'raw').toLowerCase();
    const formattedPrompt = (tpl === 'chatml' || tpl === 'llama3')
      ? formatChatTurn('user', promptText, tpl, true, systemPrompt)
      : promptText;
    const addBos = tpl === 'llama3' ? false : undefined;
    (async () => {
      // 1. Free (unconstrained) baseline pass with fresh KV
      clearConstraintSpec();
      postMessage({ id, progress: true, phase: 'compare-free', pct: 20, label: 'Running unconstrained baseline…' });
      const freeRes = await runGenerationLoop(id, {
        formattedPrompt,
        chatTemplate: tpl,
        fallbackIds,
        maxTokens,
        temp,
        topK,
        topP,
        minP,
        repeatPenalty,
        seed,
        resetKvFlag: true,
        addBos,
        emitStream: false,
        useConstraint: false,
      });

      // 2. 3-Layer Constrained pass with fresh KV and identical prompt/sampler
      postMessage({ id, progress: true, phase: 'compare-constrained', pct: 65, label: 'Compiling & running 3-layer constrained pass…' });
      const compileT0 = performance.now();
      await applyConstraintSpecJson(specJson ?? spec);
      const compileMs = Number((performance.now() - compileT0).toFixed(2));
      const conRes = await runGenerationLoop(id, {
        formattedPrompt,
        chatTemplate: tpl,
        fallbackIds,
        maxTokens,
        temp,
        topK,
        topP,
        minP,
        repeatPenalty,
        seed,
        resetKvFlag: true,
        addBos,
        emitStream: false,
        useConstraint: true,
      });

      // Restore previous active constraint selection cleanly
      if (prevSpec && prevSpec !== (specJson ?? spec)) {
        try { await applyConstraintSpecJson(prevSpec); } catch { clearConstraintSpec(); }
      } else if (!prevSpec) {
        clearConstraintSpec();
      }

      postMessage({
        id,
        ok: true,
        res: {
          compileMs,
          backend: activeBackend,
          free: {
            text: freeRes.text,
            genIds: freeRes.genIds,
            tokS: freeRes.decodeTokS || freeRes.tokS,
            e2eTokS: freeRes.tokS,
            prefillMs: freeRes.prefillMs,
            decodeMs: freeRes.decodeMs,
          },
          constrained: {
            text: conRes.text,
            genIds: conRes.genIds,
            tokS: conRes.decodeTokS || conRes.tokS,
            e2eTokS: conRes.tokS,
            prefillMs: conRes.prefillMs,
            decodeMs: conRes.decodeMs,
            stats: conRes.constraintStats || { active: false },
            maskUsPerTok: conRes.maskUsPerTok || 0,
          },
          info: modelInfo(),
        },
      });
    })().catch((err) => {
      if (prevSpec) {
        applyConstraintSpecJson(prevSpec).catch(() => clearConstraintSpec());
      } else {
        clearConstraintSpec();
      }
      postMessage({ id, ok: false, err: err.message || String(err) });
    });
    return;
  }
  if (cmd === 'cacheList') {
    opfsCache.list()
      .then((items) => postMessage({ id, ok: true, res: { supported: opfsCache.isSupported(), items } }))
      .catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }
  if (cmd === 'cacheClear') {
    opfsCache.clear()
      .then((removed) => postMessage({ id, ok: true, res: { supported: opfsCache.isSupported(), removed } }))
      .catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
    return;
  }

  try {
    if (cmd === 'initSynthetic') {
      const { vocab, hidden, inter, layers, heads, kvHeads, quantMode, seed } = msg;
      if (webgpuEngine) {
        try { webgpuEngine.dispose(); } catch { /* ignore */ }
        webgpuEngine = null;
      }
      activeBackend = 'wasm';
      isSyntheticModel = true;
      vocabSyncedToFsm = false;
      const t0 = performance.now();
      const rc = e.ac_wasm_init_synthetic(vocab, hidden, inter, layers, heads, kvHeads, quantMode, seed);
      if (rc !== 0) throw new Error(`init_synthetic rc=${rc} ${lastError()}`);
      ggufTok = null;
      const info = modelInfo();
      postMessage({
        id,
        ok: true,
        res: { loadMs: Number((performance.now() - t0).toFixed(2)), info, tokenizerSource: currentTokenizerSource(info) },
      });
    } else if (cmd === 'loadTokenizer') {
      const u8 = msg.buffer instanceof Uint8Array ? msg.buffer : new Uint8Array(msg.buffer);
      postMessage({ id, ok: true, res: loadTokenizerBytes(u8) });
    } else if (cmd === 'resetKv') {
      if (activeBackend === 'webgpu' && webgpuEngine?.header) {
        webgpuEngine.resetKv();
      } else {
        const rc = e.ac_wasm_reset_kv();
        if (rc !== 0) throw new Error(`reset_kv rc=${rc}`);
      }
      postMessage({ id, ok: true, res: { info: modelInfo() } });
    } else if (cmd === 'kvSaveSnapshot') {
      if (activeBackend === 'webgpu') {
        throw new Error('KV snapshot (.acstate) is currently supported on Pure WASM backend only');
      }
      if (typeof e.ac_wasm_kv_save_snapshot !== 'function') {
        throw new Error('ac_wasm_kv_save_snapshot is not exported by this WASM build');
      }
      const t0 = performance.now();
      const snap = readBytes((p, cap) => e.ac_wasm_kv_save_snapshot(p, cap), 4096);
      const saveMs = Number((performance.now() - t0).toFixed(2));
      postMessage({
        id,
        ok: true,
        res: { buffer: snap.buffer, bytes: snap.byteLength, saveMs, info: modelInfo() },
      });
    } else if (cmd === 'kvLoadSnapshot') {
      if (activeBackend === 'webgpu') {
        throw new Error('KV snapshot (.acstate) is currently supported on Pure WASM backend only');
      }
      if (typeof e.ac_wasm_kv_load_snapshot !== 'function') {
        throw new Error('ac_wasm_kv_load_snapshot is not exported by this WASM build');
      }
      const u8 = msg.buffer instanceof Uint8Array
        ? msg.buffer
        : (msg.buffer instanceof ArrayBuffer ? new Uint8Array(msg.buffer) : null);
      if (!u8 || u8.byteLength === 0) throw new Error('kvLoadSnapshot requires a non-empty binary buffer');
      const t0 = performance.now();
      const rc = withBytes(u8, (p, n) => e.ac_wasm_kv_load_snapshot(p, n));
      if (rc !== 0) throw new Error(`kv_load_snapshot rc=${rc} ${lastError()}`);
      const loadMs = Number((performance.now() - t0).toFixed(2));
      postMessage({ id, ok: true, res: { bytes: u8.byteLength, loadMs, info: modelInfo() } });
    } else if (cmd === 'specDecode') {
      if (activeBackend === 'webgpu') {
        throw new Error('N-gram SpecDecode runs on the Pure WASM backend — switch Backend to Pure WASM 0-Import.');
      }
      const { promptText, chatMessages, chatTemplate, fallbackIds, maxNew, draftK } = msg;
      const tpl = String(chatTemplate || 'raw').toLowerCase();
      const formattedPrompt = Array.isArray(chatMessages) && chatMessages.length > 0
        ? formatChat(chatMessages, tpl === 'raw' ? 'raw' : tpl)
        : (tpl === 'chatml' || tpl === 'llama3'
          ? formatChat([{ role: 'user', content: promptText || '' }], tpl)
          : (promptText || ''));
      const encRes = encodePrompt(formattedPrompt, fallbackIds);
      const ids = encRes.ids;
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
          text: encRes.useGgufTok && ggufTok ? ggufTok.decode(json.tokens) : decodeIds(json.tokens),
          totalMs: Number(dtMs.toFixed(2)),
          tokS: Number(((json.tokens.length * 1000) / Math.max(0.001, dtMs)).toFixed(2)),
          tokenizerSource: encRes.source,
        },
      });
    } else if (cmd === 'tokenize') {
      const info = modelInfo();
      if ((activeBackend === 'webgpu' || !info.has_tokenizer) && ggufTok) {
        const text = msg.text || '';
        const tEnc0 = performance.now();
        const ids = ggufTok.encode(text, { addBos: false });
        const encMs = Math.max(0.001, performance.now() - tEnc0);
        const tDec0 = performance.now();
        const back = ggufTok.decode(ids);
        const decMs = Math.max(0.001, performance.now() - tDec0);
        const pieces = ids.slice(0, 200).map((tid) => ({ id: tid, text: ggufTok.decode([tid]) }));
        postMessage({
          id,
          ok: true,
          res: {
            inputBytes: enc.encode(text).length,
            ids,
            pieces,
            roundtripOk: back.trim() === text.trim(),
            encMs: Number(encMs.toFixed(3)),
            encMbS: Number(((enc.encode(text).length / 1e6) / (encMs / 1000)).toFixed(2)),
            decMs: Number(decMs.toFixed(3)),
            decMtokS: Number(((ids.length / 1e6) / (decMs / 1000)).toFixed(2)),
            source: ggufTok.source,
          },
        });
      } else {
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
            source: 'hf-bpe',
          },
        });
      }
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

      progress(92, 'Lossless Suffix N-gram SpecDecode...');
      const sp = runBenchJson(8, 4);

      progress(95, 'Lazy-loading AlienFSM side-module (Suites 9–12)...');
      ensureFsmWasm().then(() => {
        const runFsmBench = (sid, param) => {
          const t0 = performance.now();
          const json = JSON.parse(fsmReadUtf8((p, c) => fsmExports.ac_fsm_run_bench(sid, param, p, c), 4096));
          return { json, dtMs: performance.now() - t0 };
        };
        const trie = runFsmBench(9, 500);
        const tag = runFsmBench(10, 50);
        const gproj = runFsmBench(11, 50);
        const codeGram = runFsmBench(12, 0);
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
            trie_mask: { ...trie.json, total_ms: Number(trie.dtMs.toFixed(2)), us_per_lookup: Number(((trie.dtMs * 1000) / Math.max(1, trie.json.lookups || 1000)).toFixed(2)) },
            tag_dispatch: { ...tag.json, total_ms: Number(tag.dtMs.toFixed(2)) },
            gproj_noghost: { ...gproj.json, total_ms: Number(gproj.dtMs.toFixed(2)) },
            code_grammars: { ...codeGram.json, total_ms: Number(codeGram.dtMs.toFixed(2)) },
            fsm_meta: fsmMeta,
          },
        });
      }).catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
      return;
    } else if (cmd === 'modelInfo') {
      postMessage({ id, ok: true, res: modelInfo() });
    } else {
      throw new Error(`Unknown worker cmd: ${cmd}`);
    }
  } catch (err) {
    postMessage({ id, ok: false, err: err.message || String(err) });
  }
}

if (typeof self !== 'undefined') {
  self.onmessage = (ev) => handleMessage(ev.data);
}
export { handleMessage };
