// web/worker.js -- Web Worker hosting alien_candle.wasm (0 host imports, WASM v128 SIMD).
// Keeps all LLM inference, GGUF parsing, OPFS caching, KV snapshots, tokenization, and benchmarks off the UI main thread.
import { OpfsModelCache } from './opfs_cache.js';

const enc = new TextEncoder();
const dec = new TextDecoder();
const opfsCache = new OpfsModelCache();

let e = null;
let wasmMeta = null;
let ggufVocab = null;

export function formatChat(messages, template = 'chatml') {
  if (!Array.isArray(messages)) throw new TypeError('messages must be an array');
  const tpl = String(template || 'raw').toLowerCase();
  if (tpl === 'raw') {
    return messages.map((m) => String(m?.content ?? '')).join('\n');
  }
  if (tpl === 'chatml') {
    let out = '';
    for (const msg of messages) {
      const role = String(msg?.role || 'user');
      const content = String(msg?.content ?? '');
      out += `<|im_start|>${role}\n${content}<|im_end|>\n`;
    }
    out += '<|im_start|>assistant\n';
    return out;
  }
  if (tpl === 'llama3') {
    let out = '<|begin_of_text|>';
    for (const msg of messages) {
      const role = String(msg?.role || 'user');
      const content = String(msg?.content ?? '');
      out += `<|start_header_id|>${role}<|end_header_id|>\n\n${content}<|eot_id|>`;
    }
    out += '<|start_header_id|>assistant<|end_header_id|>\n\n';
    return out;
  }
  throw new Error(`Unsupported chat template: "${template}" (expected 'raw', 'chatml', or 'llama3')`);
}

function isCacheableUrl(url) {
  if (!url || typeof url !== 'string') return false;
  if (url.startsWith('data:') || url.startsWith('blob:')) return false;
  return true;
}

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

// Parse GGUF v2/v3 metadata header in pure JS to enable SentencePiece prompt encoding
// for embedded-vocab GGUF models (e.g., stories260K.gguf, stories15M-q4_0.gguf, mini_llama_q8.gguf).
function parseGgufVocab(u8) {
  try {
    if (u8.byteLength < 24) return null;
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    if (u8[0] !== 0x47 || u8[1] !== 0x47 || u8[2] !== 0x55 || u8[3] !== 0x46) return null;
    const ver = dv.getUint32(4, true);
    if (ver < 2 || ver > 3) return null;
    let off = 16; // magic(4) + ver(4) + tensor_count(8)
    const nkv = Number(dv.getBigUint64(off, true));
    off += 8;
    const readStr = () => {
      if (off + 8 > u8.byteLength) throw new Error('eof');
      const n = Number(dv.getBigUint64(off, true));
      off += 8;
      if (n < 0 || off + n > u8.byteLength) throw new Error('eof');
      const s = dec.decode(u8.subarray(off, off + n));
      off += n;
      return s;
    };
    const skipVal = (t) => {
      if (t === 0 || t === 1 || t === 7) off += 1;
      else if (t === 2 || t === 3) off += 2;
      else if (t === 4 || t === 5 || t === 6) off += 4;
      else if (t === 10 || t === 11 || t === 12) off += 8;
      else if (t === 8) readStr();
      else if (t === 9) {
        const et = dv.getUint32(off, true); off += 4;
        const n = Number(dv.getBigUint64(off, true)); off += 8;
        if (et === 0 || et === 1 || et === 7) off += n;
        else if (et === 2 || et === 3) off += n * 2;
        else if (et === 4 || et === 5 || et === 6) off += n * 4;
        else if (et === 10 || et === 11 || et === 12) off += n * 8;
        else for (let i = 0; i < n; i++) skipVal(et);
      } else {
        throw new Error('bad type');
      }
    };
    let tokens = null;
    let bosId = -1;
    let eosId = 2;
    let modelType = 'llama';
    for (let i = 0; i < nkv; i++) {
      if (off + 8 > u8.byteLength) break;
      const key = readStr();
      const vt = dv.getUint32(off, true);
      off += 4;
      if (key === 'tokenizer.ggml.tokens' && vt === 9) {
        const et = dv.getUint32(off, true); off += 4;
        const n = Number(dv.getBigUint64(off, true)); off += 8;
        if (et !== 8 || n > 300000) return null;
        tokens = new Array(n);
        for (let j = 0; j < n; j++) tokens[j] = readStr();
      } else if (key === 'tokenizer.ggml.bos_token_id' && (vt === 4 || vt === 5)) {
        bosId = dv.getUint32(off, true); off += 4;
      } else if (key === 'tokenizer.ggml.eos_token_id' && (vt === 4 || vt === 5)) {
        eosId = dv.getUint32(off, true); off += 4;
      } else if (key === 'tokenizer.ggml.model' && vt === 8) {
        modelType = readStr();
      } else {
        skipVal(vt);
      }
    }
    if (!tokens || tokens.length === 0) return null;
    const tokenToId = new Map();
    const byteToId = new Map();
    let maxTokenLen = 1;
    let hasSp = false;
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (!tokenToId.has(tok)) tokenToId.set(tok, i);
      if (tok.includes('\u2581')) hasSp = true;
      if (tok.length <= 48 && tok.length > maxTokenLen) maxTokenLen = tok.length;
      if (tok.length === 6 && tok.startsWith('<0x') && tok.endsWith('>')) {
        const bv = parseInt(tok.slice(3, 5), 16);
        if (Number.isFinite(bv)) byteToId.set(bv, i);
      }
    }
    if (bosId < 0 && tokenToId.has('<s>')) bosId = tokenToId.get('<s>');
    if (bosId >= tokens.length) bosId = -1;
    return { tokens, tokenToId, byteToId, maxTokenLen, hasSp, bosId, eosId, modelType };
  } catch {
    return null;
  }
}

function encodeWithGgufVocab(text, vocab) {
  const ids = [];
  if (vocab.bosId >= 0) ids.push(vocab.bosId);
  if (!text || text.length === 0) return ids.length > 0 ? ids : [1];
  const norm = vocab.hasSp
    ? (text.startsWith(' ') || text.startsWith('\u2581') ? text : ` ${text}`).replace(/ /g, '\u2581').replace(/\n/g, '<0x0A>')
    : text;
  let i = 0;
  while (i < norm.length) {
    const maxL = Math.min(vocab.maxTokenLen, norm.length - i);
    let matchedId = -1;
    let matchedLen = 0;
    for (let l = maxL; l >= 1; l--) {
      const cand = norm.slice(i, i + l);
      const id = vocab.tokenToId.get(cand);
      if (id !== undefined) {
        matchedId = id;
        matchedLen = l;
        break;
      }
    }
    if (matchedId >= 0) {
      ids.push(matchedId);
      i += matchedLen;
    } else {
      const ch = norm[i];
      const bs = enc.encode(ch);
      for (const b of bs) {
        const bid = vocab.byteToId.get(b);
        if (bid !== undefined) ids.push(bid);
      }
      i += 1;
    }
  }
  return ids.length > 0 ? ids : [vocab.bosId >= 0 ? vocab.bosId : 1];
}

function formatPiece(piece, isGgufSp) {
  if (!isGgufSp) return piece;
  return piece
    .replaceAll('<s>', '')
    .replaceAll('</s>', '')
    .replaceAll('\u2581', ' ')
    .replaceAll('<0x0A>', '\n');
}

function modelInfo() {
  const raw = JSON.parse(readUtf8((p, c) => e.ac_wasm_model_info(p, c), 512));
  return {
    ...raw,
    hasKvSnapshot: Boolean(
      typeof e.ac_wasm_kv_save_snapshot === 'function' &&
      typeof e.ac_wasm_kv_load_snapshot === 'function'
    ),
  };
}

function currentTokenizerSource(info) {
  if (info.has_tokenizer) return 'hf-bpe';
  if (info.has_gguf_vocab && ggufVocab) return ggufVocab.hasSp ? 'gguf-sp' : 'gguf-vocab';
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
  const coldMs = performance.now() - t0;
  wasmMeta = {
    abi: e.ac_wasm_abi_version(),
    rawBytes: bytes.byteLength,
    imports: imports.length,
    coldMs: Number(coldMs.toFixed(2)),
    memoryBytes: e.memory.buffer.byteLength,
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

function loadGgufBytes(u8, quantMode) {
  const t0 = performance.now();
  const qm = quantMode === undefined || quantMode === null ? 0 : (quantMode | 0);
  const rc = withBytes(u8, (p, n) => e.ac_wasm_load_gguf(p, n, qm));
  if (rc !== 0) throw new Error(`load_gguf rc=${rc} (quantMode=${qm}) ${lastError()}`);
  const parsed = parseGgufVocab(u8);
  const info = modelInfo();
  ggufVocab = info.has_gguf_vocab ? parsed : null;
  return {
    loadMs: Number((performance.now() - t0).toFixed(2)),
    bytes: u8.byteLength,
    quantMode: qm,
    info,
    hasGgufSp: Boolean(ggufVocab?.hasSp),
    tokenizerSource: currentTokenizerSource(info),
  };
}

function loadTokenizerBytes(u8) {
  const t0 = performance.now();
  const vocab = withBytes(u8, (p, n) => e.ac_wasm_load_tokenizer(p, n));
  if (vocab < 0) throw new Error(`load_tokenizer rc=${vocab} ${lastError()}`);
  ggufVocab = null;
  const info = modelInfo();
  return {
    vocab,
    loadMs: Number((performance.now() - t0).toFixed(2)),
    bytes: u8.byteLength,
    info,
    tokenizerSource: currentTokenizerSource(info),
  };
}

function encodePrompt(promptText, fallbackIds) {
  const info = modelInfo();
  if (info.has_tokenizer && promptText && promptText.length > 0) {
    const u8 = enc.encode(promptText);
    const ids = readI32s((op, oc) => withBytes(u8, (ip, il) => e.ac_wasm_encode(ip, il, op, oc)), 128);
    if (ids.length > 0) return { ids, source: 'hf-bpe', isGgufSp: false };
  }
  if (!info.has_tokenizer && ggufVocab) {
    const ids = encodeWithGgufVocab(promptText || '', ggufVocab);
    return { ids, source: ggufVocab.hasSp ? 'gguf-sp' : 'gguf-vocab', isGgufSp: ggufVocab.hasSp };
  }
  const fb = fallbackIds && fallbackIds.length > 0 ? fallbackIds : [1, 2, 3, 4];
  return { ids: fb, source: 'fallback', isGgufSp: false };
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
  if (cmd === 'loadGgufUrl') {
    const label = msg.label || 'model.gguf';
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
          postMessage({
            id,
            progress: true,
            phase: 'cache',
            loaded: u8.byteLength,
            total: u8.byteLength,
            pct: 92,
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
            pct,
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
      postMessage({ id, progress: true, phase: 'parse', loaded: u8.byteLength, total: u8.byteLength, pct: 98, label: `Loading ${label} (qmode=${msg.quantMode ?? 0}) in WASM...` });
      const loadedRes = loadGgufBytes(u8, msg.quantMode ?? 0);
      postMessage({ id, progress: true, phase: 'done', loaded: u8.byteLength, total: u8.byteLength, pct: 100, label: `Ready: ${label}${cacheHit ? ' (OPFS cache)' : ''}` });
      postMessage({ id, ok: true, res: { dlMs: Number(dlMs.toFixed(1)), cacheHit, ...loadedRes } });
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
          postMessage({
            id,
            progress: true,
            phase: 'cache',
            loaded: u8.byteLength,
            total: u8.byteLength,
            pct: 92,
            label: `OPFS Cache HIT: ${label} (${(u8.byteLength / 1e6).toFixed(2)} MB)`,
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
            pct,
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
      postMessage({ id, progress: true, phase: 'parse', loaded: u8.byteLength, total: u8.byteLength, pct: 98, label: `Building Byte-Radix Trie for ${label}...` });
      const loadedRes = loadTokenizerBytes(u8);
      postMessage({ id, progress: true, phase: 'done', loaded: u8.byteLength, total: u8.byteLength, pct: 100, label: `Ready: ${label}${cacheHit ? ' (OPFS cache)' : ''}` });
      postMessage({ id, ok: true, res: { dlMs: Number(dlMs.toFixed(1)), cacheHit, ...loadedRes } });
    })().catch((err) => postMessage({ id, ok: false, err: err.message || String(err) }));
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
      const t0 = performance.now();
      const rc = e.ac_wasm_init_synthetic(vocab, hidden, inter, layers, heads, kvHeads, quantMode, seed);
      if (rc !== 0) throw new Error(`init_synthetic rc=${rc} ${lastError()}`);
      ggufVocab = null;
      const info = modelInfo();
      postMessage({
        id,
        ok: true,
        res: { loadMs: Number((performance.now() - t0).toFixed(2)), info, tokenizerSource: currentTokenizerSource(info) },
      });
    } else if (cmd === 'loadGguf') {
      const u8 = msg.buffer instanceof Uint8Array ? msg.buffer : new Uint8Array(msg.buffer);
      postMessage({ id, ok: true, res: loadGgufBytes(u8, msg.quantMode ?? 0) });
    } else if (cmd === 'loadTokenizer') {
      const u8 = msg.buffer instanceof Uint8Array ? msg.buffer : new Uint8Array(msg.buffer);
      postMessage({ id, ok: true, res: loadTokenizerBytes(u8) });
    } else if (cmd === 'resetKv') {
      const rc = e.ac_wasm_reset_kv();
      if (rc !== 0) throw new Error(`reset_kv rc=${rc}`);
      postMessage({ id, ok: true, res: { info: modelInfo() } });
    } else if (cmd === 'kvSaveSnapshot') {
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
    } else if (cmd === 'generate') {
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
      const stopStrings = Array.isArray(msg.stopStrings)
        ? msg.stopStrings
        : (tpl === 'llama3'
          ? ['<|eot_id|>', '<|end_of_text|>']
          : (tpl === 'chatml' ? ['<|im_end|>', '</s>'] : []));

      const rcRst = e.ac_wasm_reset_kv();
      if (rcRst !== 0) throw new Error(`reset_kv rc=${rcRst}`);
      const encRes = encodePrompt(formattedPrompt, fallbackIds);
      const ids = encRes.ids;
      const isGgufSp = encRes.isGgufSp;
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
      const firstPiece = formatPiece(decodeIds([tok]), isGgufSp);
      let accum = firstPiece;
      postMessage({
        id,
        stream: true,
        promptIds: ids,
        tok,
        piece: firstPiece,
        step: 1,
        prefillMs: Number(prefillMs.toFixed(2)),
        decodeTokS: 0,
        tokenizerSource: encRes.source,
      });

      let stopped = stopStrings.length > 0 && stopStrings.some((s) => s && accum.includes(s));
      for (let i = 1; i < maxTokens && !stopped; i++) {
        tok = e.ac_wasm_step(tok, tm, topK | 0, pm, mm, rm, -1);
        if (tok < 0) throw new Error(`step rc=${tok} ${lastError()}`);
        genIds.push(tok);
        const dt = Math.max(0.001, performance.now() - tDec0);
        const piece = formatPiece(decodeIds([tok]), isGgufSp);
        accum += piece;
        postMessage({
          id,
          stream: true,
          tok,
          piece,
          step: i + 1,
          prefillMs: Number(prefillMs.toFixed(2)),
          decodeTokS: Number(((i * 1000) / dt).toFixed(2)),
          tokenizerSource: encRes.source,
        });
        if (stopStrings.length > 0 && stopStrings.some((s) => s && accum.includes(s))) {
          stopped = true;
        }
      }
      const totalDecMs = Math.max(0.001, performance.now() - tDec0);
      postMessage({
        id,
        ok: true,
        res: {
          promptIds: ids,
          formattedPrompt,
          chatTemplate: tpl,
          genIds,
          text: formatPiece(decodeIds(genIds), isGgufSp),
          prefillMs: Number(prefillMs.toFixed(2)),
          decodeMs: Number(totalDecMs.toFixed(2)),
          tokS: Number(((genIds.length * 1000) / (prefillMs + totalDecMs)).toFixed(2)),
          decodeTokS: Number((((genIds.length - 1) * 1000) / totalDecMs).toFixed(2)),
          tokenizerSource: encRes.source,
          info: modelInfo(),
        },
      });
    } else if (cmd === 'specDecode') {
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
          text: formatPiece(decodeIds(json.tokens), encRes.isGgufSp),
          totalMs: Number(dtMs.toFixed(2)),
          tokS: Number(((json.tokens.length * 1000) / Math.max(0.001, dtMs)).toFixed(2)),
          tokenizerSource: encRes.source,
        },
      });
    } else if (cmd === 'tokenize') {
      const info = modelInfo();
      if (!info.has_tokenizer && ggufVocab) {
        const text = msg.text || '';
        const tEnc0 = performance.now();
        const ids = encodeWithGgufVocab(text, ggufVocab);
        const encMs = Math.max(0.001, performance.now() - tEnc0);
        const tDec0 = performance.now();
        const back = formatPiece(decodeIds(ids), ggufVocab.hasSp);
        const decMs = Math.max(0.001, performance.now() - tDec0);
        const pieces = ids.slice(0, 200).map((tid) => ({ id: tid, text: formatPiece(decodeIds([tid]), ggufVocab.hasSp) }));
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
            source: ggufVocab.hasSp ? 'gguf-sp' : 'gguf-vocab',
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

if (typeof self !== 'undefined') {
  self.onmessage = (ev) => handleMessage(ev.data);
}
export { handleMessage };
