// web/sdk/alien_candle_sdk.js -- Zero-dep JS ESM SDK for alien-candle (Browser & Node v24).
//
// Hides all WASM pointer/malloc/C-ABI internals behind a clean async API:
//   - AlienCandle.create({ wasmUrl, wasmBytes, backend: 'auto' | 'webgpu' | 'wasm', cache: true })
//   - loadGGUF(source, { quantMode, onProgress })
//   - loadTokenizer(source)
//   - initSynthetic(cfg)
//   - formatChat(messages, template = 'chatml' | 'llama3')
//   - generate(prompt, opts)  (AsyncGenerator yielding { tokenId, text, tokPerSec })
//   - chat(messages, opts)    (AsyncGenerator with template formatting + EOS stop)
//   - saveKvSnapshot(), loadKvSnapshot(bytes), dispose()

import { OpfsModelCache } from '../opfs_cache.js';
import { WebGpuLlamaEngine, isWebGpuAvailable, parseGgufHeader } from '../webgpu_engine.js';

const enc = new TextEncoder();
const dec = new TextDecoder();

const isNodeLike = () =>
  typeof process !== 'undefined' && Boolean(process.versions?.node);

/**
 * Formats chat messages into either 'chatml' (Qwen2 / SmolLM2) or 'llama3' prompt format.
 */
export function formatChat(messages, template = 'chatml') {
  if (!Array.isArray(messages)) throw new TypeError('messages must be an array');
  const tpl = String(template || 'chatml').toLowerCase();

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

  throw new Error(`Unsupported chat template: "${template}" (expected 'chatml' or 'llama3')`);
}

function buildGgufVocabIndex(u8) {
  try {
    const header = parseGgufHeader(u8);
    if (!header.vocab || !Array.isArray(header.vocab.tokens) || header.vocab.tokens.length === 0) {
      return null;
    }
    const { tokens, bosId: rawBos, eosId: rawEos, modelType } = header.vocab;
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
    let bosId = rawBos;
    if (bosId < 0 && tokenToId.has('<s>')) bosId = tokenToId.get('<s>');
    if (bosId >= tokens.length) bosId = -1;
    const eosId = Number.isInteger(rawEos) && rawEos >= 0 && rawEos < tokens.length ? rawEos : -1;
    return { tokens, tokenToId, byteToId, maxTokenLen, hasSp, bosId, eosId, modelType, arch: header.arch };
  } catch {
    return null;
  }
}

function encodeWithGgufVocab(text, vocab) {
  const ids = [];
  if (vocab.bosId >= 0) ids.push(vocab.bosId);
  if (!text || text.length === 0) return ids.length > 0 ? ids : [1];
  const norm = vocab.hasSp
    ? (text.startsWith(' ') || text.startsWith('\u2581') ? text : ` ${text}`)
        .replace(/ /g, '\u2581')
        .replace(/\n/g, '<0x0A>')
    : text;
  let i = 0;
  while (i < norm.length) {
    const maxL = Math.min(vocab.maxTokenLen, norm.length - i);
    let matchedId = -1;
    let matchedLen = 0;
    for (let l = maxL; l >= 1; l--) {
      const id = vocab.tokenToId.get(norm.slice(i, i + l));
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
      const bs = enc.encode(norm[i]);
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

async function readLocalFileNode(source) {
  const fs = await import('node:fs/promises');
  const urlMod = await import('node:url');
  const filePath = source instanceof URL
    ? urlMod.fileURLToPath(source)
    : (source.startsWith('file://') ? urlMod.fileURLToPath(source) : source);
  const buf = await fs.readFile(filePath);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

async function loadSourceBytes(source, { cache = null, onProgress = null } = {}) {
  if (source instanceof Uint8Array) return source;
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  if (ArrayBuffer.isView(source)) {
    return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
  }
  if (source instanceof URL || typeof source === 'string') {
    const key = source instanceof URL ? source.href : source;
    const isHttp = /^https?:\/\//i.test(key);
    const isFileUrl = /^file:\/\//i.test(key);
    if (!isHttp && isNodeLike() && (isFileUrl || !/^(\.{0,2}\/)/.test(key) || typeof globalThis.window === 'undefined')) {
      try {
        const u8 = await readLocalFileNode(source);
        onProgress?.({ phase: 'done', loaded: u8.byteLength, total: u8.byteLength, pct: 100 });
        return u8;
      } catch (err) {
        if (isFileUrl) throw err;
        // Fall through to fetch for relative URLs in browser-like test environments.
      }
    }

    if (cache && isHttp) {
      const cached = await cache.get(key);
      if (cached) {
        onProgress?.({ phase: 'cache', loaded: cached.byteLength, total: cached.byteLength, pct: 100 });
        return cached;
      }
    }

    const resp = await fetch(key);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${key}`);
    const total = parseInt(resp.headers?.get?.('content-length') || '0', 10) || 0;
    let out;
    if (resp.body && typeof resp.body.getReader === 'function') {
      const reader = resp.body.getReader();
      const chunks = [];
      let loaded = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        const pct = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 50;
        onProgress?.({ phase: 'download', loaded, total, pct });
      }
      out = new Uint8Array(loaded);
      let pos = 0;
      for (const c of chunks) { out.set(c, pos); pos += c.byteLength; }
    } else {
      out = new Uint8Array(await resp.arrayBuffer());
    }
    onProgress?.({ phase: 'done', loaded: out.byteLength, total: total || out.byteLength, pct: 100 });
    if (cache && isHttp) {
      await cache.put(key, out);
    }
    return out;
  }
  throw new TypeError('Unsupported source type (expected Uint8Array, ArrayBuffer, URL, or string)');
}

function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

export class AlienCandle {
  constructor({ exportsObj, backend, webgpuEngine = null, opfsCache = null }) {
    this._e = exportsObj;
    this._backend = backend;
    this._webgpu = webgpuEngine;
    this._cache = opfsCache;
    this._ggufVocab = null;
    this._modelLoadedOnWebGpu = false;
    this._disposed = false;
  }

  /**
   * Creates and initializes an AlienCandle SDK instance.
   */
  static async create({ wasmUrl, wasmBytes, backend = 'auto', cache = true } = {}) {
    const reqBackend = String(backend || 'auto').toLowerCase();
    if (!['auto', 'webgpu', 'wasm'].includes(reqBackend)) {
      throw new Error(`Invalid backend: "${backend}" (expected 'auto', 'webgpu', or 'wasm')`);
    }

    let opfsCache = null;
    if (cache) {
      const c = new OpfsModelCache();
      if (c.isSupported()) opfsCache = c;
    }

    let webgpuEngine = null;
    let activeBackend = 'wasm';
    if (reqBackend === 'webgpu') {
      const ok = await isWebGpuAvailable();
      if (!ok) throw new Error('WebGPU backend requested but navigator.gpu adapter is unavailable');
      webgpuEngine = new WebGpuLlamaEngine();
      await webgpuEngine.init();
      activeBackend = 'webgpu';
    } else if (reqBackend === 'auto') {
      if (await isWebGpuAvailable()) {
        try {
          webgpuEngine = new WebGpuLlamaEngine();
          await webgpuEngine.init();
          activeBackend = 'webgpu';
        } catch {
          webgpuEngine = null;
          activeBackend = 'wasm';
        }
      }
    }

    // Always instantiate WASM runtime so tokenization, synthetic models, KV snapshots,
    // and automatic CPU fallback work seamlessly on all platforms.
    let bytes;
    if (wasmBytes) {
      bytes = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
    } else {
      const targetUrl = wasmUrl || new URL('../alien_candle.wasm', import.meta.url);
      bytes = await loadSourceBytes(targetUrl, { cache: opfsCache });
    }
    const mod = await WebAssembly.compile(bytes);
    const imports = WebAssembly.Module.imports(mod);
    if (imports.length !== 0) {
      throw new Error(`Unexpected WASM host imports: ${imports.length} (expected 0)`);
    }
    const inst = await WebAssembly.instantiate(mod, {});
    return new AlienCandle({
      exportsObj: inst.exports,
      backend: activeBackend,
      webgpuEngine,
      opfsCache,
    });
  }

  _assertAlive() {
    if (this._disposed) throw new Error('AlienCandle instance has been disposed');
  }

  get backend() {
    return this._backend;
  }

  // ---- Internal WASM memory helpers (hidden from consumers) ----

  _alloc(sz) {
    const n = Math.max(1, sz | 0);
    const p = this._e.alien_wasm_alloc(n);
    if (p <= 0) throw new Error(`WASM allocation failed (${n} bytes)`);
    return { p, n };
  }

  _free(buf) {
    this._e.alien_wasm_free(buf.p, buf.n);
  }

  _withBytes(u8, fn) {
    const a = this._alloc(u8.byteLength);
    try {
      new Uint8Array(this._e.memory.buffer, a.p, u8.byteLength).set(u8);
      return fn(a.p, u8.byteLength);
    } finally {
      this._free(a);
    }
  }

  _withI32s(arr, fn) {
    const len = arr.length;
    const bytes = new Uint8Array(Math.max(4, len * 4));
    const dv = new DataView(bytes.buffer);
    for (let i = 0; i < len; i++) dv.setInt32(i * 4, arr[i] | 0, true);
    const a = this._alloc(bytes.length);
    try {
      new Uint8Array(this._e.memory.buffer, a.p, bytes.length).set(bytes);
      return fn(a.p, len);
    } finally {
      this._free(a);
    }
  }

  _lastError() {
    try {
      const p = this._e.alien_last_error ? this._e.alien_last_error() : 0;
      if (!p) return '';
      const u8 = new Uint8Array(
        this._e.memory.buffer,
        p,
        Math.min(256, this._e.memory.buffer.byteLength - p),
      );
      const z = u8.indexOf(0);
      return dec.decode(z >= 0 ? u8.subarray(0, z) : u8);
    } catch {
      return '';
    }
  }

  _readBytes(fnCall, initCap = 1024) {
    let cap = Math.max(1, initCap);
    for (let attempt = 0; attempt < 6; attempt++) {
      const a = this._alloc(cap);
      try {
        const rc = fnCall(a.p, cap);
        if (rc === -6) {
          const need = this._e.ac_wasm_last_needed();
          cap = Math.max(cap + 1, need);
          continue;
        }
        if (rc < 0) throw new Error(`WASM call failed (rc=${rc}) ${this._lastError()}`);
        // Copy out before freeing linear memory region.
        return new Uint8Array(this._e.memory.buffer, a.p, rc).slice();
      } finally {
        this._free(a);
      }
    }
    throw new Error('Exceeded WASM -6 buffer resize retries');
  }

  _readUtf8(fnCall, initCap = 1024) {
    return dec.decode(this._readBytes(fnCall, initCap));
  }

  _readI32s(fnCall, initCap = 128) {
    let cap = Math.max(1, initCap);
    for (let attempt = 0; attempt < 6; attempt++) {
      const a = this._alloc(cap * 4);
      try {
        const rc = fnCall(a.p, cap);
        if (rc === -6) {
          cap = Math.max(cap + 1, Math.ceil(this._e.ac_wasm_last_needed() / 4));
          continue;
        }
        if (rc < 0) throw new Error(`WASM encode failed (rc=${rc}) ${this._lastError()}`);
        const dv = new DataView(this._e.memory.buffer, a.p, rc * 4);
        const out = new Array(rc);
        for (let i = 0; i < rc; i++) out[i] = dv.getInt32(i * 4, true);
        return out;
      } finally {
        this._free(a);
      }
    }
    throw new Error('Exceeded WASM encode -6 resize retries');
  }

  // ---- Public API ----

  supportsKvSnapshot() {
    return Boolean(
      this._e &&
      typeof this._e.ac_wasm_kv_save_snapshot === 'function' &&
      typeof this._e.ac_wasm_kv_load_snapshot === 'function',
    );
  }

  getInfo() {
    this._assertAlive();
    const raw = JSON.parse(this._readUtf8((p, c) => this._e.ac_wasm_model_info(p, c), 512));
    const tokenizerSource = raw.has_tokenizer
      ? 'hf-bpe'
      : (raw.has_gguf_vocab && this._ggufVocab ? (this._ggufVocab.hasSp ? 'gguf-sp' : 'gguf-vocab') : 'fallback');
    return {
      ...raw,
      backend: this._modelLoadedOnWebGpu ? 'webgpu' : 'wasm',
      webgpuReady: Boolean(this._webgpu?.device),
      hasKvSnapshot: this.supportsKvSnapshot(),
      tokenizerSource,
    };
  }

  async initSynthetic(cfg = {}) {
    this._assertAlive();
    const {
      vocab = 2048,
      hidden = 128,
      inter = 256,
      layers = 2,
      heads = 4,
      kvHeads = 2,
      quantMode = 0,
      seed = 42,
    } = cfg;
    const rc = this._e.ac_wasm_init_synthetic(
      vocab | 0,
      hidden | 0,
      inter | 0,
      layers | 0,
      heads | 0,
      kvHeads | 0,
      quantMode | 0,
      seed | 0,
    );
    if (rc !== 0) throw new Error(`initSynthetic failed (rc=${rc}) ${this._lastError()}`);
    this._ggufVocab = null;
    this._modelLoadedOnWebGpu = false;
    return this.getInfo();
  }

  async loadGGUF(source, { quantMode = 1, onProgress = null } = {}) {
    this._assertAlive();
    const u8 = await loadSourceBytes(source, { cache: this._cache, onProgress });
    this._ggufVocab = buildGgufVocabIndex(u8);

    // Optional WebGPU execution path when active backend is WebGPU and kernel set supports model quants.
    if (this._webgpu && this._backend === 'webgpu') {
      try {
        await this._webgpu.loadGguf(u8);
        this._modelLoadedOnWebGpu = true;
      } catch {
        this._modelLoadedOnWebGpu = false;
      }
    }

    let qm = quantMode;
    let rc;
    if (qm === 'auto') {
      rc = this._withBytes(u8, (p, n) => this._e.ac_wasm_load_gguf(p, n, 5));
      if (rc === -2) {
        qm = 1;
        rc = this._withBytes(u8, (p, n) => this._e.ac_wasm_load_gguf(p, n, qm));
      } else {
        qm = 5;
      }
    } else {
      rc = this._withBytes(u8, (p, n) => this._e.ac_wasm_load_gguf(p, n, qm | 0));
    }
    if (rc !== 0) throw new Error(`loadGGUF failed (rc=${rc}, quantMode=${qm}) ${this._lastError()}`);

    const info = this.getInfo();
    if (!info.has_gguf_vocab) this._ggufVocab = null;
    return info;
  }

  async loadTokenizer(source) {
    this._assertAlive();
    const u8 = await loadSourceBytes(source, { cache: this._cache });
    const vocab = this._withBytes(u8, (p, n) => this._e.ac_wasm_load_tokenizer(p, n));
    if (vocab < 0) throw new Error(`loadTokenizer failed (rc=${vocab}) ${this._lastError()}`);
    this._ggufVocab = null;
    return { vocab, info: this.getInfo() };
  }

  resetKv() {
    this._assertAlive();
    if (this._webgpu && this._modelLoadedOnWebGpu) this._webgpu.resetKv();
    const rc = this._e.ac_wasm_reset_kv();
    if (rc !== 0) throw new Error(`resetKv failed (rc=${rc}) ${this._lastError()}`);
  }

  encode(text) {
    this._assertAlive();
    const rawInfo = JSON.parse(this._readUtf8((p, c) => this._e.ac_wasm_model_info(p, c), 512));
    if (rawInfo.has_tokenizer) {
      const u8 = enc.encode(String(text ?? ''));
      return this._readI32s((op, oc) => this._withBytes(u8, (ip, il) => this._e.ac_wasm_encode(ip, il, op, oc)), 128);
    }
    if (this._ggufVocab) {
      return encodeWithGgufVocab(String(text ?? ''), this._ggufVocab);
    }
    // Deterministic fallback for synthetic models without an attached tokenizer.
    const vocab = Math.max(1, rawInfo.vocab || 1);
    const bytes = enc.encode(String(text ?? ''));
    if (bytes.length === 0) return [1 % vocab];
    const ids = new Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) ids[i] = bytes[i] % vocab;
    return ids;
  }

  decode(ids) {
    this._assertAlive();
    if (!Array.isArray(ids) || ids.length === 0) return '';
    const isGgufSp = Boolean(this._ggufVocab?.hasSp);
    const raw = this._readUtf8(
      (op, oc) => this._withI32s(ids, (ip, il) => this._e.ac_wasm_decode(ip, il, op, oc)),
      Math.max(64, ids.length * 16),
    );
    return formatPiece(raw, isGgufSp);
  }

  formatChat(messages, template = 'chatml') {
    return formatChat(messages, template);
  }

  async *generate(prompt, opts = {}) {
    this._assertAlive();
    const {
      maxTokens = 64,
      temperature = 0,
      topK = 0,
      topP = 0,
      minP = 0,
      repeatPenalty = 1.0,
      seed = 42,
      stopTokenIds = [],
      stopStrings = [],
      resetKv = true,
      signal = null,
    } = opts;

    if (maxTokens <= 0) return;
    if (resetKv) this.resetKv();

    const promptIds = Array.isArray(prompt) ? prompt.map((x) => x | 0) : this.encode(String(prompt ?? ''));
    if (promptIds.length === 0) promptIds.push(1);

    const stopSet = new Set(stopTokenIds);
    const tm = Math.round(temperature * 1000);
    const pm = Math.round(topP * 1000);
    const mm = Math.round(minP * 1000);
    const rm = Math.round(repeatPenalty * 1000);

    const useWebGpu = Boolean(this._webgpu && this._modelLoadedOnWebGpu && temperature <= 0);
    const t0 = nowMs();

    let tok;
    if (useWebGpu) {
      tok = await this._webgpu.prefill(promptIds);
    } else {
      tok = this._withI32s(promptIds, (p, n) =>
        this._e.ac_wasm_prefill(p, n, tm, topK | 0, pm, mm, rm, seed | 0),
      );
    }
    if (tok < 0) throw new Error(`prefill failed (rc=${tok}) ${this._lastError()}`);

    const tDecStart = nowMs();
    let emitted = 0;
    let accum = '';

    for (let i = 0; i < maxTokens; i++) {
      if (signal?.aborted) break;
      if (i > 0) {
        tok = useWebGpu
          ? await this._webgpu.step(tok)
          : this._e.ac_wasm_step(tok, tm, topK | 0, pm, mm, rm, -1);
        if (tok < 0) throw new Error(`step failed (rc=${tok}) ${this._lastError()}`);
      }
      if (stopSet.has(tok)) break;

      const text = this.decode([tok]);
      emitted++;
      const dtMs = Math.max(0.001, (i === 0 ? (nowMs() - t0) : (nowMs() - tDecStart)));
      const tokPerSec = Number((((i === 0 ? 1 : emitted - 1) * 1000) / dtMs).toFixed(2));
      accum += text;

      yield { tokenId: tok, text, tokPerSec };

      if (stopStrings.length > 0 && stopStrings.some((s) => s && accum.includes(s))) {
        break;
      }
    }
  }

  async *chat(messages, opts = {}) {
    this._assertAlive();
    const template = opts.template || 'chatml';
    const prompt = formatChat(messages, template);

    const stopTokenIds = new Set(opts.stopTokenIds || []);
    if (this._ggufVocab && this._ggufVocab.eosId >= 0) {
      stopTokenIds.add(this._ggufVocab.eosId);
    }
    // Resolve template stop tokens if present in tokenizer/GGUF vocab.
    const defaultStopStrings = template === 'llama3'
      ? ['<|eot_id|>', '<|end_of_text|>']
      : ['<|im_end|>', '</s>'];
    const stopStrings = Array.from(new Set([...defaultStopStrings, ...(opts.stopStrings || [])]));

    for await (const chunk of this.generate(prompt, {
      ...opts,
      stopTokenIds: Array.from(stopTokenIds),
      stopStrings,
    })) {
      yield chunk;
    }
  }

  saveKvSnapshot() {
    this._assertAlive();
    if (!this.supportsKvSnapshot()) {
      const err = new Error('KV snapshot export (ac_wasm_kv_save_snapshot) is not available in this WASM build');
      err.code = 'ERR_KV_SNAPSHOT_UNSUPPORTED';
      throw err;
    }
    return this._readBytes((p, cap) => this._e.ac_wasm_kv_save_snapshot(p, cap), 4096);
  }

  loadKvSnapshot(bytes) {
    this._assertAlive();
    if (!this.supportsKvSnapshot()) {
      const err = new Error('KV snapshot export (ac_wasm_kv_load_snapshot) is not available in this WASM build');
      err.code = 'ERR_KV_SNAPSHOT_UNSUPPORTED';
      throw err;
    }
    const u8 = bytes instanceof Uint8Array
      ? bytes
      : (bytes instanceof ArrayBuffer ? new Uint8Array(bytes) : null);
    if (!u8 || u8.byteLength === 0) throw new TypeError('loadKvSnapshot expects a non-empty Uint8Array or ArrayBuffer');
    const rc = this._withBytes(u8, (p, n) => this._e.ac_wasm_kv_load_snapshot(p, n));
    if (rc !== 0) throw new Error(`loadKvSnapshot failed (rc=${rc}) ${this._lastError()}`);
  }

  dispose() {
    if (this._disposed) return;
    if (this._webgpu) {
      try { this._webgpu.dispose(); } catch { /* ignore */ }
      this._webgpu = null;
    }
    if (this._e?.alien_wasm_reset) {
      try { this._e.alien_wasm_reset(); } catch { /* ignore */ }
    }
    this._ggufVocab = null;
    this._modelLoadedOnWebGpu = false;
    this._e = null;
    this._disposed = true;
  }
}

export default AlienCandle;
