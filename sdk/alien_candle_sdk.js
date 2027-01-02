// web/sdk/alien_candle_sdk.js -- Zero-dep JS ESM SDK for alien-candle (Browser & Node v24).
//
// Hides all WASM pointer/malloc/C-ABI internals behind a clean async API:
//   - AlienCandle.create({ wasmUrl, wasmBytes, backend: 'auto' | 'webgpu' | 'wasm', cache: true })
//   - loadGGUF(source, { quantMode, onProgress })
//   - loadTokenizer(source)
//   - initSynthetic(cfg)
//   - formatChat(messages, template = 'chatml' | 'llama3')
//   - generateTokenIds(prompt, opts)  (AsyncGenerator yielding numeric IDs)
//   - generate(prompt, opts)  (AsyncGenerator yielding { tokenId, text, tokPerSec })
//   - chat(messages, opts)    (AsyncGenerator with template formatting + EOS stop)
//   - saveKvSnapshot(), loadKvSnapshot(bytes), dispose()

import { prepareGgufRuntime } from './wasm_reload.js';
import { createStopMatcher } from './stop_matcher.js';
import { OpfsModelCache } from '../opfs_cache.js';
import { decodeWasmIds } from './wasm_decode.js';
import { WebGpuLlamaEngine, isWebGpuAvailable } from '../webgpu_engine.js';
import {
  buildGgufTokenizer,
  formatChat,
  formatFim,
  createSexpScanner,
  isBalancedSexp,
  getStopTokenIds,
} from '../gguf_tokenizer.js';
import { readResponseBytes } from './response_bytes.js';
import { RadixKvRouter } from '../radix_kv_router.js';
import { PrefixKvCache, computePrefixKey } from '../prefix_cache.js';
import { checkIndexFreshness, buildSymbolInjectionPayload } from '../codegraph_bridge.js';

import { copyMask } from './fsm_mask.js';

export { formatChat, formatFim, isBalancedSexp };

/**
 * SGLang-style Jump-Forward constrained decoding helper.
 * Walks consecutive single-valid-token states ({ kind: 1, ids } with ids.length === 1)
 * without running logits sampling or top-k/top-p sorting.
 */
export function collectJumpForwardChain(maskFn, advanceFn, maxSteps = 32) {
  return collectForcedTokens(() => singleMaskToken(maskFn()), advanceFn, maxSteps);
}

function singleMaskToken(mask) {
  return mask?.kind === 1 && mask.ids?.length === 1 ? mask.ids[0] >>> 0 : -1;
}

function collectForcedTokens(next, advanceFn, maxSteps) {
  const limit = Math.max(0, maxSteps | 0);
  const chain = [];
  for (let step = 0; step < limit; step++) {
    const nextTok = next(step === 0);
    if (nextTok < 0) break;
    chain.push(nextTok);
    if (typeof advanceFn === 'function') {
      const rc = advanceFn(nextTok);
      if (typeof rc === 'number' && rc < 0) break;
    }
  }
  return chain;
}

// Reuse only the first rejected probe. No yield, await or FSM advance
// separates it from the next step. A forced chain can yield to the caller,
// so its final mask must be fetched again when generation resumes.
function createJumpProbe(ac, webgpu) {
  let scratch;
  function probe(first) {
    if (ac.getConstraintMask !== AlienCandle.prototype.getConstraintMask) {
      return singleMaskToken(ac.getConstraintMask());
    }
    if (webgpu) {
      const mask = ac.getConstraintMask();
      const id = singleMaskToken(mask);
      if (first && id < 0) probe.pending = mask;
      return id;
    }
    ac._assertAlive();
    if (!ac._fsm?.ac_fsm_mask) return -1;
    return ac._readMask(bytes => {
      if (bytes.length >= 12) {
        const hdr = new DataView(bytes.buffer, bytes.byteOffset, 12);
        if (hdr.getUint32(0, true) === 1 && hdr.getUint32(4, true) === 1) {
          return hdr.getUint32(8, true);
        }
      }
      if (first && ac._constraintActive && ac._e.ac_wasm_step_masked) {
        if (scratch?.length !== bytes.length) scratch = new Uint8Array(bytes.length);
        scratch.set(bytes);
        probe.pending = scratch;
      }
      return -1;
    });
  }
  probe.pending = null;
  return probe;
}

const enc = new TextEncoder();
const dec = new TextDecoder();
const CHUNK_BYTES = 4 * 1024 * 1024;
const MAX_VOCAB_BIN_BYTES = 8 * 1024 * 1024;
const MAX_VOCAB_BIN_COUNT = 300000;
const MAX_VOCAB_TOKEN_BYTES = 65535;

// Count lone surrogates in short tokens as U+FFFD, matching TextEncoder.
function vocabByteLength(s) {
  let n = s.length;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c < 128) continue;
    if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length &&
        (s.charCodeAt(i + 1) & 0xfc00) === 0xdc00) i++;
    n += c < 0x800 ? 1 : 2;
  }
  return n;
}

function planVocab(tokens) {
  if (!Array.isArray(tokens)) {
    throw new TypeError('encodeVocabBin expects an array of strings');
  }
  const count = tokens.length;
  if (count > MAX_VOCAB_BIN_COUNT) {
    throw new RangeError(`Vocab count ${count} exceeds limit ${MAX_VOCAB_BIN_COUNT}`);
  }
  // Read getters and coerce values exactly once, before borrowing Wasm memory.
  const strings = new Array(count);
  const lengths = new Uint16Array(count);
  let scratch;
  let size = 4 + 2 * count;
  for (let i = 0; i < count; i++) {
    const raw = tokens[i];
    const s = typeof raw === 'string' ? raw : String(raw ?? '');
    let n;
    if (s.length <= 256) {
      n = vocabByteLength(s);
    } else if (s.length > MAX_VOCAB_TOKEN_BYTES) {
      n = 0;
    } else {
      // Bound scratch space even for very long or malformed entries.
      scratch ??= new Uint8Array(MAX_VOCAB_TOKEN_BYTES);
      const { read, written } = enc.encodeInto(s, scratch);
      n = read === s.length ? written : 0;
    }
    size += n;
    if (n && size <= MAX_VOCAB_BIN_BYTES) {
      strings[i] = s;
      lengths[i] = n;
    }
  }
  if (size > MAX_VOCAB_BIN_BYTES) {
    throw new RangeError(`Encoded vocab binary (${size} B) exceeds limit ${MAX_VOCAB_BIN_BYTES} B`);
  }
  return { strings, lengths, size };
}

function writeVocab({ strings, lengths }, out) {
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  dv.setUint32(0, lengths.length, true);
  let pos = 4;
  for (let i = 0; i < lengths.length; i++) {
    const n = lengths[i];
    dv.setUint16(pos, n, true);
    pos += 2;
    if (!n) continue;
    const s = strings[i];
    // Most vocabulary entries are short ASCII. Avoid a view and a native
    // call per entry there, and use the platform encoder for the rest.
    if (n === s.length && n <= 64) {
      for (let j = 0; j < n; j++) out[pos + j] = s.charCodeAt(j);
    } else {
      const { read, written } = enc.encodeInto(s, out.subarray(pos, pos + n));
      if (read !== s.length || written !== n) {
        out.set(enc.encode(s), pos);
      }
    }
    pos += n;
  }
  return out;
}

/**
 * Packs a string vocabulary array into compact little-endian binary format
 * expected by `ac_fsm_set_vocab_bin`:
 *   [u32 count, (u16 byteLen, utf8Bytes...)*]
 * Tokens whose UTF-8 encoding exceeds 65535 bytes are safely skipped (written as
 * empty 0-byte entries) so subsequent token IDs stay aligned.
 */
export function encodeVocabBin(tokens) {
  const plan = planVocab(tokens);
  return writeVocab(plan, new Uint8Array(plan.size));
}

/**
 * Builds a gproj JSON constraint spec from high-level OpenAI/SDK options.
 * Precedence: `constraint` > `tools` (unless `toolChoice === 'none'`) > `responseFormat`.
 */
export function buildConstraintSpecFromOpts({
  tools,
  toolChoice,
  responseFormat,
  constraint,
} = {}) {
  if (constraint !== undefined && constraint !== null) {
    return constraint;
  }

  if (Array.isArray(tools) && tools.length > 0 && toolChoice !== 'none') {
    let open = '<tool_call>';
    let close = '</tool_call>';
    let selectedTools = tools;

    const forcedName = typeof toolChoice === 'string'
      ? (toolChoice !== 'auto' && toolChoice !== 'required' ? toolChoice : null)
      : (toolChoice && typeof toolChoice === 'object' && toolChoice.type === 'function'
          ? toolChoice.function?.name || null
          : null);

    if (toolChoice === 'required') {
      open = '';
      close = '';
    } else if (forcedName) {
      const matched = tools.filter((t) => (t?.function?.name || t?.name) === forcedName);
      if (matched.length === 0) {
        throw new Error(`Unknown tool_choice function: "${forcedName}"`);
      }
      open = '';
      close = '';
      selectedTools = matched;
    }

    return {
      mode: 'tool_call',
      open,
      close,
      tools: selectedTools,
    };
  }

  if (responseFormat && typeof responseFormat === 'object') {
    if (responseFormat.type === 'json_object') {
      return {
        mode: 'json_schema',
        schema: { type: 'object' },
      };
    }
    if (responseFormat.type === 'json_schema' && responseFormat.json_schema?.schema) {
      return {
        mode: 'json_schema',
        schema: responseFormat.json_schema.schema,
      };
    }
  }

  return null;
}

const isNodeLike = () =>
  typeof process !== 'undefined' && Boolean(process.versions?.node);

async function siblingFsmUrl(base) {
  if (!base) return new URL('../alien_candle_fsm.wasm', import.meta.url);
  // Native paths are relative to cwd. Preserve Windows drive letters
  // and literal URL delimiters in the sibling module path.
  if (typeof base === 'string' && isNodeLike() && !/^(?:https?|file):\/\//i.test(base)) {
    const { pathToFileURL } = await import('node:url');
    base = pathToFileURL(base);
  }
  return new URL('alien_candle_fsm.wasm', new URL(base, import.meta.url));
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
      const cached = await cache.get(key).catch(() => null);
      if (cached) {
        onProgress?.({ phase: 'cache', loaded: cached.byteLength, total: cached.byteLength, pct: 100 });
        return cached;
      }
    }

    const resp = await fetch(key);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${key}`);
    const total = parseInt(resp.headers?.get?.('content-length') || '0', 10) || 0;
    const out = await readResponseBytes(resp, total, onProgress && ((loaded) => {
      const pct = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 50;
      onProgress({ phase: 'download', loaded, total, pct });
    }));
    onProgress?.({ phase: 'done', loaded: out.byteLength, total: total || out.byteLength, pct: 100 });
    if (cache && isHttp) {
      await cache.put(key, out);
    }
    return out;
  }
  throw new TypeError('Unsupported source type (expected Uint8Array, ArrayBuffer, URL, or string)');
}

// Sparse greedy sampling visits only the allowed logits. Even a dense
// bitset would force a full-vocabulary scan on the Wasm backend.
function selectionMask(candidates, vocab) {
  if (!Number.isSafeInteger(vocab) || vocab < 1) throw new Error('No model vocabulary');
  if (!Array.isArray(candidates) && !(candidates instanceof Uint32Array)) {
    throw new TypeError('Expected an array of token IDs');
  }
  const n = candidates.length;
  // MAX-MASK-BYTES in ac_wasm_api.aln, including kind and count.
  if (!n || n > vocab || n > (1048576 - 8) / 4) throw new RangeError('Invalid candidate count');
  const raw = new Uint32Array(n + 2);
  raw[0] = 1;
  raw[1] = n;
  const ids = raw.subarray(2);
  let ordered = true;
  for (let i = 0; i < n; i++) {
    const id = candidates[i];
    if (!Number.isInteger(id) || id < 0 || id >= vocab) throw new RangeError('Invalid token ID');
    if (i && id <= ids[i - 1]) ordered = false;
    ids[i] = id;
  }
  if (!ordered) {
    ids.sort();
    for (let i = 1; i < n; i++) {
      if (ids[i] === ids[i - 1]) throw new RangeError('Duplicate token ID');
    }
  }
  return { kind: 1, ids, raw };
}

function containsToken(ids, id) {
  let lo = 0, hi = ids.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (ids[mid] < id) lo = mid + 1;
    else hi = mid;
  }
  return lo < ids.length && ids[lo] === id;
}

function hasConstraintOptions(opts) {
  return opts.constraint !== undefined || opts.tools !== undefined ||
    opts.toolChoice !== undefined || opts.responseFormat !== undefined;
}

function createTokenOutput(ac, useWebGpu, idsOnly, stopStrings, start) {
  const match = stopStrings.length ? createStopMatcher(stopStrings) : null;
  if (idsOnly && !match) return null;

  const decodeStart = idsOnly ? 0 : nowMs();
  const sd = (ac._ggufVocab && (useWebGpu || ac._ownsWasm || !ac.getInfo().has_tokenizer))
    ? ac._ggufVocab.createStreamDecoder({ skipSpecial: false })
    : null;
  let text;
  return {
    emit(tokenId, count) {
      text = sd ? sd.push(tokenId) : ac.decode([tokenId]);
      if (idsOnly) return tokenId;
      const elapsed = Math.max(0.001, nowMs() - (count === 1 ? start : decodeStart));
      const tokPerSec = Number((((count === 1 ? 1 : count - 1) * 1000) / elapsed).toFixed(2));
      return { tokenId, text, tokPerSec };
    },
    stopped: match && (() => match(text)),
  };
}

function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

export class AlienCandle {
  constructor({ exportsObj, backend, webgpuEngine = null, opfsCache = null, fsmUrl = null, fsmBytes = null }) {
    this._e = exportsObj;
    this._coreModule = null;
    this._backend = backend;
    this._webgpu = webgpuEngine;
    this._cache = opfsCache;
    this._fsmUrl = fsmUrl;
    this._fsmBytes = fsmBytes;
    this._fsm = null;
    this._maskCapacity = 256;
    this._fsmLoadPromise = null;
    this._prefixCache = null;
    this._radixRouter = null;
    this._radixHint = null;
    this._jumpForwardSkippedTokens = 0;
    this._jumpForwardChains = 0;
    this._ggufVocab = null;
    this._modelLoadedOnWebGpu = false;
    this._vocabSyncedToWasm = false;
    this._constraintActive = false;
    this._activeConstraintSpec = null;
    this._disposed = false;
  }

  /**
   * Creates and initializes an AlienCandle SDK instance.
   * Lazy-loads alien_candle_fsm.wasm only when constraints / code grammars are requested
   * (or eagerly when `preloadFsm: true`).
   */
  static async create({ wasmUrl, wasmBytes, fsmUrl, fsmBytes, preloadFsm = false, backend = 'auto', cache = true } = {}) {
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
    const resolvedFsmUrl = fsmUrl || (fsmBytes ? null : await siblingFsmUrl(wasmUrl));
    const sdk = new AlienCandle({
      exportsObj: inst.exports,
      backend: activeBackend,
      webgpuEngine,
      opfsCache,
      fsmUrl: resolvedFsmUrl,
      fsmBytes: fsmBytes || null,
    });
    sdk._coreModule = mod;
    if (preloadFsm) await sdk.ensureFsm();
    sdk._ownsWasm = true;
    return sdk;
  }

  /**
   * Lazily loads & instantiates zero-import alien_candle_fsm.wasm once.
   */
  async ensureFsm() {
    this._assertAlive();
    if (this._fsm) return this._fsm;
    if (this._fsmLoadPromise) return this._fsmLoadPromise;
    this._fsmLoadPromise = (async () => {
      let bytes;
      if (this._fsmBytes) {
        bytes = this._fsmBytes instanceof Uint8Array ? this._fsmBytes : new Uint8Array(this._fsmBytes);
      } else {
        bytes = await loadSourceBytes(this._fsmUrl, { cache: this._cache });
        this._assertAlive();
      }
      const mod = await WebAssembly.compile(bytes);
      const imports = WebAssembly.Module.imports(mod);
      if (imports.length !== 0) {
        throw new Error(`Unexpected FSM WASM host imports: ${imports.length} (expected 0)`);
      }
      this._assertAlive();
      const inst = await WebAssembly.instantiate(mod, {});
      // A pending instantiate may finish after the caller disposed the SDK.
      this._assertAlive();
      this._fsmBytes = null;
      this._fsm = inst.exports;
      this._vocabSyncedToWasm = false;
      return this._fsm;
    })();
    try {
      return await this._fsmLoadPromise;
    } catch (err) {
      this._fsmLoadPromise = null;
      throw err;
    }
  }

  _fsmAlloc(size) {
    if (!this._fsm) throw new Error('AlienFSM side-module not loaded yet; call await ac.ensureFsm() first');
    const n = Math.max(1, size | 0);
    const p = this._fsm.alien_wasm_alloc(n) >>> 0;
    if (p === 0) throw new Error(`FSM alien_wasm_alloc(${n}) failed`);
    return { p, n };
  }

  _fsmFree(buf) {
    this._fsm.alien_wasm_free(buf.p, buf.n);
  }

  _fsmWithBytes(u8, fn) {
    const a = this._fsmAlloc(u8.length);
    try {
      new Uint8Array(this._fsm.memory.buffer, a.p, u8.length).set(u8);
      return fn(a.p, u8.length);
    } finally {
      this._fsmFree(a);
    }
  }

  _fsmReadBytes(fnCall, initCap = 1024, consume = null) {
    let cap = Math.max(1, initCap);
    for (let attempt = 0; attempt < 6; attempt++) {
      const a = this._fsmAlloc(cap);
      try {
        const rc = fnCall(a.p, cap);
        if (rc === -6) {
          cap = Math.max(cap + 1, this._fsm.ac_fsm_last_needed());
          continue;
        }
        if (rc < 0) throw new Error(`FSM call failed (rc=${rc})`);
        // Borrow only during synchronous consumption, before _fsmFree.
        const bytes = new Uint8Array(this._fsm.memory.buffer, a.p, rc);
        return consume ? consume(bytes) : bytes.slice();
      } finally {
        this._fsmFree(a);
      }
    }
    throw new Error('FSM exceeded -6 buffer resize retries');
  }

  _fsmReadUtf8(fnCall, initCap = 1024) {
    return this._fsmReadBytes(fnCall, initCap, bytes => dec.decode(bytes));
  }

  _readMask(consume) {
    return this._fsmReadBytes((p, c) => this._fsm.ac_fsm_mask(p, c), this._maskCapacity, bytes => {
      // Remember only the size. Changing constraints still takes the -6
      // retry path, and small masks immediately shrink the next allocation.
      this._maskCapacity = Math.max(256, bytes.length);
      return consume(bytes);
    });
  }

  _withWasmMask(fn) {
    if (!this._constraintActive) return this._withBytes(new Uint8Array(8), fn);
    return this._readMask(bytes => this._withBytes(bytes, fn));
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
    const p = this._e.alien_wasm_alloc(n) >>> 0;
    if (p === 0) throw new Error(`WASM allocation failed (${n} bytes)`);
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

  _withI32s(arr, fn, len = arr.length) {
    const size = Math.max(4, len * 4);
    if (size > 0x7fffffff) throw new RangeError('Wasm token buffer too large');
    // A Wasm allocation may grow memory and detach a source view.
    if (ArrayBuffer.isView(arr) && arr.buffer === this._e.memory.buffer) {
      arr = Array.from(arr);
    }
    const a = this._alloc(size);
    try {
      const dv = new DataView(this._e.memory.buffer, a.p, size);
      if (!len) dv.setInt32(0, 0, true);
      for (let i = 0; i < len; i++) dv.setInt32(i * 4, arr[i] | 0, true);
      return fn(a.p, len);
    } finally {
      this._free(a);
    }
  }

  _lastError() {
    try {
      const p = this._e.alien_last_error ? (this._e.alien_last_error() >>> 0) : 0;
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

  _readBytes(fnCall, initCap = 1024, consume = null, limit = Infinity) {
    let cap = Math.max(1, initCap);
    for (let attempt = 0; attempt < 6; attempt++) {
      const a = this._alloc(cap);
      try {
        const rc = fnCall(a.p, cap);
        if (rc === -6) {
          const need = this._e.ac_wasm_last_needed();
          if (need > limit) return null;
          cap = Math.max(cap + 1, need);
          continue;
        }
        if (rc < 0) throw new Error(`WASM call failed (rc=${rc}) ${this._lastError()}`);
        // Only synchronous internal consumers may borrow the allocation.
        const bytes = new Uint8Array(this._e.memory.buffer, a.p, rc);
        return consume ? consume(bytes) : bytes.slice();
      } finally {
        this._free(a);
      }
    }
    throw new Error('Exceeded WASM -6 buffer resize retries');
  }

  _readUtf8(fnCall, initCap = 1024) {
    return this._readBytes(fnCall, initCap, bytes => dec.decode(bytes));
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
    if (this._modelLoadedOnWebGpu && this._webgpu?.header) {
      const gi = this._webgpu.getInfo();
      return {
        ...gi,
        backend: 'webgpu',
        webgpuReady: true,
        hasKvSnapshot: false,
        tokenizerSource: this._ggufVocab ? this._ggufVocab.source : 'fallback',
      };
    }
    const raw = JSON.parse(this._readUtf8((p, c) => this._e.ac_wasm_model_info(p, c), 512));
    const tokenizerSource = raw.has_tokenizer
      ? 'hf-bpe'
      : (raw.has_gguf_vocab && this._ggufVocab ? this._ggufVocab.source : 'fallback');
    return {
      ...raw,
      backend: 'wasm',
      webgpuReady: Boolean(this._webgpu?.device),
      hasKvSnapshot: this.supportsKvSnapshot(),
      tokenizerSource,
    };
  }

  async initSynthetic(cfg = {}) {
    this._assertAlive();
    this._radixHint = null;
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
    this._prefixCache?.clear();
    this._ggufVocab = null;
    this._modelLoadedOnWebGpu = false;
    this._vocabSyncedToWasm = false;
    return this.getInfo();
  }

  _loadGgufWasmChunked(u8, qm) {
    if (
      typeof this._e.ac_wasm_gguf_begin !== 'function' ||
      typeof this._e.ac_wasm_gguf_chunk !== 'function' ||
      typeof this._e.ac_wasm_gguf_finish !== 'function'
    ) {
      return this._withBytes(u8, (p, n) => this._e.ac_wasm_load_gguf(p, n, qm));
    }
    const total = u8.byteLength;
    const rcB = this._e.ac_wasm_gguf_begin(total);
    if (rcB !== 0) return rcB;
    const stage = this._alloc(Math.min(CHUNK_BYTES, total));
    try {
      let off = 0;
      while (off < total) {
        const n = Math.min(CHUNK_BYTES, total - off);
        new Uint8Array(this._e.memory.buffer, stage.p, n).set(u8.subarray(off, off + n));
        const rcC = this._e.ac_wasm_gguf_chunk(stage.p, n);
        if (rcC < 0) return rcC;
        off += n;
      }
    } finally {
      this._free(stage);
    }
    return this._e.ac_wasm_gguf_finish(qm);
  }

  async loadGGUF(source, { quantMode = 5, onProgress = null } = {}) {
    this._assertAlive();
    this._radixHint = null;
    const u8 = await loadSourceBytes(source, { cache: this._cache, onProgress });

    // On WebGPU backend, upload directly to GPUBuffer without duplicating in WASM linear memory!
    if (this._webgpu && this._backend === 'webgpu') {
      try {
        await this._webgpu.loadGguf(u8);
        this._modelLoadedOnWebGpu = true;
        this._ggufVocab = buildGgufTokenizer(this._webgpu.header);
        this._vocabSyncedToWasm = false;
        if (this._ggufVocab?.tokens && typeof this._e.ac_wasm_set_vocab_bin === 'function') {
          try {
            this.setVocab(this._ggufVocab.tokens);
          } catch {
            // Defer error until constraint is actually requested.
          }
        }
        return this.getInfo();
      } catch {
        this._modelLoadedOnWebGpu = false;
      }
    }

    this._e = prepareGgufRuntime(this._coreModule, this._e, u8.byteLength,
      () => this.getInfo().has_tokenizer);
    let qm = quantMode;
    let rc;
    if (qm === 'auto') {
      rc = this._loadGgufWasmChunked(u8, 5);
      if (rc === -2) {
        qm = 1;
        rc = this._loadGgufWasmChunked(u8, qm);
      } else {
        qm = 5;
      }
    } else {
      rc = this._loadGgufWasmChunked(u8, qm | 0);
    }
    if (rc !== 0) throw new Error(`loadGGUF failed (rc=${rc}, quantMode=${qm}) ${this._lastError()}`);
    this._prefixCache?.clear();

    const info = this.getInfo();
    this._ggufVocab = info.has_gguf_vocab ? buildGgufTokenizer(u8) : null;
    this._vocabSyncedToWasm = false;
    return this.getInfo();
  }

  async loadTokenizer(source) {
    this._assertAlive();
    const u8 = await loadSourceBytes(source, { cache: this._cache });
    const vocab = this._withBytes(u8, (p, n) => this._e.ac_wasm_load_tokenizer(p, n));
    if (vocab < 0) throw new Error(`loadTokenizer failed (rc=${vocab}) ${this._lastError()}`);
    this._ggufVocab = null;
    this._vocabSyncedToWasm = false;
    return { vocab, info: this.getInfo() };
  }

  // ---- Constrained Decoding (Lazy AlienFSM Side-Module: Trie / JSON Schema / TagDispatch / Code Grammars) ----

  setVocab(tokens) {
    this._assertAlive();
    if (!this._fsm || typeof this._fsm.ac_fsm_set_vocab_bin !== 'function') {
      throw new Error('AlienFSM not loaded yet; call await ac.ensureFsm() first');
    }
    let rc;
    if (tokens instanceof Uint8Array) {
      rc = this._fsmWithBytes(tokens, (p, n) => this._fsm.ac_fsm_set_vocab_bin(p, n));
    } else {
      const plan = planVocab(tokens);
      const buf = this._fsmAlloc(plan.size);
      try {
        writeVocab(plan, new Uint8Array(this._fsm.memory.buffer, buf.p, buf.n));
        rc = this._fsm.ac_fsm_set_vocab_bin(buf.p, buf.n);
      } finally {
        this._fsmFree(buf);
      }
    }
    if (rc < 0) throw new Error(`setVocab failed (rc=${rc})`);
    this._vocabSyncedToWasm = true;
    return rc;
  }

  setConstraint(spec) {
    this._assertAlive();
    if (!this._fsm || typeof this._fsm.ac_fsm_compile_json !== 'function') {
      throw new Error('AlienFSM not loaded yet; call await ac.ensureFsm() first');
    }
    if (this._ggufVocab?.tokens && !this._vocabSyncedToWasm) {
      this.setVocab(this._ggufVocab.tokens);
    }
    const json = typeof spec === 'string' ? spec : JSON.stringify(spec);
    const bytes = enc.encode(json);
    const rc = this._fsmWithBytes(bytes, (p, n) => this._fsm.ac_fsm_compile_json(p, n));
    if (rc < 0) throw new Error(`setConstraint failed (rc=${rc})`);
    this._constraintActive = true;
    this._activeConstraintSpec = json;
    return rc;
  }

  clearConstraint() {
    this._assertAlive();
    if (!this._fsm || typeof this._fsm.ac_fsm_clear !== 'function') {
      this._constraintActive = false;
      this._activeConstraintSpec = null;
      return 0;
    }
    const rc = this._fsm.ac_fsm_clear();
    if (rc < 0) throw new Error(`clearConstraint failed (rc=${rc})`);
    this._constraintActive = false;
    this._activeConstraintSpec = null;
    return rc;
  }

  resetConstraint() {
    this._assertAlive();
    if (!this._fsm || typeof this._fsm.ac_fsm_reset !== 'function') {
      throw new Error('AlienFSM not loaded yet; call await ac.ensureFsm() first');
    }
    const rc = this._fsm.ac_fsm_reset();
    if (rc < 0) throw new Error(`resetConstraint failed (rc=${rc})`);
    return rc;
  }

  getConstraintStats() {
    this._assertAlive();
    if (!this._fsm || typeof this._fsm.ac_fsm_stats !== 'function') {
      return {
        active: false,
        fsmLoaded: false,
        jumpForwardSkippedTokens: this._jumpForwardSkippedTokens,
        jumpForwardChains: this._jumpForwardChains,
      };
    }
    const base = JSON.parse(this._fsmReadUtf8((p, c) => this._fsm.ac_fsm_stats(p, c), 256));
    return {
      ...base,
      jumpForwardSkippedTokens: this._jumpForwardSkippedTokens,
      jumpForwardChains: this._jumpForwardChains,
    };
  }

  attachRadixRouter(router) {
    this._assertAlive();
    this._radixHint = null;
    this._radixRouter = router || null;
    return this._radixRouter;
  }

  getRadixStats() {
    this._assertAlive();
    if (!this._radixRouter || typeof this._radixRouter.getStats !== 'function') {
      return null;
    }
    return this._radixRouter.getStats();
  }

  getConstraintMask() {
    this._assertAlive();
    if (!this._fsm || typeof this._fsm.ac_fsm_mask !== 'function') {
      return { kind: 0 };
    }
    return this._readMask(copyMask);
  }

  advanceConstraint(tokenId) {
    this._assertAlive();
    if (!this._fsm || typeof this._fsm.ac_fsm_advance !== 'function') return -2;
    const rc = this._fsm.ac_fsm_advance(tokenId | 0);
    if (rc < 0 && rc !== -2) throw new Error(`advanceConstraint failed (rc=${rc})`);
    return rc;
  }

  async rollbackConstraint(steps = 1) {
    this._assertAlive();
    await this.ensureFsm();
    const rc = this._fsm.ac_fsm_rollback(steps | 0);
    if (rc < 0) throw new Error(`rollbackConstraint failed (rc=${rc})`);
    return rc;
  }

  async verifyDraftTree(tokens, parents) {
    this._assertAlive();
    await this.ensureFsm();
    const tArr = Int32Array.from(tokens || []);
    const pArr = Int32Array.from(parents || []);
    if (tArr.length === 0 || tArr.length !== pArr.length) {
      throw new Error('verifyDraftTree expects equal non-empty tokens and parents arrays');
    }
    const tb = this._fsmAlloc(tArr.byteLength);
    const pb = this._fsmAlloc(pArr.byteLength);
    const ob = this._fsmAlloc(tArr.byteLength);
    try {
      new Uint8Array(this._fsm.memory.buffer, tb.p, tArr.byteLength).set(new Uint8Array(tArr.buffer));
      new Uint8Array(this._fsm.memory.buffer, pb.p, pArr.byteLength).set(new Uint8Array(pArr.buffer));
      const rc = this._fsm.ac_fsm_verify_draft_tree(tb.p, pb.p, tArr.length, ob.p, tArr.length);
      if (rc < 0) throw new Error(`verifyDraftTree failed (rc=${rc})`);
      const dv = new DataView(this._fsm.memory.buffer, ob.p, rc * 4);
      const out = new Array(rc);
      for (let i = 0; i < rc; i++) out[i] = dv.getInt32(i * 4, true) === 1;
      return out;
    } finally {
      this._fsmFree(tb);
      this._fsmFree(pb);
      this._fsmFree(ob);
    }
  }

  async injectSymbols({ symbols = [], indexMeta = {}, liveMeta = {} } = {}) {
    this._assertAlive();
    await this.ensureFsm();
    const freshness = checkIndexFreshness(indexMeta, liveMeta);
    const payload = buildSymbolInjectionPayload({ symbols, indexMeta, liveMeta });
    const bytes = enc.encode(JSON.stringify(payload));
    const rc = this._fsmWithBytes(bytes, (p, n) => this._fsm.ac_fsm_inject_symbols_json(p, n));
    if (rc < 0) throw new Error(`injectSymbols failed (rc=${rc})`);
    return {
      staleWarning: rc === 1 || freshness.staleWarning,
      warning: freshness.warning,
      freshness,
      symbolCount: payload.symbols.length,
    };
  }

  // ---- P0 Code Mode: Prefix KV Cache, FIM & Fast-Apply Edit ----

  enablePrefixCache(cfg = {}) {
    this._assertAlive();
    this._prefixCache = new PrefixKvCache(cfg);
    return this._prefixCache.stats();
  }

  getPrefixCacheStats() {
    if (!this._prefixCache) return null;
    return this._prefixCache.stats();
  }

  async *fim({ prefix = '', suffix = '', template = 'qwen-fim', stopOnBalancedSexp = false, ...opts } = {}) {
    this._assertAlive();
    const prompt = formatFim(prefix, suffix, template);
    const scanner = stopOnBalancedSexp ? createSexpScanner(prefix) : null;
    for await (const chunk of this.generate(prompt, opts)) {
      const balanced = scanner?.push(chunk.text);
      yield chunk;
      if (balanced) {
        break;
      }
    }
  }

  async *edit({ source = '', instruction = '', editFormat = 'search-replace', predictedOutput, maxTokens = 128, draftK = 4, ...opts } = {}) {
    this._assertAlive();
    const prompt = `Format: ${editFormat}\nInstruction: ${instruction}\n\n${source}`;
    if (predictedOutput && !this._modelLoadedOnWebGpu && typeof this._e.ac_wasm_spec_decode_predicted === 'function') {
      const promptIds = this.encode(prompt);
      const predIds = this.encode(String(predictedOutput));
      const raw = this._readUtf8(
        (op, oc) => this._withI32s(promptIds, (ip, il) =>
          this._withI32s(predIds, (pp, pl) =>
            this._e.ac_wasm_spec_decode_predicted(ip, il, pp, pl, maxTokens | 0, draftK | 0, op, oc))),
        2048,
      );
      const parsed = JSON.parse(raw);
      const text = this.decode(parsed.tokens || []);
      yield { tokenId: parsed.tokens?.[0] ?? 0, text, tokPerSec: 0, specDecode: parsed };
      return;
    }
    for await (const chunk of this.generate(prompt, { maxTokens, ...opts })) {
      yield chunk;
    }
  }

  resetKv() {
    this._assertAlive();
    if (this._webgpu && this._modelLoadedOnWebGpu) {
      this._webgpu.resetKv();
      return;
    }
    const rc = this._e.ac_wasm_reset_kv();
    if (rc !== 0) throw new Error(`resetKv failed (rc=${rc}) ${this._lastError()}`);
  }

  encode(text, opts = {}) {
    this._assertAlive();
    if (!this._modelLoadedOnWebGpu && !(this._ownsWasm && this._ggufVocab)) {
      const rawInfo = JSON.parse(this._readUtf8((p, c) => this._e.ac_wasm_model_info(p, c), 512));
      if (rawInfo.has_tokenizer) {
        const u8 = enc.encode(String(text ?? ''));
        return this._readI32s((op, oc) => this._withBytes(u8, (ip, il) => this._e.ac_wasm_encode(ip, il, op, oc)), 128);
      }
    }
    if (this._ggufVocab) {
      return this._ggufVocab.encode(String(text ?? ''), opts);
    }
    const info = this.getInfo();
    const vocab = Math.max(1, info.vocab || 1);
    const bytes = enc.encode(String(text ?? ''));
    if (bytes.length === 0) return [1 % vocab];
    const ids = new Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) ids[i] = bytes[i] % vocab;
    return ids;
  }

  decode(ids) {
    this._assertAlive();
    if (!Array.isArray(ids) || ids.length === 0) return '';
    // loadTokenizer clears _ggufVocab, and a GGUF with its own vocabulary
    // clears the WASM tokenizer. Only external runtimes can change independently.
    if (this._ggufVocab && (this._modelLoadedOnWebGpu || this._ownsWasm ||
        !JSON.parse(this._readUtf8((p, c) => this._e.ac_wasm_model_info(p, c), 512)).has_tokenizer)) {
      return this._ggufVocab.decode(ids);
    }
    return decodeWasmIds(this._e, ids, () => this._lastError());
  }

  formatChat(messages, template = 'chatml') {
    return formatChat(messages, template);
  }

  async _prefillCachedPrefix(ids, opts) {
    // ACST restores KV only. Replaying MAX-RECENT tokens rebuilds the
    // Wasm repetition window and replaces the provisional sample on a miss.
    const end = ids.length - 64;
    const key = 'kv-head-v1:' + end + ':' + computePrefixKey(
      opts.modelDigest || 'ac-model', opts.tokenizerDigest || 'ac-tok', ids, end);
    const cache = this._prefixCache;
    const persist = Boolean(opts.modelDigest);
    const cached = await cache.get(key, persist).catch(() => null);
    this._assertAlive();
    if (cached?.snapshot) {
      try {
        this.loadKvSnapshot(cached.snapshot);
        return ids.slice(end);
      } catch {
        this.resetKv();
      }
    }
    const start = nowMs();
    const rc = this._withI32s(ids, (p, n) =>
      this._e.ac_wasm_prefill(p, n, 0, 0, 0, 0, 1000, 0), end);
    if (rc < 0) throw new Error(`prefix prefill failed (rc=${rc}) ${this._lastError()}`);
    try {
      const snap = this.saveKvSnapshot();
      await cache._putOwned(key, snap, { seqLen: end, prefillMs: nowMs() - start }, persist);
    } catch { /* Cache admission is optional. */ }
    this._assertAlive();
    return ids.slice(end);
  }

  _restoreRadix(ids) {
    const router = this._radixRouter;
    // The last token must be evaluated for logits. Preserve custom router
    // and snapshot hooks, including their independently owned byte arrays.
    if (Object.getPrototypeOf(router) !== RadixKvRouter.prototype ||
        router.matchLongestPrefix !== RadixKvRouter.prototype.matchLongestPrefix ||
        router._match !== RadixKvRouter.prototype._match ||
        this.loadKvSnapshot !== AlienCandle.prototype.loadKvSnapshot) {
      const match = router.matchLongestPrefix(ids.slice(0, -1));
      if (!match?.snapshotBytes || !(match.matchedLen > 0)) return 0;
      try {
        this.loadKvSnapshot(match.snapshotBytes);
        return match.matchedLen;
      } catch { return 0; }
    }

    let buf;
    try {
      const match = router._match(ids, ids.length - 1, true, size => {
        if (size > 0x7fffffff) throw new RangeError('Wasm snapshot too large');
        buf = this._alloc(size);
        return new Uint8Array(this._e.memory.buffer, buf.p, size);
      });
      if (!buf) return 0;
      const rc = this._e.ac_wasm_kv_load_snapshot(buf.p, match.snapshotBytes.byteLength);
      return rc === 0 ? match.matchedLen : 0;
    } catch {
      return 0;
    } finally {
      if (buf) this._free(buf);
    }
  }

  _cacheRadix(ids) {
    const router = this._radixRouter;
    if (Object.getPrototypeOf(router) !== RadixKvRouter.prototype ||
        router.insertPrefix !== RadixKvRouter.prototype.insertPrefix ||
        this.saveKvSnapshot !== AlienCandle.prototype.saveKvSnapshot) {
      router.insertPrefix(ids, this.saveKvSnapshot());
      return;
    }
    // Built-in insertion takes its own copy before returning. Rejected
    // entries therefore need no JS snapshot allocation at all.
    const limit = Math.min(router.maxBytes, 0x7fffffff);
    // Wasm serializes before reporting a short buffer. For repeated prompt
    // lengths, reuse the previous size, never the bytes. A changed format
    // still goes through the normal -6 retry path.
    const hint = this._radixHint;
    const cap = hint?.tokens === ids.length ? hint.bytes : 4096;
    this._radixHint = null;
    this._readBytes((p, n) => this._e.ac_wasm_kv_save_snapshot(p, n), Math.min(cap, limit),
      bytes => {
        this._radixHint = { tokens: ids.length, bytes: bytes.byteLength };
        router.insertPrefix(ids, bytes);
      }, limit);
  }

  _wasmPrefill(ids, constrained, tm, k, pm, mm, rm, seed, mask = null) {
    return this._withI32s(ids, (p, n) => {
      if (mask || (constrained && typeof this._e.ac_wasm_prefill_masked === 'function')) {
        const sample = (mp, mn) =>
          this._e.ac_wasm_prefill_masked(p, n, mp, mn, tm, k, pm, mm, rm, seed);
        return mask
          ? this._withI32s(mask.raw, (mp, words) => sample(mp, words * 4))
          : this._withWasmMask(sample);
      }
      return this._e.ac_wasm_prefill(p, n, tm, k, pm, mm, rm, seed);
    });
  }

  generate(prompt, opts = {}) {
    return this._generate(prompt, opts, false);
  }

  // Token IDs are vocabulary-specific. Use a model-specific lookup table
  // for single-token labels. Text stops still require internal decoding.
  generateTokenIds(prompt, opts = {}) {
    return this._generate(prompt, opts, true);
  }

  // Select exactly one model token, without loading a grammar or decoding
  // text. A token ID denotes one vocabulary entry, not a string constraint.
  async selectTokenId(prompt, candidates, opts = {}) {
    this._assertAlive();
    if (this._constraintActive || hasConstraintOptions(opts) || opts.stopStrings !== undefined ||
        opts.stopTokenIds !== undefined || opts.maxTokens !== undefined) {
      throw new Error('Single-token selection cannot combine constraints, stops or token limits');
    }
    if (opts.signal?.aborted) return null;
    if (!this._modelLoadedOnWebGpu && typeof this._e.ac_wasm_prefill_masked !== 'function') {
      throw new Error('Masked prefill is unavailable');
    }
    const mask = selectionMask(candidates, this.getInfo().vocab);
    for await (const id of this._generate(prompt, { ...opts, maxTokens: 1 }, true, mask)) {
      // The backend can fall back to unrestricted sampling for non-finite scores.
      if (!containsToken(mask.ids, id)) throw new Error('Selected token outside candidate set');
      return id;
    }
    return null;
  }

  _preparePrompt(prompt, resetKv) {
    const promptIds = Array.isArray(prompt) ? prompt.map((x) => x | 0) : this.encode(String(prompt ?? ''));
    if (promptIds.length === 0) promptIds.push(1);

    const useWebGpu = Boolean(this._webgpu && this._modelLoadedOnWebGpu);
    let prefillIds = promptIds;
    const useRadix = Boolean(resetKv && this._radixRouter && !useWebGpu && this.supportsKvSnapshot());
    const restored = useRadix && promptIds.length > 1 ? this._restoreRadix(promptIds) : 0;
    if (restored) prefillIds = promptIds.slice(restored);
    else if (resetKv) this.resetKv();

    return { useWebGpu, promptIds, useRadix, prefillIds };
  }

  async *_generate(prompt, opts, idsOnly, selection = null) {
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
      jumpForward = true,
      maxJumpForwardSteps = 32,
    } = opts;

    if (maxTokens <= 0) return;

    const { useWebGpu, promptIds, useRadix, prefillIds } = this._preparePrompt(prompt, resetKv);
    const stopSet = selection ? null : new Set(stopTokenIds);
    const tm = Math.round(temperature * 1000);
    const pm = Math.round(topP * 1000);
    const mm = Math.round(minP * 1000);
    const rm = Math.round(repeatPenalty * 1000);

    const samplerOpts = { temperature, topK, topP, minP, repeatPenalty, seed };
    const tempSpec = hasConstraintOptions(opts) ? buildConstraintSpecFromOpts(opts) : null;
    const prevActive = this._constraintActive;
    const prevSpec = this._activeConstraintSpec;
    let installedTemp = false;
    if (tempSpec !== null) {
      await this.ensureFsm();
      this.setConstraint(tempSpec);
      installedTemp = true;
    }

    const useConstraint = Boolean(this._fsm && this._constraintActive);
    const enableJumpForward = Boolean(useConstraint && jumpForward && maxTokens > 1);
    const t0 = idsOnly ? 0 : nowMs();

    try {
      // Continuations depend on live KV and negative seeds on live RNG state.
      // Small prompts use a single forward pass. Persistent snapshots need
      // an explicit model identity across SDK instances.
      let input = prefillIds;
      if (resetKv && !useRadix && !useWebGpu && this._prefixCache &&
          promptIds.length >= 128 && (seed | 0) >= 0 && this.supportsKvSnapshot()) {
        input = await this._prefillCachedPrefix(promptIds, opts);
      }
      let tok;
      if (useWebGpu) {
        const allowedMask = selection ?? (useConstraint ? this.getConstraintMask() : null);
        tok = await this._webgpu.prefill(
          input,
          allowedMask ? { ...samplerOpts, allowedMask } : samplerOpts,
        );
      } else {
        tok = this._wasmPrefill(input, useConstraint, tm, topK | 0, pm, mm, rm, seed | 0, selection);
      }
      if (tok < 0) throw new Error(`prefill failed (rc=${tok}) ${this._lastError()}`);
      if (useConstraint) this.advanceConstraint(tok);

      if (useRadix && this.supportsKvSnapshot()) {
        try {
          this._cacheRadix(promptIds);
        } catch { /* ignore */ }
      }

      if (selection) {
        if (!signal?.aborted) yield tok;
        return;
      }
      const output = createTokenOutput(this, useWebGpu, idsOnly, stopStrings, t0);
      let pendingKvTokens = null;
      const probe = enableJumpForward ? createJumpProbe(this, useWebGpu) : null;
      let stopped = false;

      for (let i = 0; i < maxTokens && !stopped; ) {
        if (signal?.aborted) break;
        if (i > 0) {
          const pending = probe?.pending;
          if (probe) probe.pending = null;
          if (useWebGpu) {
            const allowedMask = pending ?? (useConstraint ? this.getConstraintMask() : null);
            const nextOpts = allowedMask ? { ...samplerOpts, seed: -1, allowedMask } : { ...samplerOpts, seed: -1 };
            tok = pendingKvTokens
              ? await this._webgpu.prefill(pendingKvTokens, nextOpts)
              : await this._webgpu.step(tok, nextOpts);
          } else if (pendingKvTokens) {
            tok = this._wasmPrefill(pendingKvTokens, useConstraint, tm, topK | 0, pm, mm, rm, -1);
          } else if (useConstraint && typeof this._e.ac_wasm_step_masked === 'function') {
            const step = (mp, mn) =>
              this._e.ac_wasm_step_masked(tok, mp, mn, tm, topK | 0, pm, mm, rm, -1);
            tok = pending ? this._withBytes(pending, step) : this._withWasmMask(step);
          } else {
            tok = this._e.ac_wasm_step(tok, tm, topK | 0, pm, mm, rm, -1);
          }
          pendingKvTokens = null;
          if (tok < 0) throw new Error(`step failed (rc=${tok}) ${this._lastError()}`);
          if (useConstraint) this.advanceConstraint(tok);
        }
        if (stopSet.has(tok)) break;

        i++;
        yield output ? output.emit(tok, i) : tok;
        if (output?.stopped?.()) break;

        if (enableJumpForward && i < maxTokens && !signal?.aborted) {
          const maxJump = Math.min(Math.max(1, maxJumpForwardSteps | 0), maxTokens - i);
          const chain = collectForcedTokens(
            probe,
            (id) => this.advanceConstraint(id),
            maxJump,
          );
          if (chain.length > 0) {
            this._jumpForwardChains++;
            const batch = [tok];
            let skippedHere = 0;
            for (const forcedTok of chain) {
              if (signal?.aborted || i >= maxTokens) {
                stopped = true;
                break;
              }
              if (stopSet.has(forcedTok)) {
                stopped = true;
                break;
              }
              skippedHere++;
              i++;
              yield output ? output.emit(forcedTok, i) : forcedTok;
              batch.push(forcedTok);
              if (output?.stopped?.()) {
                stopped = true;
                break;
              }
            }
            this._jumpForwardSkippedTokens += skippedHere;
            if (!stopped && i < maxTokens) {
              pendingKvTokens = batch;
            }
          }
        }
      }
    } finally {
      if (installedTemp) {
        if (prevActive && prevSpec !== null) {
          this.setConstraint(prevSpec);
        } else {
          this.clearConstraint();
        }
      }
    }
  }

  async *chat(messages, opts = {}) {
    this._assertAlive();
    const template = opts.template || 'chatml';
    const prompt = formatChat(messages, template);

    const stopTokenIds = new Set([
      ...(opts.stopTokenIds || []),
      ...(this._ggufVocab ? getStopTokenIds(this._ggufVocab, template) : []),
    ]);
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

  // HTTP input is already complete and bounded before the scheduler grants
  // exclusive access. Copy external buffers straight to their final span.
  _loadKvSnapshotChunks(chunks, total) {
    this._assertAlive();
    if (!Number.isSafeInteger(total) || total < 1 || total > 0x7fffffff) {
      throw new RangeError('Invalid Wasm snapshot size');
    }
    const buf = this._alloc(total);
    try {
      const target = new Uint8Array(this._e.memory.buffer, buf.p, total);
      let offset = 0;
      for (const chunk of chunks) {
        if (!(chunk instanceof Uint8Array)) throw new TypeError('Expected snapshot byte chunks');
        target.set(chunk, offset);
        offset += chunk.byteLength;
      }
      if (offset !== total) throw new RangeError('Incomplete snapshot');
      const rc = this._e.ac_wasm_kv_load_snapshot(buf.p, total);
      if (rc !== 0) throw new Error(`loadKvSnapshot failed (rc=${rc}) ${this._lastError()}`);
    } finally {
      this._free(buf);
    }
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
    this._radixRouter = null;
    this._radixHint = null;
    this._modelLoadedOnWebGpu = false;
    this._vocabSyncedToWasm = false;
    this._constraintActive = false;
    this._activeConstraintSpec = null;
    this._prefixCache = null;
    this._fsm = null;
    this._fsmLoadPromise = null;
    this._fsmBytes = null;
    this._fsmUrl = null;
    this._cache = null;
    this._coreModule = null;
    this._e = null;
    this._disposed = true;
  }
}

export default AlienCandle;
