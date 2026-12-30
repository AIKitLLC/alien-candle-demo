// web/prefix_cache.js -- Zero-dep multi-entry .acstate LRU prefix KV cache (+ optional OPFS persistence).
//
// Keys entries deterministically by (modelDigest, tokenizerDigest, prefixHash) using 64-bit FNV-1a hex
// so repeated repo headers, tool instructions, and FIM/edit prefixes skip redundant prefill (5x+ TTFT gain).

import { OpfsModelCache } from './opfs_cache.js';

const enc = new TextEncoder();
// FNV-1a 64 for the existing cache format. Each token contributes
// four little-endian bytes. Strings and Uint8Array contribute raw bytes.
function hashPrefix(input, count) {
  if (typeof input === 'string') input = enc.encode(input);
  const bytes = input instanceof Uint8Array;
  const n = Array.isArray(input) || ArrayBuffer.isView(input)
    ? Math.min(count, input.length) : 0;
  let hi = 0xcbf29ce4;
  let lo = 0x84222325;
  const width = bytes ? 1 : 4;
  for (let i = 0; i < n; i++) {
    let value = Number(input[i]) >>> 0;
    for (let j = 0; j < width; j++) {
      const x = (lo ^ (value & 255)) >>> 0;
      // Prime = 2^40 + 435. Get the carry from two 16-bit halves.
      const carry = ((x >>> 16) * 435 + (((x & 65535) * 435) >>> 16)) >>> 16;
      hi = (Math.imul(hi, 435) + (x << 8) + carry) >>> 0;
      lo = Math.imul(x, 435) >>> 0;
      value >>>= 8;
    }
  }
  return hi.toString(16).padStart(8, '0') + lo.toString(16).padStart(8, '0');
}

export function fnv1a64Hex(input) {
  return hashPrefix(input, Infinity);
}

/**
 * Computes a deterministic cache key from (modelDigest, tokenizerDigest, prefix).
 */
export function computePrefixKey(modelDigest, tokenizerDigest, prefix, count = Infinity) {
  const m = fnv1a64Hex(String(modelDigest || 'default-model'));
  const t = fnv1a64Hex(String(tokenizerDigest || 'default-tok'));
  const p = hashPrefix(prefix, count);
  return `acstate:${m}:${t}:${p}`;
}

export class PrefixKvCache {
  constructor(cfg = {}) {
    this.maxEntries = Math.max(1, Number(cfg.maxEntries ?? 16) | 0);
    this.maxBytes = Math.max(1024, Number(cfg.maxBytes ?? 128 * 1024 * 1024));
    this.opfsPersist = Boolean(cfg.opfsPersist);
    this._opfs = cfg.opfsStore || (this.opfsPersist ? new OpfsModelCache() : null);
    this._entries = new Map(); // key -> { snapshot: Uint8Array, bytes, seqLen, lastAccess, savedAt, meta }
    this._totalBytes = 0;
    this.hits = 0;
    this.misses = 0;
    this.evictions = 0;
    this.savedPrefillMs = 0;
  }

  _touch(key, entry) {
    this._entries.delete(key);
    entry.lastAccess = Date.now();
    this._entries.set(key, entry);
  }

  _evictIfNeeded() {
    while (this._entries.size > this.maxEntries || this._totalBytes > this.maxBytes) {
      const oldestKey = this._entries.keys().next().value;
      if (oldestKey === undefined) break;
      const oldest = this._entries.get(oldestKey);
      this._entries.delete(oldestKey);
      this._totalBytes -= oldest?.bytes || 0;
      this.evictions++;
    }
    if (this._totalBytes < 0) this._totalBytes = 0;
  }

  async get(key, persist = true) {
    const entry = this._entries.get(key);
    if (entry) {
      this._touch(key, entry);
      this.hits++;
      if (entry.prefillMs > 0) this.savedPrefillMs += entry.prefillMs;
      return entry;
    }
    if (persist && this.opfsPersist && this._opfs?.isSupported?.()) {
      const persisted = await this._opfs.get(key);
      if (persisted && persisted.byteLength > 0) {
        const loaded = {
          snapshot: persisted,
          bytes: persisted.byteLength,
          seqLen: 0,
          prefillMs: 0,
          lastAccess: Date.now(),
          savedAt: Date.now(),
          meta: { fromOpfs: true },
        };
        this._entries.set(key, loaded);
        this._totalBytes += loaded.bytes;
        this._evictIfNeeded();
        this.hits++;
        return loaded;
      }
    }
    this.misses++;
    return null;
  }

  async put(key, snapshot, meta = {}) {
    const u8 = snapshot instanceof Uint8Array
      ? snapshot
      : (snapshot instanceof ArrayBuffer ? new Uint8Array(snapshot) : new Uint8Array(snapshot.buffer, snapshot.byteOffset, snapshot.byteLength));
    const bytes = u8.byteLength;
    if (bytes === 0 || bytes > this.maxBytes) return false;

    return this._putOwned(key, new Uint8Array(u8), meta);
  }

  // Only for a fresh, unshared snapshot. Public put always copies
  // caller storage, including Node Buffers whose slice() aliases it.
  async _putOwned(key, copy, meta, persist = true) {
    const bytes = copy.byteLength;
    if (bytes === 0 || bytes > this.maxBytes) return false;
    const existing = this._entries.get(key);
    if (existing) {
      this._totalBytes -= existing.bytes;
      this._entries.delete(key);
    }

    const entry = {
      snapshot: copy,
      bytes,
      seqLen: Number(meta.seqLen ?? 0) | 0,
      prefillMs: Number(meta.prefillMs ?? 0),
      lastAccess: Date.now(),
      savedAt: Date.now(),
      meta,
    };
    this._entries.set(key, entry);
    this._totalBytes += bytes;
    this._evictIfNeeded();

    if (persist && this.opfsPersist && this._opfs?.isSupported?.()) {
      try { await this._opfs.put(key, copy); } catch { /* ignore quota error */ }
    }
    return true;
  }

  has(key) {
    return this._entries.has(key);
  }

  delete(key) {
    const entry = this._entries.get(key);
    if (!entry) return false;
    this._totalBytes -= entry.bytes;
    this._entries.delete(key);
    return true;
  }

  clear() {
    this._entries.clear();
    this._totalBytes = 0;
  }

  stats() {
    const total = this.hits + this.misses;
    return {
      entries: this._entries.size,
      bytes: this._totalBytes,
      maxEntries: this.maxEntries,
      maxBytes: this.maxBytes,
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
      hitRate: total > 0 ? Number((this.hits / total).toFixed(4)) : 0,
      savedPrefillMs: Number(this.savedPrefillMs.toFixed(2)),
      opfsPersist: this.opfsPersist,
    };
  }
}
