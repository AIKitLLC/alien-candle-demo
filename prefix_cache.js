// web/prefix_cache.js -- Zero-dep multi-entry .acstate LRU prefix KV cache (+ optional OPFS persistence).
//
// Keys entries deterministically by (modelDigest, tokenizerDigest, prefixHash) using 64-bit FNV-1a hex
// so repeated repo headers, tool instructions, and FIM/edit prefixes skip redundant prefill (5x+ TTFT gain).

import { OpfsModelCache } from './opfs_cache.js';

const enc = new TextEncoder();
const FNV_OFFSET = 14695981039346656037n;
const FNV_PRIME = 1099511628211n;
const FNV_MASK = (1n << 64n) - 1n;

export function fnv1a64Hex(input) {
  let h = FNV_OFFSET;
  if (typeof input === 'string') {
    const u8 = enc.encode(input);
    for (let i = 0; i < u8.length; i++) {
      h ^= BigInt(u8[i]);
      h = (h * FNV_PRIME) & FNV_MASK;
    }
  } else if (input instanceof Uint8Array) {
    for (let i = 0; i < input.length; i++) {
      h ^= BigInt(input[i]);
      h = (h * FNV_PRIME) & FNV_MASK;
    }
  } else if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    for (let i = 0; i < input.length; i++) {
      const v = BigInt((Number(input[i]) >>> 0) & 0xffffffff);
      h ^= v & 0xffn;
      h = (h * FNV_PRIME) & FNV_MASK;
      h ^= (v >> 8n) & 0xffn;
      h = (h * FNV_PRIME) & FNV_MASK;
      h ^= (v >> 16n) & 0xffn;
      h = (h * FNV_PRIME) & FNV_MASK;
      h ^= (v >> 24n) & 0xffn;
      h = (h * FNV_PRIME) & FNV_MASK;
    }
  }
  return h.toString(16).padStart(16, '0');
}

/**
 * Computes a deterministic cache key from (modelDigest, tokenizerDigest, prefix).
 */
export function computePrefixKey(modelDigest, tokenizerDigest, prefix) {
  const m = fnv1a64Hex(String(modelDigest || 'default-model'));
  const t = fnv1a64Hex(String(tokenizerDigest || 'default-tok'));
  const p = fnv1a64Hex(prefix);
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

  async get(key) {
    const entry = this._entries.get(key);
    if (entry) {
      this._touch(key, entry);
      this.hits++;
      if (entry.prefillMs > 0) this.savedPrefillMs += entry.prefillMs;
      return entry;
    }
    if (this.opfsPersist && this._opfs?.isSupported?.()) {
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

    const existing = this._entries.get(key);
    if (existing) {
      this._totalBytes -= existing.bytes;
      this._entries.delete(key);
    }

    const copy = u8.slice();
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

    if (this.opfsPersist && this._opfs?.isSupported?.()) {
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
