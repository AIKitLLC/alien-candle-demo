// web/radix_kv_router.js -- Zero-dep SGLang-inspired Radix Prefix Tree KV Cache Router.
//
// Maps shared token prefixes (Uint32Array / number[]) to binary .acstate KV snapshots.
// Features:
//   - Compressed radix trie with edge splitting
//   - Longest snapshot-bearing prefix match (defensive snapshot copies prevent caller mutation)
//   - Bounded maxEntries & maxBytes with terminal-only LRU eviction (never evicting pinned entries)
//   - Live telemetry via getStats()

function normalizeTokens(tokens) {
  if (tokens instanceof Uint32Array) return tokens;
  if (tokens instanceof Int32Array) {
    const out = new Uint32Array(tokens.length);
    for (let i = 0; i < tokens.length; i++) out[i] = tokens[i] >>> 0;
    return out;
  }
  if (Array.isArray(tokens)) {
    const out = new Uint32Array(tokens.length);
    for (let i = 0; i < tokens.length; i++) out[i] = Number(tokens[i]) >>> 0;
    return out;
  }
  throw new TypeError('tokens must be a Uint32Array, Int32Array, or number[]');
}

function copyBytes(bytes) {
  if (bytes instanceof Uint8Array) return bytes.slice();
  if (bytes instanceof ArrayBuffer) return new Uint8Array(bytes).slice();
  if (ArrayBuffer.isView(bytes)) {
    return new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength).slice();
  }
  throw new TypeError('snapshotBytes must be a Uint8Array, ArrayBuffer, or ArrayBufferView');
}

function commonPrefixLen(a, aOff, b, bOff) {
  const maxLen = Math.min(a.length - aOff, b.length - bOff);
  let k = 0;
  while (k < maxLen && a[aOff + k] === b[bOff + k]) k++;
  return k;
}

export class RadixKvRouter {
  /**
   * @param {{ maxEntries?: number, maxBytes?: number }} [opts]
   */
  constructor(opts = {}) {
    this.maxEntries = Math.max(1, Number(opts.maxEntries ?? 64) | 0);
    this.maxBytes = Math.max(1, Number(opts.maxBytes ?? 256 * 1024 * 1024));
    this._nextId = 1;
    this._clock = 0;
    this._root = {
      id: 0,
      edge: new Uint32Array(0),
      parent: null,
      children: new Map(),
      snapshot: null,
      pinned: false,
      lastAccess: 0,
      depth: 0,
    };
    this._entries = 0;
    this._bytesUsed = 0;
    this._pinnedEntries = 0;
    this._hits = 0;
    this._misses = 0;
    this._savedPromptTokens = 0;
    this._evictions = 0;
  }

  _newNode(edge, parent) {
    return {
      id: this._nextId++,
      edge,
      parent,
      children: new Map(),
      snapshot: null,
      pinned: false,
      lastAccess: ++this._clock,
      depth: parent ? parent.depth + edge.length : 0,
    };
  }

  /**
   * Finds the longest matching prefix that carries a .acstate snapshot.
   * Returns a defensive copy of snapshotBytes so callers can never mutate cached state.
   *
   * @param {Uint32Array | Int32Array | number[]} tokens
   * @param {{ recordStats?: boolean }} [opts]
   * @returns {{ matchedLen: number, snapshotBytes: Uint8Array | null, nodeId: number | null }}
   */
  matchLongestPrefix(tokens, { recordStats = true } = {}) {
    const toks = normalizeTokens(tokens);
    let curr = this._root;
    let pos = 0;
    let bestNode = null;
    let bestLen = 0;

    while (pos < toks.length) {
      const child = curr.children.get(toks[pos]);
      if (!child) break;
      const k = commonPrefixLen(child.edge, 0, toks, pos);
      if (k < child.edge.length) break;
      pos += k;
      curr = child;
      curr.lastAccess = ++this._clock;
      if (curr.snapshot !== null) {
        bestNode = curr;
        bestLen = pos;
      }
    }

    if (bestNode !== null) {
      bestNode.lastAccess = ++this._clock;
      if (recordStats) {
        this._hits++;
        this._savedPromptTokens += bestLen;
      }
      return {
        matchedLen: bestLen,
        snapshotBytes: bestNode.snapshot.slice(),
        nodeId: bestNode.id,
      };
    }

    if (recordStats) this._misses++;
    return { matchedLen: 0, snapshotBytes: null, nodeId: null };
  }

  _findLruEvictableTerminal(excludeNode) {
    let victim = null;
    const stack = [this._root];
    while (stack.length > 0) {
      const node = stack.pop();
      if (node.children.size > 0) {
        for (const child of node.children.values()) stack.push(child);
        continue;
      }
      if (node === this._root || node === excludeNode) continue;
      if (node.snapshot === null || node.pinned) continue;
      if (victim === null || node.lastAccess < victim.lastAccess) {
        victim = node;
      }
    }
    return victim;
  }

  _pruneEmptyAncestors(node) {
    let curr = node;
    while (curr && curr !== this._root && curr.snapshot === null && curr.children.size === 0) {
      const parent = curr.parent;
      if (!parent) break;
      parent.children.delete(curr.edge[0]);
      curr.parent = null;
      curr = parent;
    }
  }

  _evictFor(extraEntries, extraBytes, excludeNode) {
    while (
      this._entries + extraEntries > this.maxEntries ||
      this._bytesUsed + extraBytes > this.maxBytes
    ) {
      const victim = this._findLruEvictableTerminal(excludeNode);
      if (!victim) return false;
      this._bytesUsed -= victim.snapshot.byteLength;
      victim.snapshot = null;
      this._entries--;
      this._evictions++;
      this._pruneEmptyAncestors(victim);
    }
    if (this._bytesUsed < 0) this._bytesUsed = 0;
    return true;
  }

  _locateOrSplit(toks) {
    let curr = this._root;
    let pos = 0;

    while (pos < toks.length) {
      const child = curr.children.get(toks[pos]);
      if (!child) {
        const leaf = this._newNode(toks.slice(pos), curr);
        curr.children.set(leaf.edge[0], leaf);
        return { node: leaf, createdSplit: null };
      }
      const k = commonPrefixLen(child.edge, 0, toks, pos);
      if (k < child.edge.length) {
        const splitNode = this._newNode(child.edge.slice(0, k), curr);
        const oldSuffix = child.edge.slice(k);
        child.edge = oldSuffix;
        child.parent = splitNode;
        splitNode.children.set(oldSuffix[0], child);
        curr.children.set(splitNode.edge[0], splitNode);

        pos += k;
        if (pos === toks.length) {
          return { node: splitNode, createdSplit: splitNode };
        }
        const leaf = this._newNode(toks.slice(pos), splitNode);
        splitNode.children.set(leaf.edge[0], leaf);
        return { node: leaf, createdSplit: splitNode };
      }
      pos += k;
      curr = child;
    }
    return { node: curr, createdSplit: null };
  }

  _findExactNode(toks) {
    let curr = this._root;
    let pos = 0;
    while (pos < toks.length) {
      const child = curr.children.get(toks[pos]);
      if (!child) return null;
      const k = commonPrefixLen(child.edge, 0, toks, pos);
      if (k < child.edge.length) return null;
      pos += k;
      curr = child;
    }
    return curr;
  }

  /**
   * Inserts or updates a prefix -> .acstate snapshot entry.
   * Respects maxEntries and maxBytes via terminal-only LRU eviction; never evicts pinned entries.
   *
   * @param {Uint32Array | Int32Array | number[]} tokens
   * @param {Uint8Array | ArrayBuffer | ArrayBufferView} snapshotBytes
   * @param {{ pinned?: boolean }} [opts]
   * @returns {{ nodeId: number | null, inserted: boolean }}
   */
  insertPrefix(tokens, snapshotBytes, { pinned = false } = {}) {
    const toks = normalizeTokens(tokens);
    const snap = copyBytes(snapshotBytes);
    if (toks.length === 0 || snap.byteLength === 0 || snap.byteLength > this.maxBytes) {
      return { nodeId: null, inserted: false };
    }

    const existing = this._findExactNode(toks);
    const extraEntries = existing && existing.snapshot !== null ? 0 : 1;
    const oldBytes = existing && existing.snapshot !== null ? existing.snapshot.byteLength : 0;
    const extraBytes = snap.byteLength - oldBytes;

    // Make room BEFORE mutating/creating nodes so pinned saturation rejects cleanly without leaks.
    if (extraEntries > 0 || extraBytes > 0) {
      if (!this._evictFor(extraEntries, extraBytes, existing)) {
        return { nodeId: null, inserted: false };
      }
    }

    const { node } = this._locateOrSplit(toks);
    const hadSnap = node.snapshot !== null;
    if (hadSnap) {
      this._bytesUsed -= node.snapshot.byteLength;
      if (node.pinned && !pinned) this._pinnedEntries--;
      else if (!node.pinned && pinned) this._pinnedEntries++;
    } else {
      this._entries++;
      if (pinned) this._pinnedEntries++;
    }

    node.snapshot = snap;
    node.pinned = Boolean(pinned);
    node.lastAccess = ++this._clock;
    this._bytesUsed += snap.byteLength;

    return { nodeId: node.id, inserted: true };
  }

  /**
   * Clears all cached entries and resets occupancy (preserving lifetime counters).
   */
  clear() {
    this._root.children.clear();
    this._entries = 0;
    this._bytesUsed = 0;
    this._pinnedEntries = 0;
  }

  getStats() {
    const total = this._hits + this._misses;
    return {
      hits: this._hits,
      misses: this._misses,
      savedPromptTokens: this._savedPromptTokens,
      evictions: this._evictions,
      entries: this._entries,
      bytesUsed: this._bytesUsed,
      maxEntries: this.maxEntries,
      maxBytes: this.maxBytes,
      pinnedEntries: this._pinnedEntries,
      hitRate: total > 0 ? Number((this._hits / total).toFixed(4)) : 0,
    };
  }
}

export default RadixKvRouter;
