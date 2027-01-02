// web/radix_kv_router.js -- Zero-dep SGLang-inspired Radix Prefix Tree KV Cache Router.
//
// Maps shared token prefixes (Uint32Array / number[]) to binary .acstate KV snapshots.
// Features:
//   - Compressed radix trie with edge splitting
//   - Longest snapshot-bearing prefix match (defensive snapshot copies prevent caller mutation)
//   - Bounded maxEntries & maxBytes with atomic two-tier LRU eviction (prefers terminals,
//     falls back to unpinned internal snapshots under pinned/excluded children, never evicts
//     pinned entries, and aborts with zero mutations if evictable space is insufficient)
//   - Empty-leaf pruning and single-child edge coalescing after eviction
//   - Live telemetry via getStats()

function normalizeTokens(tokens) {
  if (tokens instanceof Uint32Array) return tokens;
  if (tokens instanceof Int32Array) return new Uint32Array(tokens);
  if (Array.isArray(tokens)) {
    const out = new Uint32Array(tokens.length);
    for (let i = 0; i < tokens.length; i++) out[i] = Number(tokens[i]) >>> 0;
    return out;
  }
  throw new TypeError('tokens must be a Uint32Array, Int32Array, or number[]');
}

function snapshotView(bytes) {
  if (bytes instanceof Uint8Array) return bytes;
  if (bytes instanceof ArrayBuffer) return new Uint8Array(bytes);
  if (ArrayBuffer.isView(bytes)) {
    return new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }
  throw new TypeError('snapshotBytes must be a Uint8Array, ArrayBuffer, or ArrayBufferView');
}

// The SDK can request a copy directly into linear memory. Never pass
// the private source to a caller-provided setter.
function copySnapshot(source, destination) {
  if (!destination) return source.slice();
  const bytes = destination(source.byteLength);
  Uint8Array.prototype.set.call(bytes, source);
  return bytes;
}

// A slot can retain a checkpoint after eviction without retaining the trie.
// The handle exposes only copies. Neither the engine nor the caller owns
// the array shared by the slot and the router.
const checkpoints = new WeakMap();

export function createKvCheckpoint(bytes) {
  const owned = new Uint8Array(snapshotView(bytes));
  const handle = Object.freeze({ copy: () => owned.slice() });
  checkpoints.set(handle, owned);
  return handle;
}

export function isKvCheckpoint(value) {
  return checkpoints.has(value);
}

// Heap storage is local to a multi-victim plan. Access stamps are unique.
function siftDown(heap, index, node) {
  for (let child = 2 * index + 1; child < heap.length; child = 2 * index + 1) {
    if (child + 1 < heap.length && heap[child + 1].lastAccess < heap[child].lastAccess) child++;
    if (heap[child].lastAccess >= node.lastAccess) break;
    heap[index] = heap[child];
    index = child;
  }
  heap[index] = node;
}

function heapify(heap) {
  for (let i = Math.floor(heap.length / 2) - 1; i >= 0; i--) siftDown(heap, i, heap[i]);
}

function takeOldest(heap) {
  const oldest = heap[0];
  const tail = heap.pop();
  if (heap.length) siftDown(heap, 0, tail);
  return oldest;
}

function promote(heap, node) {
  let i = heap.length;
  while (i > 0) {
    const parent = Math.floor((i - 1) / 2);
    if (heap[parent].lastAccess <= node.lastAccess) break;
    heap[i] = heap[parent];
    i = parent;
  }
  heap[i] = node;
}

// The persistent heap orders unpinned snapshots by tier, then access.
// A node can change tier when its first child appears or its last disappears.
function evictsBefore(a, b) {
  const leaf = !a.children.size;
  const otherLeaf = !b.children.size;
  return leaf === otherLeaf ? a.lastAccess < b.lastAccess : leaf;
}

function placeVictim(heap, i, node, downOnly = false) {
  while (!downOnly && i > 0) {
    const parent = (i - 1) >>> 1;
    if (!evictsBefore(node, heap[parent])) break;
    heap[i] = heap[parent];
    heap[i].evictIndex = i;
    i = parent;
  }
  for (let child = 2 * i + 1; child < heap.length; child = 2 * i + 1) {
    if (child + 1 < heap.length && evictsBefore(heap[child + 1], heap[child])) child++;
    if (!evictsBefore(heap[child], node)) break;
    heap[i] = heap[child];
    heap[i].evictIndex = i;
    i = child;
  }
  heap[i] = node;
  node.evictIndex = i;
}

function removeVictim(heap, node) {
  const i = node.evictIndex;
  if (i < 0) return;
  node.evictIndex = -1;
  const last = heap.pop();
  if (i < heap.length) placeVictim(heap, i, last);
}

function firstVictim(heap, exclude) {
  if (heap[0] !== exclude) return heap[0];
  // When replacing the oldest snapshot, the runner-up is a root child.
  return heap.length > 2 && evictsBefore(heap[2], heap[1]) ? heap[2] : heap[1];
}

// The persistent heap is a read-only search tree during planning. A leaf
// in the radix trie can have both kinds of children in that heap. Defer
// internal candidates until no more trie leaves can be removed.
function expandVictim(heap, node, leaves, deferred) {
  const left = 2 * node.evictIndex + 1;
  const end = Math.min(left + 2, heap.length);
  for (let i = left; i < end; i++) {
    const child = heap[i];
    if (child.children.size) deferred.push(child);
    else promote(leaves, child);
  }
}

// Node can compare contiguous words in native code through two byte views.
// Equality is endian independent. Browsers use the scalar path.
const compareBytes = globalThis.process?.versions?.node ? globalThis.Buffer?.compare : null;

function equalWords(a, aOff, b, bOff, count) {
  const bytes = count * 4;
  return compareBytes(
    new Uint8Array(a.buffer, a.byteOffset + aOff * 4, bytes),
    new Uint8Array(b.buffer, b.byteOffset + bOff * 4, bytes),
  ) === 0;
}

// Both inputs are normalized Uint32Array views. Check the first words
// directly so early differences do not allocate views.
export function commonTokenPrefix(a, aOff, b, bOff) {
  const n = Math.min(a.length - aOff, b.length - bOff);
  let k = 0;
  if (compareBytes && n >= 1024) {
    while (k < 8 && a[aOff + k] === b[bOff + k]) k++;
    if (k < 8) return k;
    if (equalWords(a, aOff, b, bOff, n)) return n;
    // The range ending at hi contains a mismatch. Narrow it to a small
    // scalar tail without rescanning a verified prefix.
    let hi = n;
    while (hi - k > 256) {
      const mid = k + Math.floor((hi - k) / 2);
      if (equalWords(a, aOff + k, b, bOff + k, mid - k)) k = mid;
      else hi = mid;
    }
  }
  while (k < n && a[aOff + k] === b[bOff + k]) k++;
  return k;
}

// The child map already matched token zero. Lookups require the entire
// edge, unlike insertion where the exact split position matters.
function matchesEdge(edge, tokens, pos) {
  const n = edge.length;
  if (n >= 64 && edge[n - 1] !== (Number(tokens[pos + n - 1]) >>> 0)) return false;
  if (compareBytes && n >= 256 && ArrayBuffer.isView(tokens)) {
    for (let i = 1; i < 8; i++) {
      if (edge[i] !== (Number(tokens[pos + i]) >>> 0)) return false;
    }
    return equalWords(edge, 0, tokens, pos, n);
  }
  for (let i = 1; i < n; i++) {
    if (edge[i] !== (Number(tokens[pos + i]) >>> 0)) return false;
  }
  return true;
}

// Only split private, immutable trie storage. Copy short pieces so a
// surviving edge cannot keep more than four times its own token data.
function edgePart(edge, start, end) {
  const bytes = (end - start) * Uint32Array.BYTES_PER_ELEMENT;
  return bytes >= 256 && bytes * 4 >= edge.buffer.byteLength
    ? edge.subarray(start, end) : edge.slice(start, end);
}

function adjacentEdgeView(prefix, suffix, length) {
  const after = prefix.byteOffset + prefix.byteLength;
  if (prefix.buffer === suffix.buffer && after === suffix.byteOffset) {
    return new Uint32Array(prefix.buffer, prefix.byteOffset, length);
  }
  // One side may have been copied to avoid retaining a long buffer. Extend
  // the larger view only when the adjacent tokens still match the other
  // edge. A different surviving sibling may have the same length.
  if (prefix.length >= suffix.length && after + suffix.byteLength <= prefix.buffer.byteLength) {
    const view = new Uint32Array(prefix.buffer, prefix.byteOffset, length);
    if (commonTokenPrefix(view, prefix.length, suffix, 0) === suffix.length) return view;
  } else if (suffix.length > prefix.length && suffix.byteOffset >= prefix.byteLength) {
    const view = new Uint32Array(suffix.buffer, suffix.byteOffset - prefix.byteLength, length);
    if (commonTokenPrefix(view, 0, prefix, 0) === prefix.length) return view;
  }
  return null;
}

function joinEdges(prefix, suffix) {
  const length = prefix.length + suffix.length;
  if (length > 64) {
    const view = adjacentEdgeView(prefix, suffix, length);
    if (view) return view;
  }
  const merged = new Uint32Array(length);
  merged.set(prefix);
  merged.set(suffix, prefix.length);
  return merged;
}

function normalizeNsSegment(v) {
  if (v === undefined || v === null) return '';
  return String(v).trim();
}

export function buildRadixNamespaceKey(baseModel = '', adapterId = '') {
  const base = normalizeNsSegment(baseModel);
  const adapter = normalizeNsSegment(adapterId);
  if (!base && !adapter) return '';
  return `${base}\u0000${adapter}`;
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
    this._root = this._makeRoot('', '');
    this._adapterRoots = new Map(); // nsKey -> root node
    this._adapterStats = new Map(); // adapterId -> { hits, misses, entries, bytesUsed }
    this._evictHeap = null;
    this._touches = 0;
    this._entries = 0;
    this._bytesUsed = 0;
    this._pinnedEntries = 0;
    this._hits = 0;
    this._misses = 0;
    this._adapterHits = 0;
    this._adapterMisses = 0;
    this._savedPromptTokens = 0;
    this._evictions = 0;
  }

  _makeRoot(baseModel, adapterId) {
    return {
      id: 0,
      edge: new Uint32Array(0),
      parent: null,
      children: new Map(),
      snapshot: null,
      pinned: false,
      lastAccess: 0,
      evictIndex: -1,
      baseModel,
      adapterId,
    };
  }

  _getAdapterStat(adapterId) {
    if (!adapterId) return null;
    let s = this._adapterStats.get(adapterId);
    if (!s) {
      s = { hits: 0, misses: 0, entries: 0, bytesUsed: 0 };
      this._adapterStats.set(adapterId, s);
    }
    return s;
  }

  _getRoot(baseModel = '', adapterId = '', create = false) {
    const base = normalizeNsSegment(baseModel);
    const adapter = normalizeNsSegment(adapterId);
    if (!base && !adapter) return this._root;
    const nsKey = `${base}\u0000${adapter}`;
    let root = this._adapterRoots.get(nsKey);
    if (!root && create) {
      root = this._makeRoot(base, adapter);
      this._adapterRoots.set(nsKey, root);
    }
    return root || null;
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
      evictIndex: -1,
      baseModel: parent ? parent.baseModel : '',
      adapterId: parent ? parent.adapterId : '',
    };
  }

  /**
   * Finds the longest matching prefix that carries a .acstate snapshot.
   * Keyed by (baseModel, adapterId) with canonical empty sentinel "" for base-only fast path.
   *
   * @param {Uint32Array | Int32Array | number[]} tokens
   * @param {{ recordStats?: boolean, baseModel?: string, adapterId?: string }} [opts]
   * @returns {{ matchedLen: number, snapshotBytes: Uint8Array | null, nodeId: number | null }}
   */
  matchLongestPrefix(tokens, { recordStats = true, baseModel = '', adapterId = '' } = {}) {
    const toks = tokens instanceof Int32Array
      ? new Uint32Array(tokens.buffer, tokens.byteOffset, tokens.length)
      : Array.isArray(tokens) ? tokens : normalizeTokens(tokens);
    return this._match(toks, toks.length, recordStats, null, baseModel, adapterId);
  }

  // The scheduler stops before the last prompt token for first logits.
  // Convert plain array values only along edges actually visited.
  _match(toks, limit, recordStats, destination = null, baseModel = '', adapterId = '') {
    const normAdapter = normalizeNsSegment(adapterId);
    const root = (!baseModel && !normAdapter)
      ? this._root
      : this._getRoot(baseModel, normAdapter, false);

    if (!root) {
      if (recordStats) {
        this._misses++;
        if (normAdapter) {
          this._adapterMisses++;
          this._getAdapterStat(normAdapter).misses++;
        }
      }
      return { matchedLen: 0, snapshotBytes: null, nodeId: null };
    }

    let curr = root;
    let pos = 0;
    let bestNode = null;
    let bestLen = 0;

    while (pos < limit) {
      // Holes in a plain token array normalize to zero.
      const child = curr.children.get(Number(toks[pos]) >>> 0);
      if (!child || child.edge.length > limit - pos) break;
      if (!matchesEdge(child.edge, toks, pos)) break;
      pos += child.edge.length;
      curr = child;
      curr.lastAccess = ++this._clock;
      if (this._evictHeap && curr.evictIndex >= 0) {
        // A long read-only phase should not keep paying for heap repairs.
        // The next admission scan reconstructs indices for all eligible nodes.
        if (--this._touches <= 0) this._evictHeap = null;
        else placeVictim(this._evictHeap, curr.evictIndex, curr, true);
      }
      if (curr.snapshot !== null) {
        bestNode = curr;
        bestLen = pos;
      }
    }

    if (bestNode !== null) {
      // No later snapshot was reached, so the final stamp preserves heap order.
      bestNode.lastAccess = ++this._clock;
      if (recordStats) {
        this._hits++;
        this._savedPromptTokens += bestLen;
        if (normAdapter) {
          this._adapterHits++;
          this._getAdapterStat(normAdapter).hits++;
        }
      }
      return {
        matchedLen: bestLen,
        snapshotBytes: copySnapshot(bestNode.snapshot, destination),
        nodeId: bestNode.id,
      };
    }

    if (recordStats) {
      this._misses++;
      if (normAdapter) {
        this._adapterMisses++;
        this._getAdapterStat(normAdapter).misses++;
      }
    }
    return { matchedLen: 0, snapshotBytes: null, nodeId: null };
  }

  _planEvictions(extraEntries, extraBytes, excludeNode) {
    const needEntries = this._entries + extraEntries - this.maxEntries;
    const needBytes = this._bytesUsed + extraBytes - this.maxBytes;
    if (needEntries <= 0 && needBytes <= 0) return [];

    const heap = this._evictHeap;
    if (heap) {
      const first = firstVictim(heap, excludeNode);
      if (!first || needEntries > heap.length) return null;
      if (needEntries <= 1 && first.snapshot.byteLength >= needBytes) return [first];
      return this._planMany(heap, needEntries, needBytes, excludeNode);
    }

    return this._scanEvictions(needEntries, needBytes, excludeNode);
  }

  // Small caches and cold indexes require a scan.
  _scanEvictions(needEntries, needBytes, excludeNode) {
    const candidates = [];
    let oldest = null;
    let fallback = null;
    const stack = [this._root];
    for (const r of this._adapterRoots.values()) stack.push(r);
    while (stack.length) {
      const node = stack.pop();
      for (const child of node.children.values()) stack.push(child);
      if (node === excludeNode || node.pinned || !node.snapshot) continue;
      candidates.push(node);
      if (!node.children.size) {
        if (!oldest || node.lastAccess < oldest.lastAccess) oldest = node;
      } else if (!fallback || node.lastAccess < fallback.lastAccess) {
        fallback = node;
      }
    }
    const first = oldest || fallback;
    if (!first || candidates.length < needEntries) return null;
    const victims = needEntries <= 1 && first.snapshot.byteLength >= needBytes
      ? [first] : this._planMany(candidates, needEntries, needBytes, excludeNode);
    // Index only complete scans after successful, non-bulk plans.
    const height = 32 - Math.clz32(this._entries);
    if (!victims || excludeNode || victims.length * height >= this._entries) return victims;
    // A cold multi-victim plan already built a temporary heap. Amortizing
    // a second heap takes a larger cache than in the single-victim case.
    if (this._entries >= (victims.length === 1 ? 32 : 64)) {
      for (let i = candidates.length - 1; i >= 0; i--) {
        placeVictim(candidates, i, candidates[i], true);
      }
      this._evictHeap = candidates;
      this._touches = Math.ceil(this._entries / height);
    }
    return victims;
  }

  _planMany(candidates, count, bytes, excludeNode) {
    // For small plans enumerate only a frontier of the persistent heap.
    // Use bottom-up heapification beyond one eighth of either budget.
    const lazy = candidates === this._evictHeap &&
      count * 8 <= candidates.length && bytes * 8 <= this._bytesUsed;
    const leaves = [];
    const deferred = [];
    if (lazy) {
      const root = candidates[0];
      (root.children.size ? deferred : leaves).push(root);
    } else {
      for (const n of candidates) {
        if (!n.children.size && n !== excludeNode) leaves.push(n);
      }
      heapify(leaves);
    }
    const remaining = new Map();
    const victims = [];
    while (leaves.length) {
      const node = takeOldest(leaves);
      // A promoted parent still has children in the unmodified trie. Its
      // heap descendants belong to the deferred tier, even after promotion.
      if (lazy && !node.children.size) {
        expandVictim(candidates, node, leaves, deferred);
        if (node === excludeNode) continue;
      }
      victims.push(node);
      bytes -= node.snapshot.byteLength;
      if (victims.length >= count && bytes <= 0) return victims;

      this._promoteParent(node, remaining, leaves, excludeNode);
    }

    return this._planInternal(candidates, lazy ? deferred : null, remaining,
      victims, count, bytes, excludeNode);
  }

  _planInternal(candidates, deferred, remaining, victims, count, bytes, excludeNode) {
    // Surviving branches end at protected snapshots. Removing their
    // internal snapshots cannot expose another leaf.
    const internal = deferred ??
      candidates.filter(n => n.children.size && n !== excludeNode && remaining.get(n) !== 0);
    heapify(internal);
    while (internal.length) {
      const node = takeOldest(internal);
      if (deferred) {
        // All descendants of an internal heap candidate are internal too.
        const left = 2 * node.evictIndex + 1;
        if (left < candidates.length) promote(internal, candidates[left]);
        if (left + 1 < candidates.length) promote(internal, candidates[left + 1]);
        if (node === excludeNode || remaining.get(node) === 0) continue;
      }
      victims.push(node);
      bytes -= node.snapshot.byteLength;
      if (victims.length >= count && bytes <= 0) return victims;
    }
    return null;
  }

  // Simulate pruning only along affected paths. A snapshot becomes
  // eligible exactly once, when its last live child disappears.
  _promoteParent(node, remaining, leaves, excludeNode) {
    for (let p = node.parent; p && p.parent !== null; p = p.parent) {
      const left = (remaining.get(p) ?? p.children.size) - 1;
      remaining.set(p, left);
      if (left) break;
      if (p.snapshot) {
        if (!p.pinned && p !== excludeNode) promote(leaves, p);
        break;
      }
    }
  }

  _pruneEmptyAncestors(node) {
    let curr = node;
    while (curr && curr.parent !== null && curr.snapshot === null && curr.children.size === 0) {
      const parent = curr.parent;
      if (!parent) break;
      parent.children.delete(curr.edge[0]);
      curr.parent = null;
      curr = parent;
    }

    if (this._evictHeap && curr && curr.evictIndex >= 0 && !curr.children.size) {
      placeVictim(this._evictHeap, curr.evictIndex, curr);
    }
    if (curr && curr.parent !== null && curr.snapshot === null && curr.children.size === 1) {
      const onlyChild = curr.children.values().next().value;
      const merged = joinEdges(curr.edge, onlyChild.edge);
      onlyChild.edge = merged;
      onlyChild.parent = curr.parent;
      curr.parent.children.set(merged[0], onlyChild);
      curr.parent = null;
      curr.children.clear();
    }
  }

  _commitEvictions(victims) {
    // Bound heap repairs between evictions by the cost of one full scan.
    const height = 32 - Math.clz32(this._entries);
    if (this._evictHeap) this._touches = Math.ceil(this._entries / height);
    // A bulk plan already walked the cache. Drop the index instead of
    // maintaining it for k removals when k log n exceeds a linear rebuild.
    if (this._evictHeap && victims.length * height >= this._entries) {
      this._evictHeap = null;
    }
    for (let i = 0; i < victims.length; i++) {
      const victim = victims[i];
      if (this._evictHeap) removeVictim(this._evictHeap, victim);
      else victim.evictIndex = -1;
      const snapBytes = victim.snapshot.byteLength;
      this._bytesUsed -= snapBytes;
      if (victim.adapterId) {
        const st = this._getAdapterStat(victim.adapterId);
        st.entries = Math.max(0, st.entries - 1);
        st.bytesUsed = Math.max(0, st.bytesUsed - snapBytes);
      }
      victim.snapshot = null;
      this._entries--;
      this._evictions++;
      this._pruneEmptyAncestors(victim);
    }
    if (this._bytesUsed < 0) this._bytesUsed = 0;
  }

  _locateOrSplit(toks, root = this._root) {
    let curr = root;
    let pos = 0;

    while (pos < toks.length) {
      const child = curr.children.get(toks[pos]);
      if (!child) {
        const leaf = this._newNode(toks.slice(pos), curr);
        curr.children.set(leaf.edge[0], leaf);
        if (this._evictHeap && curr.evictIndex >= 0 && curr.children.size === 1) {
          placeVictim(this._evictHeap, curr.evictIndex, curr, true);
        }
        return leaf;
      }
      const k = commonTokenPrefix(child.edge, 0, toks, pos);
      if (k < child.edge.length) {
        const splitNode = this._newNode(edgePart(child.edge, 0, k), curr);
        const oldSuffix = edgePart(child.edge, k, child.edge.length);
        child.edge = oldSuffix;
        child.parent = splitNode;
        splitNode.children.set(oldSuffix[0], child);
        curr.children.set(splitNode.edge[0], splitNode);

        pos += k;
        if (pos === toks.length) {
          return splitNode;
        }
        const leaf = this._newNode(toks.slice(pos), splitNode);
        splitNode.children.set(leaf.edge[0], leaf);
        return leaf;
      }
      pos += k;
      curr = child;
    }
    return curr;
  }

  _findExactNode(toks, root = this._root) {
    let curr = root;
    let pos = 0;
    while (pos < toks.length) {
      const child = curr.children.get(toks[pos]);
      if (!child || child.edge.length > toks.length - pos) return null;
      if (!matchesEdge(child.edge, toks, pos)) return null;
      pos += child.edge.length;
      curr = child;
    }
    return curr;
  }

  /**
   * Inserts or updates a prefix -> .acstate snapshot entry keyed by (baseModel, adapterId).
   * Respects maxEntries and maxBytes via terminal-only LRU eviction; never evicts pinned entries.
   *
   * @param {Uint32Array | Int32Array | number[]} tokens
   * @param {Uint8Array | ArrayBuffer | ArrayBufferView | ReturnType<typeof createKvCheckpoint>} snapshotBytes
   * @param {{ pinned?: boolean, baseModel?: string, adapterId?: string }} [opts]
   * @returns {{ nodeId: number | null, inserted: boolean }}
   */
  insertPrefix(tokens, snapshotBytes, { pinned = false, baseModel = '', adapterId = '' } = {}) {
    const toks = normalizeTokens(tokens);
    const shared = checkpoints.get(snapshotBytes);
    const snap = shared ?? snapshotView(snapshotBytes);
    if (toks.length === 0 || snap.byteLength === 0 || snap.byteLength > this.maxBytes) {
      return { nodeId: null, inserted: false };
    }

    const normAdapter = normalizeNsSegment(adapterId);
    const root = (!baseModel && !normAdapter)
      ? this._root
      : this._getRoot(baseModel, normAdapter, true);

    // When even a new key fits, insertion itself is the only walk needed.
    const pressure = this._entries + 1 > this.maxEntries ||
      this._bytesUsed + snap.byteLength > this.maxBytes;
    const existing = pressure ? this._findExactNode(toks, root) : null;
    const extraEntries = existing && existing.snapshot !== null ? 0 : 1;
    const oldBytes = existing && existing.snapshot !== null ? existing.snapshot.byteLength : 0;
    const extraBytes = snap.byteLength - oldBytes;

    // Make room BEFORE mutating/creating nodes so pinned saturation rejects cleanly without leaks.
    const victims = this._planEvictions(extraEntries, extraBytes, existing);
    if (!victims) return { nodeId: null, inserted: false };
    // Allocate before mutation, and never use Buffer.slice (it aliases).
    const owned = shared ?? new Uint8Array(snap);
    if (victims.length) this._commitEvictions(victims);

    // An excluded snapshot survives pruning. A snapshot-free branch may
    // have coalesced during eviction, so locate it again in that case.
    const node = existing && (existing.snapshot || !victims.length)
      ? existing : this._locateOrSplit(toks, root);
    const hadSnap = node.snapshot !== null;
    const prevBytes = hadSnap ? node.snapshot.byteLength : 0;
    if (hadSnap) {
      this._bytesUsed -= prevBytes;
      if (node.pinned && !pinned) this._pinnedEntries--;
      else if (!node.pinned && pinned) this._pinnedEntries++;
    } else {
      this._entries++;
      if (pinned) this._pinnedEntries++;
    }

    node.snapshot = owned;
    node.pinned = Boolean(pinned);
    node.lastAccess = ++this._clock;
    this._indexSnapshot(node);
    this._bytesUsed += snap.byteLength;

    if (normAdapter) {
      const st = this._getAdapterStat(normAdapter);
      if (!hadSnap) st.entries++;
      st.bytesUsed = Math.max(0, st.bytesUsed - prevBytes + snap.byteLength);
    }

    return { nodeId: node.id, inserted: true };
  }

  insert(tokens, snapshotBytes, opts = {}) {
    return this.insertPrefix(tokens, snapshotBytes, opts);
  }

  evictAdapter(adapterId, baseModel = '') {
    const normAdapter = normalizeNsSegment(adapterId);
    if (!normAdapter) return { evictedEntries: 0, freedBytes: 0 };
    const normBase = normalizeNsSegment(baseModel);
    let evictedEntries = 0;
    let freedBytes = 0;
    for (const [nsKey, root] of [...this._adapterRoots.entries()]) {
      if (root.adapterId !== normAdapter) continue;
      if (normBase && root.baseModel !== normBase) continue;
      const stack = [root];
      while (stack.length) {
        const n = stack.pop();
        for (const c of n.children.values()) stack.push(c);
        if (n.snapshot) {
          freedBytes += n.snapshot.byteLength;
          evictedEntries++;
          this._bytesUsed = Math.max(0, this._bytesUsed - n.snapshot.byteLength);
          this._entries = Math.max(0, this._entries - 1);
          if (n.pinned) this._pinnedEntries = Math.max(0, this._pinnedEntries - 1);
          n.snapshot = null;
        }
      }
      this._adapterRoots.delete(nsKey);
    }
    if (evictedEntries > 0) {
      this._evictHeap = null;
      this._evictions += evictedEntries;
      const st = this._adapterStats.get(normAdapter);
      if (st) {
        st.entries = Math.max(0, st.entries - evictedEntries);
        st.bytesUsed = Math.max(0, st.bytesUsed - freedBytes);
      }
    }
    return { evictedEntries, freedBytes };
  }

  _indexSnapshot(node) {
    const heap = this._evictHeap;
    if (heap) {
      if (node.pinned) removeVictim(heap, node);
      else if (node.evictIndex < 0) placeVictim(heap, heap.length, node);
      else placeVictim(heap, node.evictIndex, node, true);
    } else {
      // Stale indices on surviving snapshots are overwritten on rebuild.
      // Pinned entries and snapshot-free nodes must always stay unindexed.
      node.evictIndex = -1;
    }
  }

  /**
   * Clears all cached entries and resets occupancy (preserving lifetime counters).
   */
  clear() {
    this._root.children.clear();
    this._adapterRoots.clear();
    this._adapterStats.clear();
    this._evictHeap = null;
    this._touches = 0;
    this._entries = 0;
    this._bytesUsed = 0;
    this._pinnedEntries = 0;
  }

  getStats() {
    const total = this._hits + this._misses;
    const adapters = {};
    for (const [id, st] of this._adapterStats.entries()) {
      adapters[id] = { ...st };
    }
    return {
      hits: this._hits,
      misses: this._misses,
      adapterHits: this._adapterHits,
      adapterMisses: this._adapterMisses,
      savedPromptTokens: this._savedPromptTokens,
      evictions: this._evictions,
      entries: this._entries,
      bytesUsed: this._bytesUsed,
      maxEntries: this.maxEntries,
      maxBytes: this.maxBytes,
      pinnedEntries: this._pinnedEntries,
      adapterNamespaces: this._adapterRoots.size,
      adapters,
      hitRate: total > 0 ? Number((this._hits / total).toFixed(4)) : 0,
    };
  }
}

export default RadixKvRouter;
