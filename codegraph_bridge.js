// web/codegraph_bridge.js -- Zero-dep rul-codegraph bridge for alien-candle.
//
// Provides:
//   1. Deterministic 1-2 hop context packing with character budgets (>=90% context savings)
//   2. Dynamic symbol-trie injection payload builder with (repo_commit, file_digest) freshness guard
//   3. Client-side freshness check matching lib/ac_code_grammars.aln (fail-open with explicit warning)
//   4. Lightweight Alien self-recursion / QuadraticAccumulator Perf gate helper

/**
 * Checks whether an index snapshot matches the live working tree metadata.
 * Mirrors `freshness-fail-open-safe` theorem in lib/ac_formal_proofs.aln:
 * stale index fails open with an explicit warning rather than trapping the user.
 */
export function checkIndexFreshness(indexMeta = {}, liveMeta = {}) {
  const idxCommit = String(indexMeta.repoCommit || indexMeta.repo_commit || '').trim();
  const idxDigest = String(indexMeta.fileDigest || indexMeta.file_digest || '').trim();
  const liveCommit = String(liveMeta.repoCommit || liveMeta.repo_commit || '').trim();
  const liveDigest = String(liveMeta.fileDigest || liveMeta.file_digest || '').trim();

  if (!idxCommit || !liveCommit) {
    return {
      fresh: true,
      staleWarning: false,
      reason: 'unchecked',
      warning: '',
    };
  }
  const commitMatch = idxCommit === liveCommit;
  const digestMatch = !idxDigest || !liveDigest || idxDigest === liveDigest;
  if (commitMatch && digestMatch) {
    return {
      fresh: true,
      staleWarning: false,
      reason: 'match',
      warning: '',
    };
  }
  const parts = [];
  if (!commitMatch) parts.push(`commit ${idxCommit.slice(0, 8)} != ${liveCommit.slice(0, 8)}`);
  if (!digestMatch) parts.push(`digest ${idxDigest.slice(0, 8)} != ${liveDigest.slice(0, 8)}`);
  return {
    fresh: false,
    staleWarning: true,
    reason: 'mismatch',
    warning: `Stale codegraph index (${parts.join(', ')}); failing open without strict symbol lock.`,
  };
}

function indexGraph(nodes, target) {
  const q = String(target || '').toLowerCase();
  const suffix = `/${q}`;
  const seeds = new Set();
  const fallback = [];
  let totalSourceChars = 0;
  let dense = true;
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    const id = String(n.id ?? n.name ?? '');
    if (dense && id !== String(i)) dense = false;
    if (id) totalSourceChars += (n.body?.length || 0) + (n.signature?.length || 0) + (n.name?.length || 0);
    const name = String(n.name ?? '').toLowerCase();
    if (id.toLowerCase() === q || name === q || name.endsWith(suffix)) seeds.add(id);
    else if (!seeds.size && fallback.length < 2 && name.includes(q)) fallback.push(String(n.id ?? n.name));
  }
  const roots = seeds.size ? seeds : new Set(fallback);
  // The scanner emits contiguous zero-based IDs. Validate before using the node array directly.
  if (dense) {
    const lookup = id => (id >>> 0) < nodes.length && String(id >>> 0) === id ? nodes[id] : undefined;
    return { roots, totalSourceChars, lookup, dense };
  }
  const byId = new Map();
  if (roots.size) {
    for (const node of nodes) {
      const id = String(node.id ?? node.name ?? '');
      if (id) byId.set(id, node);
    }
  }
  return { roots, totalSourceChars, lookup: id => byId.get(id) };
}

function compareIds(a, b) {
  return a.localeCompare(b) || (a < b ? -1 : a > b ? 1 : 0);
}

function siftId(ids, pos) {
  const id = ids[pos];
  for (let child = pos * 2 + 1; child < ids.length; child = pos * 2 + 1) {
    if (child + 1 < ids.length && compareIds(ids[child + 1], ids[child]) < 0) child++;
    if (compareIds(id, ids[child]) <= 0) break;
    ids[pos] = ids[child];
    pos = child;
  }
  ids[pos] = id;
}

// For a narrow budget, extract only the ordered prefix needed from a min-heap.
// Keep the frontier intact: even a skipped node can lead to a fitting second hop.
function* orderedIds(frontier, remaining, limits) {
  const ids = [...frontier];
  if (ids.length < 256 || remaining >= 16 * ids.length) {
    yield* ids.sort(compareIds);
    return;
  }
  heapifyIds(ids);
  let pruneAt = remaining;
  while (ids.length) {
    yield ids[0];
    const last = ids.pop();
    if (!ids.length) return;
    ids[0] = last;
    if (limits.overflow && limits.overflow <= pruneAt) {
      // Rebuild only after the available space halves, never once per rejection.
      pruneAt = limits.overflow / 2;
      pruneIds(ids, limits);
      heapifyIds(ids);
    } else {
      siftId(ids, 0);
    }
  }
}

function heapifyIds(ids) {
  for (let i = Math.floor(ids.length / 2) - 1; i >= 0; i--) siftId(ids, i);
}

function pruneIds(ids, { lookup, hop, prefix, overflow }) {
  let count = 0;
  for (const id of ids) {
    const n = lookup(id);
    if (!n) continue;
    const size = prefix.length + 2 + String(n.file || 'unknown').length
      + (n.line ? 1 + String(n.line).length : 0)
      + String(n.signature || n.name || n.id || '').length
      + (hop === 0 && n.body ? 1 + String(n.body).length : 0);
    if (size <= overflow) ids[count++] = id;
  }
  ids.length = count;
}

function neighbors(edges, frontier, roots, lookup) {
  const next = new Set();
  // At depth <= 2, the only visited sets are the roots and current frontier.
  for (const ed of edges) {
    const a = String(ed.from ?? '');
    const b = String(ed.to ?? '');
    if (!a || !b) continue;
    if (frontier.has(a)) {
      if (!roots.has(b) && !frontier.has(b) && lookup(b)) next.add(b);
    } else if (frontier.has(b) && !roots.has(a) && lookup(a)) next.add(a);
  }
  return next;
}

/**
 * Packs a deterministic 1-2 hop subgraph around `targetSymbol` within `budgetChars`.
 * Accepts a portable graph shape `{ nodes: [{ id, name, kind, file, signature, body, line }], edges: [{ from, to, kind }] }`.
 * Returns packed prompt text + compression stats in JavaScript string lengths.
 */
export function packSubgraphContext(graph, targetSymbol, opts = {}) {
  const maxHops = Math.max(1, Math.min(2, Number(opts.maxHops ?? 2) | 0));
  const budgetChars = Math.max(256, Number(opts.budgetChars ?? 4096) | 0);
  const nodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
  const edges = Array.isArray(graph?.edges) ? graph.edges : [];
  const index = indexGraph(nodes, targetSymbol);
  let totalSourceChars = index.totalSourceChars;
  if (opts.repoTotalChars && Number(opts.repoTotalChars) > totalSourceChars) {
    totalSourceChars = Number(opts.repoTotalChars);
  }
  let frontier = index.roots;
  const sections = [];
  const symbols = [];
  let usedChars = 0;

  for (let hop = 0; hop <= maxHops && frontier.size; hop++) {
    const prefix = `; [hop=${hop}] `;
    const limits = { lookup: index.lookup, hop, prefix, overflow: 0 };
    for (const id of orderedIds(frontier, budgetChars - usedChars, limits)) {
      const node = index.lookup(id);
      if (!node) continue;
      const name = String(node.name || node.id || '');
      const file = String(node.file || 'unknown');
      const line = node.line ? `:${node.line}` : '';
      const sig = String(node.signature || name);
      const body = hop === 0 && node.body ? `
${node.body}` : '';
      const chunk = `${prefix}${file}${line}
${sig}${body}
`;
      const separator = sections.length ? 1 : 0;
      const remaining = budgetChars - usedChars - separator;
      if (chunk.length > remaining && sections.length) {
        if (remaining < prefix.length + 2) break;
        limits.overflow = remaining;
        continue;
      }
      const part = chunk.slice(0, remaining);
      sections.push(part);
      usedChars += separator + part.length;
      if (name) symbols.push(name);
      if (usedChars >= budgetChars) break;
    }
    if (hop === maxHops || budgetChars - usedChars < prefix.length + 3) break;
    if (index.dense && hop === 1 && frontier.size + index.roots.size === nodes.length) break;
    frontier = neighbors(edges, frontier, index.roots, index.lookup);
  }

  const packedText = sections.join('\n');
  const savedChars = Math.max(0, totalSourceChars - packedText.length);
  const savingsPct = totalSourceChars > 0
    ? Number(((savedChars / totalSourceChars) * 100).toFixed(2))
    : 0;

  return {
    targetSymbol,
    maxHops,
    packedText,
    packedChars: packedText.length,
    totalSourceChars,
    savedChars,
    savingsPct,
    nodeCount: sections.length,
    symbols: [...new Set(symbols)],
  };
}

/**
 * Builds the JSON payload accepted by `ac_fsm_inject_symbols_json`.
 */
export function buildSymbolInjectionPayload({
  symbols = [],
  indexMeta = {},
  liveMeta = {},
} = {}) {
  const unique = [...new Set(symbols.map((s) => String(s || '').trim()).filter(Boolean))].sort();
  return {
    symbols: unique,
    repo_commit: String(indexMeta.repoCommit || indexMeta.repo_commit || ''),
    live_commit: String(liveMeta.repoCommit || liveMeta.repo_commit || ''),
    index_digest: String(indexMeta.fileDigest || indexMeta.index_digest || indexMeta.file_digest || ''),
    buffer_digest: String(liveMeta.fileDigest || liveMeta.buffer_digest || liveMeta.file_digest || ''),
    file_digest: String(indexMeta.fileDigest || indexMeta.index_digest || indexMeta.file_digest || ''),
    live_digest: String(liveMeta.fileDigest || liveMeta.buffer_digest || liveMeta.file_digest || ''),
  };
}

/**
 * Heuristic check mirroring rul-sqlite PR #456 `QuadraticAccumulator` perf rule
 * for Alien source snippets inside browser/Node pre-checks.
 */
export function detectAlienQuadraticAccumulator(alienSource) {
  const src = String(alienSource || '');
  const findings = [];
  const fnRe = /\(\s*def-?\s+([a-zA-Z0-9_!?+*/<>=.-]+)/g;
  const matches = [...src.matchAll(fnRe)];
  for (let i = 0; i < matches.length; i++) {
    const start = matches[i].index;
    const end = i + 1 < matches.length ? matches[i + 1].index : src.length;
    const name = matches[i][1];
    const body = src.slice(start, end);
    const hasSelfCall = new RegExp(`\\(\\s*${name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`).test(body.slice(matches[i][0].length));
    const hasCopyAlloc = /\b(vec-append|list-append|concat|copy-vec|str-concat)\b/.test(body);
    if (hasSelfCall && hasCopyAlloc) {
      findings.push({
        rule: 'quadratic-accumulator',
        category: 'perf',
        function: name,
        message: `Recursive function '${name}' appears to allocate/copy inside recursion; prefer transient !vec/!strbuf accumulator.`,
      });
    }
  }
  return findings;
}
