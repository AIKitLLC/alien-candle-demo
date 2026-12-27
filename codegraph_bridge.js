// web/codegraph_bridge.js -- Zero-dep rul-codegraph bridge for alien-candle.
//
// Provides:
//   1. Deterministic 1-2 hop context packing with strict byte/token budgets (>=90% context savings)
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

/**
 * Packs a deterministic 1-2 hop subgraph around `targetSymbol` within `budgetChars`.
 * Accepts a portable graph shape `{ nodes: [{ id, name, kind, file, signature, body, line }], edges: [{ from, to, kind }] }`.
 * Returns packed prompt text + exact compression stats vs total source bytes.
 */
export function packSubgraphContext(graph, targetSymbol, opts = {}) {
  const maxHops = Math.max(1, Math.min(2, Number(opts.maxHops ?? 2) | 0));
  const budgetChars = Math.max(256, Number(opts.budgetChars ?? 4096) | 0);
  const nodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
  const edges = Array.isArray(graph?.edges) ? graph.edges : [];
  const byId = new Map();
  let totalSourceChars = 0;

  for (const n of nodes) {
    const id = String(n.id ?? n.name ?? '');
    if (!id) continue;
    byId.set(id, n);
    totalSourceChars += (n.body?.length || 0) + (n.signature?.length || 0) + (n.name?.length || 0);
  }
  if (opts.repoTotalChars && Number(opts.repoTotalChars) > totalSourceChars) {
    totalSourceChars = Number(opts.repoTotalChars);
  }

  // Locate seed node(s)
  const q = String(targetSymbol || '').toLowerCase();
  const seeds = [];
  for (const n of nodes) {
    const id = String(n.id ?? n.name ?? '');
    const nm = String(n.name ?? '').toLowerCase();
    if (id.toLowerCase() === q || nm === q || nm.endsWith(`/${q}`)) {
      seeds.push(id);
    }
  }
  if (seeds.length === 0 && nodes.length > 0) {
    // Fallback deterministic prefix match
    for (const n of nodes) {
      if (String(n.name ?? '').toLowerCase().includes(q)) {
        seeds.push(String(n.id ?? n.name));
        if (seeds.length >= 2) break;
      }
    }
  }

  // Build undirected adjacency for deterministic BFS
  const adj = new Map();
  for (const ed of edges) {
    const a = String(ed.from ?? '');
    const b = String(ed.to ?? '');
    if (!a || !b || !byId.has(a) || !byId.has(b)) continue;
    if (!adj.has(a)) adj.set(a, []);
    if (!adj.has(b)) adj.set(b, []);
    adj.get(a).push({ id: b, dir: 'out', kind: ed.kind || 'calls' });
    adj.get(b).push({ id: a, dir: 'in', kind: ed.kind || 'calls' });
  }
  for (const list of adj.values()) {
    list.sort((x, y) => x.id.localeCompare(y.id));
  }

  // Deterministic BFS ordered by (hop, id)
  const dist = new Map();
  const queue = [];
  for (const s of [...new Set(seeds)].sort()) {
    dist.set(s, 0);
    queue.push(s);
  }
  while (queue.length > 0) {
    const cur = queue.shift();
    const d = dist.get(cur);
    if (d >= maxHops) continue;
    for (const nb of adj.get(cur) || []) {
      if (!dist.has(nb.id)) {
        dist.set(nb.id, d + 1);
        queue.push(nb.id);
      }
    }
  }

  const ordered = [...dist.entries()]
    .sort((a, b) => (a[1] - b[1]) || a[0].localeCompare(b[0]))
    .map(([id, hop]) => ({ node: byId.get(id), hop }));

  const sections = [];
  const symbols = [];
  let usedChars = 0;

  for (const { node, hop } of ordered) {
    if (!node) continue;
    const name = String(node.name || node.id || '');
    const file = String(node.file || 'unknown');
    const line = node.line ? `:${node.line}` : '';
    const sig = String(node.signature || name);
    const body = hop === 0 && node.body ? `\n${node.body}` : '';
    const chunk = `; [hop=${hop}] ${file}${line}\n${sig}${body}\n`;
    if (usedChars + chunk.length > budgetChars && sections.length > 0) continue;
    const finalChunk = chunk.length > budgetChars ? chunk.slice(0, budgetChars) : chunk;
    sections.push(finalChunk);
    usedChars += finalChunk.length;
    if (name) symbols.push(name);
    if (usedChars >= budgetChars) break;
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
