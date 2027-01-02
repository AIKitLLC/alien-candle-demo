// web/gguf_tokenizer.js -- Zero-dep universal GGUF tokenizer for Browser, Worker, and Node v24.
//
// Supports:
//   - GPT-2 Byte-Level BPE (tokenizer.ggml.model === "gpt2": SmolLM2, Qwen2.5, Llama-3.2)
//     with true BPE merge ranks, exact 256-entry byte<->unicode mapping, atomic special tokens,
//     and streaming UTF-8 byte decoding (clean Vietnamese diacritics & emojis).
//   - SentencePiece / Llama (tokenizer.ggml.model === "llama": TinyLlama, stories260K/15M, mini_llama_q8)
//     with ▁ space normalization, <0x0A> newline, <0xXX> byte fallback, and clean streaming decode.
//   - Automatic chat template detection ('chatml' | 'llama3' | 'raw') & stop token resolution.
//   - Incremental multi-turn formatting (formatChatTurn) for zero-reset KV cache reuse.

const enc = new TextEncoder();
const dec = new TextDecoder();

// ---- Exact GPT-2 Byte <-> Unicode Bijection (256 entries) ----
const BYTE_TO_UNI = new Array(256);
const UNI_TO_BYTE = new Int16Array(324).fill(-1);
(() => {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n++);
    }
  }
  for (let i = 0; i < 256; i++) {
    const ch = String.fromCharCode(cs[i]);
    BYTE_TO_UNI[bs[i]] = ch;
    UNI_TO_BYTE[cs[i]] = bs[i];
  }
})();

// Worker FSM ABI: u32 count, then u16 byte length and raw bytes per ID.
// Unlike SDK text vocabularies, GGUF entries truncate at the byte boundary.
const MAX_PIECE_BYTES = 65535;
const MAX_VOCAB_BYTES = 8 * 1024 * 1024;

function mappedPiece(s) {
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c >= UNI_TO_BYTE.length || UNI_TO_BYTE[c] < 0) return false;
  }
  return true;
}

function normalizeSentencePiece(s) {
  if (s === '<s>' || s === '</s>') return '';
  if (s.length === 6 && s.startsWith('<0x') && s.endsWith('>')) {
    const b = parseInt(s.slice(3, 5), 16);
    if (Number.isFinite(b)) return b;
  }
  if (s.includes('\u2581')) s = s.replaceAll('\u2581', ' ');
  return s.includes('<0x0A>') ? s.replaceAll('<0x0A>', '\n') : s;
}

// Size and normalize before allocating the final destination. Negative lengths
// mean ByteLevel decoding, positive lengths mean UTF-8, raw bytes or one byte.
function planGgufVocab(tokens, tok) {
  const count = tokens.length;
  if (count > 300000) throw new RangeError('FSM vocabulary exceeds 300000 entries');
  const pieces = new Array(count);
  const lengths = new Int32Array(count);
  let total = 4 + 2 * count;
  let scratch;
  for (let i = 0; i < count; i++) {
    let piece = tokens[i];
    let n;
    if (piece instanceof Uint8Array) {
      n = Math.min(piece.length, MAX_PIECE_BYTES);
    } else {
      if (!tok) piece = String(piece ?? '');
      else if (typeof piece !== 'string') continue;
      else if (tok.mode !== 'gpt2') piece = normalizeSentencePiece(piece);
      else if (!tok.specialSet?.has(piece) && mappedPiece(piece)) {
        n = -Math.min(piece.length, MAX_PIECE_BYTES);
      }
      if (n === undefined) {
        if (typeof piece === 'number') n = 1;
        else if (piece.length <= 64 && !/[^\x00-\x7f]/.test(piece)) n = piece.length;
        else {
          // encodeInto stops before a split code point. Keep up to three
          // extra bytes so the legacy truncated prefix can include it.
          const need = Math.min(3 * piece.length, MAX_PIECE_BYTES + 3);
          if (!scratch || scratch.length < need) {
            scratch = new Uint8Array(need <= 768 ? 768 : MAX_PIECE_BYTES + 3);
          }
          const { written } = enc.encodeInto(piece, scratch);
          n = Math.min(written, MAX_PIECE_BYTES);
          if (written > MAX_PIECE_BYTES) piece = scratch.slice(0, n);
        }
      }
    }
    total += Math.abs(n);
    if (total > MAX_VOCAB_BYTES) throw new RangeError('FSM vocabulary exceeds 8 MiB');
    pieces[i] = piece;
    lengths[i] = n;
  }

  return { pieces, lengths, total };
}

export function packGgufVocab(tokens, tok, allocate = n => new Uint8Array(n)) {
  const { pieces, lengths, total } = planGgufVocab(tokens, tok);
  const count = lengths.length;
  const out = allocate(total);
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  dv.setUint32(0, count, true);
  let pos = 4;
  for (let i = 0; i < count; i++) {
    const n = Math.abs(lengths[i]);
    dv.setUint16(pos, n, true);
    pos += 2;
    if (!n) continue;
    const piece = pieces[i];
    if (lengths[i] < 0) {
      for (let j = 0; j < n; j++) out[pos + j] = UNI_TO_BYTE[piece.charCodeAt(j)];
    } else if (typeof piece === 'number') {
      out[pos] = piece;
    } else if (typeof piece !== 'string') {
      out.set(piece.length === n ? piece : piece.subarray(0, n), pos);
    } else if (n === piece.length && n <= 64) {
      for (let j = 0; j < n; j++) out[pos + j] = piece.charCodeAt(j);
    } else {
      enc.encodeInto(piece, out.subarray(pos, pos + n));
    }
    pos += n;
  }
  return out;
}

const KNOWN_SPECIAL_TOKENS = [
  '<|begin_of_text|>',
  '<|end_of_text|>',
  '<|start_header_id|>',
  '<|end_header_id|>',
  '<|eot_id|>',
  '<|eom_id|>',
  '<|im_start|>',
  '<|im_end|>',
  '<|endoftext|>',
  '<|fim_prefix|>',
  '<|fim_suffix|>',
  '<|fim_middle|>',
  '<|fim_pad|>',
  '<|file_sep|>',
  '<fim_prefix>',
  '<fim_suffix>',
  '<fim_middle>',
  '[PREFIX]',
  '[SUFFIX]',
  '<s>',
  '</s>',
];

function gpt2Chunk(chunk, scratch) {
  // Printable ASCII maps to itself except the optional leading space.
  const start = chunk.charCodeAt(0) === 32 ? 1 : 0;
  for (let i = start; i < chunk.length; i++) {
    const c = chunk.charCodeAt(i);
    if (c < 33 || c > 126) {
      const bytes = scratch && chunk.length <= 64 ? scratch : enc.encode(chunk);
      const n = bytes === scratch ? enc.encodeInto(chunk, bytes).written : bytes.length;
      let out = '';
      for (let j = 0; j < n; j++) out += BYTE_TO_UNI[bytes[j]];
      return out;
    }
  }
  return start ? '\u0120' + chunk.slice(1) : chunk;
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// Fast minimal GGUF v2/v3 metadata reader used when buildGgufTokenizer receives raw bytes.
function parseRawGgufVocabMeta(input) {
  const u8 = input instanceof Uint8Array
    ? input
    : (input instanceof ArrayBuffer ? new Uint8Array(input) : new Uint8Array(input.buffer, input.byteOffset, input.byteLength));
  if (u8.byteLength < 24) return null;
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (u8[0] !== 0x47 || u8[1] !== 0x47 || u8[2] !== 0x55 || u8[3] !== 0x46) return null;
  const ver = dv.getUint32(4, true);
  if (ver < 2 || ver > 3) return null;
  const nkv = Number(dv.getBigUint64(16, true));
  let off = 24;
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
      const et = dv.getUint32(off, true);
      const n = Number(dv.getBigUint64(off + 4, true));
      off += 12;
      const fixed = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
      if (fixed[et]) off += n * fixed[et];
      else for (let i = 0; i < n; i++) skipVal(et);
    } else {
      throw new Error('bad gguf value type');
    }
  };
  let arch = 'llama';
  let tokens = null;
  let merges = null;
  let tokenTypes = null;
  let bosId = -1;
  let eosId = -1;
  let addBos = null;
  let modelType = null;
  let chatTemplate = null;

  for (let i = 0; i < nkv; i++) {
    if (off + 8 > u8.byteLength) break;
    const key = readStr();
    const vt = dv.getUint32(off, true);
    off += 4;
    if (key === 'general.architecture' && vt === 8) {
      arch = readStr();
    } else if (key === 'tokenizer.ggml.model' && vt === 8) {
      modelType = readStr();
    } else if (key === 'tokenizer.chat_template' && vt === 8) {
      chatTemplate = readStr();
    } else if (key === 'tokenizer.ggml.bos_token_id' && (vt === 4 || vt === 5)) {
      bosId = dv.getUint32(off, true); off += 4;
    } else if (key === 'tokenizer.ggml.eos_token_id' && (vt === 4 || vt === 5)) {
      eosId = dv.getUint32(off, true); off += 4;
    } else if (key === 'tokenizer.ggml.add_bos_token' && vt === 7) {
      addBos = u8[off++] !== 0;
    } else if (key === 'tokenizer.ggml.tokens' && vt === 9) {
      const et = dv.getUint32(off, true);
      const n = Number(dv.getBigUint64(off + 4, true));
      off += 12;
      if (et !== 8 || n > 300000) return null;
      tokens = new Array(n);
      for (let j = 0; j < n; j++) tokens[j] = readStr();
    } else if (key === 'tokenizer.ggml.merges' && vt === 9) {
      const et = dv.getUint32(off, true);
      const n = Number(dv.getBigUint64(off + 4, true));
      off += 12;
      if (et === 8 && n <= 500000) {
        merges = new Array(n);
        for (let j = 0; j < n; j++) merges[j] = readStr();
      } else {
        for (let j = 0; j < n; j++) skipVal(et);
      }
    } else if (key === 'tokenizer.ggml.token_type' && vt === 9) {
      const et = dv.getUint32(off, true);
      const n = Number(dv.getBigUint64(off + 4, true));
      off += 12;
      if ((et === 4 || et === 5) && n <= 300000) {
        tokenTypes = new Int32Array(n);
        for (let j = 0; j < n; j++) {
          tokenTypes[j] = dv.getInt32(off, true);
          off += 4;
        }
      } else {
        const fixed = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
        if (fixed[et]) off += n * fixed[et];
        else for (let j = 0; j < n; j++) skipVal(et);
      }
    } else {
      skipVal(vt);
    }
  }
  if (!tokens || tokens.length === 0) return null;
  return { arch, vocab: { tokens, merges, tokenTypes, bosId, eosId, addBos, modelType: modelType || arch, chatTemplate } };
}

function extractVocabSpec(headerOrU8) {
  if (!headerOrU8) return null;
  if (headerOrU8.vocab && Array.isArray(headerOrU8.vocab.tokens)) {
    const v = headerOrU8.vocab;
    const meta = headerOrU8.meta || {};
    return {
      arch: headerOrU8.arch || meta['general.architecture'] || 'llama',
      vocab: {
        tokens: v.tokens,
        merges: Array.isArray(v.merges) ? v.merges : (Array.isArray(meta['tokenizer.ggml.merges']) ? meta['tokenizer.ggml.merges'] : null),
        tokenTypes: v.tokenTypes || (Array.isArray(meta['tokenizer.ggml.token_type']) ? Int32Array.from(meta['tokenizer.ggml.token_type']) : null),
        bosId: typeof v.bosId === 'number' ? v.bosId : -1,
        eosId: typeof v.eosId === 'number' ? v.eosId : -1,
        addBos: typeof v.addBos === 'boolean' ? v.addBos : (typeof meta['tokenizer.ggml.add_bos_token'] === 'boolean' ? meta['tokenizer.ggml.add_bos_token'] : null),
        modelType: v.modelType || meta['tokenizer.ggml.model'] || headerOrU8.arch || 'llama',
        chatTemplate: v.chatTemplate || meta['tokenizer.chat_template'] || null,
      },
    };
  }
  if (headerOrU8 instanceof Uint8Array || headerOrU8 instanceof ArrayBuffer || ArrayBuffer.isView(headerOrU8)) {
    try {
      return parseRawGgufVocabMeta(headerOrU8);
    } catch {
      return null;
    }
  }
  return null;
}

// GPT-2 / Llama-3 style pre-tokenizer splitter (handles Unicode letters, numbers, contractions, whitespace).
const GPT2_PRETOK_RE = /'(?:[sStTdDmM]|re|ve|ll|RE|VE|LL)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

// Maintain the minimum pair rank over live positions. A merge changes
// only the two incident pairs and the pair immediately before them.
function indexedBpe(word, ranks) {
  const n = word.length;
  const none = 0xffffffff;
  let base = 1;
  while (base < n) base *= 2;
  const tree = new Uint32Array(2 * base);
  // Both sentinels (-1 and n) must fit the link type.
  const Links = n <= 32767 ? Int16Array : Int32Array;
  const next = new Links(n);
  const prev = new Links(n);
  function rankAt(i) {
    const j = next[i];
    return j < n ? ranks.get(word[i] + ' ' + word[j]) ?? none : none;
  }
  function update(i, rank) {
    let p = base + i;
    tree[p] = rank;
    while (p > 1) {
      p >>>= 1;
      const value = Math.min(tree[2 * p], tree[2 * p + 1]);
      if (tree[p] === value) break;
      tree[p] = value;
    }
  }
  for (let i = 0; i < n; i++) {
    next[i] = i + 1;
    prev[i] = i - 1;
    tree[base + i] = rankAt(i);
  }
  tree.fill(none, base + n);
  for (let i = base - 1; i; i--) tree[i] = Math.min(tree[2 * i], tree[2 * i + 1]);

  const changed = [];
  while (tree[1] !== none) {
    const rank = tree[1];
    // Finish all non-overlapping occurrences left to right before
    // admitting newly formed pairs, even for non-monotone merge tables.
    changed.length = 0;
    while (tree[1] === rank) {
      let p = 1;
      while (p < base) p = tree[2 * p] === rank ? 2 * p : 2 * p + 1;
      const i = p - base;
      const j = next[i];
      const k = next[j];
      update(i, none);
      update(j, none);
      if (prev[i] >= 0) update(prev[i], none);
      word[i] += word[j];
      word[j] = '';
      next[i] = k;
      if (k < n) prev[k] = i;
      changed.push(i);
    }
    for (const i of changed) {
      update(i, rankAt(i));
      if (prev[i] >= 0) update(prev[i], rankAt(prev[i]));
    }
  }
  let size = 0;
  for (let i = 0; i < n; i = next[i]) word[size++] = word[i];
  word.length = size;
  return word;
}

function bpeMergePieces(word, mergeRanks) {
  // The caller owns a fresh symbol array. Compact dense rounds in place.
  if (!mergeRanks.size) return word;
  while (word.length > 1) {
    let bestRank = Infinity;
    let first, second, count = 0;
    for (let i = 0; i < word.length - 1; i++) {
      const rank = mergeRanks.get(word[i] + ' ' + word[i + 1]);
      if (rank === undefined) continue;
      if (rank < bestRank) {
        bestRank = rank;
        first = word[i];
        second = word[i + 1];
        count = 1;
      } else if (rank === bestRank) {
        count++;
      }
    }
    if (!count) break;
    if (word.length >= 32 && count * 16 < word.length) return indexedBpe(word, mergeRanks);
    let size = 0;
    const joined = first + second;
    for (let i = 0; i < word.length; i++) {
      if (word[i] === first && word[i + 1] === second) {
        word[size++] = joined;
        i++;
      } else {
        word[size++] = word[i];
      }
    }
    word.length = size;
  }
  return word;
}

// Store possible token lengths (2..48) per hashed UTF-16 prefix.
// Collisions only add candidates. The vocabulary verifies each match.
function prefixSlot(text, i, mask) {
  return ((text.charCodeAt(i) * 257 ^ text.charCodeAt(i + 1)) & mask) * 2;
}

function lengthIndex(tokens) {
  const slots = tokens.length <= 4096 ? 1024 : 16384;
  const bits = new Uint32Array(slots * 2);
  for (const token of tokens) {
    if (token.length < 2 || token.length > 48) continue;
    const offset = token.length - 2;
    bits[prefixSlot(token, 0, slots - 1) + (offset >>> 5)] |= 1 << (offset & 31);
  }
  return bits;
}

function appendLongest(str, i, cap, tokenToId, index, ids) {
  if (!index) {
    for (let len = cap; len > 1; len--) {
      const id = tokenToId.get(str.slice(i, i + len));
      if (id !== undefined) { ids.push(id); return len; }
    }
  } else if (cap > 1) {
    const slot = prefixSlot(str, i, (index.length >>> 1) - 1);
    for (let block = (cap - 2) >>> 5; block >= 0; block--) {
      let mask = index[slot + block];
      while (mask) {
        const bit = 31 - Math.clz32(mask);
        const len = 2 + block * 32 + bit;
        if (len <= cap) {
          const id = tokenToId.get(str.slice(i, i + len));
          if (id !== undefined) { ids.push(id); return len; }
        }
        mask ^= 1 << bit;
      }
    }
  }
  const id = tokenToId.get(str[i]);
  if (id === undefined) return 0;
  ids.push(id);
  return 1;
}

/**
 * Detects the best chat template ('llama3' | 'chatml' | 'raw') from a GGUF header or built tokenizer.
 */
export function detectChatTemplate(headerOrTok) {
  if (!headerOrTok) return 'raw';
  const tplStr = String(headerOrTok.chatTemplate || headerOrTok.vocab?.chatTemplate || headerOrTok.meta?.['tokenizer.chat_template'] || '');
  const tokenToId = headerOrTok.tokenToId || null;
  const tokens = headerOrTok.tokens || headerOrTok.vocab?.tokens || null;
  const hasTok = (s) => {
    if (tokenToId) return tokenToId.has(s);
    if (Array.isArray(tokens)) return tokens.includes(s);
    return false;
  };

  if (tplStr.includes('<|start_header_id|>') || tplStr.includes('<|eot_id|>') || hasTok('<|start_header_id|>')) {
    return 'llama3';
  }
  if (tplStr.includes('<|im_start|>') || tplStr.includes('<|im_end|>') || hasTok('<|im_start|>')) {
    return 'chatml';
  }
  if (headerOrTok.arch === 'qwen2') return 'chatml';
  return 'raw';
}

export const FIM_TEMPLATES = Object.freeze(['fim', 'qwen-fim', 'codestral-fim', 'starcoder-fim']);

/**
 * Formats a Fill-in-the-Middle (FIM) prompt across Qwen/Codestral/StarCoder token schemes.
 */
export function formatFim(prefix, suffix = '', template = 'qwen-fim') {
  const p = String(prefix ?? '');
  const s = String(suffix ?? '');
  const tpl = String(template || 'qwen-fim').toLowerCase();
  if (tpl === 'fim' || tpl === 'qwen-fim') {
    return `<|fim_prefix|>${p}<|fim_suffix|>${s}<|fim_middle|>`;
  }
  if (tpl === 'codestral-fim') {
    return `[SUFFIX]${s}[PREFIX]${p}`;
  }
  if (tpl === 'starcoder-fim') {
    return `<fim_prefix>${p}<fim_suffix>${s}<fim_middle>`;
  }
  throw new Error(`Unsupported FIM template: "${template}" (expected one of ${FIM_TEMPLATES.join(', ')})`);
}

/**
 * Checks whether (prefix + middle) has balanced (), [], and {} delimiters, ignoring
 * double-quoted strings (with backslash escapes) and `;` line comments.
 * Returns { balanced, depth, openCount, hasContent }.
 */
export function isBalancedSexp(prefix, middle) {
  const scanner = createSexpScanner(prefix);
  scanner.push(String(middle ?? ''));
  return scanner.result();
}

// Retain lexical state across generated chunks. The prefix contributes
// delimiters and quoting state, but only the middle counts as content.
export function createSexpScanner(prefix) {
  let parens = 0, brackets = 0, braces = 0;
  let inString = false, escaped = false, comment = false;
  let sawDelim = false, underflow = false, hasContent = false;

  function scan(text) {
    for (let i = 0; i < text.length && !underflow; i++) {
      const ch = text[i];
      if (comment) {
        if (ch === '\n') comment = false;
      } else if (inString) {
        if (escaped) escaped = false;
        else if (ch === '\\') escaped = true;
        else if (ch === '"') inString = false;
      } else {
        switch (ch) {
          case ';': comment = true; continue;
          case '"': inString = true; continue;
          case '(': parens++; break;
          case '[': brackets++; break;
          case '{': braces++; break;
          case ')': underflow = --parens < 0; break;
          case ']': underflow = --brackets < 0; break;
          case '}': underflow = --braces < 0; break;
          default: continue;
        }
        sawDelim = true;
      }
    }
  }

  function balanced() {
    return hasContent && sawDelim && !inString && !parens && !brackets && !braces;
  }
  scan(String(prefix ?? ''));
  return {
    push(text) {
      hasContent ||= text.trim().length > 0;
      scan(text);
      return balanced();
    },
    result() {
      const depth = parens + brackets + braces;
      const state = { balanced: balanced(), depth, openCount: depth, hasContent };
      return underflow ? { ...state, underflow } : { ...state, inString };
    },
  };
}

/**
 * Resolves exact stop token IDs for a given tokenizer and chat/FIM template.
 */
export function getStopTokenIds(tok, template = 'raw') {
  const out = new Set();
  if (!tok) return [];
  if (Number.isInteger(tok.eosId) && tok.eosId >= 0) out.add(tok.eosId);
  const tpl = String(template || 'raw').toLowerCase();
  const candidates = tpl === 'llama3'
    ? ['<|eot_id|>', '<|end_of_text|>', '<|eom_id|>']
    : (tpl === 'chatml'
      ? ['<|im_end|>', '<|endoftext|>', '</s>']
      : (FIM_TEMPLATES.includes(tpl)
        ? ['<|endoftext|>', '<|file_sep|>', '<|fim_pad|>', '</s>', '<|end_of_text|>']
        : ['</s>', '<|endoftext|>', '<|end_of_text|>']));
  for (const s of candidates) {
    const id = tok.tokenToId?.get(s);
    if (id !== undefined) out.add(id);
  }
  return Array.from(out);
}

/**
 * Formats a complete chat message list for 'raw', 'chatml', or 'llama3'.
 */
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

/**
 * Formats a single turn suffix for incremental multi-turn KV cache reuse.
 * - First turn includes optional system prompt + opening header.
 * - Subsequent turns close the prior assistant turn (if needed) and open the next user -> assistant turn.
 */
export function formatChatTurn(role, content, template = 'chatml', isFirstTurn = false, systemPrompt = '') {
  const tpl = String(template || 'raw').toLowerCase();
  const r = String(role || 'user');
  const c = String(content ?? '');
  const sys = String(systemPrompt ?? '').trim();

  if (tpl === 'raw') {
    return isFirstTurn ? (sys ? `${sys}\n${c}` : c) : `\n${c}`;
  }
  if (tpl === 'chatml') {
    if (isFirstTurn) {
      const sysBlock = sys ? `<|im_start|>system\n${sys}<|im_end|>\n` : '';
      return `${sysBlock}<|im_start|>${r}\n${c}<|im_end|>\n<|im_start|>assistant\n`;
    }
    return `<|im_end|>\n<|im_start|>${r}\n${c}<|im_end|>\n<|im_start|>assistant\n`;
  }
  if (tpl === 'llama3') {
    if (isFirstTurn) {
      const sysBlock = sys ? `<|start_header_id|>system<|end_header_id|>\n\n${sys}<|eot_id|>` : '';
      return `<|begin_of_text|>${sysBlock}<|start_header_id|>${r}<|end_header_id|>\n\n${c}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`;
    }
    return `<|eot_id|><|start_header_id|>${r}<|end_header_id|>\n\n${c}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`;
  }
  throw new Error(`Unsupported chat template: "${template}" (expected 'raw', 'chatml', or 'llama3')`);
}

/**
 * Builds a universal GGUF tokenizer from a parsed header or raw GGUF Uint8Array/ArrayBuffer.
 */
export function buildGgufTokenizer(headerOrU8) {
  const spec = extractVocabSpec(headerOrU8);
  if (!spec) return null;

  const { arch, vocab } = spec;
  const { tokens, merges, tokenTypes, chatTemplate } = vocab;
  const tokenToId = new Map();
  const byteToId = new Map();
  const specialSet = new Set();
  let maxTokenLen = 1;
  let hasSp = false;
  let hasGpt2Space = false;

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (!tokenToId.has(tok)) tokenToId.set(tok, i);
    if (tok.includes('\u2581')) hasSp = true;
    if (tok.includes('\u0120')) hasGpt2Space = true;
    if (tok.length <= 48 && tok.length > maxTokenLen) maxTokenLen = tok.length;
    if (tok.length === 6 && tok.startsWith('<0x') && tok.endsWith('>')) {
      const bv = parseInt(tok.slice(3, 5), 16);
      if (Number.isFinite(bv)) byteToId.set(bv, i);
    }
    if (tokenTypes && (tokenTypes[i] === 3 || tokenTypes[i] === 4) && tok.length >= 2) {
      specialSet.add(tok);
    }
  }
  for (const s of KNOWN_SPECIAL_TOKENS) {
    if (tokenToId.has(s)) specialSet.add(s);
  }

  const rawModelType = String(vocab.modelType || '').toLowerCase();
  const isGpt2 = rawModelType === 'gpt2' || (hasGpt2Space && !hasSp) || (arch === 'qwen2' && !hasSp);
  const mode = isGpt2 ? 'gpt2' : 'llama';

  const mergeRanks = new Map();
  if (Array.isArray(merges)) {
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      if (typeof m === 'string' && !mergeRanks.has(m)) mergeRanks.set(m, i);
    }
  }

  let bosId = typeof vocab.bosId === 'number' && vocab.bosId >= 0 && vocab.bosId < tokens.length ? vocab.bosId : -1;
  if (bosId < 0 && mode === 'llama' && tokenToId.has('<s>')) bosId = tokenToId.get('<s>');
  if (bosId < 0 && tokenToId.has('<|begin_of_text|>')) bosId = tokenToId.get('<|begin_of_text|>');

  const eosId = typeof vocab.eosId === 'number' && vocab.eosId >= 0 && vocab.eosId < tokens.length
    ? vocab.eosId
    : (tokenToId.get('<|eot_id|>') ?? tokenToId.get('<|im_end|>') ?? tokenToId.get('<|endoftext|>') ?? tokenToId.get('</s>') ?? -1);

  const addBos = vocab.addBos !== null
    ? vocab.addBos
    : (mode === 'llama' && bosId >= 0);

  // Build longest-first atomic special-token regex splitter.
  const specialList = Array.from(specialSet).sort((a, b) => b.length - a.length);
  const specialRe = specialList.length > 0
    ? new RegExp(`(${specialList.map(escapeRegExp).join('|')})`, 'g')
    : null;

  const specialIdSet = new Set();
  for (const s of specialList) {
    const id = tokenToId.get(s);
    if (id !== undefined) specialIdSet.add(id);
  }

  // Avoid building an index for direct vocabulary hits and short fallbacks.
  // A single UTF-16 code unit emits at most three bytes, even a lone surrogate.
  const scratch = enc.encodeInto && (isGpt2 || byteToId.size) ? new Uint8Array(192) : null;
  let index = null;
  let remaining = Math.max(64, tokens.length >>> 6);
  function appendGreedy(str, ids, useBytes) {
    if (!index && maxTokenLen >= 4 && str.length > 1) {
      remaining -= str.length;
      if (remaining <= 0) index = lengthIndex(tokens);
    }
    for (let i = 0; i < str.length;) {
      const cap = Math.min(maxTokenLen, str.length - i);
      const length = appendLongest(str, i, cap, tokenToId, index, ids);
      if (length) {
        i += length;
      } else {
        if (useBytes && byteToId.size) {
          const ch = str[i];
          const bytes = scratch || enc.encode(ch);
          const n = scratch ? enc.encodeInto(ch, scratch).written : bytes.length;
          for (let j = 0; j < n; j++) {
            const bid = byteToId.get(bytes[j]);
            if (bid !== undefined) ids.push(bid);
          }
        }
        i++;
      }
    }
  }

  function appendGpt2(seg, ids) {
    GPT2_PRETOK_RE.lastIndex = 0;
    let match;
    while ((match = GPT2_PRETOK_RE.exec(seg)) !== null) {
      const str = gpt2Chunk(match[0], scratch);
      const directId = tokenToId.get(str);
      if (directId !== undefined) {
        ids.push(directId);
      } else if (!mergeRanks.size) {
        appendGreedy(str, ids, false);
      } else {
        for (const piece of bpeMergePieces(Array.from(str), mergeRanks)) {
          const id = tokenToId.get(piece);
          if (id !== undefined) ids.push(id);
          else appendGreedy(piece, ids, false);
        }
      }
    }
  }

  function appendLlama(seg, ids) {
    const norm = hasSp
      ? (seg.startsWith(' ') || seg.startsWith('\u2581') ? seg : ` ${seg}`)
          .replace(/ /g, '\u2581')
          .replace(/\n/g, '<0x0A>')
      : seg;
    appendGreedy(norm, ids, true);
  }

  const appendSegment = isGpt2 ? appendGpt2 : appendLlama;
  const encode = (text, opts = {}) => {
    const str = String(text ?? '');
    const ids = [];
    const wantBos = opts.addBos !== undefined ? Boolean(opts.addBos) : addBos;
    const startsWithSpecial = bosId >= 0 && str.startsWith(tokens[bosId]);
    if (wantBos && bosId >= 0 && !startsWithSpecial) {
      ids.push(bosId);
    }
    if (str.length === 0) return ids.length > 0 ? ids : [bosId >= 0 ? bosId : 1];

    let lastIdx = 0;
    if (specialRe) {
      specialRe.lastIndex = 0;
      let m;
      while ((m = specialRe.exec(str)) !== null) {
        if (m.index > lastIdx) appendSegment(str.slice(lastIdx, m.index), ids);
        const sid = tokenToId.get(m[0]);
        if (sid !== undefined) ids.push(sid);
        lastIdx = m.index + m[0].length;
      }
    }
    if (lastIdx < str.length) appendSegment(str.slice(lastIdx), ids);
    return ids.length > 0 ? ids : [bosId >= 0 ? bosId : 1];
  };

  function makeDecoder(skipSpecial, count) {
    // Streaming must expose each complete character immediately. Bulk
    // decode can amortize TextDecoder calls until a semantic boundary.
    const batch = count >= 64;
    const capacity = batch ? (count >= 1024 ? 8192 : 512) : (isGpt2 ? 128 : 1);
    const utf8 = new TextDecoder();
    const streaming = { stream: true };
    let buf;
    let used = 0;
    let active = false;
    let asciiReady = false;

    function drain(final) {
      if (!used && !active) return '';
      const data = !used ? undefined : used === capacity ? buf : buf.subarray(0, used);
      // After an ASCII byte, UTF-8 has no pending continuation and
      // the initial BOM check has already run. Never bypass it on reset.
      asciiReady = !final && used > 0 && buf[used - 1] < 128;
      const text = utf8.decode(data, final ? undefined : streaming);
      active = !final;
      used = 0;
      return text;
    }

    function gpt2(piece) {
      if (asciiReady && !batch && /^\u0120?[!-~]*$/.test(piece)) {
        return piece.charCodeAt(0) === 0x120 ? ' ' + piece.slice(1) : piece;
      }
      buf ??= new Uint8Array(capacity);
      let out = '';
      for (let i = 0; i < piece.length; i++) {
        const c = piece.charCodeAt(i);
        const b = UNI_TO_BYTE[c];
        if (b >= 0) {
          buf[used++] = b;
          if (used === capacity) out += drain(false);
        } else {
          // Raw Unicode outside the byte alphabet, including lone surrogates.
          const cp = piece.codePointAt(i);
          const bytes = enc.encode(String.fromCodePoint(cp));
          if (cp > 0xffff) i++;
          if (used + bytes.length > capacity) out += drain(false);
          buf.set(bytes, used);
          used += bytes.length;
          if (used === capacity) out += drain(false);
        }
      }
      return batch || !used ? out : out + drain(false);
    }

    function llama(piece) {
      if (piece.length === 6 && piece.startsWith('<0x') && piece.endsWith('>')) {
        const b = parseInt(piece.slice(3, 5), 16);
        if (Number.isFinite(b)) {
          buf ??= new Uint8Array(capacity);
          buf[used++] = b;
          return batch && used < capacity ? '' : drain(false);
        }
      }
      const tail = drain(true);
      if (piece === '<s>' || piece === '</s>') return tail;
      if (piece.charCodeAt(0) === 0x2581 && !piece.includes('\u2581', 1)) {
        piece = ' ' + piece.slice(1);
      } else if (piece.includes('\u2581')) {
        piece = piece.replaceAll('\u2581', ' ');
      }
      if (piece.includes('<0x0A>')) piece = piece.replaceAll('<0x0A>', '\n');
      return tail + piece;
    }

    return {
      push(tokenId) {
        if (tokenId < 0 || tokenId >= tokens.length) return '';
        const special = specialIdSet.has(tokenId);
        if (skipSpecial && special) return '';
        const piece = tokens[tokenId];
        if (!isGpt2) return llama(piece);
        return special ? drain(true) + piece : gpt2(piece);
      },
      flush() { return drain(true); },
    };
  }

  const createStreamDecoder = (opts = {}) => makeDecoder(Boolean(opts.skipSpecial), 0);

  const decode = (ids, opts = {}) => {
    if (!Array.isArray(ids) || ids.length === 0) return '';
    const sd = makeDecoder(Boolean(opts.skipSpecial), ids.length);
    let out = '';
    for (let i = 0; i < ids.length; i++) out += sd.push(ids[i]);
    return out + sd.flush();
  };

  const tok = {
    arch,
    mode,
    source: mode === 'gpt2' ? 'gguf-bpe' : (hasSp ? 'gguf-sp' : 'gguf-vocab'),
    tokens,
    tokenToId,
    byteToId,
    specialSet,
    mergeCount: mergeRanks.size,
    vocabSize: tokens.length,
    bosId,
    eosId,
    addBos,
    hasSp,
    isGpt2,
    chatTemplate,
    encode,
    decode,
    createStreamDecoder,
  };
  tok.recommendedTemplate = detectChatTemplate(tok);
  return tok;
}
