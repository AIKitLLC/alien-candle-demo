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
const UNI_TO_BYTE = new Map();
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
    UNI_TO_BYTE.set(ch, bs[i]);
  }
})();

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

function bytesToGpt2Str(bytes) {
  let out = '';
  for (let i = 0; i < bytes.length; i++) out += BYTE_TO_UNI[bytes[i]];
  return out;
}

function gpt2StrToBytes(str) {
  const out = [];
  for (const ch of str) {
    const b = UNI_TO_BYTE.get(ch);
    if (b !== undefined) {
      out.push(b);
    } else {
      const u = enc.encode(ch);
      for (let i = 0; i < u.length; i++) out.push(u[i]);
    }
  }
  return new Uint8Array(out);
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

function bpeMergePieces(pieces, mergeRanks) {
  if (pieces.length <= 1 || mergeRanks.size === 0) return pieces;
  let word = pieces.slice();
  while (word.length > 1) {
    let bestRank = Infinity;
    let bestPair = null;
    for (let i = 0; i < word.length - 1; i++) {
      const pair = `${word[i]} ${word[i + 1]}`;
      const r = mergeRanks.get(pair);
      if (r !== undefined && r < bestRank) {
        bestRank = r;
        bestPair = [word[i], word[i + 1]];
      }
    }
    if (!bestPair) break;
    const [first, second] = bestPair;
    const next = [];
    let i = 0;
    while (i < word.length) {
      if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
        next.push(first + second);
        i += 2;
      } else {
        next.push(word[i]);
        i += 1;
      }
    }
    word = next;
  }
  return word;
}

function greedyLongestMatch(str, tokenToId, maxLen) {
  const ids = [];
  let i = 0;
  while (i < str.length) {
    const cap = Math.min(maxLen, str.length - i);
    let hit = -1;
    let hitLen = 0;
    for (let l = cap; l >= 1; l--) {
      const id = tokenToId.get(str.slice(i, i + l));
      if (id !== undefined) {
        hit = id;
        hitLen = l;
        break;
      }
    }
    if (hit >= 0) {
      ids.push(hit);
      i += hitLen;
    } else {
      i += 1;
    }
  }
  return ids;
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
  const full = `${String(prefix ?? '')}${String(middle ?? '')}`;
  const mid = String(middle ?? '');
  let stack = 0;
  let parens = 0;
  let brackets = 0;
  let braces = 0;
  let inStr = false;
  let escaped = false;
  let inComment = false;
  let sawDelim = false;
  for (let i = 0; i < full.length; i++) {
    const ch = full[i];
    if (inComment) {
      if (ch === '\n') inComment = false;
      continue;
    }
    if (inStr) {
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === ';') { inComment = true; continue; }
    if (ch === '"') { inStr = true; continue; }
    if (ch === '(') { parens++; stack++; sawDelim = true; }
    else if (ch === ')') { parens--; stack--; sawDelim = true; if (parens < 0) return { balanced: false, depth: stack, openCount: parens + brackets + braces, hasContent: mid.trim().length > 0, underflow: true }; }
    else if (ch === '[') { brackets++; stack++; sawDelim = true; }
    else if (ch === ']') { brackets--; stack--; sawDelim = true; if (brackets < 0) return { balanced: false, depth: stack, openCount: parens + brackets + braces, hasContent: mid.trim().length > 0, underflow: true }; }
    else if (ch === '{') { braces++; stack++; sawDelim = true; }
    else if (ch === '}') { braces--; stack--; sawDelim = true; if (braces < 0) return { balanced: false, depth: stack, openCount: parens + brackets + braces, hasContent: mid.trim().length > 0, underflow: true }; }
  }
  const hasContent = mid.trim().length > 0;
  return {
    balanced: hasContent && !inStr && stack === 0 && parens === 0 && brackets === 0 && braces === 0 && sawDelim,
    depth: stack,
    openCount: parens + brackets + braces,
    hasContent,
    inString: inStr,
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

  const encodeSegmentGpt2 = (seg) => {
    if (!seg) return [];
    const ids = [];
    const chunks = seg.match(GPT2_PRETOK_RE) || [seg];
    for (const chunk of chunks) {
      const gStr = bytesToGpt2Str(enc.encode(chunk));
      const directId = tokenToId.get(gStr);
      if (directId !== undefined) {
        ids.push(directId);
        continue;
      }
      if (mergeRanks.size > 0) {
        const syms = Array.from(gStr);
        const merged = bpeMergePieces(syms, mergeRanks);
        for (const p of merged) {
          const pid = tokenToId.get(p);
          if (pid !== undefined) {
            ids.push(pid);
          } else {
            const fb = greedyLongestMatch(p, tokenToId, maxTokenLen);
            for (let k = 0; k < fb.length; k++) ids.push(fb[k]);
          }
        }
      } else {
        const fb = greedyLongestMatch(gStr, tokenToId, maxTokenLen);
        for (let k = 0; k < fb.length; k++) ids.push(fb[k]);
      }
    }
    return ids;
  };

  const encodeSegmentLlama = (seg) => {
    if (!seg) return [];
    const ids = [];
    const norm = hasSp
      ? (seg.startsWith(' ') || seg.startsWith('\u2581') ? seg : ` ${seg}`)
          .replace(/ /g, '\u2581')
          .replace(/\n/g, '<0x0A>')
      : seg;
    let i = 0;
    while (i < norm.length) {
      const cap = Math.min(maxTokenLen, norm.length - i);
      let matchedId = -1;
      let matchedLen = 0;
      for (let l = cap; l >= 1; l--) {
        const id = tokenToId.get(norm.slice(i, i + l));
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
        for (let k = 0; k < bs.length; k++) {
          const bid = byteToId.get(bs[k]);
          if (bid !== undefined) ids.push(bid);
        }
        i += 1;
      }
    }
    return ids;
  };

  const encode = (text, opts = {}) => {
    const str = String(text ?? '');
    const ids = [];
    const wantBos = opts.addBos !== undefined ? Boolean(opts.addBos) : addBos;
    const startsWithSpecial = bosId >= 0 && str.startsWith(tokens[bosId]);
    if (wantBos && bosId >= 0 && !startsWithSpecial) {
      ids.push(bosId);
    }
    if (str.length === 0) return ids.length > 0 ? ids : [bosId >= 0 ? bosId : 1];

    if (specialRe) {
      let lastIdx = 0;
      specialRe.lastIndex = 0;
      let m;
      while ((m = specialRe.exec(str)) !== null) {
        if (m.index > lastIdx) {
          const part = str.slice(lastIdx, m.index);
          const sub = mode === 'gpt2' ? encodeSegmentGpt2(part) : encodeSegmentLlama(part);
          for (let k = 0; k < sub.length; k++) ids.push(sub[k]);
        }
        const sid = tokenToId.get(m[0]);
        if (sid !== undefined) ids.push(sid);
        lastIdx = m.index + m[0].length;
      }
      if (lastIdx < str.length) {
        const part = str.slice(lastIdx);
        const sub = mode === 'gpt2' ? encodeSegmentGpt2(part) : encodeSegmentLlama(part);
        for (let k = 0; k < sub.length; k++) ids.push(sub[k]);
      }
    } else {
      const sub = mode === 'gpt2' ? encodeSegmentGpt2(str) : encodeSegmentLlama(str);
      for (let k = 0; k < sub.length; k++) ids.push(sub[k]);
    }
    return ids.length > 0 ? ids : [bosId >= 0 ? bosId : 1];
  };

  const decodeSingleLlamaPiece = (piece) => {
    if (piece === '<s>' || piece === '</s>') return '';
    if (piece.length === 6 && piece.startsWith('<0x') && piece.endsWith('>')) {
      const bv = parseInt(piece.slice(3, 5), 16);
      if (Number.isFinite(bv)) return new Uint8Array([bv]);
    }
    return piece.replaceAll('\u2581', ' ').replaceAll('<0x0A>', '\n');
  };

  const createStreamDecoder = (opts = {}) => {
    const skipSpecial = Boolean(opts.skipSpecial);
    const utf8 = new TextDecoder('utf-8', { fatal: false });
    return {
      push(tokenId) {
        if (tokenId < 0 || tokenId >= tokens.length) return '';
        if (skipSpecial && specialIdSet.has(tokenId)) return '';
        const piece = tokens[tokenId];
        if (mode === 'gpt2') {
          if (specialIdSet.has(tokenId)) return utf8.decode() + (skipSpecial ? '' : piece);
          return utf8.decode(gpt2StrToBytes(piece), { stream: true });
        }
        const out = decodeSingleLlamaPiece(piece);
        if (out instanceof Uint8Array) return utf8.decode(out, { stream: true });
        return utf8.decode() + out;
      },
      flush() {
        return utf8.decode();
      },
    };
  };

  const decode = (ids, opts = {}) => {
    if (!Array.isArray(ids) || ids.length === 0) return '';
    const sd = createStreamDecoder(opts);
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
