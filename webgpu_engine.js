// web/webgpu_engine.js -- Zero-dep WebGPU WGSL inference engine for alien-candle.
//
// Features:
//   - 18 WGSL compute shaders (all 7 GEMVs coalesced 16 threads/row, tiled parallel GQA SDPA,
//     NeoX & interleaved RoPE, RMSNorm, SwiGLU, bias add, residual add, FP16 packed KV append,
//     argmax, dense logit mask, sparse argmax)
//   - Full GGML quant support: F32 (0), F16 (1), Q4_0 (2), Q4_1 (3), Q8_0 (8), Q4_K (12), Q6_K (14)
//   - FP16 packed KV cache (Core WGSL 1.0 pack2x16float/unpack2x16float, 2x VRAM savings)
//   - Configurable maxSeq (2048..32768, default 8192) with zero-reupload setMaxSeq()
//   - Batched prefill submission (PREFILL_CHUNK = 16) with aligned staging uniform buffers
//   - GPU constrained mask shaders (mask_logits_dense + argmax_sparse) with CPU fallback helper
//   - High adapter limits (maxBufferSize / maxStorageBufferBindingSize) for 1B-1.7B+ models
//   - Zero-churn prebuilt per-layer GPUBindGroups & static uniforms
//   - Minimal RAM/VRAM: drops full rawGguf after upload, skips embedding VRAM upload when untied
//   - Full sampling (greedy GPU argmax/sparse/masked fast path + CPU top-k/top-p/min-p/temp/repeat_penalty)

const dec = new TextDecoder();

export const GGML_TYPES = Object.freeze({
  F32: 0,
  F16: 1,
  Q4_0: 2,
  Q4_1: 3,
  Q8_0: 8,
  Q4_K: 12,
  Q6_K: 14,
});

const GGML_TYPE_NAMES = Object.freeze({
  0: 'F32',
  1: 'F16',
  2: 'Q4_0',
  3: 'Q4_1',
  8: 'Q8_0',
  12: 'Q4_K',
  14: 'Q6_K',
});

const GGML_BLOCK_INFO = Object.freeze({
  0: { blockSize: 1, typeSize: 4 },     // F32
  1: { blockSize: 1, typeSize: 2 },     // F16
  2: { blockSize: 32, typeSize: 18 },   // Q4_0
  3: { blockSize: 32, typeSize: 20 },   // Q4_1
  8: { blockSize: 32, typeSize: 34 },   // Q8_0
  12: { blockSize: 256, typeSize: 144 }, // Q4_K
  14: { blockSize: 256, typeSize: 210 }, // Q6_K
});

// Scratch view for bit-exact f16->f32 conversion without per-call allocations.
const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);

/**
 * Converts an IEEE-754 binary16 bit pattern (uint16) to JS number (float32 value).
 * Matches lib/ac_ggml.aln f16-bits->f32 including subnormals, inf, and NaN.
 */
export function f16ToF32(h) {
  const bits = h & 0xffff;
  const sign = (bits & 0x8000) << 16;
  const exp = (bits >>> 10) & 0x1f;
  const mant = bits & 0x03ff;

  let out;
  if (exp === 0) {
    if (mant === 0) {
      out = sign;
    } else {
      let m = mant;
      let e = -1;
      do {
        e++;
        m <<= 1;
      } while ((m & 0x0400) === 0);
      m &= 0x03ff;
      out = sign | ((127 - 15 - e) << 23) | (m << 13);
    }
  } else if (exp === 31) {
    out = sign | 0x7f800000 | (mant << 13);
  } else {
    out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  _u32View[0] = out >>> 0;
  return _f32View[0];
}

function toUint8Array(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new TypeError('Expected ArrayBuffer or Uint8Array');
}

function readU16LE(u8, off) {
  return u8[off] | (u8[off + 1] << 8);
}

function readI8(u8, off) {
  const v = u8[off];
  return v >= 128 ? v - 256 : v;
}

/**
 * Returns byte size of a single row of `cols` elements for a GGML type code.
 */
export function ggmlRowBytes(tcode, cols) {
  const info = GGML_BLOCK_INFO[tcode];
  if (!info) throw new Error(`Unsupported GGML type code: ${tcode}`);
  if (cols < 0 || cols % info.blockSize !== 0) {
    throw new Error(`cols (${cols}) must be a non-negative multiple of blockSize (${info.blockSize}) for type ${tcode}`);
  }
  return (cols / info.blockSize) * info.typeSize;
}

// ---- CPU Reference Block Decoders (bit-accurate parity with lib/ac_ggml.aln) ----

export function dequantF16(input, off = 0, count = undefined) {
  const u8 = toUint8Array(input);
  const avail = Math.max(0, Math.floor((u8.byteLength - off) / 2));
  const n = count === undefined ? avail : count;
  if (n < 0 || off < 0 || off + n * 2 > u8.byteLength) {
    throw new RangeError(`dequantF16 out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = f16ToF32(readU16LE(u8, off + (i << 1)));
  }
  return out;
}

export function dequantQ4_0(input, off = 0, count = undefined) {
  const u8 = toUint8Array(input);
  const availBlocks = Math.max(0, Math.floor((u8.byteLength - off) / 18));
  const n = count === undefined ? availBlocks * 32 : count;
  if (n < 0 || n % 32 !== 0) throw new RangeError(`dequantQ4_0 count (${n}) must be a multiple of 32`);
  const nb = n >>> 5;
  if (off < 0 || off + nb * 18 > u8.byteLength) {
    throw new RangeError(`dequantQ4_0 out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = new Float32Array(n);
  for (let b = 0; b < nb; b++) {
    const boff = off + b * 18;
    const d = f16ToF32(readU16LE(u8, boff));
    const qoff = boff + 2;
    const yoff = b << 5;
    for (let j = 0; j < 16; j++) {
      const byte = u8[qoff + j];
      out[yoff + j] = ((byte & 0x0f) - 8) * d;
      out[yoff + j + 16] = ((byte >>> 4) - 8) * d;
    }
  }
  return out;
}

/**
 * Dequantizes `count` Q4_1 elements (20B / 32 weights).
 * Layout: f16 d, f16 m, 16B split-half nibbles (lo -> j, hi -> j + 16), value = nibble * d + m.
 */
export function dequantQ4_1(input, off = 0, count = undefined) {
  const u8 = toUint8Array(input);
  const availBlocks = Math.max(0, Math.floor((u8.byteLength - off) / 20));
  const n = count === undefined ? availBlocks * 32 : count;
  if (n < 0 || n % 32 !== 0) throw new RangeError(`dequantQ4_1 count (${n}) must be a multiple of 32`);
  const nb = n >>> 5;
  if (off < 0 || off + nb * 20 > u8.byteLength) {
    throw new RangeError(`dequantQ4_1 out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = new Float32Array(n);
  for (let b = 0; b < nb; b++) {
    const boff = off + b * 20;
    const d = f16ToF32(readU16LE(u8, boff));
    const m = f16ToF32(readU16LE(u8, boff + 2));
    const qoff = boff + 4;
    const yoff = b << 5;
    for (let j = 0; j < 16; j++) {
      const byte = u8[qoff + j];
      out[yoff + j] = (byte & 0x0f) * d + m;
      out[yoff + j + 16] = (byte >>> 4) * d + m;
    }
  }
  return out;
}

export function dequantQ8_0(input, off = 0, count = undefined) {
  const u8 = toUint8Array(input);
  const availBlocks = Math.max(0, Math.floor((u8.byteLength - off) / 34));
  const n = count === undefined ? availBlocks * 32 : count;
  if (n < 0 || n % 32 !== 0) throw new RangeError(`dequantQ8_0 count (${n}) must be a multiple of 32`);
  const nb = n >>> 5;
  if (off < 0 || off + nb * 34 > u8.byteLength) {
    throw new RangeError(`dequantQ8_0 out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = new Float32Array(n);
  for (let b = 0; b < nb; b++) {
    const boff = off + b * 34;
    const d = f16ToF32(readU16LE(u8, boff));
    const qoff = boff + 2;
    const yoff = b << 5;
    for (let j = 0; j < 32; j++) {
      out[yoff + j] = readI8(u8, qoff + j) * d;
    }
  }
  return out;
}

function getScaleMinK4(u8, soff, j) {
  if (j < 4) {
    return {
      sc: u8[soff + j] & 63,
      mn: u8[soff + j + 4] & 63,
    };
  }
  return {
    sc: (u8[soff + j + 4] & 0x0f) | ((u8[soff + j - 4] >>> 6) << 4),
    mn: (u8[soff + j + 4] >>> 4) | ((u8[soff + j] >>> 6) << 4),
  };
}

export function dequantQ4_K(input, off = 0, count = undefined) {
  const u8 = toUint8Array(input);
  const availBlocks = Math.max(0, Math.floor((u8.byteLength - off) / 144));
  const n = count === undefined ? availBlocks * 256 : count;
  if (n < 0 || n % 256 !== 0) throw new RangeError(`dequantQ4_K count (${n}) must be a multiple of 256`);
  const nb = n >>> 8;
  if (off < 0 || off + nb * 144 > u8.byteLength) {
    throw new RangeError(`dequantQ4_K out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = new Float32Array(n);
  for (let b = 0; b < nb; b++) {
    const boff = off + b * 144;
    const d = f16ToF32(readU16LE(u8, boff));
    const dmin = f16ToF32(readU16LE(u8, boff + 2));
    const soff = boff + 4;
    const ybase = b << 8;
    for (let g = 0; g < 4; g++) {
      const qoff = boff + 16 + (g << 5);
      const is = g << 1;
      const sm1 = getScaleMinK4(u8, soff, is);
      const sm2 = getScaleMinK4(u8, soff, is + 1);
      const d1 = d * sm1.sc;
      const m1 = dmin * sm1.mn;
      const d2 = d * sm2.sc;
      const m2 = dmin * sm2.mn;
      const y1 = ybase + (g << 6);
      const y2 = y1 + 32;
      for (let l = 0; l < 32; l++) {
        const byte = u8[qoff + l];
        out[y1 + l] = d1 * (byte & 0x0f) - m1;
        out[y2 + l] = d2 * ((byte >>> 4) & 0x0f) - m2;
      }
    }
  }
  return out;
}

export function dequantQ6_K(input, off = 0, count = undefined) {
  const u8 = toUint8Array(input);
  const availBlocks = Math.max(0, Math.floor((u8.byteLength - off) / 210));
  const n = count === undefined ? availBlocks * 256 : count;
  if (n < 0 || n % 256 !== 0) throw new RangeError(`dequantQ6_K count (${n}) must be a multiple of 256`);
  const nb = n >>> 8;
  if (off < 0 || off + nb * 210 > u8.byteLength) {
    throw new RangeError(`dequantQ6_K out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = new Float32Array(n);
  for (let b = 0; b < nb; b++) {
    const boff = off + b * 210;
    const d = f16ToF32(readU16LE(u8, boff + 208));
    const y0 = b << 8;
    for (let half = 0; half < 2; half++) {
      const ybase = y0 + half * 128;
      for (let l = 0; l < 32; l++) {
        const ql0 = u8[boff + half * 64 + l];
        const ql1 = u8[boff + half * 64 + l + 32];
        const qh0 = u8[boff + 128 + half * 32 + l];
        const scb = boff + 192 + half * 8 + (l >>> 4);
        const q1 = ((ql0 & 0x0f) | ((qh0 & 3) << 4)) - 32;
        const q2 = ((ql1 & 0x0f) | (((qh0 >>> 2) & 3) << 4)) - 32;
        const q3 = ((ql0 >>> 4) | (((qh0 >>> 4) & 3) << 4)) - 32;
        const q4 = ((ql1 >>> 4) | (((qh0 >>> 6) & 3) << 4)) - 32;
        const y = ybase + l;
        out[y] = d * readI8(u8, scb) * q1;
        out[y + 32] = d * readI8(u8, scb + 2) * q2;
        out[y + 64] = d * readI8(u8, scb + 4) * q3;
        out[y + 96] = d * readI8(u8, scb + 6) * q4;
      }
    }
  }
  return out;
}

// ---- Pure JS GGUF v2/v3 Parser (llama & qwen2 + qkv_bias + tokenizer metadata) ----

export function parseGgufHeader(input) {
  const u8 = toUint8Array(input);
  if (u8.byteLength < 24) throw new Error('GGUF buffer too small (< 24 bytes)');
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);

  if (u8[0] !== 0x47 || u8[1] !== 0x47 || u8[2] !== 0x55 || u8[3] !== 0x46) {
    throw new Error('Invalid GGUF magic header');
  }
  const version = dv.getUint32(4, true);
  if (version < 2 || version > 3) {
    throw new Error(`Unsupported GGUF version: ${version}`);
  }
  const tensorCount = Number(dv.getBigUint64(8, true));
  const kvCount = Number(dv.getBigUint64(16, true));
  if (tensorCount > 100000 || kvCount > 100000) {
    throw new Error('GGUF header counts exceed safety bounds');
  }

  let off = 24;
  const ensure = (n) => {
    if (off + n > u8.byteLength) throw new Error(`GGUF EOF at offset ${off} (need ${n} bytes)`);
  };
  const readStr = () => {
    ensure(8);
    const n = Number(dv.getBigUint64(off, true));
    off += 8;
    if (n < 0 || off + n > u8.byteLength) throw new Error(`GGUF string EOF (len=${n})`);
    const s = dec.decode(u8.subarray(off, off + n));
    off += n;
    return s;
  };
  const readVal = (t, key = '') => {
    switch (t) {
      case 0: ensure(1); return u8[off++];
      case 1: ensure(1); return dv.getInt8(off++);
      case 2: ensure(2); { const v = dv.getUint16(off, true); off += 2; return v; }
      case 3: ensure(2); { const v = dv.getInt16(off, true); off += 2; return v; }
      case 4: ensure(4); { const v = dv.getUint32(off, true); off += 4; return v; }
      case 5: ensure(4); { const v = dv.getInt32(off, true); off += 4; return v; }
      case 6: ensure(4); { const v = dv.getFloat32(off, true); off += 4; return v; }
      case 7: ensure(1); return u8[off++] !== 0;
      case 8: return readStr();
      case 9: {
        ensure(12);
        const et = dv.getUint32(off, true);
        const n = Number(dv.getBigUint64(off + 4, true));
        off += 12;
        if (key === 'tokenizer.ggml.tokens' && et === 8 && n <= 300000) {
          const arr = new Array(n);
          for (let i = 0; i < n; i++) arr[i] = readStr();
          return arr;
        }
        if (key === 'tokenizer.ggml.merges' && et === 8 && n <= 500000) {
          const arr = new Array(n);
          for (let i = 0; i < n; i++) arr[i] = readStr();
          return arr;
        }
        if (key === 'tokenizer.ggml.token_type' && (et === 4 || et === 5) && n <= 300000) {
          const arr = new Int32Array(n);
          for (let i = 0; i < n; i++) {
            ensure(4);
            arr[i] = dv.getInt32(off, true);
            off += 4;
          }
          return arr;
        }
        const fixedSizes = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
        if (n > 2048 && fixedSizes[et]) {
          ensure(n * fixedSizes[et]);
          off += n * fixedSizes[et];
          return null;
        }
        const arr = new Array(n);
        for (let i = 0; i < n; i++) arr[i] = readVal(et);
        return arr;
      }
      case 10: ensure(8); { const v = dv.getBigUint64(off, true); off += 8; return Number(v); }
      case 11: ensure(8); { const v = dv.getBigInt64(off, true); off += 8; return Number(v); }
      case 12: ensure(8); { const v = dv.getFloat64(off, true); off += 8; return v; }
      default: throw new Error(`Unknown GGUF value type: ${t}`);
    }
  };

  const meta = Object.create(null);
  for (let i = 0; i < kvCount; i++) {
    const key = readStr();
    ensure(4);
    const vt = dv.getUint32(off, true);
    off += 4;
    meta[key] = readVal(vt, key);
  }

  const alignment = Number.isInteger(meta['general.alignment']) && meta['general.alignment'] > 0
    ? meta['general.alignment']
    : 32;

  const rawTensors = new Array(tensorCount);
  let hasQkvBias = false;
  const quantSet = new Set();
  for (let i = 0; i < tensorCount; i++) {
    const name = readStr();
    ensure(4);
    const nDims = dv.getUint32(off, true);
    off += 4;
    if (nDims === 0 || nDims > 4) throw new Error(`Invalid tensor nDims=${nDims} for ${name}`);
    const dims = new Array(nDims);
    for (let d = 0; d < nDims; d++) {
      ensure(8);
      dims[d] = Number(dv.getBigUint64(off, true));
      off += 8;
      if (!Number.isSafeInteger(dims[d]) || dims[d] <= 0) {
        throw new Error(`Invalid tensor dim[${d}]=${dims[d]} for "${name}"`);
      }
    }
    for (let d = 2; d < nDims; d++) {
      if (dims[d] !== 1) {
        throw new Error(`Invalid non-unit trailing tensor dim[${d}]=${dims[d]} for "${name}"`);
      }
    }
    ensure(12);
    const ggmlType = dv.getUint32(off, true);
    const offset = Number(dv.getBigUint64(off + 4, true));
    off += 12;
    const typeName = GGML_TYPE_NAMES[ggmlType];
    if (!typeName) {
      throw new Error(`Unsupported GGML tensor type ${ggmlType} for tensor "${name}"`);
    }
    quantSet.add(typeName);
    const isBias = name.endsWith('.bias');
    const isNorm = name.endsWith('_norm.weight');
    if ((isBias || isNorm) && nDims > 1 && dims[1] !== 1) {
      throw new Error(`Invalid non-unit dim[1]=${dims[1]} for 1D tensor "${name}"`);
    }
    const cols = dims[0];
    const rows = nDims > 1 ? dims[1] : 1;
    const byteLength = ggmlRowBytes(ggmlType, cols) * rows;
    if (name.endsWith('attn_q.bias') || name.endsWith('attn_k.bias') || name.endsWith('attn_v.bias')) {
      hasQkvBias = true;
    }
    rawTensors[i] = {
      name,
      dims,
      cols,
      rows,
      ggmlType,
      typeName,
      offset,
      byteLength,
      isBias,
    };
  }

  const dataOffset = Math.ceil(off / alignment) * alignment;
  const tensorMap = Object.create(null);
  for (const t of rawTensors) {
    t.absOffset = dataOffset + t.offset;
    tensorMap[t.name] = t;
  }

  const arch = typeof meta['general.architecture'] === 'string'
    ? meta['general.architecture']
    : 'llama';
  const getArchNum = (suffix, fallback) => {
    const kArch = `${arch}.${suffix}`;
    if (typeof meta[kArch] === 'number' && Number.isFinite(meta[kArch])) return meta[kArch];
    const kLlama = `llama.${suffix}`;
    if (typeof meta[kLlama] === 'number' && Number.isFinite(meta[kLlama])) return meta[kLlama];
    return fallback;
  };

  // Match lib/ac_gguf.aln gguf-uses-interleaved-rope? exact rule.
  const ropeInterleaved = arch !== 'qwen2' && (
    meta['general.file_type'] !== undefined ||
    meta['general.quantization_version'] !== undefined ||
    (meta['tokenizer.ggml.model'] !== undefined && meta['general.name'] !== 'alien-candle-mini-llama-q8')
  );

  const tokens = Array.isArray(meta['tokenizer.ggml.tokens']) ? meta['tokenizer.ggml.tokens'] : null;
  const merges = Array.isArray(meta['tokenizer.ggml.merges']) ? meta['tokenizer.ggml.merges'] : null;
  const tokenTypes = meta['tokenizer.ggml.token_type'] instanceof Int32Array
    ? meta['tokenizer.ggml.token_type']
    : (Array.isArray(meta['tokenizer.ggml.token_type']) ? Int32Array.from(meta['tokenizer.ggml.token_type']) : null);
  const vocabSize = getArchNum('vocab_size', tokens ? tokens.length : (tensorMap['token_embd.weight']?.rows ?? 0));
  const hidden = getArchNum('embedding_length', 0);
  const inter = getArchNum('feed_forward_length', 0);
  const layers = getArchNum('block_count', 0);
  const heads = getArchNum('attention.head_count', 0);
  const kvHeads = getArchNum('attention.head_count_kv', heads);
  const maxSeq = getArchNum('context_length', 2048);
  const rmsEps = getArchNum('attention.layer_norm_rms_epsilon', 1e-5);
  const ropeFreqBase = getArchNum('rope.freq_base', arch === 'qwen2' ? 1000000.0 : 10000.0);

  return {
    version,
    arch,
    alignment,
    dataOffset,
    meta,
    config: {
      arch,
      vocab: vocabSize,
      hidden,
      inter,
      layers,
      heads,
      kvHeads,
      headDim: heads > 0 ? hidden / heads : 0,
      maxSeq,
      rmsEps,
      ropeFreqBase,
      ropeInterleaved,
      hasQkvBias,
    },
    hasQkvBias,
    tensors: rawTensors,
    tensorMap,
    quantTypes: Array.from(quantSet),
    vocab: tokens
      ? {
          tokens,
          merges,
          tokenTypes,
          bosId: typeof meta['tokenizer.ggml.bos_token_id'] === 'number' ? meta['tokenizer.ggml.bos_token_id'] : -1,
          eosId: typeof meta['tokenizer.ggml.eos_token_id'] === 'number' ? meta['tokenizer.ggml.eos_token_id'] : -1,
          addBos: typeof meta['tokenizer.ggml.add_bos_token'] === 'boolean' ? meta['tokenizer.ggml.add_bos_token'] : null,
          modelType: typeof meta['tokenizer.ggml.model'] === 'string' ? meta['tokenizer.ggml.model'] : arch,
          chatTemplate: typeof meta['tokenizer.chat_template'] === 'string' ? meta['tokenizer.chat_template'] : null,
        }
      : null,
  };
}

// ---- WebGPU Availability Probe ----

export async function isWebGpuAvailable() {
  try {
    const gpu = globalThis.navigator?.gpu;
    if (!gpu || typeof gpu.requestAdapter !== 'function') return false;
    const adapter = await gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

// ---- Shared WGSL helper snippet for 4-rows-per-WG (16 threads/row) cooperative reduction ----
const WGSL_GEMV_REDUCE = /* wgsl */ `
  partials[tid] = acc;
  workgroupBarrier();
  if (lane < 8u) { partials[tid] = partials[tid] + partials[tid + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { partials[tid] = partials[tid] + partials[tid + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { partials[tid] = partials[tid] + partials[tid + 2u]; }
  workgroupBarrier();
  if (lane == 0u && valid) {
    out[row] = partials[tid] + partials[tid + 1u];
  }
`;

const WGSL_BYTE_HELPERS = /* wgsl */ `
fn read_u8(byte_idx: u32) -> u32 {
  let word = w_bytes[byte_idx >> 2u];
  return (word >> ((byte_idx & 3u) * 8u)) & 0xffu;
}
fn read_i8(byte_idx: u32) -> f32 {
  let u = read_u8(byte_idx);
  return f32(select(i32(u), i32(u) - 256, u >= 128u));
}
fn read_f16(byte_idx: u32) -> f32 {
  let lo = read_u8(byte_idx);
  let hi = read_u8(byte_idx + 1u);
  return unpack2x16float(lo | (hi << 8u)).x;
}
`;

// ---- KV Cache / Prefill Constants & Sizing Helpers ----

export const DEFAULT_MAX_SEQ = 8192;
export const MIN_MAX_SEQ = 2048;
export const MAX_MAX_SEQ = 32768;
export const PREFILL_CHUNK = 16;

/**
 * Computes KV cache buffer sizing for a given sequence length and dtype ('f16' or 'f32').
 */
export function computeKvBytes(layers, seqLen, kvDim, dtype = 'f16') {
  const kvDimHalf = kvDim >> 1;
  const kvLayerBytes = dtype === 'f16'
    ? seqLen * kvDimHalf * 4
    : seqLen * kvDim * 4;
  return {
    kvDimHalf,
    kvLayerBytes,
    kvBytes: layers * 2 * kvLayerBytes,
  };
}

/**
 * Clamps runtime maxSeq to model maxSeq, requested maxSeq (ceiling 32768, default 8192),
 * and the adapter's single-buffer / storage-binding limit for FP16 packed KV cache.
 */
export function clampMaxSeq(modelMaxSeq, requestedMaxSeq = DEFAULT_MAX_SEQ, kvDim = 0, maxBufferBytes = Infinity) {
  const modelCap = modelMaxSeq > 0 ? Math.floor(modelMaxSeq) : MIN_MAX_SEQ;
  const rawReq = requestedMaxSeq > 0 ? Math.floor(requestedMaxSeq) : DEFAULT_MAX_SEQ;
  const reqCap = Math.min(MAX_MAX_SEQ, Math.max(1, rawReq));
  const perPosBytes = (kvDim >> 1) * 4;
  const adapterCap = (perPosBytes > 0 && Number.isFinite(maxBufferBytes) && maxBufferBytes > 0)
    ? Math.max(1, Math.floor(maxBufferBytes / perPosBytes))
    : MAX_MAX_SEQ;
  return Math.max(1, Math.min(modelCap, reqCap, adapterCap));
}

// ---- WGSL Compute Shaders (18 kernels, Core WGSL 1.0, strict uniformity) ----

export const WGSL_SHADERS = Object.freeze({
  rmsnorm: /* wgsl */ `
struct Params {
  n: u32,
  eps: f32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> shared_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var acc: f32 = 0.0;
  var i = tid;
  while (i < params.n) {
    let v = x[i];
    acc = acc + v * v;
    i = i + 256u;
  }
  shared_sum[tid] = acc;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (tid < stride) {
      shared_sum[tid] = shared_sum[tid] + shared_sum[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv_rms = inverseSqrt(shared_sum[0] / f32(params.n) + params.eps);

  i = tid;
  while (i < params.n) {
    out[i] = x[i] * inv_rms * weight[i];
    i = i + 256u;
  }
}
`,

  gemv_f32: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  wg_x: u32,
  pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> partials: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 4u;
  let lane = tid & 15u;
  let wg_idx = wgid.y * params.wg_x + wgid.x;
  let row = wg_idx * 4u + sub_row;
  let valid = row < params.rows;
  var acc: f32 = 0.0;
  if (valid) {
    let base = row * params.cols;
    var c = lane;
    while (c < params.cols) {
      acc = acc + w[base + c] * x[c];
      c = c + 16u;
    }
  }
${WGSL_GEMV_REDUCE}}
`,

  gemv_f16: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  wg_x: u32,
  pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> partials: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 4u;
  let lane = tid & 15u;
  let wg_idx = wgid.y * params.wg_x + wgid.x;
  let row = wg_idx * 4u + sub_row;
  let valid = row < params.rows;
  var acc: f32 = 0.0;
  if (valid) {
    let pairs = params.cols >> 1u;
    let base = row * pairs;
    var i = lane;
    while (i < pairs) {
      let pair = unpack2x16float(w_u32[base + i]);
      let c = i << 1u;
      acc = acc + pair.x * x[c] + pair.y * x[c + 1u];
      i = i + 16u;
    }
  }
${WGSL_GEMV_REDUCE}}
`,

  gemv_q4_0: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  wg_x: u32,
  pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> partials: array<f32, 64>;

${WGSL_BYTE_HELPERS}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 4u;
  let lane = tid & 15u;
  let wg_idx = wgid.y * params.wg_x + wgid.x;
  let row = wg_idx * 4u + sub_row;
  let valid = row < params.rows;
  var acc: f32 = 0.0;
  if (valid) {
    let nb = params.cols >> 5u;
    let row_off = row * nb * 18u;
    var b = lane;
    while (b < nb) {
      let boff = row_off + b * 18u;
      let d = read_f16(boff);
      let qoff = boff + 2u;
      let xoff = b << 5u;
      var blk: f32 = 0.0;
      for (var j: u32 = 0u; j < 16u; j = j + 1u) {
        let byte = read_u8(qoff + j);
        let q0 = f32(i32(byte & 0x0fu) - 8);
        let q1 = f32(i32(byte >> 4u) - 8);
        blk = blk + q0 * x[xoff + j] + q1 * x[xoff + j + 16u];
      }
      acc = acc + d * blk;
      b = b + 16u;
    }
  }
${WGSL_GEMV_REDUCE}}
`,

  gemv_q4_1: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  wg_x: u32,
  pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> partials: array<f32, 64>;

${WGSL_BYTE_HELPERS}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 4u;
  let lane = tid & 15u;
  let wg_idx = wgid.y * params.wg_x + wgid.x;
  let row = wg_idx * 4u + sub_row;
  let valid = row < params.rows;
  var acc: f32 = 0.0;
  if (valid) {
    let nb = params.cols >> 5u;
    let row_off = row * nb * 20u;
    var b = lane;
    while (b < nb) {
      let boff = row_off + b * 20u;
      let d = read_f16(boff);
      let m = read_f16(boff + 2u);
      let qoff = boff + 4u;
      let xoff = b << 5u;
      var sq: f32 = 0.0;
      var sx: f32 = 0.0;
      for (var j: u32 = 0u; j < 16u; j = j + 1u) {
        let byte = read_u8(qoff + j);
        let x0 = x[xoff + j];
        let x1 = x[xoff + j + 16u];
        sq = sq + f32(byte & 0x0fu) * x0 + f32(byte >> 4u) * x1;
        sx = sx + x0 + x1;
      }
      acc = acc + d * sq + m * sx;
      b = b + 16u;
    }
  }
${WGSL_GEMV_REDUCE}}
`,

  gemv_q8_0: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  wg_x: u32,
  pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> partials: array<f32, 64>;

${WGSL_BYTE_HELPERS}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 4u;
  let lane = tid & 15u;
  let wg_idx = wgid.y * params.wg_x + wgid.x;
  let row = wg_idx * 4u + sub_row;
  let valid = row < params.rows;
  var acc: f32 = 0.0;
  if (valid) {
    let nb = params.cols >> 5u;
    let row_off = row * nb * 34u;
    var b = lane;
    while (b < nb) {
      let boff = row_off + b * 34u;
      let d = read_f16(boff);
      let qoff = boff + 2u;
      let xoff = b << 5u;
      var blk: f32 = 0.0;
      for (var j: u32 = 0u; j < 32u; j = j + 1u) {
        blk = blk + read_i8(qoff + j) * x[xoff + j];
      }
      acc = acc + d * blk;
      b = b + 16u;
    }
  }
${WGSL_GEMV_REDUCE}}
`,

  gemv_q4_k: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  wg_x: u32,
  pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> partials: array<f32, 64>;

${WGSL_BYTE_HELPERS}
fn k4_scale(soff: u32, j: u32) -> f32 {
  if (j < 4u) {
    return f32(read_u8(soff + j) & 63u);
  }
  let lo = read_u8(soff + j + 4u) & 15u;
  let hi = (read_u8(soff + j - 4u) >> 6u) << 4u;
  return f32(lo | hi);
}
fn k4_min(soff: u32, j: u32) -> f32 {
  if (j < 4u) {
    return f32(read_u8(soff + j + 4u) & 63u);
  }
  let lo = read_u8(soff + j + 4u) >> 4u;
  let hi = (read_u8(soff + j) >> 6u) << 4u;
  return f32(lo | hi);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 4u;
  let lane = tid & 15u;
  let wg_idx = wgid.y * params.wg_x + wgid.x;
  let row = wg_idx * 4u + sub_row;
  let valid = row < params.rows;
  var acc: f32 = 0.0;
  if (valid) {
    let nb = params.cols >> 8u;
    let total_g = nb * 4u;
    let row_off = row * nb * 144u;
    var sg = lane;
    while (sg < total_g) {
      let b = sg >> 2u;
      let g = sg & 3u;
      let boff = row_off + b * 144u;
      let d = read_f16(boff);
      let dmin = read_f16(boff + 2u);
      let soff = boff + 4u;
      let qoff = boff + 16u + (g << 5u);
      let is_idx = g << 1u;
      let d1 = d * k4_scale(soff, is_idx);
      let m1 = dmin * k4_min(soff, is_idx);
      let d2 = d * k4_scale(soff, is_idx + 1u);
      let m2 = dmin * k4_min(soff, is_idx + 1u);
      let x1 = (b << 8u) + (g << 6u);
      let x2 = x1 + 32u;
      for (var l: u32 = 0u; l < 32u; l = l + 1u) {
        let byte = read_u8(qoff + l);
        let q1 = f32(byte & 0x0fu);
        let q2 = f32((byte >> 4u) & 0x0fu);
        acc = acc + (d1 * q1 - m1) * x[x1 + l] + (d2 * q2 - m2) * x[x2 + l];
      }
      sg = sg + 16u;
    }
  }
${WGSL_GEMV_REDUCE}}
`,

  gemv_q6_k: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  wg_x: u32,
  pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> partials: array<f32, 64>;

${WGSL_BYTE_HELPERS}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 4u;
  let lane = tid & 15u;
  let wg_idx = wgid.y * params.wg_x + wgid.x;
  let row = wg_idx * 4u + sub_row;
  let valid = row < params.rows;
  var acc: f32 = 0.0;
  if (valid) {
    let nb = params.cols >> 8u;
    let total_h = nb * 2u;
    let row_off = row * nb * 210u;
    var sh = lane;
    while (sh < total_h) {
      let b = sh >> 1u;
      let half = sh & 1u;
      let boff = row_off + b * 210u;
      let d = read_f16(boff + 208u);
      let xbase = (b << 8u) + half * 128u;
      var hacc: f32 = 0.0;
      for (var l: u32 = 0u; l < 32u; l = l + 1u) {
        let ql0 = read_u8(boff + half * 64u + l);
        let ql1 = read_u8(boff + half * 64u + l + 32u);
        let qh0 = read_u8(boff + 128u + half * 32u + l);
        let scb = boff + 192u + half * 8u + (l >> 4u);
        let q1 = f32(i32((ql0 & 0x0fu) | ((qh0 & 3u) << 4u)) - 32);
        let q2 = f32(i32((ql1 & 0x0fu) | (((qh0 >> 2u) & 3u) << 4u)) - 32);
        let q3 = f32(i32((ql0 >> 4u) | (((qh0 >> 4u) & 3u) << 4u)) - 32);
        let q4 = f32(i32((ql1 >> 4u) | (((qh0 >> 6u) & 3u) << 4u)) - 32);
        let xi = xbase + l;
        hacc = hacc + read_i8(scb) * q1 * x[xi]
                    + read_i8(scb + 2u) * q2 * x[xi + 32u]
                    + read_i8(scb + 4u) * q3 * x[xi + 64u]
                    + read_i8(scb + 6u) * q4 * x[xi + 96u];
      }
      acc = acc + d * hacc;
      sh = sh + 16u;
    }
  }
${WGSL_GEMV_REDUCE}}
`,

  add_bias: /* wgsl */ `
struct Params {
  n: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  x[i] = x[i] + bias[i];
}
`,

  rope_neox: /* wgsl */ `
struct Params {
  n_heads: u32,
  head_dim: u32,
  pos: u32,
  freq_base: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> vec_io: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half_dim = params.head_dim >> 1u;
  let total = params.n_heads * half_dim;
  let idx = gid.x;
  if (idx >= total) { return; }
  let h = idx / half_dim;
  let j = idx - h * half_dim;
  let base = h * params.head_dim;
  let exp_val = -f32(2u * j) / f32(params.head_dim);
  let theta = f32(params.pos) * pow(params.freq_base, exp_val);
  let c = cos(theta);
  let s = sin(theta);
  let x0 = vec_io[base + j];
  let x1 = vec_io[base + j + half_dim];
  vec_io[base + j] = x0 * c - x1 * s;
  vec_io[base + j + half_dim] = x0 * s + x1 * c;
}
`,

  rope_norm: /* wgsl */ `
struct Params {
  n_heads: u32,
  head_dim: u32,
  pos: u32,
  freq_base: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> vec_io: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half_dim = params.head_dim >> 1u;
  let total = params.n_heads * half_dim;
  let idx = gid.x;
  if (idx >= total) { return; }
  let h = idx / half_dim;
  let j = idx - h * half_dim;
  let base = h * params.head_dim;
  let exp_val = -f32(2u * j) / f32(params.head_dim);
  let theta = f32(params.pos) * pow(params.freq_base, exp_val);
  let c = cos(theta);
  let s = sin(theta);
  let i0 = base + (j << 1u);
  let x0 = vec_io[i0];
  let x1 = vec_io[i0 + 1u];
  vec_io[i0] = x0 * c - x1 * s;
  vec_io[i0 + 1u] = x0 * s + x1 * c;
}
`,

  kv_append: /* wgsl */ `
struct Params {
  kv_dim_half: u32,
  pos: u32,
  max_seq: u32,
  pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<u32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.kv_dim_half || params.pos >= params.max_seq) { return; }
  let src = i << 1u;
  let dst = params.pos * params.kv_dim_half + i;
  k_cache[dst] = pack2x16float(vec2<f32>(k_in[src], k_in[src + 1u]));
  v_cache[dst] = pack2x16float(vec2<f32>(v_in[src], v_in[src + 1u]));
}
`,

  gqa_causal_sdpa: /* wgsl */ `
struct Params {
  n_heads: u32,
  n_kv_heads: u32,
  head_dim: u32,
  seq_len: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<u32>;
@group(0) @binding(3) var<storage, read> v_cache: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> tile_scores: array<f32, 64>;
var<workgroup> tile_weights: array<f32, 64>;
var<workgroup> shared_red: array<f32, 64>;
var<workgroup> running_m: f32;
var<workgroup> running_l: f32;
var<workgroup> tile_alpha: f32;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wgid.x;
  let tid = lid.x;
  let valid_h = h < params.n_heads;
  let group_size = max(1u, params.n_heads / max(1u, params.n_kv_heads));
  let kvh = h / group_size;
  let head_dim_half = params.head_dim >> 1u;
  let kv_dim_half = params.n_kv_heads * head_dim_half;
  let q_base = h * params.head_dim;
  let scale = inverseSqrt(f32(params.head_dim));

  if (tid == 0u) {
    running_m = -3.402823466e38;
    running_l = 0.0;
    tile_alpha = 0.0;
  }
  if (valid_h) {
    var d = tid;
    while (d < params.head_dim) {
      out[q_base + d] = 0.0;
      d = d + 64u;
    }
  }
  workgroupBarrier();

  var tile_start: u32 = 0u;
  while (tile_start < params.seq_len) {
    let t = tile_start + tid;
    let valid_t = valid_h && (t < params.seq_len);
    var score: f32 = -3.402823466e38;
    if (valid_t) {
      let k_base_half = t * kv_dim_half + kvh * head_dim_half;
      var dot: f32 = 0.0;
      for (var d2: u32 = 0u; d2 < head_dim_half; d2 = d2 + 1u) {
        let kp = unpack2x16float(k_cache[k_base_half + d2]);
        let d = d2 << 1u;
        dot = dot + q[q_base + d] * kp.x + q[q_base + d + 1u] * kp.y;
      }
      score = dot * scale;
    }
    tile_scores[tid] = score;
    shared_red[tid] = score;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
      if (tid < stride) {
        let other = shared_red[tid + stride];
        if (other > shared_red[tid]) {
          shared_red[tid] = other;
        }
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }

    if (tid == 0u) {
      let new_m = max(running_m, shared_red[0]);
      tile_alpha = select(0.0, exp(running_m - new_m), running_l > 0.0);
      running_m = new_m;
    }
    workgroupBarrier();

    let m_cur = running_m;
    let w = select(0.0, exp(score - m_cur), valid_t);
    tile_weights[tid] = w;
    shared_red[tid] = w;
    workgroupBarrier();

    stride = 32u;
    while (stride > 0u) {
      if (tid < stride) {
        shared_red[tid] = shared_red[tid] + shared_red[tid + stride];
      }
      workgroupBarrier();
      stride = stride >> 1u;
    }

    let alpha = tile_alpha;
    if (tid == 0u) {
      running_l = running_l * alpha + shared_red[0];
    }

    if (valid_h) {
      let tile_len = min(64u, params.seq_len - tile_start);
      var d2 = tid;
      while (d2 < head_dim_half) {
        let d = d2 << 1u;
        var acc0 = out[q_base + d] * alpha;
        var acc1 = out[q_base + d + 1u] * alpha;
        for (var k: u32 = 0u; k < tile_len; k = k + 1u) {
          let v_idx_half = (tile_start + k) * kv_dim_half + kvh * head_dim_half + d2;
          let vp = unpack2x16float(v_cache[v_idx_half]);
          let wk = tile_weights[k];
          acc0 = acc0 + wk * vp.x;
          acc1 = acc1 + wk * vp.y;
        }
        out[q_base + d] = acc0;
        out[q_base + d + 1u] = acc1;
        d2 = d2 + 64u;
      }
    }
    workgroupBarrier();
    tile_start = tile_start + 64u;
  }

  if (valid_h) {
    let inv_l = select(0.0, 1.0 / running_l, running_l > 0.0);
    var d = tid;
    while (d < params.head_dim) {
      out[q_base + d] = out[q_base + d] * inv_l;
      d = d + 64u;
    }
  }
}
`,

  swiglu_mul: /* wgsl */ `
struct Params {
  n: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  let g = gate[i];
  let silu = g / (1.0 + exp(-g));
  out[i] = silu * up[i];
}
`,

  residual_add: /* wgsl */ `
struct Params {
  n: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> delta: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  x[i] = x[i] + delta[i];
}
`,

  argmax: /* wgsl */ `
struct Params {
  n: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

var<workgroup> best_val: array<f32, 256>;
var<workgroup> best_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var mv: f32 = -3.402823466e38;
  var mi: u32 = 0u;
  var i = tid;
  while (i < params.n) {
    let v = logits[i];
    if (v > mv) {
      mv = v;
      mi = i;
    }
    i = i + 256u;
  }
  best_val[tid] = mv;
  best_idx[tid] = mi;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (tid < stride) {
      let rv = best_val[tid + stride];
      let ri = best_idx[tid + stride];
      if (rv > best_val[tid] || (rv == best_val[tid] && ri < best_idx[tid])) {
        best_val[tid] = rv;
        best_idx[tid] = ri;
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (tid == 0u) {
    result[0] = best_idx[0];
  }
}
`,

  mask_logits_dense: /* wgsl */ `
struct Params {
  vocab: u32,
  nwords: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> mask_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.vocab) { return; }
  let w = i >> 5u;
  let allowed = (w < params.nwords) && (((mask_words[w] >> (i & 31u)) & 1u) != 0u);
  if (!allowed) {
    logits[i] = -1e30;
  }
}
`,

  argmax_sparse: /* wgsl */ `
struct Params {
  count: u32,
  vocab: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> allowed_ids: array<u32>;
@group(0) @binding(2) var<storage, read> logits: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

var<workgroup> best_val: array<f32, 256>;
var<workgroup> best_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var mv: f32 = -3.402823466e38;
  var mi: u32 = 0xffffffffu;
  var k = tid;
  while (k < params.count) {
    let id = allowed_ids[k];
    if (id < params.vocab) {
      let v = logits[id];
      if (v > mv || (v == mv && id < mi)) {
        mv = v;
        mi = id;
      }
    }
    k = k + 256u;
  }
  best_val[tid] = mv;
  best_idx[tid] = mi;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (tid < stride) {
      let rv = best_val[tid + stride];
      let ri = best_idx[tid + stride];
      if (rv > best_val[tid] || (rv == best_val[tid] && ri < best_idx[tid])) {
        best_val[tid] = rv;
        best_idx[tid] = ri;
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (tid == 0u) {
    result[0] = select(0u, best_idx[0], best_idx[0] < params.vocab);
  }
}
`,
});

// ---- Constrained Mask & Sampling Helpers (CPU side for non-greedy / repeatPenalty) ----

/**
 * Applies a sparse ({ kind: 1, ids }) or dense ({ kind: 2, words }) allowed-token mask
 * to logits without mutating the input array. Returns original logits unchanged if
 * unconstrained, empty, or if masking would leave zero finite allowed entries.
 */
export function applyAllowedMask(logits, allowedMask) {
  const n = logits.length;
  if (!allowedMask || !allowedMask.kind || allowedMask.kind === 0) return logits;

  if (allowedMask.kind === 1) {
    const ids = allowedMask.ids;
    if (!ids || ids.length === 0) return logits;
    let validCount = 0;
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i] >>> 0;
      if (id < n && Number.isFinite(logits[id])) validCount++;
    }
    if (validCount === 0) return logits;
    const out = new Float32Array(n);
    out.fill(-Infinity);
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i] >>> 0;
      if (id < n) out[id] = logits[id];
    }
    return out;
  }

  if (allowedMask.kind === 2) {
    const words = allowedMask.words;
    if (!words || words.length === 0) return logits;
    const nwords = words.length;
    let validCount = 0;
    for (let i = 0; i < n; i++) {
      const w = i >>> 5;
      if (w < nwords && ((words[w] >>> (i & 31)) & 1) !== 0 && Number.isFinite(logits[i])) {
        validCount++;
      }
    }
    if (validCount === 0) return logits;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const w = i >>> 5;
      out[i] = (w < nwords && ((words[w] >>> (i & 31)) & 1) !== 0) ? logits[i] : -Infinity;
    }
    return out;
  }

  return logits;
}

function xorshift32(state) {
  let x = (state | 0) || 42;
  x ^= x << 13;
  x ^= x >>> 17;
  x ^= x << 5;
  return x >>> 0;
}

export function sampleFromLogits(logits, recentTokens, opts = {}, rngBox = { state: 42 }) {
  const n = logits.length;
  const temp = Number(opts.temperature ?? 0);
  const topK = Math.max(0, opts.topK | 0);
  const topP = Number(opts.topP ?? 0);
  const minP = Number(opts.minP ?? 0);
  const repeatPenalty = Number(opts.repeatPenalty ?? 1.0);

  let scores = logits;
  if (repeatPenalty > 1.0 && recentTokens && recentTokens.length > 0) {
    scores = new Float32Array(logits);
    const seen = new Set(recentTokens);
    for (const tid of seen) {
      if (tid >= 0 && tid < n) {
        const v = scores[tid];
        scores[tid] = v >= 0 ? v / repeatPenalty : v * repeatPenalty;
      }
    }
  }

  // Apply constrained token mask BEFORE greedy / softmax / top-k / top-p / min-p.
  scores = applyAllowedMask(scores, opts.allowedMask);

  if (temp <= 0) {
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < n; i++) {
      if (scores[i] > bestVal) {
        bestVal = scores[i];
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  const invT = 1.0 / temp;
  let maxS = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = scores[i] * invT;
    if (v > maxS) maxS = v;
  }
  if (!Number.isFinite(maxS)) return 0;

  // Filter candidates by topK / minP / topP cleanly.
  const cands = [];
  const thresh = minP > 0 ? Math.log(minP) + maxS : -Infinity;
  for (let i = 0; i < n; i++) {
    const v = scores[i] * invT;
    if (Number.isFinite(v) && v >= thresh) cands.push({ id: i, p: Math.exp(v - maxS) });
  }
  if (cands.length === 0) return 0;
  cands.sort((a, b) => b.p - a.p || a.id - b.id);
  let kLen = topK > 0 ? Math.min(topK, cands.length) : cands.length;
  let sum = 0;
  for (let i = 0; i < kLen; i++) sum += cands[i].p;
  if (topP > 0 && topP < 1.0 && sum > 0) {
    let cum = 0;
    let keep = 0;
    for (let i = 0; i < kLen; i++) {
      cum += cands[i].p / sum;
      keep = i + 1;
      if (cum >= topP) break;
    }
    kLen = keep;
    sum = 0;
    for (let i = 0; i < kLen; i++) sum += cands[i].p;
  }

  rngBox.state = xorshift32(rngBox.state);
  const r = (rngBox.state / 4294967296.0) * sum;
  let acc = 0;
  for (let i = 0; i < kLen; i++) {
    acc += cands[i].p;
    if (r <= acc) return cands[i].id;
  }
  return cands[0].id;
}

// ---- WebGPU Llama/Qwen2 Engine ----

function padTo4(u8) {
  const rem = u8.byteLength & 3;
  if (rem === 0) return u8;
  const out = new Uint8Array(u8.byteLength + (4 - rem));
  out.set(u8);
  return out;
}

function dequantRowByType(u8, tcode, absOffset, cols) {
  switch (tcode) {
    case GGML_TYPES.F32: {
      const out = new Float32Array(cols);
      const dv = new DataView(u8.buffer, u8.byteOffset + absOffset, cols * 4);
      for (let i = 0; i < cols; i++) out[i] = dv.getFloat32(i * 4, true);
      return out;
    }
    case GGML_TYPES.F16:
      return dequantF16(u8, absOffset, cols);
    case GGML_TYPES.Q4_0:
      return dequantQ4_0(u8, absOffset, cols);
    case GGML_TYPES.Q4_1:
      return dequantQ4_1(u8, absOffset, cols);
    case GGML_TYPES.Q8_0:
      return dequantQ8_0(u8, absOffset, cols);
    case GGML_TYPES.Q4_K:
      return dequantQ4_K(u8, absOffset, cols);
    case GGML_TYPES.Q6_K:
      return dequantQ6_K(u8, absOffset, cols);
    default:
      throw new Error(`Unsupported embedding GGML type: ${tcode}`);
  }
}

function calcGemvDispatch(rows) {
  const nWg = Math.ceil(rows / 4);
  const wgX = Math.min(nWg, 65535);
  const wgY = Math.ceil(nWg / wgX);
  return { wgX, wgY };
}

export class WebGpuLlamaEngine {
  constructor(opts = {}) {
    this.opts = opts;
    this.device = null;
    this.adapter = null;
    this.adapterName = 'WebGPU Adapter';
    this.pipelines = Object.create(null);
    this.header = null;
    this.embBytes = null;
    this.embMeta = null;
    this.weightBuffers = Object.create(null);
    this.kvCaches = [];
    this.kvLayerBytes = 0;
    this.kvBytes = 0;
    this.kvDimHalf = 0;
    this.scratch = Object.create(null);
    this.maskBufBytes = 0;
    this.prefillBatch = null;
    this.uniAlign = 256;
    this.dynUniforms = null;
    this.layerPlan = [];
    this._layerKvOps = [];
    this.outPlan = null;
    this.argmaxOp = null;
    this.maskDenseOp = null;
    this.argmaxSparseOp = null;
    this.allBuffers = [];
    this.kvPos = 0;
    this.recentTokens = [];
    this.rngBox = { state: 42 };
    this.weightBytes = 0;
    this.disposed = false;
  }

  async init() {
    if (this.disposed) throw new Error('WebGpuLlamaEngine is disposed');
    if (this.device) return this.getInfo();
    const gpu = globalThis.navigator?.gpu;
    if (!gpu || typeof gpu.requestAdapter !== 'function') {
      throw new Error('WebGPU is not available in this environment');
    }
    this.adapter = await gpu.requestAdapter({ powerPreference: this.opts.powerPreference || 'high-performance' });
    if (!this.adapter) {
      throw new Error('Failed to acquire WebGPU adapter');
    }
    const ai = this.adapter.info || null;
    if (ai) {
      this.adapterName = ai.description || ai.device || ai.architecture || ai.vendor || 'WebGPU Adapter';
    }
    // Request high buffer limits so 1B-1.7B+ models (e.g. 191 MiB lm_head) fit cleanly.
    try {
      const lim = this.adapter.limits;
      this.device = await this.adapter.requestDevice({
        requiredLimits: {
          maxBufferSize: lim.maxBufferSize,
          maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
        },
      });
    } catch {
      this.device = await this.adapter.requestDevice();
    }
    for (const [name, code] of Object.entries(WGSL_SHADERS)) {
      const module = this.device.createShaderModule({ label: `ac_${name}`, code });
      this.pipelines[name] = await this.device.createComputePipelineAsync({
        label: `ac_pipe_${name}`,
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
    }
    return this.getInfo();
  }

  _trackBuffer(buf) {
    this.allBuffers.push(buf);
    return buf;
  }

  _createStorageBuffer(data, usageExtra = 0, label = 'ac_buf') {
    const u8 = data instanceof Uint8Array ? padTo4(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const size = Math.max(4, (u8.byteLength + 3) & ~3);
    const usage = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.STORAGE | globalThis.GPUBufferUsage.COPY_DST | usageExtra)
      : (0x80 | 0x08 | usageExtra);
    const buf = this._trackBuffer(this.device.createBuffer({ label, size, usage }));
    this.device.queue.writeBuffer(buf, 0, u8.buffer, u8.byteOffset, u8.byteLength);
    return buf;
  }

  _createUniformBuffer(bytes, label = 'ac_uni') {
    const usage = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.UNIFORM | globalThis.GPUBufferUsage.COPY_DST)
      : (0x40 | 0x08);
    const size = Math.max(16, (bytes.byteLength + 15) & ~15);
    const buf = this._trackBuffer(this.device.createBuffer({ label, size, usage }));
    this.device.queue.writeBuffer(buf, 0, bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return buf;
  }

  _createEmptyBuffer(byteSize, usage, label = 'ac_scratch') {
    const size = Math.max(4, (byteSize + 3) & ~3);
    return this._trackBuffer(this.device.createBuffer({ label, size, usage }));
  }

  _makeBindGroup(pipeName, uBuf, bufs) {
    const pipe = this.pipelines[pipeName];
    const entries = [{ binding: 0, resource: { buffer: uBuf } }];
    for (let i = 0; i < bufs.length; i++) {
      entries.push({ binding: i + 1, resource: { buffer: bufs[i] } });
    }
    return this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
  }

  _destroyModelBuffers() {
    for (const b of this.allBuffers) {
      try { b.destroy(); } catch { /* ignore */ }
    }
    this.allBuffers = [];
    this.weightBuffers = Object.create(null);
    this.kvCaches = [];
    this.kvLayerBytes = 0;
    this.kvBytes = 0;
    this.kvDimHalf = 0;
    this.scratch = Object.create(null);
    this.maskBufBytes = 0;
    this.prefillBatch = null;
    this.dynUniforms = null;
    this.layerPlan = [];
    this._layerKvOps = [];
    this.outPlan = null;
    this.argmaxOp = null;
    this.maskDenseOp = null;
    this.argmaxSparseOp = null;
    this.embBytes = null;
    this.embMeta = null;
    this.weightBytes = 0;
  }

  _gemvPipeFor(tcode) {
    switch (tcode) {
      case GGML_TYPES.F32: return 'gemv_f32';
      case GGML_TYPES.F16: return 'gemv_f16';
      case GGML_TYPES.Q4_0: return 'gemv_q4_0';
      case GGML_TYPES.Q4_1: return 'gemv_q4_1';
      case GGML_TYPES.Q8_0: return 'gemv_q8_0';
      case GGML_TYPES.Q4_K: return 'gemv_q4_k';
      case GGML_TYPES.Q6_K: return 'gemv_q6_k';
      default:
        throw new Error(`No WGSL GEMV kernel for GGML type ${tcode}`);
    }
  }

  _encodeU32(a, b, c = 0, d = 0) {
    return new Uint32Array([a >>> 0, b >>> 0, c >>> 0, d >>> 0]);
  }

  _encodeNormParams(n, eps) {
    const ab = new ArrayBuffer(16);
    const dv = new DataView(ab);
    dv.setUint32(0, n >>> 0, true);
    dv.setFloat32(4, eps, true);
    return new Uint8Array(ab);
  }

  _encodeRopeParams(nHeads, headDim, pos, freqBase) {
    const ab = new ArrayBuffer(16);
    const dv = new DataView(ab);
    dv.setUint32(0, nHeads >>> 0, true);
    dv.setUint32(4, headDim >>> 0, true);
    dv.setUint32(8, pos >>> 0, true);
    dv.setFloat32(12, freqBase, true);
    return new Uint8Array(ab);
  }

  _buildGemvOp(wEntry, inBuf, outBuf, rows, cols) {
    const pipe = this._gemvPipeFor(wEntry.meta.ggmlType);
    const { wgX, wgY } = calcGemvDispatch(rows);
    const uBuf = this._createUniformBuffer(this._encodeU32(rows, cols, wgX, 0), `u_${wEntry.meta.name}`);
    const bg = this._makeBindGroup(pipe, uBuf, [inBuf, wEntry.buffer, outBuf]);
    return { pipe, bg, wgX, wgY };
  }

  _untrackAndDestroy(buf) {
    if (!buf) return;
    const idx = this.allBuffers.indexOf(buf);
    if (idx !== -1) this.allBuffers.splice(idx, 1);
    try { buf.destroy(); } catch { /* ignore */ }
  }

  _adapterMaxBufferBytes() {
    const lim = this.device?.limits || this.adapter?.limits || null;
    if (!lim) return Infinity;
    const a = Number.isFinite(lim.maxBufferSize) && lim.maxBufferSize > 0 ? lim.maxBufferSize : Infinity;
    const b = Number.isFinite(lim.maxStorageBufferBindingSize) && lim.maxStorageBufferBindingSize > 0 ? lim.maxStorageBufferBindingSize : Infinity;
    return Math.min(a, b);
  }

  _ensureMaskBuffer(byteSize) {
    const needed = Math.max(4096, (byteSize + 255) & ~255);
    if (this.scratch.maskBuf && this.maskBufBytes >= needed) return;
    const STORAGE_DST = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.STORAGE | globalThis.GPUBufferUsage.COPY_DST)
      : (0x80 | 0x08);
    if (this.scratch.maskBuf) this._untrackAndDestroy(this.scratch.maskBuf);
    this.scratch.maskBuf = this._createEmptyBuffer(needed, STORAGE_DST, 'mask_buf');
    this.maskBufBytes = needed;
    const vocab = this.header.config.vocab;
    this.maskDenseOp = {
      pipe: 'mask_logits_dense',
      bg: this._makeBindGroup('mask_logits_dense', this.dynUniforms.maskDense, [this.scratch.maskBuf, this.scratch.logits]),
      wgX: Math.ceil(vocab / 256),
      wgY: 1,
    };
    this.argmaxSparseOp = {
      pipe: 'argmax_sparse',
      bg: this._makeBindGroup('argmax_sparse', this.dynUniforms.argmaxSparse, [this.scratch.maskBuf, this.scratch.logits, this.scratch.argmax]),
      wgX: 1,
      wgY: 1,
    };
  }

  async loadGguf(arrayBuffer, onProgress = null, loadOpts = {}) {
    if (!this.device) await this.init();
    this._destroyModelBuffers();

    const u8 = toUint8Array(arrayBuffer);
    const header = parseGgufHeader(u8);
    this.header = header;

    const emb = header.tensorMap['token_embd.weight'];
    if (!emb) throw new Error('GGUF missing required token_embd.weight');
    const hasSeparateOut = Boolean(header.tensorMap['output.weight']);

    // Keep ONLY embedding rows on CPU for single-row lookup; release full file right after upload!
    this.embMeta = emb;
    const embCopy = new Uint8Array(emb.byteLength);
    embCopy.set(u8.subarray(emb.absOffset, emb.absOffset + emb.byteLength));
    this.embBytes = embCopy;

    const STORAGE_DST = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.STORAGE | globalThis.GPUBufferUsage.COPY_DST)
      : (0x80 | 0x08);
    const STORAGE_SRC = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.STORAGE | globalThis.GPUBufferUsage.COPY_SRC | globalThis.GPUBufferUsage.COPY_DST)
      : (0x80 | 0x04 | 0x08);
    const COPY_SRC_DST = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.COPY_SRC | globalThis.GPUBufferUsage.COPY_DST)
      : (0x04 | 0x08);
    const MAP_READ_DST = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.MAP_READ | globalThis.GPUBufferUsage.COPY_DST)
      : (0x01 | 0x08);

    const nTensors = header.tensors.length;
    for (let i = 0; i < nTensors; i++) {
      const t = header.tensors[i];
      if (t.absOffset + t.byteLength > u8.byteLength) {
        throw new Error(`GGUF tensor "${t.name}" exceeds file length`);
      }
      // Untied models never read token_embd.weight on GPU — saves 150-215 MiB VRAM!
      if (t.name === 'token_embd.weight' && hasSeparateOut) continue;
      const slice = u8.subarray(t.absOffset, t.absOffset + t.byteLength);
      this.weightBuffers[t.name] = {
        meta: t,
        buffer: this._createStorageBuffer(slice, 0, t.name),
      };
      this.weightBytes += t.byteLength;
      if (onProgress && (i % 24 === 0 || i === nTensors - 1)) {
        onProgress(Math.round(((i + 1) / nTensors) * 100), t.name);
      }
    }

    const { hidden, inter, layers, heads, kvHeads, headDim, vocab, maxSeq, rmsEps, ropeFreqBase, ropeInterleaved } = header.config;
    if ((headDim & 1) !== 0 || ((kvHeads * headDim) & 1) !== 0) {
      throw new Error(`FP16 packed KV cache requires even headDim (got ${headDim})`);
    }
    const kvDim = kvHeads * headDim;
    const requestedMaxSeq = (loadOpts && typeof loadOpts === 'object' && loadOpts.maxSeq) || this.opts.maxSeq || DEFAULT_MAX_SEQ;
    const clampedSeq = clampMaxSeq(maxSeq, requestedMaxSeq, kvDim, this._adapterMaxBufferBytes());
    const kvSizing = computeKvBytes(layers, clampedSeq, kvDim, 'f16');
    header.config.runtimeMaxSeq = clampedSeq;
    this.kvDimHalf = kvSizing.kvDimHalf;
    this.kvLayerBytes = kvSizing.kvLayerBytes;
    this.kvBytes = kvSizing.kvBytes;

    this.kvCaches = [];
    for (let l = 0; l < layers; l++) {
      this.kvCaches.push({
        k: this._createEmptyBuffer(this.kvLayerBytes, STORAGE_DST, `kv_k_${l}`),
        v: this._createEmptyBuffer(this.kvLayerBytes, STORAGE_DST, `kv_v_${l}`),
      });
    }

    const initialMaskBytes = Math.max(4096, Math.ceil(vocab / 32) * 4);
    const s = {
      x: this._createEmptyBuffer(hidden * 4, STORAGE_DST, 'x'),
      norm: this._createEmptyBuffer(hidden * 4, STORAGE_DST, 'norm'),
      q: this._createEmptyBuffer(hidden * 4, STORAGE_DST, 'q'),
      k: this._createEmptyBuffer(kvDim * 4, STORAGE_DST, 'k'),
      v: this._createEmptyBuffer(kvDim * 4, STORAGE_DST, 'v'),
      attn: this._createEmptyBuffer(hidden * 4, STORAGE_DST, 'attn'),
      proj: this._createEmptyBuffer(hidden * 4, STORAGE_DST, 'proj'),
      gate: this._createEmptyBuffer(inter * 4, STORAGE_DST, 'gate'),
      up: this._createEmptyBuffer(inter * 4, STORAGE_DST, 'up'),
      act: this._createEmptyBuffer(inter * 4, STORAGE_DST, 'act'),
      logits: this._createEmptyBuffer(vocab * 4, STORAGE_SRC, 'logits'),
      argmax: this._createEmptyBuffer(4, STORAGE_SRC, 'argmax'),
      maskBuf: this._createEmptyBuffer(initialMaskBytes, STORAGE_DST, 'mask_buf'),
      readbackArgmax: this._createEmptyBuffer(4, MAP_READ_DST, 'rb_argmax'),
      readbackLogits: this._createEmptyBuffer(vocab * 4, MAP_READ_DST, 'rb_logits'),
    };
    this.scratch = s;
    this.maskBufBytes = initialMaskBytes;

    // Pre-allocated staging buffers for batched prefill (ONE encoder + ONE submit per chunk).
    const align = Math.max(16, this.device.limits?.minUniformBufferOffsetAlignment || 256);
    this.uniAlign = align;
    this.prefillBatch = {
      x: this._createEmptyBuffer(PREFILL_CHUNK * hidden * 4, COPY_SRC_DST, 'batch_x'),
      ropeQ: this._createEmptyBuffer(PREFILL_CHUNK * align, COPY_SRC_DST, 'batch_rope_q'),
      ropeK: this._createEmptyBuffer(PREFILL_CHUNK * align, COPY_SRC_DST, 'batch_rope_k'),
      kvAppend: this._createEmptyBuffer(PREFILL_CHUNK * align, COPY_SRC_DST, 'batch_kv_append'),
      sdpa: this._createEmptyBuffer(PREFILL_CHUNK * align, COPY_SRC_DST, 'batch_sdpa'),
    };

    // Dynamic uniform buffers updated per token (or via aligned staging copies in prefill).
    this.dynUniforms = {
      ropeQ: this._createUniformBuffer(this._encodeRopeParams(heads, headDim, 0, ropeFreqBase), 'u_rope_q'),
      ropeK: this._createUniformBuffer(this._encodeRopeParams(kvHeads, headDim, 0, ropeFreqBase), 'u_rope_k'),
      kvAppend: this._createUniformBuffer(this._encodeU32(this.kvDimHalf, 0, clampedSeq, 0), 'u_kv_append'),
      sdpa: this._createUniformBuffer(this._encodeU32(heads, kvHeads, headDim, 1), 'u_sdpa'),
      maskDense: this._createUniformBuffer(this._encodeU32(vocab, Math.ceil(vocab / 32), 0, 0), 'u_mask_dense'),
      argmaxSparse: this._createUniformBuffer(this._encodeU32(0, vocab, 0, 0), 'u_argmax_sparse'),
    };

    const uNormHidden = this._createUniformBuffer(this._encodeNormParams(hidden, rmsEps), 'u_norm_h');
    const uBiasHidden = this._createUniformBuffer(this._encodeU32(hidden, 0), 'u_bias_h');
    const uBiasKv = this._createUniformBuffer(this._encodeU32(kvDim, 0), 'u_bias_kv');
    const uSwiglu = this._createUniformBuffer(this._encodeU32(inter, 0), 'u_swiglu');
    const uRes = this._createUniformBuffer(this._encodeU32(hidden, 0), 'u_res');
    const uArgmax = this._createUniformBuffer(this._encodeU32(vocab, 0), 'u_argmax');
    const ropePipe = ropeInterleaved ? 'rope_norm' : 'rope_neox';

    // Prebuild all per-layer GPUBindGroups ONCE (zero allocation churn during decode!).
    this.layerPlan = [];
    this._layerKvOps = [];
    const wgBiasH = Math.ceil(hidden / 256);
    const wgBiasKv = Math.ceil(kvDim / 256);
    const wgRopeQ = Math.ceil((heads * (headDim >> 1)) / 64);
    const wgRopeK = Math.ceil((kvHeads * (headDim >> 1)) / 64);
    const wgKv = Math.ceil(this.kvDimHalf / 256);
    const wgSwiglu = Math.ceil(inter / 256);
    const wgRes = Math.ceil(hidden / 256);

    for (let l = 0; l < layers; l++) {
      const p = `blk.${l}.`;
      const ops = [];
      ops.push({ pipe: 'rmsnorm', bg: this._makeBindGroup('rmsnorm', uNormHidden, [s.x, this.weightBuffers[`${p}attn_norm.weight`].buffer, s.norm]), wgX: 1, wgY: 1 });
      ops.push(this._buildGemvOp(this.weightBuffers[`${p}attn_q.weight`], s.norm, s.q, hidden, hidden));
      ops.push(this._buildGemvOp(this.weightBuffers[`${p}attn_k.weight`], s.norm, s.k, kvDim, hidden));
      ops.push(this._buildGemvOp(this.weightBuffers[`${p}attn_v.weight`], s.norm, s.v, kvDim, hidden));

      const qb = this.weightBuffers[`${p}attn_q.bias`];
      if (qb) ops.push({ pipe: 'add_bias', bg: this._makeBindGroup('add_bias', uBiasHidden, [qb.buffer, s.q]), wgX: wgBiasH, wgY: 1 });
      const kb = this.weightBuffers[`${p}attn_k.bias`];
      if (kb) ops.push({ pipe: 'add_bias', bg: this._makeBindGroup('add_bias', uBiasKv, [kb.buffer, s.k]), wgX: wgBiasKv, wgY: 1 });
      const vb = this.weightBuffers[`${p}attn_v.bias`];
      if (vb) ops.push({ pipe: 'add_bias', bg: this._makeBindGroup('add_bias', uBiasKv, [vb.buffer, s.v]), wgX: wgBiasKv, wgY: 1 });

      ops.push({ pipe: ropePipe, bg: this._makeBindGroup(ropePipe, this.dynUniforms.ropeQ, [s.q]), wgX: wgRopeQ, wgY: 1 });
      ops.push({ pipe: ropePipe, bg: this._makeBindGroup(ropePipe, this.dynUniforms.ropeK, [s.k]), wgX: wgRopeK, wgY: 1 });

      const kv = this.kvCaches[l];
      const kvAppendIdx = ops.length;
      ops.push({ pipe: 'kv_append', bg: this._makeBindGroup('kv_append', this.dynUniforms.kvAppend, [s.k, s.v, kv.k, kv.v]), wgX: wgKv, wgY: 1 });
      const sdpaIdx = ops.length;
      ops.push({ pipe: 'gqa_causal_sdpa', bg: this._makeBindGroup('gqa_causal_sdpa', this.dynUniforms.sdpa, [s.q, kv.k, kv.v, s.attn]), wgX: heads, wgY: 1 });
      this._layerKvOps.push({ kvAppendIdx, sdpaIdx });

      ops.push(this._buildGemvOp(this.weightBuffers[`${p}attn_output.weight`], s.attn, s.proj, hidden, hidden));
      ops.push({ pipe: 'residual_add', bg: this._makeBindGroup('residual_add', uRes, [s.proj, s.x]), wgX: wgRes, wgY: 1 });
      ops.push({ pipe: 'rmsnorm', bg: this._makeBindGroup('rmsnorm', uNormHidden, [s.x, this.weightBuffers[`${p}ffn_norm.weight`].buffer, s.norm]), wgX: 1, wgY: 1 });
      ops.push(this._buildGemvOp(this.weightBuffers[`${p}ffn_gate.weight`], s.norm, s.gate, inter, hidden));
      ops.push(this._buildGemvOp(this.weightBuffers[`${p}ffn_up.weight`], s.norm, s.up, inter, hidden));
      ops.push({ pipe: 'swiglu_mul', bg: this._makeBindGroup('swiglu_mul', uSwiglu, [s.gate, s.up, s.act]), wgX: wgSwiglu, wgY: 1 });
      ops.push(this._buildGemvOp(this.weightBuffers[`${p}ffn_down.weight`], s.act, s.proj, hidden, inter));
      ops.push({ pipe: 'residual_add', bg: this._makeBindGroup('residual_add', uRes, [s.proj, s.x]), wgX: wgRes, wgY: 1 });
      this.layerPlan.push(ops);
    }

    const lmHead = this.weightBuffers['output.weight'] || this.weightBuffers['token_embd.weight'];
    this.outPlan = [
      { pipe: 'rmsnorm', bg: this._makeBindGroup('rmsnorm', uNormHidden, [s.x, this.weightBuffers['output_norm.weight'].buffer, s.norm]), wgX: 1, wgY: 1 },
      this._buildGemvOp(lmHead, s.norm, s.logits, vocab, hidden),
    ];
    this.argmaxOp = { pipe: 'argmax', bg: this._makeBindGroup('argmax', uArgmax, [s.logits, s.argmax]), wgX: 1, wgY: 1 };
    this.maskDenseOp = { pipe: 'mask_logits_dense', bg: this._makeBindGroup('mask_logits_dense', this.dynUniforms.maskDense, [s.maskBuf, s.logits]), wgX: Math.ceil(vocab / 256), wgY: 1 };
    this.argmaxSparseOp = { pipe: 'argmax_sparse', bg: this._makeBindGroup('argmax_sparse', this.dynUniforms.argmaxSparse, [s.maskBuf, s.logits, s.argmax]), wgX: 1, wgY: 1 };

    this.kvPos = 0;
    this.recentTokens = [];
    return this.getInfo();
  }

  /**
   * Re-allocates only the FP16 packed KV buffers and rebuilds per-layer KV bind groups
   * without re-uploading model weight tensors. Resets KV position to 0.
   */
  setMaxSeq(maxSeq) {
    if (!this.header || !this.device) throw new Error('Model not loaded');
    const c = this.header.config;
    const kvDim = c.kvHeads * c.headDim;
    const clampedSeq = clampMaxSeq(c.maxSeq, maxSeq, kvDim, this._adapterMaxBufferBytes());
    const kvSizing = computeKvBytes(c.layers, clampedSeq, kvDim, 'f16');

    const STORAGE_DST = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.STORAGE | globalThis.GPUBufferUsage.COPY_DST)
      : (0x80 | 0x08);

    // Destroy ONLY previous KV buffers.
    for (let l = 0; l < this.kvCaches.length; l++) {
      this._untrackAndDestroy(this.kvCaches[l].k);
      this._untrackAndDestroy(this.kvCaches[l].v);
    }

    this.kvCaches = [];
    for (let l = 0; l < c.layers; l++) {
      this.kvCaches.push({
        k: this._createEmptyBuffer(kvSizing.kvLayerBytes, STORAGE_DST, `kv_k_${l}`),
        v: this._createEmptyBuffer(kvSizing.kvLayerBytes, STORAGE_DST, `kv_v_${l}`),
      });
    }

    const s = this.scratch;
    for (let l = 0; l < c.layers; l++) {
      const kv = this.kvCaches[l];
      const ops = this.layerPlan[l];
      const { kvAppendIdx, sdpaIdx } = this._layerKvOps[l];
      ops[kvAppendIdx].bg = this._makeBindGroup('kv_append', this.dynUniforms.kvAppend, [s.k, s.v, kv.k, kv.v]);
      ops[sdpaIdx].bg = this._makeBindGroup('gqa_causal_sdpa', this.dynUniforms.sdpa, [s.q, kv.k, kv.v, s.attn]);
    }

    c.runtimeMaxSeq = clampedSeq;
    this.kvDimHalf = kvSizing.kvDimHalf;
    this.kvLayerBytes = kvSizing.kvLayerBytes;
    this.kvBytes = kvSizing.kvBytes;
    this.kvPos = 0;
    this.recentTokens = [];
    return this.getInfo();
  }

  resetKv() {
    this.kvPos = 0;
    this.recentTokens = [];
  }

  _pushRecent(tid) {
    this.recentTokens.push(tid);
    if (this.recentTokens.length > 64) this.recentTokens.shift();
  }

  _encodeOpsIntoPass(pass, ops) {
    for (let i = 0; i < ops.length; i++) {
      const op = ops[i];
      pass.setPipeline(this.pipelines[op.pipe]);
      pass.setBindGroup(0, op.bg);
      pass.dispatchWorkgroups(op.wgX, op.wgY || 1);
    }
  }

  _prepareGpuMaskOps(samplerOpts) {
    const mask = samplerOpts?.allowedMask;
    if (!mask || !mask.kind || mask.kind === 0) return [this.argmaxOp];
    const vocab = this.header.config.vocab;

    if (mask.kind === 1) {
      const ids = mask.ids;
      if (!ids || ids.length === 0) return [this.argmaxOp];
      const u32 = ids instanceof Uint32Array ? ids : Uint32Array.from(ids);
      let hasValid = false;
      for (let i = 0; i < u32.length; i++) {
        if (u32[i] < vocab) { hasValid = true; break; }
      }
      if (!hasValid) return [this.argmaxOp];
      this._ensureMaskBuffer(u32.byteLength);
      this.device.queue.writeBuffer(this.scratch.maskBuf, 0, u32);
      this.device.queue.writeBuffer(this.dynUniforms.argmaxSparse, 0, this._encodeU32(u32.length, vocab, 0, 0));
      return [this.argmaxSparseOp];
    }

    if (mask.kind === 2) {
      const words = mask.words;
      if (!words || words.length === 0) return [this.argmaxOp];
      const u32 = words instanceof Uint32Array ? words : Uint32Array.from(words);
      const fullWords = vocab >>> 5;
      const tailBits = vocab & 31;
      const scanWords = Math.min(u32.length, fullWords);
      let hasValid = false;
      for (let w = 0; w < scanWords; w++) {
        if (u32[w] !== 0) { hasValid = true; break; }
      }
      if (!hasValid && tailBits > 0 && u32.length > fullWords) {
        const tailMask = (-1 >>> (32 - tailBits)) >>> 0;
        if ((u32[fullWords] & tailMask) !== 0) hasValid = true;
      }
      if (!hasValid) return [this.argmaxOp];
      this._ensureMaskBuffer(u32.byteLength);
      this.device.queue.writeBuffer(this.scratch.maskBuf, 0, u32);
      this.device.queue.writeBuffer(this.dynUniforms.maskDense, 0, this._encodeU32(vocab, u32.length, 0, 0));
      return [this.maskDenseOp, this.argmaxOp];
    }

    return [this.argmaxOp];
  }

  async _readSampledToken(enc, pass, samplerOpts) {
    const vocab = this.header.config.vocab;
    const temp = Number(samplerOpts.temperature ?? 0);
    const repPen = Number(samplerOpts.repeatPenalty ?? 1.0);
    const useFastArgmax = temp <= 0 && repPen <= 1.0;

    if (useFastArgmax) {
      const gpuOps = this._prepareGpuMaskOps(samplerOpts);
      this._encodeOpsIntoPass(pass, gpuOps);
      pass.end();
      enc.copyBufferToBuffer(this.scratch.argmax, 0, this.scratch.readbackArgmax, 0, 4);
      this.device.queue.submit([enc.finish()]);
      await this.scratch.readbackArgmax.mapAsync(globalThis.GPUMapMode ? globalThis.GPUMapMode.READ : 1);
      const id = new Uint32Array(this.scratch.readbackArgmax.getMappedRange())[0];
      this.scratch.readbackArgmax.unmap();
      return id;
    }

    pass.end();
    enc.copyBufferToBuffer(this.scratch.logits, 0, this.scratch.readbackLogits, 0, vocab * 4);
    this.device.queue.submit([enc.finish()]);
    await this.scratch.readbackLogits.mapAsync(globalThis.GPUMapMode ? globalThis.GPUMapMode.READ : 1);
    const logitsCopy = new Float32Array(this.scratch.readbackLogits.getMappedRange()).slice();
    this.scratch.readbackLogits.unmap();
    if (typeof samplerOpts.seed === 'number' && samplerOpts.seed >= 0) {
      this.rngBox.state = samplerOpts.seed | 0;
    }
    return sampleFromLogits(logitsCopy, this.recentTokens, samplerOpts, this.rngBox);
  }

  async _forwardOneToken(tokenId, needLogits = false, samplerOpts = {}) {
    if (!this.header || !this.device) throw new Error('Model not loaded');
    const cfg = this.header.config;
    const { hidden, heads, kvHeads, headDim, vocab, ropeFreqBase } = cfg;
    const maxSeq = cfg.runtimeMaxSeq;
    if (this.kvPos >= maxSeq) throw new Error(`KV cache full (${maxSeq})`);
    if (tokenId < 0 || tokenId >= vocab) throw new RangeError(`tokenId ${tokenId} out of bounds [0, ${vocab})`);

    const rowBytes = ggmlRowBytes(this.embMeta.ggmlType, hidden);
    const embRow = dequantRowByType(this.embBytes, this.embMeta.ggmlType, tokenId * rowBytes, hidden);
    this.device.queue.writeBuffer(this.scratch.x, 0, embRow);

    const pos = this.kvPos;
    this.device.queue.writeBuffer(this.dynUniforms.ropeQ, 0, this._encodeRopeParams(heads, headDim, pos, ropeFreqBase));
    this.device.queue.writeBuffer(this.dynUniforms.ropeK, 0, this._encodeRopeParams(kvHeads, headDim, pos, ropeFreqBase));
    this.device.queue.writeBuffer(this.dynUniforms.kvAppend, 0, this._encodeU32(this.kvDimHalf, pos, maxSeq, 0));
    this.device.queue.writeBuffer(this.dynUniforms.sdpa, 0, this._encodeU32(heads, kvHeads, headDim, pos + 1));

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let l = 0; l < this.layerPlan.length; l++) {
      this._encodeOpsIntoPass(pass, this.layerPlan[l]);
    }

    this.kvPos = pos + 1;
    this._pushRecent(tokenId);

    if (!needLogits) {
      pass.end();
      this.device.queue.submit([enc.finish()]);
      return -1;
    }

    this._encodeOpsIntoPass(pass, this.outPlan);
    return this._readSampledToken(enc, pass, samplerOpts);
  }

  /**
   * Batched prompt prefill: submits up to PREFILL_CHUNK tokens per GPUCommandEncoder
   * using aligned staging uniform buffers and embedding batch buffer (no overwrites
   * before submit), running outPlan/sampling only on the final token.
   */
  async prefill(tokenIds, samplerOpts = {}) {
    if (!this.header || !this.device) throw new Error('Model not loaded');
    if (!Array.isArray(tokenIds) && !ArrayBuffer.isView(tokenIds)) {
      throw new TypeError('tokenIds must be an array of integers');
    }
    const total = tokenIds.length;
    if (total === 0) throw new Error('tokenIds must be non-empty');
    if (total === 1) return this._forwardOneToken(tokenIds[0] | 0, true, samplerOpts);

    const cfg = this.header.config;
    const { hidden, heads, kvHeads, headDim, vocab, ropeFreqBase } = cfg;
    const maxSeq = cfg.runtimeMaxSeq;
    if (this.kvPos + total > maxSeq) {
      throw new Error(`KV cache full (${this.kvPos + total} > ${maxSeq})`);
    }

    const rowBytes = ggmlRowBytes(this.embMeta.ggmlType, hidden);
    const hiddenBytes = hidden * 4;
    const align = this.uniAlign;
    const batch = this.prefillBatch;

    for (let baseIdx = 0; baseIdx < total; baseIdx += PREFILL_CHUNK) {
      const chunkLen = Math.min(PREFILL_CHUNK, total - baseIdx);
      const isFinalChunk = (baseIdx + chunkLen) === total;

      // Pack embeddings + per-token uniforms at non-overlapping aligned offsets.
      const xCpu = new Float32Array(chunkLen * hidden);
      const ropeQCpu = new Uint8Array(chunkLen * align);
      const ropeKCpu = new Uint8Array(chunkLen * align);
      const kvCpu = new Uint8Array(chunkLen * align);
      const sdpaCpu = new Uint8Array(chunkLen * align);
      const dvRQ = new DataView(ropeQCpu.buffer);
      const dvRK = new DataView(ropeKCpu.buffer);
      const dvKv = new DataView(kvCpu.buffer);
      const dvSdpa = new DataView(sdpaCpu.buffer);

      const basePos = this.kvPos;
      for (let k = 0; k < chunkLen; k++) {
        const tid = tokenIds[baseIdx + k] | 0;
        if (tid < 0 || tid >= vocab) throw new RangeError(`tokenId ${tid} out of bounds [0, ${vocab})`);
        const embRow = dequantRowByType(this.embBytes, this.embMeta.ggmlType, tid * rowBytes, hidden);
        xCpu.set(embRow, k * hidden);

        const pos = basePos + k;
        const uoff = k * align;
        dvRQ.setUint32(uoff, heads >>> 0, true);
        dvRQ.setUint32(uoff + 4, headDim >>> 0, true);
        dvRQ.setUint32(uoff + 8, pos >>> 0, true);
        dvRQ.setFloat32(uoff + 12, ropeFreqBase, true);

        dvRK.setUint32(uoff, kvHeads >>> 0, true);
        dvRK.setUint32(uoff + 4, headDim >>> 0, true);
        dvRK.setUint32(uoff + 8, pos >>> 0, true);
        dvRK.setFloat32(uoff + 12, ropeFreqBase, true);

        dvKv.setUint32(uoff, this.kvDimHalf >>> 0, true);
        dvKv.setUint32(uoff + 4, pos >>> 0, true);
        dvKv.setUint32(uoff + 8, maxSeq >>> 0, true);
        dvKv.setUint32(uoff + 12, 0, true);

        dvSdpa.setUint32(uoff, heads >>> 0, true);
        dvSdpa.setUint32(uoff + 4, kvHeads >>> 0, true);
        dvSdpa.setUint32(uoff + 8, headDim >>> 0, true);
        dvSdpa.setUint32(uoff + 12, (pos + 1) >>> 0, true);

        this._pushRecent(tid);
      }

      this.device.queue.writeBuffer(batch.x, 0, xCpu);
      this.device.queue.writeBuffer(batch.ropeQ, 0, ropeQCpu);
      this.device.queue.writeBuffer(batch.ropeK, 0, ropeKCpu);
      this.device.queue.writeBuffer(batch.kvAppend, 0, kvCpu);
      this.device.queue.writeBuffer(batch.sdpa, 0, sdpaCpu);

      const enc = this.device.createCommandEncoder();
      for (let k = 0; k < chunkLen; k++) {
        const uoff = k * align;
        enc.copyBufferToBuffer(batch.x, k * hiddenBytes, this.scratch.x, 0, hiddenBytes);
        enc.copyBufferToBuffer(batch.ropeQ, uoff, this.dynUniforms.ropeQ, 0, 16);
        enc.copyBufferToBuffer(batch.ropeK, uoff, this.dynUniforms.ropeK, 0, 16);
        enc.copyBufferToBuffer(batch.kvAppend, uoff, this.dynUniforms.kvAppend, 0, 16);
        enc.copyBufferToBuffer(batch.sdpa, uoff, this.dynUniforms.sdpa, 0, 16);

        const pass = enc.beginComputePass();
        for (let l = 0; l < this.layerPlan.length; l++) {
          this._encodeOpsIntoPass(pass, this.layerPlan[l]);
        }

        const isVeryLast = isFinalChunk && k === chunkLen - 1;
        if (isVeryLast) {
          this._encodeOpsIntoPass(pass, this.outPlan);
          this.kvPos = basePos + chunkLen;
          return this._readSampledToken(enc, pass, samplerOpts);
        }
        pass.end();
      }

      this.kvPos = basePos + chunkLen;
      this.device.queue.submit([enc.finish()]);
    }

    return -1;
  }

  async step(tokenId, samplerOpts = {}) {
    return this._forwardOneToken(tokenId | 0, true, samplerOpts);
  }

  getInfo() {
    if (!this.header) {
      return {
        loaded: false,
        backend: 'webgpu',
        adapterName: this.adapterName,
        initialized: Boolean(this.device),
        kvDtype: 'f16',
        shaderCount: Object.keys(WGSL_SHADERS).length,
      };
    }
    const c = this.header.config;
    return {
      loaded: true,
      backend: 'webgpu',
      adapterName: this.adapterName,
      arch: c.arch,
      hasQkvBias: c.hasQkvBias,
      ropeInterleaved: c.ropeInterleaved,
      vocab: c.vocab,
      hidden: c.hidden,
      inter: c.inter,
      layers: c.layers,
      heads: c.heads,
      kvHeads: c.kvHeads,
      kv_heads: c.kvHeads,
      maxSeq: c.runtimeMaxSeq || c.maxSeq,
      max_seq: c.runtimeMaxSeq || c.maxSeq,
      modelMaxSeq: c.maxSeq,
      kvDtype: 'f16',
      kvBytes: this.kvBytes,
      kvSeqLen: this.kvPos,
      kv_seq_len: this.kvPos,
      weightBytes: this.weightBytes,
      weight_bytes: this.weightBytes,
      total_bytes: this.weightBytes + (this.embBytes?.byteLength || 0) + this.kvBytes,
      quant_mode: 5,
      quantTypes: this.header.quantTypes,
      gpuBuffers: this.allBuffers.length,
      has_tokenizer: false,
      has_gguf_vocab: Boolean(this.header.vocab),
      hasKvSnapshot: false,
      shaderCount: Object.keys(WGSL_SHADERS).length,
    };
  }

  dispose() {
    this._destroyModelBuffers();
    try { this.device?.destroy?.(); } catch { /* ignore */ }
    this.device = null;
    this.adapter = null;
    this.pipelines = Object.create(null);
    this.header = null;
    this.disposed = true;
  }
}
