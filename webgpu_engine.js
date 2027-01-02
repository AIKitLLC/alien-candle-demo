// web/webgpu_engine.js -- Zero-dep WebGPU WGSL inference engine for alien-candle.
//
// Features:
//   - 19 WGSL compute shaders (all 7 GEMVs coalesced 16 threads/row, tiled parallel GQA SDPA,
//     NeoX & interleaved RoPE, RMSNorm, SwiGLU, bias add, residual add, FP16 packed KV append,
//     argmax, dense logit mask, sparse argmax)
//   - Full GGML quant support: F32 (0), F16 (1), Q4_0 (2), Q4_1 (3), Q8_0 (8), Q4_K (12), Q6_K (14)
//   - FP16 packed KV cache (Core WGSL 1.0 pack2x16float/unpack2x16float, 2x VRAM savings)
//   - Configurable maxSeq (2048..131072, default 8192) with zero-reupload setMaxSeq()
//   - Batched prefill submission (PREFILL_CHUNK = 16) with packed staging records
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
    // Move the leading one to bit ten in one shift. Preserve signed zero.
    const shift = Math.clz32(mant) - 21;
    out = mant === 0 ? sign : sign | ((113 - shift) << 23) | (((mant << shift) & 1023) << 13);
  } else {
    out = sign | ((exp === 31 ? 255 : exp + 112) << 23) | (mant << 13);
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
  return (u8[off] << 24) >> 24;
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
  return dequantF16Into(input, off, count);
}

function dequantF16Into(input, off, count, target) {
  const u8 = toUint8Array(input);
  const avail = Math.max(0, Math.floor((u8.byteLength - off) / 2));
  const n = count === undefined ? avail : count;
  if (n < 0 || off < 0 || off + n * 2 > u8.byteLength) {
    throw new RangeError(`dequantF16 out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = target ?? new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = f16ToF32(readU16LE(u8, off + (i << 1)));
  }
  return out;
}

export function dequantQ4_0(input, off = 0, count = undefined) {
  return dequantQ4_0Into(input, off, count);
}

function dequantQ4_0Into(input, off, count, target) {
  const u8 = toUint8Array(input);
  const availBlocks = Math.max(0, Math.floor((u8.byteLength - off) / 18));
  const n = count === undefined ? availBlocks * 32 : count;
  if (n < 0 || n % 32 !== 0) throw new RangeError(`dequantQ4_0 count (${n}) must be a multiple of 32`);
  const nb = n >>> 5;
  if (off < 0 || off + nb * 18 > u8.byteLength) {
    throw new RangeError(`dequantQ4_0 out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = target ?? new Float32Array(n);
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
  return dequantQ4_1Into(input, off, count);
}

function dequantQ4_1Into(input, off, count, target) {
  const u8 = toUint8Array(input);
  const availBlocks = Math.max(0, Math.floor((u8.byteLength - off) / 20));
  const n = count === undefined ? availBlocks * 32 : count;
  if (n < 0 || n % 32 !== 0) throw new RangeError(`dequantQ4_1 count (${n}) must be a multiple of 32`);
  const nb = n >>> 5;
  if (off < 0 || off + nb * 20 > u8.byteLength) {
    throw new RangeError(`dequantQ4_1 out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = target ?? new Float32Array(n);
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
  return dequantQ8_0Into(input, off, count);
}

function dequantQ8_0Into(input, off, count, target) {
  const u8 = toUint8Array(input);
  const availBlocks = Math.max(0, Math.floor((u8.byteLength - off) / 34));
  const n = count === undefined ? availBlocks * 32 : count;
  if (n < 0 || n % 32 !== 0) throw new RangeError(`dequantQ8_0 count (${n}) must be a multiple of 32`);
  const nb = n >>> 5;
  if (off < 0 || off + nb * 34 > u8.byteLength) {
    throw new RangeError(`dequantQ8_0 out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = target ?? new Float32Array(n);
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

// Both nibbles share one byte stream, with separate scale and minimum.
function decodeQ4Group(u8, q, out, y, scales, mins, d, dmin) {
  const d1 = d * (scales & 63);
  const d2 = d * ((scales >>> 8) & 63);
  const m1 = dmin * (mins & 63);
  const m2 = dmin * ((mins >>> 8) & 63);
  for (let i = 0; i < 32; i += 2) {
    const lo = u8[q + i];
    const hi = u8[q + i + 1];
    out[y + i] = d1 * (lo & 15) - m1;
    out[y + i + 1] = d1 * (hi & 15) - m1;
    out[y + i + 32] = d2 * (lo >>> 4) - m2;
    out[y + i + 33] = d2 * (hi >>> 4) - m2;
  }
}

export function dequantQ4_K(input, off = 0, count = undefined) {
  return dequantQ4_KInto(input, off, count);
}

function dequantQ4_KInto(input, off, count, target) {
  const u8 = toUint8Array(input);
  const availBlocks = Math.max(0, Math.floor((u8.byteLength - off) / 144));
  const n = count === undefined ? availBlocks * 256 : count;
  if (n < 0 || n % 256 !== 0) throw new RangeError(`dequantQ4_K count (${n}) must be a multiple of 256`);
  const nb = n >>> 8;
  if (off < 0 || off + nb * 144 > u8.byteLength) {
    throw new RangeError(`dequantQ4_K out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = target ?? new Float32Array(n);
  for (let b = 0; b < nb; b++) {
    const boff = off + b * 144;
    const d = f16ToF32(readU16LE(u8, boff));
    const dmin = f16ToF32(readU16LE(u8, boff + 2));
    // Each of the first two groups shares its high scale/min bits
    // with the group two slots later. Extract two bytes in parallel.
    for (let g = 0; g < 2; g++) {
      const sc = readU16LE(u8, boff + 4 + 2 * g);
      const mn = readU16LE(u8, boff + 8 + 2 * g);
      const pair = readU16LE(u8, boff + 12 + 2 * g);
      const q = boff + 16 + 32 * g;
      const y = (b << 8) + 64 * g;
      decodeQ4Group(u8, q, out, y, sc, mn, d, dmin);
      const scHi = (pair & 0x0f0f) | ((sc >>> 2) & 0x3030);
      const mnHi = ((pair >>> 4) & 0x0f0f) | ((mn >>> 2) & 0x3030);
      decodeQ4Group(u8, q + 64, out, y + 128, scHi, mnHi, d, dmin);
    }
  }
  return out;
}

// Four signed scales cover sixteen lanes apiece. Decode the low and
// high bit planes once per lane, keeping the four scales loop-invariant.
function decodeQ6Group(u8, low, high, scale, d, out, y) {
  const d1 = d * readI8(u8, scale);
  const d2 = d * readI8(u8, scale + 2);
  const d3 = d * readI8(u8, scale + 4);
  const d4 = d * readI8(u8, scale + 6);
  for (let j = 0; j < 16; j++) {
    const a = u8[low + j];
    const b = u8[low + j + 32];
    const h = u8[high + j];
    out[y + j] = d1 * (((a & 15) | ((h & 3) << 4)) - 32);
    out[y + j + 32] = d2 * (((b & 15) | ((h & 12) << 2)) - 32);
    out[y + j + 64] = d3 * (((a >>> 4) | (h & 48)) - 32);
    out[y + j + 96] = d4 * (((b >>> 4) | ((h & 192) >>> 2)) - 32);
  }
}

export function dequantQ6_K(input, off = 0, count = undefined) {
  return dequantQ6_KInto(input, off, count);
}

function dequantQ6_KInto(input, off, count, target) {
  const u8 = toUint8Array(input);
  const availBlocks = Math.max(0, Math.floor((u8.byteLength - off) / 210));
  const n = count === undefined ? availBlocks * 256 : count;
  if (n < 0 || n % 256 !== 0) throw new RangeError(`dequantQ6_K count (${n}) must be a multiple of 256`);
  const nb = n >>> 8;
  if (off < 0 || off + nb * 210 > u8.byteLength) {
    throw new RangeError(`dequantQ6_K out of bounds (off=${off}, count=${n}, len=${u8.byteLength})`);
  }
  const out = target ?? new Float32Array(n);
  for (let b = 0; b < nb; b++) {
    const boff = off + b * 210;
    const d = f16ToF32(readU16LE(u8, boff + 208));
    for (let g = 0; g < 4; g++) {
      const half = g >>> 1;
      const lane = (g & 1) << 4;
      const low = boff + half * 64 + lane;
      const high = boff + 128 + half * 32 + lane;
      const scale = boff + 192 + half * 8 + (g & 1);
      const y = (b << 8) + half * 128 + lane;
      decodeQ6Group(u8, low, high, scale, d, out, y);
    }
  }
  return out;
}

// ---- Pure JS GGUF v2/v3 Parser (llama & qwen2 + qkv_bias + tokenizer metadata) ----

const GGUF_VALUE_BYTES = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];

// GPT-style byte encodings use mostly short one- and two-byte UTF-8.
// Decode into a reused character buffer. Leave BOM handling, malformed
// sequences and all longer encodings to the standard decoder.
function shortGgufString(u8, pos, end, chars) {
  let n = 0;
  while (pos < end) {
    let c = u8[pos++];
    if (c >= 128) {
      if (c < 194 || c > 223 || pos === end) return null;
      const next = u8[pos++];
      if ((next & 192) !== 128) return null;
      c = ((c & 31) << 6) | (next & 63);
    }
    chars[n++] = c;
  }
  return stringFromUnits(chars, n);
}

function stringFromUnits(c, n) {
  // Fixed arity avoids a temporary slice and the spread iterator per token.
  switch (n) {
    case 0: return String.fromCharCode();
    case 1: return String.fromCharCode(c[0]);
    case 2: return String.fromCharCode(c[0], c[1]);
    case 3: return String.fromCharCode(c[0], c[1], c[2]);
    case 4: return String.fromCharCode(c[0], c[1], c[2], c[3]);
    case 5: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4]);
    case 6: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5]);
    case 7: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5], c[6]);
    case 8: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    case 9: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]);
    case 10: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9]);
    case 11: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10]);
    case 12: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11]);
    case 13: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12]);
    case 14: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13]);
    case 15: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13], c[14]);
    case 16: return String.fromCharCode(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]);
  }
}

// The public parser returns Numbers. Combining two exact 32-bit words
// rounds once, like Number(getBigUint64()), without an intermediate BigInt.
function ggufU64(dv, pos) {
  return dv.getUint32(pos, true) + dv.getUint32(pos + 4, true) * 4294967296;
}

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
  const tensorCount = ggufU64(dv, 8);
  const kvCount = ggufU64(dv, 16);
  if (tensorCount > 100000 || kvCount > 100000) {
    throw new Error('GGUF header counts exceed safety bounds');
  }

  let off = 24;
  const ensure = (n) => {
    if (off + n > u8.byteLength) throw new Error(`GGUF EOF at offset ${off} (need ${n} bytes)`);
  };
  const chars = new Uint16Array(16);
  const readStr = () => {
    ensure(8);
    const n = ggufU64(dv, off);
    off += 8;
    if (n > u8.byteLength - off) throw new Error(`GGUF string EOF (len=${n})`);
    const start = off;
    off += n;
    const text = n <= 16 ? shortGgufString(u8, start, off, chars) : null;
    return text ?? dec.decode(u8.subarray(start, off));
  };
  const readArray = (key) => {
    ensure(12);
    const et = dv.getUint32(off, true);
    const n = ggufU64(dv, off + 4);
    off += 12;
    if (et === 8) {
      // Each string has an eight-byte length. Reject impossible counts
      // before allocating the result, including for nested string arrays.
      ensure(n * 8);
      const arr = new Array(n);
      for (let i = 0; i < n; i++) arr[i] = readStr();
      return arr;
    }
    if (key === 'tokenizer.ggml.token_type' && (et === 4 || et === 5) && n <= 300000) {
      ensure(n * 4);
      const arr = new Int32Array(n);
      if (LITTLE_ENDIAN) {
        // Copy bytes even for unaligned inputs. Never alias a model buffer.
        new Uint8Array(arr.buffer).set(u8.subarray(off, off + n * 4));
      } else {
        for (let i = 0; i < n; i++) arr[i] = dv.getInt32(off + i * 4, true);
      }
      off += n * 4;
      return arr;
    }
    const width = GGUF_VALUE_BYTES[et];
    if (n > 2048 && width) {
      ensure(n * width);
      off += n * width;
      return null;
    }
    if (et === 9) ensure(n * 12);
    const arr = new Array(n);
    for (let i = 0; i < n; i++) arr[i] = readVal(et);
    return arr;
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
      case 9: return readArray(key);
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

  const readTensor = () => {
    const name = readStr();
    ensure(4);
    const nDims = dv.getUint32(off, true);
    off += 4;
    if (nDims === 0 || nDims > 4) throw new Error(`Invalid tensor nDims=${nDims} for ${name}`);
    const dims = new Array(nDims);
    for (let d = 0; d < nDims; d++) {
      ensure(8);
      dims[d] = ggufU64(dv, off);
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
    const offset = ggufU64(dv, off + 4);
    off += 12;
    const typeName = GGML_TYPE_NAMES[ggmlType];
    if (!typeName) {
      throw new Error(`Unsupported GGML tensor type ${ggmlType} for tensor "${name}"`);
    }
    const isBias = name.endsWith('.bias');
    const isNorm = name.endsWith('_norm.weight');
    if ((isBias || isNorm) && nDims > 1 && dims[1] !== 1) {
      throw new Error(`Invalid non-unit dim[1]=${dims[1]} for 1D tensor "${name}"`);
    }
    const cols = dims[0];
    const rows = nDims > 1 ? dims[1] : 1;
    const byteLength = ggmlRowBytes(ggmlType, cols) * rows;
    return {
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
  };

  const rawTensors = new Array(tensorCount);
  let hasQkvBias = false;
  const quantSet = new Set();
  for (let i = 0; i < tensorCount; i++) {
    const tensor = readTensor();
    rawTensors[i] = tensor;
    quantSet.add(tensor.typeName);
    const name = tensor.name;
    if (name.endsWith('attn_q.bias') || name.endsWith('attn_k.bias') || name.endsWith('attn_v.bias')) {
      hasQkvBias = true;
    }
  }

  const dataOffset = Math.ceil(off / alignment) * alignment;
  const tensorMap = Object.create(null);
  for (const t of rawTensors) {
    t.absOffset = dataOffset + t.offset;
    tensorMap[t.name] = t;
  }

  const { config, vocab } = ggufModelInfo(meta, tensorMap, hasQkvBias);
  return {
    version,
    arch: config.arch,
    alignment,
    dataOffset,
    meta,
    config,
    hasQkvBias,
    tensors: rawTensors,
    tensorMap,
    quantTypes: Array.from(quantSet),
    vocab,
  };
}

function ggufModelInfo(meta, tensorMap, hasQkvBias) {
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
    vocab: tokens ? ggufVocabulary(meta, tokens, arch) : null,
  };
}

function ggufVocabulary(meta, tokens, arch) {
  const merges = Array.isArray(meta['tokenizer.ggml.merges']) ? meta['tokenizer.ggml.merges'] : null;
  const tokenTypes = meta['tokenizer.ggml.token_type'] instanceof Int32Array
    ? meta['tokenizer.ggml.token_type']
    : (Array.isArray(meta['tokenizer.ggml.token_type']) ? Int32Array.from(meta['tokenizer.ggml.token_type']) : null);
  return {
    tokens,
    merges,
    tokenTypes,
    bosId: typeof meta['tokenizer.ggml.bos_token_id'] === 'number' ? meta['tokenizer.ggml.bos_token_id'] : -1,
    eosId: typeof meta['tokenizer.ggml.eos_token_id'] === 'number' ? meta['tokenizer.ggml.eos_token_id'] : -1,
    addBos: typeof meta['tokenizer.ggml.add_bos_token'] === 'boolean' ? meta['tokenizer.ggml.add_bos_token'] : null,
    modelType: typeof meta['tokenizer.ggml.model'] === 'string' ? meta['tokenizer.ggml.model'] : arch,
    chatTemplate: typeof meta['tokenizer.chat_template'] === 'string' ? meta['tokenizer.chat_template'] : null,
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
const WGSL_GEMV_ROW = /* wgsl */ `
  let slot = wg_idx * 4u + sub_row;
  let valid = slot < params.rows;
  let row = slot;`;

// A compact output projection keeps the same arithmetic and reduction
// order as its full GEMV. Only the input row lookup changes.
function indexedGemvSource(pipe) {
  const indexed = WGSL_GEMV_ROW.replace('let row = slot;', 'let row = ids[min(slot, params.rows - 1u)];');
  return '@group(0) @binding(4) var<storage, read> ids: array<u32>;\n' +
    WGSL_SHADERS[pipe].replace(WGSL_GEMV_ROW, indexed);
}

// Keep the original reduction tree. Only the owning lane touches this
// output row, so bias and residual addition need no second dispatch.
function gemvReduction(store) {
  return /* wgsl */ `
  partials[tid] = acc;
  workgroupBarrier();
  if (lane < 8u) { partials[tid] = partials[tid] + partials[tid + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { partials[tid] = partials[tid] + partials[tid + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { partials[tid] = partials[tid] + partials[tid + 2u]; }
  workgroupBarrier();
  if (lane == 0u && valid) {
    let sum = partials[tid] + partials[tid + 1u];
    out[slot] = ${store};
  }
`;
}

const WGSL_GEMV_REDUCE = gemvReduction('sum');

function projectionSource(pipe, mode) {
  const bias = mode === 'bias';
  const binding = bias ? '@group(0) @binding(4) var<storage, read> bias: array<f32>;\n' : '';
  const reduction = gemvReduction(bias ? 'sum + bias[slot]' : 'out[slot] + sum');
  return binding + WGSL_SHADERS[pipe].replace(WGSL_GEMV_REDUCE, reduction);
}

// Fast multi-row-per-thread (8 lanes/row, workgroup_size 64) core-1.0 WGSL GEMV
// kernels for quantized matrices. Reads aligned 32-bit weight words and reuses
// vec4<f32> activation loads across 2 rows (rows < 8192) or 4 rows (rows >= 8192)
// to reach ~860-902 GB/s on RTX 5080 (up to 4.0x faster than 1-byte loads).
// Exported WGSL_SHADERS remain unchanged (4 rows/wg) for direct callers.
// Use 8-lane word loads (1 row/thread) for 1024..2047-row K/V projections on
// Q4_0/Q4_1/Q4_K/Q6_K (1.17x-1.25x cold on RTX 5080); keep base 4-rows/wg for
// Q8_0 below 2048 rows and all matrices under 1024 rows.
function fastGemvRowsPerThread(pipe, rows, cols) {
  if (rows < 1024 || cols <= 0) return 0;
  if (pipe === 'gemv_q4_0' || pipe === 'gemv_q8_0') {
    if ((cols & 63) !== 0) return 0;
  } else if (pipe === 'gemv_q4_1') {
    if ((cols & 31) !== 0) return 0;
  } else if (pipe === 'gemv_q4_k' || pipe === 'gemv_q6_k') {
    if ((cols & 255) !== 0) return 0;
  } else {
    return 0;
  }
  if (rows < 2048) return pipe === 'gemv_q8_0' ? 0 : 1;
  return rows >= 8192 ? 4 : 2;
}

function rmsnormVec4Source() {
  return /* wgsl */ `
struct Params { n: u32, eps: f32, pad0: u32, pad1: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;
var<workgroup> shared_sum: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let n4 = params.n >> 2u;
  var acc: f32 = 0.0;
  var i = tid;
  while (i < n4) { let v = x[i]; acc = acc + dot(v, v); i = i + 256u; }
  shared_sum[tid] = acc;
  workgroupBarrier();
  if (tid < 128u) { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 128u]; } workgroupBarrier();
  if (tid < 64u)  { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 64u];  } workgroupBarrier();
  if (tid < 32u)  { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 32u];  } workgroupBarrier();
  if (tid < 16u)  { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 16u];  } workgroupBarrier();
  if (tid < 8u)   { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 8u];   } workgroupBarrier();
  if (tid < 4u)   { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 4u];   } workgroupBarrier();
  if (tid < 2u)   { shared_sum[tid] = shared_sum[tid] + shared_sum[tid + 2u];   } workgroupBarrier();
  let inv_rms = inverseSqrt((shared_sum[0] + shared_sum[1]) / f32(params.n) + params.eps);
  i = tid;
  while (i < n4) { out[i] = x[i] * inv_rms * weight[i]; i = i + 256u; }
}`;
}

function fusedSwigluQ4_0Source(rowsPerThread) {
  const rList = Array.from({ length: rowsPerThread }, (_, r) => r);
  return /* wgsl */ `
struct Params { rows: u32, cols: u32, wg_x: u32, pad0: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_gate: array<u32>;
@group(0) @binding(3) var<storage, read> w_up: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> pg: array<f32, 64>;
var<workgroup> pu: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x; let sub_row = tid >> 3u; let lane = tid & 7u;
  let row0 = ((wgid.y * params.wg_x + wgid.x) * 8u + sub_row) * ${rowsPerThread}u;
  let np = params.cols >> 6u; let row_wi = np * 9u; let m = 0x0f0f0f0fu;
  ${rList.map(r => `let v${r} = row0 + ${r}u < params.rows; var g${r}: f32 = 0.0; var u${r}: f32 = 0.0;`).join(' ')}
  var p = lane;
  while (p < np) {
    let xb = p << 4u;
    let x0 = x[xb]; let x1 = x[xb+1u]; let x2 = x[xb+2u]; let x3 = x[xb+3u];
    let x4 = x[xb+4u]; let x5 = x[xb+5u]; let x6 = x[xb+6u]; let x7 = x[xb+7u];
    let sv0 = (x0+x1)+(x2+x3)+(x4+x5)+(x6+x7); let sx0 = sv0.x+sv0.y+sv0.z+sv0.w;
    let y0 = x[xb+8u]; let y1 = x[xb+9u]; let y2 = x[xb+10u]; let y3 = x[xb+11u];
    let y4 = x[xb+12u]; let y5 = x[xb+13u]; let y6 = x[xb+14u]; let y7 = x[xb+15u];
    let sv1 = (y0+y1)+(y2+y3)+(y4+y5)+(y6+y7); let sx1 = sv1.x+sv1.y+sv1.z+sv1.w;
    ${rList.map(r => `if (v${r}) {
      let wi = (row0 + ${r}u) * row_wi + p * 9u;
      {
        let w0=w_gate[wi];let w1=w_gate[wi+1u];let w2=w_gate[wi+2u];let w3=w_gate[wi+3u];let w4=w_gate[wi+4u];let w5=w_gate[wi+5u];let w6=w_gate[wi+6u];let w7=w_gate[wi+7u];let w8=w_gate[wi+8u];
        let d0=unpack2x16float(w0).x;let d1=unpack2x16float(w4>>16u).x;
        let q0=(w0>>16u)|(w1<<16u);let q1=(w1>>16u)|(w2<<16u);let q2=(w2>>16u)|(w3<<16u);let q3=(w3>>16u)|(w4<<16u);
        let sq0=dot(unpack4x8unorm(q0&m),x0)+dot(unpack4x8unorm((q0>>4u)&m),x4)+dot(unpack4x8unorm(q1&m),x1)+dot(unpack4x8unorm((q1>>4u)&m),x5)+dot(unpack4x8unorm(q2&m),x2)+dot(unpack4x8unorm((q2>>4u)&m),x6)+dot(unpack4x8unorm(q3&m),x3)+dot(unpack4x8unorm((q3>>4u)&m),x7);
        let sq1=dot(unpack4x8unorm(w5&m),y0)+dot(unpack4x8unorm((w5>>4u)&m),y4)+dot(unpack4x8unorm(w6&m),y1)+dot(unpack4x8unorm((w6>>4u)&m),y5)+dot(unpack4x8unorm(w7&m),y2)+dot(unpack4x8unorm((w7>>4u)&m),y6)+dot(unpack4x8unorm(w8&m),y3)+dot(unpack4x8unorm((w8>>4u)&m),y7);
        g${r} = g${r} + d0*(sq0*255.0-8.0*sx0)+d1*(sq1*255.0-8.0*sx1);
      }
      {
        let w0=w_up[wi];let w1=w_up[wi+1u];let w2=w_up[wi+2u];let w3=w_up[wi+3u];let w4=w_up[wi+4u];let w5=w_up[wi+5u];let w6=w_up[wi+6u];let w7=w_up[wi+7u];let w8=w_up[wi+8u];
        let d0=unpack2x16float(w0).x;let d1=unpack2x16float(w4>>16u).x;
        let q0=(w0>>16u)|(w1<<16u);let q1=(w1>>16u)|(w2<<16u);let q2=(w2>>16u)|(w3<<16u);let q3=(w3>>16u)|(w4<<16u);
        let sq0=dot(unpack4x8unorm(q0&m),x0)+dot(unpack4x8unorm((q0>>4u)&m),x4)+dot(unpack4x8unorm(q1&m),x1)+dot(unpack4x8unorm((q1>>4u)&m),x5)+dot(unpack4x8unorm(q2&m),x2)+dot(unpack4x8unorm((q2>>4u)&m),x6)+dot(unpack4x8unorm(q3&m),x3)+dot(unpack4x8unorm((q3>>4u)&m),x7);
        let sq1=dot(unpack4x8unorm(w5&m),y0)+dot(unpack4x8unorm((w5>>4u)&m),y4)+dot(unpack4x8unorm(w6&m),y1)+dot(unpack4x8unorm((w6>>4u)&m),y5)+dot(unpack4x8unorm(w7&m),y2)+dot(unpack4x8unorm((w7>>4u)&m),y6)+dot(unpack4x8unorm(w8&m),y3)+dot(unpack4x8unorm((w8>>4u)&m),y7);
        u${r} = u${r} + d0*(sq0*255.0-8.0*sx0)+d1*(sq1*255.0-8.0*sx1);
      }
    }`).join('\n    ')}
    p = p + 8u;
  }
  ${rList.map(r => `  pg[tid] = g${r}; pu[tid] = u${r};
  workgroupBarrier();
  if (lane < 4u) { pg[tid] = pg[tid] + pg[tid + 4u]; pu[tid] = pu[tid] + pu[tid + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { pg[tid] = pg[tid] + pg[tid + 2u]; pu[tid] = pu[tid] + pu[tid + 2u]; }
  workgroupBarrier();
  if (lane == 0u && v${r}) {
    let gv = pg[tid] + pg[tid + 1u];
    let uv = pu[tid] + pu[tid + 1u];
    out[row0 + ${r}u] = (gv / (1.0 + exp(-gv))) * uv;
  }${r + 1 < rowsPerThread ? '\n  workgroupBarrier();' : ''}`).join('\n')}
}`;
}

function calcFastGemvDispatch(rows, rowsPerThread) {
  const nWg = Math.ceil(rows / (8 * rowsPerThread));
  const wgX = Math.min(nWg, 65535);
  const wgY = Math.ceil(nWg / wgX);
  return { wgX, wgY };
}

function fastGemvPipeName(base, rowsPerThread, mode = '') {
  return `${base}_f${rowsPerThread}${mode ? '_' + mode : ''}`;
}

function fastGemvReduction(rowsPerThread, mode) {
  const store = mode === 'bias' ? 'sum + bias[slot]' : mode === 'residual' ? 'out[slot] + sum' : 'sum';
  const blocks = [];
  for (let r = 0; r < rowsPerThread; r++) {
    blocks.push(`  partials[tid] = acc${r};
  workgroupBarrier();
  if (lane < 4u) { partials[tid] = partials[tid] + partials[tid + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { partials[tid] = partials[tid] + partials[tid + 2u]; }
  workgroupBarrier();
  if (lane == 0u && v${r}) {
    let slot = row0 + ${r}u;
    let sum = partials[tid] + partials[tid + 1u];
    out[slot] = ${store};
  }${r + 1 < rowsPerThread ? '\n  workgroupBarrier();' : ''}`);
  }
  return blocks.join('\n');
}

function fastGemvSource(base, rowsPerThread, mode = '') {
  const binding = mode === 'bias' ? '@group(0) @binding(4) var<storage, read> bias: array<f32>;\n' : '';
  const hdr = `${binding}struct Params {
  rows: u32,
  cols: u32,
  wg_x: u32,
  pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> partials: array<f32, 64>;
`;
  const rList = Array.from({ length: rowsPerThread }, (_, r) => r);
  const vDecls = rList.map(r => `let v${r} = row0 + ${r}u < params.rows;`).join(' ');
  const accDecls = rList.map(r => `var acc${r}: f32 = 0.0;`).join(' ');
  const red = fastGemvReduction(rowsPerThread, mode);

  if (base === 'gemv_q4_0') {
    const rowCalls = rList.map(r => `    if (v${r}) {
      let wi = (row0 + ${r}u) * row_wi + p * 9u;
      let w0 = w_bytes[wi]; let w1 = w_bytes[wi+1u]; let w2 = w_bytes[wi+2u];
      let w3 = w_bytes[wi+3u]; let w4 = w_bytes[wi+4u]; let w5 = w_bytes[wi+5u];
      let w6 = w_bytes[wi+6u]; let w7 = w_bytes[wi+7u]; let w8 = w_bytes[wi+8u];
      let d0 = unpack2x16float(w0).x;
      let d1 = unpack2x16float(w4 >> 16u).x;
      let q00 = (w0 >> 16u) | (w1 << 16u); let q01 = (w1 >> 16u) | (w2 << 16u);
      let q02 = (w2 >> 16u) | (w3 << 16u); let q03 = (w3 >> 16u) | (w4 << 16u);
      let sq0 = dot(unpack4x8unorm(q00 & m), x0) + dot(unpack4x8unorm((q00 >> 4u) & m), x4)
              + dot(unpack4x8unorm(q01 & m), x1) + dot(unpack4x8unorm((q01 >> 4u) & m), x5)
              + dot(unpack4x8unorm(q02 & m), x2) + dot(unpack4x8unorm((q02 >> 4u) & m), x6)
              + dot(unpack4x8unorm(q03 & m), x3) + dot(unpack4x8unorm((q03 >> 4u) & m), x7);
      let sq1 = dot(unpack4x8unorm(w5 & m), y0) + dot(unpack4x8unorm((w5 >> 4u) & m), y4)
              + dot(unpack4x8unorm(w6 & m), y1) + dot(unpack4x8unorm((w6 >> 4u) & m), y5)
              + dot(unpack4x8unorm(w7 & m), y2) + dot(unpack4x8unorm((w7 >> 4u) & m), y6)
              + dot(unpack4x8unorm(w8 & m), y3) + dot(unpack4x8unorm((w8 >> 4u) & m), y7);
      acc${r} = acc${r} + d0 * (sq0 * 255.0 - 8.0 * sx0) + d1 * (sq1 * 255.0 - 8.0 * sx1);
    }`).join('\n');
    return hdr + /* wgsl */ `
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 3u;
  let lane = tid & 7u;
  let row0 = ((wgid.y * params.wg_x + wgid.x) * 8u + sub_row) * ${rowsPerThread}u;
  let np = params.cols >> 6u;
  let row_wi = np * 9u;
  ${vDecls}
  ${accDecls}
  let m = 0x0f0f0f0fu;
  var p = lane;
  while (p < np) {
    let xb = p << 4u;
    let x0 = x[xb]; let x1 = x[xb+1u]; let x2 = x[xb+2u]; let x3 = x[xb+3u];
    let x4 = x[xb+4u]; let x5 = x[xb+5u]; let x6 = x[xb+6u]; let x7 = x[xb+7u];
    let sv0 = (x0+x1)+(x2+x3)+(x4+x5)+(x6+x7); let sx0 = sv0.x+sv0.y+sv0.z+sv0.w;
    let y0 = x[xb+8u]; let y1 = x[xb+9u]; let y2 = x[xb+10u]; let y3 = x[xb+11u];
    let y4 = x[xb+12u]; let y5 = x[xb+13u]; let y6 = x[xb+14u]; let y7 = x[xb+15u];
    let sv1 = (y0+y1)+(y2+y3)+(y4+y5)+(y6+y7); let sx1 = sv1.x+sv1.y+sv1.z+sv1.w;
${rowCalls}
    p = p + 8u;
  }
${red}
}`;
  }

  if (base === 'gemv_q4_1') {
    const rowCalls = rList.map(r => `    if (v${r}) { acc${r} = acc${r} + dot_q4_1((row0 + ${r}u) * row_wi + bo, x0, x1, x2, x3, x4, x5, x6, x7, sx); }`).join('\n');
    return hdr + /* wgsl */ `
fn dot_q4_1(wi: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
            x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>, sx: f32) -> f32 {
  let dm = unpack2x16float(w_bytes[wi]);
  let q0 = w_bytes[wi+1u]; let q1 = w_bytes[wi+2u]; let q2 = w_bytes[wi+3u]; let q3 = w_bytes[wi+4u];
  let m = 0x0f0f0f0fu;
  let sq = dot(unpack4x8unorm(q0 & m), x0) + dot(unpack4x8unorm((q0 >> 4u) & m), x4)
         + dot(unpack4x8unorm(q1 & m), x1) + dot(unpack4x8unorm((q1 >> 4u) & m), x5)
         + dot(unpack4x8unorm(q2 & m), x2) + dot(unpack4x8unorm((q2 >> 4u) & m), x6)
         + dot(unpack4x8unorm(q3 & m), x3) + dot(unpack4x8unorm((q3 >> 4u) & m), x7);
  return dm.x * (sq * 255.0) + dm.y * sx;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 3u;
  let lane = tid & 7u;
  let row0 = ((wgid.y * params.wg_x + wgid.x) * 8u + sub_row) * ${rowsPerThread}u;
  let nb = params.cols >> 5u;
  let row_wi = nb * 5u;
  ${vDecls}
  ${accDecls}
  var b = lane;
  while (b < nb) {
    let xb = b << 3u;
    let x0 = x[xb]; let x1 = x[xb+1u]; let x2 = x[xb+2u]; let x3 = x[xb+3u];
    let x4 = x[xb+4u]; let x5 = x[xb+5u]; let x6 = x[xb+6u]; let x7 = x[xb+7u];
    let sv = (x0+x1)+(x2+x3)+(x4+x5)+(x6+x7); let sx = sv.x+sv.y+sv.z+sv.w;
    let bo = b * 5u;
${rowCalls}
    b = b + 8u;
  }
${red}
}`;
  }

  if (base === 'gemv_q8_0') {
    const rowCalls = rList.map(r => `    if (v${r}) { acc${r} = acc${r} + dot_q8_0((row0 + ${r}u) * rb + bo, x0, x1, x2, x3, x4, x5, x6, x7); }`).join('\n');
    return hdr + /* wgsl */ `
fn unpack4i8(w: u32) -> vec4<f32> {
  let u = vec4<u32>(w & 255u, (w >> 8u) & 255u, (w >> 16u) & 255u, w >> 24u);
  return vec4<f32>((bitcast<vec4<i32>>(u << vec4<u32>(24u))) >> vec4<u32>(24u));
}
fn dot_q8_0(boff: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>,
            x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>) -> f32 {
  let wi = boff >> 2u;
  if ((boff & 2u) == 0u) {
    let w0 = w_bytes[wi]; let w1 = w_bytes[wi+1u]; let w2 = w_bytes[wi+2u]; let w3 = w_bytes[wi+3u];
    let w4 = w_bytes[wi+4u]; let w5 = w_bytes[wi+5u]; let w6 = w_bytes[wi+6u]; let w7 = w_bytes[wi+7u]; let w8 = w_bytes[wi+8u];
    let d = unpack2x16float(w0).x;
    let s = dot(unpack4i8((w0 >> 16u) | (w1 << 16u)), x0)
          + dot(unpack4i8((w1 >> 16u) | (w2 << 16u)), x1)
          + dot(unpack4i8((w2 >> 16u) | (w3 << 16u)), x2)
          + dot(unpack4i8((w3 >> 16u) | (w4 << 16u)), x3)
          + dot(unpack4i8((w4 >> 16u) | (w5 << 16u)), x4)
          + dot(unpack4i8((w5 >> 16u) | (w6 << 16u)), x5)
          + dot(unpack4i8((w6 >> 16u) | (w7 << 16u)), x6)
          + dot(unpack4i8((w7 >> 16u) | (w8 << 16u)), x7);
    return d * s;
  }
  let d = unpack2x16float(w_bytes[wi] >> 16u).x;
  let s = dot(unpack4i8(w_bytes[wi+1u]), x0)
        + dot(unpack4i8(w_bytes[wi+2u]), x1)
        + dot(unpack4i8(w_bytes[wi+3u]), x2)
        + dot(unpack4i8(w_bytes[wi+4u]), x3)
        + dot(unpack4i8(w_bytes[wi+5u]), x4)
        + dot(unpack4i8(w_bytes[wi+6u]), x5)
        + dot(unpack4i8(w_bytes[wi+7u]), x6)
        + dot(unpack4i8(w_bytes[wi+8u]), x7);
  return d * s;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 3u;
  let lane = tid & 7u;
  let row0 = ((wgid.y * params.wg_x + wgid.x) * 8u + sub_row) * ${rowsPerThread}u;
  let nb = params.cols >> 5u;
  let rb = nb * 34u;
  ${vDecls}
  ${accDecls}
  var b = lane;
  while (b < nb) {
    let xb = b << 3u;
    let x0 = x[xb]; let x1 = x[xb+1u]; let x2 = x[xb+2u]; let x3 = x[xb+3u];
    let x4 = x[xb+4u]; let x5 = x[xb+5u]; let x6 = x[xb+6u]; let x7 = x[xb+7u];
    let bo = b * 34u;
${rowCalls}
    b = b + 8u;
  }
${red}
}`;
  }

  if (base === 'gemv_q4_k') {
    const rowCalls = rList.map(r => `    if (v${r}) { acc${r} = acc${r} + dot_q4_k_slice((row0 + ${r}u) * row_wi + bo, g, a0,a1,a2,a3,a4,a5,a6,a7,sxa, c0,c1,c2,c3,c4,c5,c6,c7,sxc); }`).join('\n');
    return hdr + /* wgsl */ `
fn k4_s(s0: u32, s1: u32, s2: u32, j: u32) -> vec2<f32> {
  var sc: u32; var mn: u32;
  if (j < 4u) {
    let sh = j * 8u;
    sc = (s0 >> sh) & 63u;
    mn = (s1 >> sh) & 63u;
  } else {
    let sh = (j - 4u) * 8u;
    let m4 = (s2 >> sh) & 0xffu;
    sc = (m4 & 15u) | (((s0 >> sh) & 0xc0u) >> 2u);
    mn = (m4 >> 4u) | (((s1 >> sh) & 0xc0u) >> 2u);
  }
  return vec2<f32>(f32(sc), f32(mn));
}
fn dot_q4_k_slice(bwi: u32, g: u32,
  a0: vec4<f32>, a1: vec4<f32>, a2: vec4<f32>, a3: vec4<f32>, a4: vec4<f32>, a5: vec4<f32>, a6: vec4<f32>, a7: vec4<f32>, sxa: f32,
  c0: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>, c3: vec4<f32>, c4: vec4<f32>, c5: vec4<f32>, c6: vec4<f32>, c7: vec4<f32>, sxc: f32) -> f32 {
  let dm = unpack2x16float(w_bytes[bwi]);
  let s0 = w_bytes[bwi+1u]; let s1 = w_bytes[bwi+2u]; let s2 = w_bytes[bwi+3u];
  let idx = g << 1u;
  let sm1 = k4_s(s0, s1, s2, idx);
  let sm2 = k4_s(s0, s1, s2, idx + 1u);
  let qwi = bwi + 4u + (g << 3u);
  let q0 = w_bytes[qwi]; let q1 = w_bytes[qwi+1u]; let q2 = w_bytes[qwi+2u]; let q3 = w_bytes[qwi+3u];
  let q4 = w_bytes[qwi+4u]; let q5 = w_bytes[qwi+5u]; let q6 = w_bytes[qwi+6u]; let q7 = w_bytes[qwi+7u];
  let m = 0x0f0f0f0fu;
  let sq1 = dot(unpack4x8unorm(q0 & m), a0) + dot(unpack4x8unorm(q1 & m), a1)
          + dot(unpack4x8unorm(q2 & m), a2) + dot(unpack4x8unorm(q3 & m), a3)
          + dot(unpack4x8unorm(q4 & m), a4) + dot(unpack4x8unorm(q5 & m), a5)
          + dot(unpack4x8unorm(q6 & m), a6) + dot(unpack4x8unorm(q7 & m), a7);
  let sq2 = dot(unpack4x8unorm((q0 >> 4u) & m), c0) + dot(unpack4x8unorm((q1 >> 4u) & m), c1)
          + dot(unpack4x8unorm((q2 >> 4u) & m), c2) + dot(unpack4x8unorm((q3 >> 4u) & m), c3)
          + dot(unpack4x8unorm((q4 >> 4u) & m), c4) + dot(unpack4x8unorm((q5 >> 4u) & m), c5)
          + dot(unpack4x8unorm((q6 >> 4u) & m), c6) + dot(unpack4x8unorm((q7 >> 4u) & m), c7);
  return (dm.x * sm1.x * (sq1 * 255.0) - dm.y * sm1.y * sxa)
       + (dm.x * sm2.x * (sq2 * 255.0) - dm.y * sm2.y * sxc);
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 3u;
  let lane = tid & 7u;
  let row0 = ((wgid.y * params.wg_x + wgid.x) * 8u + sub_row) * ${rowsPerThread}u;
  let nb = params.cols >> 8u;
  let total_g = nb * 4u;
  let row_wi = nb * 36u;
  ${vDecls}
  ${accDecls}
  var sg = lane;
  while (sg < total_g) {
    let b = sg >> 2u; let g = sg & 3u;
    let xa = (b << 6u) + (g << 4u);
    let xc = xa + 8u;
    let a0 = x[xa]; let a1 = x[xa+1u]; let a2 = x[xa+2u]; let a3 = x[xa+3u];
    let a4 = x[xa+4u]; let a5 = x[xa+5u]; let a6 = x[xa+6u]; let a7 = x[xa+7u];
    let sva = (a0+a1)+(a2+a3)+(a4+a5)+(a6+a7); let sxa = sva.x+sva.y+sva.z+sva.w;
    let c0 = x[xc]; let c1 = x[xc+1u]; let c2 = x[xc+2u]; let c3 = x[xc+3u];
    let c4 = x[xc+4u]; let c5 = x[xc+5u]; let c6 = x[xc+6u]; let c7 = x[xc+7u];
    let svc = (c0+c1)+(c2+c3)+(c4+c5)+(c6+c7); let sxc = svc.x+svc.y+svc.z+svc.w;
    let bo = b * 36u;
${rowCalls}
    sg = sg + 8u;
  }
${red}
}`;
  }

  // gemv_q6_k
  const rowCalls = rList.map(r => `    if (v${r}) { acc${r} = acc${r} + dot_q6_k_chunk((row0 + ${r}u) * rb + bo, half, k, x0, x1, x2, x3); }`).join('\n');
  return hdr + /* wgsl */ `
fn r32(boff: u32) -> u32 {
  let wi = boff >> 2u;
  return select((w_bytes[wi] >> 16u) | (w_bytes[wi+1u] << 16u), w_bytes[wi], (boff & 2u) == 0u);
}
fn rf16(boff: u32) -> f32 {
  let wi = boff >> 2u;
  return unpack2x16float(w_bytes[wi] >> ((boff & 2u) * 8u)).x;
}
fn si8(u: u32) -> f32 {
  return f32((bitcast<i32>(u << 24u)) >> 24u);
}
fn dot_q6_k_chunk(boff: u32, half: u32, k: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>) -> f32 {
  let d = rf16(boff + 208u);
  let o = k << 2u;
  let ql0w = r32(boff + half * 64u + o);
  let ql1w = r32(boff + half * 64u + 32u + o);
  let qhw = r32(boff + 128u + half * 32u + o);
  let sc0w = r32(boff + 192u + half * 8u);
  let sc1w = r32(boff + 192u + half * 8u + 4u);
  let sl = select(0u, 8u, k >= 4u);
  let s0 = si8(sc0w >> sl);
  let s1 = si8(sc0w >> (16u + sl));
  let s2 = si8(sc1w >> sl);
  let s3 = si8(sc1w >> (16u + sl));
  let m0 = 0x0f0f0f0fu; let m3 = 0x03030303u;
  let q1 = vec4<f32>(unpack4x8unorm((ql0w & m0) | ((qhw & m3) << 4u))) * 255.0 - vec4<f32>(32.0);
  let q2 = vec4<f32>(unpack4x8unorm((ql1w & m0) | (((qhw >> 2u) & m3) << 4u))) * 255.0 - vec4<f32>(32.0);
  let q3 = vec4<f32>(unpack4x8unorm(((ql0w >> 4u) & m0) | (((qhw >> 4u) & m3) << 4u))) * 255.0 - vec4<f32>(32.0);
  let q4 = vec4<f32>(unpack4x8unorm(((ql1w >> 4u) & m0) | (((qhw >> 6u) & m3) << 4u))) * 255.0 - vec4<f32>(32.0);
  return d * (s0 * dot(q1, x0) + s1 * dot(q2, x1) + s2 * dot(q3, x2) + s3 * dot(q4, x3));
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 3u;
  let lane = tid & 7u;
  let row0 = ((wgid.y * params.wg_x + wgid.x) * 8u + sub_row) * ${rowsPerThread}u;
  let nb = params.cols >> 8u;
  let total_c = nb * 16u;
  let rb = nb * 210u;
  ${vDecls}
  ${accDecls}
  var sc = lane;
  while (sc < total_c) {
    let b = sc >> 4u;
    let half = (sc >> 3u) & 1u;
    let k = sc & 7u;
    let xb = (b << 6u) + (half << 5u) + k;
    let x0 = x[xb]; let x1 = x[xb + 8u]; let x2 = x[xb + 16u]; let x3 = x[xb + 24u];
    let bo = b * 210u;
${rowCalls}
    sc = sc + 8u;
  }
${red}
}`;
}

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

const WGSL_K4_SCALES = /* wgsl */ `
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
`;

// Reuse the tied output table in the first RMSNorm. Each lane owns the
// same x indices in both loops, so the residual input needs no extra pass.
function embeddingReader(type) {
  switch (type) {
    case GGML_TYPES.F32: return 'return bitcast<f32>(w_bytes[(row >> 2u) + i]);';
    case GGML_TYPES.F16: return 'return read_f16(row + 2u * i);';
    case GGML_TYPES.Q8_0: return `
  let b = row + (i >> 5u) * 34u;
  return read_f16(b) * read_i8(b + 2u + (i & 31u));`;
    case GGML_TYPES.Q4_0:
    case GGML_TYPES.Q4_1: {
      const offset = type === GGML_TYPES.Q4_1;
      return `
  let b = row + (i >> 5u) * ${offset ? 20 : 18}u;
  let byte = read_u8(b + ${offset ? 4 : 2}u + (i & 15u));
  let q = f32((byte >> ((i & 16u) >> 2u)) & 15u);
  return ${offset ? 'read_f16(b) * q + read_f16(b + 2u)' : 'read_f16(b) * (q - 8.0)'};`;
    }
    case GGML_TYPES.Q4_K: return `
  let b = row + (i >> 8u) * 144u;
  let g = (i >> 5u) & 7u;
  let byte = read_u8(b + 16u + (g >> 1u) * 32u + (i & 31u));
  let q = f32((byte >> ((g & 1u) * 4u)) & 15u);
  return read_f16(b) * k4_scale(b + 4u, g) * q - read_f16(b + 2u) * k4_min(b + 4u, g);`;
    case GGML_TYPES.Q6_K: return `
  let b = row + (i >> 8u) * 210u;
  let part = (i >> 7u) & 1u;
  let group = (i >> 5u) & 3u;
  let lo = read_u8(b + part * 64u + (i & 63u));
  let hi = read_u8(b + 128u + part * 32u + (i & 31u));
  let q = ((lo >> ((group >> 1u) * 4u)) & 15u) | (((hi >> (group * 2u)) & 3u) << 4u);
  return read_f16(b + 208u) * read_i8(b + 192u + ((i >> 4u) & 15u)) * (f32(q) - 32.0);`;
    default: throw new Error('Unsupported GPU embedding format');
  }
}

function rmsnormBody(tied) {
  return /* wgsl */ `
struct Params {
  n: u32,
  eps: f32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> shared_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var acc: f32 = 0.0;
  var i = tid;
  while (i < params.n) {
    ${tied ? 'let v = embedding(token[1].w, i); x[i] = v;' : 'let v = x[i];'}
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
`;
}

function embeddingNormSource(type) {
  return /* wgsl */ `
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(4) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(5) var<uniform> token: array<vec4<u32>, 2>;
${WGSL_BYTE_HELPERS}
${type === GGML_TYPES.Q4_K ? WGSL_K4_SCALES : ''}
fn embedding(row: u32, i: u32) -> f32 {
  ${embeddingReader(type)}
}
${rmsnormBody(true)}`;
}

// ---- KV Cache / Prefill Constants & Sizing Helpers ----

export const DEFAULT_MAX_SEQ = 8192;
export const MIN_MAX_SEQ = 2048;
export const MAX_MAX_SEQ = 131072;
export const PREFILL_CHUNK = 16;
const PREFILL_PARAMS_BYTES = 32; // Shared RoPE, KV append and SDPA record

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
 * Clamps runtime maxSeq to model maxSeq, requested maxSeq (ceiling 131072, default 8192),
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

// Keep at least one full 64-token tile per partition and at most one
// partition per merge lane. Short prompts avoid the extra dispatch.
export function attentionPartitions(length, headDim) {
  if (length < 512 || headDim % 2 !== 0) return 1;
  return length < 2048 ? 8 : length < 4096 ? 32 : 64;
}

// ---- WGSL Compute Shaders (19 kernels, Core WGSL 1.0, strict uniformity) ----

// In penalty mode reserve 64 (id, score) pairs for the history, then emit
// one winner per workgroup. Ordinary argmax still emits only the winning ID.
function argmaxSource(pairs, dense = false) {
  return /* wgsl */ `
struct Params {
  n: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
${dense ? `
@group(0) @binding(1) var<storage, read> mask_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;` : `
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;`}

var<workgroup> best_val: array<f32, 256>;
var<workgroup> best_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {
  let tid = lid.x;
  var mv: f32 = ${pairs ? 'bitcast<f32>(params.pad0)' : '-3.402823466e38'};
  var mi: u32 = 0u;
  var i = group.x * 256u + tid;
  while (i < params.n) {
    ${dense ? `
    let word = i >> 5u;
    let allowed = word < params.pad0 && (mask_words[word] & (1u << (i & 31u))) != 0u;
    let v = select(-1e30, logits[i], allowed);
    // The merge reads scores by ID. Only a new lane maximum can reach
    // it, so each lane writes at most one excluded score.
    if (!allowed && v > mv) { logits[i] = v; }` : 'let v = logits[i];'}
    if (v > mv) {
      mv = v;
      mi = i;
    }
    i += grid.x * 256u;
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
    ${pairs ? `
    let slot = 128u + group.x * 2u;
    result[slot] = best_idx[0];
    result[slot + 1u] = bitcast<u32>(best_val[0]);` : 'result[group.x] = best_idx[0];'}
  }
}
`;
}

// One invocation per unique ID. Only the disposable logits scratch is
// modified, and the next dispatch sees all of these exclusions.
const EXTRACT_RECENT = /* wgsl */ `
@group(0) @binding(0) var<uniform> params: vec4<u32>;
@group(0) @binding(1) var<storage, read_write> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> pairs: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) i: u32) {
  let id = pairs[2u * i];
  if (id < params.x) {
    pairs[2u * i + 1u] = bitcast<u32>(logits[id]);
    logits[id] = bitcast<f32>(params.y);
  }
}
`;

// A rank among the 128 block maxima is a cheap estimate, not a correctness
// assumption. For roughly uniform placement rank 72 retains ~105 rows.
// Integer keys preserve f32 ordering including subnormals; omit NaNs.
const SHORTLIST_LIMIT = 512;
const SHORTLIST_COMMON = /* wgsl */ `
struct List {
  count: atomic<u32>,
  cutoff: u32,
  rows: array<vec2<u32>, ${SHORTLIST_LIMIT}>,
};
@group(0) @binding(0) var<uniform> params: vec4<u32>;
@group(0) @binding(1) var<storage, read> logits: array<u32>;
@group(0) @binding(2) var<storage, read_write> list: List;
fn key(bits: u32) -> u32 {
  if ((bits & 0x7fffffffu) > 0x7f800000u) { return 0u; }
  return select(bits ^ 0x80000000u, ~bits, bits >= 0x80000000u);
}
`;

const SHORTLIST_THRESHOLD = SHORTLIST_COMMON + /* wgsl */ `
@group(0) @binding(3) var<storage, read> winners: array<u32>;
var<workgroup> keys: array<u32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) i: u32) {
  let bits = logits[winners[i]];
  keys[i] = key(bits);
  workgroupBarrier();
  var rank = 0u;
  for (var j = 0u; j < 128u; j++) {
    rank += select(0u, 1u, keys[j] > keys[i] || (keys[j] == keys[i] && j < i));
  }
  if (rank == params.y) {
    list.cutoff = bits;
    atomicStore(&list.count, 0u);
  }
}
`;

const SHORTLIST_GATHER = SHORTLIST_COMMON + /* wgsl */ `
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.x) { return; }
  let bits = logits[i];
  if (key(bits) > key(list.cutoff)) {
    let slot = atomicAdd(&list.count, 1u);
    if (slot < ${SHORTLIST_LIMIT}u) { list.rows[slot] = vec2<u32>(i, bits); }
  }
}
`;

// The first four words are also the SDPA uniform. Each Q pair is
// independent. Write K straight to the packed cache, without an f32
// round trip through the K buffer or a barrier between workgroups.
function ropeAppendSource(interleaved) {
  return /* wgsl */ `
const INTERLEAVED = ${interleaved};
struct Params {
  heads: u32, kv_heads: u32, head_dim: u32, seq_len: u32,
  kv_half: u32, max_seq: u32, freq_base: f32, pad: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_cache: array<u32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<u32>;

fn rotate(j: u32, x: f32, y: f32) -> vec2<f32> {
  let exp_val = -f32(2u * j) / f32(params.head_dim);
  let theta = f32(params.seq_len - 1u) * pow(params.freq_base, exp_val);
  let c = cos(theta);
  let s = sin(theta);
  return vec2<f32>(x * c - y * s, x * s + y * c);
}

fn neoxLane(base: u32, lane: u32, half_dim: u32) -> f32 {
  let j = lane % half_dim;
  let pair = rotate(j, k[base + j], k[base + j + half_dim]);
  return select(pair.x, pair.y, lane >= half_dim);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half_dim = params.head_dim >> 1u;
  let q_pairs = params.heads * half_dim;
  if (gid.x < q_pairs) {
    let j = gid.x % half_dim;
    let lo = select(gid.x * 2u - j, gid.x * 2u, INTERLEAVED);
    let hi = lo + select(half_dim, 1u, INTERLEAVED);
    let pair = rotate(j, q[lo], q[hi]);
    q[lo] = pair.x;
    q[hi] = pair.y;
    return;
  }
  let i = gid.x - q_pairs;
  if (i >= params.kv_half || params.seq_len > params.max_seq) { return; }
  let src = i * 2u;
  let dst = (params.seq_len - 1u) * params.kv_half + i;
  v_cache[dst] = pack2x16float(vec2<f32>(v[src], v[src + 1u]));
  let j = i % half_dim;
  if (INTERLEAVED) {
    k_cache[dst] = pack2x16float(rotate(j, k[src], k[src + 1u]));
    return;
  }
  let base = src - 2u * j;
  if ((half_dim & 1u) != 0u) {
    // An odd half-width can put the two halves in one packed word.
    k_cache[dst] = pack2x16float(vec2<f32>(
      neoxLane(base, 2u * j, half_dim), neoxLane(base, 2u * j + 1u, half_dim)));
    return;
  }
  // Adjacent NeoX rotations supply two packed words, one per half.
  if (2u * j < half_dim) {
    let a = rotate(2u * j, k[src], k[src + half_dim]);
    let b = rotate(2u * j + 1u, k[src + 1u], k[src + half_dim + 1u]);
    k_cache[dst] = pack2x16float(vec2<f32>(a.x, b.x));
    k_cache[dst + half_dim / 2u] = pack2x16float(vec2<f32>(a.y, b.y));
  }
}
`;
}


export const WGSL_SHADERS = Object.freeze({
  rmsnorm: /* wgsl */ `
@group(0) @binding(1) var<storage, read> x: array<f32>;
${rmsnormBody(false)}`,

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
${WGSL_GEMV_ROW}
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
${WGSL_GEMV_ROW}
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
${WGSL_GEMV_ROW}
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
${WGSL_GEMV_ROW}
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
${WGSL_GEMV_ROW}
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
${WGSL_K4_SCALES}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let sub_row = tid >> 4u;
  let lane = tid & 15u;
  let wg_idx = wgid.y * params.wg_x + wgid.x;
${WGSL_GEMV_ROW}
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
${WGSL_GEMV_ROW}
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

var<workgroup> tile_weights: array<f32, 64>;
var<workgroup> shared_red: array<f32, 64>;
var<workgroup> running_m: f32;
var<workgroup> running_l: f32;
var<workgroup> tile_alpha: f32;

// Fold two binary levels per barrier. Each active lane owns disjoint
// slots. Preserve binary pairing, comparison order and NaN handling.
fn max4(i: u32, s: u32) -> f32 {
  let a = shared_red[i];
  let b = shared_red[i + s];
  let c = shared_red[i + 2u * s];
  let d = shared_red[i + 3u * s];
  let left = select(a, c, c > a);
  let right = select(b, d, d > b);
  return select(left, right, right > left);
}

fn sum4(i: u32, s: u32) -> f32 {
  let left = shared_red[i] + shared_red[i + 2u * s];
  let right = shared_red[i + s] + shared_red[i + 3u * s];
  return left + right;
}

@compute @workgroup_size(64)
fn main(@builtin(num_workgroups) grid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wgid.x;
  let tid = lid.x;
  let valid_h = h < params.n_heads;
  let group_size = max(1u, params.n_heads / max(1u, params.n_kv_heads));
  let kvh = h / group_size;
  let head_dim_half = params.head_dim >> 1u;
  let kv_dim_half = params.n_kv_heads * head_dim_half;
  let q_base = h * params.head_dim;
  // Long contexts distribute whole 64-token tiles across workgroups.
  // Each partition emits an unnormalized numerator, maximum and weight sum.
  let tiles = (params.seq_len + 63u) / 64u;
  let start = (tiles * wgid.y / grid.y) * 64u;
  let end = min(params.seq_len, (tiles * (wgid.y + 1u) / grid.y) * 64u);
  let dst = select(q_base, (h * grid.y + wgid.y) * (params.head_dim + 2u), grid.y > 1u);
  let scale = inverseSqrt(f32(params.head_dim));

  if (tid == 0u) {
    running_m = -3.402823466e38;
    running_l = 0.0;
    tile_alpha = 0.0;
  }
  workgroupBarrier();

  // Up to 128 channels, each lane owns one pair for the entire partition.
  // Wider heads spill only their extra pairs to the output buffer.
  var pair = vec2<f32>(0.0);
  var tile_start = start;
  while (tile_start < end) {
    let t = tile_start + tid;
    let valid_t = valid_h && (t < end);
    var score: f32 = -3.402823466e38;
    if (valid_t) {
      let k_base_half = t * kv_dim_half + kvh * head_dim_half;
      var dot: f32 = 0.0;
      var d2 = 0u;
      for (; d2 + 7u < head_dim_half; d2 += 8u) {
        let kp0 = unpack2x16float(k_cache[k_base_half + d2 + 0u]);
        dot = dot + q[q_base + d2 * 2u + 0u] * kp0.x + q[q_base + d2 * 2u + 1u] * kp0.y;
        let kp1 = unpack2x16float(k_cache[k_base_half + d2 + 1u]);
        dot = dot + q[q_base + d2 * 2u + 2u] * kp1.x + q[q_base + d2 * 2u + 3u] * kp1.y;
        let kp2 = unpack2x16float(k_cache[k_base_half + d2 + 2u]);
        dot = dot + q[q_base + d2 * 2u + 4u] * kp2.x + q[q_base + d2 * 2u + 5u] * kp2.y;
        let kp3 = unpack2x16float(k_cache[k_base_half + d2 + 3u]);
        dot = dot + q[q_base + d2 * 2u + 6u] * kp3.x + q[q_base + d2 * 2u + 7u] * kp3.y;
        let kp4 = unpack2x16float(k_cache[k_base_half + d2 + 4u]);
        dot = dot + q[q_base + d2 * 2u + 8u] * kp4.x + q[q_base + d2 * 2u + 9u] * kp4.y;
        let kp5 = unpack2x16float(k_cache[k_base_half + d2 + 5u]);
        dot = dot + q[q_base + d2 * 2u + 10u] * kp5.x + q[q_base + d2 * 2u + 11u] * kp5.y;
        let kp6 = unpack2x16float(k_cache[k_base_half + d2 + 6u]);
        dot = dot + q[q_base + d2 * 2u + 12u] * kp6.x + q[q_base + d2 * 2u + 13u] * kp6.y;
        let kp7 = unpack2x16float(k_cache[k_base_half + d2 + 7u]);
        dot = dot + q[q_base + d2 * 2u + 14u] * kp7.x + q[q_base + d2 * 2u + 15u] * kp7.y;
      }
      for (; d2 < head_dim_half; d2++) {
        let kp = unpack2x16float(k_cache[k_base_half + d2]);
        let d = d2 << 1u;
        dot = dot + q[q_base + d] * kp.x + q[q_base + d + 1u] * kp.y;
      }
      score = dot * scale;
    }
    shared_red[tid] = score;
    workgroupBarrier();

    // Fuse the last level into the lane-zero update.
    if (tid < 16u) { shared_red[tid] = max4(tid, 16u); }
    workgroupBarrier();
    if (tid < 4u) { shared_red[tid] = max4(tid, 4u); }
    workgroupBarrier();

    if (tid == 0u) {
      let new_m = max(running_m, max4(0u, 1u));
      tile_alpha = select(0.0, exp(running_m - new_m), running_l > 0.0);
      running_m = new_m;
    }
    workgroupBarrier();

    let m_cur = running_m;
    let w = select(0.0, exp(score - m_cur), valid_t);
    tile_weights[tid] = w;
    shared_red[tid] = w;
    workgroupBarrier();

    if (tid < 16u) { shared_red[tid] = sum4(tid, 16u); }
    workgroupBarrier();
    if (tid < 4u) { shared_red[tid] = sum4(tid, 4u); }
    workgroupBarrier();

    let alpha = tile_alpha;
    if (tid == 0u) {
      running_l = running_l * alpha + sum4(0u, 1u);
    }

    if (valid_h) {
      let tile_len = min(64u, end - tile_start);
      var d2 = tid;
      while (d2 < head_dim_half) {
        let d = d2 << 1u;
        var acc = vec2<f32>(0.0);
        if (tile_start != start) {
          if (d2 < 64u) {
            acc = pair * alpha;
          } else {
            acc = vec2<f32>(out[dst + d], out[dst + d + 1u]) * alpha;
          }
        }
        var idx = tile_start * kv_dim_half + kvh * head_dim_half + d2;
        var k = 0u;
        for (; k + 7u < tile_len; k += 8u) {
          acc += tile_weights[k] * unpack2x16float(v_cache[idx]);
          acc += tile_weights[k + 1u] * unpack2x16float(v_cache[idx + kv_dim_half]);
          acc += tile_weights[k + 2u] * unpack2x16float(v_cache[idx + 2u * kv_dim_half]);
          acc += tile_weights[k + 3u] * unpack2x16float(v_cache[idx + 3u * kv_dim_half]);
          acc += tile_weights[k + 4u] * unpack2x16float(v_cache[idx + 4u * kv_dim_half]);
          acc += tile_weights[k + 5u] * unpack2x16float(v_cache[idx + 5u * kv_dim_half]);
          acc += tile_weights[k + 6u] * unpack2x16float(v_cache[idx + 6u * kv_dim_half]);
          acc += tile_weights[k + 7u] * unpack2x16float(v_cache[idx + 7u * kv_dim_half]);
          idx += 8u * kv_dim_half;
        }
        for (; k < tile_len; k++) {
          acc += tile_weights[k] * unpack2x16float(v_cache[idx]);
          idx += kv_dim_half;
        }
        if (d2 < 64u) {
          pair = acc;
        } else {
          out[dst + d] = acc.x;
          out[dst + d + 1u] = acc.y;
        }
        d2 = d2 + 64u;
      }
    }
    workgroupBarrier();
    tile_start = tile_start + 64u;
  }

  if (valid_h && tid < head_dim_half) {
    out[dst + tid * 2u] = pair.x;
    out[dst + tid * 2u + 1u] = pair.y;
  }
  if (valid_h && grid.y > 1u && tid == 0u) {
    out[dst + params.head_dim] = running_m;
    out[dst + params.head_dim + 1u] = running_l;
  }
  // Keep each output pair on the same lane that accumulated it.
  if (valid_h && (grid.y == 1u || start == end)) {
    let inv_l = select(0.0, 1.0 / running_l, running_l > 0.0);
    var d = tid * 2u;
    while (d < params.head_dim) {
      if (start == end || d + 1u == params.head_dim) {
        out[dst + d] = 0.0;
        if (d + 1u < params.head_dim) { out[dst + d + 1u] = 0.0; }
      } else {
        out[dst + d] = out[dst + d] * inv_l;
        out[dst + d + 1u] = out[dst + d + 1u] * inv_l;
      }
      d = d + 128u;
    }
  }
}
`,

  merge_sdpa: /* wgsl */ `
struct Params {
  n_heads: u32,
  n_kv_heads: u32,
  head_dim: u32,
  seq_len: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
var<workgroup> weights: array<f32, 64>;
var<workgroup> sums: array<f32, 64>;
var<workgroup> peak: f32;
var<workgroup> inv: f32;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let stride = params.head_dim + 2u;
  let parts = arrayLength(&partials) / (params.n_heads * stride);
  let base = id.x * parts * stride;
  // Each lane fetches one partition. Keep the original summation order.
  if (lane < parts) {
    let off = base + lane * stride + params.head_dim;
    weights[lane] = partials[off];
    sums[lane] = partials[off + 1u];
  }
  workgroupBarrier();
  if (lane == 0u) {
    var m = -3.402823466e38;
    for (var p = 0u; p < parts; p++) { m = max(m, weights[p]); }
    peak = m;
  }
  workgroupBarrier();
  if (lane < parts) { weights[lane] = exp(weights[lane] - peak); }
  workgroupBarrier();
  if (lane == 0u) {
    var sum = 0.0;
    for (var p = 0u; p < parts; p++) { sum += weights[p] * sums[p]; }
    inv = select(0.0, 1.0 / sum, sum > 0.0);
  }
  workgroupBarrier();
  if (lane < parts) { weights[lane] *= inv; }
  workgroupBarrier();
  for (var d = lane; d < params.head_dim; d += 64u) {
    var value = 0.0;
    // All dispatch tiers (8, 32, 64) contain whole groups of eight.
    var p = 0u;
    for (; p + 7u < parts; p += 8u) {
      let offset = base + p * stride + d;
      value += weights[p] * partials[offset];
      value += weights[p + 1u] * partials[offset + 1u * stride];
      value += weights[p + 2u] * partials[offset + 2u * stride];
      value += weights[p + 3u] * partials[offset + 3u * stride];
      value += weights[p + 4u] * partials[offset + 4u * stride];
      value += weights[p + 5u] * partials[offset + 5u * stride];
      value += weights[p + 6u] * partials[offset + 6u * stride];
      value += weights[p + 7u] * partials[offset + 7u * stride];
    }
    // Keep direct shader calls with nonstandard partition counts valid.
    for (; p < parts; p++) {
      value += weights[p] * partials[base + p * stride + d];
    }
    out[id.x * params.head_dim + d] = value;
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

  argmax: argmaxSource(false),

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
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {
  let tid = lid.x;
  var mv: f32 = -3.402823466e38;
  var mi: u32 = 0xffffffffu;
  var k = group.x * 256u + tid;
  while (k < params.count) {
    let id = allowed_ids[k];
    if (id < params.vocab) {
      let v = logits[id];
      if (v > mv || (v == mv && id < mi)) {
        mv = v;
        mi = id;
      }
    }
    k += grid.x * 256u;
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
    // Empty shards must not inject token zero into the final reduction.
    result[group.x] = select(0u, best_idx[0], grid.x > 1u || best_idx[0] < params.vocab);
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
  return maskedScores(logits, allowedMask, false);
}

function maskedScores(logits, mask, owned) {
  if (mask?.kind === 1) return maskIds(logits, mask.ids);
  if (mask?.kind === 2 && mask.words?.length) return maskBitmap(logits, mask.words, owned);
  return logits;
}

function maskIds(logits, ids) {
  const n = logits.length;
  if (!ids || ids.length === 0) return logits;
  let valid = false;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i] >>> 0;
    if (id < n && Number.isFinite(logits[id])) { valid = true; break; }
  }
  if (!valid) return logits;
  const out = new Float32Array(n);
  out.fill(-Infinity);
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i] >>> 0;
    if (id < n) out[id] = logits[id];
  }
  return out;
}

// Verify fallback before allocating a result or touching a private penalty copy.
function hasFiniteBit(logits, words, end) {
  for (let w = 0; w < end; w++) {
    for (let bits = words[w] | 0; bits; bits &= bits - 1) {
      const id = w * 32 + 31 - Math.clz32(bits & -bits);
      if (id >= logits.length) return false;
      if (Number.isFinite(logits[id])) return true;
    }
  }
  return false;
}

function bitCount(x) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

function denseBitmap(words, end, n) {
  if (end * 32 <= n / 2) return false;
  // Sampling only selects the cheaper traversal. Every word is still applied.
  let bits = 0;
  const samples = Math.min(end, 16);
  for (let i = 0; i < samples; i++) bits += bitCount(words[Math.floor(i * end / samples)] | 0);
  return bits >= samples * 16;
}

function clearExcluded(out, words, end) {
  for (let w = 0; w < end; w++) {
    for (let bits = ~words[w]; bits; bits &= bits - 1) {
      // Typed array writes outside a partial final word are ignored.
      out[w * 32 + 31 - Math.clz32(bits & -bits)] = -Infinity;
    }
  }
  if (end * 32 < out.length) out.fill(-Infinity, end * 32);
  return out;
}

function maskBitmap(logits, words, owned) {
  const n = logits.length;
  const end = Math.min(words.length, Math.ceil(n / 32));
  if (!hasFiniteBit(logits, words, end)) return logits;
  if (owned) return clearExcluded(logits, words, end);
  if (logits instanceof Float32Array && denseBitmap(words, end, n)) {
    return clearExcluded(new Float32Array(logits), words, end);
  }
  const out = new Float32Array(n);
  out.fill(-Infinity);
  for (let w = 0; w < end; w++) {
    for (let bits = words[w] | 0; bits; bits &= bits - 1) {
      const id = w * 32 + 31 - Math.clz32(bits & -bits);
      if (id >= n) break;
      out[id] = logits[id];
    }
  }
  return out;
}

function seedSampler(rng, seed) {
  if (typeof seed === 'number' && seed >= 0) rng.state = seed | 0;
}

function xorshift32(state) {
  let x = (state | 0) || 42;
  x ^= x << 13;
  x ^= x >>> 17;
  x ^= x << 5;
  return x >>> 0;
}

function candidateOrder(a, b) {
  return b.p - a.p || a.id - b.id;
}

// Keep the worst retained candidate at the root, breaking ties by larger ID.
function siftCandidate(heap, i) {
  const item = heap[i];
  for (let child = i * 2 + 1; child < heap.length; child = i * 2 + 1) {
    if (child + 1 < heap.length && candidateOrder(heap[child + 1], heap[child]) > 0) child++;
    if (candidateOrder(item, heap[child]) >= 0) break;
    heap[i] = heap[child];
    i = child;
  }
  heap[i] = item;
}

const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

// The radix passes are synchronous and use private typed arrays only.
// Reuse one fixed 8 KiB counter table per module, never the input scores.
let radixCounts;

// Permuting IDs changes traversal order, never byte frequencies. Count all
// digits while the input IDs still visit probabilities in ascending order.
function probabilityHistograms(bytes, ids) {
  const hist = radixCounts ??= new Uint32Array(8 * 256);
  hist.fill(0);
  for (let i = 0; i < ids.length; i++) {
    const at = ids[i] * 8;
    hist[bytes[at]]++;
    hist[256 + bytes[at + 1]]++;
    hist[512 + bytes[at + 2]]++;
    hist[768 + bytes[at + 3]]++;
    hist[1024 + bytes[at + 4]]++;
    hist[1280 + bytes[at + 5]]++;
    hist[1536 + bytes[at + 6]]++;
    hist[1792 + bytes[at + 7]]++;
  }
  return hist;
}

// Nonnegative finite Float64 probabilities sort by their unsigned bit patterns.
// Stable descending byte passes preserve ascending token IDs on exact ties.
function radixProbabilities(probs, ids) {
  const bytes = new Uint8Array(probs.buffer);
  const hist = ids.length >= 1024 ? probabilityHistograms(bytes, ids) : null;
  const offsets = hist ?? new Uint32Array(256);
  let scratch = new Uint32Array(ids.length);
  for (let pass = 0; pass < 8; pass++) {
    const b = LITTLE_ENDIAN ? pass : 7 - pass;
    const base = hist ? b * 256 : 0;
    if (!hist) {
      offsets.fill(0);
      for (let j = 0; j < ids.length; j++) offsets[bytes[ids[j] * 8 + b]]++;
    }
    if (offsets[base + bytes[ids[0] * 8 + b]] === ids.length) continue;
    let start = 0;
    for (let d = base + 255; d >= base; d--) {
      const count = offsets[d];
      offsets[d] = start;
      start += count;
    }
    for (let j = 0; j < ids.length; j++) {
      const id = ids[j];
      scratch[offsets[base + bytes[id * 8 + b]]++] = id;
    }
    const swap = ids;
    ids = scratch;
    scratch = swap;
  }
  return ids;
}

// Probe density only to choose a workspace. Always check the entire
// input, falling back to ordinary wide sampling if the estimate was low.
function filteredDomain(scores, invT, thresh) {
  const n = scores.length;
  if (n < 8192) return null;
  let hits = 0;
  for (let j = 0; j < 32; j++) {
    const v = scores[Math.floor((j + 0.5) * n / 32)] * invT;
    if (v >= thresh && Number.isFinite(v) && ++hits > 6) return null;
  }
  const ids = new Uint32Array(n >>> 2);
  let count = 0;
  for (let i = 0; i < n; i++) {
    const v = scores[i] * invT;
    if (v < thresh || !Number.isFinite(v)) continue;
    if (count === ids.length) return null;
    ids[count++] = i;
  }
  return ids.subarray(0, count);
}

function drawWide(probs, ids, count, sorted, rising, topK, topP, rngBox) {
  if (!count) return -1;
  let order = ids.subarray(0, count);
  if (rising) order.reverse();
  else if (!sorted) order = radixProbabilities(probs, order);
  return order[drawIndex(count, probs, order, topK, topP, rngBox)];
}

function sampleFiltered(scores, domain, invT, maxS, topK, topP, rngBox) {
  const n = domain.length;
  const probs = new Float64Array(n);
  const ids = new Uint32Array(n);
  let sorted = true;
  let rising = true;
  for (let i = 0; i < n; i++) {
    const p = Math.exp(scores[domain[i]] * invT - maxS);
    if (i && p > probs[i - 1]) sorted = false;
    if (i && p <= probs[i - 1]) rising = false;
    probs[i] = p;
    ids[i] = i;
  }
  const index = drawWide(probs, ids, n, sorted, rising, topK, topP, rngBox);
  return index < 0 ? -1 : domain[index];
}

function sampleWide(scores, invT, maxS, thresh, topK, topP, rngBox) {
  const domain = filteredDomain(scores, invT, thresh);
  if (domain) return sampleFiltered(scores, domain, invT, maxS, topK, topP, rngBox);
  const n = scores.length;
  const probs = new Float64Array(n);
  let ids = null;
  let count = 0;
  let sorted = true;
  let rising = true;
  let previous = Infinity;
  for (let i = 0; i < n; i++) {
    const v = scores[i] * invT;
    if (!Number.isFinite(v) || v < thresh) continue;
    const p = Math.exp(v - maxS);
    if (p > previous) sorted = false;
    if (count && p <= previous) rising = false;
    previous = p;
    probs[i] = p;
    // A descending contiguous prefix already has identity order. Materialize
    // it only once, at the first inversion or retained ID after a gap.
    if (!ids && (!sorted || count !== i)) {
      ids = new Uint32Array(n);
      for (let j = 0; j < count; j++) ids[j] = j;
    }
    if (ids) ids[count] = i;
    count++;
  }
  if (!count) return -1;
  if (!ids) return drawIndex(count, probs, null, topK, topP, rngBox);
  return drawWide(probs, ids, count, sorted, rising, topK, topP, rngBox);
}

function fullCandidates(scores, invT, maxS, thresh) {
  // A selective minP filter may leave very few entries even for large vocabularies.
  const wide = scores.length >= 1024;
  if (wide && thresh === -Infinity) return null;
  const cands = [];
  for (let i = 0; i < scores.length; i++) {
    const v = scores[i] * invT;
    if (v < thresh || !Number.isFinite(v)) continue;
    if (wide && cands.length === 256) return null;
    cands.push({ id: i, p: Math.exp(v - maxS) });
  }
  return cands;
}

function boundedCandidates(scores, invT, maxS, thresh, limit) {
  const cands = [];
  // Start near the peak on rising inputs to avoid replacing the root at every step.
  const last = scores.length - 1;
  const reverse = scores[last] * invT === maxS && scores[0] < scores[last];
  const step = reverse ? -1 : 1;
  const end = reverse ? -1 : scores.length;
  let i = reverse ? last : 0;
  while (i !== end && cands.length < limit) {
    const v = scores[i] * invT;
    if (Number.isFinite(v) && v >= thresh) cands.push({ id: i, p: Math.exp(v - maxS) });
    i += step;
  }
  if (i === end) return cands;
  for (let j = (limit >> 1) - 1; j >= 0; j--) siftCandidate(cands, j);

  // Forward IDs lose probability ties. Cache the raw cutoff until the heap changes.
  // Reverse IDs win ties, so even a lower score can qualify after rounding.
  let cutoff = reverse ? -Infinity : scores[cands[0].id];
  for (; i !== end; i += step) {
    const score = scores[i];
    if (!(score > cutoff)) continue;
    const v = score * invT;
    if (!Number.isFinite(v) || v < thresh) continue;
    const worst = cands[0];
    const p = Math.exp(v - maxS);
    if (p < worst.p || (!reverse && p === worst.p)) {
      // The root probability never decreases, so this rejection bounds lower scores too.
      cutoff = score;
      continue;
    }
    worst.id = i;
    worst.p = p;
    siftCandidate(cands, 0);
    if (!reverse) cutoff = scores[cands[0].id];
  }
  return cands;
}

// Collect a small ordered domain so local indices preserve token-ID tie breaks.
function compactIds(mask, n) {
  const limit = n >>> 4;
  if (mask.kind === 1 && mask.ids?.length && mask.ids.length <= limit) {
    // Use a bitset when its space is proportional to the input and sorting is costly.
    if (mask.ids.length >= 128 && mask.ids.length * 128 >= n) {
      const words = new Uint32Array(Math.ceil(n / 32));
      for (let i = 0; i < mask.ids.length; i++) {
        const id = mask.ids[i] >>> 0;
        if (id < n) words[id >>> 5] |= 1 << (id & 31);
      }
      return bitmapIds(words, n, limit);
    }
    return sortedIds(mask.ids, n);
  }
  if (mask.kind !== 2 || !mask.words?.length) return null;
  return bitmapIds(mask.words, n, limit);
}

function sortedIds(input, n) {
  const ids = Uint32Array.from(input).sort();
  let count = 0;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (id >= n) break;
    if (!count || id !== ids[count - 1]) ids[count++] = id;
  }
  return ids.subarray(0, count);
}

function bitmapIds(words, n, limit) {
  const end = Math.min(words.length, Math.ceil(n / 32));
  // Count first so wide masks do not allocate a discarded list of IDs.
  let count = 0;
  for (let w = 0; w < end; w++) {
    count += bitCount(words[w] | 0);
    if (count > limit) return null;
  }
  const ids = new Uint32Array(count);
  let size = 0;
  for (let w = 0; w < end; w++) {
    for (let bits = words[w] | 0; bits; bits &= bits - 1) {
      const id = w * 32 + 31 - Math.clz32(bits & -bits);
      if (id >= n) break;
      ids[size++] = id;
    }
  }
  return size === count ? ids : ids.subarray(0, size);
}

function compactDomain(logits, mask, recent, penalty) {
  const ids = compactIds(mask, logits.length);
  if (!ids?.length) return null;
  const seen = penalty > 1 && recent?.length ? new Set(recent) : null;
  if (seen) {
    for (const id of seen) if (!Number.isInteger(id)) return null;
  }
  const scores = new Float32Array(ids.length);
  for (let i = 0; i < ids.length; i++) scores[i] = logits[ids[i]];
  if (seen) penalizeIndexed(scores, ids, seen, penalty);
  // Test after Float32 rounding. A mask without finite scores must
  // fall back to unconstrained sampling.
  for (let i = 0; i < scores.length; i++) {
    if (Number.isFinite(scores[i])) return { ids, scores };
  }
  return null;
}

function penalizeAt(scores, i, penalty) {
  const v = scores[i];
  scores[i] = v >= 0 ? v / penalty : v * penalty;
}

// Indexed projections use sorted, unique IDs. For short histories and
// large projections, locate only the affected rows instead of probing a
// Set for every score.
function penalizeIndexed(scores, ids, seen, penalty) {
  if (ids.length < 128 || seen.size * 8 > ids.length) {
    for (let i = 0; i < ids.length; i++) {
      if (seen.has(ids[i])) penalizeAt(scores, i, penalty);
    }
    return;
  }
  for (const id of seen) {
    if (!Number.isInteger(id)) continue;
    let lo = 0, hi = ids.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (ids[mid] < id) lo = mid + 1;
      else hi = mid;
    }
    if (ids[lo] === id) penalizeAt(scores, lo, penalty);
  }
}

function sampleIndexedScores(scores, ids, opts, recent, rng, vocab) {
  const temp = Number(opts.temperature ?? 0);
  const penalty = Number(opts.repeatPenalty ?? 1);
  const greedy = temp <= 0 && penalty <= 1;
  if (penalty > 1 && recent.length) penalizeIndexed(scores, ids, new Set(recent), penalty);
  let peak = -Infinity;
  for (let i = 0; i < scores.length; i++) {
    if (scores[i] > peak) peak = scores[i];
  }
  if (!Number.isFinite(peak)) return null;
  // The dense GPU mask uses -1e30 for excluded IDs. Preserve that edge
  // case as well as the original greedy path's unchanged RNG state.
  if (greedy && opts.allowedMask.kind === 2 && peak <= -1e30) return null;
  if (!greedy) seedSampler(rng, opts.seed);
  const index = sampleScores(scores, temp, Math.max(0, opts.topK | 0),
    Number(opts.topP ?? 0), Number(opts.minP ?? 0), rng, vocab);
  return index < 0 ? 0 : ids[index];
}

// Keep JS double arithmetic and the original Float32 store rounding even
// for penalties that aren't representable as f32. Group order isn't ID order.
function penaltyWinner(buffer, count, penalty) {
  const ids = new Uint32Array(buffer);
  const values = new Float32Array(buffer);
  let best = -Infinity, winner = 0;
  for (let i = 0; i < ids.length; i += 2) {
    if (i >= count * 2 && i < 128) continue;
    const v = values[i + 1];
    const score = i < 128 ? Math.fround(v >= 0 ? v / penalty : v * penalty) : v;
    if (score > best || (score === best && ids[i] < winner)) {
      best = score;
      winner = ids[i];
    }
  }
  return winner;
}

function canReduceLogits(engine, opts, vocab) {
  return !opts.allowedMask && vocab >= PARALLEL_SAMPLING_MIN &&
    engine.recentTokens.length <= 64 && engine.recentTokens.every(Number.isInteger);
}

function canShortlist(engine, vocab, k) {
  return k > 0 && k <= 64 && vocab <= 65535 * 256 && engine.argmaxOps?.[0].wgX === 128;
}

function scoreShortlist(ids, values, count, invT, penalty, recent, cands) {
  const seen = penalty > 1 ? new Set(recent) : null;
  let maxS = -Infinity;
  for (let i = 2; i < 2 + count * 2; i += 2) {
    const id = ids[i];
    const v = values[i + 1];
    const score = seen?.has(id) ? Math.fround(v >= 0 ? v / penalty : v * penalty) : v;
    const p = score * invT;
    if (!Number.isFinite(p)) return NaN;
    if (p > maxS) maxS = p;
    cands.push({ id, p });
  }
  return maxS;
}

// Penalties only lower scores. The raw cutoff thus bounds every missing
// probability. Require a strict gap after exp rounding, or retry without
// touching the RNG. Atomic insertion order never decides probability ties.
function sampleShortlist(buffer, opts, recent, rng) {
  const ids = new Uint32Array(buffer);
  const count = ids[0];
  const k = opts.topK | 0;
  if (count < k || count > SHORTLIST_LIMIT) return null;
  const values = new Float32Array(buffer);
  const invT = 1 / Number(opts.temperature);
  const cutoff = values[1] * invT;
  if (!Number.isFinite(cutoff)) return null;
  const cands = [];
  const maxS = scoreShortlist(ids, values, count, invT, Number(opts.repeatPenalty ?? 1), recent, cands);
  if (!(maxS > cutoff)) return null;
  const minP = Number(opts.minP ?? 0);
  const thresh = minP > 0 ? Math.log(minP) + maxS : -Infinity;
  let kept = 0;
  for (const c of cands) {
    if (c.p < thresh) continue;
    c.p = Math.exp(c.p - maxS);
    cands[kept++] = c;
  }
  cands.length = kept;
  cands.sort(candidateOrder);
  if (cutoff >= thresh && (kept < k || cands[k - 1].p <= Math.exp(cutoff - maxS))) return null;
  seedSampler(rng, opts.seed);
  if (!kept) return 0;
  return cands[drawIndex(kept, cands, null, k, Number(opts.topP ?? 0), rng)].id;
}

export function sampleFromLogits(logits, recentTokens, opts = {}, rngBox = { state: 42 }) {
  return sampleLogitView(logits, recentTokens, opts, rngBox, false);
}

// Only the engine owns its temporary MAP_READ view. Host writes are
// discarded on unmap. Never modify logits supplied by SDK callers.
function sampleLogitView(logits, recentTokens, opts, rngBox, owned) {
  const n = logits.length;
  const temp = Number(opts.temperature ?? 0);
  const topK = Math.max(0, opts.topK | 0);
  const topP = Number(opts.topP ?? 0);
  const minP = Number(opts.minP ?? 0);
  const repeatPenalty = Number(opts.repeatPenalty ?? 1.0);

  if (opts.allowedMask && n >= 256 && logits instanceof Float32Array) {
    const domain = compactDomain(logits, opts.allowedMask, recentTokens, repeatPenalty);
    if (domain) {
      const index = sampleScores(domain.scores, temp, topK, topP, minP, rngBox, n);
      return index < 0 ? 0 : domain.ids[index];
    }
  }

  let scores = logits;
  if (repeatPenalty > 1.0 && recentTokens && recentTokens.length > 0) {
    if (!owned) scores = new Float32Array(logits);
    const seen = new Set(recentTokens);
    for (const tid of seen) {
      if (tid >= 0 && tid < n) penalizeAt(scores, tid, repeatPenalty);
    }
  }

  // Apply constrained token mask BEFORE greedy / softmax / top-k / top-p / min-p.
  scores = maskedScores(scores, opts.allowedMask, owned || scores !== logits);

  const index = sampleScores(scores, temp, topK, topP, minP, rngBox);
  return index < 0 ? 0 : index;
}

// Sample the spread to choose the bin width only. A power of two keeps
// distance scaling exact at bin boundaries. Even the widest regular
// bin ends below 512, well before exp underflows.
function distanceScale(scores, invT, maxS) {
  let spread = 0;
  for (let j = 0; j < 32; j++) {
    const v = scores[Math.floor((j + 0.5) * scores.length / 32)] * invT;
    if (Number.isFinite(v)) spread = Math.max(spread, maxS - v);
  }
  return 2 ** Math.max(2, Math.min(40, 10 - Math.floor(Math.log2(spread))));
}

// A large plateau can fill the whole draw. Include earlier IDs whose
// probabilities round to the same value even if their raw scores differ.
function peakDomain(scores, invT, maxS, thresh, k) {
  const ids = new Uint32Array(k);
  let count = 0;
  for (let i = 0; i < scores.length; i++) {
    const v = scores[i] * invT;
    if (v >= thresh && Math.exp(v - maxS) === 1) {
      ids[count++] = i;
      if (count === k) return ids;
    }
  }
  return null;
}

function distanceCounts(scores, invT, maxS, thresh, scale) {
  const counts = new Uint32Array(2048);
  for (let i = 0; i < scores.length; i++) {
    const v = scores[i] * invT;
    if (v >= thresh && Number.isFinite(v)) {
      const bin = (maxS - v) * scale;
      counts[bin < 2047 ? bin | 0 : 2047]++;
    }
  }
  return counts;
}

// Bucket distances from the best scaled score to avoid maintaining a
// large heap. Only trim to a superset of the exact top k, leaving the
// stable Float64 sampler to decide all probability ties.
function topDomain(scores, invT, maxS, thresh, k) {
  const scale = distanceScale(scores, invT, maxS);
  const counts = distanceCounts(scores, invT, maxS, thresh, scale);
  let size = 0;
  let end = 0;
  while (size < k && end < counts.length) size += counts[end++];
  // Include a guard bin so the first omitted probability is strictly
  // below the kth even after rounding. Never split the overflow bin.
  if (end < counts.length) size += counts[end++];
  if (size > 2 * k) {
    return counts[0] >= k ? peakDomain(scores, invT, maxS, thresh, k) : null;
  }
  const ids = new Uint32Array(size);
  const limit = end / scale;
  let next = 0;
  for (let i = 0; i < scores.length; i++) {
    const v = scores[i] * invT;
    if (v >= thresh && Number.isFinite(v) && (end === counts.length || maxS - v < limit)) {
      ids[next++] = i;
    }
  }
  return ids;
}

// With k=1 the only possible draw is the first ID whose rounded
// probability equals 1. Track the previous record: it bounds all IDs
// before the peak. Only a rounded tie can require revisiting that prefix.
function sampleTopOne(scores, invT, minP, rngBox) {
  let peak = -Infinity;
  let previous = -Infinity;
  let id = 0;
  for (let i = 0; i < scores.length; i++) {
    const v = scores[i] * invT;
    if (v > peak) {
      previous = peak;
      peak = v;
      id = i;
    }
  }
  if (!Number.isFinite(peak)) return -1;
  const threshold = minP > 0 ? Math.log(minP) + peak : -Infinity;
  if (threshold > peak) return -1;
  if (previous >= threshold && Math.exp(previous - peak) === 1) {
    for (let i = 0; i < id; i++) {
      const v = scores[i] * invT;
      if (v >= threshold && Math.exp(v - peak) === 1) {
        id = i;
        break;
      }
    }
  }
  // A positive-temperature draw still advances the stream exactly once.
  rngBox.state = xorshift32(rngBox.state);
  return id;
}

// -1 means fallback to global token zero, even when local index zero is allowed.
function sampleScores(scores, temp, topK, topP, minP, rngBox, vocab = scores.length) {
  const n = scores.length;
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
  if (topK === 1) return sampleTopOne(scores, invT, minP, rngBox);
  // Keep the peak scan inline so V8 OSR-compiles sampleScores to TurboFan
  // instead of idling at Maglev when temp > 0.
  let maxS = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = scores[i] * invT;
    if (v > maxS) maxS = v;
  }
  if (!Number.isFinite(maxS)) return -1;

  const thresh = minP > 0 ? Math.log(minP) + maxS : -Infinity;
  // Use the local score count, which can be much smaller than the
  // vocabulary after masking. Tiny k favors a heap, very wide k radix.
  if (topK >= 512 && topK * 192 >= n && topK * 4 <= n) {
    const domain = topDomain(scores, invT, maxS, thresh, topK);
    if (domain) return sampleFiltered(scores, domain, invT, maxS, topK, topP, rngBox);
  }
  const bounded = topK > 0 && vocab >= 128 && topK * 8 <= vocab;
  const cands = bounded
    ? boundedCandidates(scores, invT, maxS, thresh, topK)
    : fullCandidates(scores, invT, maxS, thresh);
  if (!cands) return sampleWide(scores, invT, maxS, thresh, topK, topP, rngBox);
  if (cands.length === 0) return -1;
  cands.sort(candidateOrder);
  return cands[drawIndex(cands.length, cands, null, topK, topP, rngBox)].id;
}

// Keep the same sum order for indexed probabilities, a contiguous Float64
// prefix, and the object shortlist. Avoid an indirect call for each term.
function drawIndex(count, values, order, topK, topP, rngBox) {
  const flat = !order && values instanceof Float64Array;
  let kLen = topK > 0 ? Math.min(topK, count) : count;
  let sum = 0;
  for (let i = 0; i < kLen; i++) sum += order ? values[order[i]] : flat ? values[i] : values[i].p;
  if (topP > 0 && topP < 1.0 && sum > 0) {
    let cum = 0;
    let keep = 0;
    let keptSum = 0;
    for (let i = 0; i < kLen; i++) {
      const p = order ? values[order[i]] : flat ? values[i] : values[i].p;
      keptSum += p;
      cum += p / sum;
      keep = i + 1;
      if (cum >= topP) break;
    }
    kLen = keep;
    sum = keptSum;
  }

  rngBox.state = xorshift32(rngBox.state);
  const r = (rngBox.state / 4294967296.0) * sum;
  let acc = 0;
  for (let i = 0; i < kLen; i++) {
    acc += order ? values[order[i]] : flat ? values[i] : values[i].p;
    if (r <= acc) return i;
  }
  return 0;
}

// ---- WebGPU Llama/Qwen2 Engine ----

function padTo4(u8) {
  const rem = u8.byteLength & 3;
  if (rem === 0) return u8;
  const out = new Uint8Array(u8.byteLength + (4 - rem));
  out.set(u8);
  return out;
}

function dequantRowByType(u8, tcode, absOffset, cols, target) {
  switch (tcode) {
    case GGML_TYPES.F32: {
      const out = target ?? new Float32Array(cols);
      const dv = new DataView(u8.buffer, u8.byteOffset + absOffset, cols * 4);
      for (let i = 0; i < cols; i++) out[i] = dv.getFloat32(i * 4, true);
      return out;
    }
    case GGML_TYPES.F16:
      return dequantF16Into(u8, absOffset, cols, target);
    case GGML_TYPES.Q4_0:
      return dequantQ4_0Into(u8, absOffset, cols, target);
    case GGML_TYPES.Q4_1:
      return dequantQ4_1Into(u8, absOffset, cols, target);
    case GGML_TYPES.Q8_0:
      return dequantQ8_0Into(u8, absOffset, cols, target);
    case GGML_TYPES.Q4_K:
      return dequantQ4_KInto(u8, absOffset, cols, target);
    case GGML_TYPES.Q6_K:
      return dequantQ6_KInto(u8, absOffset, cols, target);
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

// A second dispatch pays for itself only on large candidate sets.
const PARALLEL_SAMPLING_MIN = 8192;
const PARALLEL_ARGMAX_MIN = 7168;
const PARALLEL_SPARSE_MIN = 4096;
const MAX_ARGMAX_GROUPS = 128;

const SDPA_LOG2E = 1.4426950408889634;
const SDPA_LN2 = 0.6931471805599453;
const FAST_SDPA_SG_MIN_WGROUPS = 64;
const FAST_SDPA_CORE_MIN_WGROUPS = 128;

function gqaSdpaFastGroup(heads, kvHeads, headDim) {
  if ((headDim !== 64 && headDim !== 128) || kvHeads <= 0 || heads % kvHeads !== 0) return 0;
  const g = heads / kvHeads;
  return g >= 1 && g <= 8 ? g : 0;
}

// Optional subgroup-accelerated GQA-coalesced split SDPA (headDim 64/128, group 1..8).
// Shares one coalesced K/V load across all query heads in a KV group and eliminates
// workgroup barriers from the inner token loop via 16-lane subgroupShuffleXor.
// Writes gm in natural log units so exported merge_sdpa stays unchanged.
function gqaSdpaSubgroupsSource(headDim, headGroup) {
  const wgSize = 128;
  const toks = wgSize >> 4;
  const useVec2 = headDim === 64;
  const vecType = useVec2 ? 'vec2<u32>' : 'vec4<u32>';
  const kvStride = headDim / (useVec2 ? 4 : 8);
  const qVec4s = headDim / 4;
  const elemsPerLane = useVec2 ? 4 : 8;
  const gArr = Array.from({ length: headGroup }, (_, g) => g);
  return /* wgsl */ `
enable subgroups;
struct Params { n_heads: u32, n_kv_heads: u32, head_dim: u32, seq_len: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<${vecType}>;
@group(0) @binding(3) var<storage, read> v_cache: array<${vecType}>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> q_sh: array<vec4<f32>, ${headGroup * qVec4s}>;
var<workgroup> sh_m: array<f32, ${headGroup * toks}>;
var<workgroup> sh_l: array<f32, ${headGroup * toks}>;
var<workgroup> sh_w: array<f32, ${headGroup * toks}>;
var<workgroup> sh_v: array<f32, ${wgSize * 4}>;

fn hsum16(x: f32) -> f32 {
  var v = x;
  v += subgroupShuffleXor(v, 8u);
  v += subgroupShuffleXor(v, 4u);
  v += subgroupShuffleXor(v, 2u);
  v += subgroupShuffleXor(v, 1u);
  return v;
}

@compute @workgroup_size(${wgSize})
fn main(@builtin(num_workgroups) grid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let kvh = wgid.x;
  let tid = lid.x;
  let t_sub = tid >> 4u;
  let d_lane = tid & 15u;
  let h0 = kvh * ${headGroup}u;
  let kv_stride = params.n_kv_heads * ${kvStride}u;
  let scale = inverseSqrt(${headDim}.0) * ${SDPA_LOG2E};
  for (var qi = tid; qi < ${headGroup * qVec4s}u; qi += ${wgSize}u) {
    q_sh[qi] = q[h0 * ${qVec4s}u + qi] * scale;
  }
  workgroupBarrier();
  ${gArr.map(g => useVec2
    ? `var m_${g} = -3.402823466e38; var l_${g} = 0.0; var va0_${g} = vec4<f32>(0.0);`
    : `var m_${g} = -3.402823466e38; var l_${g} = 0.0; var va0_${g} = vec4<f32>(0.0); var va1_${g} = vec4<f32>(0.0);`).join('\n  ')}

  // Safe in u32 for seq_len < 67M (grid.y <= 64); avoids tiles/min loop overhead on DXC/NVIDIA.
  let start = (params.seq_len * wgid.y) / grid.y;
  let end = (params.seq_len * (wgid.y + 1u)) / grid.y;
  let q_off = d_lane${useVec2 ? '' : ' * 2u'};
  var ts = start;
  while (ts < end) {
    let t = ts + t_sub;
    let vt = t < end;
    var kv = ${vecType}(0u);
    var vv = ${vecType}(0u);
    if (vt) {
      let kvb = t * kv_stride + kvh * ${kvStride}u + d_lane;
      kv = k_cache[kvb];
      vv = v_cache[kvb];
    }
    let k0 = vec4<f32>(unpack2x16float(kv.x), unpack2x16float(kv.y));
    ${useVec2 ? '' : 'let k1 = vec4<f32>(unpack2x16float(kv.z), unpack2x16float(kv.w));'}
    let v0 = vec4<f32>(unpack2x16float(vv.x), unpack2x16float(vv.y));
    ${useVec2 ? '' : 'let v1 = vec4<f32>(unpack2x16float(vv.z), unpack2x16float(vv.w));'}
    ${gArr.map(g => `{
      let p = select(0.0, dot(q_sh[${g * qVec4s}u + q_off], k0)${useVec2 ? '' : ` + dot(q_sh[${g * qVec4s}u + q_off + 1u], k1)`}, vt);
      let s = hsum16(p);
      if (vt) {
        let nm = max(m_${g}, s);
        let a = select(0.0, exp2(m_${g} - nm), l_${g} > 0.0);
        let w = exp2(s - nm);
        m_${g} = nm; l_${g} = l_${g} * a + w;
        va0_${g} = va0_${g} * a + w * v0;
        ${useVec2 ? '' : `va1_${g} = va1_${g} * a + w * v1;`}
      }
    }`).join('\n    ')}
    ts += ${toks}u;
  }

  ${gArr.map(g => `if (d_lane == 0u) { sh_m[${g * toks}u + t_sub] = m_${g}; sh_l[${g * toks}u + t_sub] = l_${g}; }`).join(' ')}
  workgroupBarrier();
  if (tid < ${headGroup}u) {
    let mb = tid * ${toks}u;
    var gm = -3.402823466e38;
    for (var k = 0u; k < ${toks}u; k++) { if (sh_l[mb + k] > 0.0) { gm = max(gm, sh_m[mb + k]); } }
    var gl = 0.0;
    for (var k = 0u; k < ${toks}u; k++) {
      let li = sh_l[mb + k];
      let w = select(0.0, exp2(sh_m[mb + k] - gm), li > 0.0);
      sh_w[mb + k] = w; gl += w * li;
    }
    let ob = ((h0 + tid) * grid.y + wgid.y) * ${headDim + 2}u;
    out[ob + ${headDim}u] = gm * ${SDPA_LN2};
    out[ob + ${headDim + 1}u] = gl;
  }
  workgroupBarrier();
  ${gArr.map(g => `{
    let wf = sh_w[${g * toks}u + t_sub];
    let c0 = va0_${g} * wf;
    let ob = ((h0 + ${g}u) * grid.y + wgid.y) * ${headDim + 2}u;
    let d0 = d_lane * ${elemsPerLane}u;
    sh_v[tid] = c0.x; sh_v[${wgSize}u + tid] = c0.y; sh_v[${wgSize * 2}u + tid] = c0.z; sh_v[${wgSize * 3}u + tid] = c0.w;
    workgroupBarrier();
    if (t_sub == 0u) {
      var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
      for (var k = 0u; k < ${toks}u; k++) { let i = k * 16u + d_lane; s0 += sh_v[i]; s1 += sh_v[${wgSize}u + i]; s2 += sh_v[${wgSize * 2}u + i]; s3 += sh_v[${wgSize * 3}u + i]; }
      out[ob + d0] = s0; out[ob + d0 + 1u] = s1; out[ob + d0 + 2u] = s2; out[ob + d0 + 3u] = s3;
    }
    workgroupBarrier();
    ${useVec2 ? '' : `
    let c1 = va1_${g} * wf;
    sh_v[tid] = c1.x; sh_v[${wgSize}u + tid] = c1.y; sh_v[${wgSize * 2}u + tid] = c1.z; sh_v[${wgSize * 3}u + tid] = c1.w;
    workgroupBarrier();
    if (t_sub == 0u) {
      var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
      for (var k = 0u; k < ${toks}u; k++) { let i = k * 16u + d_lane; s0 += sh_v[i]; s1 += sh_v[${wgSize}u + i]; s2 += sh_v[${wgSize * 2}u + i]; s3 += sh_v[${wgSize * 3}u + i]; }
      out[ob + d0 + 4u] = s0; out[ob + d0 + 5u] = s1; out[ob + d0 + 6u] = s2; out[ob + d0 + 7u] = s3;
    }
    workgroupBarrier();`}
  }`).join('')}
}`;
}

// Core WGSL 1.0 fallback (no subgroup extension required) for GQA-coalesced split SDPA.
function gqaSdpaCoreSource(headDim, headGroup) {
  const wgSize = 128;
  const toks = wgSize >> 4;
  const useVec2 = headDim === 64;
  const vecType = useVec2 ? 'vec2<u32>' : 'vec4<u32>';
  const kvStride = headDim / (useVec2 ? 4 : 8);
  const qVec4s = headDim / 4;
  const elemsPerLane = useVec2 ? 4 : 8;
  const dotSlots = Math.max(headGroup, 4) * wgSize;
  const gArr = Array.from({ length: headGroup }, (_, g) => g);
  return /* wgsl */ `
struct Params { n_heads: u32, n_kv_heads: u32, head_dim: u32, seq_len: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<${vecType}>;
@group(0) @binding(3) var<storage, read> v_cache: array<${vecType}>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> q_sh: array<vec4<f32>, ${headGroup * qVec4s}>;
var<workgroup> dot_sh: array<f32, ${dotSlots}>;
var<workgroup> w_sh: array<f32, ${headGroup * toks}>;
var<workgroup> m_sh: array<f32, ${headGroup}>;
var<workgroup> l_sh: array<f32, ${headGroup}>;
var<workgroup> alpha_sh: array<f32, ${headGroup}>;

@compute @workgroup_size(${wgSize})
fn main(@builtin(num_workgroups) grid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let kvh = wgid.x;
  let tid = lid.x;
  let t_sub = tid >> 4u;
  let d_lane = tid & 15u;
  let h0 = kvh * ${headGroup}u;
  let kv_stride = params.n_kv_heads * ${kvStride}u;
  let scale = inverseSqrt(${headDim}.0) * ${SDPA_LOG2E};
  for (var qi = tid; qi < ${headGroup * qVec4s}u; qi += ${wgSize}u) {
    q_sh[qi] = q[h0 * ${qVec4s}u + qi] * scale;
  }
  if (tid < ${headGroup}u) {
    m_sh[tid] = -3.402823466e38;
    l_sh[tid] = 0.0;
    alpha_sh[tid] = 0.0;
  }
  workgroupBarrier();

  // Safe in u32 for seq_len < 67M (grid.y <= 64); avoids tiles/min loop overhead on DXC/NVIDIA.
  let start = (params.seq_len * wgid.y) / grid.y;
  let end = (params.seq_len * (wgid.y + 1u)) / grid.y;
  let q_off = d_lane${useVec2 ? '' : ' * 2u'};
  ${gArr.map(g => useVec2
    ? `var va0_${g} = vec4<f32>(0.0);`
    : `var va0_${g} = vec4<f32>(0.0); var va1_${g} = vec4<f32>(0.0);`).join('\n  ')}

  var ts = start;
  while (ts < end) {
    let t = ts + t_sub;
    let vt = t < end;
    let kvb = t * kv_stride + kvh * ${kvStride}u + d_lane;
    ${gArr.map(g => `var p_${g}: f32 = 0.0;`).join(' ')}
    if (vt) {
      let kv = k_cache[kvb];
      let k0 = vec4<f32>(unpack2x16float(kv.x), unpack2x16float(kv.y));
      ${useVec2 ? '' : 'let k1 = vec4<f32>(unpack2x16float(kv.z), unpack2x16float(kv.w));'}
      ${gArr.map(g => `p_${g} = dot(q_sh[${g * qVec4s}u + q_off], k0)${useVec2 ? '' : ` + dot(q_sh[${g * qVec4s}u + q_off + 1u], k1)`};`).join(' ')}
    }
    ${gArr.map(g => `dot_sh[${g * wgSize}u + tid] = p_${g};`).join(' ')}
    workgroupBarrier();
    if (d_lane < 8u) { ${gArr.map(g => `dot_sh[${g * wgSize}u + tid] += dot_sh[${g * wgSize}u + tid + 8u];`).join(' ')} }
    workgroupBarrier();
    if (d_lane < 4u) { ${gArr.map(g => `dot_sh[${g * wgSize}u + tid] += dot_sh[${g * wgSize}u + tid + 4u];`).join(' ')} }
    workgroupBarrier();
    if (d_lane < 2u) { ${gArr.map(g => `dot_sh[${g * wgSize}u + tid] += dot_sh[${g * wgSize}u + tid + 2u];`).join(' ')} }
    workgroupBarrier();
    if (tid < ${headGroup}u) {
      let base = tid * ${wgSize}u;
      var nm = m_sh[tid];
      for (var k = 0u; k < ${toks}u; k++) {
        if (ts + k < end) { nm = max(nm, dot_sh[base + k * 16u] + dot_sh[base + k * 16u + 1u]); }
      }
      let alpha = select(0.0, exp2(m_sh[tid] - nm), l_sh[tid] > 0.0);
      alpha_sh[tid] = alpha; m_sh[tid] = nm;
      var nl = l_sh[tid] * alpha;
      let wb = tid * ${toks}u;
      for (var k = 0u; k < ${toks}u; k++) {
        let s = dot_sh[base + k * 16u] + dot_sh[base + k * 16u + 1u];
        let w = select(0.0, exp2(s - nm), ts + k < end);
        w_sh[wb + k] = w; nl += w;
      }
      l_sh[tid] = nl;
    }
    workgroupBarrier();
    ${gArr.map(g => `let a_${g} = alpha_sh[${g}u]; va0_${g} *= a_${g};${useVec2 ? '' : ` va1_${g} *= a_${g};`}`).join(' ')}
    if (vt) {
      let vv = v_cache[kvb];
      let v0 = vec4<f32>(unpack2x16float(vv.x), unpack2x16float(vv.y));
      ${useVec2 ? '' : 'let v1 = vec4<f32>(unpack2x16float(vv.z), unpack2x16float(vv.w));'}
      ${gArr.map(g => `let w_${g} = w_sh[${g * toks}u + t_sub]; va0_${g} += w_${g} * v0;${useVec2 ? '' : ` va1_${g} += w_${g} * v1;`}`).join('\n      ')}
    }
    ts += ${toks}u;
  }

  ${gArr.map(g => `{
    let ob = ((h0 + ${g}u) * grid.y + wgid.y) * ${headDim + 2}u;
    let d0 = d_lane * ${elemsPerLane}u;
    dot_sh[tid] = va0_${g}.x; dot_sh[${wgSize}u + tid] = va0_${g}.y; dot_sh[${wgSize * 2}u + tid] = va0_${g}.z; dot_sh[${wgSize * 3}u + tid] = va0_${g}.w;
    workgroupBarrier();
    if (t_sub == 0u) {
      var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
      for (var k = 0u; k < ${toks}u; k++) { let i = k * 16u + d_lane; s0 += dot_sh[i]; s1 += dot_sh[${wgSize}u + i]; s2 += dot_sh[${wgSize * 2}u + i]; s3 += dot_sh[${wgSize * 3}u + i]; }
      out[ob + d0] = s0; out[ob + d0 + 1u] = s1; out[ob + d0 + 2u] = s2; out[ob + d0 + 3u] = s3;
    }
    workgroupBarrier();
    ${useVec2 ? '' : `
    dot_sh[tid] = va1_${g}.x; dot_sh[${wgSize}u + tid] = va1_${g}.y; dot_sh[${wgSize * 2}u + tid] = va1_${g}.z; dot_sh[${wgSize * 3}u + tid] = va1_${g}.w;
    workgroupBarrier();
    if (t_sub == 0u) {
      var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
      for (var k = 0u; k < ${toks}u; k++) { let i = k * 16u + d_lane; s0 += dot_sh[i]; s1 += dot_sh[${wgSize}u + i]; s2 += dot_sh[${wgSize * 2}u + i]; s3 += dot_sh[${wgSize * 3}u + i]; }
      out[ob + d0 + 4u] = s0; out[ob + d0 + 5u] = s1; out[ob + d0 + 6u] = s2; out[ob + d0 + 7u] = s3;
    }
    workgroupBarrier();`}
  }`).join('')}
  if (tid < ${headGroup}u) {
    let ob = ((h0 + tid) * grid.y + wgid.y) * ${headDim + 2}u;
    out[ob + ${headDim}u] = m_sh[tid] * ${SDPA_LN2};
    out[ob + ${headDim + 1}u] = l_sh[tid];
  }
}`;
}

// ---- Batched Prefill Kernels (Shared-Memory Dequant-Once GEMM + Split-K + Batch Aux) ----

const BATCH_PREFILL_CHUNK = 64;
const PREFILL_GEMM_TYPES = new Set([
  GGML_TYPES.F16, GGML_TYPES.Q4_0, GGML_TYPES.Q4_1,
  GGML_TYPES.Q8_0, GGML_TYPES.Q4_K, GGML_TYPES.Q6_K,
]);

function prefillGemmConfig(hasF16, maxWgShMem, cols) {
  if (hasF16 && maxWgShMem >= 21120 && cols % 128 === 0) {
    return { tileM: 16, tileR: 64, mpt: 4, rpt: 2, kPairs: 2, useF16: true };
  }
  if (hasF16) {
    return { tileM: 16, tileR: 64, mpt: 4, rpt: 2, kPairs: 1, useF16: true };
  }
  return { tileM: 16, tileR: 32, mpt: 4, rpt: 2, kPairs: 1, useF16: false };
}

function prefillGemmSplitK(cols, rows, m, cfg) {
  const np = cols >> 6;
  const maxByCols = Math.max(1, np >> 1);
  // Target high SM occupancy even on 4096-row projections and deep-K ffn_down.
  const want = m <= 16 ? 8 : 4;
  return Math.min(want, maxByCols);
}

function prefillGemmPipeName(type, cfg) {
  return `prefill_gemm_t${type}_${cfg.useF16 ? 'h' : 'f'}_r${cfg.tileR}_k${cfg.kPairs}`;
}

function prefillGemmLoader(type, T, wStride) {
  const V = `vec4<${T}>`;
  if (type === GGML_TYPES.F16) {
    return /* wgsl */ `
fn load64_to_sh(gr: u32, wp: u32, wb_out: u32, cols: u32) {
  let wi = gr * (cols >> 1u) + (wp << 5u);
  for (var k = 0u; k < 16u; k++) {
    let p0 = unpack2x16float(w_bytes[wi + k * 2u]);
    let p1 = unpack2x16float(w_bytes[wi + k * 2u + 1u]);
    w_sh[wb_out + k] = ${V}(vec4<f32>(p0, p1));
  }
}`;
  }
  if (type === GGML_TYPES.Q4_0) {
    return /* wgsl */ `
fn load64_to_sh(gr: u32, wp: u32, wb_out: u32, cols: u32) {
  let row_wi = (cols >> 6u) * 9u;
  let wi = gr * row_wi + wp * 9u;
  let w0 = w_bytes[wi]; let w1 = w_bytes[wi+1u]; let w2 = w_bytes[wi+2u]; let w3 = w_bytes[wi+3u];
  let w4 = w_bytes[wi+4u]; let w5 = w_bytes[wi+5u]; let w6 = w_bytes[wi+6u]; let w7 = w_bytes[wi+7u]; let w8 = w_bytes[wi+8u];
  let d0 = unpack2x16float(w0).x; let d1 = unpack2x16float(w4 >> 16u).x;
  let q00 = (w0 >> 16u) | (w1 << 16u); let q01 = (w1 >> 16u) | (w2 << 16u);
  let q02 = (w2 >> 16u) | (w3 << 16u); let q03 = (w3 >> 16u) | (w4 << 16u);
  let m = 0x0f0f0f0fu; let s0 = 255.0 * d0; let o0 = -8.0 * d0; let s1 = 255.0 * d1; let o1 = -8.0 * d1;
  w_sh[wb_out]      = ${V}(unpack4x8unorm(q00 & m) * s0 + o0);
  w_sh[wb_out + 1u] = ${V}(unpack4x8unorm(q01 & m) * s0 + o0);
  w_sh[wb_out + 2u] = ${V}(unpack4x8unorm(q02 & m) * s0 + o0);
  w_sh[wb_out + 3u] = ${V}(unpack4x8unorm(q03 & m) * s0 + o0);
  w_sh[wb_out + 4u] = ${V}(unpack4x8unorm((q00 >> 4u) & m) * s0 + o0);
  w_sh[wb_out + 5u] = ${V}(unpack4x8unorm((q01 >> 4u) & m) * s0 + o0);
  w_sh[wb_out + 6u] = ${V}(unpack4x8unorm((q02 >> 4u) & m) * s0 + o0);
  w_sh[wb_out + 7u] = ${V}(unpack4x8unorm((q03 >> 4u) & m) * s0 + o0);
  w_sh[wb_out + 8u]  = ${V}(unpack4x8unorm(w5 & m) * s1 + o1);
  w_sh[wb_out + 9u]  = ${V}(unpack4x8unorm(w6 & m) * s1 + o1);
  w_sh[wb_out + 10u] = ${V}(unpack4x8unorm(w7 & m) * s1 + o1);
  w_sh[wb_out + 11u] = ${V}(unpack4x8unorm(w8 & m) * s1 + o1);
  w_sh[wb_out + 12u] = ${V}(unpack4x8unorm((w5 >> 4u) & m) * s1 + o1);
  w_sh[wb_out + 13u] = ${V}(unpack4x8unorm((w6 >> 4u) & m) * s1 + o1);
  w_sh[wb_out + 14u] = ${V}(unpack4x8unorm((w7 >> 4u) & m) * s1 + o1);
  w_sh[wb_out + 15u] = ${V}(unpack4x8unorm((w8 >> 4u) & m) * s1 + o1);
}`;
  }
  if (type === GGML_TYPES.Q4_1) {
    return /* wgsl */ `
fn load64_to_sh(gr: u32, wp: u32, wb_out: u32, cols: u32) {
  let wi = gr * ((cols >> 5u) * 5u) + wp * 10u;
  let m = 0x0f0f0f0fu;
  let dm0 = unpack2x16float(w_bytes[wi]);
  let a0 = w_bytes[wi+1u]; let a1 = w_bytes[wi+2u]; let a2 = w_bytes[wi+3u]; let a3 = w_bytes[wi+4u];
  let s0 = dm0.x * 255.0; let o0 = dm0.y;
  w_sh[wb_out]      = ${V}(unpack4x8unorm(a0 & m) * s0 + o0);
  w_sh[wb_out + 1u] = ${V}(unpack4x8unorm(a1 & m) * s0 + o0);
  w_sh[wb_out + 2u] = ${V}(unpack4x8unorm(a2 & m) * s0 + o0);
  w_sh[wb_out + 3u] = ${V}(unpack4x8unorm(a3 & m) * s0 + o0);
  w_sh[wb_out + 4u] = ${V}(unpack4x8unorm((a0 >> 4u) & m) * s0 + o0);
  w_sh[wb_out + 5u] = ${V}(unpack4x8unorm((a1 >> 4u) & m) * s0 + o0);
  w_sh[wb_out + 6u] = ${V}(unpack4x8unorm((a2 >> 4u) & m) * s0 + o0);
  w_sh[wb_out + 7u] = ${V}(unpack4x8unorm((a3 >> 4u) & m) * s0 + o0);
  let dm1 = unpack2x16float(w_bytes[wi+5u]);
  let b0 = w_bytes[wi+6u]; let b1 = w_bytes[wi+7u]; let b2 = w_bytes[wi+8u]; let b3 = w_bytes[wi+9u];
  let s1 = dm1.x * 255.0; let o1 = dm1.y;
  w_sh[wb_out + 8u]  = ${V}(unpack4x8unorm(b0 & m) * s1 + o1);
  w_sh[wb_out + 9u]  = ${V}(unpack4x8unorm(b1 & m) * s1 + o1);
  w_sh[wb_out + 10u] = ${V}(unpack4x8unorm(b2 & m) * s1 + o1);
  w_sh[wb_out + 11u] = ${V}(unpack4x8unorm(b3 & m) * s1 + o1);
  w_sh[wb_out + 12u] = ${V}(unpack4x8unorm((b0 >> 4u) & m) * s1 + o1);
  w_sh[wb_out + 13u] = ${V}(unpack4x8unorm((b1 >> 4u) & m) * s1 + o1);
  w_sh[wb_out + 14u] = ${V}(unpack4x8unorm((b2 >> 4u) & m) * s1 + o1);
  w_sh[wb_out + 15u] = ${V}(unpack4x8unorm((b3 >> 4u) & m) * s1 + o1);
}`;
  }
  if (type === GGML_TYPES.Q8_0) {
    return /* wgsl */ `
fn unpack4i8(w: u32) -> vec4<f32> {
  let u = vec4<u32>(w & 255u, (w >> 8u) & 255u, (w >> 16u) & 255u, w >> 24u);
  return vec4<f32>((bitcast<vec4<i32>>(u << vec4<u32>(24u))) >> vec4<u32>(24u));
}
fn load64_to_sh(gr: u32, wp: u32, wb_out: u32, cols: u32) {
  // 2 contiguous Q8_0 blocks = 68 bytes = 17 aligned u32 words.
  let wi = gr * ((cols >> 6u) * 17u) + wp * 17u;
  let w0 = w_bytes[wi]; let w1 = w_bytes[wi+1u]; let w2 = w_bytes[wi+2u]; let w3 = w_bytes[wi+3u];
  let w4 = w_bytes[wi+4u]; let w5 = w_bytes[wi+5u]; let w6 = w_bytes[wi+6u]; let w7 = w_bytes[wi+7u]; let w8 = w_bytes[wi+8u];
  let d0 = unpack2x16float(w0).x;
  w_sh[wb_out]      = ${V}(unpack4i8((w0 >> 16u) | (w1 << 16u)) * d0);
  w_sh[wb_out + 1u] = ${V}(unpack4i8((w1 >> 16u) | (w2 << 16u)) * d0);
  w_sh[wb_out + 2u] = ${V}(unpack4i8((w2 >> 16u) | (w3 << 16u)) * d0);
  w_sh[wb_out + 3u] = ${V}(unpack4i8((w3 >> 16u) | (w4 << 16u)) * d0);
  w_sh[wb_out + 4u] = ${V}(unpack4i8((w4 >> 16u) | (w5 << 16u)) * d0);
  w_sh[wb_out + 5u] = ${V}(unpack4i8((w5 >> 16u) | (w6 << 16u)) * d0);
  w_sh[wb_out + 6u] = ${V}(unpack4i8((w6 >> 16u) | (w7 << 16u)) * d0);
  w_sh[wb_out + 7u] = ${V}(unpack4i8((w7 >> 16u) | (w8 << 16u)) * d0);
  let d1 = unpack2x16float(w8 >> 16u).x;
  w_sh[wb_out + 8u]  = ${V}(unpack4i8(w_bytes[wi+9u]) * d1);
  w_sh[wb_out + 9u]  = ${V}(unpack4i8(w_bytes[wi+10u]) * d1);
  w_sh[wb_out + 10u] = ${V}(unpack4i8(w_bytes[wi+11u]) * d1);
  w_sh[wb_out + 11u] = ${V}(unpack4i8(w_bytes[wi+12u]) * d1);
  w_sh[wb_out + 12u] = ${V}(unpack4i8(w_bytes[wi+13u]) * d1);
  w_sh[wb_out + 13u] = ${V}(unpack4i8(w_bytes[wi+14u]) * d1);
  w_sh[wb_out + 14u] = ${V}(unpack4i8(w_bytes[wi+15u]) * d1);
  w_sh[wb_out + 15u] = ${V}(unpack4i8(w_bytes[wi+16u]) * d1);
}`;
  }
  if (type === GGML_TYPES.Q4_K) {
    return /* wgsl */ `
fn k4_s(s0: u32, s1: u32, s2: u32, j: u32) -> vec2<f32> {
  var sc: u32; var mn: u32;
  if (j < 4u) { let sh = j * 8u; sc = (s0 >> sh) & 63u; mn = (s1 >> sh) & 63u; }
  else { let sh = (j - 4u) * 8u; let m4 = (s2 >> sh) & 0xffu; sc = (m4 & 15u) | (((s0 >> sh) & 0xc0u) >> 2u); mn = (m4 >> 4u) | (((s1 >> sh) & 0xc0u) >> 2u); }
  return vec2<f32>(f32(sc), f32(mn));
}
fn load64_to_sh(gr: u32, wp: u32, wb_out: u32, cols: u32) {
  let b = wp >> 2u; let g = wp & 3u;
  let bwi = gr * ((cols >> 8u) * 36u) + b * 36u;
  let dm = unpack2x16float(w_bytes[bwi]);
  let s0 = w_bytes[bwi+1u]; let s1 = w_bytes[bwi+2u]; let s2 = w_bytes[bwi+3u];
  let sm1 = k4_s(s0, s1, s2, g << 1u);
  let sm2 = k4_s(s0, s1, s2, (g << 1u) + 1u);
  let d1 = dm.x * sm1.x * 255.0; let m1 = -dm.y * sm1.y;
  let d2 = dm.x * sm2.x * 255.0; let m2 = -dm.y * sm2.y;
  let qwi = bwi + 4u + (g << 3u);
  let m = 0x0f0f0f0fu;
  for (var k = 0u; k < 8u; k++) {
    let q = w_bytes[qwi + k];
    w_sh[wb_out + k]      = ${V}(unpack4x8unorm(q & m) * d1 + m1);
    w_sh[wb_out + 8u + k] = ${V}(unpack4x8unorm((q >> 4u) & m) * d2 + m2);
  }
}`;
  }
  // GGML_TYPES.Q6_K
  return /* wgsl */ `
fn r32(boff: u32) -> u32 {
  let wi = boff >> 2u;
  return select((w_bytes[wi] >> 16u) | (w_bytes[wi+1u] << 16u), w_bytes[wi], (boff & 2u) == 0u);
}
fn rf16(boff: u32) -> f32 {
  let wi = boff >> 2u;
  return unpack2x16float(w_bytes[wi] >> ((boff & 2u) * 8u)).x;
}
fn si8(u: u32) -> f32 {
  return f32((bitcast<i32>(u << 24u)) >> 24u);
}
fn load64_to_sh(gr: u32, wp: u32, wb_out: u32, cols: u32) {
  let b = wp >> 2u; let half = (wp >> 1u) & 1u; let is_hi = (wp & 1u) != 0u;
  let boff = gr * ((cols >> 8u) * 210u) + b * 210u;
  let d = rf16(boff + 208u);
  let sc0w = r32(boff + 192u + half * 8u);
  let sc1w = r32(boff + 192u + half * 8u + 4u);
  let m0 = 0x0f0f0f0fu; let m3 = 0x03030303u;
  for (var k = 0u; k < 8u; k++) {
    let o = k << 2u;
    let ql0w = r32(boff + half * 64u + o);
    let ql1w = r32(boff + half * 64u + 32u + o);
    let qhw = r32(boff + 128u + half * 32u + o);
    let sl = select(0u, 8u, k >= 4u);
    if (!is_hi) {
      let s0 = d * si8(sc0w >> sl); let s1 = d * si8(sc0w >> (16u + sl));
      w_sh[wb_out + k]      = ${V}(s0 * (unpack4x8unorm((ql0w & m0) | ((qhw & m3) << 4u)) * 255.0 - 32.0));
      w_sh[wb_out + 8u + k] = ${V}(s1 * (unpack4x8unorm((ql1w & m0) | (((qhw >> 2u) & m3) << 4u)) * 255.0 - 32.0));
    } else {
      let s2 = d * si8(sc1w >> sl); let s3 = d * si8(sc1w >> (16u + sl));
      w_sh[wb_out + k]      = ${V}(s2 * (unpack4x8unorm(((ql0w >> 4u) & m0) | (((qhw >> 4u) & m3) << 4u)) * 255.0 - 32.0));
      w_sh[wb_out + 8u + k] = ${V}(s3 * (unpack4x8unorm(((ql1w >> 4u) & m0) | (((qhw >> 6u) & m3) << 4u)) * 255.0 - 32.0));
    }
  }
}`;
}

function prefillGemmSource(type, cfg) {
  const { tileM, tileR, mpt, rpt, kPairs, useF16 } = cfg;
  const mG = tileM / mpt;
  const rG = tileR / rpt;
  const wg = mG * rG;
  const BK4 = kPairs * 16;
  const xStride = BK4 + 1;
  const wStride = BK4 + 1;
  const T = useF16 ? 'f16' : 'f32';
  const V = `vec4<${T}>`;
  const mL = Array.from({ length: mpt }, (_, i) => i);
  const rL = Array.from({ length: rpt }, (_, i) => i);
  return `${useF16 ? 'enable f16;\n' : ''}
struct Params { rows: u32, cols: u32, m_tokens: u32, split_k: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> x_sh: array<${V}, ${tileM * xStride}>;
var<workgroup> w_sh: array<${V}, ${tileR * wStride}>;
${prefillGemmLoader(type, T, wStride)}

@compute @workgroup_size(${wg})
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let mg = tid % ${mG}u;
  let rg = tid / ${mG}u;
  let row0 = wgid.x * ${tileR}u;
  let m0 = wgid.y * ${tileM}u;
  let sk = max(1u, params.split_k);
  let cols_v4 = params.cols >> 2u;
  let np = params.cols >> 6u;
  let p_start = (np * wgid.z) / sk;
  let p_end = (np * (wgid.z + 1u)) / sk;
  ${rL.map(r => mL.map(m => `var a_${r}_${m}: f32 = 0.0;`).join(' ')).join('\n  ')}
  var p = p_start;
  while (p < p_end) {
    let xb = p << 4u;
    for (var i = tid; i < ${tileM * BK4}u; i += ${wg}u) {
      let lm = i / ${BK4}u; let lc = i - lm * ${BK4}u; let gm = m0 + lm;
      let val = select(vec4<f32>(0.0), x[gm * cols_v4 + xb + lc], gm < params.m_tokens && (p + (lc >> 4u)) < p_end);
      x_sh[lm * ${xStride}u + lc] = ${V}(val);
    }
    for (var j = tid; j < ${tileR * kPairs}u; j += ${wg}u) {
      let lr = ${kPairs === 1 ? 'j' : `j / ${kPairs}u`};
      let kp = ${kPairs === 1 ? '0u' : `j - lr * ${kPairs}u`};
      let gr = row0 + lr; let wp = p + kp; let wb_out = lr * ${wStride}u + kp * 16u;
      if (gr < params.rows && wp < p_end) {
        load64_to_sh(gr, wp, wb_out, params.cols);
      } else {
        for (var k = 0u; k < 16u; k++) { w_sh[wb_out + k] = ${V}(0.0); }
      }
    }
    workgroupBarrier();
    ${rL.map(r => mL.map(m => `var t_${r}_${m} = ${V}(0.0);`).join(' ')).join('\n    ')}
    for (var k = 0u; k < ${BK4}u; k += 4u) {
      ${[0, 1, 2, 3].map(u => `{
        ${mL.map(m => `let xv_${m} = x_sh[(mg * ${mpt}u + ${m}u) * ${xStride}u + k + ${u}u];`).join(' ')}
        ${rL.map(r => `let wv_${r} = w_sh[(rg * ${rpt}u + ${r}u) * ${wStride}u + k + ${u}u];`).join(' ')}
        ${rL.map(r => mL.map(m => `t_${r}_${m} = fma(wv_${r}, xv_${m}, t_${r}_${m});`).join(' ')).join('\n        ')}
      }`).join('\n      ')}
    }
    ${rL.map(r => mL.map(m => `let s_${r}_${m} = vec4<f32>(t_${r}_${m}); a_${r}_${m} += (s_${r}_${m}.x + s_${r}_${m}.y) + (s_${r}_${m}.z + s_${r}_${m}.w);`).join('\n    ')).join('\n    ')}
    workgroupBarrier();
    p += ${kPairs}u;
  }
  ${rL.map(r => mL.map(m => `{
    let gm = m0 + mg * ${mpt}u + ${m}u; let gr = row0 + rg * ${rpt}u + ${r}u;
    if (gm < params.m_tokens && gr < params.rows) {
      out[(wgid.z * params.m_tokens + gm) * params.rows + gr] = a_${r}_${m};
    }
  }`).join(' ')).join('\n  ')}
}`;
}

function reduceSplitKSource(mode) {
  const biasDecl = mode === 'bias' ? '@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;\n' : '';
  const storeExpr = mode === 'residual' ? 'dst[i] + acc'
    : mode === 'bias' ? 'acc + bias[(i % (params.rows >> 2u))]' : 'acc';
  return /* wgsl */ `
struct Params { rows: u32, m_tokens: u32, split_k: u32, pad0: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> partials: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
${biasDecl}@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total_v4 = (params.m_tokens * params.rows) >> 2u;
  let i = gid.x;
  if (i >= total_v4) { return; }
  var acc = partials[i];
  for (var s = 1u; s < params.split_k; s++) {
    acc += partials[s * total_v4 + i];
  }
  dst[i] = ${storeExpr};
}`;
}

function rmsnormBatchSource() {
  return /* wgsl */ `
struct Params { n: u32, eps: f32, m_tokens: u32, pad0: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> shared_sum: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let base = wgid.x * params.n;
  var acc: f32 = 0.0;
  var i = tid;
  while (i < params.n) { let v = x[base + i]; acc += v * v; i += 256u; }
  shared_sum[tid] = acc;
  workgroupBarrier();
  var stride = 128u;
  while (stride > 0u) {
    if (tid < stride) { shared_sum[tid] += shared_sum[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv_rms = inverseSqrt(shared_sum[0] / f32(params.n) + params.eps);
  i = tid;
  while (i < params.n) { out[base + i] = x[base + i] * inv_rms * weight[i]; i += 256u; }
}`;
}

function embeddingNormBatchSource(type) {
  return /* wgsl */ `
struct Params { n: u32, eps: f32, m_tokens: u32, pad0: u32, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(5) var<storage, read> row_offsets: array<u32>;
var<workgroup> shared_sum: array<f32, 256>;
${WGSL_BYTE_HELPERS}
${type === GGML_TYPES.Q4_K ? WGSL_K4_SCALES : ''}
fn embedding(row: u32, i: u32) -> f32 {${embeddingReader(type)}}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let base = wgid.x * params.n;
  let row = row_offsets[wgid.x];
  var acc: f32 = 0.0;
  var i = tid;
  while (i < params.n) { let v = embedding(row, i); x[base + i] = v; acc += v * v; i += 256u; }
  shared_sum[tid] = acc;
  workgroupBarrier();
  var stride = 128u;
  while (stride > 0u) {
    if (tid < stride) { shared_sum[tid] += shared_sum[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv_rms = inverseSqrt(shared_sum[0] / f32(params.n) + params.eps);
  i = tid;
  while (i < params.n) { out[base + i] = x[base + i] * inv_rms * weight[i]; i += 256u; }
}`;
}

function ropeAppendBatchSource(interleaved) {
  return /* wgsl */ `
const INTERLEAVED = ${interleaved};
struct Params {
  heads: u32, kv_heads: u32, head_dim: u32, base_pos: u32,
  kv_half: u32, max_seq: u32, freq_base: f32, m_tokens: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_cache: array<u32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<u32>;

fn rotate(pos: u32, j: u32, x: f32, y: f32) -> vec2<f32> {
  let exp_val = -f32(2u * j) / f32(params.head_dim);
  let theta = f32(pos) * pow(params.freq_base, exp_val);
  let c = cos(theta);
  let s = sin(theta);
  return vec2<f32>(x * c - y * s, x * s + y * c);
}
fn neoxLane(pos: u32, base: u32, lane: u32, half_dim: u32) -> f32 {
  let j = lane % half_dim;
  let pair = rotate(pos, j, k[base + j], k[base + j + half_dim]);
  return select(pair.x, pair.y, lane >= half_dim);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tok = gid.y;
  if (tok >= params.m_tokens) { return; }
  let pos = params.base_pos + tok;
  let half_dim = params.head_dim >> 1u;
  let q_pairs = params.heads * half_dim;
  if (gid.x < q_pairs) {
    let q_off = tok * (params.heads * params.head_dim);
    let j = gid.x % half_dim;
    let lo = q_off + select(gid.x * 2u - j, gid.x * 2u, INTERLEAVED);
    let hi = lo + select(half_dim, 1u, INTERLEAVED);
    let pair = rotate(pos, j, q[lo], q[hi]);
    q[lo] = pair.x;
    q[hi] = pair.y;
    return;
  }
  let i = gid.x - q_pairs;
  if (i >= params.kv_half || pos >= params.max_seq) { return; }
  let kv_off = tok * (params.kv_half * 2u);
  let src = kv_off + i * 2u;
  let dst = pos * params.kv_half + i;
  v_cache[dst] = pack2x16float(vec2<f32>(v[src], v[src + 1u]));
  let j = i % half_dim;
  if (INTERLEAVED) {
    k_cache[dst] = pack2x16float(rotate(pos, j, k[src], k[src + 1u]));
    return;
  }
  let base = src - 2u * j;
  if ((half_dim & 1u) != 0u) {
    k_cache[dst] = pack2x16float(vec2<f32>(
      neoxLane(pos, base, 2u * j, half_dim), neoxLane(pos, base, 2u * j + 1u, half_dim)));
    return;
  }
  if (2u * j < half_dim) {
    let a = rotate(pos, 2u * j, k[src], k[src + half_dim]);
    let b = rotate(pos, 2u * j + 1u, k[src + 1u], k[src + half_dim + 1u]);
    k_cache[dst] = pack2x16float(vec2<f32>(a.x, b.x));
    k_cache[dst + half_dim / 2u] = pack2x16float(vec2<f32>(a.y, b.y));
  }
}`;
}

function sdpaBatchSource() {
  return /* wgsl */ `
struct Params {
  n_heads: u32, n_kv_heads: u32, head_dim: u32, base_pos: u32,
  kv_half: u32, max_seq: u32, freq_base: f32, m_tokens: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<u32>;
@group(0) @binding(3) var<storage, read> v_cache: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> tile_weights: array<f32, 64>;
var<workgroup> shared_red: array<f32, 64>;
var<workgroup> running_m: f32;
var<workgroup> running_l: f32;
var<workgroup> tile_alpha: f32;
fn max4(i: u32, s: u32) -> f32 {
  let a = shared_red[i]; let b = shared_red[i + s]; let c = shared_red[i + 2u * s]; let d = shared_red[i + 3u * s];
  let left = select(a, c, c > a); let right = select(b, d, d > b);
  return select(left, right, right > left);
}
fn sum4(i: u32, s: u32) -> f32 {
  return (shared_red[i] + shared_red[i + 2u * s]) + (shared_red[i + s] + shared_red[i + 3u * s]);
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wgid.x; let tok = wgid.y; let tid = lid.x;
  let valid_h = h < params.n_heads && tok < params.m_tokens;
  let seq_len = params.base_pos + tok + 1u;
  let group_size = max(1u, params.n_heads / max(1u, params.n_kv_heads));
  let kvh = h / group_size;
  let head_dim_half = params.head_dim >> 1u;
  let kv_dim_half = params.n_kv_heads * head_dim_half;
  let q_base = (tok * params.n_heads + h) * params.head_dim;
  let scale = inverseSqrt(f32(params.head_dim));
  if (tid == 0u) { running_m = -3.402823466e38; running_l = 0.0; tile_alpha = 0.0; }
  workgroupBarrier();
  var pair = vec2<f32>(0.0);
  var tile_start = 0u;
  while (tile_start < seq_len) {
    let t = tile_start + tid;
    let valid_t = valid_h && (t < seq_len);
    var score: f32 = -3.402823466e38;
    if (valid_t) {
      let k_base_half = t * kv_dim_half + kvh * head_dim_half;
      var dot: f32 = 0.0;
      var d2 = 0u;
      for (; d2 + 7u < head_dim_half; d2 += 8u) {
        let kp0 = unpack2x16float(k_cache[k_base_half + d2 + 0u]); dot += q[q_base + d2 * 2u + 0u] * kp0.x + q[q_base + d2 * 2u + 1u] * kp0.y;
        let kp1 = unpack2x16float(k_cache[k_base_half + d2 + 1u]); dot += q[q_base + d2 * 2u + 2u] * kp1.x + q[q_base + d2 * 2u + 3u] * kp1.y;
        let kp2 = unpack2x16float(k_cache[k_base_half + d2 + 2u]); dot += q[q_base + d2 * 2u + 4u] * kp2.x + q[q_base + d2 * 2u + 5u] * kp2.y;
        let kp3 = unpack2x16float(k_cache[k_base_half + d2 + 3u]); dot += q[q_base + d2 * 2u + 6u] * kp3.x + q[q_base + d2 * 2u + 7u] * kp3.y;
        let kp4 = unpack2x16float(k_cache[k_base_half + d2 + 4u]); dot += q[q_base + d2 * 2u + 8u] * kp4.x + q[q_base + d2 * 2u + 9u] * kp4.y;
        let kp5 = unpack2x16float(k_cache[k_base_half + d2 + 5u]); dot += q[q_base + d2 * 2u + 10u] * kp5.x + q[q_base + d2 * 2u + 11u] * kp5.y;
        let kp6 = unpack2x16float(k_cache[k_base_half + d2 + 6u]); dot += q[q_base + d2 * 2u + 12u] * kp6.x + q[q_base + d2 * 2u + 13u] * kp6.y;
        let kp7 = unpack2x16float(k_cache[k_base_half + d2 + 7u]); dot += q[q_base + d2 * 2u + 14u] * kp7.x + q[q_base + d2 * 2u + 15u] * kp7.y;
      }
      for (; d2 < head_dim_half; d2++) {
        let kp = unpack2x16float(k_cache[k_base_half + d2]);
        let d = d2 << 1u;
        dot += q[q_base + d] * kp.x + q[q_base + d + 1u] * kp.y;
      }
      score = dot * scale;
    }
    shared_red[tid] = score; workgroupBarrier();
    if (tid < 16u) { shared_red[tid] = max4(tid, 16u); } workgroupBarrier();
    if (tid < 4u) { shared_red[tid] = max4(tid, 4u); } workgroupBarrier();
    if (tid == 0u) {
      let new_m = max(running_m, max4(0u, 1u));
      tile_alpha = select(0.0, exp(running_m - new_m), running_l > 0.0);
      running_m = new_m;
    }
    workgroupBarrier();
    let w = select(0.0, exp(score - running_m), valid_t);
    tile_weights[tid] = w; shared_red[tid] = w; workgroupBarrier();
    if (tid < 16u) { shared_red[tid] = sum4(tid, 16u); } workgroupBarrier();
    if (tid < 4u) { shared_red[tid] = sum4(tid, 4u); } workgroupBarrier();
    let alpha = tile_alpha;
    if (tid == 0u) { running_l = running_l * alpha + sum4(0u, 1u); }
    if (valid_h) {
      let tile_len = min(64u, seq_len - tile_start);
      var d2 = tid;
      while (d2 < head_dim_half) {
        let d = d2 << 1u;
        var acc = vec2<f32>(0.0);
        if (tile_start != 0u) {
          acc = select(vec2<f32>(out[q_base + d], out[q_base + d + 1u]) * alpha, pair * alpha, d2 < 64u);
        }
        var idx = tile_start * kv_dim_half + kvh * head_dim_half + d2;
        var k = 0u;
        for (; k + 7u < tile_len; k += 8u) {
          acc += tile_weights[k] * unpack2x16float(v_cache[idx]);
          acc += tile_weights[k + 1u] * unpack2x16float(v_cache[idx + kv_dim_half]);
          acc += tile_weights[k + 2u] * unpack2x16float(v_cache[idx + 2u * kv_dim_half]);
          acc += tile_weights[k + 3u] * unpack2x16float(v_cache[idx + 3u * kv_dim_half]);
          acc += tile_weights[k + 4u] * unpack2x16float(v_cache[idx + 4u * kv_dim_half]);
          acc += tile_weights[k + 5u] * unpack2x16float(v_cache[idx + 5u * kv_dim_half]);
          acc += tile_weights[k + 6u] * unpack2x16float(v_cache[idx + 6u * kv_dim_half]);
          acc += tile_weights[k + 7u] * unpack2x16float(v_cache[idx + 7u * kv_dim_half]);
          idx += 8u * kv_dim_half;
        }
        for (; k < tile_len; k++) { acc += tile_weights[k] * unpack2x16float(v_cache[idx]); idx += kv_dim_half; }
        if (d2 < 64u) { pair = acc; } else { out[q_base + d] = acc.x; out[q_base + d + 1u] = acc.y; }
        d2 += 64u;
      }
    }
    workgroupBarrier();
    tile_start += 64u;
  }
  if (valid_h) {
    let inv_l = select(0.0, 1.0 / running_l, running_l > 0.0);
    if (tid < head_dim_half) {
      out[q_base + tid * 2u] = pair.x * inv_l;
      out[q_base + tid * 2u + 1u] = pair.y * inv_l;
    }
    var d = 128u + tid * 2u;
    while (d < params.head_dim) {
      out[q_base + d] = out[q_base + d] * inv_l;
      if (d + 1u < params.head_dim) { out[q_base + d + 1u] = out[q_base + d + 1u] * inv_l; }
      d += 128u;
    }
  }
}`;
}

function maskUploadCount(data, vocab, sparse) {
  if (sparse) {
    for (let i = 0; i < data.length; i++) if (data[i] < vocab) return data.length;
    return 0;
  }
  // Omitted suffix words read as zero in the shader. Ignore unused
  // high bits in the last word without modifying the caller's mask.
  let count = Math.min(data.length, Math.ceil(vocab / 32));
  const tail = vocab & 31;
  if (tail && count > (vocab >>> 5) && !(data[count - 1] & (0xffffffff >>> (32 - tail)))) count--;
  while (count && !data[count - 1]) count--;
  return count;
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
    this.kvCapacity = 0;
    this._grownLayers = 0;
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
    this.argmaxOps = this.denseOps = this.sparseOps = this.wideSparseOps = null;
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
    if (this._initializing) return this._initializing;
    this._initializing = this._initialize();
    try {
      return await this._initializing;
    } finally {
      this._initializing = null;
    }
  }

  async _requestDevice() {
    const gpu = globalThis.navigator?.gpu;
    if (!gpu || typeof gpu.requestAdapter !== 'function') {
      throw new Error('WebGPU is not available in this environment');
    }
    const adapter = await gpu.requestAdapter({ powerPreference: this.opts.powerPreference || 'high-performance' });
    if (!adapter) {
      throw new Error('Failed to acquire WebGPU adapter');
    }
    if (this.disposed) throw new Error('WebGpuLlamaEngine is disposed');
    this.adapter = adapter;
    const ai = adapter.info || null;
    if (ai) {
      this.adapterName = ai.description || ai.device || ai.architecture || ai.vendor || 'WebGPU Adapter';
    }
    // Request high buffer/workgroup limits so large models and BK=128 prefill GEMM fit.
    // Request optional subgroups (split GQA SDPA) and shader-f16 (batched prefill GEMM) with core-1.0 fallback.
    const wantSubgroups = Boolean(adapter.features?.has?.('subgroups')) &&
      (adapter.info?.subgroupMinSize ?? 0) >= 16;
    const wantF16 = Boolean(adapter.features?.has?.('shader-f16'));
    try {
      const lim = adapter.limits;
      const desc = {
        requiredLimits: {
          maxBufferSize: lim.maxBufferSize,
          maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
        },
      };
      if (lim.maxComputeWorkgroupStorageSize > 16384) {
        desc.requiredLimits.maxComputeWorkgroupStorageSize = lim.maxComputeWorkgroupStorageSize;
      }
      const reqFeatures = [];
      if (wantSubgroups) reqFeatures.push('subgroups');
      if (wantF16) reqFeatures.push('shader-f16');
      if (reqFeatures.length) desc.requiredFeatures = reqFeatures;
      const dev = await adapter.requestDevice(desc);
      this._hasSubgroups = wantSubgroups && Boolean(dev.features?.has?.('subgroups'));
      this._hasF16 = wantF16 && Boolean(dev.features?.has?.('shader-f16'));
      this._maxWgShMem = dev.limits?.maxComputeWorkgroupStorageSize ?? 16384;
      return dev;
    } catch {
      this._hasSubgroups = false;
      this._hasF16 = false;
      this._maxWgShMem = 16384;
      return await adapter.requestDevice();
    }
  }

  async _initialize() {
    const device = await this._requestDevice();
    // Publish only a complete set. A rejected job cannot contaminate a retry.
    const pipelines = Object.create(null);
    try {
      await Promise.all(Object.entries(WGSL_SHADERS).map(([name, code]) =>
        this._compilePipeline(name, code, device, pipelines)));
      if (this.disposed) throw new Error('WebGpuLlamaEngine is disposed');
    } catch (err) {
      device.destroy?.();
      throw err;
    }
    this.device = device;
    this.pipelines = pipelines;
    return this.getInfo();
  }

  async _compilePipeline(name, code, device = this.device, pipelines = this.pipelines) {
    const module = device.createShaderModule({ label: `ac_${name}`, code });
    pipelines[name] = await device.createComputePipelineAsync({
      label: `ac_pipe_${name}`, layout: 'auto', compute: { module, entryPoint: 'main' },
    });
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
    const size = Math.max(4, Math.ceil(byteSize / 4) * 4);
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
    this.kvCapacity = 0;
    this._grownLayers = 0;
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
    this.argmaxOps = this.denseOps = this.sparseOps = this.wideSparseOps = null;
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

  async _prepareRopeAppend() {
    const { ropeInterleaved } = this.header.config;
    const pipe = ropeInterleaved ? 'rope_append_norm' : 'rope_append_neox';
    this.scratch.ropePipe = pipe;
    if (this.pipelines[pipe]) return;
    await this._compilePipeline(pipe, ropeAppendSource(ropeInterleaved));
  }

  async _prepareSplitSdpa() {
    const { heads, kvHeads, headDim } = this.header.config;
    const g = gqaSdpaFastGroup(heads, kvHeads, headDim);
    if (!g) {
      this.scratch.splitPipe = null;
      return;
    }
    const useSg = Boolean(this._hasSubgroups && this.device?.features?.has?.('subgroups'));
    const pipe = `gqa_causal_sdpa_${useSg ? 'sg' : 'core'}_d${headDim}_g${g}`;
    this.scratch.splitPipe = pipe;
    if (this.pipelines[pipe]) return;
    const code = useSg ? gqaSdpaSubgroupsSource(headDim, g) : gqaSdpaCoreSource(headDim, g);
    await this._compilePipeline(pipe, code);
  }

  _ropeAppendOp(kv) {
    const { heads, kvHeads, headDim } = this.header.config;
    const wgX = Math.ceil((heads + kvHeads) * (headDim >> 1) / 64);
    const s = this.scratch;
    const pipe = s.ropePipe;
    const bg = this._makeBindGroup(pipe, this.dynUniforms.sdpa, [s.q, s.k, s.v, kv.k, kv.v]);
    return { pipe, bg, wgX, wgY: 1 };
  }

  // Static GEMV parameters depend only on matrix dimensions and dispatch tile.
  _gemvShape(rows, cols, rowsPerThread = 0) {
    const cache = this.scratch.gemvShapes ??= new Map();
    const key = rowsPerThread ? `${rows}x${cols}f${rowsPerThread}` : `${rows}x${cols}`;
    let shape = cache.get(key);
    if (!shape) {
      const { wgX, wgY } = rowsPerThread
        ? calcFastGemvDispatch(rows, rowsPerThread)
        : calcGemvDispatch(rows);
      const uniform = this._createUniformBuffer(this._encodeU32(rows, cols, wgX, 0), 'u_gemv_' + key);
      shape = { uniform, wgX, wgY };
      cache.set(key, shape);
    }
    return shape;
  }

  async _prepareProjectionPipes(layers) {
    const { hidden, inter, vocab, kvHeads, headDim } = this.header.config;
    const kvDim = kvHeads * headDim;
    const bias = new Set();
    const residual = new Set();
    const fast = new Map();
    const w = this.weightBuffers;
    const addFast = (type, rows, cols, mode = '') => {
      const base = this._gemvPipeFor(type);
      const rpt = fastGemvRowsPerThread(base, rows, cols);
      if (!rpt) return;
      const name = fastGemvPipeName(base, rpt, mode);
      if (!this.pipelines[name] && !fast.has(name)) fast.set(name, [base, rpt, mode]);
    };
    for (let l = 0; l < layers; l++) {
      const p = 'blk.' + l + '.';
      for (const [axis, rows] of [['q', hidden], ['k', kvDim], ['v', kvDim]]) {
        const prefix = p + 'attn_' + axis;
        const t = w[prefix + '.weight'].meta.ggmlType;
        if (w[prefix + '.bias']) {
          bias.add(t);
          addFast(t, rows, hidden, 'bias');
        } else {
          addFast(t, rows, hidden);
        }
      }
      const ao = w[p + 'attn_output.weight'].meta.ggmlType;
      residual.add(ao);
      addFast(ao, hidden, hidden, 'residual');
      addFast(w[p + 'ffn_gate.weight'].meta.ggmlType, inter, hidden);
      addFast(w[p + 'ffn_up.weight'].meta.ggmlType, inter, hidden);
      const fd = w[p + 'ffn_down.weight'].meta.ggmlType;
      residual.add(fd);
      addFast(fd, hidden, inter, 'residual');
    }
    const lmHead = w['output.weight'] || w['token_embd.weight'];
    if (lmHead) addFast(lmHead.meta.ggmlType, vocab, hidden);
    const pending = [];
    for (const [mode, types] of [['bias', bias], ['residual', residual]]) {
      for (const type of types) {
        const pipe = this._gemvPipeFor(type);
        const name = pipe + '_' + mode;
        if (!this.pipelines[name]) pending.push(this._compilePipeline(name, projectionSource(pipe, mode)));
      }
    }
    for (const [name, [base, rpt, mode]] of fast) {
      pending.push(this._compilePipeline(name, fastGemvSource(base, rpt, mode)));
    }
    return Promise.all(pending);
  }

  _buildGemvOp(wEntry, inBuf, outBuf, rows, cols, mode = '', bias = null) {
    const base = this._gemvPipeFor(wEntry.meta.ggmlType);
    const rpt = fastGemvRowsPerThread(base, rows, cols);
    const fastName = rpt ? fastGemvPipeName(base, rpt, mode) : '';
    const useFast = fastName && Boolean(this.pipelines[fastName]);
    const pipe = useFast ? fastName : (mode ? base + '_' + mode : base);
    const { uniform, wgX, wgY } = this._gemvShape(rows, cols, useFast ? rpt : 0);
    const buffers = [inBuf, wEntry.buffer, outBuf];
    if (bias) buffers.push(bias.buffer);
    const bg = this._makeBindGroup(pipe, uniform, buffers);
    return { pipe, bg, wgX, wgY };
  }

  _attentionProjection(prefix, output, rows, hidden) {
    const w = this.weightBuffers;
    const bias = w[prefix + '.bias'];
    return this._buildGemvOp(w[prefix + '.weight'], this.scratch.norm, output, rows, hidden,
      bias ? 'bias' : '', bias);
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
    this.scratch.indexedOp = null;
    this._bindMaskOps();
  }

  _buildArgmaxOps(vocab) {
    const s = this.scratch;
    const groups = vocab >= PARALLEL_ARGMAX_MIN ? Math.min(MAX_ARGMAX_GROUPS, vocab >>> 8) : 1;
    const params = this._createUniformBuffer(this._encodeU32(vocab, 0), 'u_argmax');
    const target = groups === 1 ? s.argmax : this._createEmptyBuffer(
      groups * 4, globalThis.GPUBufferUsage?.STORAGE ?? 0x80, 'argmax_candidates');
    this.argmaxOps = [{
      pipe: 'argmax', bg: this._makeBindGroup('argmax', params, [s.logits, target]), wgX: groups,
    }];
    if (groups > 1) {
      // The second pass reads at most 128 IDs and resolves ties by token ID.
      s.candidates = target;
      const merge = this._createUniformBuffer(this._encodeU32(groups, vocab), 'u_argmax_merge');
      this.argmaxOps.push({
        pipe: 'argmax_sparse', wgX: 1,
        bg: this._makeBindGroup('argmax_sparse', merge, [target, s.logits, s.argmax]),
      });
    }
    this._bindMaskOps();
  }

  _bindMaskOps() {
    const s = this.scratch;
    // Rebuild the fused binding lazily after mask buffer growth.
    this.denseOps = s.candidates ? null : [{
      pipe: 'mask_logits_dense', wgX: Math.ceil(this.header.config.vocab / 256),
      bg: this._makeBindGroup('mask_logits_dense', this.dynUniforms.maskDense, [s.maskBuf, s.logits]),
    }, ...this.argmaxOps];
    const sparse = (target, wgX) => ({
      pipe: 'argmax_sparse', wgX,
      bg: this._makeBindGroup('argmax_sparse', this.dynUniforms.argmaxSparse, [s.maskBuf, s.logits, target]),
    });
    this.sparseOps = [sparse(s.argmax, 1)];
    this.wideSparseOps = s.candidates
      ? [sparse(s.candidates, this.argmaxOps[0].wgX), this.argmaxOps[1]] : this.sparseOps;
  }

  _uploadWeights(u8, header, onProgress) {
    const emb = header.tensorMap['token_embd.weight'];
    if (!emb) throw new Error('GGUF missing required token_embd.weight');
    const { hidden, vocab, layers } = header.config;
    const hasSeparateOut = Boolean(header.tensorMap['output.weight']);
    // Small tables stay on the CPU to avoid compiling another pipeline.
    // Untied models keep the embedding entirely off GPU.
    const gpuEmbedding = !hasSeparateOut && layers > 0 && emb.byteLength >= 1024 * 1024 &&
      emb.byteLength <= 0xffffffff && emb.cols === hidden && emb.rows >= vocab;
    this.embMeta = emb;
    if (emb.absOffset + emb.byteLength > u8.byteLength) {
      throw new Error('GGUF tensor "token_embd.weight" exceeds file length');
    }
    if (!gpuEmbedding) this.embBytes = new Uint8Array(u8.subarray(emb.absOffset, emb.absOffset + emb.byteLength));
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

    return gpuEmbedding;
  }

  async _embeddingNormOp(uniform, weight) {
    const type = this.embMeta.ggmlType;
    const pipe = 'embedding_norm_' + type;
    if (!this.pipelines[pipe]) await this._compilePipeline(pipe, embeddingNormSource(type));
    const s = this.scratch;
    const bg = this._makeBindGroup(pipe, uniform, [s.x, weight, s.norm,
      this.weightBuffers['token_embd.weight'].buffer, this.dynUniforms.sdpa]);
    return { pipe, bg, wgX: 1, wgY: 1 };
  }

  async loadGguf(arrayBuffer, onProgress = null, loadOpts = {}) {
    if (!this.device) await this.init();
    this._destroyModelBuffers();

    const u8 = toUint8Array(arrayBuffer);
    const header = parseGgufHeader(u8);
    this.header = header;

    const gpuEmbedding = this._uploadWeights(u8, header, onProgress);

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

    const { hidden, inter, kvHeads, headDim, vocab, maxSeq } = header.config;
    if ((headDim & 1) !== 0 || ((kvHeads * headDim) & 1) !== 0) {
      throw new Error(`FP16 packed KV cache requires even headDim (got ${headDim})`);
    }
    const kvDim = kvHeads * headDim;
    const requestedMaxSeq = (loadOpts && typeof loadOpts === 'object' && loadOpts.maxSeq) || this.opts.maxSeq || DEFAULT_MAX_SEQ;
    const clampedSeq = clampMaxSeq(maxSeq, requestedMaxSeq, kvDim, this._adapterMaxBufferBytes());
    header.config.runtimeMaxSeq = clampedSeq;
    this._replaceKv(Math.min(DEFAULT_MAX_SEQ, clampedSeq), 0);

    const initialMaskBytes = Math.max(4096, Math.ceil(vocab / 32) * 4);
    const s = {
      gpuEmbedding,
      x: this._createEmptyBuffer(hidden * 4, STORAGE_DST, 'x'),
      norm: this._createEmptyBuffer(hidden * 4, STORAGE_DST, 'norm'),
      q: this._createEmptyBuffer(hidden * 4, STORAGE_DST, 'q'),
      k: this._createEmptyBuffer(kvDim * 4, STORAGE_DST, 'k'),
      v: this._createEmptyBuffer(kvDim * 4, STORAGE_DST, 'v'),
      attn: this._createEmptyBuffer(hidden * 4, STORAGE_DST, 'attn'),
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

    // Only used for copies, never bound as a dynamic uniform. Each token
    // record is word-aligned and the actual uniforms bind at offset zero.
    this.prefillBatch = this._createEmptyBuffer(
      PREFILL_CHUNK * ((gpuEmbedding ? 0 : hidden * 4) + PREFILL_PARAMS_BYTES), COPY_SRC_DST, 'batch_prefill',
    );

    // Dynamic uniform buffers updated per token (or via aligned staging copies in prefill).
    this.dynUniforms = {
      sdpa: this._createUniformBuffer(new Uint8Array(PREFILL_PARAMS_BYTES), 'u_token'),
      maskDense: this._createUniformBuffer(this._encodeU32(vocab, Math.ceil(vocab / 32), 0, 0), 'u_mask_dense'),
      argmaxSparse: this._createUniformBuffer(this._encodeU32(0, vocab, 0, 0), 'u_argmax_sparse'),
    };

    await this._buildLayerPlans(kvDim);
    this._buildArgmaxOps(vocab);

    this.kvPos = 0;
    this.recentTokens = [];
    return this.getInfo();
  }

  async _buildLayerPlans(kvDim) {
    const { hidden, inter, layers, heads, vocab, rmsEps } = this.header.config;
    const s = this.scratch;
    const uNormHidden = this._createUniformBuffer(this._encodeNormParams(hidden, rmsEps), 'u_norm_h');
    const uSwiglu = this._createUniformBuffer(this._encodeU32(inter, 0), 'u_swiglu');
    const swiglu = { pipe: 'swiglu_mul', wgX: Math.ceil(inter / 256), wgY: 1,
      bg: this._makeBindGroup('swiglu_mul', uSwiglu, [s.gate, s.up, s.act]) };
    const useRmsVec4 = (hidden & 3) === 0 && hidden >= 256;
    const normPipe = useRmsVec4 ? 'rmsnorm_vec4' : 'rmsnorm';
    const fusedRpt = inter >= 8192 ? 4 : 2;
    const fusedPipe = `fused_swiglu_q4_0_f${fusedRpt}`;
    const canFuseLayer = (l) => (hidden & 63) === 0 && inter >= 128 &&
      this.weightBuffers[`blk.${l}.ffn_gate.weight`].meta.ggmlType === GGML_TYPES.Q4_0 &&
      this.weightBuffers[`blk.${l}.ffn_up.weight`].meta.ggmlType === GGML_TYPES.Q4_0;
    let needFused = false;
    for (let l = 0; l < layers; l++) { if (canFuseLayer(l)) { needFused = true; break; } }
    const auxPending = [];
    if (useRmsVec4 && !this.pipelines.rmsnorm_vec4) {
      auxPending.push(this._compilePipeline('rmsnorm_vec4', rmsnormVec4Source()));
    }
    if (needFused && !this.pipelines[fusedPipe]) {
      auxPending.push(this._compilePipeline(fusedPipe, fusedSwigluQ4_0Source(fusedRpt)));
    }
    const [embedding] = await Promise.all([
      s.gpuEmbedding ? this._embeddingNormOp(uNormHidden, this.weightBuffers['blk.0.attn_norm.weight'].buffer) : null,
      this._prepareRopeAppend(),
      this._prepareSplitSdpa(),
      this._prepareProjectionPipes(layers),
      ...auxPending,
    ]);

    for (let l = 0; l < layers; l++) {
      const p = `blk.${l}.`;
      const ops = [];
      const normWeight = this.weightBuffers[`${p}attn_norm.weight`].buffer;
      ops.push(l === 0 && embedding ? embedding
        : { pipe: normPipe, bg: this._makeBindGroup(normPipe, uNormHidden, [s.x, normWeight, s.norm]), wgX: 1, wgY: 1 });
      ops.push(this._attentionProjection(p + 'attn_q', s.q, hidden, hidden));
      ops.push(this._attentionProjection(p + 'attn_k', s.k, kvDim, hidden));
      ops.push(this._attentionProjection(p + 'attn_v', s.v, kvDim, hidden));

      const kv = this.kvCaches[l];
      const kvAppendIdx = ops.length;
      ops.push(this._ropeAppendOp(kv));
      const sdpaIdx = ops.length;
      ops.push({ pipe: 'gqa_causal_sdpa', bg: this._makeBindGroup('gqa_causal_sdpa', this.dynUniforms.sdpa, [s.q, kv.k, kv.v, s.attn]), wgX: heads, wgY: 1 });
      this._layerKvOps.push({ kvAppendIdx, sdpaIdx });

      ops.push(this._buildGemvOp(this.weightBuffers[`${p}attn_output.weight`], s.attn, s.x, hidden, hidden, 'residual'));
      ops.push({ pipe: normPipe, bg: this._makeBindGroup(normPipe, uNormHidden, [s.x, this.weightBuffers[`${p}ffn_norm.weight`].buffer, s.norm]), wgX: 1, wgY: 1 });
      if (canFuseLayer(l) && this.pipelines[fusedPipe]) {
        const { uniform, wgX, wgY } = this._gemvShape(inter, hidden, fusedRpt);
        ops.push({ pipe: fusedPipe, wgX, wgY, bg: this._makeBindGroup(fusedPipe, uniform, [
          s.norm, this.weightBuffers[`${p}ffn_gate.weight`].buffer, this.weightBuffers[`${p}ffn_up.weight`].buffer, s.act,
        ]) });
      } else {
        ops.push(this._buildGemvOp(this.weightBuffers[`${p}ffn_gate.weight`], s.norm, s.gate, inter, hidden));
        ops.push(this._buildGemvOp(this.weightBuffers[`${p}ffn_up.weight`], s.norm, s.up, inter, hidden));
        ops.push(swiglu);
      }
      ops.push(this._buildGemvOp(this.weightBuffers[`${p}ffn_down.weight`], s.act, s.x, hidden, inter, 'residual'));
      this.layerPlan.push(ops);
    }

    const lmHead = this.weightBuffers['output.weight'] || this.weightBuffers['token_embd.weight'];
    this.outPlan = [
      { pipe: normPipe, bg: this._makeBindGroup(normPipe, uNormHidden, [s.x, this.weightBuffers['output_norm.weight'].buffer, s.norm]), wgX: 1, wgY: 1 },
      this._buildGemvOp(lmHead, s.norm, s.logits, vocab, hidden),
    ];
  }

  /**
   * Replaces the FP16 KV buffers and invalidates split attention plans
   * without re-uploading model weight tensors. Resets KV position to 0.
   */
  setMaxSeq(maxSeq) {
    if (!this.header || !this.device) throw new Error('Model not loaded');
    const c = this.header.config;
    const kvDim = c.kvHeads * c.headDim;
    const clampedSeq = clampMaxSeq(c.maxSeq, maxSeq, kvDim, this._adapterMaxBufferBytes());
    const capacity = Math.min(DEFAULT_MAX_SEQ, clampedSeq);
    if (capacity !== this.kvCapacity || this._grownLayers) this._replaceKv(capacity, 0);
    // Scratch depends only on the largest split tier. The token stage
    // refreshes the logical context limit independently.
    if (this.scratch.parts &&
        attentionPartitions(c.runtimeMaxSeq, c.headDim) !== attentionPartitions(clampedSeq, c.headDim)) {
      this._untrackAndDestroy(this.scratch.parts);
      this.scratch.parts = this.scratch.splitPlans = this.scratch.splitTemplates = null;
    }
    c.runtimeMaxSeq = clampedSeq;
    this._planKvGrowth();
    this.resetKv();
    return this.getInfo();
  }

  // Optional preallocation for latency-sensitive callers. Unlike setMaxSeq,
  // this keeps existing tokens and never changes the logical context limit.
  reserveKv(tokens) {
    if (!this.header || !this.device) throw new Error('Model not loaded');
    if (!Number.isSafeInteger(tokens) || tokens < 0 || tokens > this.header.config.runtimeMaxSeq) {
      throw new RangeError('KV reservation outside configured context');
    }
    if (tokens > this.kvCapacity) this._replaceKv(tokens, this.kvPos);
    return this.getInfo();
  }

  _ensureKv(required) {
    const current = this.kvCapacity;
    // Spread large migrations over the last decode steps. Each layer
    // still reads a single contiguous cache. The common capacity stays
    // unchanged until every layer has moved.
    if (required <= current) {
      if (required < this._growAt || required !== this.kvPos + 1) return;
      if (this._grownLayers >= (required - this._growAt + 1) * this._growthBatch) return;
      this._replaceKv(this._nextCapacity, this.kvPos, this._growthBatch);
      return;
    }
    // Batched prefill can skip intermediate sizes entirely.
    this._replaceKv(Math.max(required, this._nextCapacity), Math.min(this.kvPos, current));
  }

  _planKvGrowth() {
    const { runtimeMaxSeq, layers } = this.header.config;
    this._nextCapacity = Math.min(runtimeMaxSeq, this.kvCapacity * 2);
    // Amortize command submission without migrating more than four layers
    // or 256 MiB of new K/V buffers per step (one layer minimum).
    const layerBytes = this._nextCapacity * this.kvDimHalf * 8;
    this._growthBatch = Math.max(1, Math.min(4, layers >> 1, Math.floor(268435456 / layerBytes)));
    this._growAt = this.kvBytes >= 64 * 1024 * 1024 && this._nextCapacity > this.kvCapacity
      ? Math.max(1, this.kvCapacity - Math.ceil(layers / this._growthBatch) + 2) : Infinity;
  }

  _replaceKv(capacity, keep, batch = 0) {
    const c = this.header.config;
    const sizing = computeKvBytes(c.layers, capacity, c.kvHeads * c.headDim);
    const first = capacity === this._nextCapacity && keep ? this._grownLayers : 0;
    // A reset during incremental growth only needs to shrink the migrated
    // prefix. The untouched suffix already has exactly the requested size.
    const resetPrefix = capacity === this.kvCapacity && this._grownLayers;
    const end = batch ? first + batch : resetPrefix || c.layers;
    this._migrateKvRange(first, end, sizing, keep);
    if (batch) {
      this._grownLayers += batch;
      this.kvBytes += 2 * batch * (sizing.kvLayerBytes - this.kvLayerBytes);
      return;
    }
    this._grownLayers = 0;
    this.kvCapacity = capacity;
    this.kvDimHalf = sizing.kvDimHalf;
    this.kvLayerBytes = sizing.kvLayerBytes;
    this.kvBytes = sizing.kvBytes;
    this._planKvGrowth();
  }

  _migrateKvRange(first, end, sizing, keep) {
    const usage = globalThis.GPUBufferUsage;
    const flags = usage ? usage.STORAGE | usage.COPY_DST | usage.COPY_SRC : 0x8c;
    const prev = this.kvCaches;
    const next = [];
    const groups = [];
    const mark = this.allBuffers.length;
    try {
      const copy = keep ? this.device.createCommandEncoder() : null;
      const bytes = keep * sizing.kvDimHalf * 4;
      for (let l = first; l < end; l++) {
        const k = this._createEmptyBuffer(sizing.kvLayerBytes, flags, `kv_k_${l}`);
        const v = this._createEmptyBuffer(sizing.kvLayerBytes, flags, `kv_v_${l}`);
        const pair = { k, v };
        next.push(pair);
        if (copy) {
          copy.copyBufferToBuffer(prev[l].k, 0, k, 0, bytes);
          copy.copyBufferToBuffer(prev[l].v, 0, v, 0, bytes);
        }
        if (this.layerPlan.length) groups.push(this._kvBindings(pair));
      }
      if (copy) this.device.queue.submit([copy.finish()]);
    } catch (error) {
      for (const buf of this.allBuffers.splice(mark)) buf.destroy();
      throw error;
    }

    this._commitKvLayers(first, next, groups, mark);
  }

  _kvBindings(pair) {
    const { k, v } = pair;
    const { q, attn, parts, splitPipe } = this.scratch;
    const u = this.dynUniforms.sdpa;
    return {
      append: this._ropeAppendOp(pair).bg,
      attention: this._makeBindGroup('gqa_causal_sdpa', u, [q, k, v, attn]),
      split: parts && this._makeBindGroup('gqa_causal_sdpa', u, [q, k, v, parts]),
      splitFast: parts && splitPipe && this.pipelines[splitPipe]
        ? this._makeBindGroup(splitPipe, u, [q, k, v, parts])
        : null,
    };
  }

  // Publish the staged bindings only after every allocation and copy
  // submission succeeded. The initial model load has no existing plans.
  _commitKvLayers(first, next, groups, mark) {
    const prev = this.kvCaches;
    if (!prev.length) {
      this._kvBufferBase = mark;
      this.kvCaches = next;
      return;
    }

    // KV pairs precede removable scratch buffers in the tracking list.
    // Reusing their slots avoids scanning weights on each migration.
    this.allBuffers.length = mark;
    this.scratch.batchKvGen = (this.scratch.batchKvGen | 0) + 1;
    const plans = this.scratch.parts ? Object.values(this.scratch.splitPlans) : [];
    const fastPipe = this.scratch.splitPipe;
    for (let i = 0; i < next.length; i++) {
      const l = first + i;
      const { kvAppendIdx, sdpaIdx } = this._layerKvOps[l];
      // Split plans share the append op, but need their own SDPA binding.
      this.layerPlan[l][kvAppendIdx].bg = groups[i].append;
      this.layerPlan[l][sdpaIdx].bg = groups[i].attention;
      for (const plan of plans) {
        plan[l][sdpaIdx].bg = plan[l][sdpaIdx].pipe === fastPipe ? groups[i].splitFast : groups[i].split;
      }
      const slot = this._kvBufferBase + 2 * l;
      this.allBuffers[slot] = next[i].k;
      this.allBuffers[slot + 1] = next[i].v;
      prev[l].k.destroy();
      prev[l].v.destroy();
      prev[l] = next[i];
    }
  }

  resetKv() {
    this.kvPos = 0;
    this.recentTokens = [];
  }

  _pushRecent(tid) {
    this.recentTokens.push(tid);
    if (this.recentTokens.length > 64) this.recentTokens.shift();
  }

  _encodeLayers(pass, length) {
    const parts = attentionPartitions(length, this.header.config.headDim);
    let plan = this.layerPlan;
    if (parts > 1) {
      plan = this.scratch.splitPlans?.[parts] ?? this._prepareSplitAttention(parts);
    }
    for (let l = 0; l < plan.length; l++) this._encodeOpsIntoPass(pass, plan[l]);
  }

  _prepareSplitAttention(parts) {
    const s = this.scratch;
    const { heads, kvHeads, headDim, runtimeMaxSeq } = this.header.config;
    const bytes = heads * (headDim + 2) * 4;
    if (!s.parts) {
      // Shared by all layers. Plans differ only in dispatch and binding size.
      const capacity = attentionPartitions(runtimeMaxSeq, headDim) * bytes;
      if (capacity > this._adapterMaxBufferBytes()) return this.layerPlan;
      s.parts = this._createEmptyBuffer(capacity, globalThis.GPUBufferUsage?.STORAGE ?? 0x80, 'attention_parts');
      s.splitPlans = Object.create(null);
      s.splitTemplates = Object.create(null);
    }
    const minWg = s.splitPipe?.includes('_sg_') ? FAST_SDPA_SG_MIN_WGROUPS : FAST_SDPA_CORE_MIN_WGROUPS;
    const useFast = Boolean(s.splitPipe && this.pipelines[s.splitPipe] && kvHeads * parts >= minWg);
    const splitPipe = useFast ? s.splitPipe : 'gqa_causal_sdpa';
    const splitWgX = useFast ? kvHeads : heads;
    const template = s.splitTemplates[splitPipe];
    const u = this.dynUniforms.sdpa;
    // arrayLength in merge_sdpa sees just the active partitions.
    const bg = this.device.createBindGroup({
      layout: this.pipelines.merge_sdpa.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: u } },
        { binding: 1, resource: { buffer: s.parts, size: parts * bytes } },
        { binding: 2, resource: { buffer: s.attn } },
      ],
    });
    const merge = { pipe: 'merge_sdpa', wgX: heads, wgY: 1, bg };
    const plan = this.layerPlan.map((ops, l) => {
      const { sdpaIdx } = this._layerKvOps[l];
      // Only merge_sdpa binds a tier-specific byte range. The split pass
      // always binds the entire scratch buffer, even after a KV migration.
      const kv = this.kvCaches[l];
      const split = { pipe: splitPipe, wgX: splitWgX, wgY: parts,
        bg: template?.[l][sdpaIdx].bg ??
          this._makeBindGroup(splitPipe, u, [s.q, kv.k, kv.v, s.parts]) };
      const layer = ops.slice();
      layer.splice(sdpaIdx, 1, split, merge);
      return layer;
    });
    s.splitTemplates[splitPipe] ??= plan;
    s.splitPlans[parts] = plan;
    return plan;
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
    if (!mask || (mask.kind !== 1 && mask.kind !== 2)) return this.argmaxOps;
    const sparse = mask.kind === 1;
    const values = sparse ? mask.ids : mask.words;
    if (!values?.length) return this.argmaxOps;

    const vocab = this.header.config.vocab;
    const data = values instanceof Uint32Array ? values : Uint32Array.from(values);
    const count = maskUploadCount(data, vocab, sparse);
    if (!count) return this.argmaxOps;

    this._ensureMaskBuffer(count * 4);
    // writeBuffer snapshots both sources, so the same host uniform can
    // serve successive requests without retaining a caller's mask.
    const params = this.scratch.maskParams ??= new Uint32Array(4);
    params[0] = sparse ? count : vocab;
    params[1] = sparse ? vocab : count;
    this.device.queue.writeBuffer(this.scratch.maskBuf, 0, data, 0, count);
    const uniform = sparse ? this.dynUniforms.argmaxSparse : this.dynUniforms.maskDense;
    this.device.queue.writeBuffer(uniform, 0, params);
    if (!sparse) {
      if (!this.denseOps) {
        const s = this.scratch;
        const pipe = 'argmax_dense';
        const fused = this._lazyOp(pipe, this.pipelines[pipe] ? null : argmaxSource(false, true),
          uniform, [s.maskBuf, s.logits, s.candidates], this.argmaxOps[0].wgX);
        this.denseOps = [fused, this.argmaxOps[1]];
      }
      return this.denseOps;
    }
    return count >= PARALLEL_SPARSE_MIN ? this.wideSparseOps : this.sparseOps;
  }

  _sampleOutput(enc, pass, opts) {
    const vocab = this.header.config.vocab;
    if (vocab >= 8192 && opts.allowedMask?.kind) {
      const ids = compactIds(opts.allowedMask, vocab);
      if (ids?.length) return this._sampleIndexed(enc, pass, opts, ids);
    }
    this._encodeOpsIntoPass(pass, this.outPlan);
    return this._readSampledToken(enc, pass, opts);
  }

  _lazyOp(pipe, code, uniform, buffers, wgX) {
    if (!this.pipelines[pipe]) {
      const module = this.device.createShaderModule({ label: pipe, code });
      this.pipelines[pipe] = this.device.createComputePipeline({
        label: 'ac_pipe_' + pipe, layout: 'auto', compute: { module, entryPoint: 'main' },
      });
    }
    return { pipe, wgX, wgY: 1, bg: this._makeBindGroup(pipe, uniform, buffers) };
  }

  _indexedOutputPlan() {
    const s = this.scratch;
    if (s.indexedOp) return s.indexedOp;
    const head = this.weightBuffers['output.weight'] || this.weightBuffers['token_embd.weight'];
    const source = this._gemvPipeFor(head.meta.ggmlType);
    const pipe = source + '_indexed';
    s.indexedParams ??= this._createUniformBuffer(this._encodeU32(0, 0), 'indexed_params');
    const op = this._lazyOp(pipe, this.pipelines[pipe] ? null : indexedGemvSource(source),
      s.indexedParams, [s.norm, head.buffer, s.logits, s.maskBuf], 1);
    s.indexedOp = [this.outPlan[0], op];
    return s.indexedOp;
  }

  async _sampleIndexed(enc, pass, opts, ids) {
    const { vocab, hidden } = this.header.config;
    const bytes = ids.byteLength;
    this._ensureMaskBuffer(bytes);
    const ops = this._indexedOutputPlan();
    const { wgX, wgY } = calcGemvDispatch(ids.length);
    ops[1].wgX = wgX;
    ops[1].wgY = wgY;
    const s = this.scratch;
    const queue = this.device.queue;
    queue.writeBuffer(s.maskBuf, 0, ids);
    queue.writeBuffer(s.indexedParams, 0, this._encodeU32(ids.length, hidden, wgX));
    this._encodeOpsIntoPass(pass, ops);
    pass.end();
    const readback = s.readbackLogits;
    enc.copyBufferToBuffer(s.logits, 0, readback, 0, bytes);
    queue.submit([enc.finish()]);
    await readback.mapAsync(globalThis.GPUMapMode?.READ ?? 1, 0, bytes);
    try {
      const scores = new Float32Array(readback.getMappedRange(0, bytes));
      const chosen = sampleIndexedScores(scores, ids, opts, this.recentTokens, this.rngBox, vocab);
      if (chosen !== null) return chosen;
    } finally {
      readback.unmap();
    }
    // A mask without a usable score requires the original full-domain
    // fallback. The normalized hidden vector is still resident.
    const retry = this.device.createCommandEncoder();
    const compute = retry.beginComputePass();
    this._encodeOpsIntoPass(compute, [this.outPlan[1]]);
    return this._readSampledToken(retry, compute, opts);
  }

  _penaltyPlan(vocab) {
    const s = this.scratch;
    if (s.penalty) return s.penalty;
    const groups = Math.min(MAX_ARGMAX_GROUPS, vocab >>> 8);
    const bytes = (64 + groups) * 8;
    const u = globalThis.GPUBufferUsage;
    const usage = u ? u.STORAGE | u.COPY_SRC | u.COPY_DST : 0x8c;
    const pairs = this._createEmptyBuffer(bytes, usage, 'penalty_pairs');
    // Pass -Infinity as runtime bits. WGSL rejects non-finite constant expressions.
    const uniform = this._createUniformBuffer(this._encodeU32(vocab, 0xff800000), 'u_penalty');
    const buffers = [s.logits, pairs];
    const ops = [
      this._lazyOp('extract_recent', EXTRACT_RECENT, uniform, buffers, 1),
      this._lazyOp('penalty_max', argmaxSource(true), uniform, buffers, groups),
    ];
    return s.penalty = { pairs, bytes, ops, history: new Uint32Array(128) };
  }

  async _readPenaltyWinner(enc, pass, vocab, penalty) {
    const { pairs, bytes, ops, history } = this._penaltyPlan(vocab);
    history.fill(0xffffffff);
    let count = 0;
    for (const id of new Set(this.recentTokens)) {
      if (id >= 0 && id < vocab) history[2 * count++] = id;
    }
    const read = this.scratch.readbackLogits;
    this.device.queue.writeBuffer(pairs, 0, history);
    this._encodeOpsIntoPass(pass, ops);
    pass.end();
    enc.copyBufferToBuffer(pairs, 0, read, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(globalThis.GPUMapMode?.READ ?? 1, 0, bytes);
    try {
      return penaltyWinner(read.getMappedRange(0, bytes), count, penalty);
    } finally {
      read.unmap();
    }
  }

  _shortlistPlan(vocab) {
    const s = this.scratch;
    if (s.shortlist) return s.shortlist;
    const bytes = 8 + SHORTLIST_LIMIT * 8;
    const u = globalThis.GPUBufferUsage;
    const list = this._createEmptyBuffer(bytes, u ? u.STORAGE | u.COPY_SRC : 0x84, 'shortlist');
    const uniform = this._createUniformBuffer(this._encodeU32(vocab, 71), 'u_shortlist');
    const ops = [
      this.argmaxOps[0],
      this._lazyOp('shortlist_threshold', SHORTLIST_THRESHOLD, uniform, [s.logits, list, s.candidates], 1),
      this._lazyOp('shortlist_gather', SHORTLIST_GATHER, uniform, [s.logits, list], Math.ceil(vocab / 256)),
    ];
    return s.shortlist = { list, ops, bytes };
  }

  async _readShortlist(enc, pass, vocab, opts) {
    const { list, ops, bytes } = this._shortlistPlan(vocab);
    const read = this.scratch.readbackLogits;
    this._encodeOpsIntoPass(pass, ops);
    pass.end();
    enc.copyBufferToBuffer(list, 0, read, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await read.mapAsync(globalThis.GPUMapMode?.READ ?? 1, 0, bytes);
    try {
      return sampleShortlist(read.getMappedRange(0, bytes), opts, this.recentTokens, this.rngBox);
    } finally {
      read.unmap();
    }
  }

  async _readGreedy(enc, pass, samplerOpts) {
    const gpuOps = this._prepareGpuMaskOps(samplerOpts);
    this._encodeOpsIntoPass(pass, gpuOps);
    pass.end();
    enc.copyBufferToBuffer(this.scratch.argmax, 0, this.scratch.readbackArgmax, 0, 4);
    this.device.queue.submit([enc.finish()]);
    await this.scratch.readbackArgmax.mapAsync(globalThis.GPUMapMode ? globalThis.GPUMapMode.READ : 1);
    try {
      return new Uint32Array(this.scratch.readbackArgmax.getMappedRange())[0];
    } finally {
      this.scratch.readbackArgmax.unmap();
    }
  }

  async _readSampledToken(enc, pass, samplerOpts) {
    const vocab = this.header.config.vocab;
    const temp = Number(samplerOpts.temperature ?? 0);
    const repPen = Number(samplerOpts.repeatPenalty ?? 1.0);
    if (temp <= 0 && repPen <= 1) return this._readGreedy(enc, pass, samplerOpts);
    const reduce = canReduceLogits(this, samplerOpts, vocab);
    if (reduce && temp <= 0 && repPen > 1) {
      seedSampler(this.rngBox, samplerOpts.seed);
      return this._readPenaltyWinner(enc, pass, vocab, repPen);
    }
    if (reduce && temp > 0 && canShortlist(this, vocab, samplerOpts.topK | 0)) {
      const chosen = await this._readShortlist(enc, pass, vocab, samplerOpts);
      if (chosen !== null) return chosen;
      // The gather never modifies logits. Retry only the copy, not the model.
      enc = this.device.createCommandEncoder();
    } else {
      pass.end();
    }
    enc.copyBufferToBuffer(this.scratch.logits, 0, this.scratch.readbackLogits, 0, vocab * 4);
    this.device.queue.submit([enc.finish()]);
    const readback = this.scratch.readbackLogits;
    await readback.mapAsync(globalThis.GPUMapMode ? globalThis.GPUMapMode.READ : 1);
    try {
      // Sampling is synchronous and never retains the mapped view.
      const logits = new Float32Array(readback.getMappedRange());
      seedSampler(this.rngBox, samplerOpts.seed);
      return sampleLogitView(logits, this.recentTokens, samplerOpts, this.rngBox, true);
    } finally {
      readback.unmap();
    }
  }

  async _forwardOneToken(tokenId, needLogits = false, samplerOpts = {}) {
    if (!this.header || !this.device) throw new Error('Model not loaded');
    const { vocab, runtimeMaxSeq: maxSeq } = this.header.config;
    const pos = this.kvPos;
    if (pos >= maxSeq) throw new Error(`KV cache full (${maxSeq})`);
    if (tokenId < 0 || tokenId >= vocab) throw new RangeError(`tokenId ${tokenId} out of bounds [0, ${vocab})`);
    this._ensureKv(pos + 1);
    const stage = this._tokenStage(1);
    this._stageRow(stage, tokenId, 0);
    if (stage.hiddenBytes) this.device.queue.writeBuffer(this.scratch.x, 0, stage.rows[0]);
    this.device.queue.writeBuffer(this.dynUniforms.sdpa, 0, stage.bytes, stage.hiddenBytes, PREFILL_PARAMS_BYTES);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this._encodeLayers(pass, pos + 1);

    this.kvPos = pos + 1;
    this._pushRecent(tokenId);

    if (!needLogits) {
      pass.end();
      this.device.queue.submit([enc.finish()]);
      return -1;
    }

    return this._sampleOutput(enc, pass, samplerOpts);
  }

  _tokenStage(count) {
    const { hidden, heads, kvHeads, headDim, ropeFreqBase, runtimeMaxSeq } = this.header.config;
    const cached = this.scratch.stage;
    if (cached && cached.rows.length >= count && cached.maxSeq === runtimeMaxSeq) return cached;
    const capacity = count === 1 ? 1 : Math.min(PREFILL_CHUNK, 2 ** Math.ceil(Math.log2(count)));
    const hiddenBytes = this.scratch.gpuEmbedding ? 0 : hidden * 4;
    const stride = hiddenBytes + PREFILL_PARAMS_BYTES;
    const bytes = new Uint8Array(capacity * stride);
    const params = new DataView(bytes.buffer);
    const rows = new Array(capacity);
    for (let k = 0; k < capacity; k++) {
      if (hiddenBytes) rows[k] = new Float32Array(bytes.buffer, k * stride, hidden);
      const off = k * stride + hiddenBytes;
      params.setUint32(off, heads, true);
      params.setUint32(off + 4, kvHeads, true);
      params.setUint32(off + 8, headDim, true);
      params.setUint32(off + 16, this.kvDimHalf, true);
      params.setUint32(off + 20, runtimeMaxSeq, true);
      params.setFloat32(off + 24, ropeFreqBase, true);
    }
    const rowBytes = ggmlRowBytes(this.embMeta.ggmlType, hidden);
    return this.scratch.stage = { rows, bytes, params, stride, hiddenBytes, rowBytes, maxSeq: runtimeMaxSeq };
  }

  _stageRow(stage, tid, k) {
    const { rows, params, stride, hiddenBytes, rowBytes } = stage;
    const off = k * stride + hiddenBytes;
    const row = tid * rowBytes;
    if (hiddenBytes) dequantRowByType(this.embBytes, this.embMeta.ggmlType, row, hiddenBytes / 4, rows[k]);
    else params.setUint32(off + 28, row, true);
    params.setUint32(off + 12, this.kvPos + k + 1, true);
  }

  _stageTokens(stage, tokens, start, count) {
    const { vocab } = this.header.config;
    for (let k = 0; k < count; k++) {
      const tid = tokens[start + k] | 0;
      if (tid < 0 || tid >= vocab) throw new RangeError(`tokenId ${tid} out of bounds [0, ${vocab})`);
      this._stageRow(stage, tid, k);
      if (start + k >= tokens.length - 64) this._pushRecent(tid);
    }
  }

  _encodePrefillChunk(stage, count, last, opts) {
    const { stride, hiddenBytes, bytes } = stage;
    const batch = this.prefillBatch;
    // writeBuffer snapshots the bytes, including a partial final chunk.
    this.device.queue.writeBuffer(batch, 0, bytes, 0, count * stride);
    const enc = this.device.createCommandEncoder();
    for (let k = 0; k < count; k++) {
      const off = k * stride;
      if (hiddenBytes) enc.copyBufferToBuffer(batch, off, this.scratch.x, 0, hiddenBytes);
      enc.copyBufferToBuffer(batch, off + hiddenBytes, this.dynUniforms.sdpa, 0, PREFILL_PARAMS_BYTES);
      const pass = enc.beginComputePass();
      this._encodeLayers(pass, this.kvPos + k + 1);
      if (last && k === count - 1) {
        this.kvPos += count;
        return this._sampleOutput(enc, pass, opts);
      }
      pass.end();
    }
    this.kvPos += count;
    this.device.queue.submit([enc.finish()]);
  }

  _canBatchPrefill() {
    if (!this.header || !this.device || !this.kvCaches.length) return false;
    const { hidden, inter, layers, kvHeads, headDim } = this.header.config;
    const kvDim = kvHeads * headDim;
    if (layers < 1 || hidden < 256 || inter < 256 || headDim % 2 !== 0) return false;
    if (hidden % 4 !== 0 || inter % 4 !== 0 || kvDim % 4 !== 0) return false;
    const w = this.weightBuffers;
    const okW = (name, cols) => {
      const entry = w[name];
      if (!entry) return false;
      const t = entry.meta.ggmlType;
      if (!PREFILL_GEMM_TYPES.has(t)) return false;
      const align = (t === GGML_TYPES.Q4_K || t === GGML_TYPES.Q6_K) ? 256 : 64;
      return cols % align === 0;
    };
    for (let l = 0; l < layers; l++) {
      const p = `blk.${l}.`;
      if (!okW(p + 'attn_q.weight', hidden) || !okW(p + 'attn_k.weight', hidden) ||
          !okW(p + 'attn_v.weight', hidden) || !okW(p + 'attn_output.weight', hidden) ||
          !okW(p + 'ffn_gate.weight', hidden) || !okW(p + 'ffn_up.weight', hidden) ||
          !okW(p + 'ffn_down.weight', inter)) return false;
    }
    return true;
  }

  async _prepareBatchPrefill() {
    const { hidden, inter, layers, ropeInterleaved } = this.header.config;
    const hasF16 = Boolean(this._hasF16 && this.device?.features?.has?.('shader-f16'));
    const maxSh = this._maxWgShMem || this.device?.limits?.maxComputeWorkgroupStorageSize || 16384;
    const maxActRow = Math.max(hidden, inter);
    // Keep batched prefill scratch bounded (~<= 64 MiB even for Llama-3.1-8B).
    const kvDim = this.header.config.kvHeads * this.header.config.headDim;
    const perTokBytes = (hidden * 4 + kvDim * 2 + inter * 3) * 4;
    const maxChunk = Math.max(16, Math.min(BATCH_PREFILL_CHUNK,
      2 ** Math.floor(Math.log2(Math.max(16, (32 * 1024 * 1024) / Math.max(1, perTokBytes))))));
    const maxSk = maxChunk <= 16 ? 8 : 4;
    const bytes = globalThis.GPUBufferUsage?.STORAGE ?? 0x80;
    const copyDst = globalThis.GPUBufferUsage?.COPY_DST ?? 0x08;
    const copySrc = globalThis.GPUBufferUsage?.COPY_SRC ?? 0x04;
    const bp = this.scratch.bp = {
      maxChunk, maxSk,
      x: this._createEmptyBuffer(maxChunk * hidden * 4, bytes | copyDst | copySrc, 'bp_x'),
      norm: this._createEmptyBuffer(maxChunk * hidden * 4, bytes, 'bp_norm'),
      q: this._createEmptyBuffer(maxChunk * hidden * 4, bytes, 'bp_q'),
      k: this._createEmptyBuffer(maxChunk * kvDim * 4, bytes, 'bp_k'),
      v: this._createEmptyBuffer(maxChunk * kvDim * 4, bytes, 'bp_v'),
      attn: this._createEmptyBuffer(maxChunk * hidden * 4, bytes, 'bp_attn'),
      gate: this._createEmptyBuffer(maxChunk * inter * 4, bytes, 'bp_gate'),
      up: this._createEmptyBuffer(maxChunk * inter * 4, bytes, 'bp_up'),
      act: this._createEmptyBuffer(maxChunk * inter * 4, bytes, 'bp_act'),
      partials: this._createEmptyBuffer(Math.max(maxSk * maxChunk, 8 * 16) * maxActRow * 4, bytes, 'bp_partials'),
      rowOffsets: this._createEmptyBuffer(maxChunk * 4, bytes | copyDst, 'bp_rows'),
      uNorm: this._createUniformBuffer(new Uint8Array(16), 'u_bp_norm'),
      uSwiglu: this._createUniformBuffer(new Uint8Array(16), 'u_bp_swiglu'),
      uRope: this._createUniformBuffer(new Uint8Array(PREFILL_PARAMS_BYTES), 'u_bp_rope'),
      uGemms: new Map(),
      uReds: new Map(),
      layerOps: null,
      kvGen: -1,
      lastM: -1,
      embBytesBuf: this.scratch.gpuEmbedding ? new Float32Array(0) : new Float32Array(maxChunk * hidden),
      rowOffArr: new Uint32Array(maxChunk),
    };

    const pending = [];
    const needPipe = (name, codeFn) => {
      if (!this.pipelines[name]) pending.push(this._compilePipeline(name, codeFn()));
    };
    needPipe('rmsnorm_batch', rmsnormBatchSource);
    if (this.scratch.gpuEmbedding) {
      needPipe(`embedding_norm_batch_${this.embMeta.ggmlType}`, () => embeddingNormBatchSource(this.embMeta.ggmlType));
    }
    const ropePipe = ropeInterleaved ? 'rope_append_batch_norm' : 'rope_append_batch_neox';
    bp.ropePipe = ropePipe;
    needPipe(ropePipe, () => ropeAppendBatchSource(ropeInterleaved));
    needPipe('sdpa_batch', sdpaBatchSource);
    for (const m of ['', 'bias', 'residual']) {
      needPipe(`reduce_splitk_${m || 'plain'}`, () => reduceSplitKSource(m));
    }

    const w = this.weightBuffers;
    const seenGemm = new Set();
    const regGemm = (name, cols) => {
      const t = w[name].meta.ggmlType;
      const cfg = prefillGemmConfig(hasF16, maxSh, cols);
      const pn = prefillGemmPipeName(t, cfg);
      if (!seenGemm.has(pn)) {
        seenGemm.add(pn);
        needPipe(pn, () => prefillGemmSource(t, cfg));
      }
      return { pipe: pn, cfg };
    };
    bp.gemmMeta = [];
    for (let l = 0; l < layers; l++) {
      const p = `blk.${l}.`;
      bp.gemmMeta.push({
        q: regGemm(p + 'attn_q.weight', hidden),
        k: regGemm(p + 'attn_k.weight', hidden),
        v: regGemm(p + 'attn_v.weight', hidden),
        ao: regGemm(p + 'attn_output.weight', hidden),
        gate: regGemm(p + 'ffn_gate.weight', hidden),
        up: regGemm(p + 'ffn_up.weight', hidden),
        down: regGemm(p + 'ffn_down.weight', inter),
      });
    }
    await Promise.all(pending);
    return bp;
  }

  _bpGemmUniform(rows, cols) {
    const bp = this.scratch.bp;
    const key = `${rows}x${cols}`;
    let u = bp.uGemms.get(key);
    if (!u) {
      u = this._createUniformBuffer(this._encodeU32(rows, cols, 1, 1), 'u_bpg_' + key);
      bp.uGemms.set(key, u);
    }
    return u;
  }

  _bpRedUniform(rows, cols) {
    const bp = this.scratch.bp;
    const key = `${rows}x${cols}`;
    let u = bp.uReds.get(key);
    if (!u) {
      u = this._createUniformBuffer(this._encodeU32(rows, 1, 1, 0), 'u_bpr_' + key);
      bp.uReds.set(key, u);
    }
    return u;
  }

  _bpLayerOps() {
    const bp = this.scratch.bp;
    const kvGen = this.scratch.batchKvGen | 0;
    if (bp.layerOps && bp.kvGen === kvGen) return bp.layerOps;
    const { hidden, inter, layers, kvHeads, headDim } = this.header.config;
    const kvDim = kvHeads * headDim;
    const w = this.weightBuffers;
    const mkProj = (meta, wEntry, biasEntry, inBuf, outBuf, rows, cols, mode) => {
      const uG = this._bpGemmUniform(rows, cols);
      const uR = this._bpRedUniform(rows, cols);
      const redPipe = `reduce_splitk_${mode || 'plain'}`;
      const redBufs = mode === 'bias' ? [bp.partials, outBuf, biasEntry.buffer] : [bp.partials, outBuf];
      return {
        gemmPipe: meta.pipe, cfg: meta.cfg, uG, rows, cols,
        gemmBg: this._makeBindGroup(meta.pipe, uG, [inBuf, wEntry.buffer, bp.partials]),
        redPipe, uR,
        redBg: this._makeBindGroup(redPipe, uR, redBufs),
      };
    };
    const layerOps = [];
    for (let l = 0; l < layers; l++) {
      const p = `blk.${l}.`;
      const gm = bp.gemmMeta[l];
      const kv = this.kvCaches[l];
      const embOp = (l === 0 && this.scratch.gpuEmbedding) ? {
        pipe: `embedding_norm_batch_${this.embMeta.ggmlType}`,
        bg: this._makeBindGroup(`embedding_norm_batch_${this.embMeta.ggmlType}`, bp.uNorm,
          [bp.x, w[`${p}attn_norm.weight`].buffer, bp.norm, w['token_embd.weight'].buffer, bp.rowOffsets]),
      } : {
        pipe: 'rmsnorm_batch',
        bg: this._makeBindGroup('rmsnorm_batch', bp.uNorm, [bp.x, w[`${p}attn_norm.weight`].buffer, bp.norm]),
      };
      layerOps.push({
        attnNorm: embOp,
        q: mkProj(gm.q, w[p + 'attn_q.weight'], w[p + 'attn_q.bias'], bp.norm, bp.q, hidden, hidden, w[p + 'attn_q.bias'] ? 'bias' : ''),
        k: mkProj(gm.k, w[p + 'attn_k.weight'], w[p + 'attn_k.bias'], bp.norm, bp.k, kvDim, hidden, w[p + 'attn_k.bias'] ? 'bias' : ''),
        v: mkProj(gm.v, w[p + 'attn_v.weight'], w[p + 'attn_v.bias'], bp.norm, bp.v, kvDim, hidden, w[p + 'attn_v.bias'] ? 'bias' : ''),
        ropeBg: this._makeBindGroup(bp.ropePipe, bp.uRope, [bp.q, bp.k, bp.v, kv.k, kv.v]),
        sdpaBg: this._makeBindGroup('sdpa_batch', bp.uRope, [bp.q, kv.k, kv.v, bp.attn]),
        ao: mkProj(gm.ao, w[p + 'attn_output.weight'], null, bp.attn, bp.x, hidden, hidden, 'residual'),
        ffnNorm: { pipe: 'rmsnorm_batch', bg: this._makeBindGroup('rmsnorm_batch', bp.uNorm, [bp.x, w[`${p}ffn_norm.weight`].buffer, bp.norm]) },
        gate: mkProj(gm.gate, w[p + 'ffn_gate.weight'], null, bp.norm, bp.gate, inter, hidden, ''),
        up: mkProj(gm.up, w[p + 'ffn_up.weight'], null, bp.norm, bp.up, inter, hidden, ''),
        swigluBg: this._makeBindGroup('swiglu_mul', bp.uSwiglu, [bp.gate, bp.up, bp.act]),
        down: mkProj(gm.down, w[p + 'ffn_down.weight'], null, bp.act, bp.x, hidden, inter, 'residual'),
      });
    }
    bp.layerOps = layerOps;
    bp.kvGen = kvGen;
    return layerOps;
  }

  _encodeBatchPrefillChunk(tokens, start, count, last, opts) {
    const bp = this.scratch.bp;
    const { hidden, inter, heads, kvHeads, headDim, vocab, rmsEps, ropeFreqBase, runtimeMaxSeq } = this.header.config;
    const rowBytes = ggmlRowBytes(this.embMeta.ggmlType, hidden);
    if (this.scratch.gpuEmbedding) {
      for (let k = 0; k < count; k++) {
        const tid = tokens[start + k] | 0;
        if (tid < 0 || tid >= vocab) throw new RangeError(`tokenId ${tid} out of bounds [0, ${vocab})`);
        bp.rowOffArr[k] = tid * rowBytes;
        if (start + k >= tokens.length - 64) this._pushRecent(tid);
      }
      this.device.queue.writeBuffer(bp.rowOffsets, 0, bp.rowOffArr.buffer, 0, count * 4);
    } else {
      for (let k = 0; k < count; k++) {
        const tid = tokens[start + k] | 0;
        if (tid < 0 || tid >= vocab) throw new RangeError(`tokenId ${tid} out of bounds [0, ${vocab})`);
        const dstView = new Float32Array(bp.embBytesBuf.buffer, k * hidden * 4, hidden);
        dequantRowByType(this.embBytes, this.embMeta.ggmlType, tid * rowBytes, hidden, dstView);
        if (start + k >= tokens.length - 64) this._pushRecent(tid);
      }
      this.device.queue.writeBuffer(bp.x, 0, bp.embBytesBuf.buffer, 0, count * hidden * 4);
    }

    const basePos = this.kvPos;
    const abNorm = new ArrayBuffer(16);
    const dvNorm = new DataView(abNorm);
    dvNorm.setUint32(0, hidden, true); dvNorm.setFloat32(4, rmsEps, true); dvNorm.setUint32(8, count, true);
    this.device.queue.writeBuffer(bp.uNorm, 0, abNorm);
    this.device.queue.writeBuffer(bp.uSwiglu, 0, this._encodeU32(count * inter, 0));
    const abRope = new ArrayBuffer(PREFILL_PARAMS_BYTES);
    const dvRope = new DataView(abRope);
    dvRope.setUint32(0, heads, true); dvRope.setUint32(4, kvHeads, true); dvRope.setUint32(8, headDim, true);
    dvRope.setUint32(12, basePos, true); dvRope.setUint32(16, this.kvDimHalf, true); dvRope.setUint32(20, runtimeMaxSeq, true);
    dvRope.setFloat32(24, ropeFreqBase, true); dvRope.setUint32(28, count, true);
    this.device.queue.writeBuffer(bp.uRope, 0, abRope);

    // Update unique (rows, cols) GEMM and reduce uniforms once per chunk.
    const layers = this._bpLayerOps();
    const seenG = new Set(), seenR = new Set();
    const writeProjUni = (proj) => {
      const sk = Math.min(bp.maxSk, prefillGemmSplitK(proj.cols, proj.rows, count, proj.cfg));
      const gk = `${proj.rows}x${proj.cols}`;
      if (!seenG.has(gk)) {
        seenG.add(gk);
        this.device.queue.writeBuffer(proj.uG, 0, this._encodeU32(proj.rows, proj.cols, count, sk));
      }
      if (!seenR.has(gk)) {
        seenR.add(gk);
        this.device.queue.writeBuffer(proj.uR, 0, this._encodeU32(proj.rows, count, sk, 0));
      }
      return sk;
    };
    const l0 = layers[0];
    const skMap = {
      q: writeProjUni(l0.q), k: writeProjUni(l0.k), v: writeProjUni(l0.v),
      ao: writeProjUni(l0.ao), gate: writeProjUni(l0.gate), up: writeProjUni(l0.up), down: writeProjUni(l0.down),
    };

    const ropeWgX = Math.ceil((heads + kvHeads) * (headDim >> 1) / 64);
    const swigluWgX = Math.ceil((count * inter) / 256);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    const emitProj = (proj, sk) => {
      pass.setPipeline(this.pipelines[proj.gemmPipe]);
      pass.setBindGroup(0, proj.gemmBg);
      pass.dispatchWorkgroups(Math.ceil(proj.rows / proj.cfg.tileR), Math.ceil(count / proj.cfg.tileM), sk);
      pass.setPipeline(this.pipelines[proj.redPipe]);
      pass.setBindGroup(0, proj.redBg);
      pass.dispatchWorkgroups(Math.ceil(((count * proj.rows) >> 2) / 256), 1);
    };
    for (let l = 0; l < layers.length; l++) {
      const op = layers[l];
      pass.setPipeline(this.pipelines[op.attnNorm.pipe]);
      pass.setBindGroup(0, op.attnNorm.bg);
      pass.dispatchWorkgroups(count, 1);
      emitProj(op.q, skMap.q);
      emitProj(op.k, skMap.k);
      emitProj(op.v, skMap.v);
      pass.setPipeline(this.pipelines[bp.ropePipe]);
      pass.setBindGroup(0, op.ropeBg);
      pass.dispatchWorkgroups(ropeWgX, count);
      pass.setPipeline(this.pipelines.sdpa_batch);
      pass.setBindGroup(0, op.sdpaBg);
      pass.dispatchWorkgroups(heads, count);
      emitProj(op.ao, skMap.ao);
      pass.setPipeline(this.pipelines[op.ffnNorm.pipe]);
      pass.setBindGroup(0, op.ffnNorm.bg);
      pass.dispatchWorkgroups(count, 1);
      emitProj(op.gate, skMap.gate);
      emitProj(op.up, skMap.up);
      pass.setPipeline(this.pipelines.swiglu_mul);
      pass.setBindGroup(0, op.swigluBg);
      pass.dispatchWorkgroups(swigluWgX, 1);
      emitProj(op.down, skMap.down);
    }
    this.kvPos = basePos + count;
    if (!last) {
      pass.end();
      this.device.queue.submit([enc.finish()]);
      return;
    }
    pass.end();
    enc.copyBufferToBuffer(bp.x, (count - 1) * hidden * 4, this.scratch.x, 0, hidden * 4);
    const outPass = enc.beginComputePass();
    return this._sampleOutput(enc, outPass, opts);
  }

  /** Submit prompt chunks, projecting logits only on the final token. */
  async prefill(tokenIds, samplerOpts = {}) {
    if (!this.header || !this.device) throw new Error('Model not loaded');
    if (!Array.isArray(tokenIds) && !ArrayBuffer.isView(tokenIds)) {
      throw new TypeError('tokenIds must be an array of integers');
    }
    const total = tokenIds.length;
    if (!total) throw new Error('tokenIds must be non-empty');
    if (total === 1) return this._forwardOneToken(tokenIds[0] | 0, true, samplerOpts);
    const maxSeq = this.header.config.runtimeMaxSeq;
    if (this.kvPos + total > maxSeq) {
      throw new Error(`KV cache full (${this.kvPos + total} > ${maxSeq})`);
    }

    this._ensureKv(this.kvPos + total);
    if (this._canBatchPrefill()) {
      const bp = this.scratch.bp ?? await this._prepareBatchPrefill();
      const chunkSz = bp.maxChunk;
      for (let start = 0; start < total; start += chunkSz) {
        const count = Math.min(chunkSz, total - start);
        const last = start + count === total;
        const result = this._encodeBatchPrefillChunk(tokenIds, start, count, last, samplerOpts);
        if (last) return result;
      }
    }
    const stage = this._tokenStage(Math.min(total, PREFILL_CHUNK));
    for (let start = 0; start < total; start += PREFILL_CHUNK) {
      const count = Math.min(PREFILL_CHUNK, total - start);
      this._stageTokens(stage, tokenIds, start, count);
      const last = start + count === total;
      const result = this._encodePrefillChunk(stage, count, last, samplerOpts);
      if (last) return result;
    }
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
      kvCapacity: this.kvCapacity,
      kvMaxBytes: c.layers * 2 * c.runtimeMaxSeq * this.kvDimHalf * 4,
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
