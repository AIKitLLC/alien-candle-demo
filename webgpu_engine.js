// web/webgpu_engine.js -- Zero-dep opt-in WebGPU WGSL inference engine for alien-candle.
//
// Exports:
//   - isWebGpuAvailable()          : probes navigator.gpu + requestAdapter()
//   - GGML_TYPES, ggmlRowBytes()   : GGML type codes and row-byte calculations
//   - parseGgufHeader(input)       : pure JS GGUF v2/v3 parser (llama & qwen2 + QKV biases)
//   - f16ToF32(h)                  : IEEE-754 binary16 -> float32 helper
//   - dequantF16/Q4_0/Q8_0/Q4_K    : CPU reference decoders (exact parity with lib/ac_gguf.aln)
//   - dequantQ6_K                  : additional CPU reference decoder for Q6_K
//   - WGSL_SHADERS                 : 13 WGSL compute shaders (rmsnorm..argmax)
//   - WebGpuLlamaEngine            : GPU-resident quantized weights & KV-cache engine

const dec = new TextDecoder();

export const GGML_TYPES = Object.freeze({
  F32: 0,
  F16: 1,
  Q4_0: 2,
  Q8_0: 8,
  Q4_K: 12,
  Q6_K: 14,
});

const GGML_TYPE_NAMES = Object.freeze({
  0: 'F32',
  1: 'F16',
  2: 'Q4_0',
  8: 'Q8_0',
  12: 'Q4_K',
  14: 'Q6_K',
});

const GGML_BLOCK_INFO = Object.freeze({
  0: { blockSize: 1, typeSize: 4 },     // F32
  1: { blockSize: 1, typeSize: 2 },     // F16
  2: { blockSize: 32, typeSize: 18 },   // Q4_0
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
 * Matches lib/ac_gguf.aln f16-bits->f32 including subnormals, inf, and NaN.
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
      // Subnormal binary16 -> normalized binary32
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

// ---- CPU Reference Block Decoders (bit-accurate parity with lib/ac_gguf.aln) ----

/**
 * Dequantizes `count` F16 elements starting at byte offset `off`.
 */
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

/**
 * Dequantizes `count` Q4_0 elements (18B / 32 weights).
 * Layout: f16 d, 16B split-half nibbles (lo -> j, hi -> j + 16), value = (nibble - 8) * d.
 */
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
 * Dequantizes `count` Q8_0 elements (34B / 32 weights).
 * Layout: f16 d, 32B signed int8, value = q * d.
 */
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

/**
 * Dequantizes `count` Q4_K super-block elements (144B / 256 weights).
 * Matches GGML / lib/ac_gguf.aln exact get_scale_min_k4 layout.
 */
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

/**
 * Dequantizes `count` Q6_K super-block elements (210B / 256 weights).
 */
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

// ---- Pure JS GGUF v2/v3 Parser (llama & qwen2 + qkv_bias) ----

/**
 * Parses a GGUF v2/v3 binary header and tensor table without dequantizing weights.
 */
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
        // Skip large non-token arrays to keep parsing fast and lean.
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
    if (nDims > 8) throw new Error(`Invalid tensor nDims=${nDims} for ${name}`);
    const dims = new Array(nDims);
    for (let d = 0; d < nDims; d++) {
      ensure(8);
      dims[d] = Number(dv.getBigUint64(off, true));
      off += 8;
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
    const cols = dims.length > 0 ? dims[0] : 0;
    const rows = dims.length > 1 ? dims.slice(1).reduce((a, b) => a * b, 1) : 1;
    const byteLength = cols === 0 ? 0 : ggmlRowBytes(ggmlType, cols) * rows;
    const isBias = name.endsWith('.bias');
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
      hasQkvBias,
    },
    hasQkvBias,
    tensors: rawTensors,
    tensorMap,
    quantTypes: Array.from(quantSet),
    vocab: tokens
      ? {
          tokens,
          bosId: typeof meta['tokenizer.ggml.bos_token_id'] === 'number' ? meta['tokenizer.ggml.bos_token_id'] : -1,
          eosId: typeof meta['tokenizer.ggml.eos_token_id'] === 'number' ? meta['tokenizer.ggml.eos_token_id'] : 2,
          modelType: typeof meta['tokenizer.ggml.model'] === 'string' ? meta['tokenizer.ggml.model'] : arch,
          chatTemplate: typeof meta['tokenizer.chat_template'] === 'string' ? meta['tokenizer.chat_template'] : null,
        }
      : null,
  };
}

// ---- WebGPU Availability Probe ----

/**
 * Safely probes whether WebGPU is available and an adapter can be acquired.
 */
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

// ---- WGSL Compute Shaders (13 kernels) ----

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
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= params.rows) { return; }
  let base = row * params.cols;
  var acc: f32 = 0.0;
  for (var c: u32 = 0u; c < params.cols; c = c + 1u) {
    acc = acc + w[base + c] * x[c];
  }
  out[row] = acc;
}
`,

  gemv_f16: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= params.rows) { return; }
  let pairs = params.cols >> 1u;
  let base = row * pairs;
  var acc: f32 = 0.0;
  for (var i: u32 = 0u; i < pairs; i = i + 1u) {
    let pair = unpack2x16float(w_u32[base + i]);
    let c = i << 1u;
    acc = acc + pair.x * x[c] + pair.y * x[c + 1u];
  }
  out[row] = acc;
}
`,

  gemv_q4_0: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

fn read_u8(byte_idx: u32) -> u32 {
  let word = w_bytes[byte_idx >> 2u];
  return (word >> ((byte_idx & 3u) * 8u)) & 0xffu;
}

fn read_f16(byte_idx: u32) -> f32 {
  let lo = read_u8(byte_idx);
  let hi = read_u8(byte_idx + 1u);
  return unpack2x16float(lo | (hi << 8u)).x;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= params.rows) { return; }
  let nb = params.cols >> 5u;
  let row_off = row * nb * 18u;
  var acc: f32 = 0.0;
  for (var b: u32 = 0u; b < nb; b = b + 1u) {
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
  }
  out[row] = acc;
}
`,

  gemv_q8_0: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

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

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= params.rows) { return; }
  let nb = params.cols >> 5u;
  let row_off = row * nb * 34u;
  var acc: f32 = 0.0;
  for (var b: u32 = 0u; b < nb; b = b + 1u) {
    let boff = row_off + b * 34u;
    let d = read_f16(boff);
    let qoff = boff + 2u;
    let xoff = b << 5u;
    var blk: f32 = 0.0;
    for (var j: u32 = 0u; j < 32u; j = j + 1u) {
      blk = blk + read_i8(qoff + j) * x[xoff + j];
    }
    acc = acc + d * blk;
  }
  out[row] = acc;
}
`,

  gemv_q4_k: /* wgsl */ `
struct Params {
  rows: u32,
  cols: u32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_bytes: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

fn read_u8(byte_idx: u32) -> u32 {
  let word = w_bytes[byte_idx >> 2u];
  return (word >> ((byte_idx & 3u) * 8u)) & 0xffu;
}

fn read_f16(byte_idx: u32) -> f32 {
  let lo = read_u8(byte_idx);
  let hi = read_u8(byte_idx + 1u);
  return unpack2x16float(lo | (hi << 8u)).x;
}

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
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= params.rows) { return; }
  let nb = params.cols >> 8u;
  let row_off = row * nb * 144u;
  var acc: f32 = 0.0;
  for (var b: u32 = 0u; b < nb; b = b + 1u) {
    let boff = row_off + b * 144u;
    let d = read_f16(boff);
    let dmin = read_f16(boff + 2u);
    let soff = boff + 4u;
    let xbase = b << 8u;
    for (var g: u32 = 0u; g < 4u; g = g + 1u) {
      let qoff = boff + 16u + (g << 5u);
      let is_idx = g << 1u;
      let d1 = d * k4_scale(soff, is_idx);
      let m1 = dmin * k4_min(soff, is_idx);
      let d2 = d * k4_scale(soff, is_idx + 1u);
      let m2 = dmin * k4_min(soff, is_idx + 1u);
      let x1 = xbase + (g << 6u);
      let x2 = x1 + 32u;
      for (var l: u32 = 0u; l < 32u; l = l + 1u) {
        let byte = read_u8(qoff + l);
        let q1 = f32(byte & 0x0fu);
        let q2 = f32((byte >> 4u) & 0x0fu);
        acc = acc + (d1 * q1 - m1) * x[x1 + l] + (d2 * q2 - m2) * x[x2 + l];
      }
    }
  }
  out[row] = acc;
}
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

  kv_append: /* wgsl */ `
struct Params {
  kv_dim: u32,
  pos: u32,
  max_seq: u32,
  pad0: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.kv_dim || params.pos >= params.max_seq) { return; }
  let dst = params.pos * params.kv_dim + i;
  k_cache[dst] = k_in[i];
  v_cache[dst] = v_in[i];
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
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let h = gid.x;
  if (h >= params.n_heads) { return; }
  let group_size = params.n_heads / params.n_kv_heads;
  let kvh = h / group_size;
  let kv_dim = params.n_kv_heads * params.head_dim;
  let q_base = h * params.head_dim;
  let scale = inverseSqrt(f32(params.head_dim));

  var max_score: f32 = -3.402823466e38;
  for (var t: u32 = 0u; t < params.seq_len; t = t + 1u) {
    let k_base = t * kv_dim + kvh * params.head_dim;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
      dot = dot + q[q_base + d] * k_cache[k_base + d];
    }
    let s = dot * scale;
    if (s > max_score) { max_score = s; }
  }

  var denom: f32 = 0.0;
  for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
    out[q_base + d] = 0.0;
  }
  for (var t: u32 = 0u; t < params.seq_len; t = t + 1u) {
    let k_base = t * kv_dim + kvh * params.head_dim;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
      dot = dot + q[q_base + d] * k_cache[k_base + d];
    }
    let w = exp(dot * scale - max_score);
    denom = denom + w;
    for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
      out[q_base + d] = out[q_base + d] + w * v_cache[k_base + d];
    }
  }
  let inv_d = select(0.0, 1.0 / denom, denom > 0.0);
  for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
    out[q_base + d] = out[q_base + d] * inv_d;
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
});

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
      const slice = u8.slice(absOffset, absOffset + cols * 4);
      return new Float32Array(slice.buffer);
    }
    case GGML_TYPES.F16:
      return dequantF16(u8, absOffset, cols);
    case GGML_TYPES.Q4_0:
      return dequantQ4_0(u8, absOffset, cols);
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

export class WebGpuLlamaEngine {
  constructor(opts = {}) {
    this.opts = opts;
    this.device = null;
    this.adapter = null;
    this.pipelines = Object.create(null);
    this.header = null;
    this.rawGguf = null;
    this.weightBuffers = Object.create(null);
    this.kvCaches = [];
    this.scratch = Object.create(null);
    this.allBuffers = [];
    this.kvPos = 0;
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
    this.device = await this.adapter.requestDevice();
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

  _createEmptyBuffer(byteSize, usage, label = 'ac_scratch') {
    const size = Math.max(4, (byteSize + 3) & ~3);
    return this._trackBuffer(this.device.createBuffer({ label, size, usage }));
  }

  _destroyModelBuffers() {
    for (const b of this.allBuffers) {
      try { b.destroy(); } catch { /* ignore */ }
    }
    this.allBuffers = [];
    this.weightBuffers = Object.create(null);
    this.kvCaches = [];
    this.scratch = Object.create(null);
    this.weightBytes = 0;
  }

  async loadGguf(arrayBuffer) {
    if (!this.device) await this.init();
    this._destroyModelBuffers();

    const u8 = toUint8Array(arrayBuffer);
    const header = parseGgufHeader(u8);
    this.header = header;
    this.rawGguf = u8;

    const STORAGE_DST = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.STORAGE | globalThis.GPUBufferUsage.COPY_DST)
      : (0x80 | 0x08);
    const STORAGE_SRC = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.STORAGE | globalThis.GPUBufferUsage.COPY_SRC | globalThis.GPUBufferUsage.COPY_DST)
      : (0x80 | 0x04 | 0x08);
    const MAP_READ_DST = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.MAP_READ | globalThis.GPUBufferUsage.COPY_DST)
      : (0x01 | 0x08);

    // Upload quantized tensor payloads directly to GPUBuffer (no F32 expansion).
    for (const t of header.tensors) {
      if (t.absOffset + t.byteLength > u8.byteLength) {
        throw new Error(`GGUF tensor "${t.name}" exceeds file length`);
      }
      const slice = u8.subarray(t.absOffset, t.absOffset + t.byteLength);
      this.weightBuffers[t.name] = {
        meta: t,
        buffer: this._createStorageBuffer(slice, 0, t.name),
      };
      this.weightBytes += t.byteLength;
    }

    const { hidden, inter, layers, kvHeads, headDim, vocab, maxSeq } = header.config;
    const clampedSeq = Math.min(maxSeq || 512, this.opts.maxSeq || 2048);
    header.config.runtimeMaxSeq = clampedSeq;
    const kvDim = kvHeads * headDim;
    const kvLayerBytes = clampedSeq * kvDim * 4;

    this.kvCaches = [];
    for (let l = 0; l < layers; l++) {
      this.kvCaches.push({
        k: this._createEmptyBuffer(kvLayerBytes, STORAGE_DST, `kv_k_${l}`),
        v: this._createEmptyBuffer(kvLayerBytes, STORAGE_DST, `kv_v_${l}`),
      });
    }

    this.scratch = {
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
      readbackArgmax: this._createEmptyBuffer(4, MAP_READ_DST, 'rb_argmax'),
      readbackLogits: this._createEmptyBuffer(vocab * 4, MAP_READ_DST, 'rb_logits'),
    };
    this.kvPos = 0;
    return this.getInfo();
  }

  resetKv() {
    this.kvPos = 0;
  }

  _dispatch(encoder, pipeName, bindings, workgroupsX, uniformBytes) {
    const UNIFORM_DST = globalThis.GPUBufferUsage
      ? (globalThis.GPUBufferUsage.UNIFORM | globalThis.GPUBufferUsage.COPY_DST)
      : (0x40 | 0x08);
    const uBuf = this.device.createBuffer({
      size: Math.max(16, uniformBytes.byteLength),
      usage: UNIFORM_DST,
    });
    this.device.queue.writeBuffer(uBuf, 0, uniformBytes);
    const pipe = this.pipelines[pipeName];
    const entries = [{ binding: 0, resource: { buffer: uBuf } }];
    for (let i = 0; i < bindings.length; i++) {
      entries.push({ binding: i + 1, resource: { buffer: bindings[i] } });
    }
    const bg = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(workgroupsX);
    pass.end();
    return uBuf;
  }

  _gemvPipeFor(tcode) {
    switch (tcode) {
      case GGML_TYPES.F32: return 'gemv_f32';
      case GGML_TYPES.F16: return 'gemv_f16';
      case GGML_TYPES.Q4_0: return 'gemv_q4_0';
      case GGML_TYPES.Q8_0: return 'gemv_q8_0';
      case GGML_TYPES.Q4_K: return 'gemv_q4_k';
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

  async _forwardOneToken(tokenId, needLogits = false) {
    if (!this.header || !this.device) throw new Error('Model not loaded');
    const cfg = this.header.config;
    const { hidden, inter, layers, heads, kvHeads, headDim, vocab, rmsEps, ropeFreqBase } = cfg;
    const kvDim = kvHeads * headDim;
    const maxSeq = cfg.runtimeMaxSeq;
    if (this.kvPos >= maxSeq) throw new Error(`KV cache full (${maxSeq})`);
    if (tokenId < 0 || tokenId >= vocab) throw new RangeError(`tokenId ${tokenId} out of bounds [0, ${vocab})`);

    // Dequantize single embedding row on CPU and upload to scratch.x.
    const emb = this.header.tensorMap['token_embd.weight'];
    const rowBytes = ggmlRowBytes(emb.ggmlType, hidden);
    const embRow = dequantRowByType(this.rawGguf, emb.ggmlType, emb.absOffset + tokenId * rowBytes, hidden);
    this.device.queue.writeBuffer(this.scratch.x, 0, embRow);

    const enc = this.device.createCommandEncoder();
    const tempUniforms = [];
    const disp = (pipe, bufs, wgx, uni) => {
      tempUniforms.push(this._dispatch(enc, pipe, bufs, wgx, uni));
    };

    const pos = this.kvPos;
    const s = this.scratch;

    for (let l = 0; l < layers; l++) {
      const p = `blk.${l}.`;
      const attnNorm = this.weightBuffers[`${p}attn_norm.weight`].buffer;
      disp('rmsnorm', [s.x, attnNorm, s.norm], 1, this._encodeNormParams(hidden, rmsEps));

      for (const [suffix, outBuf, rows] of [
        ['attn_q.weight', s.q, hidden],
        ['attn_k.weight', s.k, kvDim],
        ['attn_v.weight', s.v, kvDim],
      ]) {
        const w = this.weightBuffers[`${p}${suffix}`];
        disp(this._gemvPipeFor(w.meta.ggmlType), [s.norm, w.buffer, outBuf], Math.ceil(rows / 64), this._encodeU32(rows, hidden));
      }

      // Optional Qwen2 QKV biases.
      for (const [suffix, target, n] of [
        ['attn_q.bias', s.q, hidden],
        ['attn_k.bias', s.k, kvDim],
        ['attn_v.bias', s.v, kvDim],
      ]) {
        const b = this.weightBuffers[`${p}${suffix}`];
        if (b) disp('add_bias', [b.buffer, target], Math.ceil(n / 256), this._encodeU32(n, 0));
      }

      disp('rope_neox', [s.q], Math.ceil((heads * (headDim >> 1)) / 64), this._encodeRopeParams(heads, headDim, pos, ropeFreqBase));
      disp('rope_neox', [s.k], Math.ceil((kvHeads * (headDim >> 1)) / 64), this._encodeRopeParams(kvHeads, headDim, pos, ropeFreqBase));

      const kv = this.kvCaches[l];
      disp('kv_append', [s.k, s.v, kv.k, kv.v], Math.ceil(kvDim / 256), this._encodeU32(kvDim, pos, maxSeq));
      disp('gqa_causal_sdpa', [s.q, kv.k, kv.v, s.attn], Math.ceil(heads / 64), this._encodeU32(heads, kvHeads, headDim, pos + 1));

      const wo = this.weightBuffers[`${p}attn_output.weight`];
      disp(this._gemvPipeFor(wo.meta.ggmlType), [s.attn, wo.buffer, s.proj], Math.ceil(hidden / 64), this._encodeU32(hidden, hidden));
      disp('residual_add', [s.proj, s.x], Math.ceil(hidden / 256), this._encodeU32(hidden, 0));

      const ffnNorm = this.weightBuffers[`${p}ffn_norm.weight`].buffer;
      disp('rmsnorm', [s.x, ffnNorm, s.norm], 1, this._encodeNormParams(hidden, rmsEps));

      const wGate = this.weightBuffers[`${p}ffn_gate.weight`];
      const wUp = this.weightBuffers[`${p}ffn_up.weight`];
      const wDown = this.weightBuffers[`${p}ffn_down.weight`];
      disp(this._gemvPipeFor(wGate.meta.ggmlType), [s.norm, wGate.buffer, s.gate], Math.ceil(inter / 64), this._encodeU32(inter, hidden));
      disp(this._gemvPipeFor(wUp.meta.ggmlType), [s.norm, wUp.buffer, s.up], Math.ceil(inter / 64), this._encodeU32(inter, hidden));
      disp('swiglu_mul', [s.gate, s.up, s.act], Math.ceil(inter / 256), this._encodeU32(inter, 0));
      disp(this._gemvPipeFor(wDown.meta.ggmlType), [s.act, wDown.buffer, s.proj], Math.ceil(hidden / 64), this._encodeU32(hidden, inter));
      disp('residual_add', [s.proj, s.x], Math.ceil(hidden / 256), this._encodeU32(hidden, 0));
    }

    this.kvPos = pos + 1;

    if (!needLogits) {
      this.device.queue.submit([enc.finish()]);
      for (const u of tempUniforms) u.destroy();
      return -1;
    }

    const outNorm = this.weightBuffers['output_norm.weight'].buffer;
    disp('rmsnorm', [s.x, outNorm, s.norm], 1, this._encodeNormParams(hidden, rmsEps));
    const lmHead = this.weightBuffers['output.weight'] || this.weightBuffers['token_embd.weight'];
    disp(this._gemvPipeFor(lmHead.meta.ggmlType), [s.norm, lmHead.buffer, s.logits], Math.ceil(vocab / 64), this._encodeU32(vocab, hidden));
    disp('argmax', [s.logits, s.argmax], 1, this._encodeU32(vocab, 0));

    enc.copyBufferToBuffer(s.argmax, 0, s.readbackArgmax, 0, 4);
    this.device.queue.submit([enc.finish()]);
    for (const u of tempUniforms) u.destroy();

    await s.readbackArgmax.mapAsync(globalThis.GPUMapMode ? globalThis.GPUMapMode.READ : 1);
    const id = new Uint32Array(s.readbackArgmax.getMappedRange())[0];
    s.readbackArgmax.unmap();
    return id;
  }

  async prefill(tokenIds) {
    if (!Array.isArray(tokenIds) && !ArrayBuffer.isView(tokenIds)) {
      throw new TypeError('tokenIds must be an array of integers');
    }
    if (tokenIds.length === 0) throw new Error('tokenIds must be non-empty');
    let last = -1;
    for (let i = 0; i < tokenIds.length; i++) {
      last = await this._forwardOneToken(tokenIds[i] | 0, i === tokenIds.length - 1);
    }
    return last;
  }

  async step(tokenId, _samplerOpts = {}) {
    return this._forwardOneToken(tokenId | 0, true);
  }

  getInfo() {
    if (!this.header) {
      return {
        loaded: false,
        backend: 'webgpu',
        initialized: Boolean(this.device),
        shaderCount: Object.keys(WGSL_SHADERS).length,
      };
    }
    const c = this.header.config;
    return {
      loaded: true,
      backend: 'webgpu',
      arch: c.arch,
      hasQkvBias: c.hasQkvBias,
      vocab: c.vocab,
      hidden: c.hidden,
      inter: c.inter,
      layers: c.layers,
      heads: c.heads,
      kvHeads: c.kvHeads,
      maxSeq: c.runtimeMaxSeq || c.maxSeq,
      kvSeqLen: this.kvPos,
      weightBytes: this.weightBytes,
      quantTypes: this.header.quantTypes,
      gpuBuffers: this.allBuffers.length,
    };
  }

  dispose() {
    this._destroyModelBuffers();
    try { this.device?.destroy?.(); } catch { /* ignore */ }
    this.device = null;
    this.adapter = null;
    this.pipelines = Object.create(null);
    this.header = null;
    this.rawGguf = null;
    this.disposed = true;
  }
}
