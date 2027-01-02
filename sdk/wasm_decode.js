// Decode synchronously. The ID prefix and UTF-8 output share one allocation,
// and no view of the allocation escapes the call.
const littleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
const decoder = new TextDecoder();

export function decodeWasmIds(e, ids, lastError) {
  const count = ids.length;
  if (count > 1048576) throw new RangeError('WASM decode supports at most 1048576 IDs');
  const prefix = Math.max(4, count * 4);
  let cap = Math.max(64, count * 16);
  for (let attempt = 0; attempt < 6; attempt++) {
    const size = prefix + cap;
    const p = e.alien_wasm_alloc(size) >>> 0;
    if (!p) throw new Error(`WASM allocation failed (${size} bytes)`);
    try {
      if (count >= 64 && littleEndian && !(p & 3)) {
        new Int32Array(e.memory.buffer, p, count).set(ids);
      } else {
        const view = new DataView(e.memory.buffer, p, prefix);
        for (let i = 0; i < count; i++) view.setInt32(i * 4, ids[i] | 0, true);
      }
      const rc = e.ac_wasm_decode(p, count, p + prefix, cap);
      if (rc === -6) {
        cap = Math.max(cap + 1, e.ac_wasm_last_needed());
        if (cap > 16777216) throw new RangeError('WASM decode output exceeds 16 MiB');
        continue;
      }
      if (rc < 0) throw new Error(`WASM call failed (rc=${rc}) ${lastError()}`);
      if (rc > cap) throw new RangeError('WASM decode returned an invalid length');
      // Decode may grow memory, invalidating the input view.
      return decoder.decode(new Uint8Array(e.memory.buffer, p + prefix, rc));
    } finally {
      e.alien_wasm_free(p, size);
    }
  }
  throw new Error('Exceeded WASM -6 buffer resize retries');
}
