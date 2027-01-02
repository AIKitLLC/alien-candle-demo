// Public and asynchronous consumers own the returned words. A mask view
// into FSM memory must never escape the synchronous reader.
export function copyMask(raw) {
  if (raw.byteLength < 8) return { kind: 0 };
  if (raw.byteOffset & 3) raw = raw.slice();
  const words = new Uint32Array(raw.buffer, raw.byteOffset, raw.byteLength >>> 2);
  const count = words[1];
  if (words[0] === 1) return { kind: 1, ids: words.slice(2, 2 + count) };
  if (words[0] === 2) return { kind: 2, words: words.slice(2), validCount: count };
  return { kind: 0 };
}

// Cache only capacity. Every step still computes the current FSM state.
// The reader owns the -6 retry loop and frees the view after consume returns.
export function createMaskReader(readBytes, fill) {
  let capacity = 1024;
  return (consume) => readBytes(fill, capacity, bytes => {
    // Round to KiB so a few more valid IDs do not force another retry.
    capacity = Math.max(1024, Math.ceil(bytes.length / 1024) * 1024);
    return consume(bytes);
  });
}
