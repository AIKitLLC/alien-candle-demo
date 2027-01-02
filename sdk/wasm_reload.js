// Linear memory cannot shrink. After a large GGUF, the next staging
// allocation and the runtime's old heap can exhaust the 2 GiB address
// space even when either model loads on its own. Reuse compiled code,
// but drop the previous instance before staging the replacement.
export function prepareGgufRuntime(module, current, bytes, hasTokenizer) {
  if (!module || bytes <= 0 || bytes > 1536 * 1024 * 1024 ||
      current.memory.buffer.byteLength < 256 * 1024 * 1024) return current;
  // The loader preserves a separately loaded tokenizer for vocab-less GGUF.
  if (hasTokenizer()) return current;
  return new WebAssembly.Instance(module, {}).exports;
}
