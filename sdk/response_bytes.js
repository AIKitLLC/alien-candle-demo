// Fetch may omit Content-Length or report the encoded size. Only use it
// as a hint. Keep the old chunk path until enough data has actually arrived.
function allocateTarget(total) {
  try {
    return new Uint8Array(total);
  } catch (err) {
    if (!(err instanceof RangeError)) throw err;
    return null;
  }
}

function copyChunks(out, chunks, release = false) {
  let pos = 0;
  for (const chunk of chunks) {
    out.set(chunk, pos);
    pos += chunk.byteLength;
    // Keep partial views intact in case another view shares the buffer.
    if (release && chunk.byteLength === chunk.buffer.byteLength) chunk.buffer.transfer(0);
  }
}

// A byte stream transfers ownership on enqueue. A generic stream can
// instead keep reusing the same backing store, even for full-sized views.
// Probe only after releasing the default reader, never during a pending read.
function ownsChunks(body) {
  if (typeof ReadableStreamBYOBReader !== 'function' ||
      body.getReader !== ReadableStream.prototype.getReader) return false;
  try {
    new ReadableStreamBYOBReader(body).releaseLock();
    return true;
  } catch {
    return false;
  }
}

function assemble(body, chunks, loaded) {
  // Reserve the memory/time trade-off for large downloads. Release the
  // original storage as pages in the fixed-size output are touched.
  const release = loaded >= 64 * 1024 * 1024 &&
    typeof ArrayBuffer.prototype.transfer === 'function' && ownsChunks(body);
  const result = new Uint8Array(loaded);
  copyChunks(result, chunks, release);
  return result;
}

export async function readResponseBytes(resp, total, onChunk) {
  const body = resp.body;
  if (typeof body?.getReader !== 'function') {
    return new Uint8Array(await resp.arrayBuffer());
  }
  const reader = body.getReader();
  const chunks = [];
  let out = null;
  let loaded = 0;
  let hinted = Number.isSafeInteger(total) && total > 0 &&
    !resp.headers?.get?.('content-encoding');
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const end = loaded + value.byteLength;
      // Bound speculative allocation to 1 MiB or 16x bytes received.
      if (hinted && end <= total && total <= Math.max(1 << 20, end * 16)) {
        hinted = false;
        out = allocateTarget(total);
        if (out) {
          copyChunks(out, chunks);
          chunks.length = 0;
        }
      }
      if (out && end > total) {
        chunks.push(out.subarray(0, loaded));
        out = null;
      }
      if (out) out.set(value, loaded);
      else chunks.push(value);
      loaded = end;
      onChunk?.(loaded);
    }
  } catch (err) {
    try { await reader.cancel(err); } catch { /* Preserve the original error. */ }
    throw err;
  } finally {
    reader.releaseLock?.();
  }
  if (out) return loaded === total ? out : out.slice(0, loaded);
  return assemble(body, chunks, loaded);
}
