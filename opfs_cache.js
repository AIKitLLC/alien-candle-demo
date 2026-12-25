// web/opfs_cache.js -- Zero-dep Origin Private File System (OPFS) model cache.
// Safely degrades to a no-op cache in Node.js or browsers without OPFS support.

const DEFAULT_DIR = 'alien-candle-models';
const META_SUFFIX = '.meta.json';
const enc = new TextEncoder();

function toBytes(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new TypeError('OpfsModelCache.put expects Uint8Array or ArrayBuffer');
}

function hashKey(key) {
  // Deterministic 64-bit FNV-1a-style pair encoded as hex (no crypto dependency).
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  const bytes = enc.encode(String(key));
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i];
    h1 ^= b;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= b + i;
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  }
  const slug = String(key)
    .replace(/[^a-zA-Z0-9._-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 48) || 'model';
  return `${slug}--${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}.bin`;
}

export class OpfsModelCache {
  constructor(opts = {}) {
    this.dirName = opts.dirName || DEFAULT_DIR;
    this._dirPromise = null;
  }

  /**
   * Returns true if Origin Private File System APIs are available in this runtime.
   */
  isSupported() {
    return Boolean(
      globalThis.navigator?.storage &&
      typeof globalThis.navigator.storage.getDirectory === 'function',
    );
  }

  async _getDir() {
    if (!this.isSupported()) return null;
    if (!this._dirPromise) {
      this._dirPromise = (async () => {
        try {
          const root = await globalThis.navigator.storage.getDirectory();
          return await root.getDirectoryHandle(this.dirName, { create: true });
        } catch {
          return null;
        }
      })();
    }
    return this._dirPromise;
  }

  async has(key) {
    const dir = await this._getDir();
    if (!dir) return false;
    try {
      await dir.getFileHandle(hashKey(key), { create: false });
      return true;
    } catch {
      return false;
    }
  }

  async get(key) {
    const dir = await this._getDir();
    if (!dir) return null;
    try {
      const fh = await dir.getFileHandle(hashKey(key), { create: false });
      const file = await fh.getFile();
      return new Uint8Array(await file.arrayBuffer());
    } catch {
      return null;
    }
  }

  async put(key, data) {
    const dir = await this._getDir();
    if (!dir) return false;
    const bytes = toBytes(data);
    const fileName = hashKey(key);
    try {
      const fh = await dir.getFileHandle(fileName, { create: true });
      const writable = await fh.createWritable();
      await writable.write(bytes);
      await writable.close();

      try {
        const mh = await dir.getFileHandle(fileName + META_SUFFIX, { create: true });
        const mw = await mh.createWritable();
        await mw.write(JSON.stringify({ key: String(key), size: bytes.byteLength, updatedAt: Date.now() }));
        await mw.close();
      } catch {
        // Metadata sidecar is best-effort.
      }
      return true;
    } catch {
      return false;
    }
  }

  async delete(key) {
    const dir = await this._getDir();
    if (!dir) return false;
    const fileName = hashKey(key);
    try {
      await dir.removeEntry(fileName);
      try { await dir.removeEntry(fileName + META_SUFFIX); } catch { /* ignore */ }
      return true;
    } catch {
      return false;
    }
  }

  async list() {
    const dir = await this._getDir();
    if (!dir || typeof dir.entries !== 'function') return [];
    const items = [];
    try {
      for await (const [name, handle] of dir.entries()) {
        if (handle.kind !== 'file' || name.endsWith(META_SUFFIX)) continue;
        let key = name;
        let updatedAt = 0;
        let size = 0;
        try {
          const f = await handle.getFile();
          size = f.size;
          updatedAt = f.lastModified;
        } catch { /* ignore */ }
        try {
          const mh = await dir.getFileHandle(name + META_SUFFIX, { create: false });
          const mf = await mh.getFile();
          const parsed = JSON.parse(await mf.text());
          if (parsed?.key) key = parsed.key;
          if (parsed?.updatedAt) updatedAt = parsed.updatedAt;
        } catch { /* ignore */ }
        items.push({ key, fileName: name, size, updatedAt });
      }
    } catch {
      return [];
    }
    return items;
  }

  async clear() {
    const dir = await this._getDir();
    if (!dir || typeof dir.entries !== 'function') return 0;
    const names = [];
    try {
      for await (const [name] of dir.entries()) names.push(name);
      let removed = 0;
      for (const name of names) {
        try {
          await dir.removeEntry(name);
          removed++;
        } catch { /* ignore */ }
      }
      return removed;
    } catch {
      return 0;
    }
  }
}
