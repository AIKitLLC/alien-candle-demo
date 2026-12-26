// web/sdk/alien_candle_sdk.d.ts -- TypeScript declarations for alien-candle zero-dep ESM SDK.

export type BackendPreference = 'auto' | 'webgpu' | 'wasm';
export type ChatTemplate = 'raw' | 'chatml' | 'llama3';

export interface AlienCandleCreateOptions {
  wasmUrl?: string | URL;
  wasmBytes?: Uint8Array | ArrayBuffer;
  backend?: BackendPreference;
  cache?: boolean;
}

export interface SyntheticConfig {
  vocab?: number;
  hidden?: number;
  inter?: number;
  layers?: number;
  heads?: number;
  kvHeads?: number;
  quantMode?: number;
  seed?: number;
}

export interface LoadProgressEvent {
  phase: 'download' | 'cache' | 'done';
  loaded: number;
  total: number;
  pct: number;
}

export interface LoadGgufOptions {
  quantMode?: number | 'auto';
  onProgress?: (event: LoadProgressEvent) => void;
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | string;
  content: string;
}

export interface GenerateOptions {
  maxTokens?: number;
  temperature?: number;
  topK?: number;
  topP?: number;
  minP?: number;
  repeatPenalty?: number;
  seed?: number;
  stopTokenIds?: number[];
  stopStrings?: string[];
  resetKv?: boolean;
  signal?: AbortSignal;
}

export interface ChatOptions extends GenerateOptions {
  template?: ChatTemplate;
}

export interface TokenChunk {
  tokenId: number;
  text: string;
  tokPerSec: number;
}

export interface ModelInfo {
  loaded: boolean;
  backend: 'webgpu' | 'wasm';
  webgpuReady: boolean;
  hasKvSnapshot: boolean;
  tokenizerSource: 'hf-bpe' | 'gguf-sp' | 'gguf-vocab' | 'fallback';
  vocab?: number;
  hidden?: number;
  inter?: number;
  layers?: number;
  heads?: number;
  kvHeads?: number;
  maxSeq?: number;
  kv_seq_len?: number;
  quant_mode?: number;
  weight_bytes?: number;
  total_bytes?: number;
  has_tokenizer?: boolean;
  has_gguf_vocab?: boolean;
  [key: string]: unknown;
}

export function formatChat(messages: ChatMessage[], template?: ChatTemplate): string;

export class AlienCandle {
  readonly backend: 'webgpu' | 'wasm';

  static create(options?: AlienCandleCreateOptions): Promise<AlienCandle>;

  supportsKvSnapshot(): boolean;
  getInfo(): ModelInfo;
  initSynthetic(cfg?: SyntheticConfig): Promise<ModelInfo>;
  loadGGUF(source: Uint8Array | ArrayBuffer | URL | string, options?: LoadGgufOptions): Promise<ModelInfo>;
  loadTokenizer(source: Uint8Array | ArrayBuffer | URL | string): Promise<{ vocab: number; info: ModelInfo }>;
  resetKv(): void;
  encode(text: string): number[];
  decode(ids: number[]): string;
  formatChat(messages: ChatMessage[], template?: ChatTemplate): string;
  generate(prompt: string | number[], opts?: GenerateOptions): AsyncGenerator<TokenChunk, void, unknown>;
  chat(messages: ChatMessage[], opts?: ChatOptions): AsyncGenerator<TokenChunk, void, unknown>;
  saveKvSnapshot(): Uint8Array;
  loadKvSnapshot(bytes: Uint8Array | ArrayBuffer): void;
  dispose(): void;
}

export default AlienCandle;
