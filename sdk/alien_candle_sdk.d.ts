// web/sdk/alien_candle_sdk.d.ts -- TypeScript declarations for alien-candle zero-dep ESM SDK.

export type BackendPreference = 'auto' | 'webgpu' | 'wasm';
export type ChatTemplate = 'raw' | 'chatml' | 'llama3';

export interface AlienCandleCreateOptions {
  wasmUrl?: string | URL;
  wasmBytes?: Uint8Array | ArrayBuffer;
  fsmUrl?: string | URL;
  fsmBytes?: Uint8Array | ArrayBuffer;
  preloadFsm?: boolean;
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

export type ConstraintMode =
  | 'trie'
  | 'json_schema'
  | 'tag_dispatch'
  | 'tool_call'
  | 'sql'
  | 'vars'
  | 'search-replace'
  | 'unified-diff'
  | 'alien-core'
  | 'alien-h';

export interface ConstraintSpec {
  mode: ConstraintMode;
  [key: string]: unknown;
}

export interface ToolFunctionDef {
  name: string;
  description?: string;
  parameters?: Record<string, unknown>;
}

export interface ToolDefinition {
  type?: 'function';
  function?: ToolFunctionDef;
  name?: string;
  args?: Record<string, unknown>;
  required?: string[];
}

export type ToolChoice =
  | 'auto'
  | 'none'
  | 'required'
  | string
  | { type: 'function'; function: { name: string } };

export type ResponseFormat =
  | { type: 'text' }
  | { type: 'json_object' }
  | { type: 'json_schema'; json_schema: { name?: string; schema: Record<string, unknown>; strict?: boolean } };

export type ConstraintMask =
  | { kind: 0 }
  | { kind: 1; ids: Uint32Array }
  | { kind: 2; words: Uint32Array; validCount: number };

export interface ConstraintStats {
  active?: boolean;
  fsmLoaded?: boolean;
  mode?: ConstraintMode | string;
  active_layer?: string;
  steps_constrained?: number;
  steps_free?: number;
  ghost_blocked?: number;
  cache_hits?: number;
  cache_misses?: number;
  jumpForwardSkippedTokens?: number;
  jumpForwardChains?: number;
  [key: string]: unknown;
}

export interface RadixKvStats {
  hits: number;
  misses: number;
  savedPromptTokens: number;
  evictions: number;
  entries: number;
  bytesUsed: number;
  maxEntries: number;
  maxBytes: number;
  pinnedEntries: number;
  hitRate: number;
}

export interface RadixKvRouterLike {
  matchLongestPrefix(tokens: Uint32Array | Int32Array | number[]): { matchedLen: number; snapshotBytes: Uint8Array | null; nodeId: number | null };
  insertPrefix(tokens: Uint32Array | Int32Array | number[], snapshotBytes: Uint8Array | ArrayBuffer | ArrayBufferView, opts?: { pinned?: boolean }): { nodeId: number | null; inserted: boolean };
  getStats(): RadixKvStats;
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
  /** Stable identity of the loaded weights and quantization. Required for persistent prefix reuse. */
  modelDigest?: string;
  tokenizerDigest?: string;
  signal?: AbortSignal;
  jumpForward?: boolean;
  maxJumpForwardSteps?: number;
  tools?: ToolDefinition[];
  toolChoice?: ToolChoice;
  responseFormat?: ResponseFormat;
  constraint?: string | ConstraintSpec;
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

export type FimTemplate = 'fim' | 'qwen-fim' | 'codestral-fim' | 'starcoder-fim';

export interface FimOptions extends GenerateOptions {
  prefix: string;
  suffix?: string;
  template?: FimTemplate;
  stopOnBalancedSexp?: boolean;
}

export interface EditOptions extends GenerateOptions {
  source: string;
  instruction?: string;
  editFormat?: 'search-replace' | 'unified-diff' | 'full-file';
  predictedOutput?: string;
  draftK?: number;
}

export function formatChat(messages: ChatMessage[], template?: ChatTemplate): string;
export function formatFim(prefix: string, suffix?: string, template?: FimTemplate): string;
export function isBalancedSexp(prefix: string, middle: string): { balanced: boolean; depth: number; openCount: number; hasContent: boolean; inString: boolean };
export function encodeVocabBin(tokens: string[]): Uint8Array;
export function collectJumpForwardChain(
  maskFn: () => ConstraintMask | null | undefined,
  advanceFn?: (tokenId: number) => number | void,
  maxSteps?: number,
): number[];
export function buildConstraintSpecFromOpts(opts?: {
  tools?: ToolDefinition[];
  toolChoice?: ToolChoice;
  responseFormat?: ResponseFormat;
  constraint?: string | ConstraintSpec | null;
}): string | ConstraintSpec | null;

export class AlienCandle {
  readonly backend: 'webgpu' | 'wasm';

  static create(options?: AlienCandleCreateOptions): Promise<AlienCandle>;

  supportsKvSnapshot(): boolean;
  getInfo(): ModelInfo;
  initSynthetic(cfg?: SyntheticConfig): Promise<ModelInfo>;
  loadGGUF(source: Uint8Array | ArrayBuffer | URL | string, options?: LoadGgufOptions): Promise<ModelInfo>;
  loadTokenizer(source: Uint8Array | ArrayBuffer | URL | string): Promise<{ vocab: number; info: ModelInfo }>;
  ensureFsm(): Promise<unknown>;
  setVocab(tokens: string[] | Uint8Array): number;
  setConstraint(spec: string | ConstraintSpec): number;
  clearConstraint(): number;
  resetConstraint(): number;
  rollbackConstraint(steps?: number): Promise<number>;
  verifyDraftTree(tokens: number[], parents: number[]): Promise<boolean[]>;
  injectSymbols(opts: { symbols?: string[]; indexMeta?: Record<string, unknown>; liveMeta?: Record<string, unknown> }): Promise<{ staleWarning: boolean; warning: string; symbolCount: number }>;
  /** Wasm only. Caches prompts of at least 128 tokens except continuations and negative seeds. */
  enablePrefixCache(cfg?: Record<string, unknown>): Record<string, unknown>;
  getPrefixCacheStats(): Record<string, unknown> | null;
  attachRadixRouter(router: RadixKvRouterLike | null): RadixKvRouterLike | null;
  getRadixStats(): RadixKvStats | null;
  fim(opts: FimOptions): AsyncGenerator<TokenChunk, void, unknown>;
  edit(opts: EditOptions): AsyncGenerator<TokenChunk, void, unknown>;
  getConstraintStats(): ConstraintStats;
  getConstraintMask(): ConstraintMask;
  advanceConstraint(tokenId: number): number;
  resetKv(): void;
  encode(text: string): number[];
  decode(ids: number[]): string;
  formatChat(messages: ChatMessage[], template?: ChatTemplate): string;
  /** Choose one of the distinct model token IDs without a grammar. Returns null on cancellation. */
  selectTokenId(prompt: string | number[], candidates: readonly number[] | Uint32Array,
    opts?: Pick<GenerateOptions, 'temperature' | 'topK' | 'topP' | 'minP' | 'repeatPenalty' |
      'seed' | 'resetKv' | 'modelDigest' | 'tokenizerDigest' | 'signal'>): Promise<number | null>;
  /** Raw model-specific IDs. Only stopStrings requires internal text decoding. */
  generateTokenIds(prompt: string | number[], opts?: GenerateOptions): AsyncGenerator<number, void, unknown>;
  generate(prompt: string | number[], opts?: GenerateOptions): AsyncGenerator<TokenChunk, void, unknown>;
  chat(messages: ChatMessage[], opts?: ChatOptions): AsyncGenerator<TokenChunk, void, unknown>;
  saveKvSnapshot(): Uint8Array;
  loadKvSnapshot(bytes: Uint8Array | ArrayBuffer): void;
  dispose(): void;
}

export default AlienCandle;
