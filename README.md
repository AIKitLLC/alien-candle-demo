# alien-candle

[![Change Atlas](https://github-atlas.com/badge/AIKitLLC/alien-candle-demo.svg)](https://github-atlas.com/AIKitLLC/alien-candle-demo?utm_source=github) [Rankings](https://github-atlas.com/rankings.html?utm_source=github) · [Benchmarks](https://github-atlas.com/benchmarks.html?utm_source=github)

> **Live WebAssembly Demo (0 Host Imports, WASM `v128` SIMD, Opt-in 19-Shader WebGPU WGSL, 2K–128K KV, 100% Client-Side):** **[https://aikitllc.github.io/alien-candle-demo/](https://aikitllc.github.io/alien-candle-demo/)** — synced to **`alien-candle` `main@41cdf8f` (Waves 22–39)**. Core `alien_candle.wasm` (**`976,529 B` raw / `349,171 B` gz9**, `0` host imports, `1.49 ms` cold init, **`1,492.47 tok/s`** Q8_0 / **`1,070.72 tok/s`** F32 in V8!) + lazy `alien_candle_fsm.wasm` (**`668,739 B` raw / `238,039 B` gz9**, `0` imports, `30` exports), **Direct-Quant Zero-F32-Peak GGUF (`qmode=5`, 15 GGML formats)**, OPFS cache, `.acstate` KV snapshots, zero-dep JS/TS SDK (`sdk/` incl. `stop_matcher.js`, `fsm_mask.js`, `response_bytes.js`, `wasm_decode.js`, `wasm_reload.js`), stream-delta DOM rendering, **Vitals Scorecard**, and **Lean 4 `78/78` (`0 sorry`)**.

- **Release Status:** [`v0.4.1`](https://github.com/AIKitLLC/alien-candle-demo/releases/tag/v0.4.1) adds **`alien-candle-linux-x86_64-cuda.tar.gz`** (`docs/CUDA.md`, Colab T4 verifier); [`v0.4.0`](https://github.com/AIKitLLC/alien-candle-demo/releases/tag/v0.4.0) provides **macOS Apple Silicon CLI (`alien-candle-darwin-arm64.tar.gz`), Alien+Metal+Rul runtime (`alien-candle-mlx-darwin-arm64.tar.gz`, with `libac_rul.dylib` / `rul_available: true`), Node.js (`alien-candle-node.tar.gz`), and Browser (`alien-candle-browser.tar.gz`)**.
- **Apple Silicon** runs Qwen2.5 affine 4-bit prefill with a compiled Alien loop, Metal, FP32 accumulation and FP16 KV. Intermediate blocks skip the last layer’s work after the KV append (with [Alien `main-fe61d227`](https://github.com/alienlang/alien/commit/fe61d2271b1840395b27437e41136c27adeb1b94) and matching stdlib).
- **v0.2 Wave 5–6 Highlights:** Alien **`main-cfc2924b`** (`+489` commits), pure-Alien `lib/ac_ggml.aln` (`F32/F16/Q4_0/Q4_1/Q8_0/Q4_K/Q6_K`), `qwen2.*` QKV bias (CPU, Metal, CUDA), **CUDA `Q8_1 + __dp4a + uint4` Turbo** (**`Qwen2.5-7B-Instruct` `Q4_0` `51.38` / `Q4_0+FWHT` `54.53 tok/s` [`263.4 GB/s`, `1.48×–1.57×` vs `llama.cpp b13712`]**, **`Llama-3.2-3B` `Q4_0` `103.37` / `Q4_0+FWHT` `112.53 tok/s` [`1.37×–1.49×` vs `llama.cpp`]**), M1 Max **`2.04×` vs `llama.cpp` Q4_0 & `1.69×` vs `MLX` FP16**, `apply-chat-template`, OpenAI HTTP/SSE server, CI gate, and `make vitals`.
- **Code-First RFC (#1–#4) & Alien `main-e65856c8` Highlights:** Core `web/alien_candle.wasm` decoupled back to **`895,007 B` raw / `326,390 B` gzip (`-32.2%`, `0` imports, `38` exports)** with lazy **`web/alien_candle_fsm.wasm` (`633,456 B` raw / `230,856 B` gz, `0` imports, `30` exports)**; **P0 Code Mode** (`fim`/`qwen-fim`/`codestral-fim`/`starcoder-fim`, `isBalancedSexp`, multi-entry `.acstate` LRU `PrefixKvCache`, `ac_wasm_spec_decode_predicted`); **P1 AlienFSM** (`json-schema`, `search-replace`, `unified-diff`, `alien-core` DPDA, `UndoJournal`, CSR `verify_draft_tree`); **P2–P3** (`web/codegraph_bridge.js` `99.33%` packing savings + freshness fail-open, `scripts/ac_verify_loop.mjs` fail-closed `--caps none`, `scripts/ac_rlvr_trace.mjs` JSONL, `lib/ac_type_constrain.aln`, companion `rul-sqlite` PR #456); **Lean 4.36.0 `78/78` theorems (`0 sorry`)**; **Vitals:** Rubric A `9.63/10`, Rubric B `L4.97/5`, **Rubric C `10.00/10`**.
- **Phase 0–3 Highlights:** **WebGPU FP16 packed KV** (`pack2x16float`, `2×` VRAM savings, `maxSeq` `2K–32K` default `8K`, zero-reupload `setMaxSeq()`, batched prefill, **18 WGSL shaders** incl. `mask_logits_dense` & `argmax_sparse`), **Pure-Alien 3-Layer Constrained Decoding** (`lib/ac_trie_mask.aln` Aho-Corasick `arXiv:2608.12574v1`, `lib/ac_tag_dispatch.aln` XGrammar-2 TagDispatch `arXiv:2601.04426v4`, `lib/ac_gproj.aln` `Γ`-slots `arXiv:2607.18357v1` — `0/200` ghost tool/arg/SQL names), and SDK/OpenAI `tools` + `response_format` (`tool_calls` JSON/SSE).

Pure **Alien (`.aln`)** clone of Hugging Face **Candle** (`candle-core`, `candle-nn`, `candle-transformers`), designed from a `rulite-codegraph-mcp v0.5.0` architectural blueprint of `candle 0.11.1` and verified via **`alien-mcp`** (`--strict-types`), **Lean 4.36.0 / native verifier (`alien --verify`, `78/78` theorems, `0 sorry`)**, **`alien-pit v0.3.0`**, and **`rulite-mcp v0.5.0`** (full-repo Alien `.aln` codegraph: `0` SCC, `0` bi-coupling, `0` hotspots `cyc >= 10`).

## Runnable platform packages

`make release` builds downloadable archives for the browser, Node.js, Linux x86_64, Linux x86_64 NVIDIA CUDA, Linux aarch64, macOS Apple Silicon, and an optional **Alien + Metal runtime** for macOS Apple Silicon (`alien-candle-mlx-darwin-arm64.tar.gz`, macOS 15+). The native Alien executable uses Metal for Qwen2 and Llama inference and includes a local OpenAI-compatible HTTP/SSE server, a model registry and MCP over stdio. Builds with the native Rul library can apply logits policies before sampling. Published binaries live on the public demo releases page: [AIKitLLC/alien-candle-demo/releases](https://github.com/AIKitLLC/alien-candle-demo/releases).

## Linux x86_64 NVIDIA CUDA Runtime

Prebuilt Linux `x86_64` NVIDIA CUDA binaries (`alien-candle-linux-x86_64-cuda.tar.gz`, `v0.4.0-cuda`, compiled for `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`, and `compute_120` PTX with static `libcudart` and runtime `dlopen` `libcublas`) are packaged for public download and verification:

- **Documentation, host requirements & measured GPU results:** [`docs/CUDA.md`](docs/CUDA.md)
- **Release assets (`v0.4.1`):** [`alien-candle-linux-x86_64-cuda.tar.gz`](https://github.com/AIKitLLC/alien-candle-demo/releases/download/v0.4.1/alien-candle-linux-x86_64-cuda.tar.gz) · [`SHA256SUMS`](https://github.com/AIKitLLC/alien-candle-demo/releases/download/v0.4.1/SHA256SUMS) · [All Releases](https://github.com/AIKitLLC/alien-candle-demo/releases) (committed archive in [`releases/alien-candle-linux-x86_64-cuda.tar.gz`](releases/alien-candle-linux-x86_64-cuda.tar.gz))
- **One-click Tesla T4 verification notebook:** [`bench/repro/colab_cuda_release_verify.ipynb`](bench/repro/colab_cuda_release_verify.ipynb) ([Open in Google Colab](https://colab.research.google.com/github/AIKitLLC/alien-candle-demo/blob/main/bench/repro/colab_cuda_release_verify.ipynb))

```bash
curl -fsSLO https://github.com/AIKitLLC/alien-candle-demo/releases/download/v0.4.1/alien-candle-linux-x86_64-cuda.tar.gz
curl -fsSLO https://github.com/AIKitLLC/alien-candle-demo/releases/download/v0.4.1/SHA256SUMS
sha256sum -c SHA256SUMS
tar -xzf alien-candle-linux-x86_64-cuda.tar.gz && cd alien-candle-linux-x86_64-cuda
./alien-candle-cuda version --json && ./alien-candle-cuda doctor --json && ./alien-candle-cuda selftest --json
```

## Architecture (Strictly Acyclic Pure Core `--caps none` + Thin Effect Boundaries)

| Layer | Module | Role |
| :--- | :--- | :--- |
| Level 0 (`--caps none`) | `lib/ac_dtype.aln` | `DType` ADT (`F32`, `F64`, `F16`, `BF16`, `I64`, `U8`, `Q8_0`) |
| Level 0 (`--caps none`) | `lib/ac_shape.aln` | N-D `Shape` & strided `Layout` (negative axes, contiguity, matmul shape validation) |
| Level 0 (`--caps none`) | `lib/ac_formal_proofs.aln` | **56 formally verified contracts** (`requires`/`ensures`/`decreases`, Lean 4.36.0 `0 sorry`, 4,004 lines): Shape/Layout, Q8_0 block-32, MIT Quest interval upper-bound soundness, page indexing, INT4 nibbles, **Sliding-Window+Sink $O(1)$ Attention**, **$O(V)$ 256-Bin Radix Top-K**, and **T-MAC Q4/Ternary packing roundtrips** |
| Level 1 (`--caps none`) | `lib/ac_tensor.aln` | `Tensor` backed by Alien packed SIMD `f32-vec` + affine `!f32-vec` FBIP kernels, adaptive 4-way/8-way `par-let` `f32-vec-dot-rows` (`M=1` GEMV, bit-exact `0.0` diff), `f32-vec-dot-at` (`M>1` GEMM), IEEE-754 `f32_math` activations |
| Level 1 (`--caps none`) | `lib/ac_quant.aln` | `Q8_0` block-32 symmetric quantization (`u8-vec` 1 B/weight, branchless IEEE-754 rounding) & fused 16-wide `v.sdot` NEON SIMD `q8-matmul-nt` |
| Level 1 (`--caps none`) | `lib/ac_tmac.aln` | **T-MAC LUT** ultra-low-bit inference (`Q4LutTensor` 8× & `TernaryLutTensor` 1.58-bit 16×) via pure SIMD `u8-vec-adc-rows` with L1D K-tiling + **QuaRot/TurboQuant FWHT** Hadamard rotation |
| Level 1 (`--caps none`) | `lib/ac_safetensors.aln` | Pure Alien SafeTensors binary encoder & zero-copy `ext-bytes` decoder (`--strict-types`, zero `any`, zero-alloc `f32-bits->f64` BF16 fast path) |
| Level 1 (`--caps none`) | `lib/ac_tokenizer.aln` | **Compressed Byte-Radix Trie (`SpecialTrie`) + 256B ASCII Class LUTs (`ByteLuts`) + cached-rank $O(L)$-lookup BPE** (`max_cyc=5`, `1.75×` load, `1.43×` encode, `2.94×` decode vs Wave 2) |
| Level 2 (`--caps none`) | `lib/ac_nn.aln` | Stable `nn-softmax-rows`, `RmsNorm`, `LayerNorm`, `LinearLayer` (`LinDense`, `LinQ8`, **`LinQ4Lut`**, **`LinTernary`**), `Embedding`, NeoX `RoPE`, Zero-Copy Row-Paged `KvLayer`, **1-Pass Online Softmax** GQA SDPA, and **$O(1)$ StreamingLLM Sliding-Window+Sink `nn-gqa-window-sdpa`** |
| Level 2 (`--caps none`) | `lib/ac_quest_kv.aln` | **MIT Quest** query-aware page-level min/max sparse KV cache ($O(S/P + B \cdot P)$ with sink page 0) + **TurboQuant-style INT4 KV** compression (`7.11×–8.0×` smaller KV) with fused 1-pass Online Softmax (`max_cyc=5`) |
| Level 3 (`--caps none`) | `lib/ac_llama.aln` | Complete `LlamaForCausalLM` (F32 / Q8_0 / **T-MAC Q4_LUT 8×** / **Ternary-1.58b 16×** + **`llama-forward-window`** $O(1)$ decode, `max_cyc=5`) |
| Level 3 (`--caps none`) | `lib/ac_generation.aln` | `LogitsProcessor` with **$O(1)$ size-threshold hybrid Top-K dispatch** (`k<=1` ArgMax ↔ small zero-list partial-select ↔ $O(V)$ 256-bin Histogram/Radix) + autoregressive generation |
| Level 3 (`--caps none`) | `lib/ac_spec_decode.aln` | **Lossless Suffix N-gram** speculative decoding, **LayerSkip** self-speculative (Mode A exact) & confidence early-exit (Mode B), `par-let` batched verification, zero-copy `kv-truncate`, and **Immutable $O(1)$ Zero-Copy `RadixKvCache`** (supports Dense/Q8/Q4_LUT/Ternary) |
| Level 3 (`--caps none`) | `lib/ac_adaptive.aln` | **Size-Aware Hybrid Algorithm Router** (`AdaptiveConfig`, `max_cyc=4`): `<3 ns/check` $O(1)$ dispatch across Top-K, GQA SDPA (Exact ↔ Quest ↔ Window+Sink), Radix Prefix KV (bypass ↔ cache), and GEMV (1c ↔ `par-let` 4w ↔ 8w/GPU) |
| Boundary (`!fs-ro`) | `lib/ac_hf_loader.aln` | Thin Hugging Face directory loader (`--strict-types`, `mmap-file` BF16 fast path, plus `hf-load-llama-{q8,q4-lut,q4-lut-fwht,ternary}` convenience loaders) |
| Boundary (`!ffi`) | `lib/ac_metal.aln`, `lib/ac_metal_llama.aln`, `ext/metal/` | Apple Silicon Metal GPU Engine (`-O3 -Wall -Wextra -Werror -fobjc-arc`): **Zero-Host-Sync `decode_n`** (single `MTLCommandBuffer`), vectorized split-half `uchar4` Q4_0 GEMV, **`Q4_0_ALL`** (`72.3 MB`), barrier-free fused RmsNorm, `Private` VRAM, **GPU Prefix KV Blit** (`27–48 µs`), and **Approximate Fast-Path** (`active_layers` + $O(1)$ Window+Sink FlashDecoding) |
| Boundary (`!ffi`) | `lib/ac_cuda.aln`, `lib/ac_cuda_llama.aln`, `ext/cuda/` | **NVIDIA CUDA GPU Engine (`sm_75+`, Turing T4 / Ampere / Ada / Hopper)**: `cublasGemmEx` FP16 Tensor Core prefill, **CUDA Graph zero-host-sync `decode_n`**, Split-K FlashDecoding, `Q8_0`, INT8 KV, opt-in **1-bit FWHT-64 `lm_head` Sieve**, non-mutating sampler, SAM spec decode, and GPU Prefix KV Cache |
| Boundary (`wasm32`) | `src/ac_wasm_api.aln`, `web/` | **Zero-Import WebAssembly (`wasm32-unknown-unknown`, `v128` SIMD)**: `808.1 KB` raw / `289.8 KB` gzipped, `1.90 ms` cold init, 13 C-ABI exports powering the static GitHub Pages demo (SyntheticLlama, local `.gguf` + HF `tokenizer.json`, streaming decode, SpecDecode, live browser benchmarks) |
| Level 4 (`!io`) | `src/main.aln`, `tests/*.aln`, `tests/wasm_abi_test.mjs`, `bench/*.aln`, `bench/wasm_bench.mjs` | CLI demo, verification matrix (`make test-all`), and CPU / T-MAC / Radix-Ablation / Metal / CUDA / WASM benchmarks |

With a positive margin, Mode B checks the first two drafts and all low-confidence drafts against the full model.
A mismatch switches the rest of that request to full decoding. Subsequent early exits remain
approximate after two matches. Use Mode A for exact greedy parity.

## Verified Results — Wave 3 (Apple Silicon M1 Max, Pure Native AArch64 `-O2`)

### 1. Full-Repo Codegraph & Complexity Audit (`rulite-mcp v0.5.0`)

| Metric | `candle-core 0.11.1` (Rust) | `alien-candle` (Full Repo, Wave 3) |
| :--- | ---: | ---: |
| Nodes / Edges (`lang: "auto"` / `lang: "alien"`) | `2,511` / `5,949` | **`1,345` / `4,710`** (`1,342` / `4,708` Alien; `34` `.aln`, `1,240` fns) |
| Module Bidirectional Couplings | `13` | **`0`** |
| Module SCC Cycles | `1` | **`0`** |
| Function SCC Cycles / Self-Loops | `1` / `29` | **`0`** / **`0`** |
| Full-Repo Hotspots (`min_cyclomatic: 10`) | — | **`0`** across the **entire repository** |
| Strict Types (`lib/*.aln`) / Formatting (`*.aln`) | — | **`17/17` `--strict-types`** (`15` `alien-mcp` + `2` FFI) / **`34/34` `alien-fmt`** |

### 2. Full-GPU Zero-Host-Sync Metal Turbo (`HuggingFaceTB/SmolLM2-135M-Instruct`, M1 Max 32-Core GPU)

Model: 135M params, 30 layers, `hidden=576`, `inter=1536`, `heads=9`, `kv_heads=3`, `vocab=49,152` ByteLevel BPE, `tie_word_embeddings=true`, 269 MB BF16 `model.safetensors`. Zero leaks (`active_contexts=0`, `active_handles=0`), `0` diffs between `decode_n` and step-by-step `decode_step`.

| Mode | Slab | Single-Step Wall | Zero-Sync `decode_n` Wall | GPU-Kern | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **FP16 (30L)** | `256.6 MB` | `307.1–381.4 tok/s` | **`495.6–551.9 tok/s`** | **`513.5–564.3 tok/s`** | `148.5 GB/s` eff BW; exact CPU `"Paris..."` |
| **Q4_0 (30L, Q8 lm_head)** | `85.8 MB` | `321.8–501.1 tok/s` | **`658.1–718.3 tok/s`** | **`677.4–741.6 tok/s`** | `0` diffs; `"Paris..."` |
| **Q4_0_ALL (30L, Q4 lm_head)** | **`72.3 MB`** | `305.0–544.0 tok/s` | **`616.6–772.8 tok/s`** | **`635.2–798.6 tok/s`** | `0` diffs; 4-bit tied `embed/lm_head` |
| **Fast `24/30L + W=64` (`Q4_0_ALL`)** | `72.3 MB` | — | **`876.2–1,003.4 tok/s`** | **`916.5–1,037.3 tok/s`** | Approximate early-exit + $O(1)$ Window+Sink |
| **Fast `22/30L + W=64` (`Q4_0_ALL`)** | `72.3 MB` | — | **`889.4–1,091.6 tok/s`** | **`984.2–1,128.2 tok/s`** | Approximate early-exit + $O(1)$ Window+Sink |

- **GPU Prefix KV Cache (`112` shared prefix + `16` suffix = `128` tok, `Parity=EXACT`)**:
  - **FP16**: GPU blit `26.9–47.8 µs`, **`2.51×–2.69×`** end-to-end speedup (`27.28 ms → 10.43 ms`).
  - **Q4_0_ALL**: GPU blit `29.5–37.7 µs`, **`4.35×–5.21×`** end-to-end speedup (`37.53 ms → 8.62 ms`).

### 3. Byte-Radix Trie Tokenizer & Empirical Radix Ablation (`lib/ac_tokenizer.aln`, `bench/radix_ablation_bench.aln`)

Real `SmolLM2-135M-Instruct` (`tokenizer.json`, 49,152 vocab, 48,900 merges; 100% bit-exact parity, `max_cyc=5`):
- `tokenizer-from-json`: `75.47 ms →` **`43.11 ms`** (**`1.75×`** faster)
- `tokenizer-encode` (10.7 KB → 3,380 tok): `465.52 µs →` **`324.86 µs`** (`32.94 MB/s`, **`1.43×`** faster)
- `tokenizer-decode` (3,380 tok): `40.47 µs →` **`13.76 µs`** (`245.6 Mtok/s`, **`2.94×`** faster)

| Case | Workload | Non-Radix | Radix | Non-Radix / Radix | Verdict |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **A1a** | `V=49,152` Top-200 (256-bin Hist vs partial-select) | `252.6–270.5 µs` | `125.8–149.9 µs` | **`1.80×–2.01×`** | **RADIX WINS** |
| **A1b** | `V=49,152` Top-1000 (256-bin Hist vs partial-select) | `3,118.6–3,134.6 µs` | `180.3–191.6 µs` | **`16.36×–17.30×`** | **RADIX WINS** |
| **A2** | `\|S\|=128` Specials (`8.7 KB` chat+code, `210` exact hits) | `272.2–365.3 µs` | `16.8–37.5 µs` | **`9.73×–20.84×`** | **RADIX WINS** |
| **A3** | Radix Prefix KV (`S=128`, `85.9%` shared, `max_diff=0.0`) | `4,200.0–4,740.1 µs` | `928.3–1,010.1 µs` | **`4.52×–4.69×`** | **RADIX WINS** |
| **B1a** | Small Array Top-8 (`N=32`, Quest 32 pages) | `121–169 ns` | `166–187 ns` | **`0.73×–0.90×`** | **RADIX LOSES** |
| **B1b** | Small Array Top-8 (`N=64`, Quest 64 pages) | `177–183 ns` | `217–278 ns` | **`0.64×–0.84×`** | **RADIX LOSES** |
| **B1c** | Crossover (`V=49,152` Top-50 Gaussian) | `38.9–41.2 µs` | `116.7–165.8 µs` | **`0.25×–0.33×`** | **RADIX LOSES** |
| **B2** | Radix Prefix KV (`S=8`, `0.0%` shared, `max_diff=0.0`) | `28.4–28.6 µs` | `29.7–30.5 µs` | **`0.94×–0.96×`** | **RADIX LOSES** |

*(Numbers reflect reproduced ranges across independent M1 Max runs in #55 and #59; B2 sits near breakeven `0.94×–1.10×` under varying system load.)*

### 4. Size-Aware Hybrid Algorithm Router (`lib/ac_adaptive.aln`, `tests/adaptive_router_test.aln` — 12/12 PASS)

- **$O(1)$ Dispatch Check Overhead** (`1,000,000 × 4` calls across Top-K, SDPA, Radix KV, GEMV): **`2.48–2.83 ns/check` total (`2.20–2.56 ns/check` net)** — `< 5.0 ns` target.
- **Hybrid Top-K Crossover (`V=49,152`, Gaussian logits)**:
  - `N=16 k=1 [argmax-1pass]`: `26–54 ns` vs `116–150 ns` hist (**`4.46×–5.76×`**)
  - `N=64 k=8 [partial-select]`: `332–395 ns` vs `630–680 ns` hist (**`1.72×–1.89×`**)
  - `N=49,152 k=16 [partial-select]`: `25.5 µs` vs `226.4–236.8 µs` hist (**`8.60×–9.29×`**)
  - `N=49,152 k=64 [partial-select]`: `59.0–61.0 µs` vs `225.4–231.4 µs` hist (**`3.28×–3.81×`**)
  - `N=49,152 k=200 [radix-hist-256]`: `220.0–257.7 µs` vs `231.5–251.3 µs` ps (clean run `156.3 vs 230.4 µs`, **`1.47×`**)
  - `N=49,152 k=1000 [radix-hist-256]`: `243.4–263.4 µs` vs `3,117.8–3,197.0 µs` ps (**`11.84×–13.13×`**)
- **Hybrid GQA SDPA (`8H/2KV/hd=64`, `diff=0.0`)**: `S=32` `exact` (`18.8–20.5 µs`), `S=128` `exact` (`67.6–82.3 µs`), `S=512` `quest-page-sparse` (`96.3–99.4 µs`, **`2.71×–2.85×`** vs exact), `S=2048` `window-sink-o1` (`33.8–33.9 µs`, **`30.38×–35.91×`** vs exact).
- **Hybrid Radix Prefix KV (`SyntheticLlama`, `diff=0.0`)**: `len=4/8` `bypass-direct` (`matched=0`, cache untouched), `len=32` `radix-prefix-kv` (`matched=24/32`, **`3.24×–4.35×`**).

### 5. Unified CPU Quantization & $O(1)$ Attention (`tests/unified_approx_test.aln` — 10/10 PASS, `tests/quest_kv_test.aln` — 13/13 PASS)

- **Real `SmolLM2-135M-Instruct` CPU (`load 686.7 ms`, `"The capital of France is"`)**:
  - `F32` (`513.0 MB`, `1.0×`): **`73.4–81.4 tok/s`**, `cos=1.000`, `" Paris..."`
  - `Q8_0` (`128.25 MB` payload / `144.28 MB` total, **`4.0×`**): **`26.2–73.9 tok/s`**, `cos=0.99946`, `" Paris..."`
  - `Q4_LUT` (`64.13 / 64.91 MB`, **`8.0×`**): **`18.4–31.5 tok/s`**, `cos=0.2648`, `" paris..."` (`+Win(4+32)` exact match)
  - `Q4_LUT+FWHT64` (`64.13 / 64.91 MB`, **`8.0×`**): **`8.9–29.3 tok/s`**, `cos=0.184`
  - `Ternary-1.58b` (`32.06 / 32.84 MB`, **`16.0×`**): **`22.8–55.1 tok/s`**, finite logits (zero-shot PTQ ternary degrades semantic coherence on non-QAT weights as expected)
- **$O(1)$ Sliding-Window + Sink SDPA (`sink=4, win=32`, SmolLM2 `9H/3KV/hd=64`)**: `limit <= sink+win` diff=`0.0`; `L=2048`: `1,350.5–1,658.8 µs →` **`20.86–21.14 µs`** (**`64.74×–78.46×`**, flat $O(1)$ `L=2048/L=64` ratio `0.61×–1.015×`).
- **MIT Quest Sparse + TurboQuant INT4 KV (`S=1024, H=8, KV=2, hd=64`, `max_cyc=5`)**: Online Softmax **`3.37×`** (`516.1 µs`), Quest Top-8 F32 **`6.07×`** (`109.2 µs`, `cos=0.99855`, `0` UB violations), Quest Top-8 INT4 **`6.56×`** (`173.7 µs`, `cos=0.99235`, `7.11×–8.0×` KV compression).

### 6. Formal Verification & Full Test Suite (`make test-all` — 132/132 PASSED)

- **Lean 4.36.0 (`alien --verify lib/ac_formal_proofs.aln`)**: `pure --caps none OK`, Lean 4 kernel exit `0`, **`56` contracts, `56` theorems, `0` `sorry`** (`4,004` lines, SHA-256 `29a2674d...`).
- **Core (`make test`)**: **15/15 PASSED**
- **Q8_0 Perf (`make test-quant`)**: **8/8 PASSED**
- **HF Loader & Byte-Radix Tokenizer (`make test-hf`)**: **10/10 PASSED**
- **T-MAC LUT & FWHT (`make test-tmac`)**: **12/12 PASSED**
- **Online Softmax, Quest Sparse & INT4 KV (`make test-quest`)**: **13/13 PASSED**
- **Top-K, Speculative Decode & Radix KV (`make test-spec`)**: **13/13 PASSED**
- **Wave 3 Formal Contracts (`make test-formal-w3`)**: **9/9 PASSED**
- **Unified CPU T-MAC & Window+Sink (`make test-unified`)**: **10/10 PASSED**
- **Size-Aware Adaptive Router (`make test-adaptive`)**: **12/12 PASSED**
- **Metal GPU Parity (`make test-metal`)**: **14/14 PASSED** (`live=0`)
- **Full-GPU Metal Llama (`make test-metal-llama`)**: **16/16 PASSED** (`active_contexts=0`, `active_handles=0`)

## Verified Results — Wave 4 (Google Colab Tesla T4 `sm_75` + Xeon x86-64 AVX2)

Tested on **Google Colab** (`Tesla T4 15.3 GB sm_75`, CUDA `13.0 V13.0.88`, driver `580.82.07`, Intel Xeon 2 vCPU @ `2.00 GHz` with AVX2/FMA/AVX-512, PyTorch `2.14.1+cu130`, Transformers `5.24.1`, Alien `v0.1.1`) on real `HuggingFaceTB/SmolLM2-135M-Instruct` (`"The capital of France is"`, 127 greedy decode tokens, CUDA suite **`16/16 PASSED`**, `0` leaks).

### 1. Tesla T4 CUDA vs PyTorch CUDA T4 vs Apple M1 Max Metal

| Engine / Mode | Weight Slab | Cold Load / Warmup | Decode (`127 tok` wall) | GPU-Kern | Eff BW | vs PyTorch Eager | vs `torch.compile` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch CPU FP32** (Xeon 2 vCPU) | `~513 MB` | — | `13.8 tok/s` (`72.25 ms/tok`) | — | — | `0.41×` | `0.06×` |
| **PyTorch CUDA T4 FP16 Eager** (`model.generate`) | `~257 MB` | — | `32.7 tok/s` (`30.61 ms/tok`) | — | — | `0.97×` | `0.15×` |
| **PyTorch CUDA T4 FP16 Eager** (KV-loop) | `~257 MB` | — | `33.7 tok/s` (`29.67 ms/tok`) | — | — | `1.00×` | `0.15×` |
| **PyTorch CUDA T4 FP16 `StaticCache + torch.compile`** | `~257 MB` | **`48,900 ms`** | `218.7 tok/s` (`4.57 ms/tok`) | — | — | `6.49×` | `1.00×` |
| **alien-candle CUDA T4 FP16** (CUDA Graph) | `256.6 MB` | **`533.5 ms`** | **`516.2 tok/s`** (`1.94 ms/tok`) | **`516.3 tok/s`** | `138.9 GB/s` | **`15.32×`** | **`2.36×`** |
| **alien-candle CUDA T4 FP16 + FWHT-64 (`K=1024`)** | `261.0 MB` | `~535 ms` | `558.2 tok/s` (`1.79 ms/tok`) | `558.3 tok/s` | `150.2 GB/s` | `16.56×` | `2.55×` |
| **alien-candle CUDA T4 Q4_0** (layers Q4 + head Q8) | `85.8 MB` | `2,384.6 ms` | **`746.1 tok/s`** (`1.34 ms/tok`) | **`746.3 tok/s`** | `67.1 GB/s` | **`22.14×`** | **`3.41×`** |
| **alien-candle CUDA T4 Q4_0 + FWHT-64 (`K=1024`)** | `90.2 MB` | `~2,386 ms` | `777.8 tok/s` (`1.29 ms/tok`) | `778.0 tok/s` | `70.0 GB/s` | `23.08×` | `3.56×` |
| **alien-candle CUDA T4 Q4_0_ALL** | `72.3 MB` | `3,204.1 ms` | **`781.2 tok/s`** (`1.28 ms/tok`) | **`781.4 tok/s`** | `59.2 GB/s` | **`23.18×`** | **`3.57×`** |
| **alien-candle CUDA T4 Fast `24/30L + W=64`** | `72.3 MB` | — | **`1,027.9 tok/s`** (`0.97 ms/tok`) | **`1,028.2 tok/s`** | `62.3 GB/s` | **`30.50×`** | **`4.70×`** |
| **alien-candle CUDA T4 Fast `22/30L + W=64`** | `72.3 MB` | — | **`1,112.8 tok/s`** (`0.90 ms/tok`) | **`1,113.1 tok/s`** | `61.8 GB/s` | **`33.02×`** | **`5.09×`** |
| *(ref)* **alien-candle Metal M1 Max FP16** | `256.6 MB` | `~42 ms` | `495.6–551.9 tok/s` | `513.5–564.3 tok/s` | `148.5 GB/s` | — | — |

- **CUDA Prefill (`64 tok`)**: FP16 **`12.9 ms` (`4,963.6 tok/s`)**, Q4_0 **`19.9 ms` (`3,218.8 tok/s`)**, Q4_0_ALL **`15.7 ms` (`4,080.2 tok/s`)**.
- **GPU Prefix KV Cache (`112+16=128 tok`, `cudaMemcpy2DAsync` D2D, `Parity=EXACT`)**:
  - **FP16**: `34.77 ms →` **`6.08 ms`** (**`5.72×` speedup**), D2D `36.0 µs` wall (`28.1 µs` GPU).
  - **Q4_0_ALL**: `41.94 ms →` **`6.18 ms`** (**`6.78×` speedup**), D2D `36.7 µs` wall (`28.2 µs` GPU).

### 2. Gate G1 Teacher-Forcing Quality Audit & Learnings from `dynamic-engram-engine`

Inspired by [`marcin-titkin/dynamic-engram-engine`](https://github.com/marcin-titkin/dynamic-engram-engine)'s `POSTMORTEM.md`, every quantized/approximate CUDA path was audited over **128 teacher-forced tokens** (windowed `w1=0..63`, `w2=64..127`, full-vocab normalized `KL` vs FP16 exact reference):

| Variant | Top-1 Agreement | `w1` / `w2` | Top-20 Overlap | Restricted Top-20 KL | `med \|Δlogit\|` | Decision |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **FP16 exact (ref)** | **`100.00%`** (`128/128`) | `100.0% / 100.0%` | `100.0%` | **`0.0000`** | `0.000` | **Default exact** |
| **FP16 + FWHT-64 (`K=1024`)** | `80.47%` (`103/128`) | `87.5% / 73.4%` | `55.2%` | `4.7774` | `0.000` | **Opt-in only** (`H=576` too narrow for 1-bit sieve) |
| **FP16 + FWHT-64 (`K=2048`)** | `85.94%` (`110/128`) | `89.1% / 82.8%` | `69.5%` | `2.9138` | `0.000` | Opt-in only |
| **FP16 + FWHT-64 (`K=4096`)** | `92.97%` (`119/128`) | `95.3% / 90.6%` | `82.7%` | `1.6438` | `0.000` | Opt-in only |
| **Q4_0** (layers Q4 + head Q8) | `76.56%` (`98/128`) | `82.8% / 70.3%` | `73.3%` | `0.2183` | `1.196` | Coherent `"Paris..."`, **`1.45×` speed** |
| **Q4_0_ALL** (ALL Q4) | `57.03%` (`73/128`) | `56.2% / 57.8%` | `64.6%` | `0.3257` | `1.799` | Drifts on tied `lm_head` (`+4.7%` vs Q4_0 not worth it) |
| **Fast `24/30L + W=64`** (`Q4_ALL`) | `33.59%` (`43/128`) | `32.8% / 34.4%` | `29.7%` | `6.4468` | `8.526` | Research/approx mode only |
| **Fast `22/30L + W=64`** (`Q4_ALL`) | `23.44%` (`30/128`) | `25.0% / 21.9%` | `25.5%` | `8.5047` | `9.236` | Research/approx mode only |

- **Adopted**: (1) **Gate G1 teacher-forcing evaluation** over 128+ windowed tokens (exposes drift immediately), (2) **Opt-in 1-bit FWHT-64 `lm_head` sieve** (`k_cand=0` exact default — keeps `ac_cuda_llama` clean & honest on small `H=576` while ready for wider `H=2048+` models), (3) **Per-32 block quantization** (`Q4_0`/`Q8_0`), already matching lesson `H6`.
- **Avoided (per `POSTMORTEM.md`)**: 2–3 bit secondary lossy caches (`A2-8L`), online linear basis memoization (`0.0%` hit rate), and per-256 `Q8_K` activation quantization.

### 3. Pure-Alien CPU x86-64 AVX2 Summary (Colab Intel Xeon 2 vCPU @ 2.00 GHz)

- **101/102 CPU checks PASSED** (only miss: `5.70 ns/check` micro-loop vs M1 Max `< 5.0 ns` threshold).
- `SyntheticLlama F32`: **`3,638.5 tok/s`** | `Q8_0`: **`1,136.7 tok/s`** (`2.49×–2.62×` Q8_0 optimization speedup).
- `T-MAC Ternary-1.58b` (`SmolLM2 lm_head`): **`5.71 ms`** (**`1.69×`** vs F32, `16×` compression).
- `O(1) Window-SDPA` (`L=2048`): **`95.1×`** speedup (`5,160.3 µs → 54.3 µs`).
- `O(V) 256-bin Histogram Top-K`: **`10.58×`** (`k=64`) / **`16.95×`** (`k=128`).
- **Radix Ablation**: WINS `1.16×` (`k=200`), **`9.62×`** (`k=1000`), **`14.85×`** (`128 specials`), **`4.58×`** (`85.9% shared KV`); LOSES `0.42×` (`N=32/64, k=8`), `0.34×` (`V=49k, k=50`), `0.95×` (`0% shared KV`).

> Full cross-platform benchmarks (Apple M1 Max Metal, Google Colab Tesla T4 `sm_75` across **135M → 360M → 1.7B → 3.2B**, Gate G1 128-token quality audits, and Xeon AVX2 CPU) are embedded in [`benchmarks.json`](benchmarks.json) and rendered in Tab 4 of the live demo (`docs/BENCHMARK_REPORT.md` lives in the private upstream `alien-candle` repo).

### 4-Model Tesla T4 Scaling Summary (`127` greedy steps vs PyTorch `StaticCache + torch.compile`)

| Model (`H`, `V`) | PyTorch Eager | PyTorch `compile` | **FP16 (CUDA Graph)** | **FP16 + FWHT-64** | **Q4_0** | **Q4_0 + FWHT-1024** | FWHT G1 Top-1 (`K=1024`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SmolLM2-135M** (`576`, `49k`) | `33.7` | `218.7` | **`516.2 tok/s`** (`2.36×`) | `558.2` (`150 GB/s`) | **`746.1 tok/s`** (`3.41×`) | `777.8` | `80.47%` (opt-in) |
| **SmolLM2-360M** (`960`, `49k`) | `31.7` | `152.0` | **`248.4 tok/s`** (`1.63×`) | `267.2` (`193 GB/s`) | **`432.3 tok/s`** (`2.84×`) | `468.8` (`3.08×`) | **`96.88%`** (`K=4096`: `100%`) |
| **SmolLM2-1.7B** (`2048`, `49k`) | `41.9` | `58.7` | **`70.4 tok/s`** (`1.20×`, `241 GB/s`) | `73.0` (**`250 GB/s`**) | **`115.6 tok/s`** (`1.97×`) | `119.9` (`2.04×`) | **`95.31%`** (`K=2048`: **`99.22%`**) |
| **Llama-3.2-3B** (`3072`, `128k`) | `29.1` | `30.9` | **`37.4 tok/s`** (`1.21×`, `240 GB/s`) | **`40.7`** (**`262 GB/s`**) | **`59.3 tok/s`** (`1.92×`) | **`68.9`** (**`2.23×`**) | **`100.00%`** (**`KL=0.0000`**) |

## Wave 4: O1–O6 Parallel Optimization Results

Full-stack optimization verified across Apple M1 Max, Google Colab Tesla T4 (`sm_75`), `rulite-mcp v0.5.0` (`2,247` nodes, `8,493` edges: `0` SCC, `0` bi-coupling, `0` `self_loop`, `0` hotspots `cyc >= 10`, `max_cyc = 9`, `0` nested loops), and `279/279` HF `tokenizers` diff checks:

- **Metal Split-K FlashDecoding (`SmolLM2-135M`, `FP16`)**: `kv=1024` `184.8 → 409.8 tok/s` (`2.22×` steady / `465.4 tok/s` `2.52×` `decode_n(64)`), `kv=2048` `104.7 → 387.4 tok/s` (**`3.70×`**); vs `MLX-FP32`: `KL=2.6e-7`, `ΔPPL=+0.0169%`, `192/192` greedy exact, `NIAH 5/5`.
- **Metal Full-GPU `Q8_0` (`qm=3`, `136.4 MB`)**: `502.3 / 538.8 / 456.1 / 403.2 tok/s` (`kv=64/256/1024/2048`); vs `MLX-FP32`: `KL=0.001744`, `ΔPPL=-0.8078%`, `97.27%` top-1 (`100%` in top-5), `NIAH 5/5`.
- **Metal Opt-in `INT8 KV` (`FP16` weights)**: vs `MLX-FP32` (`pos>=127`): `KL=0.000624`, `ΔPPL=+0.0926%`, `100.00%` top-1, `NIAH 5/5` at `256/512/1024`.
- **Metal `--sam-only` SpecDecode (`k=4, n=64`)**: `FP16-rep` **`2.21×`** (`134.6 → 60.9 ms`, `0/64` mismatches), `Q8-rep` **`1.91×`** (`117.0 → 61.4 ms`, `0/64` mismatches).
- **Metal Non-Mutating `O(V)` Sampler**: `top_p==1.0` `qsort`-skip cuts `V=49,152` latency `8,989 → 868.8..1,651.8 µs/call` (`5.4×–10.3×` faster).
- **CUDA Tesla T4 (`sm_75`, CUDA 13.0, C-ABI `11/11 PASS`, 0 warnings/errors)**: `cuBLAS` FP16 Tensor Core prefill (`SmolLM2-135M` `FP16 M=64/256/512: 3.8/10.9/30.9 ms`), `Q8_0` (`620.8 tok/s`, `cos=0.999601`), `INT8 KV` (`cos=0.999999`), `lm_sieve(1024)` (`583.7 tok/s`), SAM (`1.44×–1.97×` exact).
- **Pure-Alien GGUF v2/v3 Loader (`lib/ac_gguf.aln`)**: `--caps none`, `F32/F16/Q4_0/Q8_0/Q4_K/Q6_K`, `27/27` hostile fuzz rejected, linear `O(W)` scaling (`16K → 1M`), `2.38e-7` fused matmul parity.
- **CPU Persistent-Trie `(pvec T)` KV Cache & O5 Samplers**: `kv-layer-append` `S=4096` `8,172 → 539 µs` (**`15.16×`**), `quest-kv-append` `S=4096` `9,365 → 935 µs` (**`10.02×`**), strictly `O(S)` up to `S=16,384`; added `SampTopP`, `SampMinP`, `SampFull`, and deduplicated non-mutating `apply-repeat-penalty`.

- **Pure-Alien WebAssembly (`wasm32-unknown-unknown`, `v128` SIMD, 0 imports)**: `808.1 KB` raw / **`289.8 KB` gzip** at Wave 4; **`1,336,336 B` (`1.27 MiB`) raw / `475,206 B` (`464.1 KiB`) gzip** with the full 3-layer constrained decoding engine (up from `887,769 B` / `318,151 B`), **`42` exports**, **`1.82 ms`** cold init, `SyntheticLlama` `Q8_0` **`1,177.82 tok/s`**, `O(1)` Window-SDPA **`16.86×`** at `L=2048`, `SmolLM2-135M` HF `tokenizer.json` load **`94.96 ms`** / encode **`11.66 MB/s`** / decode **`28.47 Mtok/s`**, Suites `9/10/11` `2.27 / 2.30 / 3.95 ms` (`ghost_tool=0, ghost_sql=0`, `1.079×` 16-tok overhead), `make test-wasm`: **`19/19 PASS`**.

> Structured benchmark data (Sections 1–15, plus Wave 12, Wave 22 Metal 4, and RTX 5080 Blackwell) is stored in [`benchmarks.json`](benchmarks.json).

## Wave 7: Large Models (8B / 14.7B) & P0 128K/256K Long-Context (Google Colab Tesla T4 `sm_75`)

| Model | **`alien-candle` CUDA** (`Q4_0` / `+FWHT-1024`) | `llama.cpp b13731` (`Q4_0` / `Q4_K_M`) | `PyTorch bnb NF4` | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`Meta-Llama-3.1-8B`** (`H=4096`) | **`49.80`** / **`52.23 tok/s`** (**`263.4 GB/s`**) | `32.32` / `25.81 tok/s` | `13.55 tok/s` | **`1.62×` vs `Q4_0`**, **`2.02×` vs `Q4_K_M`**, **`3.85×` vs NF4** (`FWHT diff=0.0`) |
| **`Qwen2.5-14B`** (`H=5120`, 8 shards) | **`26.44`** / **`27.97 tok/s`** (`Q4_0_ALL` **`28.30`**) | `21.24` / `14.07 tok/s` | `8.97 tok/s` | **`1.33×` vs `Q4_0`**, **`2.01×` vs `Q4_K_M`**, **`3.15×` vs NF4** (`FWHT diff=0.0`) |
| **`Qwen2.5-7B-1M` P0 Long-Ctx** | **`256K` alloc `11.4 GiB`** · **`128K` `1,255.8 s` (`104.4 tok/s`)** | `128K`: `459.8 s` (`285.0 tok/s`) | — | **`8K` prefill `5.70×`**, **`16K` `9.1×`**, **NIAH `8K`/`32K` HIT (`ORCHID-7429`)** |

## Quickstart

```bash
make fmt                # Check canonical Alien formatting across all .aln files
make check              # Static type, uniqueness & --caps verification (-O2, --strict-types)
make test-all           # Run native, Metal, ASan, WASM, WGSL, SDK, server and Metal package tests
make wasm               # Build zero-import web/alien_candle.wasm (v128 SIMD)
make test-wasm          # Build and test main + FSM WASM C-ABIs and allocation balance
make bench-wasm         # Measure WASM benchmarks & regenerate web/benchmarks.json
make test               # Core 15-check pure-Alien suite
make test-quant         # Q8_0 SIMD accuracy, formal & benchmark suite (8 checks)
make test-hf            # Offline + cached HF SmolLM2-135M loader & Trie tokenizer (10 checks)
make test-tmac          # T-MAC Q4_LUT / Ternary-1.58b / FWHT / par-let suite (12 checks)
make test-quest         # 1-pass Online Softmax, MIT Quest Sparse & INT4 KV suite (13 checks)
make test-spec          # O(V) Histogram Top-K, Speculative Decode & Radix KV suite (13 checks)
make test-formal-w3     # Wave 3 Lean 4 contract runtime suite (9 checks)
make test-unified       # Unified CPU F32/Q8/Q4_LUT/Ternary + Window+Sink suite (10 checks)
make test-adaptive      # Size-aware hybrid router parity & crossover suite (12 checks)
make test-metal         # Build ext/metal dylib & run Metal parity suite (14 checks)
make test-metal-llama   # Build ext/metal & run Full-GPU Metal Llama suite (16 checks)
make test-cuda-llama    # Build ext/cuda (sm_75+) & run Full-GPU CUDA Llama suite (16 checks)
make bench-cuda-llama   # Full-GPU CUDA SmolLM2-135M FP16/Q4_0/FWHT-Sieve/Fast benchmark
make bench              # Native CPU F32 + Q8_0 benchmark
make bench-tmac         # CPU F32 vs par-let vs Q8_0 vs T-MAC Q4_LUT vs Ternary-1.58b
make bench-radix        # Empirical Radix vs Non-Radix ablation benchmark (M1 Max)
make bench-metal        # CPU vs Metal GPU micro-kernel benchmark (sync & batched)
make bench-metal-llama  # Full-GPU SmolLM2-135M FP16/Q4_0/Q4_0_ALL/Fast decode benchmark
make demo               # Run F32 + Q8_0 SyntheticLlama demo
```

### Wave 8.1 CUDA Tesla T4 Update (2026-12-27)
- **Surpasses `llama.cpp b13725` at BOTH 128K & 256K** on `Qwen2.5-7B-Instruct-1M` (`Q4_0_ALL`, `INT8 KV`, 0-spill PTX `mma.sync.m16n8k8` GQA-packed FA2): **128K `426.66 s` (`307.2 tok/s`) vs `459.8 s` (`285.0 tok/s`, `1.08×`)**, **256K `1,414.42 s` (`185.3 tok/s`) vs `1,912.2 s` (`137.1 tok/s`, `1.35×`, `-8.3 min`!)**, **3/3 NIAH HIT** (`8K`, `32K`, `128K` `'ORCHID-7429'`), GPU streaming loader **`4.46×` faster** (`221.4 → 49.6 s`).
- **`Meta-Llama-3.1-8B-Instruct`:** `Q4_0+FWHT-1024` **`53.58 tok/s` (`270.23 GB/s`, `1.66×` vs `llama.cpp Q4_0`)**, `p=64` prefill **`448.31 tok/s`**.
- **`Qwen2.5-14B-Instruct`:** `Q4_0+FWHT-1024` **`27.82 tok/s` (`1.31×` vs `llama.cpp Q4_0`)**, cold load **`384.5 → 119.8 s`**.

### Wave 9 WASM, Direct GGUF & 30-Axis Update (2026-12-27)
- **WASM Rubric A = `10.00/10` (`0` open vitals):** `Q8_0` Synthetic Llama jumped to **`1,200.71 tok/s`** (`13.33 ms`, `910,739 B` raw / `333,539 B` gzip, `0` host imports). Rubric B: **`L4.97/5`**, Rubric C: **`10.00/10`**.
- **Tesla T4 `128K` All-Time Record (`64`-split GQA):** `Qwen2.5-7B-Instruct-1M` = **`415.29 s` (`315.6 tok/s`, `9.90 tok/s` dec, `8,221.0 MiB` peak)** — beats `llama.cpp b13725` on speed (`1.11×`), throughput, AND peak VRAM (`-84 MiB`).
- **Direct Native GGUF (`Meta-Llama-3.1-8B-Instruct`):** `Q4_0` **`1.60 s` load (`40.2×` vs BF16) / `54.05 tok/s` (`272.60 GB/s`)**; `Q8_0` **`665.74 tok/s` prefill (`1.36×` vs `llama.cpp b13731`) & `30.78 tok/s` dec (`1.47×`)**; `Q4_K_M` **`50.59 tok/s` (`1.96×`)**. *(Honest note: `bartowski` Qwen2.5-14B `Q4_0` GGUF hit an unsupported mixed tensor type error.)*
- **30-Axis × 10-Competitor Matrix (`100` pts/axis):** **`#3` Balanced (`77.37/100`)**, **`#1` Single-GPU Long-Ctx (`86.18`)**, **`#1` Edge / Browser / Safety (`87.73`)**, **`#9` Datacenter Multi-User Serving (`60.30`, honest `D6 = 19.7/100`)**.

### Wave 10 Agentic-First DX, 13 GGML Formats & Upstream Alien Issues (2026-12-27)
- **30-Axis × 10-Competitor Rescore (`100` pts/axis):** **`#2` Balanced (`79.16/100`, passed Ollama `78.92`!, `13/30` #1 axes)**, **`#1` Single-GPU Long-Ctx (`87.79`)**, **`#1` Edge / Browser / Safety (`89.52`)**, **`#8` Datacenter Serving (`64.34`, honest `D6 = 20.6/100`)**.
- **Agentic-First DX:** Zero-dep **MCP v2 stdio gateway** (12 tools, `ac_execute_batch` + post-redaction `fields` projection + 64-bit Snowflake memory), **1-command CLI** (`alien-candle serve|mcp|verify|fim|doctor|bench-30axis`), **SGLang `RadixKvRouter` + Jump-Forward FSM**, and **multi-protocol server** (OpenAI `/v1/responses`, `/v1/completions` FIM, **Anthropic `/v1/messages`**, Prometheus `/metrics`).
- **13 GGML Formats & Closed Wave 9 Failure:** `bartowski/Qwen2.5-14B-Instruct-Q4_0.gguf` **`29.00 tok/s` (`263.55 GB/s`, `1.37×` vs `llama.cpp b13731`, `26.72 s` load)**; `Llama-3.1-8B Q5_K_M` **`54.13 tok/s` (`273.00 GB/s`)**; `Q3_K_M` **`50.42 tok/s`**. Core WASM: **`911,100 B` raw / `332,914 B` gzip9 (`0` imports)**.
- **Upstream `alienlang/alien` Issues Filed:** [#62](https://github.com/alienlang/alien/issues/62), [#63](https://github.com/alienlang/alien/issues/63), [#64](https://github.com/alienlang/alien/issues/64), [#65](https://github.com/alienlang/alien/issues/65).

### Wave 11 Operation Top #1 + Upstream Replies (2026-12-28)
- **30-Axis × 10-Competitor Honest Rescore (`100` pts/axis, `A29=14` & `A30=18` unchanged):** **`#1` Balanced Overall (`85.54/100` vs `#2 llama.cpp b13731 84.08`, `13/30` #1 axes)**, **`#1` Single-GPU Long-Ctx (`90.59`)**, **`#1` Edge / Browser / Safety (`91.35`)**, **`#5` Datacenter Serving (`81.36`)**.
- **Tesla T4 Live (`0` warnings, `0 B` stack/spill, `0` leaks):**
  - **`Qwen3-4B Q4_K_M` (per-head QK-norm):** load `1.06 s`, **`p64 = 1,337.97 tok/s`**, **`n128 = 82.52 tok/s`**.
  - **`15` GGML formats:** `Qwen3-4B IQ4_XS` **`82.44 tok/s`** (`0.89 s` load), `IQ4_NL` **`82.30 tok/s`**.
  - **`OLMoE-1B-7B Q4_K_M` (`E=64, K=8` Sparse MoE):** load `1.31 s`, **`n128 = 214.89 tok/s`**.
  - **`Llama-3.1-8B Q4_0 p=64` MMQ `BK=64`:** **`725.76 tok/s`** (`+58.1%`, beats `llama.cpp b13731` `720.4`).
- **Batching / Pool / Hardening / Release Gate:** `ContinuousSlotScheduler`, `PipelineNodePool` (INT8 hidden-state codec `~4×`), atomic `RadixKvRouter`, `--api-key`/`--rate-limit-rpm`/`pull`, hardened MCP redaction, `v1.0-rc1` contract, `ac_release_check.mjs` `7/7`.
- **Upstream `alienlang/alien` Replies:** [#62](https://github.com/alienlang/alien/issues/62#issuecomment-8140640389), [#63](https://github.com/alienlang/alien/issues/63#issuecomment-8140640788), [#64](https://github.com/alienlang/alien/issues/64#issuecomment-8140641221), [#65](https://github.com/alienlang/alien/issues/65#issuecomment-8140641591).

### Wave 12 Anti-Gaming Audit, Mutation Testing & `main@a6aac49` Update (2026-12-28 → 2026-12-29)
- **Wave 12 Browser & Audits:** `alien_candle.wasm` **`948,171 B` raw / `345,832 B` gz9** (`0` imports, `38` exports, **`1,176.03 tok/s`** Q8_0 in V8), `alien_candle_fsm.wasm` **`633,623 B` / `230,963 B` gz9** (`0` imports, `30` exports), 15 GGML formats, WebGPU SDK `resetKv` fix, and audited 30-axis leaderboard (**`#2` Balanced `83.74`** vs `#1 llama.cpp b13731 84.08`, **`#1` Single-GPU Long-Ctx `89.99`**, **`#1` Edge / Browser / Safety `90.95`**, `#6` Datacenter `74.88`, `#6` Mainstream `75.94`, `13/30` #1 axes).
- **`alien-pit v0.3.0` (`f953b80`):** Vendored pure-Alien mutation testing engine with ratchet baseline (`lib/ac_shape.aln`: `11/23` = `47.82%`, `0` unviable), `9,182` hotspots across `10` files, and SARIF `2.1.0` output.
- **PR #9 & PR #12:** Native Alien + Metal Qwen 4-bit with Rul logits policies (`c39981c`); pure-Alien Qwen4 kernels (`ac_linear_attn`, `ac_moe`, `ac_hyper_conn`, `ac_sparse_indexer`, `ac_qwen4`) & Qwen3 `qk_norm` Metal 4 (`f788dfc`).
- **RTX 5080 Blackwell (`sm_120`, PR #15 / #16 / #22 vs `llama.cpp b13791`):**
  - **Qwen3 Parity Fix:** `0.6B FP16 ST` `0/5 → 5/5` (`min cos 0.999988`); `8B Q4_0 ST` 8K **`128.80 tok/s`** (`518 → 271`); `8B Q4_0 GGUF` 32K **`86.10` vs `82.62 tok/s`** (TTFT `16.58` vs `6.35 s`).
  - **Pipelined FP16 KV + 256-Wide GQA:** `2048q × 2048k` `18.317 →` **`0.507 ms`** vs GGML `0.665 ms`; Qwen3 `0.6B Q4_0` 2K TTFT `53.20 →` **`35.72 ms`** vs `llama.cpp 37.37 ms`.
  - **Experimental Qwen4-35B-A3B Q2_K Hybrid Prefill:** `8K` **`3,061 ms` (`2,677 tok/s`, `7.20×`)** vs `llama.cpp b13791` partial offload (`22,027 ms`, `372 tok/s`); `4K` `5.06×`, `2K` `3.04×`, `128` `0.59×`. *(Prefill-only, constrained `~2.5 GiB` free VRAM offload, `3/4` greedy match on varied prompts.)*
- **Wave 22 — Native Metal 4 & 5 Standalone Zero-Import Leaves (Apple M1 Max, PR #23 `a6aac49`):**
  - `ac_paged_kv` (`621 L`, PIT `86.46%`), `ac_ragged_batch` (`856 L`, `87.44%`), `ac_dflash_drafter` (`445 L`, `92.15%`), `ac_mem_budget` (`317 L`, `84.34%`), `ac_metal4_abi` (`271 L`, `94.59%`).
  - `30B 16L Q4_0` sweep (`864 MiB`): `B=1` **`302.48 GB/s`** (`1.128×` vs v3), `B=8` **`163.08 GB/s`** (`2.533×` vs v3); `DFlash2 30B_mlp K=16`: **`528.92 µs`** (**`4.949×`** vs v3, **`5.589×`** vs AR); `Paged KV B=8 FP16`: **`2.004×`** vs v3; `Qwen2.5-0.5B` L0 parity `relL2 <= 1.152e-6`, `cos = 1.00000000`; `ASan/UBSan 0 fails`, `leaked_bytes=0`, `swaps_delta=0`.
  - *(Scope notes: `33.14 KB` minimal runner runs a single `k_add` kernel, not a full 30B engine; `sweep16` buffers use `memset` fill; fused RMSNorm+`Q4_0` regresses at `N=16384` `0.898×`.)*

### Waves 23–27 & `v0.4.0` Release (`main@e3b6342`, 2026-12-30)
- **Merged PRs:** `#28` (Wave 23 XKV/Reflex/Sticky Prefix), `#33` (Wave 24 Decision Engine, Adaptive GGUF/UMA, RowCompactor/OOMDiag), `#34` (RTX 5080 Phase 48 CUDA attention & KV reuse), `#35` (`lib/ac_q8_kernel.aln` `sdot` zero-import leaf + `alien-pit v2.0.0` — `ac_shape.aln` `97.54%`), `#45` (Wave 25 Q4_0/Q4_K `sdot` & Metal 4 `Q8_0`), `#53` (Wave 26 Metal 4 E2E Qwen2, live `/v1/decisions`, MCP 2026-07-28), `#58` (Wave 26 GOAP planner), `#59` (Wave 27 `Q8_0` KV `3.76×` + 4-slot LRU + Modelfile + SpecTree + NF4 + SKY Core Principles), `#60` (compact CUDA SafeTensors JSON parsing).
- **WebGPU & WASM Runtime:** 19 WGSL shaders, **2K–128K KV** selector, `sdk/stop_matcher.js`, core **`962,787 B` / `349,949 B` gz9** (`0` imports, `38` exports), lazy FSM **`617,388 B` / `225,784 B` gz9** (`0` imports, `30` exports).
- **Wave 27 Audited 30-Axis Leaderboard (held strictly honest under `#8033` SKY Doctrine):** **`#2` Balanced (`81.24`)** vs `#1 llama.cpp b13731 (84.08)`, **`#1` Single-GPU Long-Ctx (`87.49`)**, **`#1` Edge/Browser/Safety (`88.65`)**, `#6` Datacenter (`71.80`), `#6` Mainstream (`73.17`).

### Waves 28–39 Update (`main@41cdf8f`, 2027-01-01 → 2027-01-02)
- **Browser WASM v128 SIMD (`Node v24.24.0`, 0 imports):** Core **`976,529 B` / `349,171 B` gz9** (`1.49 ms` cold init), **`Q8_0: 1,492.47 tok/s`** (+26.9%), **`F32: 1,070.72 tok/s`** (+88.5%), **`Q4_LUT: 1,333.99 tok/s`** (+39.1%); lazy FSM **`668,739 B` / `238,039 B` gz9** (`0.86 ms`); `wasm_abi_test.mjs` `20/20`, `fsm_wasm_test.mjs` `9/9`; 4 new SDK helpers (`fsm_mask.js`, `response_bytes.js`, `wasm_decode.js`, `wasm_reload.js`) + stream-delta DOM upgrades.
- **Metal 4 End-to-End `Qwen4-35B-A3B` & `SmolLM2` (Apple M5 Pro 48 GiB vs `llama-server 1.2.0 b13368`):** Warm load **`242.5 ms` (`14.24×`)**, prefill `2K/4K/8K` **`1,051.79 / 1,053.47 / 1,020.67 tok/s` (`1.19×–1.26×`)**, decode `B=1` **`47.38 / 47.89 tok/s` (`1.30×–1.35×`)**, concurrent `--slots 4` **`B=2: 67.86`, `B=4: 103.32 tok/s` (`1.04×–1.07×`)**, `NIAH 3/3`, `12/12` exact tokenizer IDs & char-for-char greedy parity, `181/182` Metal 4 checks.
- **Wave 36 Datacenter Serving & LIVE Colab Tesla T4 (`sm_75`, 0 stack / 0 spills):** `C=32` soak `1,335–1,389 req/s` (`Goodput SLA=100.0%`), tiled 1-weight-read `Q4` GEMM **`B=32: 34,463.4 tok/s` (`18.79×` vs naive)**, Prefix Cache **`4.22×`**, `TP=2` Ring AllReduce **`68.3 GB/s`**.
- **Wave 39 HFT 10-Axis (`--ingress shm` + `ACW1` Binary Wire):** **`#1` HFT Overall (`85.44`)** vs `TensorRT-LLM (83.40)` & `llama.cpp (77.98)`; POSIX SHM (`spin=50`) **`979k–1.17M req/s` (`p50=1 µs, p99.9=10–12 µs`)**; JS SHM Bridge **`451k–502k req/s` (`p50=0.607 µs`)**. *(Competitor HFT cells are `published_arch_audit`; local POSIX SHM, not RDMA/DPDK yet.)*
- **Wave 36/37 30-Axis Refresh:** **`#2` Balanced (`82.83`)**, **`#1` Single-GPU Long-Ctx (`88.69`)**, **`#1` Edge/Browser/Safety (`89.67`)**, **`#6` Datacenter (`75.09`, `+3.29` vs W27)**, **`#6` Mainstream (`75.64`)**, `12/30` `#1` axes. Also added **Qwen3-Embedding-0.6B CPU** (`#134`) & **SM120 pipelined `m16n8k32` INT8 MMQ** (`#131`).

## More from AI Kit

- [rul-sqlite](https://github.com/AIKitLLC/rul-sqlite): Rust columnar analytics and SQLite-inspired embedded SQL engine for native and WebAssembly.
- [Game & Product Design Skills](https://aikitllc.github.io/game-product-design-skills/): an open skill pack that gives coding agents (Claude Code, Cursor, Codex) game tactics, player psychology, economy, polish, map and 3D design knowledge. Install with `npx skills add AIKitLLC/game-product-design-skills`.
