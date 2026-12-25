# alien-candle WebAssembly Demo

**Live Demo:** [https://aikitllc.github.io/alien-candle-demo/](https://aikitllc.github.io/alien-candle-demo/)

Zero-import WebAssembly (`wasm32-unknown-unknown`, `v128` SIMD) browser demo for **alien-candle** — a pure-Alien LLM inference engine. Everything runs **100% client-side** inside a Web Worker with zero external JS dependencies and zero server uploads.

## Features
- **Playground**: Instant `SyntheticLlama` (`F32`, `Q8_0`, `Q4_LUT`, `Q4_LUT+FWHT64`, `Ternary-1.58b`), streaming decode, `O(V)` sampling sliders (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`), lossless Suffix N-gram Speculative Decode, and drag-and-drop local `.gguf` + Hugging Face `tokenizer.json` loading.
- **Live WASM Benchmarks**: Run real Alien WASM `v128` SIMD kernels on your own CPU with inline SVG charts.
- **BPE Tokenizer Lab**: Built-in ByteLevel BPE demo tokenizer + drag-and-drop any HF `tokenizer.json` with token chips and `MB/s` / `Mtok/s` readouts.
- **Cross-Platform Benchmarks**: Verified WASM, Apple M1 Max Metal, and NVIDIA Tesla T4 CUDA scaling tables.

## Verified WASM Metrics (`Node.js v24.19.0`, V8 WASM `v128` SIMD)
| Metric | Value |
| :--- | :--- |
| Binary Size | `827,502 B` (`808.1 KB`) raw / **`296,795 B` (`289.8 KB`)** gzip |
| Cold Compile + Instantiate | **`1.90 ms`** (`0` host imports) |
| `SyntheticLlama` (`16 tok`, incl. build+quant) | `F32`: `532.1 tok/s` · **`Q8_0`: `1,159.3 tok/s`** (`cos=0.99995`) · `Q4_LUT`: `964.5 tok/s` · `Ternary`: `879.2 tok/s` |
| Steady Decode (Web Worker `Q8_0`) | **`2,937.8 tok/s`** |
| GGUF K-quants (`F32/F16/Q8_0/Q6_K/Q4_K/Q4_0`) | Matmul `max_diff`: `2.98e-8..3.35e-8` |
| Persistent-Trie `(pvec)` KV (`S=4096`) | **`3.49 ms`** (`0.85 µs/tok`, linear `O(S)`) |
| `O(1)` Window+Sink vs Exact SDPA (`L=2048`) | **`16.62×`** faster (`9.67 → 0.58 ms`) |
| `SmolLM2-135M` HF `tokenizer.json` (`49,152` vocab) | Load `108.9 ms` · Encode **`11.90 MB/s`** · Decode **`29.96 Mtok/s`** |

## Contents
Static distribution artifacts only (`index.html`, `styles.css`, `app.js`, `worker.js`, `alien_candle.wasm`, `benchmarks.json`, `.nojekyll`).
