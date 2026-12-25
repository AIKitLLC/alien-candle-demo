# alien-candle WebAssembly Demo

**Live Demo:** [https://aikitllc.github.io/alien-candle-demo/](https://aikitllc.github.io/alien-candle-demo/)

Zero-import WebAssembly (`wasm32-unknown-unknown`, `v128` SIMD) LLM inference engine written in pure Alien — running 100% client-side in your browser (`808.1 KB` raw / `291.4 KB` gzipped, `0` host imports).

## Highlights
- **Interactive Speed Ball Race UX:** Left-to-right 60fps race comparing `alien-candle` against PyTorch Eager (`23.1×`), PyTorch `StaticCache + torch.compile` (`3.56×`, `0s` warmup), Rust `candle-core` CPU (`4.90×`), Wave 3 Metal Split-K (`3.70×` at `kv=2048`), and your **own live browser WASM benchmark results** (`O(1)` Window-SDPA `16.6×`).
- **1-Click Sample Models & Tokenizers:** Stream verified CORS-enabled Hugging Face GGUF models (`stories260K.gguf` `1.19 MB`, `stories15M-q4_0.gguf` `19.1 MB`, `stories15M-q8_0.gguf` `26.7 MB`), offline same-origin `samples/mini_llama_q8.gguf` (`96.4 KB`), and HF `tokenizer.json` presets (`SmolLM2-135M`, `GPT-2`) straight into WASM — or drop local files offline.
- **Complete Self-Contained Static Site:** Zero external JS/CSS dependencies, zero server uploads.

This public repository contains **only** the compiled static demo artifacts (`index.html`, `styles.css`, `app.js`, `worker.js`, `alien_candle.wasm`, `benchmarks.json`, `samples/mini_llama_q8.gguf`).
