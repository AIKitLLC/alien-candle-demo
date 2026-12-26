# alien-candle WebAssembly Demo (v0.2 · Alien `main-cfc2924b`)

**Live Demo:** [https://aikitllc.github.io/alien-candle-demo/](https://aikitllc.github.io/alien-candle-demo/)

Zero-import WebAssembly (`wasm32-unknown-unknown`, `v128` SIMD, opt-in WebGPU WGSL) LLM inference engine compiled with **Alien `main-cfc2924b`** — running 100% client-side (`862.7 KB` raw / `310.9 KB` gzipped, `1.67 ms` cold init, `0` host imports).

## Highlights
- **CUDA `Q8_1 + __dp4a + uint4` Turbo (Tesla T4 vs `llama.cpp b13712`):**
  - `Qwen2.5-7B-Instruct` (7.6B, 4 shards): **`51.38 tok/s`** `Q4_0` (`248.2 GB/s`, **`1.48×`**) / **`54.53 tok/s`** `Q4_0+FWHT-1024` (`263.4 GB/s`, **`1.57×`**) vs `34.71 tok/s` `llama.cpp`.
  - `Llama-3.2-3B-Instruct`: **`103.37 tok/s`** `Q4_0` (**`1.37×`**) / **`112.53 tok/s`** `Q4_0+FWHT-1024` (**`1.49×`**) vs `75.47 tok/s` `llama.cpp`.
- **Direct-Quant Zero-F32-Peak GGUF (`qmode=5`):** Stream real `SmolLM2-135M-Instruct-Q4_0.gguf`, `stories15M`, `stories260K`, or offline `mini_llama_q8.gguf` with OPFS cache, ChatML/Llama-3 templates, and `.acstate` KV snapshots.
- **Measurable Vitals Scorecard (Tab 5):** Rubric A **`6.71 → 10.00/10`**, Rubric B **`L2.33 → L4.97/5`**.

This public repository contains **only** static compiled demo artifacts.
