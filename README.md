# alien-candle WebAssembly Demo (v0.2)

**Live Demo:** [https://aikitllc.github.io/alien-candle-demo/](https://aikitllc.github.io/alien-candle-demo/)

Zero-import WebAssembly (`wasm32-unknown-unknown`, `v128` SIMD, opt-in WebGPU WGSL) LLM inference engine — running 100% client-side in your browser (`845.2 KB` raw / `304.2 KB` gzipped, `0` host imports).

## Highlights (v0.2)
- **Direct-Quant Zero-F32-Peak GGUF (`qmode=5`):** Stream real `SmolLM2-135M-Instruct-Q4_0.gguf` (`63.4 ms` load, `313.56 MiB` peak), `SmolLM2-135M-Instruct-Q4_K_M.gguf`, `stories15M`, `stories260K`, or offline `mini_llama_q8.gguf` with OPFS persistent caching, ChatML/Llama-3 templates, and bit-exact `.acstate` KV snapshots.
- **Opt-in WebGPU WGSL Engine & Zero-Dep SDK:** `webgpu_engine.js` (13 WGSL compute shaders), `opfs_cache.js`, and `sdk/alien_candle_sdk.{js,d.ts}` (`AlienCandle.create()`).
- **Speed Ball Race & Head-to-Head Proof:** 60fps measured comparison vs `llama.cpp 1.2.0` (`2.04×` M1 Max Q4_0), `MLX 0.33.0` (`1.69×` M1 Max FP16), `llama.cpp b13712 CUDA` (`1.52×` T4 FP16), `PyTorch`, plus **Qwen2.5-7B-Instruct** (`21.78 tok/s` T4).
- **Measurable Vitals Scorecard (Tab 5):** Live `vitals.json` tracker (`Rubric A: 6.71 → 10.00/10`, `Rubric B: L2.33 → L4.97/5`).

This public repository contains **only** static compiled demo artifacts.
