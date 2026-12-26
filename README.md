# alien-candle WebAssembly Demo (v0.3 · Alien `main-cfc2924b`)

**Live Demo:** [https://aikitllc.github.io/alien-candle-demo/](https://aikitllc.github.io/alien-candle-demo/)

Zero-import WebAssembly (`wasm32-unknown-unknown`, `v128` SIMD, opt-in WebGPU WGSL) LLM inference engine compiled with **Alien `main-cfc2924b`** — running 100% client-side (`1,336,336 B` raw / `475,206 B` gzip L9, `1.82 ms` cold init, `0` host imports, `42` exports).

## Highlights
- **3-Layer Constrained Decoding (0% Ghost Tools/SQL/JSON):**
  - Phase 1: Aho-Corasick + BPE-aligned byte-level trie masks (`arXiv:2608.12574v1`).
  - Phase 2: XGrammar-2 TagDispatch + pushdown RFC 8259 JSON Schema FSM + Cross-Grammar Cache (`arXiv:2601.04426v4`).
  - Phase 3: `gproj` decode-time grammars & dynamic `Γ`-slots (`arXiv:2607.18357v1`) with side-by-side **Free vs 3-Layer Constrained** comparison in the Playground (`0/50` ghost in Suite 11, `0/200` in stress tests).
- **WebGPU FP16 Packed KV Cache (Core WGSL 1.0, 18 Shaders):** `pack2x16float`/`unpack2x16float` (`0.5×` VRAM), configurable `2K–32K` `maxSeq` with zero-reupload `setMaxSeq`, batched prefill, and GPU `mask_logits_dense`/`argmax_sparse` shaders.
- **CUDA `Q8_1 + __dp4a + uint4` Turbo (Tesla T4 vs `llama.cpp b13712`):**
  - `Qwen2.5-7B-Instruct` (7.6B, 4 shards): **`51.38 tok/s`** `Q4_0` (`248.2 GB/s`, **`1.48×`**) / **`54.53 tok/s`** `Q4_0+FWHT-1024` (`263.4 GB/s`, **`1.57×`**) vs `34.71 tok/s` `llama.cpp`.
  - `Llama-3.2-3B-Instruct`: **`103.37 tok/s`** `Q4_0` (**`1.37×`**) / **`112.53 tok/s`** `Q4_0+FWHT-1024` (**`1.49×`**) vs `75.47 tok/s` `llama.cpp`.
- **Direct-Quant Zero-F32-Peak GGUF (`qmode=5`):** Stream real `SmolLM2-135M-Instruct-Q4_0.gguf`, `Qwen2.5-0.5B`, `stories15M`, `stories260K`, or offline `mini_llama_q8.gguf` with OPFS cache, ChatML/Llama-3 templates, and `.acstate` KV snapshots.
- **Formal Verification & Vitals:** **74/74 Lean 4 theorems (`0 sorry`)**, Rubric A **`10.00/10`**, Rubric B **`L4.97/5`**.

This public repository contains **only** static compiled demo artifacts, plus runnable platform packages under [`releases/`](./releases/).

## Platform downloads

| Package | Platform | Run |
| :--- | :--- | :--- |
| [`alien-candle-browser.tar.gz`](./releases/alien-candle-browser.tar.gz) | Browser | `python3 -m http.server 4177` |
| [`alien-candle-node.tar.gz`](./releases/alien-candle-node.tar.gz) | Node.js 22+ | `node scripts/ac_openai_server.mjs --synthetic --port 8080` |
| [`alien-candle-linux-x86_64.tar.gz`](./releases/alien-candle-linux-x86_64.tar.gz) | Linux x86_64 | `./alien-candle` |
| [`alien-candle-linux-aarch64.tar.gz`](./releases/alien-candle-linux-aarch64.tar.gz) | Linux aarch64 | `./alien-candle` |
| [`alien-candle-darwin-arm64.tar.gz`](./releases/alien-candle-darwin-arm64.tar.gz) | macOS Apple Silicon | `./alien-candle` |
| [`alien-candle-mlx-darwin-arm64.tar.gz`](./releases/alien-candle-mlx-darwin-arm64.tar.gz) | macOS 15+ Apple Silicon · native Swift + Rul | `./alien-candle-mlx install`, then `./alien-candle-mlx serve` |

Verify with [`releases/SHA256SUMS`](./releases/SHA256SUMS). GitHub Releases: [v0.3.0](https://github.com/AIKitLLC/alien-candle-demo/releases/tag/v0.3.0).

### Apple MLX runtime (macOS Apple Silicon)

Run 4-bit models on Metal with native MLX Swift and bundled Rul logits policies. Keep the executable and its adjacent libraries and bundles together. It is separate from the `darwin-arm64` SyntheticLlama CLI above.

```bash
tar -xzf alien-candle-mlx-darwin-arm64.tar.gz
cd alien-candle-mlx-darwin-arm64
./alien-candle-mlx install      # check bundled runtime offline
./alien-candle-mlx doctor       # runtime versions, Rul and Metal availability
./alien-candle-mlx selftest     # MLX GPU and policy checks
./alien-candle-mlx generate --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --prompt "Explain why the sky is blue in one sentence." --max-tokens 24
./alien-candle-mlx serve --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --port 8080
```

`serve` exposes `GET /health`, `GET /v1/models`, `POST /v1/completions` and `POST /v1/chat/completions` with JSON and SSE. Keep the unauthenticated server on loopback. The default is `127.0.0.1:8080`. Use `--batch-size 4` for concurrent greedy requests and `--prefix-cache` only within a trusted session. The package requires Apple Silicon and macOS 15+. No Python environment is required. The MLX executable is ad hoc signed and has not been notarized by Apple. Weights download on first use. Build source and checks live in [AIKitLLC/alien-candle](https://github.com/AIKitLLC/alien-candle) (`docs/RELEASE.md`, source commit `b27af91`). Tracking issue [#5](https://github.com/AIKitLLC/alien-candle-demo/issues/5).

### Import new model files + MCP (CLI and stdio)

The MLX runtime keeps a named model registry in `~/.alien-candle-mlx` (override `ALIEN_CANDLE_MLX_HOME`). Import a new **local MLX model directory** (`config.json` + `*.safetensors`) or a **Hugging Face repo id**:

```bash
./alien-candle-mlx models import ./my-mlx-model --name my-model
./alien-candle-mlx models import mlx-community/Qwen2.5-0.5B-Instruct-4bit --name qwen
./alien-candle-mlx models list
./alien-candle-mlx generate --model my-model --prompt "Hello"
./alien-candle-mlx serve --model my-model --port 8080   # use the id from GET /v1/models in request.model
./alien-candle-mlx models remove my-model
```

Local imports are linked by absolute path; add `--copy` to copy into the managed store, and `--delete-files` only removes a copied folder there (linked sources are never deleted). `.gguf` files are rejected — convert them to MLX format first. Duplicate names are not overwritten.

`./alien-candle-mlx mcp` starts a local MCP stdio server (JSON-RPC 2.0) with six tools: `runtime_info`, `list_models`, `import_model`, `generate`, `chat`, `remove_model`. The `generate` and `chat` tools accept a request-local `seed` and optional Rul policies such as `"logits":{"preset":"guardrail_gate","top_k":32}`. Example client entry follows.

```json
{ "mcpServers": { "alien-candle-mlx": {
  "command": "/absolute/path/to/alien-candle-mlx-darwin-arm64/alien-candle-mlx",
  "args": ["mcp"]
} } }
```
