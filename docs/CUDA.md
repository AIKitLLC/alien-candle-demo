# alien-candle NVIDIA CUDA Runtime (Linux x86_64)

`alien-candle` ships a reproducible Linux `x86_64` NVIDIA CUDA package (`alien-candle-linux-x86_64-cuda.tar.gz`) built from the self-contained CUDA C++17 engine (`libac_cuda.so`), serving shared library (`libac_cuda_serving.so`), native CLI/worker (`ac_cuda_runtime`, `ac_cuda_http_worker`), and zero-dependency Node.js OpenAI-compatible HTTP/SSE server (`ac_cuda_openai_server.mjs`).

## Supported GPUs, Compute Capabilities & Driver / CUDA Versions

The release archive is compiled inside the pinned official NVIDIA CUDA `12.8.1` devel container (`nvidia/cuda:12.8.1-devel-ubuntu22.04`, `nvcc V12.8.93`, Ubuntu `22.04` / `glibc >= 2.35`) with static CUDA Runtime (`-cudart static`) and runtime `dlopen` loading for cuBLAS (`libcublas.so.13`, `libcublas.so.12`, or `libcublas.so`, falling back to built-in CUDA kernels if `libcublas` is not installed).

| Architecture | Compute Cap | Example GPUs | Included in Binary | Hardware Verification Status |
| :--- | :---: | :--- | :---: | :--- |
| Turing | `sm_75` | Tesla T4, RTX 20 series | Cubin | **Measured live on Linux** (Google Colab Tesla T4, Driver `580.82.07`, CUDA `13.0`) |
| Ampere | `sm_80`, `sm_86` | A100, A10, RTX 30 series | Cubin | **Compiled only — untested on hardware** |
| Ada Lovelace | `sm_89` | L4, L40, RTX 40 series | Cubin | **Compiled only — untested on hardware** |
| Hopper | `sm_90` | H100, H200 | Cubin | **Compiled only — untested on hardware** |
| Blackwell | `sm_120` | GeForce RTX 5080, RTX 5090 | Cubin | **Measured on Windows 11 x64** (Driver `621.47`, CUDA `12.8`–`13.5`); **Linux `sm_120` tarball untested on hardware** |
| Future NVIDIA | `compute_120` | Post-Blackwell GPUs | PTX (JIT) | **Untested on hardware** |

### Host Requirements

- **OS & Arch**: Linux `x86_64` with `glibc >= 2.35` (Ubuntu 22.04+, Ubuntu 24.04 / Google Colab, Debian 12+, RHEL/Rocky 9+).
- **NVIDIA Driver**:
  - `sm_75`–`sm_90`: NVIDIA Linux Driver `R525+` (`>= 525.60.13`, CUDA 12 minor-version compatibility); `R570+` recommended.
  - `sm_120` (Blackwell): NVIDIA Linux Driver `R570+` required.
- **CUDA Toolkit**: Not required on the target host for `doctor`, `selftest`, or custom-kernel inference (static `libcudart`). If CUDA 12.x or CUDA 13.x (`libcublas.so.12` / `libcublas.so.13`) is present on the host, `libac_cuda.so` loads it automatically via `dlopen` for FP16 Tensor Core prefill GEMMs.
- **Node.js**: Node.js `22+` is required only for `./alien-candle-cuda serve` (the OpenAI-compatible HTTP/SSE server). `./alien-candle-cuda version`, `doctor`, and `selftest` are native binaries with zero Node.js or Python dependencies.

## Download, Verify Checksums & Run

The Linux `x86_64` NVIDIA CUDA release is published under tag [`v0.4.1`](https://github.com/AIKitLLC/alien-candle-demo/releases/tag/v0.4.1) on [AIKitLLC/alien-candle-demo/releases](https://github.com/AIKitLLC/alien-candle-demo/releases) (archive also committed under [`releases/alien-candle-linux-x86_64-cuda.tar.gz`](../releases/alien-candle-linux-x86_64-cuda.tar.gz) with [`releases/SHA256SUMS`](../releases/SHA256SUMS)).

```bash
# 1. Download archive and CUDA-only checksum manifest from the v0.4.1 release
curl -fsSLO https://github.com/AIKitLLC/alien-candle-demo/releases/download/v0.4.1/alien-candle-linux-x86_64-cuda.tar.gz
curl -fsSLO https://github.com/AIKitLLC/alien-candle-demo/releases/download/v0.4.1/SHA256SUMS

# 2. Verify SHA-256 digest
sha256sum -c SHA256SUMS

# 3. Extract
tar -xzf alien-candle-linux-x86_64-cuda.tar.gz
cd alien-candle-linux-x86_64-cuda

# 4. Inspect build metadata, probe GPU/driver, and run live CUDA selftest
./alien-candle-cuda version --json
./alien-candle-cuda doctor --json
./alien-candle-cuda selftest --json
```

### Start the OpenAI-Compatible HTTP/SSE Server

With any compatible GGUF v2/v3 model (Llama, Mistral, Qwen2, Qwen2.5, Qwen3; 15 GGML quant formats including F16, Q8_0, Q4_0, native Q4_K, IQ4_NL, IQ4_XS):

```bash
./alien-candle-cuda serve --gguf /path/to/SmolLM2-135M-Instruct-Q4_0.gguf --host 127.0.0.1 --port 8080
```

> **Network Binding, CORS & DNS-Rebinding Guard**: `./alien-candle-cuda serve` binds to `127.0.0.1` (loopback only) by default and emits **no CORS headers** unless explicitly opted in with repeatable `--cors-origin <origin>` (exact-match echo; `--cors-origin "*"` is refused unless `--api-key` or `--api-key-file` is set). Any request on any HTTP method carrying an `Origin` header that is neither same-origin with an allowed loopback `Host` nor in `--cors-origin` is rejected with HTTP `403` before routing or GPU dispatch (blocking no-preflight cross-origin `POST` requests). While bound to a loopback address, requests whose `Host` header is not `127.0.0.1:<port>`, `localhost:<port>`, or `[::1]:<port>` are rejected with HTTP `403` to prevent DNS rebinding. Passing `--host <addr>` (for example `--host 0.0.0.0` or a LAN IP) exposes the HTTP server beyond loopback; when doing so, protect all inference endpoints with `--api-key <secret>` or `--api-key-file <path>` (constant-time `Bearer` / `x-api-key` verification; `GET /health` remains unauthenticated for readiness probes).

Or run an instant offline smoke test against the bundled 2-layer `mini_llama_q8.gguf` fixture (verifies GPU load, prefill, CUDA Graph decode, and HTTP serving without downloading external weights):

```bash
./alien-candle-cuda serve --sample --host 127.0.0.1 --port 8080
```

Then query health and send a completion request:

```bash
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "alien-candle",
    "messages": [{"role": "user", "content": "Explain in one sentence why CUDA GPUs speed up LLM decoding."}],
    "max_tokens": 48,
    "temperature": 0
  }'
```

### Reproduce on Google Colab (Tesla T4)

Run the self-contained verification notebook [`colab_cuda_release_verify.ipynb`](../bench/repro/colab_cuda_release_verify.ipynb) ([Open in Google Colab](https://colab.research.google.com/github/AIKitLLC/alien-candle-demo/blob/main/bench/repro/colab_cuda_release_verify.ipynb)) on a free Google Colab T4 runtime. It prints `nvidia-smi`, downloads and checksum-verifies `alien-candle-linux-x86_64-cuda.tar.gz`, runs `doctor` and `selftest`, starts the OpenAI-compatible server on the T4, and prints `GET /health` plus one `POST /v1/chat/completions` response.

## Expected Output

### Fail-Closed Output (No NVIDIA GPU / Driver Present)

When run on a CPU-only Linux machine without `libcuda.so.1` or an NVIDIA `sm_75+` GPU, `doctor`, `selftest`, and `serve` **fail closed** with exit code `1` and never fall back silently to CPU/WASM:

```json
{
  "ok": false,
  "package": "alien-candle-linux-x86_64-cuda",
  "version": "v0.4.0-cuda",
  "compiled_archs": "sm_75,sm_80,sm_86,sm_89,sm_90,sm_120,compute_120",
  "driver_library_present": false,
  "cuda_driver_version": "none",
  "cuda_runtime_version": "12.8",
  "device_count": 0,
  "device_name": "",
  "compute_cap": "none",
  "sm_supported": false,
  "sm_count": 0,
  "vram_free_mib": 0.0,
  "vram_total_mib": 0.0,
  "cublas_loaded": false,
  "cublas_library": "unavailable",
  "cuda_error_code": 35,
  "cuda_error_name": "cudaErrorInsufficientDriver",
  "error": "No NVIDIA GPU driver detected (libcuda.so.1 missing or inactive). Failing closed without CPU/WASM fallback.",
  "remediation": "Run on a Linux x86_64 host with an NVIDIA sm_75+ GPU and NVIDIA Linux driver R525+ (R570+ recommended / required for sm_120), or launch Docker with --gpus all."
}
```

### Healthy GPU Output Schema (Expected on `sm_75+` NVIDIA GPU)

- `./alien-candle-cuda doctor --json` exits `0` with `"ok": true`, `"sm_supported": true`, populated `"device_name"`, `"compute_cap"`, `"cuda_driver_version"`, `"vram_free_mib"`, and `"cublas_library"`.
- `./alien-candle-cuda selftest --json` exits `0` with `"ok": true` and all checks passing: `"gemm_f32"`, `"gemv_f32"`, `"rmsnorm_f32"`, `"swiglu_f32"`, `"handle_lifecycle"` (`0` leaked handles), and `"gguf_gpu_smoke"` (CUDA Graph decode on `samples/mini_llama_q8.gguf`, `0` leaked contexts).
- `GET /health` returns HTTP `200` with `"status": "ok"`, `"backend": "cuda"`, GPU `"device"`, `"compute_cap"`, `"vram_free_mib"`, `"vram_total_mib"`, and `"graph_replays"`.
- `POST /v1/chat/completions` returns HTTP `200` with standard OpenAI `choices` + `usage` plus `x_alien_cuda` (`device`, `compute_cap`, `ttft_ms`, `prefill_tok_s`, `decode_tok_s`, `graph_replays`, `vram_free_mib`, `vram_total_mib`).

## Measured GPU Results (AI Kit LLC Hardware Runs Only)

> **SKY Discipline & Cross-GPU Caveat**: Every figure below comes strictly from our own recorded hardware runs; structured summaries are published in [`benchmarks.json`](../benchmarks.json) and rendered in the [live demo](https://aikitllc.github.io/alien-candle-demo/). Do **not** compare raw `tok/s` across Tesla T4 (`sm_75`, `320 GB/s` GDDR6, `15 GiB` VRAM, Linux) and GeForce RTX 5080 (`sm_120`, `960 GB/s` GDDR7, `16 GiB` VRAM, Windows 11) or across different models and quantization formats.

### A. NVIDIA Tesla T4 (`sm_75`, 15,360 MiB VRAM / 14,912.7 MiB Usable, Linux Google Colab, Driver `580.82.07`, CUDA `13.0`, `nvcc V13.0.88`)

| Workload / Model | Config / Precision | Measured Result | Public Source |
| :--- | :--- | :--- | :--- |
| Multi-stream CUDA continuous batching | `T=1, C=16, B=8` vs `T=4, C=16, B=8` | `258.89 ms` (`9,888.5 tok/s`) -> `90.50 ms` (`28,288.6 tok/s`, `2.86x` speedup, TTFT p50 `3.446 ms`, ITL p50 `0.738 ms`, `0/0` leaks) | [Wave 35 Colab Run](https://colab.research.google.com/drive/10SMDquu3oG4cKcWzbPlQjfYN7dgIBUXt) |
| QLoRA NF4 / NF4-DQ & GPU fine-tuning | `8192x8192` VRAM + `512x512` 60-step LoRA | NF4 cos `0.995322`, NF4-DQ cos `0.995318`, fused LoRA max err `4.21e-07`, `cudaMemGetInfo` `256.00 -> 34.00 MiB` (`7.53x`), MSE `0.125606 -> 0.000000` (frozen base verified) | [Wave 35 Colab Run](https://colab.research.google.com/drive/10SMDquu3oG4cKcWzbPlQjfYN7dgIBUXt) |
| Speculative decoding on CUDA Graph | `K=4`, `64` tok, 16-layer + verify x300 | `0 diffs / 64 tokens`, `75.0%` acceptance, eager `12.602 ms` vs graph `9.995 ms` (`1.26x`), `B=4` auto-disable `0 diffs` | [Wave 35 Colab Run](https://colab.research.google.com/drive/10SMDquu3oG4cKcWzbPlQjfYN7dgIBUXt) |
| Linux CUDA HTTP loopback (serving shim) | `libac_cuda_serving.so` + `ac_cuda_http_worker`, `32` tok | `HTTP 200`, TTFT `0.204 ms`, `10,221.9 tok/s`, VRAM free `14,801.8 / 14,912.7 MiB` | [Wave 35 Colab Run](https://colab.research.google.com/drive/10SMDquu3oG4cKcWzbPlQjfYN7dgIBUXt) |
| `SmolLM2-135M-Instruct` (`libac_cuda.so`) | `FP16`, `p=64`, `n=128`, `reps=5` | `492.05 tok/s` decode, `17,131.17 tok/s` prefill, `132.41 GB/s` eff BW | [`benchmarks.json`](../benchmarks.json) |
| `SmolLM2-135M-Instruct` (`libac_cuda.so`) | `Q4_0` (`__dp4a`), `p=64`, `n=128`, `reps=5` | `662.58 tok/s` decode, `11,412.89 tok/s` prefill, `59.59 GB/s` eff BW | [`benchmarks.json`](../benchmarks.json) |
| `Llama-3.2-3B-Instruct` (`libac_cuda.so`) | `Q4_0` (`__dp4a`), `p=64`, `n=128`, `reps=5` | `103.37 tok/s` decode, `572.01 tok/s` prefill, `207.24 GB/s` eff BW | [`benchmarks.json`](../benchmarks.json) |
| `Qwen2.5-7B-Instruct` (`libac_cuda.so`) | `Q4_0` (`__dp4a`), `p=64`, `n=128`, `reps=5` | `51.38 tok/s` decode, `244.78 tok/s` prefill, `248.15 GB/s` eff BW | [`benchmarks.json`](../benchmarks.json) |
| `Meta-Llama-3.1-8B-Instruct` (`libac_cuda.so`) | `Q4_0` (`__dp4a`), `p=64`, `n=128`, `reps=5` | `49.80 tok/s` decode, `232.11 tok/s` prefill, `251.17 GB/s` eff BW | [`benchmarks.json`](../benchmarks.json) |
| `Qwen2.5-14B-Instruct` (`libac_cuda.so`) | `Q4_0` (`__dp4a`), `p=64`, `n=128`, `reps=5` | `26.44 tok/s` decode, `113.14 tok/s` prefill, `240.35 GB/s` eff BW | [`benchmarks.json`](../benchmarks.json) |
| `Qwen2.5-7B-Instruct-1M` long context (`libac_cuda.so`) | `Q4_0_ALL`, INT8 KV, `131,072` ctx | NIAH `8K` (`588.2 tok/s`) & `32K` (`311.1 tok/s`) passkey `ORCHID-7429` hit; `131K` prefill `105.6 tok/s`, decode `4.3 tok/s`, peak VRAM `11,924.9 / 14,912.7 MiB` | [`benchmarks.json`](../benchmarks.json) |

### B. NVIDIA GeForce RTX 5080 (`sm_120`, 16,303 MiB VRAM, `960 GB/s`, Windows 11 x64, Driver `621.47`, CUDA `12.8` / UMD `13.5`)

*Note: All RTX 5080 rows below were measured on Windows 11 x64 (`nvcc 12.8`, `sm_120`). Linux `sm_120` execution of `alien-candle-linux-x86_64-cuda.tar.gz` is compiled and cubin-verified, but remains **untested on a Linux RTX 5080/5090 host**.*

| Model | Format & Context | Measured Result | Public Source |
| :--- | :--- | :--- | :--- |
| `Qwen3-8B` | `Q8_0` (`8.71 GB`, single-stream decode) | `98 tok/s`, `853 GB/s` (`88.9%` peak BW), `0.05 s` TTFT | Recorded AI Kit LLC Windows RTX 5080 run |
| `Qwen3-4B-Instruct-2507` | `F16` (`8.04 GB`, single-stream decode) | `100 tok/s`, `802 GB/s` (`83.5%` peak BW), `0.02 s` warm TTFT (`0.349 s` warmup) | Recorded AI Kit LLC Windows RTX 5080 run |
| `Qwen3-8B` | `Q4_0` (`4.62 GB`, single-stream decode) | `166 tok/s`, `766 GB/s` (`79.8%` peak BW), `0.04 s` TTFT | Recorded AI Kit LLC Windows RTX 5080 run |
| `Qwen3-8B` long-prompt prefill | `Q4_0`, 1 output tok, `0/3` errors | `3,978 tok/s` (`5,345` tok, `1.34 s`), `2,479 tok/s` (`22,513` tok, `9.08 s`), `2,024 tok/s` (`31,985` tok, `15.80 s`) | Recorded AI Kit LLC Windows RTX 5080 run |
| `Qwen3-0.6B` GGUF (`patched`) | `Q4_0`, `ctx=4096` -> `32768`, 64-tok decode | `502.33` -> `182.51 tok/s` decode; TTFT `139.75 ms` -> `4,544.74 ms` | [`benchmarks.json`](../benchmarks.json) (`rtx5080_blackwell`) |
| `Qwen3-4B` GGUF (`patched`) | `Q4_0`, `ctx=4096` -> `32768`, 64-tok decode | `193.55` -> `108.71 tok/s` decode; TTFT `577.64 ms` -> `13,336.58 ms` | [`benchmarks.json`](../benchmarks.json) (`rtx5080_blackwell`) |
| `Qwen3-8B` GGUF (`patched`) | `Q4_0`, `ctx=4096` -> `32768`, 64-tok decode | `134.57` -> `86.10 tok/s` decode; TTFT `944.07 ms` -> `16,584.59 ms` | [`benchmarks.json`](../benchmarks.json) (`rtx5080_blackwell`) |
| `Qwen4-35B-A3B` Q2_K (experimental prefill) | `CUDA fast`, constrained offload (~2.5 GiB free VRAM), `128` -> `8192` tok | TTFT `1,189 ms` (`108 tok/s`) -> `3,061 ms` (`2,677 tok/s`); 1/4 varied-prompt greedy discrepancy open | [`benchmarks.json`](../benchmarks.json) (`rtx5080_blackwell`) |

## Known Limits & Untested Paths

1. **Platform scope**: This release archive targets Linux `x86_64` only. Linux `aarch64` CUDA and Windows CUDA DLL release archives are not shipped yet (**untested / unreleased**).
2. **Hardware coverage**: Only Tesla T4 (`sm_75`, Linux) and RTX 5080 (`sm_120`, Windows) have live measurements. `sm_80` (A100), `sm_86` (RTX 30xx), `sm_89` (L4 / RTX 40xx), `sm_90` (H100), `sm_120` on Linux, and `compute_120` PTX JIT are **compiled and fatbin-verified but untested on physical hardware**.
3. **Single-GPU serving**: One server process targets CUDA device `0`. Multi-GPU tensor or pipeline parallelism is not implemented in this package.
4. **Long-prompt prefill throughput**: At `16K`–`32K` prompt lengths, dense prefill (`2,024`–`2,479 tok/s` on RTX 5080 `Qwen3-8B Q4_0`) lags `llama.cpp` and Basalt; long-prefill kernel optimization is tracked separately.
5. **Bundled sample fixture**: `samples/mini_llama_q8.gguf` is a synthetic 2-layer, 64-vocab smoke fixture used strictly to verify end-to-end GPU loading, CUDA Graph decode, and HTTP wiring offline; use a real GGUF checkpoint for quality or throughput evaluation.
6. **Fail-closed guarantee**: The CUDA CLI and server never silently fall back to CPU or WASM when no NVIDIA GPU or driver is available.
7. **Experimental Qwen4 MoE prefill**: `ac_cuda_qwen4_*` is not exposed on the default HTTP server due to the open 1-of-4 top-1 discrepancy noted in [`benchmarks.json`](../benchmarks.json) (`rtx5080_blackwell`).

## Public Verification Artifacts in `AIKitLLC/alien-candle-demo`

| Artifact | Purpose |
| :--- | :--- |
| [`releases/alien-candle-linux-x86_64-cuda.tar.gz`](../releases/alien-candle-linux-x86_64-cuda.tar.gz) | Prebuilt Linux `x86_64` NVIDIA CUDA package (`v0.4.0-cuda`, `sm_75`–`sm_120` + `compute_120` PTX; attached to [GitHub Releases](https://github.com/AIKitLLC/alien-candle-demo/releases)) |
| [`releases/SHA256SUMS`](../releases/SHA256SUMS) | SHA-256 checksum manifest for all release archives |
| [`bench/repro/colab_cuda_release_verify.ipynb`](../bench/repro/colab_cuda_release_verify.ipynb) | Self-contained Google Colab Tesla T4 verification notebook ([Open in Colab](https://colab.research.google.com/github/AIKitLLC/alien-candle-demo/blob/main/bench/repro/colab_cuda_release_verify.ipynb)) |
| [`benchmarks.json`](../benchmarks.json) | Structured benchmark data rendered in the [live demo](https://aikitllc.github.io/alien-candle-demo/) |
