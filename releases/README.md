# alien-candle platform packages

These archives are the runnable builds for the public demo: browser, Node.js, Linux x86_64, Linux aarch64, macOS Apple Silicon, and an optional Apple MLX runtime for macOS Apple Silicon.

The Apple MLX runtime (`alien-candle-mlx-darwin-arm64.tar.gz`) wraps upstream `mlx_lm generate` / `mlx_lm server`. It requires macOS 15+ on Apple Silicon and Python 3.11+. Extract it, run `./alien-candle-mlx install` once (creates a local `.venv` from pinned requirements: `mlx==0.33.0`, `mlx-metal==0.33.0`, `mlx-lm==0.32.2`), then `./alien-candle-mlx doctor`, `./alien-candle-mlx selftest`, or `./alien-candle-mlx serve --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --port 8080`. Model weights download from Hugging Face on first use; the archive does not bundle wheels or weights.

Verify:

```bash
sha256sum -c SHA256SUMS
```

See the Downloads tab on the live demo for per-platform run commands.
