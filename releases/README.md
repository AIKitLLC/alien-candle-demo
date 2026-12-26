# alien-candle platform packages

These archives are the runnable builds for the public demo: browser, Node.js, Linux x86_64, Linux aarch64, macOS Apple Silicon, and an optional Apple MLX runtime for macOS Apple Silicon.

The Apple MLX runtime (`alien-candle-mlx-darwin-arm64.tar.gz`) wraps upstream `mlx_lm generate` / `mlx_lm server`. It requires macOS 15+ on Apple Silicon and Python 3.11+. Extract it, run `./alien-candle-mlx install` once (creates a local `.venv` from pinned requirements: `mlx==0.33.0`, `mlx-metal==0.33.0`, `mlx-lm==0.32.2`), then `./alien-candle-mlx doctor`, `./alien-candle-mlx selftest`, or `./alien-candle-mlx serve --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --port 8080`. Model weights download from Hugging Face on first use; the archive does not bundle weights or wheels.

Import new model files and use them by alias: `./alien-candle-mlx models import /path/to/my-mlx-model --name my-model` (or a Hugging Face repo id such as `mlx-community/Qwen2.5-0.5B-Instruct-4bit`), `./alien-candle-mlx models list`, then `./alien-candle-mlx generate --model my-model --prompt "Hello"`. The registry is `~/.alien-candle-mlx` (`ALIEN_CANDLE_MLX_HOME` overrides). `./alien-candle-mlx mcp` exposes the runtime over MCP stdio with `runtime_info`, `list_models`, `import_model`, `generate`, `chat`, `remove_model`. Local imports are linked by default (`--copy` copies into the store; `--delete-files` only deletes managed copies); GGUF is rejected and must be converted to MLX format first.

Verify:

```bash
sha256sum -c SHA256SUMS
```

See the Downloads tab on the live demo for per-platform run commands.
