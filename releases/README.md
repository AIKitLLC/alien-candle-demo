# alien-candle platform packages

These archives are the runnable builds for the public demo: browser, Node.js, Linux x86_64, Linux aarch64, macOS Apple Silicon, and an optional Apple MLX runtime for macOS Apple Silicon.

The Apple MLX runtime (`alien-candle-mlx-darwin-arm64.tar.gz`) includes the native Swift executable, Metal shaders and Rul adapter for macOS 15+ on Apple Silicon. Extract the entire archive and keep the libraries and bundles together. Run `./alien-candle-mlx selftest --json` offline, then `./alien-candle-mlx generate --prompt "Hello"` or `./alien-candle-mlx serve --port 8080`. No Python installation is needed. The executable is ad hoc signed and has not been notarized by Apple. The example weights download from Hugging Face on first use.

Import new model files and use them by alias: `./alien-candle-mlx models import /path/to/my-mlx-model --name my-model` (or a Hugging Face repo id such as `mlx-community/Qwen2.5-0.5B-Instruct-4bit`), `./alien-candle-mlx models list`, then `./alien-candle-mlx generate --model my-model --prompt "Hello"`. The registry is `~/.alien-candle-mlx` (`ALIEN_CANDLE_MLX_HOME` overrides). `./alien-candle-mlx mcp` exposes the runtime over MCP stdio with `runtime_info`, `list_models`, `import_model`, `generate`, `chat`, `remove_model`. Local imports are linked by default (`--copy` copies into the store; `--delete-files` only deletes managed copies); GGUF is rejected and must be converted to MLX format first.

Verify all six archives from the releases directory. On macOS, use `shasum -a 256 -c SHA256SUMS`.

```bash
sha256sum -c SHA256SUMS
```

See the Downloads tab on the live demo for per-platform run commands.
