# kotobridge

## Setup with uv

```bash
uv python install 3.13
uv venv --python 3.13
source .venv/bin/activate
uv sync
```

Python 3.14 is not supported because the Whisper/vLLM dependency stack does
not yet provide compatible `llvmlite` wheels. Kotobridge uses Qwen's
Transformers backend by default, so `vllm` is not required. To install the
optional vLLM backend on a compatible CUDA/Python setup, run:

```bash
uv sync --extra qwen-vllm
```

Run:

```bash
uv run koto --help
uv run koto translate "/path/to/audio.mp3"
```

The default model is `qwen-asr`, which detects language automatically and
writes a `.ja.srt` file next to the input. To use Qwen's vLLM backend after
installing the extra, pass `--model qwen-asr-vllm`; other backends can be
selected explicitly, for example `--model faster-whisper`.
