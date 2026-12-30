# kotobridge
## The problem

At the end of 2024 I started learning Japanese and needed listening practice. Anime was the obvious choice, except most anime doesn't use normal, day-to-day Japanese, and the shows aimed at younger viewers couldn't hold my interest.

Then I found **Crayon Shin-chan** on RedNote (Xiaohongshu), and it was love at first sight: a comedy about a chaotic five-year-old that's been airing since 1992, hugely popular across Asia, and full of exactly the everyday conversational Japanese I was looking for.

There was just one problem. It's not on any anime streaming platform, so I downloaded it and discovered there are no subtitles for it. No English, no Japanese, and certainly no Arabic. Over a thousand episodes of perfect listening-practice material, locked behind a language wall.

The obvious options all had deal-breakers:

- **Cloud transcription + translation APIs** work, but uploading hundreds of gigabytes of video gets expensive fast, and I'd rather not ship my media library to a third party.
- **One-off tools** can transcribe a single file, but pointing them at 1,000+ episodes turns into manual babysitting. Re-run after a crash and you're either redoing finished work or manually tracking what's left.
- **Whisper alone** gets you a Japanese transcript but a transcript isn't a translation, and line-by-line machine translation of Japanese subtitles is famously bad (more on why below).

So I built **kotobridge**: a small Python CLI that takes a media file or an entire folder and produces `.srt` subtitle files in Japanese, English, and Arabic. Everything runs locally on Apple Silicon.

Transcribe Japanese media and generate translated subtitle files.

📖 [How to Generate Subtitles for Any Japanese Media File Locally, for Free](https://medium.com/@ahmed.m.salah1995/how-to-generate-subtitles-for-any-japanese-media-file-locally-for-free-07d8d808aa99) — the story behind this project.

For every video/audio file, kotobridge produces:

- `<name>.ja.srt` — transcription (mlx-whisper on Apple Silicon)
- `<name>.en.srt` — English translation (local LLM via Ollama or mlx-lm)
- `<name>.ar.srt` — Arabic translation (same LLM)

Discovered files are tracked in a SQLite database at
`~/.kotobridge/kotobridge.db`, so re-running on a folder only picks up
new or unfinished work. Set `KOTOBRIDGE_DB` or pass `--db` to use a
different location.

## Setup

```bash
uv python install 3.11
uv venv --python 3.11
source .venv/bin/activate
uv sync
```

Translation backends:

- `--engine llamacpp` (default) — a running llama.cpp server with an
  OpenAI-compatible API (default `http://localhost:9931`, override with
  `--host`). The model id is auto-detected from `/v1/models`.
- `--engine ollama` — a running Ollama server with the model pulled,
  e.g. `ollama pull gemma3:4b`.
- `--engine mlx` — an mlx-lm model loaded on-device, e.g.
  `mlx-community/gemma-3-4b-it-4bit`.

## Usage

```bash
# single file -> ep01.ja.srt, ep01.en.srt, ep01.ar.srt
uv run koto translate "/path/to/ep01.mp4"

# folder: discover all media (recursively), then process the queue
uv run koto translate "/path/to/anime"

# or as separate steps
uv run koto crawl "/path/to/anime"
uv run koto resume

# inspect / maintain the job database
uv run koto status
uv run koto resume --retry-failed
uv run koto clear-db --yes
```

Options:

- `--engine llamacpp|ollama|mlx` — translator backend (default `llamacpp`)
- `--model <name>` — translator model (auto-detected for llamacpp)
- `--host <url>` — llamacpp base URL or ollama host
- `--asr-model <hf-repo>` — whisper model (default `mlx-community/whisper-large-v3-mlx`)
- `--targets en,ar` — target languages (default `en,ar`)
- `--glossary file` — `ja=term` lines for fixed name/term translations
- `--force` — regenerate .srt files that already exist
- `--retry-failed` — include previously failed jobs

## Development

```bash
uv run pytest
```
