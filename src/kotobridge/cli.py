"""koto — Japanese media transcription and subtitle translation.

Commands:
  koto translate <file|folder>   transcribe + translate, or crawl + resume for folders
  koto crawl <folder>            discover media files into the job database
  koto resume                    process pending files
  koto status                    show job counts by stage
  koto clear-db                  wipe the job database
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import typer

from .asr import DEFAULT_MODEL, WhisperASR
from .crawler import crawl as crawl_folder
from .db import Database
from .pipeline import DEFAULT_TARGETS, Pipeline
from .translators import TRANSLATORS, get_translator, load_glossary

app = typer.Typer(help="Transcribe Japanese media and translate subtitles.")


def _build_pipeline(
    db: Database,
    engine: str,
    model: Optional[str],
    host: Optional[str],
    glossary_path: Optional[str],
    targets: tuple[str, ...],
    asr_model: str,
    source_lang: str,
    force: bool,
) -> Pipeline:
    terms = load_glossary(glossary_path) if glossary_path else None
    translator = get_translator(engine, model, terms, host=host)
    return Pipeline(
        db=db,
        asr=WhisperASR(model=asr_model, language=source_lang),
        translator=translator,
        targets=targets,
        source_lang=source_lang,
        force=force,
    )


def _parse_targets(targets: str) -> tuple[str, ...]:
    return tuple(t.strip() for t in targets.split(",") if t.strip())


@app.command()
def translate(
    path: str = typer.Argument(..., help="Media file or folder to process"),
    engine: str = typer.Option("llamacpp", help=f"Translation engine: {', '.join(TRANSLATORS)}"),
    model: str = typer.Option(None, help="Translator model (ollama tag, HF repo, or llama.cpp model id)"),
    host: str = typer.Option(None, help="Server URL (llamacpp base URL or ollama host)"),
    glossary: str = typer.Option(None, help="Glossary file (src=tgt lines) for fixed terms"),
    targets: str = typer.Option(",".join(DEFAULT_TARGETS), help="Comma-separated target languages"),
    asr_model: str = typer.Option(DEFAULT_MODEL, help="mlx-whisper model (HF repo)"),
    source_lang: str = typer.Option("ja", help="Source language of the audio"),
    force: bool = typer.Option(False, "--force", help="Regenerate existing .srt files"),
    retry_failed: bool = typer.Option(False, "--retry-failed", help="Reprocess failed jobs"),
    db_path: str = typer.Option(None, "--db", help="Override the job database path"),
):
    """Transcribe a file to <name>.ja.srt and translate to <name>.en/.ar.srt.

    If PATH is a folder, all media inside is discovered into the job
    database and the pending queue is processed — reruns skip finished
    work automatically.
    """
    db = Database(db_path)
    try:
        if os.path.isdir(path):
            stats = crawl_folder(
                db, path, asr_model, engine, model
            )
            typer.echo(
                f"Discovered {stats.total} files "
                f"({stats.new} new, {stats.reset} changed, {stats.unchanged} known)"
            )
            _resume(db, engine, model, host, glossary, targets, asr_model,
                    source_lang, force, retry_failed, limit=None)
        else:
            pipeline = _build_pipeline(
                db, engine, model, host, glossary, _parse_targets(targets),
                asr_model, source_lang, force,
            )
            start = time.time()
            ok = pipeline.process_path(path)
            elapsed = time.time() - start
            typer.echo(
                f"{'Done' if ok else 'Incomplete'} in {elapsed:.1f}s"
            )
            if not ok:
                raise typer.Exit(code=1)
    finally:
        db.close()


@app.command()
def crawl(
    folder: str = typer.Argument(..., help="Folder to scan recursively"),
    engine: str = typer.Option("llamacpp", help=f"Translation engine: {', '.join(TRANSLATORS)}"),
    model: str = typer.Option(None, help="Translator model (ollama tag, HF repo, or llama.cpp model id)"),
    asr_model: str = typer.Option(DEFAULT_MODEL, help="mlx-whisper model (HF repo)"),
    db_path: str = typer.Option(None, "--db", help="Override the job database path"),
):
    """Discover media files under FOLDER and register them as pending jobs."""
    if not os.path.isdir(folder):
        typer.echo(f"Not a folder: {folder}")
        raise typer.Exit(code=1)
    db = Database(db_path)
    try:
        stats = crawl_folder(db, folder, asr_model, engine, model)
        typer.echo(
            f"Found {stats.total} media files: "
            f"{stats.new} new, {stats.reset} changed, {stats.unchanged} already tracked"
        )
    finally:
        db.close()


@app.command()
def resume(
    engine: str = typer.Option("llamacpp", help=f"Translation engine: {', '.join(TRANSLATORS)}"),
    model: str = typer.Option(None, help="Translator model (ollama tag, HF repo, or llama.cpp model id)"),
    host: str = typer.Option(None, help="Server URL (llamacpp base URL or ollama host)"),
    glossary: str = typer.Option(None, help="Glossary file (src=tgt lines) for fixed terms"),
    targets: str = typer.Option(",".join(DEFAULT_TARGETS), help="Comma-separated target languages"),
    asr_model: str = typer.Option(DEFAULT_MODEL, help="mlx-whisper model (HF repo)"),
    source_lang: str = typer.Option("ja", help="Source language of the audio"),
    force: bool = typer.Option(False, "--force", help="Regenerate existing .srt files"),
    retry_failed: bool = typer.Option(False, "--retry-failed", help="Reprocess failed jobs"),
    limit: int = typer.Option(None, "--limit", help="Process at most N files"),
    db_path: str = typer.Option(None, "--db", help="Override the job database path"),
):
    """Process all pending files in the job database."""
    db = Database(db_path)
    try:
        _resume(db, engine, model, host, glossary, targets, asr_model,
                source_lang, force, retry_failed, limit)
    finally:
        db.close()


def _resume(
    db: Database,
    engine: str,
    model: Optional[str],
    host: Optional[str],
    glossary: Optional[str],
    targets: str,
    asr_model: str,
    source_lang: str,
    force: bool,
    retry_failed: bool,
    limit: Optional[int],
):
    videos = db.pending(retry_failed=retry_failed, limit=limit)
    if not videos:
        typer.echo("Nothing to do — no pending files.")
        return
    typer.echo(f"Processing {len(videos)} file(s)")
    pipeline = _build_pipeline(
        db, engine, model, host, glossary, _parse_targets(targets),
        asr_model, source_lang, force,
    )
    done = 0
    for i, video in enumerate(videos, start=1):
        typer.echo(f"[{i}/{len(videos)}] {video['file_path']}")
        if pipeline.process(video):
            done += 1
    typer.echo(f"Finished: {done}/{len(videos)} completed")


@app.command()
def status(
    db_path: str = typer.Option(None, "--db", help="Override the job database path"),
):
    """Show job counts by pipeline stage."""
    db = Database(db_path)
    try:
        counts = db.counts()
        for name, n in counts.items():
            typer.echo(f"{name:12} {n}")
    finally:
        db.close()


@app.command()
def clear_db(
    yes: bool = typer.Option(False, "--yes", help="Skip confirmation"),
    db_path: str = typer.Option(None, "--db", help="Override the job database path"),
):
    """Delete every tracked job. Generated .srt files are not touched."""
    if not yes and not typer.confirm("Remove all tracked files from the database?"):
        raise typer.Abort()
    db = Database(db_path)
    try:
        db.clear()
        typer.echo("Database cleared")
    finally:
        db.close()


if __name__ == "__main__":
    app()
