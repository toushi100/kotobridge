"""Per-file pipeline: transcribe -> write ja.srt -> translate -> write <lang>.srt.

Idempotent by design: each stage checks whether its artifact already
exists on disk, so interrupted runs resume exactly where they stopped
and completed work is never redone.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Optional

from . import db as db_module
from .asr import WhisperASR
from .subtitles import (
    TranscriptSegment,
    filter_segments,
    read_srt,
    write_srt,
)
from .translators import Translator

DEFAULT_TARGETS = ("en", "ar")


def artifact_paths(file_path: str, source_lang: str, targets: Iterable[str]) -> dict[str, Path]:
    base = file_path.rsplit(".", 1)[0]
    return {
        lang: Path(f"{base}.{lang}.srt")
        for lang in (source_lang, *targets)
    }


class Pipeline:
    def __init__(
        self,
        db: db_module.Database,
        asr: WhisperASR,
        translator: Translator,
        targets: Iterable[str] = DEFAULT_TARGETS,
        source_lang: str = "ja",
        force: bool = False,
    ):
        self.db = db
        self.asr = asr
        self.translator = translator
        self.targets = tuple(targets)
        self.source_lang = source_lang
        self.force = force

    def process(self, video: sqlite3.Row) -> bool:
        """Run a video row through the pipeline. Returns True on completion."""
        video_id = video["id"]
        file_path = video["file_path"]
        paths = artifact_paths(file_path, self.source_lang, self.targets)
        src_srt = paths[self.source_lang]

        segments = self._transcribe_stage(video_id, file_path, src_srt)
        if segments is None:
            return False  # transcription failed; status already recorded

        self._translate_stage(video_id, segments, paths)

        if all(p.exists() for p in paths.values()):
            self.db.mark(video_id, db_module.STATUS_COMPLETED)
            return True
        return False

    def process_path(self, file_path: str) -> bool:
        """Ensure a single file is registered, then process it."""
        path = Path(file_path).resolve()
        stat = path.stat()
        row = self.db.get_by_path(str(path))
        if row is None:
            self.db.upsert_video(
                str(path),
                size=stat.st_size,
                mtime=stat.st_mtime,
                asr_model=self.asr.model,
                translator=getattr(self.translator, "engine_name", "unknown"),
                translator_model=getattr(self.translator, "model", None),
            )
            row = self.db.get_by_path(str(path))
        return self.process(row)

    def _transcribe_stage(
        self, video_id: int, file_path: str, src_srt: Path
    ) -> Optional[list[TranscriptSegment]]:
        if src_srt.exists() and not self.force:
            print(f"  [skip] {src_srt.name} already exists")
            return read_srt(src_srt)

        try:
            print(f"  [transcribe] {Path(file_path).name}")
            result = self.asr.transcribe(file_path)
            segments = filter_segments(result)
        except Exception as e:
            self.db.mark_failed(video_id, f"transcribe: {e}")
            print(f"  [error] transcription failed: {e}")
            return None

        write_srt(segments, src_srt)
        self.db.mark(video_id, db_module.STATUS_TRANSCRIBED)
        print(f"  [wrote] {src_srt.name} ({len(segments)} cues)")
        return segments

    def _translate_stage(
        self, video_id: int, segments: list[TranscriptSegment], paths: dict[str, Path]
    ):
        texts = [s.text for s in segments]
        for lang in self.targets:
            out_path = paths[lang]
            if out_path.exists() and not self.force:
                print(f"  [skip] {out_path.name} already exists")
                continue
            try:
                print(f"  [translate:{lang}] {len(texts)} cues")
                translated = self.translator.translate(
                    texts, self.source_lang, lang
                )
            except Exception as e:
                # Stay at 'transcribed' so resume retries only this target.
                self.db.execute(
                    "UPDATE videos SET error = ?, updated_at = datetime('now') WHERE id = ?",
                    (f"translate:{lang}: {e}", video_id),
                )
                print(f"  [error] {lang} translation failed: {e}")
                return

            if len(translated) != len(texts):
                self.db.execute(
                    "UPDATE videos SET error = ?, updated_at = datetime('now') WHERE id = ?",
                    (
                        f"translate:{lang}: got {len(translated)} lines "
                        f"for {len(texts)} cues",
                        video_id,
                    ),
                )
                print(f"  [error] {lang}: cue count mismatch, retrying later")
                return

            write_srt(
                [
                    TranscriptSegment(start=s.start, end=s.end, text=t)
                    for s, t in zip(segments, translated)
                ],
                out_path,
            )
            print(f"  [wrote] {out_path.name}")
