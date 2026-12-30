"""Recursive media discovery.

walks a folder tree and registers every audio/video file in the
database so discovered work survives across runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from .db import Database

MEDIA_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".webm", ".m4v",
    ".mp3", ".wav", ".aac", ".m4a", ".flac", ".ogg", ".opus",
}


def iter_media_files(root: os.PathLike | str) -> Iterator[Path]:
    """Yield media files under root, sorted for deterministic ordering."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix.lower() in MEDIA_EXTENSIONS:
                yield path


@dataclass
class CrawlStats:
    new: int = 0
    reset: int = 0
    unchanged: int = 0
    files: list[Path] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.files)


def crawl(
    db: Database,
    folder: os.PathLike | str,
    asr_model: str,
    translator: str,
    translator_model: Optional[str],
) -> CrawlStats:
    stats = CrawlStats()
    for path in iter_media_files(folder):
        resolved = str(path.resolve())
        stat = path.stat()
        outcome = db.upsert_video(
            resolved,
            size=stat.st_size,
            mtime=stat.st_mtime,
            asr_model=asr_model,
            translator=translator,
            translator_model=translator_model,
        )
        setattr(stats, outcome, getattr(stats, outcome) + 1)
        stats.files.append(path)
    return stats
