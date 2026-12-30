"""Subtitle segment model, whisper-result filtering, and SRT I/O."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


def filter_segments(result: dict) -> list[TranscriptSegment]:
    """Turn a whisper-style result dict into clean segments.

    Drops empty cues, low-confidence non-speech, zero-length timings,
    and consecutive hallucination repeats. Prefers word-level timings
    when available.
    """
    segments: list[TranscriptSegment] = []
    repeat_count = 0
    prev_text = None
    for segment in result.get("segments", []):
        text = str(segment["text"]).strip()
        if float(segment["end"]) <= float(segment["start"]):
            continue
        if not text or text.strip("!！。,.、?？ ") == "":
            continue
        if (
            segment.get("no_speech_prob", 0) > 0.6
            and segment.get("avg_logprob", 0) < -1.0
        ):
            continue
        if text == prev_text:
            repeat_count += 1
            if repeat_count >= 2:
                continue
        else:
            repeat_count = 0
            prev_text = text
        words = segment.get("words") or []
        start = float(words[0]["start"]) if words else float(segment["start"])
        end = float(words[-1]["end"]) if words else float(segment["end"])
        segments.append(TranscriptSegment(start=start, end=end, text=text))
    return segments


def format_timecode(seconds: float) -> str:
    ms = round(seconds * 1000)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _parse_timecode(tc: str) -> float:
    h, m, rest = tc.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


_CUE_RE = re.compile(
    r"\d+\s*\n"
    r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})[^\n]*\n"
    r"(.*?)(?=\n\s*\n|\s*\Z)",
    re.S,
)


def read_srt(path: os.PathLike | str) -> list[TranscriptSegment]:
    """Parse an SRT file back into segments (multi-line cues are joined)."""
    text = Path(path).read_text(encoding="utf-8-sig")
    segments = []
    for m in _CUE_RE.finditer(text):
        cue_text = " ".join(
            line.strip() for line in m.group(3).strip().splitlines() if line.strip()
        )
        segments.append(
            TranscriptSegment(
                start=_parse_timecode(m.group(1)),
                end=_parse_timecode(m.group(2)),
                text=cue_text,
            )
        )
    return segments


def write_srt(segments: Iterable[TranscriptSegment], path: os.PathLike | str):
    path = Path(path)
    with path.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            f.write(
                f"{i}\n{format_timecode(seg.start)} --> "
                f"{format_timecode(seg.end)}\n{seg.text}\n\n"
            )
