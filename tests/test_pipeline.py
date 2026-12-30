from pathlib import Path

import pytest

from kotobridge import db as db_module
from kotobridge.db import Database
from kotobridge.pipeline import Pipeline, artifact_paths
from kotobridge.subtitles import TranscriptSegment, read_srt


class FakeASR:
    model = "fake-asr"

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def transcribe(self, path):
        self.calls += 1
        if self.fail:
            raise RuntimeError("asr exploded")
        return {
            "segments": [
                {"text": "こんにちは", "start": 0.0, "end": 1.0},
                {"text": "世界", "start": 1.0, "end": 2.0},
            ]
        }


class FakeTranslator:
    engine_name = "fake"
    model = "fake-1b"

    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.calls = []

    def translate(self, texts, source_lang, target_lang):
        self.calls.append(target_lang)
        if self.fail_on == target_lang:
            raise RuntimeError(f"{target_lang} exploded")
        return [f"[{target_lang}] {t}" for t in texts]


@pytest.fixture
def media(tmp_path):
    f = tmp_path / "ep01.mp4"
    f.write_bytes(b"fake video")
    return f


def _pipeline(db, **kw):
    kw.setdefault("asr", FakeASR())
    kw.setdefault("translator", FakeTranslator())
    return Pipeline(db=db, **kw)


def test_artifact_paths_multi_dot():
    paths = artifact_paths("/v/movie.v2.mp4", "ja", ("en", "ar"))
    assert paths["ja"].name == "movie.v2.ja.srt"
    assert paths["ar"].name == "movie.v2.ar.srt"


def test_process_creates_three_srts(tmp_path, media):
    db = Database(tmp_path / "t.db")
    pipe = _pipeline(db)
    assert pipe.process_path(str(media))
    base = media.with_suffix("")
    ja = read_srt(media.parent / f"{media.stem}.ja.srt")
    en = read_srt(media.parent / f"{media.stem}.en.srt")
    ar = read_srt(media.parent / f"{media.stem}.ar.srt")
    assert [s.text for s in ja] == ["こんにちは", "世界"]
    assert en[0].text == "[en] こんにちは"
    assert ar[1].text == "[ar] 世界"
    row = db.get_by_path(str(media.resolve()))
    assert row["status"] == db_module.STATUS_COMPLETED
    db.close()


def test_rerun_skips_existing(tmp_path, media):
    db = Database(tmp_path / "t.db")
    asr, tr = FakeASR(), FakeTranslator()
    pipe = Pipeline(db=db, asr=asr, translator=tr)
    pipe.process_path(str(media))
    assert asr.calls == 1 and tr.calls == ["en", "ar"]

    pipe.process_path(str(media))  # second run: nothing to redo
    assert asr.calls == 1 and tr.calls == ["en", "ar"]
    db.close()


def test_partial_resume_only_missing_target(tmp_path, media):
    db = Database(tmp_path / "t.db")
    tr = FakeTranslator(fail_on="ar")
    pipe = Pipeline(db=db, asr=FakeASR(), translator=tr)
    assert not pipe.process_path(str(media))  # ar failed

    # fix translator, rerun — ja/en artifacts skipped, only ar retried
    tr2 = FakeTranslator()
    asr2 = FakeASR()
    pipe2 = Pipeline(db=db, asr=asr2, translator=tr2)
    assert pipe2.process_path(str(media))
    assert asr2.calls == 0
    assert tr2.calls == ["ar"]
    db.close()


def test_transcribe_failure_marks_failed(tmp_path, media):
    db = Database(tmp_path / "t.db")
    pipe = Pipeline(db=db, asr=FakeASR(fail=True), translator=FakeTranslator())
    assert not pipe.process_path(str(media))
    row = db.get_by_path(str(media.resolve()))
    assert row["status"] == db_module.STATUS_FAILED
    assert "asr exploded" in row["error"]
    db.close()
