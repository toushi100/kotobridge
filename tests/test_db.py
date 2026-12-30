import pytest

from kotobridge.db import (
    STATUS_COMPLETED,
    STATUS_DISCOVERED,
    STATUS_FAILED,
    STATUS_TRANSCRIBED,
    Database,
)


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


def _upsert(db, path="/v/a.mp4", size=100, mtime=1.0):
    return db.upsert_video(path, size, mtime, "m", "ollama", "gemma3:4b")


def test_upsert_new_reset_unchanged(db):
    assert _upsert(db) == "new"
    assert _upsert(db) == "unchanged"
    assert _upsert(db, size=200) == "reset"
    assert _upsert(db, mtime=2.0) == "reset"


def test_pending_excludes_completed_and_failed(db):
    _upsert(db, "/v/a.mp4")
    _upsert(db, "/v/b.mp4")
    _upsert(db, "/v/c.mp4")
    rows = {r["file_path"]: r["id"] for r in db.query("SELECT * FROM videos")}
    db.mark(rows["/v/b.mp4"], STATUS_COMPLETED)
    db.mark_failed(rows["/v/c.mp4"], "boom")

    pending = db.pending()
    assert [r["file_path"] for r in pending] == ["/v/a.mp4"]

    pending_retry = db.pending(retry_failed=True)
    assert {r["file_path"] for r in pending_retry} == {"/v/a.mp4", "/v/c.mp4"}


def test_transcribed_stays_pending(db):
    _upsert(db, "/v/a.mp4")
    row = db.get_by_path("/v/a.mp4")
    db.mark(row["id"], STATUS_TRANSCRIBED)
    assert len(db.pending()) == 1


def test_counts_and_clear(db):
    _upsert(db, "/v/a.mp4")
    _upsert(db, "/v/b.mp4")
    counts = db.counts()
    assert counts["discovered"] == 2
    db.clear()
    assert db.counts()["discovered"] == 0
