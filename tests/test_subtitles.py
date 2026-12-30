from kotobridge.subtitles import (
    TranscriptSegment,
    filter_segments,
    format_timecode,
    read_srt,
    write_srt,
)


def test_format_timecode():
    assert format_timecode(0) == "00:00:00,000"
    assert format_timecode(3661.5) == "01:01:01,500"
    assert format_timecode(59.999) == "00:00:59,999"


def test_write_read_roundtrip(tmp_path):
    segments = [
        TranscriptSegment(0.0, 1.5, "こんにちは"),
        TranscriptSegment(2.0, 4.25, "さようなら"),
    ]
    path = tmp_path / "out.ja.srt"
    write_srt(segments, path)
    parsed = read_srt(path)
    assert len(parsed) == 2
    assert parsed[0].text == "こんにちは"
    assert parsed[0].start == 0.0
    assert parsed[0].end == 1.5
    assert parsed[1].end == 4.25


def test_read_srt_multiline_cue(tmp_path):
    path = tmp_path / "m.srt"
    path.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nline one\nline two\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\nsingle\n",
        encoding="utf-8",
    )
    parsed = read_srt(path)
    assert parsed[0].text == "line one line two"
    assert parsed[1].text == "single"


def _seg(text, start=0.0, end=1.0, **kw):
    d = {"text": text, "start": start, "end": end}
    d.update(kw)
    return d


def test_filter_segments_drops_junk():
    result = {
        "segments": [
            _seg("。", 0, 1),                          # punctuation only
            _seg("ok", 2, 1),                          # zero/negative length
            _seg("noise", 0, 1, no_speech_prob=0.9, avg_logprob=-2.0),
            _seg("repeat", 0, 1),
            _seg("repeat", 1, 2),
            _seg("repeat", 2, 3),                      # 3rd consecutive repeat
            _seg("real", 3, 4),
        ]
    }
    out = filter_segments(result)
    assert [s.text for s in out] == ["repeat", "repeat", "real"]


def test_filter_segments_prefers_word_timings():
    result = {
        "segments": [
            _seg(
                "hello",
                0.0,
                5.0,
                words=[{"start": 0.5, "end": 1.0}, {"start": 1.0, "end": 2.0}],
            )
        ]
    }
    out = filter_segments(result)
    assert (out[0].start, out[0].end) == (0.5, 2.0)
