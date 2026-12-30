import pytest

from kotobridge.translators import (
    _LlmBatchTranslator,
    get_translator,
    load_glossary,
)


class FakeTranslator(_LlmBatchTranslator):
    """Scripted backend: returns canned responses in order."""

    def __init__(self, responses, glossary=None):
        super().__init__(glossary)
        self.responses = list(responses)
        self.calls = []

    def _complete(self, system, user):
        self.calls.append((system, user))
        return self.responses.pop(0) if self.responses else ""


def test_parse_numbered_lines():
    t = FakeTranslator(["1. one\n2. two\n3. three"])
    out = t.translate(["a", "b", "c"], "ja", "en")
    assert out == ["one", "two", "three"]


def test_parse_arabic_indic_digits():
    t = FakeTranslator(["١. one\n٢) two\n٣. three"])
    out = t.translate(["a", "b", "c"], "ja", "ar")
    assert out == ["one", "two", "three"]


def test_bad_batch_falls_back_per_line():
    t = FakeTranslator([
        "garbage response",      # batch fails to parse
        "1. uno",                # per-line fallbacks
        "1. dos",
        "1. tres",
    ])
    out = t.translate(["a", "b", "c"], "ja", "en")
    assert out == ["uno", "dos", "tres"]
    assert len(t.calls) == 4


def test_context_lines_included_not_numbered():
    from kotobridge import translators

    old = translators.BATCH_SIZE
    translators.BATCH_SIZE = 2
    try:
        t = FakeTranslator(["1. x\n2. y", "1. z\n2. w"])
        t.translate(["a", "b", "c", "d"], "ja", "en")
        _, second_user = t.calls[1]
        assert "Context (reference only" in second_user
        assert "- a" in second_user and "- b" in second_user
    finally:
        translators.BATCH_SIZE = old


def test_glossary_in_system_prompt(tmp_path):
    g = tmp_path / "g.txt"
    g.write_text("# comment\n\nルフィ = Luffy\n", encoding="utf-8")
    terms = load_glossary(str(g))
    assert terms == {"ルフィ": "Luffy"}
    t = FakeTranslator(["1. x"], glossary=terms)
    t.translate(["a"], "ja", "en")
    system, _ = t.calls[0]
    assert "ルフィ = Luffy" in system


def test_arabic_note_in_prompt():
    t = FakeTranslator(["1. x"])
    t.translate(["a"], "ja", "ar")
    system, _ = t.calls[0]
    assert "Modern Standard Arabic" in system


def test_unknown_translator():
    with pytest.raises(ValueError, match="Unknown translator"):
        get_translator("deepl")


def test_llamacpp_aliases_and_model():
    from kotobridge.translators import LlamaCppTranslator

    t = get_translator("llamacpp", model="some-model")
    assert isinstance(t, LlamaCppTranslator)
    assert t.model == "some-model"  # explicit model skips /v1/models detection
    t2 = get_translator("llama", model="x")  # alias
    assert isinstance(t2, LlamaCppTranslator)
    t3 = get_translator("llamacpp", model="x", host="http://example:8080")
    assert t3.base_url == "http://example:8080"
