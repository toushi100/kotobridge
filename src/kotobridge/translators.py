"""LLM subtitle translation backends (ollama, mlx-lm).

Translates cue text in batches so the model sees surrounding dialogue —
critical for Japanese, which drops subjects and pronouns. Each batch
response is strictly parsed as numbered lines; on a malformed response
the batch falls back to per-line translation.
"""

from __future__ import annotations

import re
from typing import Optional, Protocol

BATCH_SIZE = 10
CONTEXT_LINES = 6

_LANG_NAMES = {
    "ja": "Japanese",
    "en": "English",
    "ar": "Arabic",
}

_LANG_NOTES = {
    "ar": "Write in Modern Standard Arabic suitable for subtitles.",
}

_SYSTEM_PROMPT = (
    "You are a professional anime subtitle translator translating {source} to {target}.\n"
    "Rules:\n"
    "- Output exactly one translated line per input line, in the same order.\n"
    "- Format each line as '<n>. <translation>' using the input's numbering.\n"
    "- Lines may be sentence fragments split mid-sentence — translate the meaning, "
    "do not complete the fragment.\n"
    "- Resolve dropped subjects and pronouns using the context lines provided.\n"
    "- Context lines are reference only — never translate or repeat them.\n"
    "- Keep character names as-is; adapt honorifics naturally to English tone.\n"
    "- Use natural conversational register appropriate for the target language.\n"
    "- No commentary or explanations."
)

# Accepts both ASCII and Arabic-Indic digits (١٢٣) in numbered output.
_LINE_RE = re.compile(r"^\s*[\d٠-٩]+\s*[.)]\s*(.*)$")


def _lang(code: str) -> str:
    return _LANG_NAMES.get(code, code)


def load_glossary(path: str) -> dict:
    """Load a 'source=target' glossary, ignoring blanks and # comments."""
    pairs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            src, tgt = line.split("=", 1)
            pairs[src.strip()] = tgt.strip()
    return pairs


class Translator(Protocol):
    """Text-to-text translation engine.

    translate() must return exactly len(texts) strings — output cue i
    pairs with input cue i, preserving timestamps in the caller.
    """

    def translate(
        self, texts: list[str], source_lang: str, target_lang: str
    ) -> list[str]:
        ...


class _LlmBatchTranslator:
    def __init__(self, glossary: Optional[dict] = None):
        self.glossary = glossary or {}

    def _system_prompt(self, source_lang: str, target_lang: str) -> str:
        prompt = _SYSTEM_PROMPT.format(
            source=_lang(source_lang), target=_lang(target_lang)
        )
        if target_lang in _LANG_NOTES:
            prompt += f"\n- {_LANG_NOTES[target_lang]}"
        if self.glossary:
            terms = "\n".join(f"  {s} = {t}" for s, t in self.glossary.items())
            prompt += f"\n- Use these fixed translations for names and terms:\n{terms}"
        return prompt

    def translate(
        self, texts: list[str], source_lang: str, target_lang: str
    ) -> list[str]:
        out = []
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            context = texts[max(0, i - CONTEXT_LINES) : i]
            translated = self._translate_batch(batch, context, source_lang, target_lang)
            if translated is None:
                translated = [
                    self._translate_one(t, source_lang, target_lang) for t in batch
                ]
            out.extend(translated)
        return out

    def _translate_batch(
        self,
        batch: list[str],
        context: list[str],
        source_lang: str,
        target_lang: str,
    ) -> Optional[list[str]]:
        system = self._system_prompt(source_lang, target_lang)
        parts = []
        if context:
            parts.append(
                "Context (reference only, do not translate):\n"
                + "\n".join(f"- {t}" for t in context)
            )
        parts.append(
            "Translate:\n"
            + "\n".join(f"{i}. {t}" for i, t in enumerate(batch, start=1))
        )
        response = self._complete(system, "\n\n".join(parts))
        return self._parse(response, len(batch))

    def _translate_one(self, text: str, source_lang: str, target_lang: str) -> str:
        system = self._system_prompt(source_lang, target_lang)
        response = self._complete(system, f"Translate:\n1. {text}")
        first = next((l for l in response.splitlines() if l.strip()), "")
        m = _LINE_RE.match(first)
        return (m.group(1) if m else first).strip()

    def _parse(self, output: str, expected: int) -> Optional[list[str]]:
        lines = [
            m.group(1).strip()
            for raw in output.strip().splitlines()
            if (m := _LINE_RE.match(raw))
        ]
        return lines if len(lines) == expected else None

    def _complete(self, system: str, user: str) -> str:
        raise NotImplementedError


class OllamaTranslator(_LlmBatchTranslator):
    """Local LLM translation via a running Ollama server."""

    engine_name = "ollama"

    def __init__(
        self,
        model: str = "gemma3:4b",
        host: Optional[str] = None,
        glossary: Optional[dict] = None,
    ):
        super().__init__(glossary)
        from ollama import Client

        self.client = Client(host=host) if host else Client()
        self.model = model

    def _complete(self, system: str, user: str) -> str:
        resp = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options={"temperature": 0.2},
        )
        return resp.message.content


class MlxLmTranslator(_LlmBatchTranslator):
    """On-device LLM translation via mlx-lm on Apple Silicon."""

    engine_name = "mlx"

    def __init__(
        self,
        model: str = "mlx-community/gemma-3-4b-it-4bit",
        glossary: Optional[dict] = None,
    ):
        super().__init__(glossary)
        from mlx_lm import generate, load

        print(f"Loading model: {model}")
        self._generate = generate
        self.model, self.tokenizer = load(model)

    def _complete(self, system: str, user: str) -> str:
        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        return self._generate(
            self.model, self.tokenizer, prompt=prompt, max_tokens=2048
        )


class LlamaCppTranslator(_LlmBatchTranslator):
    """Translation via a llama.cpp server's OpenAI-compatible endpoint.

    Works with llama-server / llama-swap (and any other server exposing
    POST /v1/chat/completions). The model id is auto-detected from
    GET /v1/models when not given. Thinking-mode output is disabled via
    chat_template_kwargs so reasoning tokens don't consume max_tokens.
    """

    engine_name = "llamacpp"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: str = "http://localhost:9931",
        glossary: Optional[dict] = None,
    ):
        super().__init__(glossary)
        import httpx

        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=httpx.Timeout(600.0, connect=10.0))
        self.model = model or self._detect_model()

    def _detect_model(self) -> str:
        models = self.client.get(f"{self.base_url}/v1/models").json()["data"]
        if not models:
            raise RuntimeError(f"No models loaded on {self.base_url}")
        model = models[0]["id"]
        print(f"Using llama.cpp model: {model}")
        return model

    def _complete(self, system: str, user: str) -> str:
        resp = self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.2,
                "max_tokens": 4096,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"] or ""


TRANSLATORS = ("ollama", "mlx", "llamacpp")

_ALIASES = {"llama": "llamacpp", "openai": "llamacpp"}

_DEFAULT_MODELS = {
    "ollama": "gemma3:4b",
    "mlx": "mlx-community/gemma-3-4b-it-4bit",
}


def get_translator(
    name: str,
    model: Optional[str] = None,
    glossary: Optional[dict] = None,
    host: Optional[str] = None,
) -> Translator:
    name = _ALIASES.get(name, name)
    model = model or _DEFAULT_MODELS.get(name)
    if name == "ollama":
        return OllamaTranslator(model=model, host=host, glossary=glossary)
    if name == "mlx":
        return MlxLmTranslator(model=model, glossary=glossary)
    if name == "llamacpp":
        return LlamaCppTranslator(
            model=model, base_url=host or "http://localhost:9931", glossary=glossary
        )
    raise ValueError(
        f"Unknown translator '{name}'. Available: {', '.join(TRANSLATORS)}"
    )
