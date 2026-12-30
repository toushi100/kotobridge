"""ASR backend: mlx-whisper on Apple Silicon."""

from __future__ import annotations

DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"

DECODE_OPTIONS = dict(
    fp16=True,
    verbose=False,
    temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    compression_ratio_threshold=2.4,
    logprob_threshold=-1.0,
    no_speech_threshold=0.6,
    condition_on_previous_text=False,
    hallucination_silence_threshold=2.0,
    word_timestamps=True,
)


class WhisperASR:
    """Japanese speech-to-text via mlx-whisper.

    The model is downloaded/cached by mlx-whisper on first use.
    """

    def __init__(self, model: str = DEFAULT_MODEL, language: str = "ja"):
        self.model = model
        self.language = language

    def transcribe(self, audio_path: str) -> dict:
        import mlx_whisper

        return mlx_whisper.transcribe(
            audio_path,
            path_or_hf_repo=self.model,
            task="transcribe",
            language=self.language,
            **DECODE_OPTIONS,
        )
