from .model import Model, ModelType
from dataclasses import dataclass
from ollama import Client


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class ForcedAlignItem:
    start: float
    end: float
    text: str


class Translate:
    _instance = None
    _initialized = False

    def __new__(cls, model_name: str = "large-v3", language: str = "auto"):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, model_name: str = "large-v3", language: str = "auto"):
        if self._initialized:
            return
        self.model = Model(model_name)
        self.loaded_model = self.model.load_model(type=ModelType.QWEN3_ASR)

        # self.clear_cache = self.model.clear_cache()
        self.path = None

    def transcribe(self, path: str):
        self.path = path
        path_or_hf = "mlx-community/whisper-large-v3-mlx"
        # result = self.loaded_model.transcribe(
        # path,
        # language="ja",
        # # fp16=False,
        # # verbose=True,
        # temperature=0.0,
        # beam_size=5,
        # best_of=5,
        # vad_filter=True,
        # no_speech_threshold=0.8,
        # condition_on_previous_text=False,
        # initial_prompt=(
        # "Japanese anime subtitles. "
        # "Dialogue between characters. "
        # "Japanese names and honorifics such as -san, -kun, -sama, -chan. "
        # "Senpai, Sensei."
        # ),
        # )

        result = self.loaded_model.transcribe(
            path,
            language=["Japanese"],
            return_time_stamps=True,
        )

        # print(f"Translated text:\n{result}")

        raw_segments = result[0].time_stamps.items
        print(f"Raw segments:\n{raw_segments}")
        # breakpoint()

        # Qwen ASR returns ``ForcedAlignItem`` instances, not dictionaries.
        # Keep this normalization here so the SRT writer receives our stable
        # internal representation regardless of the ASR backend used.
        segments = [
            ForcedAlignItem(
                start=float(item.start_time),
                end=float(item.end_time),
                text=str(item.text),
            )
            for item in raw_segments
        ]
        for item in raw_segments:
            print(f"Start time:{item.start_time}")
            print(f"End time:{item.end_time}")
            print(f"Text:{item.text}")
            print("\n")
        transcription_output_path = (
            self.path.replace(".mp4", ".ja.srt")
            .replace(".mkv", ".ja.srt")
            .replace(".avi", ".ja.srt")
        )
        self.write_srt_file(segments, transcription_output_path)

        return result

    def format_time(self, seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds - int(seconds)) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    def write_srt_file(self, segments, transcription_output_path):
        cues = []

        for segment in segments:
            if cues and cues[-1]["start"] == segment.start:
                cues[-1]["end"] = max(cues[-1]["end"], segment.end)
                cues[-1]["text"].append(segment.text)
            else:
                cues.append(
                    {
                        "start": segment.start,
                        "end": segment.end,
                        "text": [segment.text],
                    }
                )

        for index, cue in enumerate(cues):
            # SRT cues must have a positive duration.
            if cue["end"] <= cue["start"]:
                next_start = (
                    cues[index + 1]["start"]
                    if index + 1 < len(cues)
                    else cue["start"] + 1.0
                )
                cue["end"] = max(next_start, cue["start"] + 0.2)

        with open(transcription_output_path, "w", encoding="utf-8") as srt_file:
            for index, cue in enumerate(cues, start=1):
                srt_file.write(
                    f"{index}\n"
                    f"{self.format_time(cue['start'])} --> "
                    f"{self.format_time(cue['end'])}\n"
                    f"{''.join(cue['text'])}\n\n"
                )
        print(f"SRT file written to: {transcription_output_path}")

    def get_model_output_config(self):
        pass
