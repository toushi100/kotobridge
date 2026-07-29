from dataclasses import dataclass

import torch
import whisper
import psutil
from faster_whisper import WhisperModel
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
import whisperx


@dataclass(frozen=True)
class ModelType:
    FASTER_WHISPER = "faster-whisper"
    WHISPER = "whisper"
    MLX_WHISPER = "mlx-whisper"
    WHISPERX = "whisperx"
    QWEN3_ASR = "Qwen3-ASR-1.7B"


class Model:
    def __init__(self, model_name: str = "large-v3-turbo"):
        self.model_name = model_name
        self.model = None
        self.specs = {"device": None, "vram": None, "ram": None, "cpu": None}

    def load_model(self, type: ModelType = ModelType.FASTER_WHISPER):
        self.detect_system_specs()
        print(f"Using device: {self.specs['device']}")
        print(f"System VRAM: {self.specs['vram']}")
        print(f"System RAM: {self.specs['ram']}")
        print(f"System CPU: {self.specs['cpu']}")
        if type == ModelType.FASTER_WHISPER:
            return self.load_faster_whisper()
        elif type == ModelType.WHISPER:
            return self.load_whisper()
        elif type == ModelType.MLX_WHISPER:
            return self.load_mlx_whisper()
        elif type == ModelType.QWEN3_ASR:
            return self.load_qwen3_asr()
        elif type == ModelType.WHISPERX:
            return self.load_whisperx()
        else:
            raise ValueError(f"Invalid model type: {type}")

    def load_faster_whisper(self):
        self.model = WhisperModel(
            self.model_name, device=self.specs["device"], compute_type="float16"
        )
        print(f"Model Name: {self.model_name}")
        return self.model

    def load_whisperx(self):
        self.model = whisperx.load_model(self.model_name, device=self.specs["device"])
        print(f"Model Name: {self.model_name}")
        return self.model

    def load_whisper(self):
        self.model = whisper.load_model(self.model_name, device=self.specs["device"])
        print(f"Model Name: {self.model_name}")
        return self.model

    def load_mlx_whisper(self):
        import mlx_whisper as MLXWhisper

        self.model = MLXWhisper
        print(f"Model Name: {self.model_name}")
        return self.model

    def load_qwen3_asr(self):
        # self.model = Qwen3ASRModel.LLM(
        #     model="Qwen/Qwen3-ASR-1.7B",
        #     gpu_memory_utilization=0.7,
        #     max_model_len=16384,
        #     max_inference_batch_size=128,  # Batch size limit for inference. -1 means unlimited. Smaller values can help avoid OOM.
        #     max_new_tokens=4096,  # Maximum number of tokens to generate. Set a larger value for long audio input.
        # )
        self.model = Qwen3ASRModel.from_pretrained(
            "Qwen/Qwen3-ASR-1.7B",
            dtype=torch.bfloat16,
            device_map="cuda:0",
        )
        print(f"Model Name: {self.model_name}")
        return self.model

    def align_text(self, text: str, path: str):
        aligner = Qwen3ForcedAligner.from_pretrained(
            "Qwen/Qwen3-ForcedAligner-0.6B",
            dtype=torch.bfloat16,
            device_map="cuda:0",
        )
        results = aligner.align(
            audio=path,
            text=text,
            language="Japanese",
        )

        return results

    def detect_system_specs(self):
        self.specs = {
            "device": self.detect_device(),
            "vram": self.convert_bytes_to_gb(self.detect_system_vram()),
            "ram": self.convert_bytes_to_gb(self.detect_system_ram()),
            "cpu": self.detect_system_cpu(),
        }

    def detect_device(self):
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"

    def detect_system_vram(self):
        if self.specs["device"] == None:
            self.specs["device"] = self.detect_device()
        if self.specs["device"] == "mps":
            return 0
        elif self.specs["device"] == "cuda":
            return torch.cuda.get_device_properties(0).total_memory
        else:
            return None

    def clear_cache(self):
        print(f"Clearing cache for device: {self.specs['device']}")
        if self.specs["device"] == "cuda":
            torch.cuda.empty_cache()
        elif self.specs["device"] == "mps":
            # MPS does not have a direct equivalent to empty_cache, but you can try to free up memory by deleting tensors and calling gc.collect()
            import gc

            gc.collect()
        else:
            pass  # No cache clearing needed for CPU

    def detect_system_ram(self):
        return psutil.virtual_memory().total

    def detect_system_cpu(self):
        return psutil.cpu_count(logical=True)

    def convert_bytes_to_gb(self, bytes_value):
        return round(bytes_value / (1024**3), 2)
