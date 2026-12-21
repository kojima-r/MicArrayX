"""Qwen3-ASR Transformers adapter for the shared rolling transcription worker."""

import logging
from pathlib import Path

import numpy as np

LANGUAGES = dict(zip(
    "zh en yue ar de fr es pt id it ko ru th vi ja tr hi ms nl sv da fi pl cs fil fa el ro hu mk".split(),
    ["Chinese", "English", "Cantonese", "Arabic", "German", "French", "Spanish", "Portuguese",
     "Indonesian", "Italian", "Korean", "Russian", "Thai", "Vietnamese", "Japanese", "Turkish",
     "Hindi", "Malay", "Dutch", "Swedish", "Danish", "Finnish", "Polish", "Czech", "Filipino",
     "Persian", "Greek", "Romanian", "Hungarian", "Macedonian"]))


LOGGER = logging.getLogger(__name__)
# Default model when --model is not given. 1.7B is too slow for live partials on CPU,
# so the device that was actually selected decides.
QWEN_GPU_MODEL = "Qwen/Qwen3-ASR-1.7B"
QWEN_CPU_MODEL = "Qwen/Qwen3-ASR-0.6B"


def qwen_language(language):
    if language is None or language.lower() == "auto":
        return None
    normalized = LANGUAGES.get(language.lower(), language.capitalize())
    if normalized not in LANGUAGES.values():
        raise ValueError(f"Unsupported Qwen3-ASR language: {language}")
    return normalized


class Qwen3ASRRecognizer:
    """Decode current audio snapshots; the protocol layer stabilizes partials.

    This uses the official Transformers backend. Native vLLM streaming is not
    required: each request has its own complete 16 kHz audio snapshot.
    """

    def __init__(self, model=None, *, device="auto", device_index=0,
                 compute_type="default", language=None, download_root=None,
                 local_files_only=False, cpu_threads=4, max_new_tokens=512):
        self.language = qwen_language(language)
        if compute_type not in {"default", "auto", "float16", "bfloat16", "float32"}:
            raise ValueError("Qwen3-ASR compute-type must be float16, bfloat16 or float32")
        try:
            import torch
            from huggingface_hub import snapshot_download
            from qwen_asr import Qwen3ASRModel
        except ImportError as exc:
            raise RuntimeError("Install the Qwen runtime with: sh transcription_server/setup.sh --qwen") from exc
        self.torch = torch
        torch.set_num_threads(cpu_threads)
        selected_device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if selected_device == "auto":
            selected_device = "cpu"
        if selected_device == "cuda":
            if not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
                raise ValueError("The requested CUDA device is unavailable")
            selected_device = f"cuda:{device_index}"
        if model is None:
            model = QWEN_GPU_MODEL if selected_device.startswith("cuda") else QWEN_CPU_MODEL
            LOGGER.info("Qwen3-ASR model not specified; using %s on %s", model, selected_device)
        if compute_type in {"default", "auto"}:
            compute_type = "bfloat16" if selected_device.startswith("cuda") else "float32"
        if selected_device == "cpu" and compute_type == "float16":
            raise ValueError("Use float32 for Qwen3-ASR on CPU")
        # Resolve a local snapshot first: qwen-asr 0.0.6 does not forward
        # local_files_only/cache_dir to its processor loader.
        model_path = str(Path(model).resolve()) if Path(model).is_dir() else snapshot_download(
            repo_id=model, cache_dir=download_root, local_files_only=local_files_only,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.jinja"])
        self.model = Qwen3ASRModel.from_pretrained(
            model_path, dtype=getattr(torch, compute_type), device_map=selected_device,
            attn_implementation="sdpa", max_inference_batch_size=1, max_new_tokens=max_new_tokens)
        self.name = f"qwen3-asr/{model}"

    @staticmethod
    def normalize_language(language):
        """ja / Japanese -> Japanese; raise ValueError for an unsupported language."""
        return qwen_language(language)

    def transcribe(self, audio, language=None):
        """language (already normalized) overrides --language for this request."""
        with self.torch.inference_mode():
            results = self.model.transcribe(audio=(np.asarray(audio, dtype=np.float32), 16000),
                                            language=language or self.language)
        if len(results) != 1 or not isinstance(results[0].text, str):
            raise RuntimeError("Qwen3-ASR returned an invalid transcription result")
        return results[0].text.strip()

    def warmup(self):
        self.transcribe(np.zeros(16000, dtype=np.float32))
