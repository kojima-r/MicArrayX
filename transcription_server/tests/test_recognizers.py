from contextlib import nullcontext
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from transcription_server.qwen_recognizer import Qwen3ASRRecognizer, qwen_language


@pytest.mark.parametrize("value,expected", [(None, None), ("auto", None), ("ja", "Japanese"),
    ("Japanese", "Japanese"), ("en", "English"), ("ENGLISH", "English"), ("zh", "Chinese")])
def test_qwen_language_codes_and_names(value, expected):
    assert qwen_language(value) == expected


def qwen_runtime(monkeypatch):
    calls = {}
    model = SimpleNamespace(transcribe=lambda **kwargs: calls.update(transcribe=kwargs) or
                            [SimpleNamespace(text=" 日本語の認識結果 ")])
    def load(path, **kwargs):
        calls.update(path=path, load=kwargs)
        return model
    def snapshot(**kwargs):
        calls["snapshot"] = kwargs
        return "/cached/qwen-model"
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2),
        bfloat16="bf16", float16="fp16", float32="fp32",
        set_num_threads=lambda value: calls.update(threads=value), inference_mode=nullcontext)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "qwen_asr", SimpleNamespace(Qwen3ASRModel=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    return calls


def test_qwen_adapter_preserves_audio_format_language_and_offline_cache(monkeypatch):
    calls = qwen_runtime(monkeypatch)
    recognizer = Qwen3ASRRecognizer(language="ja", device_index=1, local_files_only=True,
                                  download_root="/models", max_new_tokens=1024)
    assert calls["snapshot"]["local_files_only"] is True
    assert calls["snapshot"]["cache_dir"] == "/models"
    assert calls["path"] == "/cached/qwen-model"
    assert calls["load"]["device_map"] == "cuda:1"
    assert calls["load"]["dtype"] == "bf16"
    assert calls["load"]["attn_implementation"] == "sdpa"
    assert calls["load"]["max_new_tokens"] == 1024
    assert calls["load"]["max_inference_batch_size"] == 1
    assert recognizer.transcribe(np.ones(16000, dtype=np.float64)) == "日本語の認識結果"
    audio, rate = calls["transcribe"]["audio"]
    assert audio.dtype == np.float32 and rate == 16000
    assert calls["transcribe"]["language"] == "Japanese"


def test_qwen_local_model_avoids_hub_access(monkeypatch, tmp_path):
    calls = qwen_runtime(monkeypatch)
    Qwen3ASRRecognizer(str(tmp_path), device="cpu", local_files_only=True)
    assert "snapshot" not in calls
    assert calls["path"] == str(tmp_path)
    assert calls["load"]["dtype"] == "fp32"


@pytest.mark.parametrize("options", [{"compute_type": "int8"}, {"language": "unsupported"}])
def test_invalid_qwen_options_fail_before_loading_model(options):
    with pytest.raises(ValueError):
        Qwen3ASRRecognizer(**options)


def test_server_selects_qwen_and_keeps_faster_whisper_default(monkeypatch):
    from transcription_server import server
    from transcription_server import qwen_recognizer
    created = []
    class Recognizer:
        def __init__(self, model, **kwargs): created.append((model, kwargs))
        def warmup(self): pass
    async def run(*args): pass
    monkeypatch.setattr(server, "run_server", run)
    monkeypatch.setattr(server, "FasterWhisperRecognizer", Recognizer)
    monkeypatch.setattr(qwen_recognizer, "Qwen3ASRRecognizer", Recognizer)
    server.main([])
    server.main(["--backend", "qwen3-asr", "--compute-type", "bfloat16", "--language", "ja"])
    assert created[0][0] == "turbo" and created[0][1]["beam_size"] == 1
    assert created[1][0] == "Qwen/Qwen3-ASR-1.7B"
    assert created[1][1]["compute_type"] == "bfloat16"
    assert created[1][1]["language"] == "ja"
    assert "beam_size" not in created[1][1]
