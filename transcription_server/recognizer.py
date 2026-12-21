"""Shared ASR model, append-only partial text, and bounded inference scheduling."""

import asyncio
from collections import deque
from dataclasses import dataclass, field
import logging
import time

import numpy as np

LOGGER = logging.getLogger(__name__)


# Default model when --model is not given.
WHISPER_GPU_MODEL = "turbo"
WHISPER_CPU_MODEL = "small"


class FasterWhisperRecognizer:
    """Load once at startup; all calls are serialized by InferenceScheduler."""

    def __init__(self, model=None, *, device="auto", device_index=0,
                 compute_type="default", language=None, beam_size=1,
                 download_root=None, local_files_only=False, cpu_threads=4):
        from faster_whisper import WhisperModel
        if model is None:
            # turbo is too slow for live partials on CPU; the device decides the default,
            # the same way CTranslate2 resolves device="auto" (CUDA if a GPU is visible).
            import ctranslate2
            on_gpu = device == "cuda" or (device == "auto" and ctranslate2.get_cuda_device_count() > 0)
            model = WHISPER_GPU_MODEL if on_gpu else WHISPER_CPU_MODEL
            LOGGER.info("faster-whisper model not specified; using %s on %s", model, "cuda" if on_gpu else "cpu")
        self.model = WhisperModel(model, device=device, device_index=device_index,
                                  compute_type=compute_type, download_root=download_root,
                                  local_files_only=local_files_only, cpu_threads=cpu_threads)
        self.language, self.beam_size = language, beam_size
        self.name = f"faster-whisper/{model}"

    @staticmethod
    def normalize_language(language):
        """Accept a Whisper language code (ja, en, ...); raise ValueError otherwise."""
        code = language.strip().lower()
        try:
            from faster_whisper.tokenizer import _LANGUAGE_CODES
        except ImportError:
            _LANGUAGE_CODES = None
        if (_LANGUAGE_CODES is not None and code not in _LANGUAGE_CODES) or not code.isalpha():
            raise ValueError(f"Unsupported Whisper language: {language}")
        return code

    def transcribe(self, audio, language=None):
        """language overrides --language for this request (a session's own setting)."""
        segments, _ = self.model.transcribe(
            audio, language=language or self.language, beam_size=self.beam_size,
            temperature=0, condition_on_previous_text=False,
            without_timestamps=True, vad_filter=False)
        # Inference is lazy: consume the generator inside the inference worker.
        return "".join(segment.text for segment in segments).strip()

    def warmup(self):
        self.transcribe(np.zeros(16000, dtype=np.float32))


class StablePrefix:
    """Send only a common prefix of two successive hypotheses, as new text.

    Already sent text is never repeated or retracted in a delta. If later audio
    revises that prefix, wait for the final transcript, which replaces it.
    """

    def __init__(self):
        self.previous = ""
        self.sent = ""

    def update(self, hypothesis):
        text = hypothesis.strip()
        size = 0
        for left, right in zip(self.previous, text):
            if left != right:
                break
            size += 1
        agreed = text[:size]
        self.previous = text
        if not agreed.startswith(self.sent) or len(agreed) <= len(self.sent):
            return ""
        delta = agreed[len(self.sent):]
        self.sent = agreed
        return delta


class ServerBusy(RuntimeError):
    pass


@dataclass
class InferenceJob:
    owner: object
    audio: np.ndarray
    future: asyncio.Future
    final: bool
    queued_at: float
    options: dict = field(default_factory=dict)


class InferenceScheduler:
    """One inference at a time; finals precede queued partials.

    Each session submits at most one partial at a time, taking a fresh snapshot
    after it completes. Superseded requests never accumulate. Model computation
    runs in a thread, leaving WebSocket receive/commit acknowledgments responsive.
    """

    def __init__(self, recognizer, *, max_queue=32):
        if not isinstance(max_queue, int) or max_queue < 1:
            raise ValueError("max_queue must be positive")
        self.recognizer, self.max_queue = recognizer, max_queue
        self.finals, self.partials = deque(), deque()
        self.ready = asyncio.Event()
        self.task = None
        self.closed = False

    def start(self):
        self.task = asyncio.create_task(self._run())

    def submit(self, owner, audio, *, final, **options):
        """options (e.g. language) are passed to recognizer.transcribe for this job only."""
        for queue in (self.finals, self.partials):
            # Release canceled snapshots even while the GPU is still busy.
            retained = [job for job in queue if not job.future.done()]
            queue.clear()
            queue.extend(retained)
        if self.closed or len(self.finals) + len(self.partials) >= self.max_queue:
            raise ServerBusy("The local ASR inference queue is full")
        future = asyncio.get_running_loop().create_future()
        job = InferenceJob(owner, audio, future, final, time.monotonic(), options)
        (self.finals if final else self.partials).append(job)
        self.ready.set()
        return future

    def discard(self, owner):
        for queue in (self.finals, self.partials):
            retained = []
            for job in queue:
                if job.owner is owner:
                    job.future.cancel()
                else:
                    retained.append(job)
            queue.clear()
            queue.extend(retained)

    async def _run(self):
        while True:
            await self.ready.wait()
            if not self.finals and not self.partials:
                self.ready.clear()
                continue
            job = (self.finals if self.finals else self.partials).popleft()
            if job.future.done():
                continue
            started = time.monotonic()
            try:
                text = await asyncio.to_thread(self.recognizer.transcribe, job.audio, **job.options)
                if not isinstance(text, str):
                    raise TypeError("ASR recognizer must return a string")
            except Exception as exc:
                LOGGER.error("ASR inference failed (%s)", type(exc).__name__)
                if not job.future.done():
                    job.future.set_exception(RuntimeError("Local ASR inference failed"))
            else:
                if not job.future.done():
                    job.future.set_result(text)
                LOGGER.debug("ASR %s: audio=%.2fs queue=%.3fs inference=%.3fs",
                             "final" if job.final else "partial", len(job.audio) / 16000,
                             started - job.queued_at, time.monotonic() - started)

    async def close(self):
        self.closed = True
        for queue in (self.finals, self.partials):
            for job in queue:
                job.future.cancel()
            queue.clear()
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
