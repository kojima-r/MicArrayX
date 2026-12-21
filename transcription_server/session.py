"""The Realtime transcription subset used by micarrayx.online.transcription."""

import asyncio
from dataclasses import dataclass, field
import json
import logging
import uuid

import numpy as np

from .audio import AudioResampler, INPUT_RATE, OUTPUT_RATE, decode_audio
from .recognizer import ServerBusy, StablePrefix

MODEL_ALIAS = "gpt-live-transcribe"
TRANSCRIPT_EVENT = "conversation.item.input_audio_transcription."
LOGGER = logging.getLogger(__name__)


class ProtocolError(ValueError):
    def __init__(self, code, message):
        self.code, self.message = code, message
        super().__init__(message)


@dataclass
class AudioTurn:
    item_id: str = field(default_factory=lambda: "item_" + uuid.uuid4().hex)
    chunks: list = field(default_factory=list)
    input_samples: int = 0
    output_samples: int = 0
    last_requested: int = 0
    committed: bool = False
    agreement: StablePrefix = field(default_factory=StablePrefix)

    def snapshot(self):
        return np.concatenate(self.chunks)


class TranscriptionSession:
    def __init__(self, socket, scheduler, *, partial_interval=.5, min_partial_seconds=1.,
                 max_buffer_seconds=64., max_pending_turns=4):
        self.socket, self.scheduler = socket, scheduler
        self.partial_interval, self.min_partial_seconds = partial_interval, min_partial_seconds
        self.max_buffer_samples = int(max_buffer_seconds * INPUT_RATE)
        self.max_pending_turns = max_pending_turns
        self.session_id = "sess_" + uuid.uuid4().hex
        self.configured = False
        self.fixed_config = None
        # None: the recognizer's own (--language) setting
        self.language = None
        self.closed = False
        self.current = None
        self.previous_item_id = None
        self.buffered_input = 0
        self.pending_turns = 0
        self.resampler = AudioResampler()
        self.send_lock = asyncio.Lock()
        self.final_tasks = set()
        self.partial_task = None
        self.partial_future = None

    async def send(self, kind, **values):
        if self.closed:
            return
        event = {"type": kind, "event_id": "event_" + uuid.uuid4().hex, **values}
        async with self.send_lock:
            await asyncio.wait_for(self.socket.send(json.dumps(event, ensure_ascii=False)), 5)

    async def error(self, code, message, *, item_id=None):
        error = {"type": "invalid_request_error" if item_id is None else "server_error",
                 "code": code, "message": message}
        if item_id is None:
            await self.send("error", error=error)
        else:
            await self.send(TRANSCRIPT_EVENT + "failed", item_id=item_id, content_index=0, error=error)

    async def run(self):
        await self.send("session.created", session={"id": self.session_id, "type": "transcription"})
        self.partial_task = asyncio.create_task(self._partials())
        self.partial_task.add_done_callback(self._task_finished)
        try:
            async for message in self.socket:
                try:
                    await self.handle(message)
                except ProtocolError as exc:
                    await self.error(exc.code, exc.message)
                    await self.socket.close(code=1008, reason=exc.code)
                    break
        finally:
            await self.close()

    async def handle(self, message):
        if not isinstance(message, str):
            raise ProtocolError("invalid_event", "Expected a JSON text event")
        try:
            event = json.loads(message)
        except ValueError as exc:
            raise ProtocolError("invalid_json", "Expected a JSON object") from exc
        if not isinstance(event, dict):
            raise ProtocolError("invalid_event", "Expected a JSON object")
        kind = event.get("type")
        if not isinstance(kind, str):
            raise ProtocolError("invalid_event", "Event type must be a string")
        if kind == "session.update":
            await self._configure(event.get("session"))
        elif kind in {"input_audio_buffer.append", "input_audio_buffer.commit"}:
            if not self.configured:
                raise ProtocolError("session_not_configured", "Send session.update before audio")
            if kind.endswith(".append"):
                self._append(event.get("audio"))
            else:
                await self._commit()
        else:
            raise ProtocolError("unsupported_event", "This server supports session.update, append and commit")

    async def _configure(self, session):
        try:
            audio = session["audio"]["input"]
            format_ = audio["format"]
            transcription = audio["transcription"]
            language = transcription.get("language")
            valid = (session["type"] == "transcription" and format_["type"] == "audio/pcm"
                     and format_["rate"] == INPUT_RATE and audio.get("channels", 1) == 1
                     and transcription["model"] == MODEL_ALIAS
                     and transcription.get("delay", "low") == "low"
                     and audio.get("turn_detection") is None
                     and (language is None or isinstance(language, str)))
        except (KeyError, TypeError, AttributeError):
            valid = False
        if not valid:
            raise ProtocolError("invalid_session", "Expected gpt-live-transcribe, PCM24k mono, delay=low and manual commits")
        # The language is the only setting that may change on an open connection:
        # micarrayx resends session.update when the user switches it, as with OpenAI.
        fixed = json.loads(json.dumps(session))
        fixed["audio"]["input"]["transcription"].pop("language", None)
        if self.configured and fixed != self.fixed_config:
            raise ProtocolError("session_already_configured", "Configure a new connection to change settings")
        normalize = getattr(self.scheduler.recognizer, "normalize_language", None)
        try:
            # None (omitted) falls back to the server's --language.
            self.language = normalize(language) if normalize and language else language
        except ValueError as exc:
            raise ProtocolError("invalid_language", str(exc)) from exc
        if self.configured:
            LOGGER.info("ASR session language: session=%s language=%s", self.session_id, language or "server default")
        self.configured, self.fixed_config = True, fixed
        await self.send("session.updated", session={**session, "id": self.session_id})

    def _options(self):
        return {"language": self.language} if self.language else {}

    def _append(self, encoded):
        try:
            samples = decode_audio(encoded)
        except ValueError as exc:
            raise ProtocolError("invalid_audio", str(exc)) from exc
        if self.buffered_input + len(samples) > self.max_buffer_samples:
            raise ProtocolError("audio_buffer_full", "Local ASR audio buffer limit exceeded")
        if self.current is None:
            self.current = AudioTurn()
        output = self.resampler.process(samples)
        self.current.chunks.append(output)
        self.current.input_samples += len(samples)
        self.current.output_samples += len(output)
        self.buffered_input += len(samples)

    async def _commit(self):
        turn = self.current
        if turn is None or turn.input_samples < INPUT_RATE // 10:
            raise ProtocolError("input_audio_buffer_commit_empty", "A committed turn needs at least 100 ms of audio")
        if self.pending_turns >= self.max_pending_turns:
            raise ProtocolError("server_busy", "Too many unresolved transcription turns")
        turn.committed = True
        self.current = None
        self.pending_turns += 1
        if self.partial_future:
            self.partial_future.cancel()
        await self.send("input_audio_buffer.committed", item_id=turn.item_id,
                        previous_item_id=self.previous_item_id)
        self.previous_item_id = turn.item_id
        task = asyncio.create_task(self._finalize(turn))
        self.final_tasks.add(task)
        task.add_done_callback(self._task_finished)

    def _task_finished(self, task):
        self.final_tasks.discard(task)
        if not task.cancelled():
            error = task.exception()
            if error is not None and not self.closed:
                LOGGER.error("Transcription task failed (%s)", type(error).__name__)
                asyncio.create_task(self.socket.close(code=1011, reason="connection_error"))

    async def _partials(self):
        while not self.closed:
            await asyncio.sleep(self.partial_interval)
            turn = self.current
            if (turn is None or turn.output_samples < self.min_partial_seconds * OUTPUT_RATE
                    or turn.output_samples <= turn.last_requested):
                continue
            turn.last_requested = turn.output_samples
            try:
                self.partial_future = self.scheduler.submit(self, turn.snapshot(), final=False, **self._options())
                hypothesis = await self.partial_future
            except asyncio.CancelledError:
                if self.closed:
                    return
                continue
            except ServerBusy:
                # Keep the latest audio and retry later; partial jobs may be skipped.
                turn.last_requested = 0
                continue
            except RuntimeError:
                await self.error("asr_error", "Local ASR inference failed", item_id=turn.item_id)
                await self.socket.close(code=1011, reason="asr_error")
                return
            finally:
                self.partial_future = None
            if self.current is turn and not self.closed:
                delta = turn.agreement.update(hypothesis)
                if delta:
                    await self.send(TRANSCRIPT_EVENT + "delta", item_id=turn.item_id,
                                    content_index=0, delta=delta)
                    LOGGER.debug("ASR partial transcript: session=%s item=%s text=%s",
                                 self.session_id, turn.item_id,
                                 json.dumps(turn.agreement.sent, ensure_ascii=False))

    async def _finalize(self, turn):
        try:
            text = await self.scheduler.submit(self, turn.snapshot(), final=True, **self._options())
            await self.send(TRANSCRIPT_EVENT + "completed", item_id=turn.item_id,
                            content_index=0, transcript=text)
            LOGGER.debug("ASR final transcript: session=%s item=%s text=%s",
                         self.session_id, turn.item_id, json.dumps(text, ensure_ascii=False))
        except ServerBusy:
            await self.error("server_busy", "Local ASR inference queue is full", item_id=turn.item_id)
        except RuntimeError:
            await self.error("asr_error", "Local ASR inference failed", item_id=turn.item_id)
        finally:
            self.buffered_input -= turn.input_samples
            self.pending_turns -= 1

    async def close(self):
        self.closed = True
        self.scheduler.discard(self)
        tasks = [*self.final_tasks, *([self.partial_task] if self.partial_task else [])]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.current = None
