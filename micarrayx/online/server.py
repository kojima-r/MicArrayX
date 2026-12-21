"""HTTP/SSE server for a shared ALSA microphone and incremental MUSIC processing.

GET /api/events streams config, status, frame, enhanced mono audio and transcription events. Each frame contains
TrackerResult.to_dict(include_spectrum=True), channel levels, and timing.
GET /api/config and /api/status provide JSON snapshots; /health reports health.
PATCH /api/config atomically changes input gain and localization/tracking parameters.
GET/PATCH /api/transcription snapshots/controls per-source opt-in transcription, its language,
and its engine (OpenAI Realtime or the local ASR server, with the local backend).
GET /api/source-history and source_history SSE events expose completed source statistics.
Only one capture/processing worker runs, independently of browser connections.
"""

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from queue import Empty, Full, Queue
import signal
import threading
import time
from urllib.parse import urlsplit
import uuid

import numpy as np
from hark_tf.read_mat import read_hark_tf

from .audio import PyAudioCapture, print_devices
from .enhancement import DirectionalGSCBank
from .music import OnlineMUSIC
from .tracker import SourceTracker
from .source_history import SourceHistory
from .local_asr import BACKENDS as LOCAL_ASR_BACKENDS, LocalASRProcess
from .transcription import ENGINES as TRANSCRIPTION_ENGINES, SourceTranscriber

LOGGER = logging.getLogger(__name__)
INPUT_GAIN_RANGE_DB = (-40., 40.)


def validate_input_gain(gain_db):
    """Return a finite software input gain in dB within INPUT_GAIN_RANGE_DB."""
    try:
        finite = math.isfinite(gain_db)
    except (TypeError, OverflowError):
        finite = False
    low, high = INPUT_GAIN_RANGE_DB
    if isinstance(gain_db, bool) or not finite or not low <= gain_db <= high:
        raise ValueError(f"input_gain_db must be a number between {low:g} and {high:g} dB")
    return float(gain_db)


def apply_input_gain(block, gain_db):
    """Scale normalized PCM and saturate at full scale like an ADC."""
    if gain_db == 0:
        return block
    return np.clip(block * 10 ** (gain_db / 20), -1., 1.)


def channel_levels(block, *, sample_width=2):
    """Per-channel normalized PCM levels, with a finite -120 dBFS silence floor."""
    rms = np.sqrt(np.mean(np.square(block), axis=1))
    peaks = np.max(np.abs(block), axis=1)
    positive_full_scale = 1 - 2 ** -(sample_width * 8 - 1)
    return [{"channel": i, "rms_dbfs": float(20 * np.log10(max(rms[i], 1e-6))),
             "peak_dbfs": float(20 * np.log10(max(peaks[i], 1e-6))),
             "clipping": bool(peaks[i] >= positive_full_scale)} for i in range(block.shape[0])]


class OnlineMusicService:
    """Own the audio worker and bounded queues for any number of SSE viewers.

    Slow viewers lose old outgoing events, never capture/processing samples.
    Frame and per-direction audio sequence numbers expose transport gaps.
    capture_factory is injectable for tests and alternate streaming inputs.
    """

    def __init__(self, localizer, *, device="micarrayx_capture", sample_width=2,
                 chunk_size=1024, queue_size=64, client_queue_size=32, capture_factory=None,
                 gsc_enabled=True, gsc_mode="ds", gsc_win_size=50, gsc_step=10,
                 tracker_max_diff=10., tracker_min_interval=1., input_gain_db=0.,
                 transcription_options=None, audio_output="gsc", gsc_adapt="target_absent",
                 local_asr=None):
        if audio_output not in ("ds", "gsc"):
            raise ValueError("audio_output must be ds or gsc")
        if not isinstance(client_queue_size, int) or client_queue_size < 1:
            raise ValueError("client_queue_size must be a positive integer")
        self.input_gain_db = validate_input_gain(input_gain_db)
        self.localizer = localizer
        self.tracker = SourceTracker(max_diff=tracker_max_diff, min_interval=tracker_min_interval)
        self.enhancer = (DirectionalGSCBank(
            localizer.tf_config, max_sources=localizer.src_num, mode=gsc_mode,
            sample_rate=localizer.sample_rate, fft_len=localizer.fft_len,
            stft_step=localizer.stft_step, filter_win_size=gsc_win_size,
            filter_step=gsc_step, adapt=gsc_adapt, output=audio_output) if gsc_enabled else None)
        self.capture_options = dict(device=device, channels=localizer.channels,
                                    sample_rate=localizer.sample_rate, sample_width=sample_width,
                                    chunk_size=chunk_size, queue_size=queue_size)
        self.capture_factory = capture_factory or PyAudioCapture
        self.client_queue_size = client_queue_size
        self.stream_id = str(uuid.uuid4())
        self.source_history = SourceHistory(self.stream_id)
        self._lock = threading.RLock()
        self._processing_lock = threading.RLock()
        # local_asr: LocalASRProcess options (port, extra_args, root, ...), or a ready instance.
        # The transcriber switches between OpenAI and that server at runtime.
        if isinstance(local_asr, dict) or local_asr is None:
            local_asr = LocalASRProcess(**(local_asr or {}))
        local_asr.on_change = self._local_asr_changed
        self.local_asr = local_asr
        self.transcriber = SourceTranscriber(self.stream_id, self._publish, self._lock,
                                             enabled=gsc_enabled, local=local_asr,
                                             **(transcription_options or {}))
        self._subscribers = set()
        self._thread = None
        self.stopping = threading.Event()
        self.finished = threading.Event()
        self._state = "starting"
        self._error = None
        self._sequence = 0
        self._latest = None
        self._latest_audio = {}
        self._started_at = None
        directions = []
        for key, entry in localizer.tf_config["tf"].items():
            x, y, z = map(float, entry["position"])
            directions.append({"id": int(key), "position": [x, y, z],
                               "azimuth_deg": math.degrees(math.atan2(y, x)),
                               "elevation_deg": math.degrees(math.atan2(z, math.hypot(x, y)))})
        self.config = {
            "protocol_version": 3, "stream_id": self.stream_id, "device": str(device),
            "config_revision": 0,
            "parameters": {"input_gain_db": self.input_gain_db,
                           "min_freq": localizer.min_freq, "max_freq": localizer.max_freq,
                           "music_src_num": localizer.src_num, "thresh": localizer.threshold,
                           "min_deg": localizer.min_deg, "max_deg": localizer.max_deg,
                           "max_diff_deg": self.tracker.max_diff,
                           "min_interval_seconds": self.tracker.min_interval},
            # Only these transfer functions are used; other power_db entries are null.
            "active_direction_ids": [int(key) for key in localizer.active_direction_ids],
            "channels": localizer.channels, "sample_rate": localizer.sample_rate,
            "sample_width": sample_width,
            "input_gain": {"min_db": INPUT_GAIN_RANGE_DB[0], "max_db": INPUT_GAIN_RANGE_DB[1],
                           "mode": "software", "clipping": "full_scale"},
            "fft_len": localizer.fft_len,
            "stft_step": localizer.stft_step, "music_win_size": localizer.music_win_size,
            "music_step": localizer.music_step, "src_num": localizer.src_num,
            "threshold_db": localizer.threshold, "weight_type": localizer.weight_type,
            "steering": localizer.steering, "window": localizer.window,
            "eigenvalue_weight": localizer.eigenvalue_weight,
            "min_freq": localizer.min_bin * localizer.df,
            "max_freq_exclusive": localizer.max_bin * localizer.df,
            "update_interval_seconds": localizer.music_step * localizer.stft_step / localizer.sample_rate,
            "directions": directions,
            "tracker": {"max_diff_deg": self.tracker.max_diff,
                        "min_interval_seconds": self.tracker.min_interval,
                        "angular_distance": "3d", "silence_basis": "missing_localization"},
            "gsc": {"enabled": bool(gsc_enabled), "mode": gsc_mode, "output": audio_output,
                    "adapt": gsc_adapt,
                    "filter_win_size": gsc_win_size, "filter_step": gsc_step,
                    "encoding": "pcm_s16le", "channels": 1,
                    "latency_samples": self.enhancer.latency_samples if self.enhancer else 0,
                    "pre_roll_samples": self.enhancer.history_samples if self.enhancer else 0},
            "transcription": self.transcriber.capability(),
            "source_history": {"enabled": True, "max_sources": 20,
                               "power_average": "linear_music_power", "direction_average": "3d_unit_vector"},
        }

    def source_history_snapshot(self):
        with self._lock:
            return self.source_history.snapshot()

    def _finish_source_history(self, reason):
        with self._processing_lock, self._lock:
            if self.source_history.finish(reason=reason):
                self._publish("source_history", self.source_history.snapshot())

    def _transcription_targets(self):
        if not self.enhancer:
            return []
        return [{**target, "sample_rate": self.localizer.sample_rate} for target in self.enhancer.targets]

    def _local_asr_changed(self, status):
        # Called from the local ASR manager's thread (and from set_engine): the same
        # lock order as update_transcription, processing lock before the publication lock.
        with self._processing_lock:
            self.transcriber.local_changed(status, self._transcription_targets())
            self._refresh_transcription_config()

    def _refresh_transcription_config(self):
        # Viewers read availability/reason from config, so a change is published like a
        # parameter change (the engine and the local server's state live there too).
        with self._lock:
            capability = self.transcriber.capability()
            if capability != self.config.get("transcription"):
                self.config = {**self.config, "transcription": capability}
                self._publish("config", self.config)

    def update_transcription(self, changes):
        """Enable/disable a live source's transcription, or transcribe-all, shared by all viewers.

        {stream_id, audio_stream_id, enabled} controls one source;
        {stream_id, auto_all} transcribes every localized source while true.
        {stream_id, language} changes the language ("ja", "en", ... or "auto"/null)
        of the running sessions and of later ones, without reconnecting them.
        {stream_id, engine?, local_backend?, local_host?, local_port?, restart?} switches between OpenAI ("openai")
        and the local ASR server ("local", backend "faster-whisper" or "qwen3-asr"),
        reconnecting the running sessions; restart=true reconnects (and restarts the
        local server) without a change.
        """
        engine_keys = {"engine", "local_backend", "restart", "local_host", "local_port"}
        if (isinstance(changes, dict) and "stream_id" in changes and len(changes) > 1
                and set(changes) - {"stream_id"} <= engine_keys):
            if changes["stream_id"] != self.stream_id:
                raise ValueError("The audio server has restarted; reconnect before changing the engine")
            restart = changes.get("restart", False)
            if not isinstance(restart, bool):
                raise ValueError("restart must be a boolean")
            with self._processing_lock:
                snapshot = self.transcriber.set_engine(changes.get("engine"), changes.get("local_backend"),
                                                       restart=restart, targets=self._transcription_targets(),
                                                       local_host=changes.get("local_host"),
                                                       local_port=changes.get("local_port"))
                self._refresh_transcription_config()
                return snapshot
        if isinstance(changes, dict) and set(changes) == {"stream_id", "language"}:
            if changes["stream_id"] != self.stream_id:
                raise ValueError("The audio server has restarted; reconnect before changing the language")
            with self._processing_lock:
                snapshot = self.transcriber.set_language(changes["language"])
                with self._lock:
                    self.config = {**self.config, "transcription": {
                        **self.config["transcription"], "language": snapshot["language"]}}
                return snapshot
        if isinstance(changes, dict) and set(changes) == {"stream_id", "auto_all"}:
            if changes["stream_id"] != self.stream_id:
                raise ValueError("The audio server has restarted; reconnect before enabling transcription")
            if not isinstance(changes["auto_all"], bool):
                raise ValueError("auto_all must be a boolean")
            with self._processing_lock:
                return self.transcriber.set_auto_all(changes["auto_all"], self._transcription_targets())
        if not isinstance(changes, dict) or set(changes) != {"stream_id", "audio_stream_id", "enabled"}:
            raise ValueError("Supply stream_id, audio_stream_id and enabled (or stream_id and auto_all, "
                             "or stream_id and language, or stream_id and engine/local_backend/restart)")
        if changes["stream_id"] != self.stream_id:
            raise ValueError("The audio server has restarted; reconnect before enabling transcription")
        key, enabled = changes["audio_stream_id"], changes["enabled"]
        if not isinstance(key, str) or not key or len(key) > 128 or not isinstance(enabled, bool):
            raise ValueError("audio_stream_id must be a string and enabled must be a boolean")
        with self._processing_lock:
            if enabled and self._state != "running":
                raise ValueError("Audio capture is not running")
            targets = self.enhancer.targets if self.enhancer else []
            target = next((item for item in targets if item["audio_stream_id"] == key), None)
            if enabled and target is None:
                raise ValueError("This enhanced source is no longer active")
            if target:
                target = {**target, "sample_rate": self.localizer.sample_rate}
            return self.transcriber.select(key, enabled, target)

    def configuration(self):
        """Return the current immutable-by-replacement configuration snapshot."""
        with self._lock:
            return self.config

    def update_parameters(self, changes):
        """Apply an atomic patch between input blocks and notify all viewers.

        No device, STFT, GSC or tracker clock is restarted. Lock ordering is
        processing first, publication second; HTTP status reads remain cheap.
        """
        if not isinstance(changes, dict) or not changes:
            raise ValueError("Supply a nonempty JSON object of parameters")
        normalized = {}
        allowed = {"input_gain_db", "min_freq", "max_freq", "music_src_num", "thresh", "min_deg", "max_deg",
                   "max_diff_deg", "min_interval_seconds"}
        for key, value in changes.items():
            if not isinstance(key, str):
                raise ValueError("Parameter names must be strings")
            name = key.replace("-", "_")
            if name not in allowed or name in normalized:
                raise ValueError(f"Unknown or duplicate parameter: {key}")
            try:
                finite = math.isfinite(value)
            except (TypeError, OverflowError):
                finite = False
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite:
                raise ValueError(f"{key} must be a finite number")
            normalized[name] = value
        with self._processing_lock:
            current = self.configuration()
            parameters = {**current["parameters"], **normalized}
            localizer = self.localizer
            input_gain_db = validate_input_gain(parameters["input_gain_db"])
            low, high = localizer.validate_parameters(
                min_freq=parameters["min_freq"], max_freq=parameters["max_freq"],
                src_num=parameters["music_src_num"], threshold=parameters["thresh"],
                min_deg=parameters["min_deg"], max_deg=parameters["max_deg"])
            validated_tracker = SourceTracker(max_diff=parameters["max_diff_deg"],
                                               min_interval=parameters["min_interval_seconds"])
            if parameters == current["parameters"]:
                return current
            # All validation finishes before any live state is changed.
            self.input_gain_db = input_gain_db
            localizer.configure(min_freq=parameters["min_freq"], max_freq=parameters["max_freq"],
                                src_num=parameters["music_src_num"], threshold=parameters["thresh"],
                                min_deg=parameters["min_deg"], max_deg=parameters["max_deg"])
            self.tracker.configure(max_diff=validated_tracker.max_diff,
                                   min_interval=validated_tracker.min_interval)
            if self.enhancer:
                self.enhancer.max_sources = localizer.src_num
            parameters = {key: int(value) if key == "music_src_num" else float(value)
                          for key, value in parameters.items()}
            updated = {**current, "config_revision": current["config_revision"] + 1,
                       "parameters": parameters, "src_num": localizer.src_num,
                       "threshold_db": localizer.threshold, "min_freq": low * localizer.df,
                       "max_freq_exclusive": high * localizer.df,
                       "active_direction_ids": [int(key) for key in localizer.active_direction_ids],
                       "tracker": {**current["tracker"], "max_diff_deg": self.tracker.max_diff,
                                   "min_interval_seconds": self.tracker.min_interval}}
            with self._lock:
                self.config = updated
                self._publish("config", updated)
            return updated

    def status(self):
        with self._lock:
            return {"stream_id": self.stream_id, "state": self._state, "error": self._error,
                    "sequence": self._sequence, "clients": len(self._subscribers),
                    "started_at": self._started_at}

    def _publish(self, event, payload):
        # Serialize once, outside the audio callback, for all connected clients.
        message = (event, json.dumps(payload, ensure_ascii=False, allow_nan=False))
        with self._lock:
            for queue in self._subscribers:
                try:
                    queue.put_nowait(message)
                except Full:
                    try:
                        queue.get_nowait()
                    except Empty:
                        pass
                    queue.put_nowait(message)

    def _set_state(self, state, error=None):
        with self._lock:
            self._state, self._error = state, error
            self._publish("status", self.status())

    def subscribe(self):
        """Return a queue and an atomic initial snapshot for a new viewer."""
        with self._lock:
            queue = Queue(maxsize=self.client_queue_size)
            self._subscribers.add(queue)
            initial = [("config", self.config), ("status", self.status())]
            if self._latest is not None:
                initial.append(("frame", self._latest))
                initial.extend(("audio", packet) for packet in self._latest_audio.values())
            initial.append(("transcription", self.transcriber.snapshot()))
            initial.append(("source_history", self.source_history.snapshot()))
            return queue, initial

    def unsubscribe(self, queue):
        with self._lock:
            self._subscribers.discard(queue)

    def start(self):
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("The audio service can only be started once")
            self._thread = threading.Thread(target=self._run, name="micarrayx-audio", daemon=True)
            self._thread.start()
        if self.transcriber.engine == "local":
            self.local_asr.ensure(self.transcriber.local_backend)

    def _publish_audio(self, packets):
        # Viewers and the transcriber receive the same signal (see --audio-output).
        for packet in packets:
            payload = {**packet, "stream_id": self.stream_id, "published_at": time.time(),
                       "config_revision": self.config["config_revision"]}
            with self._lock:
                self._latest_audio[packet["source_id"]] = payload
                self._publish("audio", payload)
            self.transcriber.feed(payload)

    def _run(self):
        try:
            with self.capture_factory(**self.capture_options) as capture:
                with self._lock:
                    self._started_at = datetime.now(timezone.utc).isoformat()
                self._set_state("running")
                for block in capture:
                    if self.stopping.is_set():
                        break
                    with self._processing_lock:
                        self._process_block(block)
            with self._processing_lock:
                if self.enhancer:
                    self._publish_audio(self.enhancer.flush())
            self._set_state("stopped")
        except Exception as exc:
            LOGGER.exception("Audio processing failed")
            self._set_state("error", str(exc))
        finally:
            self._finish_source_history("input_error" if self._state == "error" else "input_stopped")
            self.transcriber.finish()
            self.finished.set()

    def _process_block(self, block):
        # Gain precedes levels, MUSIC, GSC and transcription, as a preamp would.
        block = apply_input_gain(block, self.input_gain_db)
        started = time.perf_counter()
        results = self.localizer.process(block)
        music_ms = (time.perf_counter() - started) * 1000
        levels = channel_levels(block, sample_width=self.capture_options["sample_width"])
        # A capture block may contain several MUSIC windows. Advance
        # GSC only as far as each result before changing its targets.
        block_start = self.enhancer.input_samples if self.enhancer else 0
        offset = 0
        for result in results:
            tracked = self.tracker.process(result)
            gsc_started = time.perf_counter()
            initial_audio = []
            if self.enhancer:
                end = result.sample_end - block_start
                self._publish_audio(self.enhancer.feed(block[:, offset:end]))
                offset = end
                ended, initial_audio = self.enhancer.set_targets(tracked)
                self._publish_audio(ended)
                # Before initial_audio: a new source's pre-roll then reaches its transcriber.
                self.transcriber.auto_select(self._transcription_targets())
            gsc_ms = (time.perf_counter() - gsc_started) * 1000
            with self._lock:
                if self.source_history.update(tracked, self.enhancer.targets if self.enhancer else []):
                    self._publish("source_history", self.source_history.snapshot())
                self._sequence += 1
                frame = {"stream_id": self.stream_id, "sequence": self._sequence,
                         "config_revision": self.config["config_revision"],
                         "transcription_revision": self.transcriber.revision,
                         "source_history_revision": self.source_history.revision,
                         "published_at": time.time(), "result": tracked.to_dict(include_spectrum=True),
                         "levels": levels, "processing_ms": music_ms / len(results),
                         "gsc_processing_ms": gsc_ms,
                         "enhanced_sources": self.enhancer.targets if self.enhancer else []}
                self._latest = frame
                active = {source["source_id"] for source in frame["enhanced_sources"]}
                self._latest_audio = {key: packet for key, packet in self._latest_audio.items()
                                      if key in active}
                self._publish("frame", frame)
            self._publish_audio(initial_audio)
        if self.enhancer:
            self._publish_audio(self.enhancer.feed(block[:, offset:]))

    def stop(self):
        self.stopping.set()
        self.transcriber.finish()
        self.local_asr.stop()
        if self._thread is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                LOGGER.warning("Audio worker has not stopped yet")
        else:
            self.finished.set()
        if self._thread is None or not self._thread.is_alive():
            self._finish_source_history("input_error" if self._state == "error" else "input_stopped")


class MusicHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, service, *, heartbeat_seconds=5):
        self.service = service
        self.heartbeat_seconds = heartbeat_seconds
        super().__init__(address, MusicRequestHandler)


class MusicRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _headers(self, code, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, PATCH, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")

    def _json(self, code, value):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._headers(code, "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self._headers(204, "text/plain")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_PATCH(self):
        path = urlsplit(self.path).path
        if path not in ("/api/config", "/api/transcription"):
            self.close_connection = True
            self._json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            length = -1
        if not 0 <= length <= 16384:
            self.close_connection = True
            self._json(413 if length > 16384 else 411,
                       {"error": "A Content-Length between 0 and 16384 bytes is required"})
            return
        if self.headers.get_content_type() != "application/json":
            self.close_connection = True
            self._json(415, {"error": "Content-Type must be application/json"})
            return
        try:
            self.connection.settimeout(5)
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Incomplete JSON body")
            changes = json.loads(raw.decode("utf-8"))
            update = (self.server.service.update_transcription if path == "/api/transcription"
                      else self.server.service.update_parameters)
            updated = update(changes)
        except (ValueError, UnicodeDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except (TimeoutError, OSError):
            self.close_connection = True
        else:
            self._json(200, updated)

    def do_GET(self):
        path = urlsplit(self.path).path
        service = self.server.service
        if path == "/api/events":
            self._events()
        elif path == "/api/config":
            self._json(200, service.configuration())
        elif path == "/api/transcription":
            self._json(200, service.transcriber.snapshot())
        elif path == "/api/source-history":
            self._json(200, service.source_history_snapshot())
        elif path in ("/api/status", "/health"):
            status = service.status()
            self._json(503 if path == "/health" and status["state"] == "error" else 200, status)
        elif path == "/":
            self._json(200, {"name": "MicArrayX online MUSIC", "events": "/api/events",
                             "frontend": "Start visualize/run.sh to open the React UI"})
        else:
            self._json(404, {"error": "Not found"})

    def _events(self):
        service = self.server.service
        queue, initial = service.subscribe()
        try:
            self.connection.settimeout(10)
            self._headers(200, "text/event-stream; charset=utf-8")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.wfile.write(b"retry: 1500\n\n")
            for event, payload in initial:
                self._write_event(event, json.dumps(payload, ensure_ascii=False, allow_nan=False))
            self.wfile.flush()
            while not (service.stopping.is_set() and service.finished.is_set() and queue.empty()):
                try:
                    event, data = queue.get(timeout=self.server.heartbeat_seconds)
                except Empty:
                    self.wfile.write(b": heartbeat\n\n")
                else:
                    self._write_event(event, data)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass
        finally:
            self.close_connection = True
            service.unsubscribe(queue)

    def _write_event(self, event, data):
        self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode("utf-8"))

    def log_message(self, message, *args):
        LOGGER.info("%s %s", self.address_string(), message % args)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stream ALSA localization, MUSIC spectra and directional GSC audio over HTTP/SSE")
    parser.add_argument("tf_filename", nargs="?", help="HARK transfer-function archive (.zip)")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="micarrayx_capture")
    parser.add_argument("--sample-rate", type=int)
    parser.add_argument("--sample-width", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--input-gain-db", type=float, default=0.,
                        help="Software input gain in dB, -40 to 40; adjustable at runtime (default: 0)")
    parser.add_argument("--queue-size", type=int, default=64)
    parser.add_argument("--client-queue-size", type=int, default=32)
    parser.add_argument("--stft-win-size", type=int)
    parser.add_argument("--stft-step", type=int, default=128)
    parser.add_argument("--stft-window", choices=("conj", "hamming", "hanning", "rectangle"), default="conj",
                        help="MUSIC STFT window: conj is HARK's default complex window (default); "
                             "hamming restores the previous behavior")
    parser.add_argument("--min-freq", type=float, default=500)
    parser.add_argument("--max-freq", type=float, default=2800)
    parser.add_argument("--min-deg", type=float, default=-180.,
                        help="Minimum azimuth (degrees) whose transfer functions are searched (default: -180)")
    parser.add_argument("--max-deg", type=float, default=180.,
                        help="Maximum azimuth (degrees) whose transfer functions are searched (default: 180)")
    parser.add_argument("--music-src-num", type=int, default=2)
    parser.add_argument("--music-win-size", type=int, default=50)
    parser.add_argument("--music-step", type=int, default=50)
    parser.add_argument("--music-weight-type", choices=("uniform", "A"), default="uniform")
    parser.add_argument("--music-eigenvalue-weight", choices=("none", "normalized", "unnormalized"),
                        default="unnormalized",
                        help="Weight frequency bins by sqrt(largest eigenvalue): unnormalized as in HARK "
                             "(default; power scales with input level), normalized (level independent), "
                             "or none (previous unweighted average)")
    parser.add_argument("--music-steering", choices=("amplitude", "phase"), default="amplitude",
                        help="Steering vectors: amplitude uses the measured transfer function (default); "
                             "phase uses unit-magnitude phases only (previous behavior)")
    # With the default HARK-style eigenvalue weighting, simulated/virtual-mic test
    # WAVs have a ~30 dB floor; 50 dB separates their sources (see README).
    parser.add_argument("--thresh", type=float, default=50,
                        help="MUSIC peak threshold in dB (default: 50; level dependent with "
                             "--music-eigenvalue-weight unnormalized)")
    parser.add_argument("--tracker-max-diff", "--max-diff", type=float, default=10.,
                        help="Maximum 3-D direction difference for matching a source (degrees)")
    parser.add_argument("--tracker-min-interval", "--min-interval", type=float, default=1.,
                        help="Keep source IDs through undetected intervals up to this many seconds")
    parser.add_argument("--gsc-mode", choices=("ds", "mv"), default="ds")
    parser.add_argument("--gsc-win-size", type=int, default=50)
    parser.add_argument("--gsc-step", type=int, default=10)
    parser.add_argument("--gsc-adapt", choices=("target-absent", "always"), default="target-absent",
                        help="When the GSC canceller learns (with --audio-output gsc): target-absent = only from "
                             "audio in which that source was not detected, coefficients held while it speaks "
                             "(default); always = from the latest window, speaker included (can cancel the speaker)")
    parser.add_argument("--no-gsc", action="store_true", help="Disable directional audio enhancement and audio events")
    parser.add_argument("--transcribe-all", action="store_true",
                        help="Start with transcription of every localized source on (switchable from the UI)")
    parser.add_argument("--transcription-language", default="ja",
                        help="Transcription language (ISO-639-1, default: ja); 'auto' lets the model detect it")
    parser.add_argument("--transcription-gain-db", type=float, default=0.,
                        help="Gain applied only to the audio sent for transcription, before the energy gate "
                             "(dB, -20 to 60; default: 0). Raise it for quiet arrays such as TAMAGO")
    parser.add_argument("--transcription-threshold-db", type=float, default=-45.,
                        help="Local transcription energy gate in dBFS (default: -45)")
    parser.add_argument("--transcription-hysteresis-db", type=float, default=10.,
                        help="Once a turn has started it continues while frames stay this many dB below "
                             "--transcription-threshold-db, so a sentence's quieter end is not cut off (default: 10)")
    parser.add_argument("--transcription-dump-dir",
                        help="Save the audio of every transcription turn, exactly as sent "
                             "(24 kHz mono WAV, after the gain), into this directory")
    parser.add_argument("--audio-output", "--transcription-beam", dest="audio_output", choices=("ds", "gsc"),
                        default="gsc",
                        help="Per-source audio for playback, waveform/levels and transcription alike: "
                             "gsc = adaptive GSC output (default; with --gsc-adapt target-absent it learns only "
                             "while its source is absent, so it removes noise without cancelling the speaker), "
                             "ds = fixed delay-and-sum beam toward the source (no adaptation, less noise removal)")
    parser.add_argument("--transcription-engine", choices=TRANSCRIPTION_ENGINES, default="openai",
                        help="Where transcription runs: OpenAI Realtime, or the local ASR server "
                             "(transcription_server/, started and stopped by this server). "
                             "Switchable at runtime with PATCH /api/transcription {engine} (default: openai)")
    parser.add_argument("--local-asr-backend", choices=LOCAL_ASR_BACKENDS, default="faster-whisper",
                        help="Backend of the local ASR server (switchable at runtime; default: faster-whisper)")
    parser.add_argument("--local-asr-host", default="127.0.0.1",
                        help="Host of the local ASR server. On this machine it is started on demand; "
                             "on another machine it must already be running (default: 127.0.0.1)")
    parser.add_argument("--local-asr-port", type=int, default=8765,
                        help="Port of the local ASR server (default: 8765)")
    parser.add_argument("--local-asr-args", default="",
                        help="Extra arguments for transcription_server/run.sh, e.g. \"--device cpu --language ja\"")
    parser.add_argument("--transcription-silence", type=float, default=.6,
                        help="Quiet seconds before committing a transcription turn (default: 0.6)")
    parser.add_argument("--transcription-max-turn", type=float, default=12.,
                        help="Maximum transcription turn duration in seconds (default: 12)")
    args = parser.parse_args(argv)
    if not args.list_devices and not args.tf_filename:
        parser.error("TF_FILE is required unless --list-devices is used")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    service = server = None
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        if args.list_devices:
            print_devices()
            return
        if args.transcription_dump_dir:
            os.makedirs(args.transcription_dump_dir, exist_ok=True)
            LOGGER.info("Transcription turns are saved to %s", os.path.abspath(args.transcription_dump_dir))
        localizer = OnlineMUSIC(read_hark_tf(args.tf_filename), sample_rate=args.sample_rate,
                                fft_len=args.stft_win_size, stft_step=args.stft_step,
                                min_freq=args.min_freq, max_freq=args.max_freq,
                                src_num=args.music_src_num, music_win_size=args.music_win_size,
                                music_step=args.music_step, weight_type=args.music_weight_type,
                                steering=args.music_steering, window=args.stft_window,
                                eigenvalue_weight=args.music_eigenvalue_weight,
                                threshold=args.thresh, min_deg=args.min_deg, max_deg=args.max_deg)
        service = OnlineMusicService(localizer, device=args.device, sample_width=args.sample_width,
                                     chunk_size=args.chunk_size, queue_size=args.queue_size,
                                     client_queue_size=args.client_queue_size,
                                     gsc_enabled=not args.no_gsc, gsc_mode=args.gsc_mode,
                                     gsc_win_size=args.gsc_win_size, gsc_step=args.gsc_step,
                                     tracker_max_diff=args.tracker_max_diff,
                                     tracker_min_interval=args.tracker_min_interval,
                                     input_gain_db=args.input_gain_db,
                                     audio_output=args.audio_output,
                                     gsc_adapt=args.gsc_adapt.replace("-", "_"),
                                     local_asr={"host": args.local_asr_host, "port": args.local_asr_port,
                                                "extra_args": args.local_asr_args},
                                     transcription_options={"threshold_db": args.transcription_threshold_db,
                                                            "silence_seconds": args.transcription_silence,
                                                            "max_seconds": args.transcription_max_turn,
                                                            "gain_db": args.transcription_gain_db,
                                                            "hysteresis_db": args.transcription_hysteresis_db,
                                                            "dump_dir": args.transcription_dump_dir,
                                                            "engine": args.transcription_engine,
                                                            "local_backend": args.local_asr_backend,
                                                            "language": (None if args.transcription_language == "auto"
                                                                         else args.transcription_language)})
        if args.transcribe_all:
            service.transcriber.set_auto_all(True, [])
        server = MusicHTTPServer((args.host, args.port), service)
        def terminate(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, terminate)
        service.start()
        LOGGER.info("MUSIC server: http://%s:%s (SSE: /api/events)", args.host, args.port)
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        LOGGER.info("Stopping MUSIC server")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    finally:
        if service is not None:
            service.stop()
        if server is not None:
            server.server_close()
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    main()
