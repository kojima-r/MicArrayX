"""Local WebSocket subset of the OpenAI Realtime transcription protocol."""

import argparse
import asyncio
import hmac
from http import HTTPStatus
import json
import logging
import math
import os
import signal
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .recognizer import FasterWhisperRecognizer, InferenceScheduler
from .session import TranscriptionSession

LOGGER = logging.getLogger(__name__)


class LocalTranscriptionServer:
    def __init__(self, recognizer, *, host="127.0.0.1", port=8765, api_key=None,
                 max_connections=8, max_queue=32, partial_interval=.5,
                 min_partial_seconds=1., max_buffer_seconds=64., max_pending_turns=4):
        for value, low, high, name in [
            (partial_interval, .1, 10, "partial_interval"),
            (min_partial_seconds, .1, 30, "min_partial_seconds"),
            (max_buffer_seconds, .1, 300, "max_buffer_seconds"),
        ]:
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
        for value, high, name in [(max_connections, 128, "max_connections"),
                                   (max_pending_turns, 8, "max_pending_turns")]:
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= high:
                raise ValueError(f"{name} must be an integer between 1 and {high}")
        self.host, self.port, self.api_key = host, port, api_key
        self.max_connections = max_connections
        self.scheduler = InferenceScheduler(recognizer, max_queue=max_queue)
        self.options = dict(partial_interval=partial_interval, min_partial_seconds=min_partial_seconds,
                            max_buffer_seconds=max_buffer_seconds, max_pending_turns=max_pending_turns)
        self.sessions = set()
        self.listener = None

    def health(self):
        return {"state": "ready", "backend": self.scheduler.recognizer.name,
                "connections": len(self.sessions), "max_connections": self.max_connections}

    def _request(self, connection, request):
        path = urlsplit(request.path)
        if path.path == "/health":
            response = connection.respond(HTTPStatus.OK, json.dumps(self.health()))
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json"
            return response
        if path.path != "/v1/realtime":
            return connection.respond(HTTPStatus.NOT_FOUND, "Not found\n")
        if parse_qs(path.query).get("intent") != ["transcription"]:
            return connection.respond(HTTPStatus.BAD_REQUEST, "intent=transcription is required\n")
        if self.api_key:
            supplied = request.headers.get_all("Authorization")
            if len(supplied) != 1 or not hmac.compare_digest(supplied[0].encode(), ("Bearer " + self.api_key).encode()):
                return connection.respond(HTTPStatus.UNAUTHORIZED, "Invalid local API key\n")
        return None

    async def _handle(self, socket):
        session = TranscriptionSession(socket, self.scheduler, **self.options)
        if len(self.sessions) >= self.max_connections:
            await session.error("server_busy", "Local ASR connection limit exceeded")
            await socket.close(code=1013, reason="server_busy")
            return
        self.sessions.add(session)
        try:
            await session.run()
        except ConnectionClosed:
            pass
        except Exception as exc:
            # Request bodies and authorization headers are not logged.
            LOGGER.error("Transcription connection failed (%s)", type(exc).__name__)
            await socket.close(code=1011, reason="server_error")
        finally:
            await session.close()
            self.sessions.discard(session)

    async def start(self):
        self.scheduler.start()
        try:
            self.listener = await serve(self._handle, self.host, self.port,
                                        process_request=self._request,
                                        compression=None, max_size=256 * 1024, max_queue=16,
                                        ping_interval=20, ping_timeout=10, close_timeout=1)
        except BaseException:
            await self.scheduler.close()
            raise
        self.port = self.listener.sockets[0].getsockname()[1]
        return self

    async def close(self):
        if self.listener:
            self.listener.close()
            await self.listener.wait_closed()
        await self.scheduler.close()


async def run_server(recognizer, args):
    server = LocalTranscriptionServer(
        recognizer, host=args.host, port=args.port,
        api_key=os.environ.get("TRANSCRIPTION_SERVER_API_KEY"),
        max_connections=args.max_connections, max_queue=args.queue_size,
        partial_interval=args.partial_interval, min_partial_seconds=args.min_partial_seconds,
        max_buffer_seconds=args.max_buffer_seconds, max_pending_turns=args.max_pending_turns)
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stopped.set)
    try:
        await server.start()
        LOGGER.info("Local transcription ready: ws://%s:%s/v1/realtime?intent=transcription",
                    args.host, server.port)
        await stopped.wait()
    finally:
        await server.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--backend", choices=("faster-whisper", "qwen3-asr"), default="faster-whisper")
    parser.add_argument("--model", help="Model name or local directory; default on GPU turbo / Qwen/Qwen3-ASR-1.7B, on CPU small / Qwen/Qwen3-ASR-0.6B")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--compute-type", choices=("default", "auto", "float16", "bfloat16", "float32", "int8", "int8_float16"), default="default")
    parser.add_argument("--language", default="auto", help="Language code, e.g. ja or en; Qwen also accepts language names")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--download-root")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Qwen3-ASR output token limit (default 512)")
    parser.add_argument("--partial-interval", type=float, default=.5)
    parser.add_argument("--min-partial-seconds", type=float, default=1.)
    parser.add_argument("--max-connections", type=int, default=8)
    parser.add_argument("--queue-size", type=int, default=32)
    parser.add_argument("--max-buffer-seconds", type=float, default=64.)
    parser.add_argument("--max-pending-turns", type=int, default=4)
    parser.add_argument("--verbose", action="store_true", help="Log inference timing and partial/final transcripts, with session/item IDs")
    args = parser.parse_args(argv)
    # The default model depends on the device it ends up on (GPU: turbo / Qwen3-ASR-1.7B,
    # CPU: small / Qwen3-ASR-0.6B), known only once the runtime is imported, so None is
    # passed on and each recognizer chooses.
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.device_index < 0 or min(args.beam_size, args.cpu_threads) < 1:
        parser.error("device-index must be nonnegative; beam-size and cpu-threads must be positive")
    if not 1 <= args.max_new_tokens <= 8192:
        parser.error("--max-new-tokens must be between 1 and 8192")
    if args.backend == "faster-whisper" and args.compute_type == "bfloat16":
        parser.error("bfloat16 is available with --backend qwen3-asr")
    if args.backend == "qwen3-asr" and args.compute_type in {"int8", "int8_float16"}:
        parser.error("Qwen3-ASR supports float16, bfloat16 or float32")
    # Validate capacity/timing options before downloading or loading model weights.
    try:
        LocalTranscriptionServer(None, max_connections=args.max_connections, max_queue=args.queue_size,
                                 partial_interval=args.partial_interval, min_partial_seconds=args.min_partial_seconds,
                                 max_buffer_seconds=args.max_buffer_seconds, max_pending_turns=args.max_pending_turns)
    except ValueError as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if args.verbose:
        logging.getLogger("transcription_server").setLevel(logging.DEBUG)
        LOGGER.setLevel(logging.DEBUG)
    # The websockets debug logger can include authorization headers/audio frames.
    logging.getLogger("websockets").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    try:
        LOGGER.info("Loading and warming local ASR model: %s (%s)",
                    args.model or "default for the device", args.backend)
        options = dict(device=args.device, device_index=args.device_index,
            compute_type=args.compute_type, language=None if args.language == "auto" else args.language,
            cpu_threads=args.cpu_threads,
            download_root=args.download_root, local_files_only=args.local_files_only)
        if args.backend == "qwen3-asr":
            from .qwen_recognizer import Qwen3ASRRecognizer
            recognizer = Qwen3ASRRecognizer(args.model, max_new_tokens=args.max_new_tokens, **options)
        else:
            recognizer = FasterWhisperRecognizer(args.model, beam_size=args.beam_size, **options)
        recognizer.warmup()
        asyncio.run(run_server(recognizer, args))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        parser.exit(1, f"Local ASR startup failed ({type(exc).__name__}): {exc}\n")


if __name__ == "__main__":
    main()
