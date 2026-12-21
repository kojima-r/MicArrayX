"""Start, stop and watch the local ASR server (transcription_server/) for the online server.

The local server's backend (faster-whisper or Qwen3-ASR) is chosen when it starts,
and the two live in separate virtual environments, so switching backends means
restarting the process. This class owns that process: it runs
``transcription_server/run.sh --backend B --host H --port P``, forwards its output to
the log, and waits on ``GET /health`` until the model is loaded and warmed up
(minutes on CPU, the first time including the download).

A server already listening on the port that this class did not start (started by
hand, say) is used as it is when its backend matches, and reported otherwise:
it is never killed from here.
"""

from collections import deque
import json
import logging
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen

LOGGER = logging.getLogger(__name__)
BACKENDS = ("faster-whisper", "qwen3-asr")
DEFAULT_ROOT = Path(__file__).resolve().parents[2]
READY_TIMEOUT_SECONDS = 1800.


def check_backend(backend):
    if backend not in BACKENDS:
        raise ValueError(f"local ASR backend must be one of {', '.join(BACKENDS)}")
    return backend


def netloc(host, port):
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def check_address(host, port):
    """A bare host name/IP and a TCP port; raise ValueError otherwise."""
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9.\-:\[\]]{1,253}", host.strip()):
        raise ValueError("local ASR host must be a host name or IP address")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("local ASR port must be an integer between 1 and 65535")
    host = host.strip()
    # http://[::1]:8765 needs the brackets, a bare "::1" is given without them.
    return (host[1:-1] if host.startswith("[") and host.endswith("]") else host), port


def fetch_health(host, port, timeout=1.):
    """The local server's /health JSON, or None if nothing answers."""
    try:
        with urlopen(f"http://{netloc(host, port)}/health", timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except (URLError, OSError, ValueError):
        return None


class LocalASRProcess:
    def __init__(self, *, root=DEFAULT_ROOT, host="127.0.0.1", port=8765, extra_args="",
                 on_change=None, popen=subprocess.Popen, health=fetch_health, killpg=os.killpg,
                 ready_timeout=READY_TIMEOUT_SECONDS, poll_seconds=.5):
        host, port = check_address(host, int(port))
        self.root, self.host, self.port = Path(root), host, port
        self.extra_args = shlex.split(extra_args) if isinstance(extra_args, str) else list(extra_args)
        self.on_change = on_change
        self.popen, self.health, self.killpg = popen, health, killpg
        self.ready_timeout, self.poll_seconds = ready_timeout, poll_seconds
        self.lock = threading.Lock()
        self.process = None
        self.generation = 0
        self.backend = None
        self.state = "stopped"
        self.managed = False
        self.model = None
        self.error = None
        self.log = deque(maxlen=40)

    @property
    def url(self):
        return f"ws://{netloc(self.host, self.port)}/v1/realtime?intent=transcription"

    def status(self):
        with self.lock:
            return {"backend": self.backend, "state": self.state, "managed": self.managed,
                    "model": self.model, "error": self.error, "host": self.host, "port": self.port,
                    "pid": self.process.pid if self.process and self.process.poll() is None else None}

    def _set(self, generation, **changes):
        with self.lock:
            if generation != self.generation:
                return False  # superseded by a later ensure()/stop()
            for key, value in changes.items():
                setattr(self, key, value)
        if self.on_change:
            self.on_change(self.status())
        return True

    def ensure(self, backend, *, restart=False):
        """Make the server run `backend`; returns at once, readiness is reported via on_change."""
        check_backend(backend)
        with self.lock:
            if (not restart and backend == self.backend
                    and self.state in {"starting", "ready"}):
                return
            self.generation += 1
            generation = self.generation
            previous = self.process
            self.process, self.backend, self.state = None, backend, "starting"
            self.managed, self.model, self.error = False, None, None
        if self.on_change:
            self.on_change(self.status())
        threading.Thread(target=self._start, args=(generation, backend, previous, restart),
                         name="local-asr", daemon=True).start()

    def _start(self, generation, backend, previous, restart):
        self._terminate(previous)
        if previous is not None:
            # Let the old process release the port before probing it.
            deadline = time.monotonic() + 10
            while self.health(self.host, self.port) and time.monotonic() < deadline:
                time.sleep(.2)
        found = self.health(self.host, self.port)
        if found:
            name = str(found.get("backend", ""))
            if name.startswith(backend + "/") and not restart:
                LOGGER.info("local ASR: using the server already running on port %s (%s)", self.port, name)
                self._set(generation, state="ready", model=name, managed=False)
            else:
                self._set(generation, state="error", model=name or None, error=(
                    f"Port {self.port} is used by a local ASR server that this server did not start "
                    f"({name or 'unknown backend'}). Stop it, or select its backend."))
            return
        if self.host not in {"127.0.0.1", "localhost", "::1"}:
            # A server on another machine cannot be started from here; it must already run.
            self._set(generation, state="error", error=(
                f"No local ASR server answers at {self.host}:{self.port}; start it on that machine "
                f"(transcription_server/run.sh --backend {backend} --host 0.0.0.0)"))
            return
        script = self.root / "transcription_server" / "run.sh"
        if not script.is_file():
            self._set(generation, state="error", error=f"{script} was not found")
            return
        command = ["sh", str(script), "--backend", backend, "--host", self.host,
                   "--port", str(self.port), *self.extra_args]
        LOGGER.info("local ASR: starting %s", " ".join(shlex.quote(part) for part in command))
        try:
            process = self.popen(command, cwd=str(self.root), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 bufsize=1, start_new_session=True)
        except OSError as exc:
            self._set(generation, state="error", error=f"Could not start the local ASR server ({exc})")
            return
        # Report the pid / managed flag now: the model load can take minutes.
        if not self._set(generation, process=process, managed=True):
            self._terminate(process)  # superseded while it was being started
            return
        threading.Thread(target=self._pump, args=(process,), name="local-asr-log", daemon=True).start()
        deadline = time.monotonic() + self.ready_timeout
        while time.monotonic() < deadline:
            with self.lock:
                if generation != self.generation:
                    return
            code = process.poll()
            if code is not None:
                tail = " | ".join(list(self.log)[-3:])
                self._set(generation, state="error",
                          error=f"The local ASR server exited (code {code}){': ' + tail if tail else ''}")
                return
            found = self.health(self.host, self.port)
            if found and found.get("state") == "ready":
                LOGGER.info("local ASR ready: %s", found.get("backend"))
                self._set(generation, state="ready", model=found.get("backend"))
                threading.Thread(target=self._watch, args=(generation, process),
                                 name="local-asr-watch", daemon=True).start()
                return
            time.sleep(self.poll_seconds)
        self._set(generation, state="error", error="The local ASR server did not become ready in time")
        self._terminate(process)

    def _watch(self, generation, process):
        code = process.wait()
        self._set(generation, state="error", error=f"The local ASR server exited (code {code})")

    def _pump(self, process):
        for line in process.stdout:
            line = line.rstrip()
            if line:
                self.log.append(line[-300:])
                LOGGER.info("[local-asr] %s", line)

    def _terminate(self, process):
        if process is None or process.poll() is not None:
            return
        LOGGER.info("local ASR: stopping pid %s", process.pid)
        try:
            self.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                self.killpg(process.pid, signal.SIGKILL)
            except OSError:
                process.kill()
            process.wait(timeout=5)

    def set_address(self, host, port):
        """Point at another host/port. Stops the process started here (it listens on the old
        address); the next ensure() starts or finds the server at the new one.
        Returns whether anything changed."""
        host, port = check_address(host, port)
        with self.lock:
            if (host, port) == (self.host, self.port):
                return False
            self.generation += 1
            process, self.process = self.process, None
            self.host, self.port = host, port
            self.state, self.managed, self.model, self.error = "stopped", False, None, None
        LOGGER.info("local ASR address -> %s", netloc(host, port))
        self._terminate(process)
        if self.on_change:
            self.on_change(self.status())
        return True

    def stop(self):
        """Stop the process this class started (never one it found running)."""
        with self.lock:
            self.generation += 1
            process, self.process = self.process, None
            self.state, self.managed, self.model, self.error = "stopped", False, None, None
        self._terminate(process)
        if self.on_change:
            self.on_change(self.status())
