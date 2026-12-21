"""Switching transcription between OpenAI and the local ASR server, with no processes or network."""

import io
import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from micarrayx.online.local_asr import LocalASRProcess
from micarrayx.online.music import OnlineMUSIC
from micarrayx.online.server import MusicHTTPServer, OnlineMusicService
from micarrayx.online.transcription import REALTIME_URL, SourceTranscriber

from test_online_transcription import FakeWorker, target, wait_for


class FakeProcess:
    def __init__(self, lines=(), exit_code=None):
        self.pid = 4242
        self.stdout = io.StringIO("".join(line + "\n" for line in lines))
        self.code = exit_code
        self.exited = threading.Event()
        if exit_code is not None:
            self.exited.set()

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        self.exited.wait(timeout)
        return self.code

    def end(self, code=0):
        self.code = code
        self.exited.set()

    terminate = kill = end


class Rig:
    """A LocalASRProcess whose processes and /health are fakes."""

    def __init__(self, tmp_path, *, external=None, exits=False):
        (tmp_path / "transcription_server").mkdir()
        (tmp_path / "transcription_server" / "run.sh").write_text("")
        self.commands, self.processes, self.killed, self.changes = [], [], [], []
        self.ready_backend = None
        self.external = external
        self.exits = exits
        self.asr = LocalASRProcess(root=tmp_path, port=8799, extra_args="--device cpu",
                                   popen=self.popen, health=self.health, killpg=self.killpg,
                                   on_change=self.changes.append, poll_seconds=.01)

    def popen(self, command, **options):
        assert options["start_new_session"] and options["cwd"]
        self.commands.append(command)
        process = FakeProcess(["loading model", "boom"], exit_code=3 if self.exits else None)
        self.processes.append(process)
        return process

    def health(self, host, port):
        assert (host, port) == ("127.0.0.1", 8799)
        if self.external:
            return {"state": "ready", "backend": self.external}
        live = [process for process in self.processes if process.poll() is None]
        if live and self.ready_backend:
            return {"state": "ready", "backend": self.ready_backend}
        return None

    def killpg(self, pid, signum):
        self.killed.append(signum)
        next(process for process in self.processes if process.poll() is None).end(-signum)


def test_local_server_is_started_with_the_backend_and_reported_ready(tmp_path):
    rig = Rig(tmp_path)
    rig.asr.ensure("qwen3-asr")
    assert rig.changes[0]["state"] == "starting" and rig.changes[0]["backend"] == "qwen3-asr"
    wait_for(lambda: rig.commands)
    command = rig.commands[0]
    assert command[1].endswith("transcription_server/run.sh")
    assert command[2:] == ["--backend", "qwen3-asr", "--host", "127.0.0.1", "--port", "8799", "--device", "cpu"]
    time.sleep(.05)
    assert rig.asr.status()["state"] == "starting"  # loading: /health not ready yet
    assert rig.changes[-1]["managed"] and rig.changes[-1]["pid"] == 4242  # reported while loading
    rig.ready_backend = "qwen3-asr/Qwen/Qwen3-ASR-0.6B"
    wait_for(lambda: rig.asr.status()["state"] == "ready")
    status = rig.asr.status()
    assert status["managed"] and status["model"] == "qwen3-asr/Qwen/Qwen3-ASR-0.6B" and status["pid"] == 4242
    assert rig.asr.url == "ws://127.0.0.1:8799/v1/realtime?intent=transcription"
    # Same backend again is a no-op; another backend replaces the process.
    rig.asr.ensure("qwen3-asr")
    assert len(rig.commands) == 1
    rig.ready_backend = "faster-whisper/turbo"
    rig.asr.ensure("faster-whisper")
    wait_for(lambda: rig.asr.status()["state"] == "ready")
    assert rig.killed and rig.processes[0].poll() is not None
    assert rig.commands[1][3] == "faster-whisper"
    rig.asr.stop()
    assert rig.asr.status()["state"] == "stopped" and rig.processes[1].poll() is not None


def test_a_crashing_local_server_is_an_error_with_its_last_output(tmp_path):
    rig = Rig(tmp_path, exits=True)
    rig.asr.ensure("faster-whisper")
    wait_for(lambda: rig.asr.status()["state"] == "error")
    assert "exited (code 3)" in rig.asr.status()["error"] and "boom" in rig.asr.status()["error"]


@pytest.mark.parametrize("found,state", [("qwen3-asr/Qwen/Qwen3-ASR-1.7B", "ready"),
                                         ("faster-whisper/turbo", "error")])
def test_a_server_started_by_hand_is_used_only_when_its_backend_matches(tmp_path, found, state):
    rig = Rig(tmp_path, external=found)
    rig.asr.ensure("qwen3-asr")
    wait_for(lambda: rig.asr.status()["state"] == state)
    assert rig.commands == []  # nothing started, and nothing of someone else's killed
    assert rig.asr.status()["managed"] is False
    if state == "error":
        assert "did not start" in rig.asr.status()["error"]
    rig.asr.stop()
    assert rig.killed == []


def test_a_remote_server_is_never_started_from_here(tmp_path):
    rig = Rig(tmp_path)
    rig.asr.host = "192.0.2.10"
    rig.asr.health = lambda host, port: None
    rig.asr.ensure("faster-whisper")
    wait_for(lambda: rig.asr.status()["state"] == "error")
    assert rig.commands == [] and "start it on that machine" in rig.asr.status()["error"]


def test_unknown_backend_and_port_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        Rig(tmp_path).asr.ensure("whisper.cpp")
    with pytest.raises(ValueError):
        LocalASRProcess(port=0)


class FakeLocal:
    url = "ws://127.0.0.1:8799/v1/realtime?intent=transcription"

    def __init__(self):
        self.calls = []
        self.state = {"state": "stopped", "backend": None, "model": None, "error": None}
        self.on_change = None

    def status(self):
        return dict(self.state)

    def ensure(self, backend, restart=False):
        self.calls.append(("ensure", backend, restart))
        self.state = {**self.state, "state": "starting", "backend": backend}

    def stop(self):
        self.calls.append(("stop",))
        self.state = {**self.state, "state": "stopped"}


def test_engine_switch_reconnects_running_sessions_on_the_new_engine():
    local = FakeLocal()
    events = []
    transcriber = SourceTranscriber("stream", lambda *event: events.append(event), threading.RLock(),
                                    api_key="openai-key", worker_factory=FakeWorker, local=local)
    transcriber.select("audio-0", True, target(0))
    first = transcriber.workers["audio-0"]
    assert first.options["url"] == REALTIME_URL and first.options["api_key"] == "openai-key"
    snapshot = transcriber.set_engine("local", "qwen3-asr", targets=[target(0)])
    assert first.closed and "audio-0" not in transcriber.workers
    assert local.calls == [("ensure", "qwen3-asr", False)]
    assert snapshot["engine"] == "local" and snapshot["local_backend"] == "qwen3-asr"
    # While the model loads, nothing can start, and the snapshot says why.
    transcriber.local_changed(local.status(), [target(0)])
    assert not transcriber.available and "起動中" in transcriber.reason
    with pytest.raises(ValueError, match="起動中"):
        transcriber.select("audio-1", True, target(1))
    # Ready: the source that was being transcribed is started again, on the local server.
    local.state = {"state": "ready", "backend": "qwen3-asr", "model": "qwen3-asr/Qwen/Qwen3-ASR-0.6B"}
    transcriber.local_changed(local.status(), [target(0)])
    second = transcriber.workers["audio-0"]
    assert second is not first and second.started
    assert second.options["url"] == local.url and second.options["api_key"] == ""
    assert transcriber.snapshot()["model"] == "qwen3-asr/Qwen/Qwen3-ASR-0.6B"
    # Back to OpenAI: the local process is stopped, the session moves at once.
    transcriber.set_engine("openai", targets=[target(0)])
    assert local.calls[-1] == ("stop",)
    third = transcriber.workers["audio-0"]
    assert second.closed and third.options["url"] == REALTIME_URL
    # No change is a no-op; restart reconnects anyway.
    transcriber.set_engine("openai", targets=[target(0)])
    assert transcriber.workers["audio-0"] is third
    transcriber.set_engine(restart=True, targets=[target(0)])
    assert third.closed and transcriber.workers["audio-0"] is not third


def test_a_source_that_ended_during_the_switch_is_not_restarted():
    local = FakeLocal()
    transcriber = SourceTranscriber("stream", lambda *_: None, threading.RLock(), api_key="k",
                                    worker_factory=FakeWorker, local=local)
    transcriber.select("audio-0", True, target(0))
    transcriber.set_engine("local", targets=[target(0)])
    local.state = {"state": "ready", "backend": "faster-whisper", "model": "faster-whisper/turbo"}
    transcriber.local_changed(local.status(), [])  # audio-0 has expired meanwhile
    assert "audio-0" not in transcriber.workers


@pytest.mark.parametrize("engine,backend", [("azure", None), (None, "whisper.cpp")])
def test_invalid_engine_settings_are_rejected(engine, backend):
    transcriber = SourceTranscriber("stream", lambda *_: None, threading.RLock(), api_key="k",
                                    worker_factory=FakeWorker, local=FakeLocal())
    with pytest.raises(ValueError):
        transcriber.set_engine(engine, backend)


def test_http_engine_patch_switches_and_reports_the_local_server(tf_config):
    local = FakeLocal()
    ensure = local.ensure
    def ready_at_once(backend, restart=False):
        ensure(backend, restart)
        local.state = {"state": "ready", "backend": backend, "model": f"{backend}/test", "error": None}
        local.on_change(local.status())
    local.ensure = ready_at_once
    service = OnlineMusicService(OnlineMUSIC(tf_config, sample_rate=22050, music_win_size=3, music_step=2),
                                 transcription_options={"api_key": "k", "worker_factory": FakeWorker},
                                 local_asr=local)
    server = MusicHTTPServer(("127.0.0.1", 0), service)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    patch = lambda body: urlopen(Request(f"{base}/api/transcription", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"}, method="PATCH"))
    try:
        with urlopen(f"{base}/api/transcription") as response:
            assert json.load(response)["engine"] == "openai"
        with patch({"stream_id": service.stream_id, "engine": "local", "local_backend": "qwen3-asr"}) as response:
            snapshot = json.load(response)
        assert snapshot["engine"] == "local" and snapshot["available"] is True
        assert snapshot["local"]["state"] == "ready" and snapshot["model"] == "qwen3-asr/test"
        with urlopen(f"{base}/api/config") as response:
            config = json.load(response)["transcription"]
        assert config["engine"] == "local" and config["local_backend"] == "qwen3-asr"
        with patch({"stream_id": service.stream_id, "restart": True}) as response:
            assert json.load(response)["engine"] == "local"
        assert local.calls[-1] == ("ensure", "qwen3-asr", True)
        for bad in [{"stream_id": "stale", "engine": "local"}, {"stream_id": service.stream_id, "engine": "x"},
                    {"stream_id": service.stream_id, "restart": "yes"}]:
            with pytest.raises(HTTPError) as error:
                patch(bad)
            assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)
        service.stop()
    assert local.calls[-1] == ("stop",)


def test_moving_the_local_server_stops_the_old_process_and_reconnects_at_the_new_address(tmp_path):
    rig = Rig(tmp_path)
    rig.ready_backend = "faster-whisper/small"
    rig.asr.ensure("faster-whisper")
    wait_for(lambda: rig.asr.status()["state"] == "ready")
    assert rig.asr.set_address("127.0.0.1", 8799) is False  # unchanged
    rig.asr.health = lambda host, port: (
        {"state": "ready", "backend": "faster-whisper/small"} if port == 8800
        and any(p.poll() is None for p in rig.processes) else None)
    assert rig.asr.set_address("localhost", 8800) is True
    assert rig.processes[0].poll() is not None and rig.asr.status()["state"] == "stopped"
    assert rig.asr.url == "ws://localhost:8800/v1/realtime?intent=transcription"
    rig.asr.ensure("faster-whisper")
    wait_for(lambda: rig.asr.status()["state"] == "ready")
    assert rig.commands[-1][rig.commands[-1].index("--port") + 1] == "8800"
    assert LocalASRProcess(host="::1").url == "ws://[::1]:8765/v1/realtime?intent=transcription"
    for host, port in [("bad host", 1), ("h/x", 1), ("localhost", 0), ("localhost", "8765")]:
        with pytest.raises(ValueError):
            rig.asr.set_address(host, port)


class MovableLocal(FakeLocal):
    def __init__(self):
        super().__init__()
        self.host, self.port = "127.0.0.1", 8765

    @property
    def url(self):
        return f"ws://{self.host}:{self.port}/v1/realtime?intent=transcription"

    def set_address(self, host, port):
        self.calls.append(("move", host, port))
        self.host, self.port = host, port
        return True


def test_engine_patch_moves_the_local_server_and_reconnects_only_when_in_use():
    local = MovableLocal()
    transcriber = SourceTranscriber("stream", lambda *_: None, threading.RLock(), api_key="k",
                                    worker_factory=FakeWorker, local=local)
    transcriber.select("audio-0", True, target(0))
    first = transcriber.workers["audio-0"]
    # While OpenAI is in use, a new address is only remembered.
    transcriber.set_engine(local_host="192.0.2.5", local_port=9000, targets=[target(0)])
    assert local.calls == [("move", "192.0.2.5", 9000)]
    assert transcriber.workers["audio-0"] is first and not first.closed
    transcriber.set_engine("local", targets=[target(0)])
    local.state = {"state": "ready", "backend": "faster-whisper", "model": "faster-whisper/small"}
    transcriber.local_changed(local.status(), [target(0)])
    second = transcriber.workers["audio-0"]
    assert second.options["url"].startswith("ws://192.0.2.5:9000/")
    # In use: moving reconnects the sessions at the new address.
    transcriber.set_engine(local_port=9001, targets=[target(0)])
    assert second.closed and local.calls[-2:] == [("move", "192.0.2.5", 9001), ("ensure", "faster-whisper", False)]
    local.state = {**local.state, "state": "ready"}
    transcriber.local_changed(local.status(), [target(0)])
    assert transcriber.workers["audio-0"].options["url"].startswith("ws://192.0.2.5:9001/")
    with pytest.raises(ValueError):
        transcriber.set_engine(local_port=70000)
