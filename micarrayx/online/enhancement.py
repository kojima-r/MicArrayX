"""Track localized directions and packetize their continuous GSC output.

The GSC algorithm lives in filter.gsc; this module manages stream lifetimes,
bounded input history, sample positions and transport representations only.
"""

import base64
import uuid

import numpy as np

from .gsc import OnlineGSC
from .tracker import TrackerResult


def audio_payload(samples, *, bins=128):
    """Encode mono PCM16LE and a min/max envelope of that exact PCM signal."""
    samples = np.asarray(samples).reshape(-1)
    pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2")
    normalized = pcm.astype(float) / 32768
    edges = np.linspace(0, len(pcm), min(bins, len(pcm)) + 1, dtype=int)
    minimum = [float(normalized[a:b].min()) for a, b in zip(edges[:-1], edges[1:])]
    maximum = [float(normalized[a:b].max()) for a, b in zip(edges[:-1], edges[1:])]
    rms = float(np.sqrt(np.mean(normalized ** 2))) if len(pcm) else 0
    peak = float(np.max(np.abs(normalized))) if len(pcm) else 0
    return {"encoding": "pcm_s16le", "channels": 1, "sample_count": len(pcm),
            "pcm_base64": base64.b64encode(pcm.tobytes()).decode("ascii"),
            "waveform": {"min": minimum, "max": maximum},
            "rms_dbfs": float(20 * np.log10(max(rms, 1e-6))),
            "peak_dbfs": float(20 * np.log10(max(peak, 1e-6))),
            "clipping": bool(np.any((samples >= 32767 / 32768) | (samples <= -1)))}


class DirectionalGSCBank:
    """One stateful OnlineGSC per retained source_id in TrackerResult.

    feed() consumes each input sample once. set_targets() is called at a MUSIC
    result's sample_end; a new direction replays a bounded training window so
    its adaptive coefficients can start learning immediately. Audio positions
    always refer to the shared capture timeline, including this pre-roll.
    Undetected tracks keep their processor and audio stream during the tracker's
    grace interval. A moving track retargets that same processor; only an expired
    source_id is flushed. max_sources limits detections, not retained tracks.
    """

    def __init__(self, tf_config, *, max_sources, **gsc_options):
        if not isinstance(max_sources, int) or max_sources < 1:
            raise ValueError("max_sources must be a positive integer")
        probe = OnlineGSC(tf_config, **gsc_options)
        self.tf_config, self.options = tf_config, gsc_options
        self.max_sources = max_sources
        self.channels, self.sample_rate = probe.channels, probe.sample_rate
        self.history_samples = probe.fft_len + (probe.filter_win_size - 1) * probe.stft_step
        self.latency_samples = probe.latency_samples
        self._history = np.empty((self.channels, 0))
        self.input_samples = 0
        self._streams = {}

    @property
    def targets(self):
        return [{**stream["source"], "audio_stream_id": stream["id"],
                 "mode": stream["processor"].filter.mode,
                 "latency_samples": self.latency_samples}
                for stream in self._streams.values()]

    def _packet(self, stream, samples, *, ended=False):
        processor = stream["processor"]
        stream["sequence"] += 1
        end = stream["origin"] + processor.output_samples
        return {**stream["source"], "audio_stream_id": stream["id"],
                "sequence": stream["sequence"], "sample_rate": self.sample_rate,
                "sample_start": end - samples.shape[1], "sample_end": end,
                "mode": processor.filter.mode, "filter_updates": processor.updates,
                "warming_up": not processor.filter.fitted, "ended": ended,
                **audio_payload(samples)}

    def feed(self, block):
        block = np.asarray(block)
        if (block.ndim != 2 or block.shape[0] != self.channels
                or np.iscomplexobj(block) or not np.isfinite(block).all()):
            raise ValueError(f"audio must have shape ({self.channels}, samples) with finite real values")
        if not block.shape[1]:
            return []
        self.input_samples += block.shape[1]
        self._history = np.concatenate((self._history, block), axis=1)[:, -self.history_samples:].copy()
        packets = []
        for stream in self._streams.values():
            output = stream["processor"].process(block)
            if output.shape[1]:
                packets.append(self._packet(stream, output))
        return packets

    def set_targets(self, result):
        """Consume a TrackerResult at its sample_end; return ended/new packets."""
        if not isinstance(result, TrackerResult):
            raise TypeError("GSC enhancement requires a TrackerResult")
        if result.sample_rate != self.sample_rate or result.sample_end != self.input_samples:
            raise ValueError("TrackerResult must match the GSC input sample rate and current sample_end")
        sources = result.tracks
        ids = [source["source_id"] for source in sources]
        if (len(result.sources) > self.max_sources or len(set(ids)) != len(ids)
                or any(not isinstance(key, (int, np.integer)) or key < 0 for key in ids)):
            raise ValueError("source_ids must be unique nonnegative integers; detections must not exceed max_sources")
        if not {source["source_id"] for source in result.sources}.issubset(ids):
            raise ValueError("every detected source_id must be present in tracks")
        if any(source["direction_id"] not in self.tf_config["tf"] for source in sources):
            raise ValueError("target direction_id must exist in the transfer functions")
        ended, started = [], []
        for key in list(self._streams):
            if key not in ids:
                stream = self._streams.pop(key)
                ended.append(self._packet(stream, stream["processor"].flush(), ended=True))
        for source in sources:
            key = source["source_id"]
            if key in self._streams:
                self._streams[key]["processor"].retarget(source["direction_id"])
                self._streams[key]["source"] = dict(source)
                continue
            stream = {"source": dict(source), "id": str(uuid.uuid4()), "sequence": 0,
                      "origin": self.input_samples - self._history.shape[1],
                      "processor": OnlineGSC(self.tf_config, direction_id=source["direction_id"], **self.options)}
            self._streams[key] = stream
            output = stream["processor"].process(self._history)
            if output.shape[1]:
                started.append(self._packet(stream, output))
        return ended, started

    def flush(self):
        return [self._packet(stream, stream["processor"].flush(), ended=True)
                for stream in self._streams.values()]
