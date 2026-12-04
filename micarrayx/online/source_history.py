"""Bounded completed-source summaries, computed from all tracked detections."""

from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from .tracker import TrackerResult

DB_TO_LOG = math.log(10) / 10


def direction(source):
    return {"azimuth_deg": float(source["azimuth_deg"]),
            "elevation_deg": float(source.get("elevation_deg", 0.))}


@dataclass
class SourceStatistics:
    source_id: int
    sample_rate: int
    sample_start: int
    start_direction: dict
    end_direction: dict
    sample_end: int
    audio_stream_id: str | None = None
    observation_count: int = 0
    power_count: int = 0
    log_power_sum: float = -math.inf
    vector_sum: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def observe(self, source, sample_end):
        self.end_direction = direction(source)
        self.sample_end = int(sample_end)
        self.observation_count += 1
        azimuth, elevation = map(math.radians, self.end_direction.values())
        self.vector_sum += [math.cos(elevation) * math.cos(azimuth),
                            math.cos(elevation) * math.sin(azimuth), math.sin(elevation)]
        power = source.get("power_db")
        if isinstance(power, (int, float, np.integer, np.floating)) and math.isfinite(power):
            self.log_power_sum = float(np.logaddexp(self.log_power_sum, float(power) * DB_TO_LOG))
            self.power_count += 1

    def completed(self, sample_end, reason):
        norm = np.linalg.norm(self.vector_sum)
        mean_direction = None
        if norm > self.observation_count * 1e-12:
            x, y, z = self.vector_sum
            horizontal = math.hypot(x, y)
            mean_direction = {
                "azimuth_deg": float(math.degrees(math.atan2(y, x))) if horizontal > norm * 1e-12 else None,
                "elevation_deg": float(math.degrees(math.atan2(z, horizontal)))}
        return {
            "source_id": self.source_id, "audio_stream_id": self.audio_stream_id,
            "sample_rate": self.sample_rate, "sample_start": self.sample_start,
            "sample_end": self.sample_end, "completed_sample_end": int(sample_end),
            "observation_count": self.observation_count,
            "mean_power_db": ((self.log_power_sum - math.log(self.power_count)) / DB_TO_LOG
                              if self.power_count else None),
            "start_direction": dict(self.start_direction), "end_direction": dict(self.end_direction),
            "mean_direction": mean_direction, "reason": reason,
        }


class SourceHistory:
    """Average detected windows once, excluding held/undetected tracking windows.

    Power is averaged in the linear domain, then returned in dB. Directions
    are unweighted 3-D unit-vector means; opposing directions can be undefined.
    This state lives on the server, independently of browser/SSE frame loss.
    """

    def __init__(self, stream_id, *, max_sources=20):
        if isinstance(max_sources, bool) or not isinstance(max_sources, int) or max_sources < 1:
            raise ValueError("max_sources must be a positive integer")
        self.stream_id = stream_id
        self.active = {}
        self.completed = deque(maxlen=max_sources)
        self.revision = 0
        self.last_end = None
        self.sample_rate = None

    def snapshot(self):
        # Completed records are immutable after publication.
        return {"stream_id": self.stream_id, "revision": self.revision,
                "sources": list(self.completed)}

    def update(self, result, targets=()):
        if not isinstance(result, TrackerResult):
            raise TypeError("SourceHistory requires a TrackerResult")
        if self.last_end is not None and result.sample_end <= self.last_end:
            raise ValueError("source history sample_end must increase strictly")
        if self.sample_rate is not None and result.sample_rate != self.sample_rate:
            raise ValueError("source history sample_rate changed")
        for source in result.sources:
            key = int(source["source_id"])
            if key not in self.active:
                angles = direction(source)
                self.active[key] = SourceStatistics(key, int(result.sample_rate), int(result.sample_start),
                                                     angles, dict(angles), int(result.sample_end))
            self.active[key].observe(source, result.sample_end)
        for target in targets:
            if target["source_id"] in self.active:
                self.active[target["source_id"]].audio_stream_id = target["audio_stream_id"]
        changed = False
        for key in result.expired_source_ids:
            if key in self.active:
                record = self.active.pop(key).completed(result.sample_end, "expired")
                self.completed.append(record)
                changed = True
        self.last_end = int(result.sample_end)
        self.sample_rate = int(result.sample_rate)
        if changed:
            self.revision += 1
        return changed

    def finish(self, *, reason="input_stopped"):
        if not self.active:
            return False
        completed_end = self.last_end if self.last_end is not None else max(stat.sample_end for stat in self.active.values())
        for key in sorted(self.active):
            self.completed.append(self.active[key].completed(completed_end, reason))
        self.active.clear()
        self.revision += 1
        return True
