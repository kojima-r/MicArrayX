"""Associate localization windows with persistent source identities."""

from copy import deepcopy
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .music import LocalizationResult


@dataclass
class TrackerResult(LocalizationResult):
    """Localization plus source IDs, retained tracks and expired identities.

    sources contains this window's detections, each with a source_id. tracks
    also contains temporarily undetected sources; detected=False distinguishes
    them. Downstream enhancement should retain processors for all tracks.
    """

    tracks: list = field(default_factory=list)
    expired_source_ids: list = field(default_factory=list)

    def to_dict(self, *, include_spectrum=False):
        result = super().to_dict(include_spectrum=include_spectrum)
        result.update(tracks=self.tracks, expired_source_ids=self.expired_source_ids)
        return result


def _direction(source):
    azimuth = float(source["azimuth_deg"])
    elevation = float(source.get("elevation_deg", 0.))
    if not (math.isfinite(azimuth) and math.isfinite(elevation)) or not -90 <= elevation <= 90:
        raise ValueError("source angles must be finite, with elevation between -90 and 90 degrees")
    azimuth = math.radians((azimuth + 180) % 360 - 180)
    elevation = math.radians(elevation)
    return np.array([math.cos(elevation) * math.cos(azimuth),
                     math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])


def angular_distance(first, second):
    """Shortest 3-D angular separation in degrees, including the ±180° seam."""
    a, b = _direction(first), _direction(second)
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))


class SourceTracker:
    """Track direction observations across bounded gaps, using the audio clock.

    max_diff is a 3-D angular gate in degrees; min_interval is the maximum
    undetected interval in seconds. A detection covers its localization window:
    the gap before a new observation is max(0, sample_start - last_seen_sample).
    Unmatched tracks expire when sample_end - last_seen_sample exceeds the
    interval. Overlapping/adjacent detected windows therefore preserve IDs even
    with min_interval=0. The name min_interval is retained from the public API.

    Assignment maximizes the number of valid one-to-one matches before
    minimizing total angular distance. IDs increase monotonically until reset().
    """

    def __init__(self, *, max_diff=10., min_interval=1.):
        if not np.isfinite(max_diff) or not 0 <= max_diff <= 180:
            raise ValueError("max_diff must be between 0 and 180 degrees")
        if not np.isfinite(min_interval) or min_interval < 0:
            raise ValueError("min_interval must be finite and nonnegative seconds")
        self.max_diff, self.min_interval = float(max_diff), float(min_interval)
        self.reset()

    def reset(self):
        self._tracks = {}
        self._next_id = 0
        self._sample_rate = self._last_end = None

    def configure(self, *, max_diff, min_interval):
        """Change association gates without resetting identities or history."""
        # Constructor validation is independent of tracking state.
        validated = SourceTracker(max_diff=max_diff, min_interval=min_interval)
        self.max_diff, self.min_interval = validated.max_diff, validated.min_interval

    def process(self, result):
        if not isinstance(result, LocalizationResult):
            raise TypeError("SourceTracker.process requires a LocalizationResult")
        if (not isinstance(result.sample_rate, (int, np.integer)) or result.sample_rate <= 0
                or not isinstance(result.sample_start, (int, np.integer))
                or not isinstance(result.sample_end, (int, np.integer))
                or not 0 <= result.sample_start < result.sample_end):
            raise ValueError("localization must have valid sample positions and a positive sample_rate")
        if self._sample_rate is not None and result.sample_rate != self._sample_rate:
            raise ValueError("sample_rate changed; reset the tracker before a new capture")
        if self._last_end is not None and result.sample_end <= self._last_end:
            raise ValueError("localization sample_end must increase strictly")
        detections = deepcopy(result.sources)
        for source in detections:
            _direction(source)  # Validate before changing any state.
        timeout = self.min_interval * result.sample_rate
        expired = []
        for key, track in list(self._tracks.items()):
            if result.sample_start - track["last_seen_sample"] > timeout + 1e-9:
                expired.append(key)
                del self._tracks[key]
        keys = sorted(self._tracks)
        # Stable physical ordering avoids making ties depend on MUSIC power rank.
        columns = sorted(range(len(detections)), key=lambda i: (
            detections[i]["azimuth_deg"] % 360, detections[i].get("elevation_deg", 0),
            detections[i]["direction_id"]))
        matches = {}
        if keys and columns:
            unmatched_cost = (len(keys) + 1) * (self.max_diff + 1)
            costs = np.full((len(keys), len(columns) + len(keys)), unmatched_cost)
            for row, key in enumerate(keys):
                for column, index in enumerate(columns):
                    distance = angular_distance(self._tracks[key], detections[index])
                    costs[row, column] = distance if distance <= self.max_diff + 1e-9 else 2 * unmatched_cost
            rows, assigned = linear_sum_assignment(costs)
            for row, column in zip(rows, assigned):
                if column < len(columns) and costs[row, column] < unmatched_cost:
                    matches[columns[column]] = keys[row]
        observed_ids = set()
        for index, source in enumerate(detections):
            key = matches.get(index)
            if key is None:
                key = self._next_id
                self._next_id += 1
            source["source_id"] = key
            observed_ids.add(key)
            self._tracks[key] = {**deepcopy(source), "last_seen_sample": int(result.sample_end)}
        tracks = []
        for key, track in list(sorted(self._tracks.items())):
            silence = result.sample_end - track["last_seen_sample"]
            if key not in observed_ids and silence > timeout + 1e-9:
                expired.append(key)
                del self._tracks[key]
                continue
            tracks.append({**deepcopy(track), "detected": key in observed_ids,
                           "silence_seconds": silence / result.sample_rate})
        self._sample_rate, self._last_end = result.sample_rate, result.sample_end
        return TrackerResult(
            result.sample_start, result.sample_end, result.sample_rate, result.direction_ids,
            result.power_db.copy(), detections, tracks, sorted(expired))
