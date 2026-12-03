"""Persistent identities, silence boundaries and global direction association."""

import json

import numpy as np
import pytest

from micarrayx.online import LocalizationResult, SourceTracker, TrackerResult
from micarrayx.online.tracker import angular_distance


def detection(angle, key=None, elevation=0.):
    return {"direction_id": int(angle) if key is None else key, "azimuth_deg": angle,
            "elevation_deg": elevation, "position": [1., 0., 0.], "power_db": 50.}


def localized(start, end, angles=(), *, sources=None, rate=1000):
    values = [detection(angle) for angle in angles] if sources is None else sources
    return LocalizationResult(start, end, rate, tuple(source["direction_id"] for source in values),
                              np.full(len(values), 50.), values)


def test_angle_gate_is_inclusive_and_wraps_at_180_degrees():
    tracker = SourceTracker(max_diff=4, min_interval=0)
    first = tracker.process(localized(0, 100, [179]))
    second = tracker.process(localized(100, 200, [-177]))
    assert first.sources[0]["source_id"] == second.sources[0]["source_id"] == 0
    assert second.sources[0]["direction_id"] == -177
    third = tracker.process(localized(200, 300, [-172.9]))
    assert third.sources[0]["source_id"] == 1
    assert third.expired_source_ids == [0]
    assert angular_distance(detection(0), detection(360)) == pytest.approx(0)


def test_elevation_is_part_of_angular_distance():
    assert angular_distance(detection(0), detection(0, elevation=20)) == pytest.approx(20)
    tracker = SourceTracker(max_diff=5)
    first = tracker.process(localized(0, 100, sources=[detection(0)]))
    second = tracker.process(localized(100, 200, sources=[detection(0, elevation=20)]))
    assert first.sources[0]["source_id"] != second.sources[0]["source_id"]


@pytest.mark.parametrize("resume_start,same", [(200, True), (201, False)])
def test_silence_at_the_limit_keeps_id_and_longer_silence_allocates_new_id(resume_start, same):
    tracker = SourceTracker(max_diff=10, min_interval=.1)
    original = tracker.process(localized(0, 100, [0]))
    missing = tracker.process(localized(100, 200))
    assert missing.sources == [] and missing.tracks[0]["detected"] is False
    assert missing.tracks[0]["silence_seconds"] == .1
    resumed = tracker.process(localized(resume_start, resume_start + 100, [5]))
    assert (resumed.sources[0]["source_id"] == original.sources[0]["source_id"]) is same
    assert resumed.expired_source_ids == ([] if same else [0])


def test_tracks_expire_even_without_new_detections_and_ids_are_not_recycled():
    tracker = SourceTracker(min_interval=.1)
    tracker.process(localized(0, 100, [0]))
    result = tracker.process(localized(100, 201))
    assert result.tracks == [] and result.expired_source_ids == [0]
    assert tracker.process(localized(201, 300, [0])).sources[0]["source_id"] == 1


def test_zero_interval_keeps_continuous_detections_and_expires_on_first_missing_window():
    tracker = SourceTracker(min_interval=0)
    assert tracker.process(localized(0, 100, [0])).sources[0]["source_id"] == 0
    assert tracker.process(localized(90, 190, [1])).sources[0]["source_id"] == 0
    assert tracker.process(localized(180, 280)).expired_source_ids == [0]
    assert tracker.process(localized(270, 370, [0])).sources[0]["source_id"] == 1


def test_global_assignment_avoids_greedy_id_swaps_and_preserves_input_power_order():
    tracker = SourceTracker(max_diff=5)
    tracker.process(localized(0, 100, [0, 6]))
    result = tracker.process(localized(100, 200, [2, -4]))
    # Greedy 0→2 leaves 6 unmatched. Global matching retains both identities.
    assert [source["source_id"] for source in result.sources] == [1, 0]
    reordered = tracker.process(localized(200, 300, [-4, 2]))
    assert [source["source_id"] for source in reordered.sources] == [0, 1]
    assert len(set(source["source_id"] for source in result.sources)) == 2


def test_snapshots_and_original_localization_are_independent_and_json_serializable():
    tracker = SourceTracker()
    localization = localized(0, 100, [0])
    first = tracker.process(localization)
    assert isinstance(first, TrackerResult)
    assert "source_id" not in localization.sources[0]
    before = json.dumps(first.to_dict(include_spectrum=True), allow_nan=False)
    tracker.process(localized(100, 200, [2]))
    assert json.dumps(first.to_dict(include_spectrum=True), allow_nan=False) == before
    tracker.reset()
    assert tracker.process(localized(0, 100, [90])).sources[0]["source_id"] == 0


@pytest.mark.parametrize("settings", [{"max_diff": -1}, {"max_diff": 181},
                                     {"max_diff": float("nan")}, {"min_interval": -1},
                                     {"min_interval": float("inf")}])
def test_invalid_configuration_is_rejected(settings):
    with pytest.raises(ValueError):
        SourceTracker(**settings)


def test_invalid_or_out_of_order_results_do_not_change_tracking_state():
    tracker = SourceTracker()
    tracker.process(localized(0, 100, [0]))
    for value in (localized(0, 100), localized(100, 200, rate=2000),
                  localized(100, 200, [float("nan")], sources=[detection(0, elevation=100)])):
        with pytest.raises(ValueError):
            tracker.process(value)
    assert tracker.process(localized(100, 200, [1])).sources[0]["source_id"] == 0
