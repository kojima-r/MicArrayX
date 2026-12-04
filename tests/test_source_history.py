import json
import math

import numpy as np
import pytest

from micarrayx.online import TrackerResult
from micarrayx.online.source_history import SourceHistory


def source(angle, power=50., *, key=0, elevation=0):
    return {"source_id": key, "azimuth_deg": angle, "elevation_deg": elevation, "power_db": power}


def result(start, end, sources=(), *, expired=(), tracks=()):
    return TrackerResult(start, end, 1000, (), np.empty(0), list(sources), list(tracks), list(expired))


def test_full_lifetime_excludes_held_windows_and_averages_power_in_linear_domain():
    history = SourceHistory("stream")
    first = source(175, 40)
    history.update(result(0, 100, [first]), [{"source_id": 0, "audio_stream_id": "audio-0"}])
    history.update(result(100, 200, tracks=[{**first, "detected": False}]))
    history.update(result(200, 300, [source(-175, 60)]))
    assert history.update(result(300, 400, expired=[0])) is True
    summary = history.snapshot()["sources"][0]
    assert summary["mean_power_db"] == pytest.approx(10 * math.log10((10 ** 4 + 10 ** 6) / 2))
    assert summary["observation_count"] == 2
    assert summary["start_direction"]["azimuth_deg"] == 175
    assert summary["end_direction"]["azimuth_deg"] == -175
    assert abs(summary["mean_direction"]["azimuth_deg"]) == pytest.approx(180)
    assert summary["mean_direction"]["elevation_deg"] == 0
    assert summary["sample_start"] == 0 and summary["sample_end"] == 300
    assert summary["completed_sample_end"] == 400
    assert summary["audio_stream_id"] == "audio-0"
    assert summary["reason"] == "expired"


def test_3d_unit_vector_mean_includes_elevation():
    history = SourceHistory("stream")
    history.update(result(0, 100, [source(0, elevation=30)]))
    history.update(result(100, 200, [source(90, elevation=30)]))
    history.finish()
    mean = history.snapshot()["sources"][0]["mean_direction"]
    assert mean["azimuth_deg"] == pytest.approx(45)
    assert mean["elevation_deg"] == pytest.approx(math.degrees(math.atan(math.tan(math.pi / 6) * math.sqrt(2))))


def test_opposing_directions_are_undefined_and_poles_have_no_azimuth():
    history = SourceHistory("stream")
    history.update(result(0, 100, [source(0), source(0, key=1, elevation=90)]))
    history.update(result(100, 200, [source(180), source(120, key=1, elevation=90)]))
    history.finish()
    summaries = history.snapshot()["sources"]
    assert summaries[0]["mean_direction"] is None
    assert summaries[1]["mean_direction"] == {"azimuth_deg": None, "elevation_deg": 90.}
    json.dumps(summaries, allow_nan=False)


def test_large_db_values_do_not_overflow_and_missing_powers_are_not_fabricated():
    history = SourceHistory("stream")
    history.update(result(0, 100, [source(-10, -10000), source(5, float("nan"), key=1)]))
    history.update(result(100, 200, [source(10, 10000), source(5, None, key=1)]))
    history.finish()
    summaries = history.snapshot()["sources"]
    assert summaries[0]["mean_power_db"] == pytest.approx(10000 - 10 * math.log10(2))
    assert summaries[1]["mean_power_db"] is None
    json.dumps(summaries, allow_nan=False)


def test_extreme_finite_db_values_do_not_overflow_during_unit_conversion():
    history = SourceHistory("stream")
    history.update(result(0, 100, [source(0, 1e308)]))
    history.finish()
    assert history.snapshot()["sources"][0]["mean_power_db"] == pytest.approx(1e308)
    json.dumps(history.snapshot(), allow_nan=False)


def test_independent_sources_reused_direction_and_bounded_history():
    history = SourceHistory("stream", max_sources=2)
    history.update(result(0, 100, [source(0, key=0), source(90, key=1)]))
    history.update(result(100, 200, expired=[0, 1]))
    original = json.dumps(history.snapshot())
    history.update(result(200, 300, [source(0, 70, key=2)]))
    history.update(result(300, 400, expired=[2]))
    records = history.snapshot()["sources"]
    assert [record["source_id"] for record in records] == [1, 2]
    assert records[1]["sample_start"] == 200 and records[1]["mean_power_db"] == pytest.approx(70)
    assert '"source_id": 0' in original


@pytest.mark.parametrize("reason", ["input_stopped", "input_error"])
def test_finish_archives_active_sources_once_without_requiring_gsc_or_transcription(reason):
    history = SourceHistory("stream")
    history.update(result(0, 100, [source(45)]))
    assert history.finish(reason=reason) is True
    record = history.snapshot()["sources"][0]
    assert record["audio_stream_id"] is None
    assert record["start_direction"] == record["end_direction"] == record["mean_direction"]
    assert record["reason"] == reason
    assert history.finish() is False
    assert history.snapshot()["revision"] == 1


def test_duplicate_results_do_not_count_twice():
    history = SourceHistory("stream")
    value = result(0, 100, [source(0)])
    history.update(value)
    with pytest.raises(ValueError):
        history.update(value)
    history.finish()
    assert history.snapshot()["sources"][0]["observation_count"] == 1
