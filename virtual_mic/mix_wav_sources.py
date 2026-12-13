#!/usr/bin/env python3
"""Place independent WAV recordings at specified directions for virtual-mic tests."""

import argparse
from math import gcd
from pathlib import Path
import json
import wave

import numpy as np
from scipy.signal import fftconvolve, resample_poly
from hark_tf.read_mat import read_hark_tf

from micarrayx import nearest_direction_index, read_mch_wave, save_mch_wave


def _load_source(filename, channel, sample_rate, frames):
    recording = read_mch_wave(filename)
    if not isinstance(channel, int) or not 0 <= channel < recording["nchannels"]:
        raise ValueError(f"Invalid source channel {channel}: {filename}")
    if not recording["nframes"]:
        raise ValueError(f"Source WAV is empty: {filename}")
    source = recording["wav"][channel].astype(float) / 2 ** (recording["sample_width"] * 8 - 1)
    source -= source.mean()
    source_rate = recording["framerate"]
    if source_rate != sample_rate:
        divisor = gcd(source_rate, sample_rate)
        source = resample_poly(source, sample_rate // divisor, source_rate // divisor)
    rms = np.sqrt(np.mean(source ** 2))
    if rms <= 1e-10:
        raise ValueError(f"Source WAV contains no audible signal: {filename}")
    source /= rms
    # Short input recordings repeat independently; soften their loop seams.
    fade = min(len(source) // 2, round(sample_rate * .01))
    if fade:
        ramp = np.linspace(0, 1, fade)
        source[:fade] *= ramp
        source[-fade:] *= ramp[::-1]
    source = np.tile(source, (frames + len(source) - 1) // len(source))[:frames]
    return source, {"input_wav": str(Path(filename).resolve()), "input_channel": channel,
                    "input_sample_rate": source_rate, "input_frames": recording["nframes"]}


def _direction_info(config, index):
    x, y, z = map(float, config["tf"][index]["position"])
    return {"direction_id": int(index), "azimuth_deg": float(np.rad2deg(np.arctan2(y, x))),
            "elevation_deg": float(np.rad2deg(np.arctan2(z, np.hypot(x, y))))}


def motion_segments(config, start, excursion, frames, sample_rate, step):
    """Sample a cosine round trip, then quantize to available TF directions.

    Dictionary order resolves equal-distance candidates, as in
    nearest_direction_index(). The angle uses circular distance at ±180°.
    """
    offsets = np.arange(0, frames, step)
    angles = start + excursion * (1 - np.cos(2 * np.pi * offsets / frames)) / 2
    keys = list(config["tf"])
    positions = np.array([config["tf"][key]["position"] for key in keys], dtype=float)
    candidates = np.rad2deg(np.arctan2(positions[:, 1], positions[:, 0]))
    differences = np.abs((angles[:, None] - candidates[None, :] + 180) % 360 - 180)
    selected = np.argmin(differences, axis=1)
    changes = np.r_[0, np.flatnonzero(np.diff(selected)) + 1]
    segments = []
    for at, following in zip(changes, np.r_[changes[1:], len(offsets)]):
        begin, end = int(offsets[at]), int(offsets[following]) if following < len(offsets) else frames
        segments.append({**_direction_info(config, keys[selected[at]]),
                         "sample_start": begin, "sample_end": end,
                         "time_start": begin / sample_rate, "time_end": end / sample_rate})
    return segments


def direction_weights(segments, direction_id, frames, transition_samples):
    """A direction's envelope; all directions' envelopes sum to one."""
    weights = np.zeros(frames)
    for segment in segments:
        if segment["direction_id"] == direction_id:
            weights[segment["sample_start"]:segment["sample_end"]] = 1
    for previous, current in zip(segments, segments[1:]):
        count = min(transition_samples,
                    (previous["sample_end"] - previous["sample_start"]) // 2,
                    (current["sample_end"] - current["sample_start"]) // 2)
        if not count:
            continue
        begin = current["sample_start"]
        ramp = np.linspace(0, 1, count)
        if current["direction_id"] == direction_id:
            weights[begin:begin + count] = ramp
        if previous["direction_id"] == direction_id:
            weights[begin:begin + count] += 1 - ramp
    return weights


def mix_wav_sources(tf_filename, output, sources, *, directions=(0., 90.), duration=8.,
                    source_channels=None, motion_ranges=None, transition_seconds=.08):
    """Mix actual recordings using each direction's transfer-function FIR response.

    The response keeps the measured phase and interchannel magnitude (e.g. body
    shadowing), matching MUSIC's default amplitude steering. Each direction is
    divided by its RMS magnitude so the sources stay balanced. This is not a
    room simulation. Input rates are converted to the TF rate;
    each recording repeats independently and is balanced by RMS before mixing.
    """
    sources, directions = list(sources), list(directions)
    channels = [0] * len(sources) if source_channels is None else list(source_channels)
    if not sources or len(sources) != len(directions) or len(channels) != len(sources):
        raise ValueError("Supply one direction and one input channel per source WAV")
    if not np.isfinite(directions).all():
        raise ValueError("directions must contain finite angles")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    if motion_ranges is not None:
        motion_ranges = list(motion_ranges)
        if len(motion_ranges) != len(sources) or not np.isfinite(motion_ranges).all():
            raise ValueError("Supply one finite motion range per source WAV")
        if not np.isfinite(transition_seconds) or not 0 <= transition_seconds < duration:
            raise ValueError("transition_seconds must be finite, nonnegative and less than duration")
    config = read_hark_tf(tf_filename)
    if not config.get("tf") or not config.get("samplingRate"):
        raise ValueError("Transfer functions must include directions and samplingRate")
    rate = int(config["samplingRate"])
    first = np.asarray(next(iter(config["tf"].values()))["mat"])
    if first.ndim != 2 or first.shape[0] < 2 or first.shape[1] < 2:
        raise ValueError("Transfer functions must contain multichannel frequency data")
    fft_len = int(config.get("nfft", 2 * (first.shape[-1] - 1)))
    frames = int(round(duration * rate))
    if rate <= 0 or fft_len < 8 or frames < fft_len:
        raise ValueError("The output must contain at least one valid FFT window")
    if first.shape[0] <= len(sources) or first.shape[1] != fft_len // 2 + 1:
        raise ValueError("Require fewer sources than microphone channels and matching TF frequency bins")
    indices = [nearest_direction_index(config, np.deg2rad(angle)) for angle in directions]
    if len(set(indices)) != len(indices):
        raise ValueError("Requested directions must select distinct transfer functions")
    destination = Path(output).resolve()
    if destination in [Path(filename).resolve() for filename in sources]:
        raise ValueError("Output WAV must differ from every source WAV")
    mixed = np.zeros((first.shape[0], frames))
    metadata_sources = []
    for number, (filename, channel, index) in enumerate(zip(sources, channels, indices)):
        source, info = _load_source(filename, channel, rate, frames)
        segments = None if motion_ranges is None else motion_segments(
            config, directions[number], motion_ranges[number], frames, rate, max(1, fft_len // 4))
        selected = [index] if segments is None else list(dict.fromkeys(segment["direction_id"] for segment in segments))
        if segments is not None and motion_ranges[number] != 0 and len(selected) < 2:
            raise ValueError("The motion range selects only one TF direction; increase it or use a finer TF grid")
        for selected_id in selected:
            matrix = np.asarray(config["tf"][selected_id]["mat"])
            if matrix.shape != first.shape or not np.isfinite(matrix).all():
                raise ValueError("Transfer functions must have matching finite channel/frequency data")
            rms = np.sqrt(np.mean(np.abs(matrix) ** 2))
            if rms <= 0:
                raise ValueError("Transfer functions must not be all zero")
            response_spectrum = matrix / rms
            # Convolve the continuous recording, then crossfade responses. This
            # preserves speech and FIR tails across a moving-source boundary.
            impulse = np.roll(np.fft.irfft(response_spectrum, n=fft_len, axis=1), fft_len // 2, axis=1)
            weights = 1 if segments is None else direction_weights(
                segments, selected_id, frames, round(rate * transition_seconds))
            for microphone, response in enumerate(impulse):
                mixed[microphone] += fftconvolve(source, response)[fft_len // 2:fft_len // 2 + frames] * weights
        metadata = {**info, **_direction_info(config, index)}
        if segments is not None:
            metadata.update(start_azimuth_deg=float(directions[number]),
                            motion_range_deg=float(motion_ranges[number]), trajectory=segments)
        metadata_sources.append(metadata)
    peak = np.max(np.abs(mixed))
    if peak <= 1e-10:
        raise ValueError("Mixed output contains no audible signal")
    mixed *= .5 / peak
    fade = min(frames // 2, round(rate * .02))
    if fade:
        ramp = np.linspace(0, 1, fade)
        mixed[:, :fade] *= ramp
        mixed[:, -fade:] *= ramp[::-1]
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_mch_wave(mixed * 32767, destination, sample_width=2, framerate=rate)
    metadata = {"wav": str(destination), "channels": mixed.shape[0], "sample_rate": rate,
                "sample_width": 2, "frames": frames, "source_count": len(sources),
                "spatialization": "transfer_function_fir", "sources": metadata_sources}
    if motion_ranges is not None:
        metadata["motion"] = {"profile": "cosine_round_trip", "period_seconds": float(duration),
                              "transition_seconds": float(transition_seconds),
                              "control_step_samples": max(1, fft_len // 4)}
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tf_filename", help="HARK transfer-function archive (.zip)")
    parser.add_argument("output", help="output multichannel PCM16 WAV")
    parser.add_argument("sources", nargs="+", help="source WAVs in direction order")
    parser.add_argument("--directions", default="0,90", help="comma-separated azimuths in degrees")
    parser.add_argument("--channels", help="comma-separated input channels (default: channel 0 for each source)")
    parser.add_argument("--duration", type=float, default=8.)
    parser.add_argument("--motion-ranges", help="comma-separated signed excursions; complete one round trip per WAV")
    parser.add_argument("--transition-seconds", type=float, default=.08, help="crossfade time when changing directions")
    parser.add_argument("--metadata", type=Path, help="also write source trajectories as JSON")
    args = parser.parse_args(argv)
    try:
        directions = [float(value) for value in args.directions.split(",")]
        channels = None if args.channels is None else [int(value) for value in args.channels.split(",")]
        ranges = None if args.motion_ranges is None else [float(value) for value in args.motion_ranges.split(",")]
        if args.metadata is not None and args.metadata.resolve() in {
                Path(filename).resolve() for filename in [args.output, args.tf_filename, *args.sources]}:
            raise ValueError("Metadata output must differ from the WAVs and transfer-function archive")
        metadata = mix_wav_sources(args.tf_filename, args.output, args.sources,
                                   directions=directions, duration=args.duration, source_channels=channels,
                                   motion_ranges=ranges, transition_seconds=args.transition_seconds)
        if args.metadata is not None:
            args.metadata.parent.mkdir(parents=True, exist_ok=True)
            args.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError, wave.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
