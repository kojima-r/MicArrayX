#!/usr/bin/env python3
"""Create a known-direction multichannel PCM test WAV for online MUSIC."""

import argparse
import json
from pathlib import Path

import numpy as np
from hark_tf.read_mat import read_hark_tf

from micarrayx import nearest_direction_index, save_mch_wave


def make_test_wav(tf_filename, output, *, direction=90.0, directions=None, duration=3.0):
    """Synthesize tones with the selected HARK direction's interchannel responses.

    Each channel's tone uses the transfer function's phase and magnitude, so
    body shadowing matches MUSIC's default amplitude steering. Magnitudes are
    divided by their RMS over channels at each tone, keeping the tones balanced.
    This is a controlled probe for MUSIC, not a simulated room recording.
    Tones lie on FFT bins; independent low-level noise keeps the spectrum finite.
    The output is 16-bit PCM at the transfer function's sampling rate.
    When directions is supplied, mix those directions instead of direction.
    Independent complex envelopes give multiple sources a full-rank covariance
    even though they share the same carrier frequencies.
    """
    requested = [direction] if directions is None else list(directions)
    if not requested or not np.isfinite(requested).all():
        raise ValueError("directions must contain finite angles")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    config = read_hark_tf(tf_filename)
    if not config.get("tf") or not config.get("samplingRate"):
        raise ValueError("Transfer functions must include directions and samplingRate")
    indices = [nearest_direction_index(config, np.deg2rad(angle)) for angle in requested]
    if len(set(indices)) != len(indices):
        raise ValueError("Requested directions must select distinct transfer functions")
    transfers = [np.asarray(config["tf"][index]["mat"]) for index in indices]
    transfer = transfers[0]
    if transfer.ndim != 2 or transfer.shape[0] < 2 or transfer.shape[1] < 2:
        raise ValueError("Transfer functions must contain multichannel frequency data")
    if len(indices) >= transfer.shape[0]:
        raise ValueError("The test needs fewer sources than microphone channels")
    if any(matrix.shape != transfer.shape for matrix in transfers):
        raise ValueError("Transfer functions must have matching channel and frequency axes")
    rate = int(config["samplingRate"])
    fft_len = int(config.get("nfft", 2 * (transfer.shape[1] - 1)))
    frames = int(round(duration * rate))
    if rate <= 0 or fft_len < 8 or frames < fft_len:
        raise ValueError("The test WAV must contain at least one valid FFT window")
    # Three distinct frequencies provide a visible and unambiguous spatial peak.
    bins = sorted({max(1, min(fft_len // 2 - 1, round(fraction * fft_len)))
                   for fraction in (.05, .1, .2)})
    if max(bins) >= transfer.shape[1]:
        raise ValueError("Transfer functions must contain multichannel frequency data")
    if any(not np.isfinite(matrix[:, bins]).all() or np.any(np.abs(matrix[:, bins]) == 0)
           for matrix in transfers):
        raise ValueError("Selected test frequencies require finite, nonzero transfer functions")
    times = np.arange(frames) / rate
    signal = np.zeros((transfer.shape[0], frames))
    frequencies = [frequency_bin * rate / fft_len for frequency_bin in bins]
    rng = np.random.default_rng(2026)
    # Several independent envelope changes fall inside a default MUSIC window.
    controls = np.arange(0, frames + max(1, rate // 25), max(1, rate // 25))
    sample_indices = np.arange(frames)
    for matrix in transfers:
        for frequency_bin, frequency in zip(bins, frequencies):
            response = matrix[:, frequency_bin]
            gains = np.abs(response) / np.sqrt(np.mean(np.abs(response) ** 2))
            carrier = 2 * np.pi * frequency * times[None, :] + np.angle(response)[:, None]
            if len(transfers) == 1:
                tone = gains[:, None] * np.cos(carrier)
            else:
                # Interpolated, source-specific I/Q coefficients prevent two
                # identical pure tones from collapsing into one coherent source.
                real = np.interp(sample_indices, controls, rng.normal(size=len(controls)))
                imag = np.interp(sample_indices, controls, rng.normal(size=len(controls)))
                tone = gains[:, None] * (real[None, :] * np.cos(carrier) - imag[None, :] * np.sin(carrier))
            signal += tone / (len(bins) * len(transfers))
    signal += rng.normal(0, .002, size=signal.shape)
    # Fade the edges to keep looping playback free of large discontinuities.
    fade = min(frames // 2, int(rate * .02))
    if fade:
        ramp = np.linspace(0, 1, fade)
        signal[:, :fade] *= ramp
        signal[:, -fade:] *= ramp[::-1]
    signal *= .5 / np.max(np.abs(signal))
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_mch_wave(signal * 32767, path, sample_width=2, framerate=rate)
    sources = []
    for index in indices:
        x, y, z = map(float, config["tf"][index]["position"])
        sources.append({"direction_id": int(index),
                        "azimuth_deg": float(np.rad2deg(np.arctan2(y, x))),
                        "elevation_deg": float(np.rad2deg(np.arctan2(z, np.hypot(x, y))))})
    metadata = {"wav": str(path.resolve()), "channels": transfer.shape[0], "sample_rate": rate,
                "sample_width": 2, "frames": frames, "source_count": len(sources),
                "sources": sources, "frequencies_hz": frequencies}
    if len(sources) == 1:
        metadata.update(sources[0])  # Preserve the original single-source API.
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tf_filename", help="HARK transfer-function archive (.zip)")
    parser.add_argument("output", help="output 16-bit multichannel WAV (overwritten)")
    angles = parser.add_mutually_exclusive_group()
    angles.add_argument("--direction", type=float, default=90, help="desired azimuth in degrees")
    angles.add_argument("--directions", help="comma-separated azimuths for simultaneous sources (e.g. 0,90)")
    parser.add_argument("--duration", type=float, default=3, help="duration in seconds")
    args = parser.parse_args(argv)
    try:
        directions = None if args.directions is None else [float(value) for value in args.directions.split(",")]
        metadata = make_test_wav(args.tf_filename, args.output, direction=args.direction,
                                 directions=directions, duration=args.duration)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
