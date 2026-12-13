"""Command line entry point for multichannel ALSA online MUSIC localization."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import wave

import numpy as np
from hark_tf.read_mat import read_hark_tf

from .audio import PyAudioCapture, print_devices
from .music import OnlineMUSIC


def main(argv=None):
    parser = argparse.ArgumentParser(description="Continuously localize an ALSA microphone using MUSIC")
    parser.add_argument("tf_filename", nargs="?", help="HARK transfer-function archive (.zip)")
    parser.add_argument("--list-devices", action="store_true", help="list PortAudio devices and exit")
    parser.add_argument("--device", default="micarrayx_capture", help="ALSA input name, unique substring, or index")
    parser.add_argument("--sample-rate", type=int, help="must match the transfer function (default: archive rate)")
    parser.add_argument("--sample-width", type=int, choices=(1, 2, 3, 4), default=2, help="PCM bytes per sample (match sender)")
    parser.add_argument("--chunk-size", type=int, default=1024, help="audio frames per callback")
    parser.add_argument("--queue-size", type=int, default=64, help="maximum queued audio blocks")
    parser.add_argument("--stft-win-size", type=int, help="FFT length (default: transfer function nfft)")
    parser.add_argument("--stft-step", type=int, default=128)
    parser.add_argument("--stft-window", choices=("conj", "hamming", "hanning", "rectangle"), default="conj",
                        help="MUSIC STFT window: conj is HARK's default complex window (default); "
                             "hamming restores the previous behavior")
    parser.add_argument("--min-freq", type=float, default=500)
    parser.add_argument("--max-freq", type=float, default=2800)
    parser.add_argument("--min-deg", type=float, default=-180.,
                        help="Minimum azimuth (degrees) whose transfer functions are searched (default: -180)")
    parser.add_argument("--max-deg", type=float, default=180.,
                        help="Maximum azimuth (degrees) whose transfer functions are searched (default: 180)")
    parser.add_argument("--music-src-num", type=int, default=1)
    parser.add_argument("--music-win-size", type=int, default=50, help="STFT frames per covariance window")
    parser.add_argument("--music-step", type=int, default=50, help="STFT frames between MUSIC estimates")
    parser.add_argument("--music-weight-type", choices=("uniform", "A"), default="uniform")
    parser.add_argument("--music-eigenvalue-weight", choices=("none", "normalized", "unnormalized"),
                        default="unnormalized",
                        help="Weight frequency bins by sqrt(largest eigenvalue): unnormalized as in HARK "
                             "(default; power scales with input level), normalized (level independent), "
                             "or none (previous unweighted average)")
    parser.add_argument("--music-steering", choices=("amplitude", "phase"), default="amplitude",
                        help="Steering vectors: amplitude uses the measured transfer function (default); "
                             "phase uses unit-magnitude phases only (previous behavior)")
    parser.add_argument("--thresh", type=float, default=0, help="MUSIC peak threshold in dB")
    parser.add_argument("--duration", type=float, help="capture duration in seconds (default: until Ctrl-C)")
    parser.add_argument("--output", default="-", help="JSON Lines output path (default: stdout)")
    parser.add_argument("--spectrum", action="store_true", help="include the full direction spectrum in each record")
    parser.add_argument("--ready-file", type=Path, help="write this file after capture starts (for process coordination)")
    parser.add_argument("--stop-file", type=Path, help="stop capture and finish queued audio when this file appears")
    args = parser.parse_args(argv)
    if not args.list_devices and not args.tf_filename:
        parser.error("TF_FILE is required unless --list-devices is used")
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be a finite positive number")
    try:
        if args.list_devices:
            print_devices()
            return
        tf_config = read_hark_tf(args.tf_filename)
        localizer = OnlineMUSIC(
            tf_config, sample_rate=args.sample_rate, fft_len=args.stft_win_size,
            stft_step=args.stft_step, min_freq=args.min_freq, max_freq=args.max_freq,
            src_num=args.music_src_num, music_win_size=args.music_win_size,
            music_step=args.music_step, weight_type=args.music_weight_type, threshold=args.thresh,
            min_deg=args.min_deg, max_deg=args.max_deg,
            steering=args.music_steering, window=args.stft_window,
            eigenvalue_weight=args.music_eigenvalue_weight,
        )
        remaining = None if args.duration is None else int(args.duration * localizer.sample_rate)
        if remaining == 0:
            parser.error("--duration must include at least one audio frame")
        output = nullcontext(sys.stdout) if args.output == "-" else open(args.output, "w", encoding="utf-8")
        with output as sink, PyAudioCapture(
            args.device, channels=localizer.channels, sample_rate=localizer.sample_rate,
            sample_width=args.sample_width, chunk_size=args.chunk_size, queue_size=args.queue_size,
        ) as capture:
            print(f"Capturing {localizer.channels} channels at {localizer.sample_rate} Hz "
                  f"from {args.device}; press Ctrl-C to stop", file=sys.stderr, flush=True)
            if args.ready_file is not None:
                args.ready_file.write_text("ready\n", encoding="utf-8")
            try:
                for block in capture:
                    if remaining is not None:
                        block = block[:, :remaining]
                        remaining -= block.shape[1]
                    for result in localizer.process(block):
                        print(json.dumps(result.to_dict(include_spectrum=args.spectrum), allow_nan=False),
                              file=sink, flush=True)
                    if remaining == 0:
                        break
                    if args.stop_file is not None and args.stop_file.exists():
                        capture.stop()
            finally:
                if args.ready_file is not None:
                    args.ready_file.unlink(missing_ok=True)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, wave.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
