"""Capture an ALSA virtual microphone, run streaming GSC and write mono PCM WAV."""

import argparse
from pathlib import Path
import signal
import sys
import wave

import numpy as np
from hark_tf.read_mat import read_hark_tf

from .audio import PyAudioCapture, print_devices
from .gsc import OnlineGSC


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tf_filename", nargs="?", help="HARK transfer-function archive (.zip)")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--device", default="micarrayx_capture")
    parser.add_argument("--theta", type=float, default=0, help="target azimuth in degrees (default: 0)")
    parser.add_argument("--mode", choices=("ds", "mv"), default="ds", help="fixed beam used by GSC")
    parser.add_argument("--sample-rate", type=int, help="default: transfer-function samplingRate")
    parser.add_argument("--sample-width", type=int, choices=(1, 2, 3, 4), default=2, help="input PCM bytes per sample")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--queue-size", type=int, default=64)
    parser.add_argument("--stft-win-size", type=int, help="default: transfer-function nfft")
    parser.add_argument("--stft-step", type=int, default=128)
    parser.add_argument("--filter-win-size", type=int, default=50, help="past STFT frames used to fit GSC")
    parser.add_argument("--filter-step", type=int, default=10, help="STFT frames between coefficient updates")
    parser.add_argument("--duration", type=float, help="capture duration in seconds (default: until Ctrl-C)")
    parser.add_argument("--output", type=Path, default=Path("temp/online_gsc.wav"), help="mono 16-bit output WAV")
    parser.add_argument("--ready-file", type=Path, help="write after capture starts")
    parser.add_argument("--stop-file", type=Path, help="stop capture and drain received audio when this file appears")
    args = parser.parse_args(argv)
    if not args.list_devices and not args.tf_filename:
        parser.error("TF_FILE is required unless --list-devices is used")
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    handlers = {}
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    try:
        if args.list_devices:
            print_devices()
            return
        processor = OnlineGSC(
            read_hark_tf(args.tf_filename), theta=args.theta, mode=args.mode,
            sample_rate=args.sample_rate, fft_len=args.stft_win_size, stft_step=args.stft_step,
            filter_win_size=args.filter_win_size, filter_step=args.filter_step,
        )
        remaining = None if args.duration is None else int(round(args.duration * processor.sample_rate))
        if remaining == 0:
            parser.error("--duration must include at least one audio frame")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_stop)
        with wave.open(str(args.output), "wb") as sink:
            sink.setnchannels(1)
            sink.setsampwidth(2)
            sink.setframerate(processor.sample_rate)

            def write(audio):
                samples = np.clip(audio[0] * 32768, -32768, 32767).astype("<i2")
                sink.writeframesraw(samples.tobytes())

            with PyAudioCapture(
                args.device, channels=processor.channels, sample_rate=processor.sample_rate,
                sample_width=args.sample_width, chunk_size=args.chunk_size, queue_size=args.queue_size,
            ) as capture:
                print(f"GSC ({args.mode}): {processor.channels} channels at {processor.sample_rate} Hz, "
                      f"theta={args.theta} degrees -> {args.output}", file=sys.stderr, flush=True)
                if args.ready_file is not None:
                    args.ready_file.write_text("ready\n", encoding="utf-8")
                try:
                    for block in capture:
                        if remaining is not None:
                            block = block[:, :remaining]
                            remaining -= block.shape[1]
                        write(processor.process(block))
                        if remaining == 0:
                            break
                        if stop_requested or (args.stop_file is not None and args.stop_file.exists()):
                            capture.stop()
                    write(processor.flush())
                finally:
                    if args.ready_file is not None:
                        args.ready_file.unlink(missing_ok=True)
        print(f"Saved {processor.output_samples} samples; {processor.updates} GSC updates: {args.output}",
              file=sys.stderr)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, wave.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    main()
