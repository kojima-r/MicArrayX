#!/usr/bin/env python3
"""Stream a multichannel PCM WAV into the snd-aloop virtual microphone."""

import argparse
import sys
import wave

from micarrayx.online.audio import play_wav, print_devices


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav_filename", nargs="?", help="uncompressed PCM WAV (8/16/24/32 bit)")
    parser.add_argument("--device", default="micarrayx_playback", help="ALSA output name, unique substring, or index")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--loop", action="store_true", help="repeat WAV until Ctrl-C")
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args(argv)
    if not args.list_devices and not args.wav_filename:
        parser.error("WAV_FILE is required unless --list-devices is used")
    try:
        if args.list_devices:
            print_devices()
            return
        print(f"Sending {args.wav_filename} to {args.device}", file=sys.stderr, flush=True)
        frames = play_wav(args.wav_filename, args.device, chunk_size=args.chunk_size, loop=args.loop)
        print(f"Sent {frames} frames", file=sys.stderr)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, wave.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
