"""Select WAV channels while preserving their order and PCM format."""
import argparse

import micarrayx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="input WAV file")
    parser.add_argument("output", help="output WAV file")
    parser.add_argument("-c", "--channel", default="0", help="comma-separated channel indices (zero-based)")
    args = parser.parse_args()
    data = micarrayx.read_mch_wave(args.input)
    try:
        channels = [int(value) for value in args.channel.split(",")]
    except ValueError:
        parser.error("channels must be comma-separated integers")
    if any(ch < 0 or ch >= data["nchannels"] for ch in channels):
        parser.error("requested channel does not exist")
    micarrayx.save_mch_wave(data["wav"][channels], args.output, params=data["params"])


if __name__ == "__main__":
    main()
