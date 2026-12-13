#!/bin/sh
# Start the HTTP/SSE localization server on the first real TAMAGO input device.
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"
python_bin=${PYTHON:-python}
device_name=${TAMAGO_DEVICE_NAME:-TAMAGO}
tf=./sample/tamago_rectf.zip
if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then
    tf=$1
    shift
fi
if [ "${1:-}" = "--help" ]; then
    echo "Usage: $0 [TF_ARCHIVE] [SERVER_OPTIONS...]"
    echo "Captures from the first ALSA input device whose name contains '$device_name'."
    echo "Environment: PYTHON, TAMAGO_DEVICE_NAME (TAMAGO), TAMAGO_CHUNK_SIZE (256),"
    echo "             TAMAGO_SAMPLE_WIDTH (3 = 24-bit), TAMAGO_THRESH (8),"
    echo "             TAMAGO_MIN_FREQ (500), TAMAGO_MAX_FREQ (2800),"
    echo "             TAMAGO_QUEUE_SIZE (256), OPENAI_API_KEY (optional transcription)"
    exec "$python_bin" -m micarrayx.online.server --help
fi
for argument in "$@"; do
    case "$argument" in
        --device|--device=*)
            echo "Do not pass --device; the first '$device_name' input device is selected automatically." >&2
            exit 2 ;;
    esac
done

# Pick the lowest-index ALSA input device whose name contains the keyword.
device_index=$("$python_bin" - "$device_name" <<'EOF'
import sys
from micarrayx.online.audio import list_devices

keyword = sys.argv[1].casefold()
for info in list_devices():
    if (info["hostApiName"] == "ALSA" and info["maxInputChannels"] > 0
            and keyword in info["name"].casefold()):
        print(f'Using input device {info["index"]}: {info["name"]} '
              f'(in={info["maxInputChannels"]}, rate={info["defaultSampleRate"]:g})',
              file=sys.stderr)
        print(info["index"])
        break
else:
    sys.exit(f"No ALSA input device containing {sys.argv[1]!r} was found. "
             "Check the USB connection, read/write access to /dev/snd/*, and --list-devices.")
EOF
)
# TAMAGO-03 via PortAudio drops samples (input overflow) with periods of 512+
# frames; 256 is stable. The queue keeps ~4 s of slack. Later options override.
# TAMAGO-03 delivers 24-bit PCM whose signal occupies only the low ~14-17 bits;
# 16-bit capture would keep just its top bits (ambient noise ~6 LSB), so read 24-bit.
# Real TAMAGO recordings peak only ~2-4 dB above a ~4 dB MUSIC floor, and the
# steering-vector match drops above 3 kHz (reflections/reverberation); search
# 500-2800 Hz (HARK LocalizeMUSIC's defaults) with a low threshold.
exec "$python_bin" -m micarrayx.online.server "$tf" --device "$device_index" \
    --sample-width "${TAMAGO_SAMPLE_WIDTH:-3}" \
    --thresh "${TAMAGO_THRESH:-8}" \
    --min-freq "${TAMAGO_MIN_FREQ:-500}" --max-freq "${TAMAGO_MAX_FREQ:-2800}" \
    --chunk-size "${TAMAGO_CHUNK_SIZE:-256}" --queue-size "${TAMAGO_QUEUE_SIZE:-256}" "$@"
