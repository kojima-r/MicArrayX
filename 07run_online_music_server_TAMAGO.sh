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
    echo "             TAMAGO_QUEUE_SIZE (256), TAMAGO_TRANSCRIPTION_GAIN_DB (30),"
    echo "             TAMAGO_TRANSCRIPTION_THRESHOLD_DB (-55),"
    echo "             TAMAGO_TRANSCRIPTION_DUMP_DIR (unset: no WAV; set to save each sent turn),"
    echo "             OPENAI_API_KEY (optional transcription)"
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
# The same low level reaches the transcriber: measured GSC output sat at -80 dBFS
# (median) with peaks near -46, under the -45 dBFS transcription gate, so only
# fragments of speech were sent. Boost the transcription copy only (MUSIC/GSC are
# unchanged); tune with the "transcription turn ... rms=" log lines.
# Even boosted, 「今日はいい天気ですね」 came out at -49.6 dBFS and was cut after
# 「今日は」, so the TAMAGO gate starts at -55 dBFS (and, with the server's default
# 10 dB hysteresis, continues down to -65). GSC audio only flows while MUSIC
# detects a source, so a lower gate does not stream an empty room.
exec "$python_bin" -m micarrayx.online.server "$tf" --device "$device_index" \
    --sample-width "${TAMAGO_SAMPLE_WIDTH:-3}" \
    --thresh "${TAMAGO_THRESH:-8}" \
    --min-freq "${TAMAGO_MIN_FREQ:-500}" --max-freq "${TAMAGO_MAX_FREQ:-2800}" \
    --chunk-size "${TAMAGO_CHUNK_SIZE:-256}" --queue-size "${TAMAGO_QUEUE_SIZE:-256}" \
    --transcription-gain-db "${TAMAGO_TRANSCRIPTION_GAIN_DB:-30}" \
    --transcription-threshold-db "${TAMAGO_TRANSCRIPTION_THRESHOLD_DB:--55}" \
    ${TAMAGO_TRANSCRIPTION_DUMP_DIR:+--transcription-dump-dir "$TAMAGO_TRANSCRIPTION_DUMP_DIR"} "$@"
