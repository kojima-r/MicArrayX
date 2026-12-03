#!/bin/sh
# Send a known-direction test WAV, or an explicit WAV, to the virtual microphone.
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"
python_bin=${PYTHON:-python}
once=false

# Remove the wrapper's --once flag while preserving all player arguments.
remaining=$#
while [ "$remaining" -gt 0 ]; do
    argument=$1
    shift
    case "$argument" in
        --once) once=true ;;
        -h|--help)
            echo "Usage: $0 [WAV_FILE] [--once] [PLAYER_OPTIONS...]"
            echo "Default: generate a 90-degree multichannel test WAV and loop until Ctrl-C."
            echo "PLAYER_OPTIONS: --device NAME_OR_INDEX, --chunk-size N, --list-devices"
            echo "Environment: PYTHON, ALSA_CONFIG_PATH, LOOPBACK_CARD, LOOPBACK_SUBDEVICE"
            echo "             TF_FILE, TEST_DIRECTION (90), TEST_DURATION (3 seconds)"
            exit 0 ;;
        *) set -- "$@" "$argument" ;;
    esac
    remaining=$((remaining - 1))
done

generate=true
wav=./temp/online_test.wav
if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then
    wav=$1
    shift
    generate=false
fi
if [ -z "${ALSA_CONFIG_PATH:-}" ]; then
    "$python_bin" virtual_mic/create_virtual_mic.py \
        --card "${LOOPBACK_CARD:-Loopback}" --subdevice "${LOOPBACK_SUBDEVICE:-0}"
    export ALSA_CONFIG_PATH="$script_dir/virtual_mic/asound.conf"
fi
if [ "$generate" = true ]; then
    "$python_bin" virtual_mic/make_test_wav.py \
        "${TF_FILE:-./sample/tamago_rectf.zip}" "$wav" \
        --direction "${TEST_DIRECTION:-90}" --duration "${TEST_DURATION:-3}"
fi
if [ "$once" = true ]; then
    exec "$python_bin" virtual_mic/play_wav.py "$wav" "$@"
fi
exec "$python_bin" virtual_mic/play_wav.py "$wav" --loop "$@"
