#!/bin/sh
# The two speech sources make a gradual round trip around their initial angles.
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"
python_bin=${PYTHON:-python}
for argument in "$@"; do
    case "$argument" in
        -h|--help)
            echo "Usage: $0 [WAV1 WAV2] [--once] [PLAYER_OPTIONS...]"
            echo "Default: two speech sources move 0 -> 30 -> 0 and 90 -> 120 -> 90 degrees."
            echo "One round trip takes 24 seconds and loops until Ctrl-C."
            echo "Start the server with: sh 07run_online_music_server.sh --music-src-num 2"
            echo "Environment: TF_FILE, TEST_DIRECTIONS (0,90), MOVE_RANGES (30,30)"
            echo "             TEST_DURATION (24 seconds), MOVE_TRANSITION (0.08 seconds)"
            echo "             TEST_WAV1, TEST_WAV2, TEST_CHANNELS (0,0)"
            echo "             PYTHON, ALSA_CONFIG_PATH, LOOPBACK_CARD, LOOPBACK_SUBDEVICE"
            exit 0 ;;
    esac
done
source1=${TEST_WAV1:-./virtual_mic/samples/speaker1.wav}
source2=${TEST_WAV2:-./virtual_mic/samples/speaker2.wav}
if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then
    source1=$1
    shift
    if [ "$#" -eq 0 ] || [ "${1#-}" != "$1" ]; then
        echo "Supply both WAV1 and WAV2, or omit both to use the bundled speech recordings." >&2
        exit 2
    fi
    source2=$1
    shift
fi
wav=./temp/online_test2_move.wav
"$python_bin" virtual_mic/mix_wav_sources.py \
    "${TF_FILE:-./sample/tamago_rectf.zip}" "$wav" "$source1" "$source2" \
    --directions="${TEST_DIRECTIONS:-0,90}" --duration "${TEST_DURATION:-24}" \
    --channels="${TEST_CHANNELS:-0,0}" --motion-ranges="${MOVE_RANGES:-30,30}" \
    --transition-seconds "${MOVE_TRANSITION:-0.08}" --metadata ./temp/online_test2_move.json
echo "Moving-source test: use --music-src-num 2; path metadata: temp/online_test2_move.json" >&2
exec sh "$script_dir/07play_wav.sh" "$wav" "$@"
