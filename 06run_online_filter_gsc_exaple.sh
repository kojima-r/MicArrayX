#!/bin/sh
# WAV -> PyAudio -> snd-aloop -> online GSC -> mono PCM WAV.
set -eu
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    echo "Usage: $0 [TF_ARCHIVE [MULTICHANNEL_WAV]] [ONLINE_OPTIONS...]"
    echo "Defaults: sample/tamago_rectf.zip sample/jinsei.wav"
    echo "Options include: --theta DEGREES, --mode ds|mv, --filter-win-size N, --filter-step N"
    echo "Environment: PYTHON, LOOPBACK_CARD, LOOPBACK_SUBDEVICE, ONLINE_OUTPUT"
    exit 0
fi
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"
python_bin=${PYTHON:-python}
tf=./sample/tamago_rectf.zip
wav=./sample/jinsei.wav
if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then
    tf=$1
    shift
fi
if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then
    wav=$1
    shift
fi
output=${ONLINE_OUTPUT:-./temp/online_gsc.wav}
sample_width=$("$python_bin" - "$tf" "$wav" <<'PY'
import sys
import wave
from hark_tf.read_mat import read_hark_tf
from micarrayx.online import OnlineGSC

processor = OnlineGSC(read_hark_tf(sys.argv[1]))
with wave.open(sys.argv[2], "rb") as wav:
    if wav.getnchannels() != processor.channels or wav.getframerate() != processor.sample_rate:
        raise SystemExit("WAV channels/rate must match the transfer function.")
    if wav.getnframes() == 0:
        raise SystemExit("WAV must contain audio frames.")
    print(wav.getsampwidth())
PY
)
work_dir=$(mktemp -d)
receiver_pid=
cleanup() {
    if [ -n "$receiver_pid" ]; then
        kill "$receiver_pid" 2>/dev/null || true
        wait "$receiver_pid" 2>/dev/null || true
    fi
    rm -rf -- "$work_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$python_bin" virtual_mic/create_virtual_mic.py \
    --card "${LOOPBACK_CARD:-Loopback}" --subdevice "${LOOPBACK_SUBDEVICE:-0}" \
    --output "$work_dir/asound.conf"
export ALSA_CONFIG_PATH="$work_dir/asound.conf"
mkdir -p -- "$(dirname -- "$output")"
"$python_bin" -m micarrayx.online.filter_gsc "$tf" \
    --sample-width "$sample_width" --output "$output" \
    --stop-file "$work_dir/done" --ready-file "$work_dir/ready" "$@" &
receiver_pid=$!
attempt=0
while [ ! -f "$work_dir/ready" ]; do
    if ! kill -0 "$receiver_pid" 2>/dev/null; then
        wait "$receiver_pid"
        echo "Online GSC exited before becoming ready" >&2
        exit 1
    fi
    attempt=$((attempt + 1))
    if [ "$attempt" -ge 300 ]; then
        echo "Timed out waiting for online GSC" >&2
        exit 1
    fi
    sleep 0.1
done
"$python_bin" virtual_mic/play_wav.py "$wav"
touch "$work_dir/done"
wait "$receiver_pid"
receiver_pid=
echo "GSC output: $output"
