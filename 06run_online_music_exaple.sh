#!/bin/sh
# WAV -> PyAudio -> snd-aloop -> PyAudio -> streaming MUSIC -> JSON Lines.
set -eu

if [ "${1:-}" = "--help" ]; then
    echo "Usage: $0 [TF_ARCHIVE [MULTICHANNEL_WAV]] [ONLINE_OPTIONS...]"
    echo "Defaults: sample/tamago_rectf.zip sample/jinsei_recons.wav"
    echo "Environment: PYTHON, LOOPBACK_CARD, LOOPBACK_SUBDEVICE, ONLINE_OUTPUT"
    exit 0
fi

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"
python_bin=${PYTHON:-python}
tf=${1:-./sample/tamago_rectf.zip}
wav=${2:-./sample/jinsei.wav}
if [ "$#" -ge 2 ]; then
    shift 2
elif [ "$#" -ge 1 ]; then
    shift
fi
output=${ONLINE_OUTPUT:-./temp/online_music.jsonl}

# Validate WAV/TF compatibility before opening either end of the loopback cable.
audio_info=$("$python_bin" - "$tf" "$wav" <<'PY'
import sys
import wave
from hark_tf.read_mat import read_hark_tf
from micarrayx.online import OnlineMUSIC

localizer = OnlineMUSIC(read_hark_tf(sys.argv[1]))
with wave.open(sys.argv[2], "rb") as wav:
    if wav.getnchannels() != localizer.channels or wav.getframerate() != localizer.sample_rate:
        raise SystemExit("WAV channels/rate must match the transfer function; run 01run_sim_example.sh first.")
    if wav.getnframes() < localizer.fft_len + (localizer.music_win_size - 1) * localizer.stft_step:
        raise SystemExit("WAV is too short for one default MUSIC window.")
    print(wav.getsampwidth())
PY
)
sample_width=$audio_info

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

"$python_bin" -m micarrayx.online.localize "$tf" \
    --sample-width "$sample_width" --stop-file "$work_dir/done" \
    --output "$output" --ready-file "$work_dir/ready" "$@" &
receiver_pid=$!

# Wait for the receiver to open the device, so the WAV's beginning is captured.
attempt=0
while [ ! -f "$work_dir/ready" ]; do
    if ! kill -0 "$receiver_pid" 2>/dev/null; then
        wait "$receiver_pid"
        echo "Online receiver exited before becoming ready" >&2
        exit 1
    fi
    attempt=$((attempt + 1))
    if [ "$attempt" -ge 300 ]; then
        echo "Timed out waiting for online receiver" >&2
        exit 1
    fi
    sleep 0.1
done

"$python_bin" virtual_mic/play_wav.py "$wav"
touch "$work_dir/done"
wait "$receiver_pid"
receiver_pid=
echo "Localization results: $output"
