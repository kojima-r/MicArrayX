#!/bin/sh
# Start shared virtual-microphone capture and the HTTP/SSE localization server.
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"
python_bin=${PYTHON:-python}
tf=./sample/tamago_rectf.zip
if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ]; then
    tf=$1
    shift
fi
if [ "${1:-}" = "--help" ]; then
    echo "Usage: $0 [TF_ARCHIVE] [SERVER_OPTIONS...]"
    echo "Environment: PYTHON, ALSA_CONFIG_PATH, LOOPBACK_CARD, LOOPBACK_SUBDEVICE, OPENAI_API_KEY (optional transcription)"
    exec "$python_bin" -m micarrayx.online.server --help
fi
if [ -z "${ALSA_CONFIG_PATH:-}" ]; then
    "$python_bin" virtual_mic/create_virtual_mic.py \
        --card "${LOOPBACK_CARD:-Loopback}" --subdevice "${LOOPBACK_SUBDEVICE:-0}"
    export ALSA_CONFIG_PATH="$script_dir/virtual_mic/asound.conf"
fi
exec "$python_bin" -m micarrayx.online.server "$tf" "$@"
