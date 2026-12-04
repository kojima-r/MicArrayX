#!/bin/sh
# Run from any directory; model downloads occur only on the first model load.
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir/.."

backend=faster-whisper
#backend=qwen3-asr

next_backend=false
for argument in "$@"; do
    if [ "$next_backend" = true ]; then
        backend=$argument
        next_backend=false
    fi
    case "$argument" in
        --backend) next_backend=true ;;
        --backend=*) backend=${argument#--backend=} ;;
    esac
done
venv_dir=$script_dir/.venv
if [ "$backend" = qwen3-asr ]; then venv_dir=$script_dir/.venv-qwen; fi
python_bin=${TRANSCRIPTION_PYTHON:-${PYTHON:-$venv_dir/bin/python}}
if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Run sh transcription_server/setup.sh [--gpu|--qwen] first, or set TRANSCRIPTION_PYTHON." >&2
    exit 1
fi
# CTranslate2 dynamically loads CUDA libraries; pip installs them outside the
# system loader path. Discover installed packages without importing GPU runtimes.
cuda_paths=$("$python_bin" - <<'PY'
import importlib.util
from pathlib import Path
paths = []
for name in ('nvidia.cublas', 'nvidia.cudnn'):
    try:
        spec = importlib.util.find_spec(name)
    except ModuleNotFoundError:
        spec = None
    if spec:
        for root in spec.submodule_search_locations or []:
            path = Path(root) / 'lib'
            if path.is_dir():
                paths.append(str(path))
print(':'.join(paths))
PY
)
if [ -n "$cuda_paths" ]; then
    export LD_LIBRARY_PATH="$cuda_paths${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$python_bin" -m transcription_server.server "$@"
