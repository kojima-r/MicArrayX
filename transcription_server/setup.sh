#!/bin/sh
# Install the local ASR runtime in an isolated virtual environment.
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
requirements=requirements.txt
venv_dir=$script_dir/.venv
qwen=false
for argument in "$@"; do
    case "$argument" in
        --gpu) requirements=requirements-gpu.txt ;;
        --qwen) qwen=true ;;
        *) echo "Usage: $0 [--gpu] [--qwen]" >&2; exit 2 ;;
    esac
done
if [ "$qwen" = true ]; then
    requirements=requirements-qwen.txt
    venv_dir=$script_dir/.venv-qwen
fi
if [ ! -x "$venv_dir/bin/python" ]; then
    "${PYTHON:-python3}" -m venv "$venv_dir"
fi
exec "$venv_dir/bin/python" -m pip install -r "$script_dir/$requirements"
