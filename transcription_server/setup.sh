#!/bin/sh
# Install the local ASR runtime in an isolated virtual environment.
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
requirements=requirements.txt
venv_dir=$script_dir/.venv
gpu=false
qwen=false
for argument in "$@"; do
    case "$argument" in
        --gpu) gpu=true ;;
        --qwen) qwen=true ;;
        *) echo "Usage: $0 [--gpu] [--qwen]" >&2; exit 2 ;;
    esac
done
if [ "$gpu" = true ]; then requirements=requirements-gpu.txt; fi
# Qwen3-ASR uses its own environment: CPU-only PyTorch by default, CUDA 12.4 with --gpu.
if [ "$qwen" = true ]; then
    venv_dir=$script_dir/.venv-qwen
    if [ "$gpu" = true ]; then
        requirements=requirements-qwen-gpu.txt
    else
        requirements=requirements-qwen.txt
    fi
fi
# A venv is tied to the Python it was created from. One copied from another machine
# still has bin/python but cannot start (e.g. "No module named 'encodings'"), so rebuild it.
if [ ! -x "$venv_dir/bin/python" ]; then
    "${PYTHON:-python3}" -m venv "$venv_dir"
elif ! "$venv_dir/bin/python" -c '' >/dev/null 2>&1; then
    echo "Recreating $venv_dir: its Python does not start (created on another machine?)" >&2
    "${PYTHON:-python3}" -m venv --clear "$venv_dir"
fi
exec "$venv_dir/bin/python" -m pip install -r "$script_dir/$requirements"
