#!/bin/sh
set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$script_dir"
if ! command -v npm >/dev/null 2>&1; then
    echo "Node.js 22.12+ and npm are required." >&2
    exit 1
fi
if [ ! -d node_modules ] || [ ! -f node_modules/.package-lock.json ] || \
   [ package-lock.json -nt node_modules/.package-lock.json ] || \
   [ package.json -nt node_modules/.package-lock.json ]; then
    npm ci --no-fund --no-audit
fi
# Vite defaults to 0.0.0.0 for LAN access; pass --host to override it.
exec npm run dev -- "$@"
