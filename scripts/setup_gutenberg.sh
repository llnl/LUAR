#!/usr/bin/env bash
set -euo pipefail

scripts="$(cd "$(dirname "$0")" && pwd)"
python=python3
if [[ -x "$scripts/../venv/attribution-linux/bin/python" ]]; then
    python="$scripts/../venv/attribution-linux/bin/python"
elif [[ -f "$scripts/../venv/luar-gpu/Scripts/python.exe" ]]; then
    python="$scripts/../venv/luar-gpu/Scripts/python.exe"
fi
exec "$python" "$scripts/setup_gutenberg.py" "$@"
