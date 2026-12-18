#!/usr/bin/env bash
set -euo pipefail

scripts="$(cd "$(dirname "$0")" && pwd)"
python="$scripts/../venv/attribution-linux/bin/python"
if [[ ! -x "$python" ]]; then
    python=python3
fi
exec "$python" "$scripts/setup_pan20.py" "$@"
