#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python=python3
if [[ -f venv/luar-gpu/Scripts/python.exe ]]; then
    python=venv/luar-gpu/Scripts/python.exe
elif [[ -x venv/luar-gpu/bin/python ]]; then
    python=venv/luar-gpu/bin/python
fi
exec "$python" -m attribution.manual_testing "$@"
