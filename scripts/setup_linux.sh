#!/usr/bin/env bash
# Prepare the attribution service only. Run as your normal user.
set -euo pipefail
cd "$(dirname "$0")/.."

fail() {
    echo "Setup stopped. $*" >&2
    exit 1
}

[[ $# == 0 ]] || fail "Run bash scripts/setup_linux.sh without arguments."
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail "Expected Linux x86_64."
for tool in curl tar sha256sum getconf nvidia-smi; do
    command -v "$tool" >/dev/null || fail "Missing $tool. See the Linux prerequisites in README.md."
done
libc=$(getconf GNU_LIBC_VERSION) || fail "PyTorch requires glibc 2.28 or newer."
[[ $libc =~ ^glibc\ ([0-9]+)\.([0-9]+) ]] &&
    (( BASH_REMATCH[1] > 2 || (BASH_REMATCH[1] == 2 && BASH_REMATCH[2] >= 28) )) ||
    fail "PyTorch requires glibc 2.28 or newer. Found $libc."
nvidia-smi --query-gpu=name,driver_version --format=csv ||
    fail "Check the NVIDIA driver and GPU access with nvidia-smi."

# Keep the installer, interpreter and package cache within this checkout.
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export UV_PYTHON_INSTALL_DIR="$PWD/venv/python" UV_CACHE_DIR="$PWD/venv/uv-cache"
export UV_NO_CONFIG=1 UV_HTTP_TIMEOUT=300
tools=venv/uv-0.9.26
archive=uv-x86_64-unknown-linux-gnu.tar.gz
sha=30ccbf0a66dc8727a02b0e245c583ee970bdafecf3a443c1686e1b30ec4939e8
mkdir -p "$tools"
if [[ ! -f "$tools/$archive" ]]; then
    echo "Downloading uv 0.9.26..."
    curl --fail --location --retry 3 --output "$tools/$archive.part" \
        "https://github.com/astral-sh/uv/releases/download/0.9.26/$archive"
    echo "$sha  $tools/$archive.part" | sha256sum --check
    mv "$tools/$archive.part" "$tools/$archive"
fi
echo "$sha  $tools/$archive" | sha256sum --check
tar -xzf "$tools/$archive" -C "$tools" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
uv="$tools/uv"

env_dir=venv/attribution-linux
python="$env_dir/bin/python"
if [[ ! -e "$env_dir" ]]; then
    "$uv" venv --python cpython@3.9 "$env_dir"
fi
[[ -x "$python" && -f "$env_dir/pyvenv.cfg" ]] || fail "Invalid environment at $env_dir."
"$python" - <<'PY'
import socket
import sys

print("Using", sys.executable, sys.version)
if sys.version_info[:2] != (3, 9) or sys.prefix == sys.base_prefix:
    sys.exit("Expected a Python 3.9 virtual environment.")
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", 8000))
    except OSError as exc:
        sys.exit(f"Cannot use 127.0.0.1:8000. Stop any running API first. {exc}")
PY

echo "Installing the API and PyTorch CUDA 12.8. The first download is several GB."
"$uv" pip install --python "$python" --only-binary :all: -r requirements-linux.txt
"$uv" pip check --python "$python"
"$python" -m attribution.download --pan18
"$python" -m attribution.encoder

echo "After startup, use 'Import authors and train' in postman/PAN18.postman_collection.json."
echo "Select data/pan18.zip in the archive field to import references manually."
exec "$python" main.py
