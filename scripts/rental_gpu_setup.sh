#!/usr/bin/env bash
# Setup script for a rented Linux GPU machine.
#
# On a fresh Linux machine with an NVIDIA GPU and its driver installed (most
# rental images have it: check that `nvidia-smi` works and shows
# "CUDA Version: 12.x" or newer), from the repository's top directory:
#   bash scripts/rental_gpu_setup.sh
# It installs uv and a C++ compiler if missing, installs the Python
# environment with the GPU extra (CuPy plus NVRTC and the CUDA runtime from
# pip: no system CUDA toolkit needed), then runs scripts/gpu_check.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

nvidia-smi || { echo "no NVIDIA driver: pick a GPU image with the driver installed"; exit 1; }

if ! command -v g++ >/dev/null; then
    echo "installing g++ (needs sudo)"
    sudo apt-get update && sudo apt-get install -y g++
fi

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --locked --extra gpu
bash scripts/gpu_check.sh
