#!/usr/bin/env bash
# Set up the Python environment for training/train_model_b.py on Linux (bare metal or a GPU container).
#
#   bash setup_linux.sh                 create ./.venv and install everything
#   VENV=/opt/nhai-venv bash setup_linux.sh
#   VENV=none bash setup_linux.sh       install into the current Python (e.g. a container without venv support)
#   PYTHON=python3.12 bash setup_linux.sh
#
# Needs: NVIDIA driver >= 570 on the host (CUDA 12.8, required for RTX 50xx), the GPU visible in the container
# (docker run --gpus all ...), Python >= 3.10, internet access for pip and the start weights.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
VENV=${VENV:-.venv}
TORCH="torch==2.11.0 torchvision==0.26.0"
# CUDA build of PyTorch, picked from the driver below unless CUDA=cu126|cu128|cu130 is given:
#   driver >= 580 -> cu130 (on the RTX 5080 box, driver 595, the cu128 build segfaulted inside libnvrtc.so.12)
#   driver >= 570 -> cu128 (minimum for RTX 50xx / Blackwell)
#   older         -> cu126 (fine for L4, A10, T4, RTX 30/40xx)
CUDA_BUILD=${CUDA:-}
SUDO=""
if [ "$(id -u)" != 0 ] && command -v sudo >/dev/null; then SUDO=sudo; fi

apt_install() {  # apt_install pkg... : install system packages if apt-get is available, else tell the user
    if command -v apt-get >/dev/null && { [ "$(id -u)" = 0 ] || [ -n "$SUDO" ]; }; then
        $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq "$@"
    else
        echo "Please install these system packages, then re-run: $*" >&2
        exit 1
    fi
}

echo "== GPU"
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | cut -d. -f1)
    if [ -z "$CUDA_BUILD" ]; then
        if [ "${driver:-0}" -ge 580 ] 2>/dev/null; then CUDA_BUILD=cu130
        elif [ "${driver:-0}" -ge 570 ] 2>/dev/null; then CUDA_BUILD=cu128
        else CUDA_BUILD=cu126; fi
    fi
    if nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "RTX 50" && [ "${driver:-0}" -lt 570 ] 2>/dev/null
    then
        echo "WARNING: RTX 50xx needs driver >= 570; driver $driver will not run PyTorch on this GPU." >&2
    fi
else
    echo "WARNING: no GPU visible (nvidia-smi missing or failing). In Docker start the container with --gpus all" \
         "(needs the NVIDIA Container Toolkit on the host)." >&2
fi

CUDA_BUILD=${CUDA_BUILD:-cu126}
TORCH_INDEX=https://download.pytorch.org/whl/$CUDA_BUILD
echo "PyTorch build: $CUDA_BUILD"

echo "== Python"
"$PY" -c 'import sys; v = sys.version_info; assert v >= (3, 10), f"Python 3.10+ needed, found {v.major}.{v.minor}"'
"$PY" --version

if [ "$VENV" != "none" ]; then
    if [ ! -x "$VENV/bin/python" ]; then
        if ! "$PY" -m venv "$VENV" 2>/dev/null; then
            ver=$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
            apt_install "python${ver}-venv" || apt_install python3-venv
            rm -rf "$VENV"
            "$PY" -m venv "$VENV"
        fi
    fi
    # shellcheck disable=SC1091
    . "$VENV/bin/activate"
    PY=python
else
    export PIP_BREAK_SYSTEM_PACKAGES=1  # Ubuntu 23.04+ blocks pip on the system Python; fine in a throwaway container
fi

echo "== Packages"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install $TORCH --index-url "$TORCH_INDEX"
"$PY" -m pip install -r requirements.txt

# OpenCV needs libGL and glib, which slim container images do not have. Install them, or (without root) switch to
# the headless OpenCV build, which needs neither and is all the training script uses.
if ! "$PY" -c "import cv2" 2>/dev/null; then
    echo "== OpenCV: libGL/glib missing"
    if command -v apt-get >/dev/null && { [ "$(id -u)" = 0 ] || [ -n "$SUDO" ]; } && apt_install libgl1 libglib2.0-0 \
        && "$PY" -c "import cv2" 2>/dev/null; then
        echo "installed libgl1 libglib2.0-0"
    else
        cv=$("$PY" -m pip show opencv-python 2>/dev/null | awk '/^Version:/{print $2}')
        "$PY" -m pip uninstall -y opencv-python
        "$PY" -m pip install "opencv-python-headless${cv:+==$cv}"
        "$PY" -c "import cv2" || { echo "OpenCV still fails to import" >&2; exit 1; }
        echo "switched to opencv-python-headless $cv"
    fi
fi

echo "== Check"
"$PY" - <<'EOF'
import os, shutil
import torch, ultralytics
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| ultralytics", ultralytics.__version__)
assert torch.cuda.is_available(), "PyTorch cannot see a GPU (container started without --gpus all?)"
name, cap = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
gb = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"GPU {name}, compute capability {cap[0]}.{cap[1]}, {gb:.0f} GB")
x = torch.randn(1024, 1024, device="cuda")
(x @ x).sum().item()  # a CUDA build without kernels for this GPU fails here ("no kernel image")
with torch.autocast("cuda", dtype=torch.float16):
    (x @ x).sum().item()
shm = shutil.disk_usage("/dev/shm").total / 2**30
print(f"/dev/shm {shm:.1f} GB" + ("" if shm >= 2 else "  <- too small for data workers: "
                                  "restart the container with --shm-size=16g (or --ipc=host)"))
print(f"CPUs available: {len(os.sched_getaffinity(0))}")
EOF

echo
if [ "$VENV" != "none" ]; then echo "Done. Activate the environment with:  source $VENV/bin/activate"; else echo "Done."; fi
