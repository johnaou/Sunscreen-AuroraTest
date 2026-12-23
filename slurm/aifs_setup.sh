#!/bin/bash
# One-time: build .venv-aifs for AIFS Single 1.1, then cache its checkpoint and
# regridding matrix. Run on a LOGIN node (needs internet, not a GPU):
#
#   cd ~/norcal-windtune && bash slurm/aifs_setup.sh
#
# flash-attention: AIFS's attention runs through it. Building it from source
# takes an hour and a CUDA compiler, so install the official prebuilt wheel for
# torch 2.7 / CUDA 12 / Python 3.12. PyTorch wheels come in two C++ ABIs; try
# one, and if flash_attn will not import against this torch, the other.
set -euo pipefail
cd ~/norcal-windtune
uv venv .venv-aifs --python 3.12
uv pip install --python .venv-aifs -r requirements-aifs.txt

BASE=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3
for ABI in TRUE FALSE; do
    WHL="flash_attn-2.8.3+cu12torch2.7cxx11abi${ABI}-cp312-cp312-linux_x86_64.whl"
    uv pip install --python .venv-aifs --no-deps "$BASE/$WHL"
    if .venv-aifs/bin/python -c "import torch, flash_attn, flash_attn_2_cuda; print('flash_attn', flash_attn.__version__, 'torch', torch.__version__)"; then
        OK=1; break
    fi
    echo "ABI ${ABI} wheel does not load against this torch; trying the other"
done
[ "${OK:-0}" = 1 ] || { echo "no flash-attention wheel loads; stop and report"; exit 1; }

export HF_HOME=${HF_HOME:-/scratch/users/$USER/hf}
.venv-aifs/bin/python aifs_hindcast.py --prefetch
echo "AIFS environment ready"
