#!/bin/bash
# One-time: build .venv-e2s for SFNO / Pangu6 / FuXi (Earth2Studio), then cache
# the three models' weights (~6 GB SFNO, a few GB each for Pangu and FuXi) in
# scratch. Run on a LOGIN node (needs internet, not a GPU):
#
#   cd ~/norcal-windtune && bash slurm/e2s_setup.sh
set -euo pipefail
cd ~/norcal-windtune
[ -d .venv-e2s ] || uv venv .venv-e2s --python 3.12
uv pip install --python .venv-e2s -r requirements-e2s.txt
# torch-harmonics' prebuilt wheel is compiled against a different torch than the
# one installed ("undefined symbol ... torch7Library4_def" on import), and PyPI
# has no source for it. Build Earth2Studio's pinned commit from git against
# THIS torch (a few minutes of C++; no GPU needed: SFNO uses no custom kernels).
if ! .venv-e2s/bin/python -c "import torch_harmonics" 2>/dev/null; then
    echo "building torch-harmonics against the installed torch"
    uv pip install --python .venv-e2s --no-build-isolation --reinstall --no-deps \
        "torch-harmonics @ git+https://github.com/NVIDIA/torch-harmonics.git@a632ca748a12bd9f74dbc1e00653317810991f74"
fi
# onnxruntime's CUDA libraries. torch (CUDA 13) installs most of them but not
# cuRAND. If this onnxruntime was built for CUDA 12, it needs the CUDA 12 set,
# which its own [cuda,cudnn] extra installs (side by side with torch's).
ORT_CUDA=$(.venv-e2s/bin/python -c "from onnxruntime.capi import build_and_package_info as b; print(b.cuda_version.split('.')[0])")
ORT_VER=$(.venv-e2s/bin/python -c "import onnxruntime as o; print(o.__version__)")
echo "onnxruntime $ORT_VER built for CUDA $ORT_CUDA"
if [ "$ORT_CUDA" = 12 ]; then
    uv pip install --python .venv-e2s "onnxruntime-gpu[cuda,cudnn]==$ORT_VER" nvidia-curand-cu12
else
    uv pip install --python .venv-e2s nvidia-curand
fi
source slurm/e2s_env.sh
.venv-e2s/bin/python -c "import earth2studio, torch, onnxruntime as ort; print('earth2studio', earth2studio.__version__, 'torch', torch.__version__, 'onnxruntime', ort.__version__, ort.get_available_providers())"
.venv-e2s/bin/python -c "import makani, torch_harmonics; print('makani + torch_harmonics import ok')"
.venv-e2s/bin/python -c "import onnxruntime as ort, ctypes; ctypes.CDLL('libcurand.so.10'); print('cuRAND found')"

for m in sfno pangu6 fuxi; do
    .venv-e2s/bin/python e2s_hindcast.py --prefetch --model $m || echo "PREFETCH $m FAILED (see above)"
done
echo "Earth2Studio environment ready"
