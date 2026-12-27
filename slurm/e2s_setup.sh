#!/bin/bash
# One-time: build .venv-e2s for SFNO / Pangu6 / FuXi (Earth2Studio), then cache
# the three models' weights (~6 GB SFNO, a few GB each for Pangu and FuXi) in
# scratch. Run on a LOGIN node (needs internet, not a GPU):
#
#   cd ~/norcal-windtune && bash slurm/e2s_setup.sh
set -euo pipefail
cd ~/norcal-windtune
uv venv .venv-e2s --python 3.12
uv pip install --python .venv-e2s -r requirements-e2s.txt
.venv-e2s/bin/python -c "import earth2studio, torch, onnxruntime as ort; print('earth2studio', earth2studio.__version__, 'torch', torch.__version__, 'onnxruntime', ort.__version__, ort.get_available_providers())"
.venv-e2s/bin/python -c "import makani; print('makani from', makani.__file__)"

export EARTH2STUDIO_CACHE=${EARTH2STUDIO_CACHE:-/scratch/users/$USER/earth2studio}
export NGC_CLI_ORG=${NGC_CLI_ORG:-no-org} NGC_CLI_TEAM=${NGC_CLI_TEAM:-no-team}
for m in sfno pangu6 fuxi; do
    .venv-e2s/bin/python e2s_hindcast.py --prefetch --model $m || echo "PREFETCH $m FAILED (see above)"
done
echo "Earth2Studio environment ready"
