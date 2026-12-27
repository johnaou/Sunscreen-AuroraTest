# Sourced by e2s_setup.sh and e2s_hindcast.sbatch: the Earth2Studio runtime environment.
#   source slurm/e2s_env.sh
export EARTH2STUDIO_CACHE=${EARTH2STUDIO_CACHE:-/scratch/users/$USER/earth2studio}
export NGC_CLI_ORG=${NGC_CLI_ORG:-no-org} NGC_CLI_TEAM=${NGC_CLI_TEAM:-no-team}
# onnxruntime (Pangu, FuXi) dlopens CUDA libraries by name. torch finds its own
# pip-installed CUDA libraries itself; onnxruntime does not, so put every
# nvidia/*/lib directory of the venv on the library path.
_E2S_NV=$(find "$HOME/norcal-windtune/.venv-e2s/lib/python3.12/site-packages/nvidia" -maxdepth 3 -type d -name lib 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${_E2S_NV}${LD_LIBRARY_PATH:-}"
unset _E2S_NV
