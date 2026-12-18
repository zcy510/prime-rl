#!/bin/bash
# P0 on an Arrhenius GPU node: pull the arm64 SWE-smith images, then for a sample of instances run a no-op rollout
# (should score 0) and a gold-fix rollout (should score 1, proxy and true). Writes validate.jsonl, valid_ids.txt
# (for env.taskset.instance_ids_file) and repos.txt to OUT. No model or GPU work; the GPU partition is just where
# the arm64 CPUs are.
#
#   export APPTAINER_DOCKER_USERNAME=zcy510 APPTAINER_DOCKER_PASSWORD=<token with read:packages>
#   sbatch dev/examples/graft-swesmith/validate_arr.sbatch            # 30 repos x 5 instances
#   PER_REPO=2 MAX_REPOS=3 sbatch dev/examples/graft-swesmith/validate_arr.sbatch   # quick smoke
#SBATCH -J gs_validate
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH -t 04:00:00
#SBATCH -o logs/gs_validate_%j.out   # mkdir -p logs before sbatch
set -euo pipefail
: "${APPTAINER_DOCKER_PASSWORD:?export APPTAINER_DOCKER_USERNAME/PASSWORD (GitHub token with read:packages)}"
OUT=${OUT:-$PWD/outputs/graft_swesmith/validate_$SLURM_JOB_ID}
echo "node $(hostname) arch $(uname -m) SNIC_TMP=$SNIC_TMP free: $(df -h "$SNIC_TMP" | tail -1)"
# The login node is x86_64 and the GPU nodes aarch64, with a shared home: use an aarch64 uv and keep the venv,
# uv cache and Python on node-local scratch (also spares the home file quota).
if [ "$(uname -m)" = aarch64 ]; then
  UV_ARM=$HOME/.local/bin-aarch64
  if [ ! -x "$UV_ARM/uv" ]; then
    mkdir -p "$UV_ARM"
    curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-unknown-linux-gnu.tar.gz \
      | tar xz -C "$UV_ARM" --strip-components=1
  fi
  export PATH=$UV_ARM:$PATH
fi
export UV_PROJECT_ENVIRONMENT=$SNIC_TMP/venv UV_CACHE_DIR=${UV_CACHE_DIR:-$SNIC_TMP/uv_cache} \
  UV_PYTHON_INSTALL_DIR=$SNIC_TMP/uv_python
uv --version
uv sync --locked --package graft-swesmith
uv run --locked --package graft-swesmith python environments/graft_swesmith/scripts/validate.py "$OUT" \
  --per-repo "${PER_REPO:-5}" --max-repos "${MAX_REPOS:-30}" --concurrency "${CONCURRENCY:-16}" \
  --overlay "${OVERLAY:-dir}"
