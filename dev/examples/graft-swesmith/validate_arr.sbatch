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
uv sync --package graft-swesmith
uv run --package graft-swesmith python environments/graft_swesmith/scripts/validate.py "$OUT" \
  --per-repo "${PER_REPO:-5}" --max-repos "${MAX_REPOS:-30}" --concurrency "${CONCURRENCY:-16}" \
  --overlay "${OVERLAY:-dir}"
