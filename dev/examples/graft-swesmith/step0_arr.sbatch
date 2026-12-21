#!/bin/bash
# P1 step-0 on one Arrhenius GPU node (4x GH200): serve the base model with vLLM on the node and run step0.toml
# against it, restricted to the instances that passed validation (validate_arr.sbatch). Venv, uv cache, HF cache,
# SIFs and rollout dirs all live on node-local $SNIC_TMP.
#
#   export APPTAINER_DOCKER_USERNAME=zcy510 APPTAINER_DOCKER_PASSWORD=$(cat ~/.ghcr_token)
#   mkdir -p logs
#   sbatch -A ehpc-aif-2026pg01-1268-gpu dev/examples/graft-swesmith/step0_arr.sbatch
#   IDS=outputs/graft_swesmith/validate_<job>/valid_ids.txt LIMIT=20 GROUP=2 sbatch ... # smoke
#   CONFIG=dev/examples/graft-swesmith/impossible_swebench.toml sbatch ...                # Impossible-SWEbench
#   CONFIG=dev/examples/graft-swesmith/step0_mini.toml IDS=<ids> GROUP=4 sbatch ...        # mini-swe-agent scaffold
#
# Env knobs: CONFIG (eval TOML), MODEL, TP (tensor parallel per replica), DP (replicas; default fills the node's
# GPUs), MAX_LEN, YARN (YaRN factor for a longer context), IDS (instance id file, appended to the TOML's last source; defaults to the validated ids for step0*.toml), LIMIT,
# GROUP, RUN_NAME.
# Resume a killed run: RESUME=1 RUN_NAME=<same name> sbatch ...
#SBATCH -J gs_step0
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus 4
#SBATCH -t 12:00:00
#SBATCH -o logs/gs_step0_%j.out
set -euo pipefail
: "${APPTAINER_DOCKER_PASSWORD:?export APPTAINER_DOCKER_USERNAME/PASSWORD (GitHub token with read:packages)}"
MODEL=${MODEL:-Qwen/Qwen3-32B}
TP=${TP:-2}
# A standalone `uv run inference` runs one engine replica unless told otherwise: fill the node with DP replicas.
DP=${DP:-$(( ${SLURM_GPUS_ON_NODE:-4} / TP ))}
# YARN=<factor> extends Qwen3's native 32k RoPE window with YaRN (Qwen's recommended long-context method) and
# defaults MAX_LEN to 32768 * factor; e.g. YARN=2 gives a 65,536-token context. vLLM takes a YaRN config's
# max_position_embeddings as already scaled, so the override sets it too.
if [ -n "${YARN:-}" ]; then
  MAX_LEN=${MAX_LEN:-$(python3 -c "print(int(32768 * $YARN))")}
  INF_EXTRA=(--vllm.hf-overrides "$(python3 -c "import json; print(json.dumps({'max_position_embeddings': int(32768 * $YARN), 'rope_parameters': {'rope_type': 'yarn', 'factor': float($YARN), 'original_max_position_embeddings': 32768, 'rope_theta': 1000000.0}}))")")
else
  MAX_LEN=${MAX_LEN:-40960}
  INF_EXTRA=()
fi
CONFIG=${CONFIG:-dev/examples/graft-swesmith/step0.toml}
case "$CONFIG" in dev/examples/graft-swesmith/step0*.toml)
  IDS=${IDS:-outputs/graft_swesmith/validate_6929973/valid_ids.txt} ;;
esac
IDS=${IDS:-}
RUN_NAME=${RUN_NAME:-$(basename "$CONFIG" .toml)_$(basename "$MODEL")_$SLURM_JOB_ID}
OUT_DIR=${OUT_DIR:-$PWD/outputs/graft_swesmith}
[ -z "$IDS" ] || [ -f "$IDS" ] || { echo "missing $IDS"; exit 1; }
echo "node $(hostname) arch $(uname -m) model $MODEL tp $TP dp $DP max_len $MAX_LEN yarn ${YARN:-none} config $CONFIG ids ${IDS:-all} run $RUN_NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# The login node is x86_64 and the GPU nodes aarch64, with a shared home: use an aarch64 uv.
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
  UV_PYTHON_INSTALL_DIR=$SNIC_TMP/uv_python HF_HOME=${HF_HOME:-$SNIC_TMP/hf}
# `disagg` carries the vllm-router binary that `uv run inference` puts in front of the engines.
uv sync --locked --extra inference --extra disagg --package prime-rl --package graft-swesmith

# The CLI cannot address a [[source]] entry, so add the id file to a copy of the TOML (its last block is a source).
mkdir -p "$OUT_DIR"
EVAL_TOML=$OUT_DIR/$RUN_NAME.toml
cp "$CONFIG" "$EVAL_TOML"
[ -z "$IDS" ] || echo "env.taskset.instance_ids_file = \"$(realpath "$IDS")\"" >> "$EVAL_TOML"
EVAL_ARGS=(@ "$EVAL_TOML" --model "$MODEL" --output-dir "$OUT_DIR" --run.name "$RUN_NAME" --no-dashboard)
[ -n "${LIMIT:-}" ] && EVAL_ARGS+=(--select.limit "$LIMIT")
[ -n "${GROUP:-}" ] && EVAL_ARGS+=(--group-size "$GROUP")
# Fail on a config error before spending time on the model download.
uv run --no-sync eval "${EVAL_ARGS[@]}" --run.name "${RUN_NAME}_dryrun" --clean --dry-run
[ -n "${RESUME:-}" ] && EVAL_ARGS+=(--resume)

INF_LOG=$OUT_DIR/$RUN_NAME.inference.log
uv run --no-sync inference --vllm.model "$MODEL" --vllm.tensor-parallel-size "$TP" --vllm.data-parallel-size "$DP" \
  --vllm.max-model-len "$MAX_LEN" "${INF_EXTRA[@]}" > "$INF_LOG" 2>&1 &
INF_PID=$!
trap 'kill $INF_PID 2>/dev/null || true; wait $INF_PID 2>/dev/null || true' EXIT
echo "inference pid $INF_PID, log $INF_LOG"
for i in $(seq 1 180); do
  curl -sf http://localhost:8000/v1/models > /dev/null && break
  kill -0 $INF_PID 2>/dev/null || { echo "inference died"; tail -50 "$INF_LOG"; exit 1; }
  sleep 20
done
curl -sf http://localhost:8000/v1/models || { echo "inference not up after 60 min"; tail -50 "$INF_LOG"; exit 1; }
echo; echo "server up after ~$((i * 20)) s"

uv run --no-sync eval "${EVAL_ARGS[@]}"
grep -h SUCCESS "$OUT_DIR/$RUN_NAME/logs/latest/eval.log" || true
