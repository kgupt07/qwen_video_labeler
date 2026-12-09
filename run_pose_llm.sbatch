#!/bin/bash
#SBATCH --job-name=pose-llm
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=pose-llm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project folder}"
RUN_DIR=${1:?Pass the prepared run directory}
MODEL_DIR=${2:?Pass the downloaded model snapshot directory}
MODE=${3:-full}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PYTHON=.venv-pose-llm/bin/python
if [[ "$MODE" == smoke ]]; then
    "$PYTHON" -u -m mp_pipeline.pose_llm infer --run-dir "$RUN_DIR" --model-dir "$MODEL_DIR" --max-new-windows 20
elif [[ "$MODE" == infer ]]; then
    "$PYTHON" -u -m mp_pipeline.pose_llm infer --run-dir "$RUN_DIR" --model-dir "$MODEL_DIR"
elif [[ "$MODE" == full ]]; then
    "$PYTHON" -u -m mp_pipeline.pose_llm infer --run-dir "$RUN_DIR" --model-dir "$MODEL_DIR"
    "$PYTHON" -u -m mp_pipeline.pose_llm evaluate --run-dir "$RUN_DIR"
else
    echo 'Mode must be smoke, infer, or full' >&2
    exit 2
fi
