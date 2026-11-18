#!/bin/bash
#SBATCH --job-name=pose-stgcn-big
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=stgcn-expanded-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Home project folder}"
RUN_NAME=${1:?Provide a fresh run name}
SETTINGS=${2:?Provide frozen settings from submit_stgcn_expanded.py}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
.venv-mediapipe/bin/python -u scholar_run.py --settings "$SETTINGS" train --run-name "$RUN_NAME" --device cuda
.venv-mediapipe/bin/python -u -m mp_pipeline.evaluate_expanded --settings "$SETTINGS" --run-name "$RUN_NAME" --device cuda
