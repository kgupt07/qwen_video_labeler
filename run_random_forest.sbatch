#!/bin/bash
#SBATCH --job-name=pose-rf
#SBATCH --account=scholar
#SBATCH --partition=cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=rf-train-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Home project folder}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
.venv-mediapipe/bin/python -u -m mp_pipeline.random_forest --run-name "${1:-rf_shoulders_experiment02}" --jobs "$SLURM_CPUS_PER_TASK"
