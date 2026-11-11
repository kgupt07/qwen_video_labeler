#!/bin/bash
#SBATCH --job-name=pose-rf-loo
#SBATCH --account=scholar
#SBATCH --partition=cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=rf-holdout-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Home project folder}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
.venv-mediapipe/bin/python -u -m mp_pipeline.rf_holdout --run-name "${1:-rf_participant_holdout}" --jobs "$SLURM_CPUS_PER_TASK"
