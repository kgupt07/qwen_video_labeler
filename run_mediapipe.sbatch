#!/bin/bash
#SBATCH --job-name=pose-stgcn
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=mp-train-%j.out
set -euo pipefail
# Submit from the uploaded Home project folder after configure_scholar.py.
# Usage: sbatch run_mediapipe.sbatch experiment01
cd "${SLURM_SUBMIT_DIR:?Submit using sbatch from the Home project folder}"
RUN_NAME=${1:?Provide a new run name, e.g. experiment01}
.venv-mediapipe/bin/python scholar_run.py train --run-name "$RUN_NAME" --device cuda
