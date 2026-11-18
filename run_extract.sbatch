#!/bin/bash
#SBATCH --job-name=pose-extract
#SBATCH --account=scholar
#SBATCH --partition=cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=mp-extract-%j.out
set -euo pipefail
# One recording per job. Benchmark before assuming the full run fits four hours.
# Usage: sbatch run_extract.sbatch P7
cd "${SLURM_SUBMIT_DIR:?Submit using sbatch from the Home project folder}"
RECORDING=${1:?Provide a recording id from the active manifest, e.g. P34}
.venv-mediapipe/bin/python scholar_run.py --settings "${2:-scholar_paths.json}" extract --recording "$RECORDING"
