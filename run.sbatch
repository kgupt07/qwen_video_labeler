#!/bin/bash
#SBATCH --job-name=qwenvl-label
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --qos=normal                  # normal = up to 4h; use --qos=long (up to 3 days) if you need more
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out

# usage: sbatch run.sbatch /path/to/video.mp4 [window_sec] [stride_sec]
VIDEO=$1
WINDOW=${2:-10}
STRIDE=${3:-$WINDOW}

mkdir -p logs outputs
# module load python                            # if your venv needs it; match what you used to create the venv
# source /path/to/your/venv/bin/activate        # fill in: your venv location
export HF_HOME=/scratch/scholar/gupt1131/hf_cache
export HF_HUB_OFFLINE=1                         # compute nodes often have no internet; pre-download on the login node

python label_video.py --video "$VIDEO" --window-sec "$WINDOW" --stride-sec "$STRIDE" --out-dir outputs
python aggregate.py --windows "outputs/$(basename "${VIDEO%.*}")_w${WINDOW}_s${STRIDE}.windows.jsonl" \
    --smooth-sec 3 --min-segment-sec 5

