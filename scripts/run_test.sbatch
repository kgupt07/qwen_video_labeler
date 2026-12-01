#!/bin/bash
#SBATCH --job-name=qwenvl-test
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --qos=debug                   # high priority, 30 min max, one job at a time
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

# usage: sbatch scripts/run_test.sbatch /path/to/video.mp4 [n_windows] [window_sec]
VIDEO=$1
NWIN=${2:-10}
WINDOW=${3:-10}
LABELS=${LABELS:-configs/labels.json}    # e.g. LABELS=configs/labels_binary.json
CTX=${CTX:-0}                    # e.g. CTX=120 to test the text history
SUFFIX=""
if [ "$CTX" != "0" ]; then SUFFIX="_ctx$CTX"; fi

mkdir -p logs outputs_test
# module load python                            # match what you used to create the venv
source /scratch/scholar/gupt1131/qwen_ws/bin/activate
export HF_HOME=/scratch/scholar/gupt1131/hf_cache
export HF_HUB_OFFLINE=1

nvidia-smi
python -c "import torch; print('cuda available:', torch.cuda.is_available())"

time python src/label_video.py --video "$VIDEO" --window-sec "$WINDOW" --max-windows "$NWIN" --labels "$LABELS" --context-sec "$CTX" --out-dir outputs_test
echo "--- results ---"
tail -n 3 outputs_test/*_w${WINDOW}_s${WINDOW}${SUFFIX}.windows.jsonl

