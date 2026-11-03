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

# usage: sbatch run_test.sbatch /path/to/video.mp4 [n_windows] [window_sec]
VIDEO=$1
NWIN=${2:-10}
WINDOW=${3:-10}

mkdir -p logs outputs_test
# module load python                            # match what you used to create the venv
source /scratch/scholar/gupt1131/qwen_ws/bin/activate        # fill in: your venv location
export HF_HOME=/scratch/scholar/gupt1131/hf_cache
export HF_HUB_OFFLINE=1

nvidia-smi
python -c "import torch; print('cuda available:', torch.cuda.is_available())"

time python label_video.py --video "$VIDEO" --window-sec "$WINDOW" --max-windows "$NWIN" --out-dir outputs_test
echo "--- first results ---"
head -n 5 outputs_test/*_w${WINDOW}_s${WINDOW}.windows.jsonl

