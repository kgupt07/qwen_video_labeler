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

# usage: sbatch scripts/run.sbatch /path/to/video.mp4 [window_sec] [stride_sec]
VIDEO=$1
WINDOW=${2:-10}
STRIDE=${3:-$WINDOW}
OUT=${OUT:-outputs}              # override with: OUT=outputs_binary sbatch ...
LABELS=${LABELS:-configs/labels.json}    # override with: LABELS=configs/labels_binary.json sbatch ...
CTX=${CTX:-0}                    # seconds of text history; override with: CTX=120 sbatch ... (0 = off)
WHOLE=${WHOLE:-}                 # default: label only the study task from task_spans.csv; WHOLE=1 sbatch ... = whole video
REUSE=${REUSE:-}                 # REUSE=old.windows.jsonl: context from saved descriptions, no describe pass (needs CTX)
DESCONLY=${DESCONLY:-}           # DESCONLY=1: describe pass only, no labels (and no aggregate step)
RUNTAG=${RUNTAG:-}               # extra filename tag, e.g. RUNTAG=_newdesc
SUFFIX=""
if [ "$CTX" != "0" ]; then SUFFIX="_ctx$CTX"; fi
if [ -n "$DESCONLY" ]; then SUFFIX+="_desconly"; fi
SUFFIX+="$RUNTAG"
SUFFIX+=$(python3 src/spans.py tag "$(basename "${VIDEO%.*}")" ${WHOLE:+--whole})   # "_task" when a span applies

set -e                                          # stop if any step fails, so aggregate never runs on stale files
mkdir -p logs "$OUT"
# module load python                            # if your venv needs it; match what you used to create the venv
source /scratch/scholar/gupt1131/qwen_ws/bin/activate
export HF_HOME=/scratch/scholar/gupt1131/hf_cache
export HF_HUB_OFFLINE=1                         # compute nodes often have no internet; pre-download on the login node

python src/label_video.py --video "$VIDEO" --window-sec "$WINDOW" --stride-sec "$STRIDE" --labels "$LABELS" --context-sec "$CTX" --out-dir "$OUT" \
    ${WHOLE:+--whole-video} ${REUSE:+--reuse-desc "$REUSE"} ${DESCONLY:+--describe-only} ${RUNTAG:+--run-tag "$RUNTAG"}
[ -n "$DESCONLY" ] && exit 0                   # descriptions only: nothing to aggregate
python src/aggregate.py --windows "$OUT/$(basename "${VIDEO%.*}")_w${WINDOW}_s${STRIDE}${SUFFIX}.windows.jsonl" --labels "$LABELS" \
    --smooth-sec 3 --min-segment-sec 5

