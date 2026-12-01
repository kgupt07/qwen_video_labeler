#!/bin/bash
# Submit binary (on/off task) labeling for every video at every window size, then one evaluation job per
# window size that starts only after that window size's three labeling jobs all finish OK.
# usage (from the login node):  bash scripts/submit_binary.sh
#   SPLIT=validation bash scripts/submit_binary.sh   -> run the validation videos instead of testing (default)
#   WHOLE=1 bash scripts/submit_binary.sh            -> label and score whole videos, ignoring task_spans.csv
#   DRY=1 bash scripts/submit_binary.sh              -> print the sbatch commands without submitting
#   GPU=a40 bash scripts/submit_binary.sh            -> force one GPU type for every window size (Slurm --constraint)
#   WINDOWS="20 30" bash scripts/submit_binary.sh    -> only these window sizes
# By default only each video's study task (task_spans.csv) is labeled and scored; videos with no row run whole.
# GPU choice: the 7B model is ~16 GB, so it does not fit on the 16 GB V100s (it gets offloaded to CPU, which is
# slow, and 20/30 s windows ran out of GPU memory there). 10/20 s windows run on an A40 (48 GB) or A30 (24 GB),
# whichever frees up first; 30 s windows need more headroom, so A40 only.
set -e
ROOT=${ROOT:-/scratch/scholar/gupt1131}
REPO=$ROOT/qwen_video_labeler
VENV=$ROOT/qwen_ws
OUT=outputs_binary
read -ra WINDOWS <<< "${WINDOWS:-10 20 30}"
MEM=${MEM:-24G}       # host RAM; labeling peaked at ~6.6 GB, run.sbatch's 48G only slows scheduling
gpu_for() { if [ -n "$GPU" ]; then echo "$GPU"; elif [ "$1" -ge 30 ]; then echo "a40"; else echo "a40|a30"; fi; }
SPLIT=${SPLIT:-testing}
DATA=$ROOT/videos/$SPLIT

# participant name | video path under $DATA (no .mp4) | .eaf path under $DATA
case "$SPLIT" in
  testing)
    NAMES=(P07 P69 P06)
    VIDEOS=(P07/p07-video1914949190 P69/p69-video1950526979 P06/video1500101215)
    EAFS=(P07/P7.eaf P69/P69.eaf P06/P6.eaf)
    ;;
  validation)
    NAMES=(P34 P48 P61)
    VIDEOS=(P34/p34-video1752911593 P48/p48-video1089202374 P61/p61-video1756499158)
    EAFS=(P34/P34.eaf P48/P48.eaf P61/P61.eaf)
    ;;
  *) echo "unknown SPLIT: $SPLIT (use testing or validation)"; exit 1 ;;
esac

cd "$REPO"
mkdir -p logs "$OUT"
EVAL_TAG=${WHOLE:+_whole}
TAGS=()   # per video: "_task" if its windows file is span-restricted
for i in "${!NAMES[@]}"; do TAGS+=("$(python3 src/spans.py tag "$(basename "${VIDEOS[$i]}")" ${WHOLE:+--whole})"); done

for i in "${!NAMES[@]}"; do
  for f in "$DATA/${VIDEOS[$i]}.mp4" "$DATA/${EAFS[$i]}"; do
    [ -f "$f" ] || { echo "missing file: $f"; exit 1; }
  done
done

submit() { if [ -n "$DRY" ]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }

for W in "${WINDOWS[@]}"; do
  ids=()
  for i in "${!NAMES[@]}"; do
    id=$(LABELS=configs/labels_binary.json OUT=$OUT WHOLE=$WHOLE submit --partition=gpu --gres=gpu:1 --constraint="$(gpu_for "$W")" --mem="$MEM" scripts/run.sbatch "$DATA/${VIDEOS[$i]}.mp4" "$W")
    ids+=("$id")
    span="whole video"; [ -n "${TAGS[$i]}" ] && span="task span"
    echo "w${W} ${NAMES[$i]} [$span] -> job $id"
  done

  pairs=""
  for i in "${!NAMES[@]}"; do
    stem=$(basename "${VIDEOS[$i]}")
    pairs+=" --pair ${NAMES[$i]} $DATA/${EAFS[$i]} $REPO/$OUT/${stem}_w${W}_s${W}${TAGS[$i]}.windows.jsonl"
  done

  dep=$(IFS=:; echo "${ids[*]}")
  eid=$(submit --dependency=afterok:$dep --kill-on-invalid-dep=yes \
        --account=scholar --partition=cpu \
        --output=logs/eval-$SPLIT-w$W$EVAL_TAG-%j.out \
        --wrap "cd $REPO && source $VENV/bin/activate && python src/evaluate_binary.py $pairs ${WHOLE:+--whole-video} --out-dir $REPO/eval_binary_${SPLIT}_w$W$EVAL_TAG")
  echo "w${W} $SPLIT eval -> job $eid (waits for $dep)"
done
