#!/bin/bash
# Submit binary (on/off task) labeling for every video at every window size, then one evaluation job per
# window size that starts only after that window size's three labeling jobs all finish OK.
# usage (from the login node):  bash submit_binary.sh
#   DRY=1 bash submit_binary.sh   -> print the sbatch commands without submitting
set -e
ROOT=${ROOT:-/scratch/scholar/gupt1131}
REPO=$ROOT/qwen_video_labeler
VENV=$ROOT/qwen_ws
OUT=outputs_binary
WINDOWS=(10 20 30)

# participant name | video path under $ROOT/videos (no .mp4) | .eaf path under $ROOT/videos
NAMES=(P07 P69 P06)
VIDEOS=(P07/p07-video1914949190 P69/p69-video1950526979 P06/video1500101215)
EAFS=(P07/P7.eaf P69/P69.eaf P06/P6.eaf)       # <- fix the P06 entries after: ls $ROOT/videos/P06/

cd "$REPO"
mkdir -p logs "$OUT"

for i in "${!NAMES[@]}"; do
  for f in "$ROOT/videos/${VIDEOS[$i]}.mp4" "$ROOT/videos/${EAFS[$i]}"; do
    [ -f "$f" ] || { echo "missing file: $f"; exit 1; }
  done
done

submit() { if [ -n "$DRY" ]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }

for W in "${WINDOWS[@]}"; do
  ids=()
  for i in "${!NAMES[@]}"; do
    id=$(LABELS=labels_binary.json OUT=$OUT submit --partition=gpu --gres=gpu:1 run.sbatch "$ROOT/videos/${VIDEOS[$i]}.mp4" "$W")
    ids+=("$id")
    echo "w${W} ${NAMES[$i]} -> job $id"
  done

  pairs=""
  for i in "${!NAMES[@]}"; do
    stem=$(basename "${VIDEOS[$i]}")
    pairs+=" --pair ${NAMES[$i]} $ROOT/videos/${EAFS[$i]} $REPO/$OUT/${stem}_w${W}_s${W}.windows.jsonl"
  done

  dep=$(IFS=:; echo "${ids[*]}")
  eid=$(submit --dependency=afterok:$dep --kill-on-invalid-dep=yes \
        --account=scholar --partition=cpu \
        --output=logs/eval-w$W-%j.out \
        --wrap "cd $REPO && source $VENV/bin/activate && python evaluate_binary.py $pairs --out-dir $REPO/eval_binary_w$W")
  echo "w${W} eval -> job $eid (waits for $dep)"
done
