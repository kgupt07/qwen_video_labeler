#!/bin/bash
# Prompt-v2 experiment on the validation set, 20 s windows, no overlap (see compare_runs.py for the comparison).
#   C = new labels, no context
#   D = new labels, context from the OLD free-text descriptions (reused from outputs_binary, no describe pass)
#   G = new structured descriptions only (describe pass, no labels): the gate, checked with check_descriptions.py
#   E = new labels, context from the NEW structured descriptions (reused from G's output, so no second describe pass)
# usage (login node, from the repo):
#   bash scripts/submit_v2.sh            -> stage 1: C, D and G, plus an eval job for C and for D
#   STAGE=2 bash scripts/submit_v2.sh    -> stage 2: E plus its eval (run only if the gate passes)
#   DRY=1 bash scripts/submit_v2.sh      -> print the sbatch commands without submitting
set -e
ROOT=${ROOT:-/scratch/scholar/gupt1131}
REPO=$ROOT/qwen_video_labeler
VENV=$ROOT/qwen_ws
DATA=$ROOT/videos/validation
OLD=outputs_binary            # where the Nov 23 context run (old descriptions) lives
OUT=outputs_binary_v2
W=20
CTX=120
STAGE=${STAGE:-1}
MEM=${MEM:-24G}
NAMES=(P34 P48 P61)
VIDEOS=(P34/p34-video1752911593 P48/p48-video1089202374 P61/p61-video1756499158)
EAFS=(P34/P34.eaf P48/P48.eaf P61/P61.eaf)

cd "$REPO"
mkdir -p logs "$OUT"
submit() { if [ -n "$DRY" ]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }
label() {  # $1 = video path; env vars passed through to run.sbatch
  submit --partition=gpu --gres=gpu:1 --constraint="a40|a30" --mem="$MEM" scripts/run.sbatch "$1" "$W"
}
evaluate() {  # $1 = run letter, $2 = filename middle part (between _s20 and _task), $3 = dependency list
  local pairs=""
  for i in "${!NAMES[@]}"; do
    pairs+=" --pair ${NAMES[$i]} $DATA/${EAFS[$i]} $REPO/$OUT/$(basename "${VIDEOS[$i]}")_w${W}_s${W}$2_task.windows.jsonl"
  done
  submit --dependency=afterok:$3 --kill-on-invalid-dep=yes --account=scholar --partition=cpu \
    --output=logs/eval-v2-$1-%j.out \
    --wrap "cd $REPO && source $VENV/bin/activate && python src/evaluate_binary.py $pairs --per-second --out-dir $REPO/eval_binary_validation_w20_v2_$1_persec"
}

if [ "$STAGE" = 1 ]; then
  c=(); d=(); g=()
  for i in "${!NAMES[@]}"; do
    v=$DATA/${VIDEOS[$i]}.mp4
    stem=$(basename "${VIDEOS[$i]}")
    old=$REPO/$OLD/${stem}_w${W}_s${W}_ctx${CTX}_task.windows.jsonl
    [ -f "$old" ] || { echo "missing old descriptions: $old"; exit 1; }
    c+=("$(LABELS=configs/labels_binary.json OUT=$OUT label "$v")")
    d+=("$(LABELS=configs/labels_binary.json OUT=$OUT CTX=$CTX REUSE=$old RUNTAG=_olddesc label "$v")")
    g+=("$(LABELS=configs/labels_binary.json OUT=$OUT DESCONLY=1 label "$v")")
    echo "${NAMES[$i]}: C ${c[-1]}  D ${d[-1]}  G ${g[-1]}"
  done
  echo "eval C -> $(evaluate C "" "$(IFS=:; echo "${c[*]}")")"
  echo "eval D -> $(evaluate D "_ctx${CTX}_olddesc" "$(IFS=:; echo "${d[*]}")")"
  echo "gate: when G finishes, run"
  gate="python src/check_descriptions.py"
  for i in "${!NAMES[@]}"; do
    gate+=" --pair ${NAMES[$i]} $DATA/${EAFS[$i]} $OUT/$(basename "${VIDEOS[$i]}")_w${W}_s${W}_desconly_task.windows.jsonl"
  done
  echo "  $gate"
else
  e=()
  for i in "${!NAMES[@]}"; do
    stem=$(basename "${VIDEOS[$i]}")
    new=$REPO/$OUT/${stem}_w${W}_s${W}_desconly_task.windows.jsonl
    [ -n "$DRY" ] || [ -f "$new" ] || { echo "missing new descriptions: $new (run stage 1 first)"; exit 1; }
    e+=("$(LABELS=configs/labels_binary.json OUT=$OUT CTX=$CTX REUSE=$new RUNTAG=_newdesc label "$DATA/${VIDEOS[$i]}.mp4")")
    echo "${NAMES[$i]}: E ${e[-1]}"
  done
  echo "eval E -> $(evaluate E "_ctx${CTX}_newdesc" "$(IFS=:; echo "${e[*]}")")"
fi
