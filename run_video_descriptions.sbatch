#!/bin/bash
#SBATCH --job-name=video-descriptions
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|a30
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=video-descriptions-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project folder}"
PEER_REPO=${1:?Pass the pinned description-generator worktree}
VLM_PYTHON=${2:?Pass the Python executable from your video-Qwen environment}
VLM_MODEL=${3:?Pass a locally downloaded Qwen2.5-VL-7B-Instruct snapshot}
DESC_DIR=${4:?Pass the description output directory}
RECORDING=${5:?Pass P34, P61, P8, P39, or P71}
LIMIT=${6:-}
if [[ "$(git -C "$PEER_REPO" rev-parse HEAD)" != b1f7c3b64d94ed499d4e863e014bba1cb7551172 ]] ||
   [[ -n "$(git -C "$PEER_REPO" status --porcelain --untracked-files=no)" ]]; then
    echo 'Use the unmodified pinned description-generator worktree.' >&2
    exit 2
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
VIDEO=$(.venv-pose-llm/bin/python - "$RECORDING" <<'PY'
import json, sys
from mp_pipeline.data import manifest
splits = dict(P34='val', P61='val', P8='test', P39='test', P71='test')
recording = sys.argv[1]
if recording not in splits:
    raise SystemExit('Use P34, P61, P8, P39, or P71.')
with open('scholar_paths.json') as settings:
    rows = manifest(json.load(settings)['manifest'])
print(next(row['video'] for row in rows if row['split'] == splits[recording] and row['id'] == recording))
PY
)
mkdir -p "$DESC_DIR"
args=(--video "$VIDEO" --model "$VLM_MODEL" --out-dir "$DESC_DIR" --window-sec 20
      --stride-sec 20 --sample-fps 2 --describe-only --whole-video --min-window-sec 0.001)
if [[ -n "$LIMIT" ]]; then
    args+=(--max-windows "$LIMIT")
fi
"$VLM_PYTHON" -u "$PEER_REPO/src/label_video.py" "${args[@]}"
