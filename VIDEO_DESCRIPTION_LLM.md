# Video descriptions → text LLM

This pilot uses Khushi Gupta’s Qwen2.5-VL description generator from the repository’s main branch. Qwen2.5-VL-7B-Instruct sees sampled video frames and writes notes about visible actions, hands, eyes and devices. Qwen2.5-3B-Instruct then sees only the current description and returns an on-task or off-task score. The existing evaluation script reads the ELAN annotations after scoring. This experiment requires no MediaPipe extraction, landmarks, or pose caches.

Start with P34/P61 at a fixed 0.50 cutoff. Use full recordings, 20-second non-overlapping clips, and 2 sampled frames per second. The older pose experiment used 10-second overlapping windows, so the results compare pipelines on the same participants and timeline rather than isolating the effect of the features. The description itself can omit events or misdescribe objects. Inspect notes for recognizable actions and unsupported details before interpreting the scores.

## Set up on Scholar

Use the existing expanded `scholar_paths.json` and `.venv-pose-llm`. Reuse the existing text model snapshot from `pose_llm_model.json`. Stage the video-model weights on an internet-enabled node before the GPU job. Below, `VLM_PYTHON` must point to a Python executable in a working video-Qwen environment with PyTorch, Transformers, Accelerate, OpenCV, Pillow, and qwen-vl-utils. `VLM_MODEL` must point to the local Qwen2.5-VL-7B-Instruct snapshot. The video jobs request an A30 or A40, as in the peer’s workflow.

```bash
cd ~/qwen_video_labeler
git fetch origin
git switch --track origin/videoDescriptionLLM
git worktree add --detach ../qwen_description_source b1f7c3b64d94ed499d4e863e014bba1cb7551172

source .venv-pose-llm/bin/activate
SCRATCH_PROJECT=$(python -c 'import json; print(json.load(open("scholar_paths.json"))["scratch"])')
DESC_DIR="$SCRATCH_PROJECT/outputs_mp/video_description_llm_v1"
TEXT_RUN="$SCRATCH_PROJECT/runs/video_description_llm_v1"
TEXT_MODEL=$(python -c 'import json; print(json.load(open("pose_llm_model.json"))["path"])')
PEER_REPO="$(cd ../qwen_description_source && pwd)"
VLM_PYTHON=/absolute/path/to/video-qwen-venv/bin/python
VLM_MODEL=/absolute/path/to/local/Qwen2.5-VL-7B-Instruct/snapshot
```

If your peer’s saved descriptions already cover these exact videos and full 20-second grids, you can use those files in place of generating them. The preparation command checks the count and timestamps. Task-only descriptions and partial logs will be rejected. Keep a record of the generator’s configuration for reused files.

## Pilot and full run

Generate five descriptions on P34 and read the resulting JSONL in the VS Code editor. The pilot checks video-model loading and description quality. After it completes, use the same model and environment for the full runs so P34 can resume from those five windows.

```bash
sbatch --time=00:30:00 run_video_descriptions.sbatch "$PEER_REPO" "$VLM_PYTHON" "$VLM_MODEL" "$DESC_DIR" P34 5
# After the pilot completes, submit both full description jobs.
sbatch run_video_descriptions.sbatch "$PEER_REPO" "$VLM_PYTHON" "$VLM_MODEL" "$DESC_DIR" P34
sbatch run_video_descriptions.sbatch "$PEER_REPO" "$VLM_PYTHON" "$VLM_MODEL" "$DESC_DIR" P61
```

Once both description jobs complete, prepare 797 text inputs and submit the classifier. The preparation step saves the description file hashes and keeps human annotations separate from the classification messages.

```bash
python -m mp_pipeline.pose_llm prepare-descriptions --description-dir "$DESC_DIR" --run-dir "$TEXT_RUN" &&
sbatch run_pose_llm.sbatch "$TEXT_RUN" "$TEXT_MODEL" full
```

Results are in `"$TEXT_RUN/comparison.json"`. Compare off-task precision, recall, F1, false alarms and complete events per participant. The prior pose-LLM validation improvement came from one long P61 event, so check whether this pipeline also finds off-task behavior on P34. A later comparison should include the same three previously inspected recordings and a direct-video baseline scored on the same timeline.

## Download the video model if needed

Run this from the activated text environment on an internet-enabled node to set
`VLM_MODEL` to the downloaded snapshot:

```bash
VLM_MODEL=$(python - "$SCRATCH_PROJECT" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct",
                        cache_dir=str(Path(sys.argv[1]) / "hf_cache"),
                        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))
PY
)
```

## Matched comparison on P8, P39, and P71

Use the same video-model snapshot and video Python executable as for P34/P61.
Keep the existing text environment and snapshot. The description jobs use the
same pinned generator, clip length and sampling rate. The final 0.04 seconds of
P8 are included to match the previous full-recording evaluations.

```bash
cd ~/qwen_video_labeler
git pull --ff-only origin videoDescriptionLLM
source .venv-pose-llm/bin/activate
SCRATCH_PROJECT=$(python -c 'import json; print(json.load(open("scholar_paths.json"))["scratch"])')
VAL_TEXT_RUN="$SCRATCH_PROJECT/runs/video_description_llm_v1"
TEST_DESC_DIR="$SCRATCH_PROJECT/outputs_mp/video_description_llm_v1_test"
TEST_TEXT_RUN="$SCRATCH_PROJECT/runs/video_description_llm_v1_test"
TEXT_MODEL=$(python -c 'import json; print(json.load(open("pose_llm_model.json"))["path"])')
PEER_REPO="$(cd ../qwen_description_source && pwd)"
VLM_PYTHON=${VLM_PYTHON:-"$PWD/.venv-video-qwen/bin/python"}

# If VLM_MODEL was lost after reconnecting, recover the cached snapshot from the
# original download. If you used a custom snapshot, set its original path instead.
if [[ -z ${VLM_MODEL:-} ]]; then
  VLM_MODEL=$(python -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct", cache_dir=sys.argv[1], local_files_only=True))' "$SCRATCH_PROJECT/hf_cache")
fi

for recording in P8 P39 P71; do
  sbatch run_video_descriptions.sbatch "$PEER_REPO" "$VLM_PYTHON" "$VLM_MODEL" "$TEST_DESC_DIR" "$recording"
done
```

After all three description jobs complete, prepare the 1,240 clips and submit the
classifier. Preparation checks the saved validation protocol and the classifier
checks the text model files and inference settings against that run.

```bash
python -m mp_pipeline.pose_llm prepare-descriptions --split test \
  --validation-run "$VAL_TEXT_RUN" --description-dir "$TEST_DESC_DIR" --run-dir "$TEST_TEXT_RUN" &&
sbatch run_pose_llm.sbatch "$TEST_TEXT_RUN" "$TEXT_MODEL" full
```

Open `"$TEST_TEXT_RUN/comparison.json"` after the classifier completes. These
recordings support a matched comparison with the prior models.

## Quick comparison on Khushi’s exact task spans

The comparison uses P34/P48/P61 and 21,900 task seconds. Reuse Khushi’s structured
description JSONLs and the exact EAF copies used in her report. The paths below
are from her original submission script. Set the directory variables to your own
accessible copies if these paths are unavailable. Each input must contain the
original 20-second task grid. The whole-video notes from our earlier P34/P61 run
use a different time grid.

```bash
cd ~/qwen_video_labeler
git pull --ff-only origin videoDescriptionLLM
source .venv-pose-llm/bin/activate
PEER_REPO="$(cd ../qwen_description_source && pwd)"
PEER_NOTES=/scratch/scholar/gupt1131/qwen_video_labeler/outputs_binary_v2
PEER_EAFS=/scratch/scholar/gupt1131/videos/validation
SCRATCH_PROJECT=$(python -c 'import json; print(json.load(open("scholar_paths.json"))["scratch"])')
TEXT_MODEL=$(python -c 'import json; print(json.load(open("pose_llm_model.json"))["path"])')
MATCH_RUN="$SCRATCH_PROJECT/runs/video_description_peer_task_v1"

python -m mp_pipeline.peer_description_comparison prepare --peer-repo "$PEER_REPO" \
  --run-dir "$MATCH_RUN" --validation-run "$SCRATCH_PROJECT/runs/video_description_llm_v1" \
  --pair P34 "$PEER_EAFS/P34/P34.eaf" "$PEER_NOTES/p34-video1752911593_w20_s20_desconly_task.windows.jsonl" \
  --pair P48 "$PEER_EAFS/P48/P48.eaf" "$PEER_NOTES/p48-video1089202374_w20_s20_desconly_task.windows.jsonl" \
  --pair P61 "$PEER_EAFS/P61/P61.eaf" "$PEER_NOTES/p61-video1756499158_w20_s20_desconly_task.windows.jsonl" &&
sbatch run_pose_llm.sbatch "$MATCH_RUN" "$TEXT_MODEL" infer
```

Preparation should report 1,096 clips. After the GPU job completes, run the next
command using a Python environment with NumPy and pandas. It uses the peer
evaluator and writes metrics at the text pipeline’s original 0.50 cutoff and at
the report’s 0.70 cutoff. Comparing preset cutoffs avoids a new tuning sweep.

```bash
python -m mp_pipeline.peer_description_comparison evaluate \
  --peer-repo "$PEER_REPO" --run-dir "$MATCH_RUN"
```

Read `$MATCH_RUN/eval_at_0.5/metrics.txt` and `$MATCH_RUN/eval_at_0.7/metrics.txt`.
In each file, use the per-second results when comparing with the report. The two
pipelines differ in what the classifier receives and in the classifier itself.
