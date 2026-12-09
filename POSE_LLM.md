# MediaPipe features into a text LLM on Scholar

Branch: `medipPipeLLM`. First run: `pose_llm_experiment06`.

**Status: implemented and locally tested with synthetic data; the P34/P61 baseline has run on Scholar.
The matched P8/P39/P71 run is ready to submit.** This is a zero-shot inference experiment, not training
or fine-tuning. It tests whether an instruction-following text model can classify
existing pose measurements as on/off task. It does not establish that MediaPipe in
general is sufficient or insufficient for the problem.

## Fixed first experiment

- Text model: **Qwen/Qwen2.5-3B-Instruct**, FP16, one GPU. This is not Qwen2.5-VL.
  The 3B model is a modest starting point for the previously used V100 hardware;
  the GPU smoke test must confirm actual memory use and throughput.
- Inputs: existing MediaPipe caches, 10-second windows, 5-second stride. Each window
  becomes five chronological two-second summaries (fewer for the final partial window).
- Measurements: joint visibility, shoulder-reference validity, mean nose/wrist
  positions relative to the shoulders, and relative movement speed. Only image-plane
  x/y is used. These are not calibrated physical distances, head orientation, gaze,
  object detections, or measurements of attention.
- No raw video, annotation text, participant identity, absolute recording timestamps,
  labels, few-shot examples, or predictions from earlier windows enter the prompt.
- The LLM scores `A=off_task` and `B=on_task` as single next tokens. JSON predictions
  are produced by the runner, not parsed from free-form LLM reasoning. Softmax is
  restricted to these two tokens: scores are **not calibrated probabilities**.
  `label_token_mass` records how much unrestricted next-token probability A/B received.
- The full system prompt lives in `mp_pipeline/pose_llm_features.py` and is copied to
  `prompt.txt` for the run. Missing values are null, never interpreted as no movement
  or automatically as off-task. Speeds do not bridge missing frames.
- Preparation defaults to **P34/P61 validation**. The explicit test mode below selects
  P8/P39/P71. Only the selected caches and references are opened. The references are
  copied for evaluation and are never included in LLM messages.
- Fixed decision threshold 0.50, overlap-weighted one-second timelines, no smoothing.
  Report per-participant and pooled duration precision/recall/F1, accuracy,
  always-on-task accuracy, false-alarm and missed-off-task minutes, and exact/5s events.
- Evaluate full validation recordings. The 20-window smoke is only an operational check;
  it must not be reported as the experiment result or used to select the prompt.

This changes both the classifier and feature representation from ST-GCN. It is a
pipeline comparison, not a pure classifier ablation. Existing RF also uses a richer
feature vector than this text summary. If the result is weak, it would not rule out
all feature encodings or other LLMs. Do not tune on P8/P39/P71: all are already inspected.

## 1. Get the branch on Scholar

From your existing Home project folder, with no other experiment using its code:

```bash
cd ~/qwen_video_labeler
git status --short
git fetch origin
git switch medipPipeLLM
git pull --ff-only origin medipPipeLLM
```

If the local branch does not exist and Git does not auto-track it, use
`git switch --track origin/medipPipeLLM`. Preserve any local edits before switching.

## 2. Create an isolated environment (once)

Use the same Python 3.12 module/interpreter you used for MediaPipe. `python3` below
must resolve to that interpreter (`python3 --version`); use its explicit path if needed.
Leave `.venv-mediapipe` unchanged.

```bash
python3 -m venv .venv-pose-llm
source .venv-pose-llm/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.10.0+cu126' --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-pose-llm.txt
python -c "import torch, transformers, numpy; print(torch.__version__, transformers.__version__, numpy.__version__)"
python -m unittest discover -s tests -p test_pose_llm.py -v
```

The torch build follows the existing Scholar CUDA 12.6 environment fix. CUDA availability
should be checked inside a GPU allocation, not inferred from a login/CPU node. Install
packages/download weights on an internet-enabled node; no GPU is needed for download.
The requirements pin the principal packages; the run records their installed versions.

## 3. Configure existing data and download the model (once)

```bash
python configure_scholar.py --experiment stgcn_expanded
python download_pose_llm.py
```

Configuration uses your existing Scratch locations and the existing expanded dataset.
No new extraction or video upload is required if P34/P61 caches are intact. The download
writes `pose_llm_model.json` with the exact resolved Hugging Face snapshot directory and
revision. Weights are kept in Scratch `hf_cache`, not Git. Retain this file for retries;
do not redownload a different revision during a run. An older snapshot can be requested
with `python download_pose_llm.py --revision COMMIT_SHA`.

## 4. Prepare the validation inputs (once, on an allocated CPU session)

```bash
source .venv-pose-llm/bin/activate
RUN_DIR=$(python -c 'import json; from pathlib import Path; s=json.load(open("scholar_paths.json")); print(Path(s["scratch"])/"runs"/"pose_llm_experiment06")')
MODEL_DIR=$(python -c 'import json; print(json.load(open("pose_llm_model.json"))["path"])')
python -m mp_pipeline.pose_llm prepare --settings scholar_paths.json --run-dir "$RUN_DIR"
python -m pip freeze > "$RUN_DIR/environment.txt"
```

Preparation refuses to overwrite an existing directory. If a preparation fails, inspect
the error and choose a fresh run directory after fixing it. For a successfully prepared
run, do not prepare again: inference resumes from its saved inputs. The paths assigned
above can be recomputed after reconnecting; recomputing them does not prepare anything.

## 5. Submit the 20-window GPU smoke

```bash
sbatch --time=00:30:00 run_pose_llm.sbatch "$RUN_DIR" "$MODEL_DIR" smoke
```

Use the returned job number to inspect `pose-llm-JOB_ID.out` and scheduler accounting:

```bash
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode,MaxRSS
tail -30 pose-llm-JOB_ID.out
```

Success means 20 scored windows, no CUDA/import/token-length error, and a successful
job exit. The smoke begins at the first prepared recording; it is not a balanced or
representative research sample. Each line reports timing and token counts are saved.
If memory, environment, or input limits fail, stop and inspect rather than silently
switching model, prompt, dtype, or truncating inputs in the same run.

## 6. After the smoke succeeds, submit the full run

```bash
sbatch run_pose_llm.sbatch "$RUN_DIR" "$MODEL_DIR" full
```

This resumes after the smoke predictions and then evaluates both complete recordings.
Jobs request one GPU, four CPU cores, 32 GB host memory, and four hours. Actual throughput
is not known yet. If a job times out, rerun the same full command; completed windows
remain saved. Do not submit two writers simultaneously. A process lock prevents duplicate
writers; a truncated final JSONL write is repaired on resume. Changed model files,
features, prompt, core code, or principal package versions are rejected on resume.
GPU model is recorded per window because Scholar may assign a different card on retry;
hardware-level bitwise reproducibility is not guaranteed.

## 7. Read and share the results

```bash
cat "$RUN_DIR/comparison.json"
```

The output directory includes:

| File | Purpose |
|---|---|
| `features.jsonl`, `prompt.txt` | Exactly the pose inputs and fixed prompt |
| `prepared.json`, `references/` | Frozen provenance and validation annotations for evaluation |
| `inference.json`, `environment.txt` | Model-file hashes, runtime settings, package versions |
| `predictions.jsonl` | Resumable window label scores, A/B token mass, token count, GPU and timing |
| `P34.segments.json`, `P61.segments.json` | Complete thresholded prediction timelines |
| `comparison.json` | Final individual and pooled metrics; absent until full evaluation succeeds |

Evaluation can be repeated without the model or a GPU:
`python -m mp_pipeline.pose_llm evaluate --run-dir "$RUN_DIR"`.
Incomplete runs and changed reference annotations are rejected. Reported runtime covers
window scoring, not model loading, preparation, or queue wait.

For context, the natural expanded ST-GCN had pooled validation off-task F1 **20.09%**
and **3.55 false-alarm minutes**; balanced ST-GCN had **13.09%** and **29.78 minutes**.
Compare the complete P34/P61 result against those values, as well as individual participants
and recall. These are development comparisons, not a new held-out performance estimate.

## Verification and sources

Local synthetic tests cover missing/null features, partial windows, no motion across gaps,
chronological summaries, split isolation, stale-cache rejection, frozen-input checks,
interrupted-write recovery, rejection of invalid/incomplete predictions, and exact
duration/false-alarm pooling. They do not validate LLM research performance. The real
tokenizer/model/GPU combination must pass the Scholar smoke before the full run.

- [Official Qwen2.5-3B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [Transformers 4.57.1 Qwen2 API](https://huggingface.co/docs/transformers/v4.57.1/model_doc/qwen2)
- Historical comparisons: `EXPERIMENT_LOG.md`, `STGCN_EXPANDED.md`, `BALANCED_STGCN.md`.

## Matched comparison on P8/P39/P71

Use the completed P34/P61 run and the same Scholar environment and model snapshot.
The new run records the source validation report hash and checks that the model
files, prompt, feature code, extraction, environment, and scoring settings match.
P8/P39/P71 were previously inspected and support comparison with the two expanded
ST-GCN runs. Use new participants for a fresh estimate of generalization.

```bash
cd ~/qwen_video_labeler
git pull --ff-only origin medipPipeLLM
source .venv-pose-llm/bin/activate

VAL_RUN=$(python -c 'import json; from pathlib import Path; print(Path(json.load(open("scholar_paths.json"))["scratch"]) / "runs" / "pose_llm_experiment06")')
MODEL_DIR=$(python -c 'import json; print(json.load(open("pose_llm_model.json"))["path"])')
TEST_RUN="${VAL_RUN}_test"

python -m mp_pipeline.pose_llm prepare --split test --validation-run "$VAL_RUN" --run-dir "$TEST_RUN" &&
sbatch run_pose_llm.sbatch "$TEST_RUN" "$MODEL_DIR" full
```

Use the new job ID with `sacct`. After completion, read `"$TEST_RUN/comparison.json"`.
Compare pooled off-task F1 and false alarms with the prior natural ST-GCN
(6.54%, 23.13 minutes) and balanced ST-GCN (13.58%, 69.10 minutes). Check
participant-level metrics to see whether performance depends on one recording.
If GPU inference is interrupted, submit the same full command again to resume
from the prepared run.
