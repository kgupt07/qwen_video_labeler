# qwen_video_labeler
 
Label long study-session videos (~2 hr) with Qwen2.5-VL-7B-Instruct by sliding a fixed-length window over the video and scoring each clip against a small label set. Output is a list of `(start, end, label)` segments in full-video time. A second set of scripts compares the model against human ELAN (`.eaf`) annotations.
 
Two label sets are supported, chosen with the `LABELS` variable / `--labels` flag:
 
| File | Labels | Use |
|---|---|---|
| `labels.json` | Break (B0), Digital Distraction (D0), Non-Digital Distraction (D1), None (studying) | Fine-grained codebook labels |
| `labels_binary.json` | On task, Off task | Current focus. Any human annotation counts as off task, anything unannotated as on task |
 
The label descriptions are pasted into the prompt, so their wording matters.
 
> **Status**
> - `aggregate.py`, `evaluate.py` and `evaluate_binary.py` were tested on synthetic data.
> - `label_video.py` has run on Scholar with 10 s windows. 20 s and 30 s windows ran out of GPU memory immediately (see Notes).
> - The text-context mode (`--context-sec`) has had its window, history and resume logic tested with the model calls stubbed out. It has **not** yet been run with the real model, so do the smoke test below first.
 
## How it works
 
1. **Window the video.** Window length `W` and stride `S` (defaults: 10 s, `S = W`). The last window is clipped to the video end.
2. **Sample frames** in each window at `--sample-fps` (default 2) and pass them to the model as a video input.
3. **Score the clip.** Each label has a single-letter id (A, B, ...). The prompt asks for one letter, and the next-token logits over those letters are softmaxed into a probability per label. There is no free-text answer to parse.
4. **Write one JSONL line per window.** The file is appended as it goes, so a job that dies or times out resumes from where it stopped.
5. **Aggregate** (`aggregate.py`, CPU only). Window probabilities are projected onto a 1 s timeline, averaged where windows overlap, optionally smoothed, argmaxed, and merged into segments. Segments shorter than `--min-segment-sec` are absorbed into a neighbor.
Inference and aggregation are separate so smoothing and minimum segment length can be tuned without re-running the model. Changing `W`, `S`, `sample-fps` or the context setting requires a new inference run.
 
### Optional text context
 
With `--context-sec 120` (or `CTX=120` through `run.sbatch`), each window goes through two passes:
 
1. **Describe.** The model writes one or two plain sentences about the clip: what the person is doing and what they are looking at. It sees only that clip, so a wrong description cannot carry forward through earlier labels or earlier descriptions.
2. **Score.** The label is picked from the clip plus a text block with the descriptions of the preceding `context-sec` seconds (12 windows at 10 s), oldest first, marked like `[20s to 10s ago]`. The model is told to judge only the current clip and use the background for context.
Notes on the mechanics:
 
- The first windows get less than a full history, and window 0 gets none.
- With an overlapping stride, the history uses the non-overlapping windows that end at the current start.
- The history is rebuilt from the output file when a job resumes.
- Each output line stores `desc` and the exact `context` text that was used.
- Cost is about 2 to 2.5 times the no-context run, since each window now generates text and is scored.
## Layout
 
```
qwen_video_labeler/
├── label_video.py       # GPU: sliding-window scoring (+ optional text context) -> *.windows.jsonl
├── aggregate.py         # CPU: windows -> segments (csv/json)
├── evaluate.py          # CPU: model vs human .eaf, 4 labels (B0/D0/D1/NONE)
├── evaluate_binary.py   # CPU: model vs human .eaf, on task vs off task
├── run.sbatch           # Slurm wrapper: label_video.py then aggregate.py
├── run_test.sbatch      # short smoke test (a few windows, prints the GPU)
├── submit_binary.sh     # submits 10/20/30 s binary runs for all videos + an eval job per window size
├── labels.json          # 4-label set
├── labels_binary.json   # on/off task set
├── logs/                # Slurm output (create manually, gitignored)
├── outputs*/            # results (gitignored)
└── eval_*/              # evaluation results (gitignored)
```
 
Large things live outside the repo (paths are examples):
 
```
/scratch/.../<user>/
├── qwen_ws/             # virtualenv
├── hf_cache/            # HF_HOME, model weights (~16 GB)
└── videos/
    └── P07/             # one folder per participant: the video, its audio, and the .eaf
```
 
## Setup
 
```bash
# python env (load your cluster's python module first)
python -m venv /scratch/.../<user>/qwen_ws
source /scratch/.../<user>/qwen_ws/bin/activate
pip install torch transformers accelerate qwen-vl-utils opencv-python-headless pillow numpy pandas matplotlib
 
# model weights: do this on the login node (compute nodes often have no internet)
mkdir -p /scratch/.../<user>/hf_cache
export HF_HOME=/scratch/.../<user>/hf_cache
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct
 
# project folders
mkdir -p logs outputs
```
 
In `run.sbatch` and `run_test.sbatch`, check the account, the partition, the env activation line and `HF_HOME` (must match the path used for the download).
 
Scholar specifics: jobs must name a partition explicitly (`--partition=gpu` for labeling, `--partition=cpu` for evaluation) and the account is `scholar`. The `normal` QoS allows 4 hours; use `--qos=long` for more.
 
Check the GPU build on a GPU node, not the login node:
 
```bash
python -c "import torch; print(torch.cuda.is_available())"
```
 
## Usage
 
Run everything from the repo directory (paths in the scripts are relative). `run.sbatch` takes the video, a window length and an optional stride, and reads three optional environment variables:
 
| Variable | Default | Meaning |
|---|---|---|
| `LABELS` | `labels.json` | Label file |
| `OUT` | `outputs` | Output folder |
| `CTX` | `0` | Seconds of text history; `0` turns it off |
 
```bash
# binary, 10 s windows, no overlap
LABELS=labels_binary.json OUT=outputs_binary sbatch --partition=gpu --gres=gpu:1 run.sbatch /scratch/.../videos/P07/video.mp4 10
 
# 10 s windows, 5 s stride (overlap)
LABELS=labels_binary.json OUT=outputs_binary sbatch --partition=gpu --gres=gpu:1 run.sbatch /scratch/.../videos/P07/video.mp4 10 5
 
# with 2 minutes of text context
LABELS=labels_binary.json OUT=outputs_binary CTX=120 sbatch --partition=gpu --gres=gpu:1 run.sbatch /scratch/.../videos/P07/video.mp4 10 10
```
 
Smoke test before a long run (15 windows, fills the 12-window context):
 
```bash
LABELS=labels_binary.json CTX=120 sbatch --qos=normal run_test.sbatch /scratch/.../videos/P07/video.mp4 15
```
 
Check the log for `cuda available: True`, the GPU model and memory, and, with context on, that each `desc` reads as a literal description.
 
`submit_binary.sh` submits the binary runs for all three participants at 10, 20 and 30 s windows. It also queues one evaluation job per window size, chained with `--dependency=afterok` so it starts only after that window size's labeling jobs finish. `DRY=1 bash submit_binary.sh` prints the commands without submitting.
 
Direct invocation, without Slurm:
 
```bash
python label_video.py --video video.mp4 --labels labels_binary.json --window-sec 10 --stride-sec 5 --context-sec 120 --out-dir outputs_binary
python aggregate.py --windows outputs_binary/video_w10_s5_ctx120.windows.jsonl --labels labels_binary.json --smooth-sec 3 --min-segment-sec 5
```
 
### Parameters
 
| Flag | Default | Notes |
|---|---|---|
| `--window-sec` | 10 | Clip length per forward pass. Larger windows use more GPU memory. |
| `--stride-sec` | = window | Smaller than window gives overlap and sharper boundaries, at proportionally more compute. |
| `--sample-fps` | 2 | Frames per second fed to the model. |
| `--max-pixels` | 360*420 | Per-frame pixel cap; the main lever on memory and speed. |
| `--context-sec` | 0 | Seconds of text history from earlier windows. 0 = off. |
| `--describe-tokens` | 60 | Maximum length of each window description. |
| `--max-windows` | none | Only process the first N pending windows (smoke tests). |
| `--min-window-sec` | 1 | Trailing windows shorter than this are dropped. |
| `--smooth-sec` (aggregate) | 0 | Moving average over probabilities. |
| `--min-segment-sec` (aggregate) | 0 | Short segments are absorbed into a neighbor. |
| `--bin-sec` (aggregate) | 1 | Timeline resolution. |
 
## Outputs
 
Files are named `<video>_w{W}_s{S}[_ctx{C}].*`, so runs with different settings don't overwrite each other and the resume logic never mixes them.
 
- `*.windows.jsonl`: one line per window: `start`, `end`, `probs` (per label id), `pred`. With context on, also `desc` and `context`. This is the expensive file; back it up.
- `*.segments.csv` / `*.segments.json`: merged segments with `start_sec`, `end_sec`, `start`/`end` (`HH:MM:SS`), `label_id`, `label`, `mean_prob`.
## Evaluation against human `.eaf` annotations
 
Both scripts read the ELAN XML directly (no extra packages beyond pandas and numpy), build a human label for each model window, and report a confusion matrix, per-label precision / recall / F1, accuracy next to the most-common-label baseline, macro-F1, Cohen's kappa, and human-vs-model minutes. Each is shown for all participants pooled, per participant, and for "pure" windows where one label covers at least 80% of the window.
 
**`evaluate_binary.py`** (on vs off task)
 
- Any annotation, whatever its code, is off task. Anything unannotated is on task.
- A window is off task if annotations cover at least half of it (a tie counts as off task).
- Model ids map `A` to on task and `B` to off task.
- Extras: how often the model catches each human code (B0, D0, D1) and a precision/recall table over thresholds on the model's P(off task).
**`evaluate.py`** (4 labels)
 
- The human label for a window is the one covering the most seconds. Unannotated time is `NONE`.
- Model ids map `A, B, C, D` to `B0, D0, D1, NONE`, matching `labels.json`.
```bash
python evaluate_binary.py \
  --pair P07 /scratch/.../videos/P07/P7.eaf /scratch/.../qwen_video_labeler/outputs_binary/<video>_w10_s10.windows.jsonl \
  --pair P69 /scratch/.../videos/P69/P69.eaf /scratch/.../qwen_video_labeler/outputs_binary/<video>_w10_s10.windows.jsonl \
  --out-dir /scratch/.../qwen_video_labeler/eval_binary_w10
```
 
Results go to the `--out-dir`: `metrics.txt`, `windows_joined.csv` (one row per window with the human label, model label and purity) and `confusion_matrix.png`. Read the warnings at the top of the output: they list the annotation values and tiers found, and any pooled tiers (use `--tier` to pick one). If the `.eaf` and video timelines are offset, `--eaf-offset-sec` shifts the human times.
 
## Notes and limitations
 
- **Boundary resolution is about the stride.** Overlap and smaller windows sharpen it.
- **Overlapping windows double the minutes tables.** The human and model minute totals add up whole windows, so with a 5 s stride on 10 s windows every second is counted twice. The two stay comparable to each other, but they will not match the real session length. Per-window metrics are unaffected, though overlapping windows are not independent samples.
- **GPU memory.** The 7B model needs about 16 GB in bf16 plus room for the video tokens. Scholar's V100 nodes have 16 GB, so the model spills to CPU memory and runs slowly (`device_map="auto"` prints "parameters offloaded to the cpu"). The A40 nodes have 48 GB: request one with `--gres=gpu:nvidia_a40:1`, which can mean a longer queue wait.
- **Long windows.** 20 s and 30 s windows hold two to three times as many frames as 10 s windows and ran out of memory immediately. Lower `--max-pixels` or use an A40 to retry them.
- **Context is only the clip unless `--context-sec` is set.** Labels that depend on what happened before a window need either context mode or a larger window.
- **Label descriptions drive accuracy.** Concrete visual cues (e.g. "looking at phone", "walking away from desk") work better in the prompt than abstract definitions.
- **Version sensitivity.** `qwen-vl-utils` and `transformers` APIs for video inputs have changed between releases. If `process_vision_info` or the processor call errors, check the installed versions against the model card.
- **Zoom recordings** may have a variable frame rate. Timestamps are computed from frame count and fps, so they can drift late in a long video.
- **Resume reuses existing files.** A rerun skips any window already in the output file, so move old results aside before rerunning with a different label set or model.
 
