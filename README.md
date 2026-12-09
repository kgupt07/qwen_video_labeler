[Video descriptions to text LLM on Scholar](VIDEO_DESCRIPTION_LLM.md) is the video-only follow-up experiment.

> **Binary branch:** Follow [BINARY.md](BINARY.md) for the active two-label pipeline and Scholar commands. The instructions below document the earlier four-class experiments.

# MediaPipe branch

For three-participant training with P34 validation and P8 testing, see [EXPERIMENT02.md](EXPERIMENT02.md).

For the new pose + ST-GCN pipeline, start with [MEDIAPIPE.md](MEDIAPIPE.md). Qwen scripts below remain available for comparison.

# qwen_video_labeler

For the **MediaPipe features -> text LLM** experiment on Scholar,
see [POSE_LLM.md](POSE_LLM.md). Branch: `medipPipeLLM`; matched P8/P39/P71 evaluation pending.
 
Label long videos (~2 hr) with Qwen2.5-VL-7B-Instruct by sliding a fixed-length window over the video and scoring each clip against a small label set. Output is a list of `(start, end, label)` segments in full-video time.
 
Labels come from our codebook: Break (B0), Digital Distraction (D0), Non-Digital Distraction (D1). They are defined in `labels.json`.
 
> **Status:** `aggregate.py` was tested on synthetic data. `label_video.py` has not been validated end to end yet. Check a short clip before a full run.
 
## How it works
 
1. **Window the video.** Window length `W` and stride `S` (defaults: 10 s, `S = W`). The last window is clipped to the video end.
2. **Sample frames** in each window at `--sample-fps` (default 2) and pass them to the model as a video input.
3. **Score the clip.** Each label has a single-letter id (A/B/C). The prompt asks for one letter, and the next-token logits over those letters are softmaxed into a probability per label. There is no free-text generation to parse.
4. **Write one JSONL line per window.** The file is appended as it goes, so a job that dies or times out resumes from where it stopped.
5. **Aggregate** (`aggregate.py`, CPU only). Window probabilities are projected onto a 1 s timeline, averaged where windows overlap, optionally smoothed, argmaxed, and merged into segments. Segments shorter than `--min-segment-sec` are absorbed into a neighbor.
Inference and aggregation are separate so smoothing and minimum segment length can be tuned without re-running the model. Changing `W`, `S` or `sample-fps` does require a new inference run.
 
## Layout
 
```
qwen_video_labeler/
├── label_video.py      # GPU: sliding-window scoring -> *.windows.jsonl
├── aggregate.py        # CPU: windows -> segments (csv/json)
├── run.sbatch          # Slurm wrapper for both steps
├── labels.json         # label ids, names, descriptions (go into the prompt)
├── logs/               # Slurm output (create manually, gitignored)
└── outputs/            # results (gitignored)
```
 
Large things live outside the repo (paths are examples):
 
```
/scratch/.../<user>/
├── envs/qwenvl/        # virtualenv
├── hf_cache/           # HF_HOME, model weights (~16 GB)
└── videos/             # input videos
```
 
## Setup
 
```bash
# python env (load your cluster's python module first)
python -m venv /scratch/.../<user>/envs/qwenvl
source /scratch/.../<user>/envs/qwenvl/bin/activate
pip install torch transformers accelerate qwen-vl-utils opencv-python-headless pillow numpy
 
# model weights: do this on the login node (compute nodes often have no internet)
mkdir -p /scratch/.../<user>/hf_cache
export HF_HOME=/scratch/.../<user>/hf_cache
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct
 
# project folders
mkdir -p logs outputs
```
 
Then edit `run.sbatch`: account, partition, the env activation line, and `HF_HOME` (must match the path used for the download).
 
Check the GPU build on a GPU node, not the login node:
 
```bash
python -c "import torch; print(torch.cuda.is_available())"
```
 
## Usage
 
Submit from the repo directory (paths in the scripts are relative):
 
```bash
sbatch run.sbatch /scratch/.../<user>/videos/session01.mp4 10        # window=10s, stride=10s
sbatch run.sbatch /scratch/.../<user>/videos/session01.mp4 10 5      # window=10s, stride=5s (overlap)
```
 
Or run the steps directly:
 
```bash
python label_video.py --video session01.mp4 --window-sec 10 --stride-sec 5 --out-dir outputs
python aggregate.py --windows outputs/session01_w10_s5.windows.jsonl --smooth-sec 3 --min-segment-sec 5
```
 
### Parameters
 
| Flag | Default | Notes |
|---|---|---|
| `--window-sec` | 10 | Clip length per forward pass. The main thing to tune. |
| `--stride-sec` | = window | Smaller than window gives overlap and sharper boundaries, at proportionally more compute. |
| `--sample-fps` | 2 | Frames per second fed to the model. |
| `--max-pixels` | 360*420 | Per-frame pixel cap; the main lever on memory and speed. |
| `--min-window-sec` | 1 | Trailing windows shorter than this are dropped. |
| `--smooth-sec` (aggregate) | 0 | Moving average over probabilities. |
| `--min-segment-sec` (aggregate) | 0 | Short segments are absorbed into a neighbor. |
| `--bin-sec` (aggregate) | 1 | Timeline resolution. |
 
## Outputs
 
Files are named `<video>_w{W}_s{S}.*`, so runs with different settings don't overwrite each other.
 
- `*.windows.jsonl`: one line per window: `start`, `end`, `probs` (per label id), `pred`. This is the expensive file; back it up.
- `*.segments.csv` / `*.segments.json`: merged segments with `start_sec`, `end_sec`, `start`/`end` (`HH:MM:SS`), `label_id`, `label`, `mean_prob`.
## Notes and limitations
 
- **No "studying / none" label.** All three labels are breaks or distractions, so windows with neither are forced into one of them. Adding a fourth label (e.g. id `D`) to `labels.json` fixes this; the code handles any number of single-token ids.
- **Boundary resolution is about the stride.** Overlap and smaller windows sharpen it.
- **Context is only the clip.** Labels that depend on what happened before or after a window may need a larger window.
- **Label descriptions drive accuracy.** Concrete visual cues (e.g. "looking at phone", "walking away from desk") work better in the prompt than abstract definitions.
- **Version sensitivity.** `qwen-vl-utils` and `transformers` APIs for video inputs have changed between releases. If `process_vision_info` or the processor call errors, check the installed versions against the model card.
- Weights are loaded in bf16 (~16 GB). On a GPU with less than 24 GB, consider 4-bit loading.


## Expanded binary MediaPipe + ST-GCN

See [STGCN_EXPANDED.md](STGCN_EXPANDED.md) for the 9-train / 2-validation / 3-test experiment, new data upload, Scholar submission, and evaluation outputs.


## Recorded experiment results

See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for the consolidated run history, recovered results, and outstanding records.


## Balanced same-data follow-up

[BALANCED_STGCN.md](BALANCED_STGCN.md) describes balanced training-window sampling on the existing nine participants. The run completed as job 494636; BALANCED_STGCN.md records its gains in recall, increased false alarms, and lower validation F1.
