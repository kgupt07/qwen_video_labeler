# qwen_video_labeler

Automatically code long study-session recordings as **on task** or **off task** with a vision-language model, and measure how well that agrees with human annotators.

Each recording is a ~2 hr Zoom video of a participant working on a study task. Human coders marked the breaks and distractions in ELAN (`.eaf` files). This project slides a short window over each video, asks Qwen2.5-VL-7B-Instruct to classify every window, and compares each window's label with the human annotation for the same stretch of time. The score is per-window accuracy (with precision, recall and F1). The window results can also be merged into labeled segments on the full-video timeline, but those segments are not what gets scored.

```
video.mp4 ──► label_video.py ──► *.windows.jsonl ──► aggregate.py (optional) ──► *.segments.csv
 (GPU: one label per window)      (per-window probabilities)                    (not scored)
                                          │
human .eaf ──► evaluate_binary.py ◄───────┘      per-window accuracy, precision / recall / F1, confusion matrix
```

> **Status**
> - `label_video.py` has run on Scholar with 10 s windows. 20 s and 30 s windows ran out of GPU memory immediately (see [approach.md](approach.md)).
> - The text-context mode (`--context-sec`) has had its window, history and resume logic tested with the model calls stubbed out.

## Layout

```
qwen_video_labeler/
├── label_video.py       # GPU: sliding-window scoring (+ optional text context) -> *.windows.jsonl
├── aggregate.py         # CPU: windows -> segments (csv/json); optional, not used for scoring
├── evaluate.py          # CPU: model vs human .eaf, 4 labels (B0/D0/D1/NONE)
├── evaluate_binary.py   # CPU: model vs human .eaf, on task vs off task
├── run.sbatch           # Slurm wrapper: label_video.py then aggregate.py
├── run_test.sbatch      # short smoke test (a few windows, prints the GPU)
├── submit_binary.sh     # submits 10/20/30 s binary runs for all videos + an eval job per window size
├── labels.json          # 4-label set
├── labels_binary.json   # on/off task set
├── task_spans.csv       # study-task start/end per video; only this span is labeled and scored
├── spans.py             # reads task_spans.csv (used by label_video.py, evaluate*.py and the shell scripts)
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
    ├── validation/      # P34, P48, P61
    │   └── P34/         # one folder per participant: video (.mp4), audio (.m4a, unused), annotations (.eaf)
    └── testing/         # P06, P07, P69
        └── P07/
```

## Setup

Everything runs on the Purdue Scholar cluster.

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

In `run.sbatch` and `run_test.sbatch`, check the account, the partition, the env activation line and `HF_HOME` (it must match the path used for the download).

Scholar specifics:

- The account is `scholar`, and jobs must name a partition explicitly: `--partition=gpu` for labeling, `--partition=cpu` for evaluation.
- The `normal` QoS allows 4 hours per job; use `--qos=long` for more. `debug` may not be available to every account.

## Model, data and scoring

### Model

[`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), loaded in bf16 (about 16 GB of weights) with PyTorch's `sdpa` attention. Each window is passed as a video made of frames sampled at 2 fps (a 10 s window is 20 frames), with each frame capped at 360 × 420 pixels (`--max-pixels`) to bound the number of visual tokens. The model sees video only: the audio track is not used.

### Videos

Participants are split into `videos/validation/` and `videos/testing/`. Each participant folder holds the Zoom recording (`.mp4`), its audio (`.m4a`) and the human annotations (`.eaf`, named `P<n>.eaf`).

| Split | Participant | Video | Duration | Study task (labeled span) | Windows at 10 s / 5 s stride |
|---|---|---|---|---|---|
| (smoke test) | (single test video) | `video1205715970` | 8,955 s (about 149 min) | whole video | 896 / about 1,790 |
| validation | P34 | `p34-video1752911593` | 8,204 s (2:16:43) | 00:03:30 – 02:05:00 (210 – 7,500 s) | 729 / 1,458 |
| validation | P48 | `p48-video1089202374` | 9,654 s (2:40:54) | 00:08:00 – 02:16:00 (480 – 8,160 s) | 768 / 1,536 |
| validation | P61 | `p61-video1756499158` | 7,710 s (2:08:29) | 00:04:30 – 02:00:00 (270 – 7,200 s) | 693 / 1,386 |
| testing | P07 | `p07-video1914949190` | 8,257 s (2:17:36) | whole video | 826 / 1,652 |
| testing | P69 | `p69-video1950526979` | 7,290 s (2:01:30) | whole video | 729 / 1,458 |
| testing | P06 | `video1500101215` | 8,651 s (2:24:11) | whole video | 866 / 1,731 |

### Study-task spans

Each recording has lead-in and wrap-up time around the actual study task. `task_spans.csv` gives the task's start and end per video (`hh:mm:ss`, `mm:ss` or seconds, on the video timeline):

```
participant,video,start,end
P34,p34-video1752911593,00:03:30,02:05:00
```

- **Default:** `label_video.py` labels only the span, and `evaluate.py` / `evaluate_binary.py` score only windows inside it, looking participants up by their `--pair` name. `metrics.txt` states which span was scored and how many windows were dropped.
- **Whole video:** pass `--whole-video` to `label_video.py` and to the evaluate scripts, or set `WHOLE=1` for `run.sbatch` / `submit_binary.sh`.
- **No row** for a video or participant: it is processed whole, with a warning in the log and in `metrics.txt`. P06, P07 and P69 have no row yet; add one to restrict them.
- Span-restricted runs write `..._w10_s10_task.windows.jsonl` (the `_task` tag). Whole-video runs keep the plain name, so the two never mix in one file. Window times always stay on the full video timeline, so they line up with the `.eaf` files.

Windows per video is roughly duration ÷ stride, and run time scales with it. Get actual run times from `sacct -X --format=JobID,JobName%20,State,Elapsed -S <date>`.

### How a window gets its label

1. **Window the video.** Window length `W` and stride `S` (defaults: 10 s, `S = W`). The last window is clipped to the video end.
2. **Sample frames** in each window at `--sample-fps` and pass them to the model as a video input.
3. **Score the clip.** Each label has a single-letter id (A, B, ...). The prompt lists the labels with their descriptions and asks for one letter. The next-token logits over those letters are softmaxed into a probability per label, and `pred` is the most likely one. There is no free-text answer to parse, and the probabilities show how close a call was.
4. **Write one JSONL line per window.** The file is appended as it goes, so a job that dies or times out resumes from where it stopped.
5. **Aggregate** (`aggregate.py`, CPU only). Window probabilities are projected onto a 1 s timeline, averaged where windows overlap, optionally smoothed, argmaxed, and merged into segments. Segments shorter than `--min-segment-sec` are absorbed into a neighbor. This step is optional and is not used for scoring: evaluation compares individual windows (see below).

Inference and aggregation are separate so smoothing and minimum segment length can be tuned without re-running the model. Changing `W`, `S`, `sample-fps` or the context setting requires a new inference run.

### Optional text context

With `--context-sec 120` (or `CTX=120` through `run.sbatch`), each window goes through two passes:

1. **Describe.** The model writes one or two plain sentences about the clip: what the person is doing and what they are looking at. It sees only that clip, so a wrong description cannot carry forward through earlier labels or earlier descriptions.
2. **Score.** The label is picked from the clip plus a text block with the descriptions of the preceding `context-sec` seconds (12 windows at 10 s), oldest first, marked like `[20s to 10s ago]`. The model is told to judge only the current clip and use the background for context.

The first windows get less than a full history, and window 0 gets none. With an overlapping stride, the history uses the non-overlapping windows that end at the current start. The history is rebuilt from the output file when a job resumes. Each output line stores `desc` and the exact `context` that was used. Cost is about 2 to 2.5 times the no-context run.

### Scoring against the human annotations

The human `.eaf` files give the ground truth. Scoring is per window: the merged segments from `aggregate.py` are not scored. Each model window is compared with a human label derived for the same time span:

- **On/off task (`evaluate_binary.py`).** Any annotation, whatever its code, is off task. Anything unannotated is on task. A window is off task if annotations cover at least half of it (a tie counts as off task). Model ids map `A` to on task and `B` to off task.
- **Four labels (`evaluate.py`).** The human label is the one covering the most seconds of the window; unannotated time is `NONE`. Model ids `A, B, C, D` map to `B0, D0, D1, NONE`.

Both report the same set of numbers:

| Metric | What it means |
|---|---|
| Confusion matrix | Rows are the human label, columns are the model's. Shows which classes get mixed up. |
| Precision (per label) | When the model says this label, how often it is right: TP ÷ (TP + FP). |
| Recall (per label) | Of the windows that really have this label, how many the model finds: TP ÷ (TP + FN). |
| F1 | The harmonic mean of precision and recall; high only when both are. |
| Macro-F1 | The plain average of the per-label F1 scores, so a rare label counts as much as a common one. |
| Accuracy | Share of windows where the model matches the human, printed next to an always-predict-the-most-common-label baseline. |
| Cohen's kappa | Agreement corrected for chance. |
| Minutes per label | Human vs model total time per label, since the downstream analysis uses time spent. |

Accuracy alone is misleading here because on-task time dominates: a model that always answers "on task" can score well on accuracy and still never catch a distraction. Off-task recall, macro-F1 and the baseline are the numbers to read first.

Each report is shown for all participants pooled, per participant, and for "pure" windows where one class covers at least 80% of the window. The pure subset separates real model errors from boundary ambiguity, since a window that is half on task and half off task has no clean right answer. `evaluate_binary.py` also reports how often the model catches each human code (B0, D0, D1), and a precision/recall table over thresholds on the model's P(off task).

## Approach

How the pipeline got to its current form (labels, scoring, window sizes, scaling from one video to three) is written up in [approach.md](approach.md).

## Usage

Run everything from the repo directory (paths in the scripts are relative). `run.sbatch` takes the video, a window length and an optional stride, and reads three optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `LABELS` | `labels.json` | Label file |
| `OUT` | `outputs` | Output folder |
| `CTX` | `0` | Seconds of text history; `0` turns it off |
| `WHOLE` | empty | `1` labels the whole video instead of the span in `task_spans.csv` |

```bash
# binary, 10 s windows, no overlap
LABELS=labels_binary.json OUT=outputs_binary sbatch --partition=gpu --gres=gpu:1 run.sbatch /scratch/.../videos/testing/P07/p07-video1914949190.mp4 10

# 10 s windows, 5 s stride (overlap)
LABELS=labels_binary.json OUT=outputs_binary sbatch --partition=gpu --gres=gpu:1 run.sbatch /scratch/.../videos/testing/P07/p07-video1914949190.mp4 10 5

# with 2 minutes of text context
LABELS=labels_binary.json OUT=outputs_binary CTX=120 sbatch --partition=gpu --gres=gpu:1 run.sbatch /scratch/.../videos/testing/P07/p07-video1914949190.mp4 10 10
```

Smoke test before a long run (15 windows, enough to fill the 12-window context):

```bash
LABELS=labels_binary.json CTX=120 sbatch --qos=normal run_test.sbatch /scratch/.../videos/testing/P07/p07-video1914949190.mp4 15
```

Check the log for `cuda available: True`, the GPU model and memory, and, with context on, that each `desc` reads as a literal description.

`submit_binary.sh` submits the binary runs for the three participants of one split at 10, 20 and 30 s windows. `SPLIT` picks the split: `testing` (default) or `validation`, e.g. `SPLIT=validation bash submit_binary.sh`. It also queues one evaluation job per window size, chained with `--dependency=afterok` so it starts only after that window size's labeling jobs finish, and cancelled if one of them fails. Only each video's study-task span is labeled and scored. `WHOLE=1` does whole videos instead. Evaluation results go to `eval_binary_<split>_w<W>/` (`..._whole` with `WHOLE=1`). `DRY=1 bash submit_binary.sh` prints the commands without submitting.

Direct invocation, without Slurm:

```bash
python label_video.py --video video.mp4 --labels labels_binary.json --window-sec 10 --stride-sec 5 --context-sec 120 --out-dir outputs_binary
python aggregate.py --windows outputs_binary/video_w10_s5_ctx120.windows.jsonl --labels labels_binary.json --smooth-sec 3 --min-segment-sec 5
```

### Evaluating

```bash
python evaluate_binary.py \
  --pair P07 /scratch/.../videos/testing/P07/P7.eaf /scratch/.../qwen_video_labeler/outputs_binary/<video>_w10_s10.windows.jsonl \
  --pair P69 /scratch/.../videos/testing/P69/P69.eaf /scratch/.../qwen_video_labeler/outputs_binary/<video>_w10_s10.windows.jsonl \
  --out-dir /scratch/.../qwen_video_labeler/eval_binary_testing_w10
```

Results go to the `--out-dir`: `metrics.txt`, `windows_joined.csv` (one row per window with the human label, model label and purity) and `confusion_matrix.png`. Read the warnings at the top of the output: they list the annotation values and tiers found, and any pooled tiers (use `--tier` to pick one). If the `.eaf` and video timelines are offset, `--eaf-offset-sec` shifts the human times. Only windows inside the participant's span in `task_spans.csv` are scored (`--spans` picks another file, `--whole-video` scores every window).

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
| `--spans` | `task_spans.csv` | Study-task span per video. Only the span is labeled. |
| `--whole-video` | off | Ignore the span file and label the whole video. |
| `--smooth-sec` (aggregate) | 0 | Moving average over probabilities. |
| `--min-segment-sec` (aggregate) | 0 | Short segments are absorbed into a neighbor. |
| `--bin-sec` (aggregate) | 1 | Timeline resolution. |

## Outputs

Files are named `<video>_w{W}_s{S}[_ctx{C}].*`, so runs with different settings don't overwrite each other and the resume logic never mixes them.

- `*.windows.jsonl`: one line per window: `start`, `end`, `probs` (per label id), `pred`. With context on, also `desc` and `context`. This is the expensive file; back it up.
- `*.segments.csv` / `*.segments.json`: merged segments with `start_sec`, `end_sec`, `start`/`end` (`HH:MM:SS`), `label_id`, `label`, `mean_prob`.

## Notes

- **Overlapping windows double the minutes tables.** The human and model minute totals add up whole windows, so with a 5 s stride on 10 s windows every second is counted twice. The two stay comparable to each other, but they will not match the real session length. Per-window metrics are unaffected.
- **GPU memory.** The 7B model needs about 16 GB in bf16 plus room for the video tokens. Scholar's V100 nodes have 16 GB, so the model spills to CPU memory and runs slowly (`device_map="auto"` prints "parameters offloaded to the cpu"). The A40 nodes have 48 GB, at the price of a longer queue wait.
- **Context is only the clip unless `--context-sec` is set.** Labels that depend on what happened before a window need either context mode or a larger window.
- **Label descriptions drive accuracy.** Concrete visual cues (for example "looking at phone", "walking away from desk") work better in the prompt than abstract definitions.
- **Audio is ignored.** Distractions that are only audible, such as a phone ringing off camera, are invisible to the model.
- **Version sensitivity.** `qwen-vl-utils` and `transformers` APIs for video inputs have changed between releases. If `process_vision_info` or the processor call errors, check the installed versions against the model card.
- **Resume reuses existing files.** A rerun skips any window already in the output file, so move old results aside before rerunning with a different label set or model.
