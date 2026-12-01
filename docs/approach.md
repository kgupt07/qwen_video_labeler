# Approach

How the pipeline got to its current form, in the order things happened. For the full numbers, see [Results so far](../README.md#results-so-far) in the README.

## 1. Basic idea (Nov 1–2)

We have about 2 hours of Zoom video per participant, and human coders marked the breaks and distractions in ELAN. The goal is to get the same coding automatically.

- **Model.** Qwen2.5-VL-7B-Instruct. It runs locally on Scholar and handles short video clips.
- **Sliding windows.** A 2-hour video doesn't fit in the model at once, so we cut it into short clips (10 s to start with) and label each clip on its own.
- **No free-text answers.** The model doesn't write out an answer. Instead, we read its probability for each label letter (A, B, ...). This gives a clean label every time, and a confidence for each label, which later made threshold tuning possible.
- **Smoke test.** We first ran on a single test video (`video1205715970`) to check that it worked end to end.

## 2. Four labels (early Nov)

We started with the coders' own scheme (`labels.json`):

| Label | Meaning |
|---|---|
| B0 | Break |
| D0 | Digital distraction |
| D1 | Non-digital distraction |
| NONE | Studying |

The first scoring run (`evaluate.py`, 10 s windows, P07, P69 and P06) came out weak:

- **Kappa about 0.14–0.17, macro-F1 about 0.44.**
- **D1 was never caught.** There are only 12 D1 windows in total.
- **Phone use (D0) was mostly missed.** Only about 20% of D0 windows were caught, and most were called "studying".
- **Breaks (B0) were wildly over-called.** The model said 44 minutes of breaks against 5 minutes from the coders.

The categories are hard to tell apart from video alone, and some have almost no examples. Telling them apart was a harder problem than the one we actually needed solved first.

## 3. Switching to on task vs off task (Nov 16–17)

We collapsed everything into two labels (`labels_binary.json`, scored by `evaluate_binary.py`):

- Any annotation, whatever its code, counts as **off task**.
- Everything else counts as **on task**.

The label descriptions were rewritten as concrete visual cues: "using a phone", "looking away from the task", "talking to someone". These work better in the prompt than abstract definitions.

Results on the testing set (10 s windows, whole videos): accuracy 74%, kappa about 0.1. A 5 s stride (overlap) made no difference.

## 4. Text context (Nov 17)

On its own, a clip can't show what came before it. We added an optional two-step mode (`--context-sec`):

1. The model describes each clip in a sentence or two.
2. It labels the current clip, given the descriptions of the previous few windows as background.

The descriptions come only from each clip itself, so a mistake in one window can't snowball into the next. At first it was tested only with the model calls faked. The first real run started on Nov 23.

## 5. GPU memory and window sizes

- **The 16 GB V100s were too small.** The 7B model needs about 16 GB just for its weights. On the V100s it spilled over into CPU memory and ran slowly, and 20 s and 30 s windows crashed immediately with out-of-memory errors.
- **The fix was bigger GPUs.** 10 s and 20 s windows now run on an A40 (48 GB) or an A30 (24 GB), whichever frees up first. 30 s windows run on an A40 only. `submit_binary.sh` picks the GPU automatically.
- **Requesting less RAM.** Labeling only ever used about 7 GB of host RAM, so the jobs now request 24 GB instead of 48 GB. That gets them through the queue faster.

## 6. Scaling up: validation split and task spans (Nov 22)

- **Two groups of participants.**
  - Validation (P34, P48, P61) is for trying settings.
  - Testing (P06, P07, P69) is for the final check, so we don't tune on the videos we report.
- **Only the study task is labeled and scored.** Each recording has setup and wrap-up time that the coders didn't annotate. That time used to be counted as "on task", which inflated or blurred the scores. `task_spans.csv` now gives the start and end of the actual task for each video. Labeling and scoring both stay inside that span, and the output files get a `_task` tag.
- **One command per experiment.** `submit_binary.sh` runs all three videos of a split at each window size, then a scoring job that starts only if all three succeed.

## 7. Fair comparison: per-second scoring (Nov 22)

Scoring per window can't compare runs with different window sizes or overlap: a 30 s window and a 10 s window aren't the same unit, and overlapping windows count the same seconds more than once. `evaluate_binary.py --per-second` scores a 1 s timeline instead, where each second takes the average of the windows covering it. Every run is then scored on the same 21,900 seconds.

## 8. Window size and overlap sweep (Nov 22)

| Test | Result |
|---|---|
| Window size: 10, 20 and 30 s, no overlap | Kappa 0.22, 0.23 and 0.20 |
| Overlap: 20 s windows at strides of 20, 15, 10 and 5 s | Kappa 0.22–0.23 at every stride |

Neither changed much. We kept **20 s windows with no overlap**, since it's the cheapest setting that's as good as any.

What the sweep showed:

- **The model over-calls off task by about 3 times** (about 64 minutes against 22 from the coders).
- **Results vary much more between participants than between settings.** For P48, the model is barely better than chance in every run.
- **A stricter cutoff helps more than any setting.** Calling off task only when the model is about 70% sure, instead of 50%, raises off-task F1 from about 0.27 to about 0.35.

## 9. Now and next

- **Running:** 20 s windows, no overlap, 2 minutes of text context, on the validation set.
- **Next:**
  - Pick an off-task cutoff on the validation set.
  - Look at what P48's false alarms actually show.
  - When the settings are fixed, run them once on the testing set.
