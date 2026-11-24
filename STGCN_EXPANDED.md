# Expanded binary MediaPipe + ST-GCN experiment

Fourteen participant recordings: nine training, two validation, three evaluation.
Labels remain `off_task` (B0/D0/D1) and `on_task` (explicit None and unannotated time).
The existing assumption that human annotations exhaustively cover off-task behavior
is retained; parser checks do not establish annotation completeness.

| Split | Participants |
|---|---|
| Training | P7, P69, P6, P20, P21, P24, P25, P60, P65 |
| Validation | P34, P61 |
| Fresh test | P39, P71 |
| Previously inspected comparison test | P8 |

The nine training participants match the expanded Random Forest experiment.
P34 has informed prior development; P8 was evaluated in earlier work and must not
be described as an untouched test participant. P39/P71 are held out from training
and checkpoint selection. Once their scores are inspected, further changes informed
by them make them development/evaluation participants too.

The three additions were selected with seed 42 by shuffling the sorted eligible
participant list, assigning the first usable recording to validation and the next
two to test. Eligibility uses available matching media and supported annotations;
selection does not use model scores or off-task prevalence. Selection details and
file hashes are in `stgcn_expanded_selection.json`. EAF media names, timestamp bounds,
non-overlap, archive CRC reads, and video decoding at 10%, 50%, 90% were checked.
This is not exhaustive visual or landmark-quality QA.

## Upload before configuring

Upload the prepared local `Scholar Upload/stgcn_expanded_data` folder (about 2.08 GB)
beside the existing Scratch folders. Do not put it inside `qwen_video_labeler`:

```text
Scratch/
  qwen_video_labeler/       # existing videos, landmark caches, models, runs
  experiment02_data/       # P34/P8 videos and annotations
  binary_expanded_data/    # six added training recordings
  stgcn_expanded_data/     # P61/P39/P71 videos and annotations
```

The new folder contains only three additions. Existing uploads are reused. Videos
and human annotations are not committed to Git. The original three participants'
annotations remain in the Home repository's `annotations/` folder.

## Start on Scholar

First check that earlier extraction/training jobs have finished before changing
branches or environment; older submitters read the active configuration at runtime.
Then, in the existing Home checkout:

```bash
cd ~/qwen_video_labeler
git fetch origin
git switch media_pipe_stgcn_expanded
git pull --ff-only origin media_pipe_stgcn_expanded
source .venv-mediapipe/bin/activate
python configure_scholar.py --experiment stgcn_expanded
python submit_stgcn_expanded.py stgcn_expanded_experiment04
```

Keep the existing MediaPipe environment so reused and newly extracted caches have
the same version. Configuration verifies all fourteen video/EAF pairs. Submission
checks existing cache provenance and extraction settings, submits CPU extraction
only for missing caches, then one GPU training/evaluation job with an `afterok`
dependency on all new extractions. It requests 4 CPUs/16 GB/4 hours per extraction
and one GPU/4 CPUs/32 GB/4 hours for training/evaluation; actual runtime is not yet
benchmarked on this larger dataset.

Each submission saves a separate manifest and settings under
`Scratch/qwen_video_labeler/submissions/RUN_NAME/`. Those jobs do not follow later
changes to `scholar_paths.json`. Code and the Python environment are still shared:
do not switch branches or modify the environment while jobs are queued/running.

The Home `RUN_NAME.submission.json` receipt records job IDs and prevents duplicate
submission with the same name. If submission partially fails, inspect the receipt
and queue before retrying; some jobs may already be running. Failed extraction
prevents dependent training. Stale caches cause a pre-submission error rather than
automatic replacement. Do not resubmit a run just because Slurm shows `Dependency`
or `AssocMaxJobsLimit`.

If extraction jobs were submitted but training was rejected with
`AssocMaxWallDurationPerJobLimit`, do not rerun the submitter. The original eight-hour
GPU request was rejected on Scholar; the script now requests four hours. Submit only
the GPU script, retaining all original extraction IDs in an `afterok` dependency and
the original run name/settings path from the receipt. Record the returned training
job ID alongside the partial-submission receipt. An accepted time request is not a
guarantee the full training/evaluation run will finish within that allocation.

## Fixed experiment settings and outputs

Uses the existing compact binary ST-GCN and preprocessing: all 33 pose landmarks,
XYZ/confidence/mask, frame-centroid/RMS normalization, 10 Hz cached landmarks,
10-second windows, 5-second training/prediction stride, 30 epochs, batch size 16,
AdamW learning rate 0.001, seed 42. Training class weights use training data only.
Validation uses non-overlapping windows pooled over P34 and P61; its macro F1
selects `best.pt`. Test caches/annotations are not loaded during training.

After training, the same job evaluates the saved checkpoint on both validation
and all three test participants at the predeclared **0.50 threshold**, with no
smoothing or test-based threshold selection. It saves per-participant predictions,
duration-based precision/recall/F1/confusion matrices, and exact/5-second buffered
event scores. Separate pooled reports cover validation, all tests, fresh tests,
and historical P8. Pooling sums confusion matrices in seconds; a separate
participant-mean off-task F1 prevents confusing that with a duration-weighted score.

```text
Home/qwen_video_labeler/stgcn-expanded-JOBID.out
Scratch/qwen_video_labeler/runs/stgcn_expanded_experiment04/
  config.json
  history.json
  best.pt
  evaluation/
    comparison.json
    PARTICIPANT.metrics.json
    PARTICIPANT.segments.csv
    ...
```

Review off-task precision, recall, F1, false-alarm minutes, and per-participant
variation, not accuracy alone. The new pooled validation set differs from the old
P34-only setup; compare P34 separately when examining earlier baselines. This run
does not isolate dataset-size effects from classifier changes versus Random Forest.

If training succeeds but evaluation fails, fix the cause and preserve the partial
`evaluation/` folder under another name before rerunning just evaluation:

```bash
python -m mp_pipeline.evaluate_expanded \
  --settings /scratch/scholar/ihanda/qwen_video_labeler/submissions/stgcn_expanded_experiment04/settings.json \
  --run-name stgcn_expanded_experiment04 --device cuda
```

Run that in a GPU allocation; no retraining is needed. The evaluator refuses to
overwrite existing output and verifies that the manifest matches the checkpoint.

## Local validation

```bash
python -m unittest discover -s tests -v
python tests/smoke_expanded.py
```

The synthetic CPU integration checks checkpoint training/loading, multi-participant
prediction/evaluation, test exclusion from training, and separate fresh/P8 pooling.
It does not measure real classification quality or validate Scholar GPU scheduling.


## Recorded results — reviewed November 24, 2026

Results reviewed November 24, 2026. Run: `stgcn_expanded_experiment04`.
Branch: `media_pipe_stgcn_expanded`; implementation `62c7e4f`, wall-time fix `20b2a08`.

## Setup and completion

| Split | Participants |
|---|---|
| Training (9) | P7, P69, P6, P20, P21, P24, P25, P60, P65 |
| Validation (2) | P34, P61 |
| Fresh test at run time (2) | P39, P71 |
| Previously inspected comparison test (1) | P8 |

This is binary classification: B0/D0/D1 map to off_task; None and unannotated time
map to on_task under the existing complete-annotation assumption. MediaPipe caches
are reused. The compact ST-GCN retains frame-centroid/RMS preprocessing, 10 Hz,
10-second windows, 5-second training/prediction stride, 30 epochs, batch size 16,
AdamW learning rate 0.001, and seed 42. Class weights use training data only.
The fixed prediction threshold is 0.50; no test-based threshold selection occurred.

| Scholar job | Purpose | Final status | Elapsed |
|---|---|---|---|
| 492026 | P61 extraction | COMPLETED, exit 0:0 | 23m 31s |
| 492027 | P39 extraction | COMPLETED, exit 0:0 | 24m 48s |
| 492028 | P71 extraction | COMPLETED, exit 0:0 | 24m 47s |
| 492031 | Training and evaluation | COMPLETED, exit 0:0 | 6m 32s |

The first GPU submission was rejected because its eight-hour request exceeded
the applicable wall-time policy. Only the GPU job was resubmitted with four hours;
the original extraction jobs were reused. This was a scheduling correction, not a
second model experiment. No extraction restart is needed.

## Training history and checkpoint

All 30 epochs ran. Epoch 1 had the highest validation **fractional-window macro F1**
(0.5537), so the selection rule chooses epoch 1. Training loss fell from 0.4657 to
0.1047; final validation window macro F1 was 0.4543. This is consistent with
overfitting/generalization difficulty, but does not establish its cause. Later
epochs did not improve the checkpoint-selection metric.

The final pooled validation **duration-based macro F1** is 0.5854. This differs
from 0.5537 because timeline evaluation aggregates overlapping predictions into
seconds, whereas checkpoint selection uses non-overlapping fractional windows.
Neither macro F1 should be confused with off-task F1.

## Off-task detection results

All precision, recall and F1 values in this table are percentages of the
duration-based metrics. Some individual values are rounded from the printed log.

| Participant/group | Role | Precision | Recall | Off-task F1 |
|---|---|---:|---:|---:|
| P34 | Validation | 50.69% | 19.17% | 27.82% |
| P61 | Validation | 0.00% | 0.00% | 0.00% |
| P34 + P61 | Pooled validation | 35.28% | 14.05% | 20.09% |
| P8 | Historical test comparison | 27.44% | 8.33% | 12.78% |
| P39 | Fresh test | 0.00% | 0.00% | 0.00% |
| P71 | Fresh test | 13.33% | 1.52% | 2.73% |
| P39 + P71 | Pooled fresh tests | 0.37% | 0.50% | 0.42% |
| P8 + P39 + P71 | All tests pooled | 8.08% | 5.49% | 6.54% |

| Group | Accuracy | Always-on-task accuracy | False alarms | Missed off-task time |
|---|---:|---:|---:|---:|
| P39 + P71 | 88.60% | 95.11% | 17.93 min | 13.34 min |
| P8 | 80.60% | 82.94% | 5.20 min | 21.64 min |
| All tests | 85.92% | 91.03% | 23.13 min | 34.98 min |

The fresh-test confusion matrix below is in **seconds**, with actual classes as
rows and predicted classes as columns, ordered `[off_task, on_task]`:

| | Predicted off-task | Predicted on-task |
|---|---:|---:|
| Actually off-task | 4.00 | 800.42 |
| Actually on-task | 1,076.00 | 14,577.62 |

Only 4 of 804.42 annotated off-task seconds were recovered on P39/P71. P71 had
26 reference off-task events and four predicted events, with zero complete matches
under both exact and ±5-second boundary rules. The supplied excerpt does not retain
complete event reports for every other participant; do not infer their event
counts from duration scores. Pooled F1 sums confusion matrices; it is not the
average of participant F1 scores (fresh-test participant-mean F1 is 1.36%).

## Interpretation and next step

The expanded run did not yield reliable recognition on unfamiliar participants.
P34 showed some detection, but P61 already exposed failure within validation.
This does not prove that MediaPipe extraction is incorrect or that the annotations
are wrong. The user previously confirmed annotation correctness. Inspect pose
tracking, visibility and preprocessing on selected P34/P61 clips before another
training run. More epochs alone are not supported by the observed history.

P34 off-task F1 improved from 8.37% in the original binary ST-GCN to 27.82%; P8
rose from 10.41% to 12.78%. These are descriptive comparisons, not a controlled
estimate of the effect of adding six participants: validation composition and
checkpoint selection also changed, and both participants were already inspected.
P39/P71 have now been inspected too; future changes informed by these results
must not call them untouched tests. Four-class and binary F1 are different tasks.

## Evidence and result locations

Source: user-pasted Scholar accounting output, partial comparison JSON, and all
30 epoch log lines. Completion status is confirmed by supplied `sacct` output;
remote files/checkpoint were not independently downloaded. The pasted JSON begins
mid-event, so it is retained as an excerpt rather than represented as a complete
valid `comparison.json`. The selected epoch is inferred from the logged maximum
and the implemented checkpoint-selection rule.

- Scholar log: `~/qwen_video_labeler/stgcn-expanded-492031.out`
- Run directory: `/scratch/scholar/ihanda/qwen_video_labeler/runs/stgcn_expanded_experiment04/`
- Full result: `evaluation/comparison.json` inside that directory.
- Other artifacts: `best.pt`, `config.json`, `history.json`, and per-participant predictions/metrics.
- Locally preserved: `reports/evidence/stgcn_expanded_experiment04_pasted_excerpt.txt` and
  `reports/evidence/stgcn_expanded_experiment04_summary.json` in the code repository.


## Balanced same-data follow-up

[BALANCED_STGCN.md](BALANCED_STGCN.md) describes balanced training-window sampling on the existing nine participants. The run completed as job 494636; BALANCED_STGCN.md records its gains in recall, increased false alarms, and lower validation F1.
