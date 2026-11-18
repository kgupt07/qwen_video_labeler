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
