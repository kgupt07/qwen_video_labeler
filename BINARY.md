# Binary MediaPipe experiment

Branch: `media_pipe_binary`. Train a fresh two-output ST-GCN with labels `off_task` and `on_task`.
B0 (break), D0 (digital distraction), and D1 (non-digital distraction) all map to `off_task`.
Explicit None and unannotated intervals map to `on_task`, retaining Experiment 2's assumption that annotations are complete. Adjacent off-task annotations merge for event scoring.

The unchanged `dataset.experiment02.json` defines exactly the same videos and splits:
training P7/P69/P6, validation P34, test P8. Validation selects the checkpoint; test data is not loaded during training.
Existing landmark caches are label-independent and reused. Four-class checkpoints cannot be loaded by this branch. Training starts with fresh weights and retains Experiment 2's architecture and hyperparameters apart from the binary output layer.

## Pull and configure on Scholar

```bash
cd ~/qwen_video_labeler
git fetch origin
git switch --track origin/media_pipe_binary
source .venv-mediapipe/bin/activate
python configure_scholar.py --experiment binary
```

If the branch already exists locally, use `git switch media_pipe_binary` followed by `git pull --ff-only origin media_pipe_binary`.
Configuration reuses the existing Scratch path and Experiment 2 uploads, checks all five video/EAF pairs, and writes `dataset.scholar.binary.json`. Do not change active configuration while jobs are queued.
No new data uploads or dependency installations are required if Experiment 2 is ready. If P34/P8 caches have not yet been extracted, follow the extraction steps in EXPERIMENT02.md first.

## Train from scratch

```bash
sbatch run_mediapipe.sbatch binary_experiment02
```

Follow `mp-train-JOB_ID.out`. Results go to Scratch `qwen_video_labeler/runs/binary_experiment02`. Use a fresh run name for each attempt. Original experiment results remain in their original run directories.

## Final held-out test

After choosing settings, run in an allocated CPU session:

```bash
SCRATCH_PROJECT=$(python -c "import json; print(json.load(open('scholar_paths.json'))['scratch'])")
TEST_EAF=$(python -c "import json; p=json.load(open('scholar_paths.json')); r=json.load(open(p['manifest'])); print(next(x['eaf'] for x in r if x['id']=='P8'))")
python -m mp_pipeline.predict --cache "$SCRATCH_PROJECT/landmarks/P8.npz" --checkpoint "$SCRATCH_PROJECT/runs/binary_experiment02/best.pt" --out-prefix "$SCRATCH_PROJECT/outputs_mp/P8_binary_experiment02" --device cpu
python -m mp_pipeline.evaluate --segments "$SCRATCH_PROJECT/outputs_mp/P8_binary_experiment02.segments.json" --eaf "$TEST_EAF" --annotations-complete --out "$SCRATCH_PROJECT/outputs_mp/P8_binary_experiment02.metrics.json"
```

Predictions use literal binary label names for both label IDs and labels. Metrics include a 2x2 confusion matrix ordered `[off_task, on_task]`, per-class precision/recall/F1, macro F1, accuracy, and an always-on-task baseline. Optional event timing scores measure off-task episodes only. Binary and four-class metrics describe different tasks and are not directly comparable.

## Tune the decision threshold on P34 (no retraining or extraction)

The default threshold is 0.5. The following uses only validation participant P34 and
selects the threshold maximizing duration-based macro F1 on a fixed 0.00–1.00 grid
(step 0.01). Ties prefer the value closest to 0.5, then the higher threshold.
The report includes baseline and selected per-class precision, recall, F1, and the
full sweep. Improvement on validation is not a guarantee of improvement on unseen participants.
P8 has already been inspected, so any later P8 evaluation is a follow-up result,
not a new untouched test. Do not use its results to select the threshold.

```bash
cd ~/qwen_video_labeler
git pull --ff-only origin media_pipe_binary
source .venv-mediapipe/bin/activate
SCRATCH_PROJECT=$(python -c "import json; print(json.load(open('scholar_paths.json'))['scratch'])")
python -m mp_pipeline.predict --cache "$SCRATCH_PROJECT/landmarks/P34.npz" --checkpoint "$SCRATCH_PROJECT/runs/binary_experiment02/best.pt" --out-prefix "$SCRATCH_PROJECT/outputs_mp/P34_binary_threshold" --device cpu
python -m mp_pipeline.tune_threshold --prediction-prefix "$SCRATCH_PROJECT/outputs_mp/P34_binary_threshold" --checkpoint "$SCRATCH_PROJECT/runs/binary_experiment02/best.pt" --out "$SCRATCH_PROJECT/runs/binary_experiment02/threshold.json"
```

Run in the allocated CPU session. Existing outputs are protected; use a fresh prefix
and tuning filename if repeating. The tuner checks that predictions belong to this
checkpoint and to its validation split, and that annotations match training provenance.

To apply the fixed selected threshold in a subsequent prediction, read it from the
report and pass it to `mp_pipeline.predict` with a fresh output prefix:

```bash
THRESHOLD=$(python -c "import json; print(json.load(open('$SCRATCH_PROJECT/runs/binary_experiment02/threshold.json'))['threshold'])")
# Add --off-task-threshold "$THRESHOLD" to your prediction command.
```

The threshold is applied after overlap-weighted per-second probability aggregation;
window records also reflect the requested threshold. The checkpoint is unchanged.

## Random Forest comparison: 5-second versus 10-second windows

This CPU-only experiment reuses all existing caches, trains on P7/P69/P6, and
selects settings on P34. It never opens test caches or test annotations. Run:

```bash
cd ~/qwen_video_labeler
git pull --ff-only origin media_pipe_binary
source .venv-mediapipe/bin/activate
python -m pip install -r requirements-rf.txt
python configure_scholar.py --experiment binary
sbatch run_random_forest.sbatch rf_shoulders_experiment02
```

Watch `rf-train-JOB_ID.out`. No MediaPipe extraction or GPU is needed.
Alternatively, inside an allocated four-core CPU session:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u -m mp_pipeline.random_forest --run-name rf_shoulders_experiment02 --jobs 4
```

Use only one launch method. Use a new run name if the output directory exists.
Results are under Scratch `qwen_video_labeler/runs/rf_shoulders_experiment02`:

- `comparison.json`: baseline (0.5) and selected threshold precision/recall/F1,
  macro F1, confusion matrices, selected window and model.
- `landmark_quality.json`: fraction of sampled frames with any valid landmark,
  all seven upper-body landmarks, per-joint coverage and valid confidence.
  These measure detection availability, not positional accuracy or identity.
- `rf_5s.validation.json` and `rf_10s.validation.json`: full threshold sweeps
  and two-second buffered event scores at the selected threshold.
- `rf_5s.joblib` and `rf_10s.joblib`: models plus feature/configuration provenance.
- Matching `.windows.jsonl` and `.segments.json`: P34 probabilities/predictions.

Both forests use 300 trees, maximum depth 12, minimum leaf size 5, balanced class
weights computed from training labels, and seed 42. Each window advances by half
its length. Features summarize masked normalized joint coordinates, confidence,
coverage, speed, relative head/shoulder/wrist vectors and elbow/shoulder angle cosines.
Missing frames are excluded from posture statistics and motion differences;
coverage remains an explicit feature. Partial windows include padding in coverage.

Training targets use the majority annotated duration in each window (ties off_task).
This differs from ST-GCN's fractional training targets; evaluation still credits
fractional annotated durations exactly. This is a practical pipeline comparison,
not an isolated architecture ablation. Thresholds use the fixed 0.00–1.00 grid
(step 0.01). Selection maximizes **off_task F1**, with macro F1 as the first tie
breaker. Threshold ties then prefer closest to 0.5 and finally higher thresholds;
window ties prefer the shorter window. Scores optimized on P34 are validation
scores, not unbiased estimates of future performance. Compare both baseline and
selected scores to the existing P34 ST-GCN results; P8 remains out of selection.
The earlier threshold tuner used macro F1, so its selected score is not a comparison
under the same objective. No automated ST-GCN retraining or P8 evaluation is run.

Read the main output after completion:

```bash
SCRATCH_PROJECT=$(python -c "import json; print(json.load(open('scholar_paths.json'))['scratch'])")
cat "$SCRATCH_PROJECT/runs/rf_shoulders_experiment02/comparison.json"
cat "$SCRATCH_PROJECT/runs/rf_shoulders_experiment02/landmark_quality.json"
```


### Shoulder-reference preprocessing update

The Random Forest now uses feature schema `shoulder-upper-body-summary-v2`.
Coordinates are centered at the two-shoulder midpoint and divided by their 3D
separation. Only joints 0–22 (head, shoulders, arms and coarse hands) contribute;
hips and legs cannot change the reference or enter the classifier. If either
shoulder is missing or shoulder separation is below 0.001 in cached coordinate
units, the frame is masked. Motion requires valid joints and a valid shoulder
reference in both consecutive samples. No positions are carried across gaps.
Per-joint coverage remains an explicit missing-data feature. The quality report
adds `shoulder_reference_valid_fraction`.

Retrain both forests using the commands above and the new run name
`rf_shoulders_experiment02`; the previous `rf_binary_experiment02` directory
remains the baseline. Existing caches and dependencies are reused. Saved v1
forests require v1 features and must not be fed v2 features. ST-GCN retains its
original preprocessing for compatibility with existing checkpoints; this update
applies to the Random Forest comparison only. Shoulder estimation noise and
camera perspective can still affect these features. Validation results will show
whether this change improves detection; the tests establish preprocessing
behavior, not real-world accuracy.

### Training-fit diagnostic (saved shoulder-based forests)

Run inside an allocated CPU session, using the same environment:

```bash
cd ~/qwen_video_labeler
git pull --ff-only origin media_pipe_binary
source .venv-mediapipe/bin/activate
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u -m mp_pipeline.rf_training_report --run-name rf_shoulders_experiment02 --jobs 4
```

This loads the saved 5s/10s forests, recomputes features for train and validation
recordings only, and prints per-recording and pooled duration-based precision,
recall, off-task F1, macro F1 and accuracy. Both threshold 0.5 and the already-fixed
P34-selected threshold are evaluated; no threshold is selected using training scores.
The JSON additionally contains majority-window fit metrics at threshold 0.5.
Pooled metrics are computed by summing confusion matrices, not averaging F1 values.
The saved model's manifest is authoritative, and EAF digests, extraction settings,
feature schema and scikit-learn version are checked. P8 files are never opened.
No retraining or extraction occurs. This supports v2 shoulder-based forests only.

The output is `training_performance.json` in the existing run folder. Existing
reports are protected; pass `--out /path/to/new-report.json` to repeat. Training
metrics are in-sample diagnostics and can be optimistic, especially with overlapping
windows. They do not establish generalization. P34 scores also reflect prior tuning.

### Leave-one-participant-out diagnostic within the training set

```bash
cd ~/qwen_video_labeler
git pull --ff-only origin media_pipe_binary
source .venv-mediapipe/bin/activate
python configure_scholar.py --experiment binary
sbatch run_rf_holdout.sbatch rf_participant_holdout
```

Watch `rf-holdout-JOB_ID.out`. This trains six fresh forests: each of 5s and 10s
windows with P7, P69, and P6 held out in turn. All recordings of the held-out
participant are excluded from that fold's training. Class weights are calculated
from the two remaining training participants. The shoulder preprocessing and
forest settings match the previous run. Threshold is fixed at 0.50 throughout;
there is no threshold sweep or automatic model selection. Original validation
and test recordings (P34/P8) are never loaded. Existing caches are reused.

The log prints precision/recall/off-task F1/macro F1/accuracy for each fold and
pooled duration-based scores. Scratch `runs/rf_participant_holdout` contains
`holdout_report.json`, configuration, six diagnostic forests and held-out segments.
Use a new run name for repeats. This is an exploratory diagnostic on participants
already used in development, with only two people per training fold, not a final
unbiased test or a replacement for training on all training participants.

## Expanded training participants

See [BINARY_EXPANDED.md](BINARY_EXPANDED.md) for six selected additions, upload layout, and extraction/training commands. The original experiment remains available.


## Recorded experiment results

See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for the consolidated run history, recovered results, and outstanding records.
