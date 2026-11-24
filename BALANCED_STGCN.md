# Balanced training on the existing nine participants

Prepared November 24, 2026. Status: code tested locally; Scholar run not yet submitted.
Run name: `stgcn_balanced_experiment05`. Keep the same split, architecture,
preprocessing, 30 epochs, checkpoint objective and fixed 0.50 evaluation threshold
as `stgcn_expanded_experiment04`. No new recordings or MediaPipe extraction needed
when all fourteen existing caches remain available.

## Training-data audit

The local video-duration/annotation audit (`reports/balanced_training_data_audit.json`)
finds 10,983.17 off-task seconds (3.05 hours) and 67,246.87 on-task seconds
(18.68 hours) across the nine training recordings. With 10-second windows and
5-second stride, there are 2,202 off-task-majority and 13,449 on-task-majority
windows. Scholar will print its own authoritative cache-derived counts.

Balanced mode samples equal counts from both majority-label pools without replacement
within each epoch: with these counts, all 2,202 off-task-majority windows plus a
new random subset of 2,202 on-task-majority windows. The subset and ordering are
reproducible from seed and epoch. Windows still overlap in time, so unique indices
are not independent samples. No source data is deleted. The scheme balances each
epoch, not necessarily each minibatch, exact annotated seconds, or participants.

Mixed windows keep their original fractional targets. Majority classification is
used only for sampling (50/50 ties enter the off-task pool); short off-task events
inside mostly-on-task windows remain in the larger pool and may be omitted in a
given epoch. Per-epoch fractional target mass is logged to make this visible.

Balanced mode uses class weights [1,1] rather than the original inverse-square-root
weights, avoiding an additional imbalance correction on top of sampling. Natural
mode remains the default and retains its original loss weighting. This comparison
tests the balancing strategy as a whole; it also has fewer gradient updates per
epoch and different loss weights, so it does not isolate sampling alone.

Training history records actual windows processed, majority counts, fractional
target mass and loss normalized by the number of sampled windows. Config and
evaluation reports record the sampling mode. Validation and evaluation retain
their complete recordings and natural proportions. Only training is undersampled.

## Run on Scholar

```bash
cd ~/qwen_video_labeler
git pull --ff-only origin media_pipe_stgcn_expanded
source .venv-mediapipe/bin/activate
python configure_scholar.py --experiment stgcn_expanded
python submit_stgcn_expanded.py stgcn_balanced_experiment05 --sampling balanced
```

Use a new run name; keep experiment04 artifacts unchanged. The submission freezes
the balanced option in its settings file. With all existing caches, only the GPU
training/evaluation job is submitted. Do not run another job or alter shared code
while queued. The existing partial-submission receipt safeguards still apply.

Output: `runs/stgcn_balanced_experiment05/evaluation/comparison.json` in Scratch.
Compare with experiment04 per participant and pooled, reporting off-task precision,
recall, F1, false-alarm minutes and checkpoint epoch. P34/P61 are validation;
P8/P39/P71 are now previously inspected evaluation participants. The legacy report
key `fresh_tests` refers to P39/P71 being fresh for experiment04, not this follow-up.
Do not choose the next settings using test scores or claim an untouched test estimate.

Balancing may improve off-task exposure but may also increase false alarms. It does
not add new behavioral examples or solve missing pose information. First assess
this same-data run; then consider an explicitly separate expanded-data experiment.
Do not assume more data is unnecessary in general or that balance guarantees improvement.

## Validation

Unit tests cover equal class counts, no within-epoch duplicates, reproducibility,
changing subsets, retained mixed targets, absent classes, and Scholar option routing.
Synthetic CPU smoke checks train/evaluate both natural and balanced modes, including
test exclusion during training and the frozen sampling metadata.

The DataLoader supports an explicit iterable of sampled indices; see the
[PyTorch data loading documentation](https://docs.pytorch.org/docs/stable/data.html).
