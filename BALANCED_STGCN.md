# Balanced training on the existing nine participants

Prepared November 24, 2026. Status: Scholar job 494636 completed successfully in 3m21s; results reviewed below.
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


# Balanced ST-GCN follow-up: existing nine participants

Reviewed November 24, 2026. Run `stgcn_balanced_experiment05`, implementation
`873e1bc`, Scholar job **494636**, **COMPLETED / exit 0:0**, elapsed **3m21s**.
The same train/validation/evaluation participants and cached landmarks were used
as experiment04; no additional video data or extraction was required.

## What changed

Each epoch samples equal majority-label window counts without replacement within
that epoch, rotating the larger on-task pool. The supplied log confirms **4,404
windows: 2,202 off-task-majority and 2,202 on-task-majority** in epochs 17–30.
Fractional mixed-window targets remain unchanged. Loss weights are [1,1], replacing
natural mode's inverse-square-root weights. Validation and evaluation retain full
recordings, with threshold 0.50 and the same validation checkpoint-selection rule.
This compares balancing strategies, not sampling alone: loss weighting and the
number of optimizer updates per epoch also changed. Overlapping windows are not
independent examples, and equal majority-label counts do not imply equal seconds.

## Off-task F1 by participant

Percentages; individual balanced scores are rounded from the printed log.

| Participant | Role | Natural sampling F1 | Balanced sampling F1 | Balanced precision | Balanced recall |
|---|---|---:|---:|---:|---:|
| P34 | Validation | 27.82% | 21.59% | 16.79% | 30.25% |
| P61 | Validation | 0.00% | 0.00% | 0.00% | 0.00% |
| P8 | Historical evaluation | 12.78% | 25.00% | 21.91% | 29.09% |
| P39 | Follow-up evaluation | 0.00% | 1.82% | 1.11% | 5.13% |
| P71 | Follow-up evaluation | 2.73% | 9.93% | 10.91% | 9.12% |

## Pooled duration-based comparisons

Natural refers to experiment04; balanced refers to experiment05. F1 sums confusion
matrices rather than averaging participant F1 values. False alarms are on-task
seconds incorrectly flagged off-task, converted to minutes.

| Group | Precision: natural → balanced | Recall: natural → balanced | Off-task F1: natural → balanced | False-alarm minutes: natural → balanced |
|---|---:|---:|---:|---:|
| P34/P61 validation | 35.28% → 9.29% | 14.05% → 22.16% | 20.09% → 13.09% | 3.55 → 29.78 |
| P8 | 27.44% → 21.91% | 8.33% → 29.09% | 12.78% → 25.00% | 5.20 → 24.47 |
| P39/P71 | 0.37% → 1.90% | 0.50% → 6.43% | 0.42% → 2.93% | 17.93 → 44.64 |
| All three evaluation participants | 8.08% → 10.06% | 5.49% → 20.88% | 6.54% → 13.58% | 23.13 → 69.10 |

Across all three evaluation participants, correct off-task detection rose from
122.00 to 463.74 seconds, but false alarms rose from 1,388.00 to 4,146.26 seconds
(23.13 to 69.10 minutes). About 10.06% of time flagged off-task was correct.
P39/P71 recovered 51.74 of 804.42 annotated off-task seconds, versus 4.00 seconds
before, while producing 44.64 minutes of false alarms. Balanced accuracy was
76.16% across all tests (always-on-task 91.03%) and 79.15% on P39/P71
(always-on-task 95.11%). Accuracy alone is not the selection criterion.

Validation off-task F1 **fell from 20.09% to 13.09%**, despite higher recall;
P61 still had no recovered off-task time. The strategy increased detection on the
inspected evaluation participants, but did not yield reliable classification or a
validation improvement. It should not be declared the preferred model on test
scores alone. These results do not show that class imbalance is the sole cause,
that additional data is useless, or that more data will resolve the remaining errors.

## Training and evidence limits

The supplied tail contains epochs 17–30 only. All displayed epochs show equal
class counts; final loss is 0.1982 and final validation fractional-window macro F1
is 0.5007. The best/selected epoch cannot be established from this excerpt. Do not
confuse the last epoch's window macro F1 with the selected checkpoint's timeline
scores. Full event metrics and earlier epochs were not supplied.

The user-pasted accounting and log are preserved as
`reports/evidence/stgcn_balanced_experiment05_pasted_excerpt.txt`; extracted pooled
metrics are in the adjacent `stgcn_balanced_experiment05_summary.json` in the code
repository. These are excerpts, not the complete original result artifact.

Full remote results:
`/scratch/scholar/ihanda/qwen_video_labeler/runs/stgcn_balanced_experiment05/evaluation/comparison.json`.
Training history/config/checkpoint are in the same run directory; log:
`~/qwen_video_labeler/stgcn-expanded-494636.out`.

P39/P71 were fresh for experiment04 only; the retained `fresh_tests` JSON key is
historical. This follow-up reuses already inspected evaluation participants. Further
model/data choices should be assessed on validation, with a new held-out evaluation
needed for a fresh final estimate. No next experiment has been submitted here.
