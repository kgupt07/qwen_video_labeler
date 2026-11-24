# Experiment log

Updated November 24, 2026. This index consolidates the existing reports and recovered
chat results. Earlier documentation was partial: the main report covered the
four-class experiments, while later Markdown files mainly contained instructions.
“Completed” below means results were supplied/reviewed, unless accounting is
explicitly cited; it is not a fresh query of Scholar. Missing results stay unknown.

## Run and diagnostic register

| Experiment / run | Data and evaluation | Recorded outcome / status |
|---|---|---|
| Qwen four-label P32 evaluation | P32; separate video-language baseline | Completed evaluation: accuracy 81.38%, macro F1 31.51%; no correctly labeled D0/D1 time. Earlier three-label runs are not covered by that report. |
| MediaPipe Experiment 1, four-class ST-GCN | Train P7; val P69; test P6 | Completed: P6 accuracy 95.93%, macro F1 24.48%, zero target-behavior recall; always-background accuracy 95.99%. |
| MediaPipe Experiment 2, four-class ST-GCN | Train P7/P69/P6; val P34; test P8 | Completed: P34 macro F1 29.76%; P8 macro F1 31.54%, accuracy 81.81%, D0 F1 34.16%; zero complete P8 event matches at ±5s. |
| `binary_experiment02`, ST-GCN, job 487551 | Same three-person train/P34 val/P8 test | COMPLETED 0:0, 2m27s; best epoch 7 (window macro F1 0.5010). P8 off-task F1 10.41%. |
| Binary ST-GCN threshold diagnostic | Same saved model; P34 only | Completed: macro-F1 selection chose 0.70; off-task F1 worsened from 8.37% to 6.35%. No retraining. |
| Binary ST-GCN buffered-event diagnostic | P34 predictions at threshold 0.50 | Completed: ±2s gives 1/16 matched reference events from 54 predictions; event F1 2.86%. ±5s would still give one match per supplied boundary analysis. |
| `rf_binary_experiment02`, job 487560 | Train P7/P69/P6; select on P34; no P8 load | Completed: selected 10s/0.08; off-task F1 16.15%, about 100.13 min false alarms. |
| Landmark coverage diagnostic | P7/P69/P6/P34 caches | Completed: incomplete joint coverage prompted shoulder-based RF preprocessing; coverage does not establish position accuracy. |
| `rf_shoulders_experiment02`, job 487572 | Same split; 5s/10s RF with shoulder reference | Completed: selected 10s/0.07; off-task F1 14.94%, about 108.03 min false alarms. No improvement over original RF. |
| RF training-fit diagnostic | Saved shoulder forests; train recordings vs P34 | Completed: in-sample off-task F1 94.90% (5s), 92.97% (10s), versus P34 2.42% / 0% at 0.50. |
| `rf_participant_holdout`, job 487583 | Train on two of P7/P69/P6; rotate held-out person | Completed results: pooled off-task F1 4.22% (5s), 3.75% (10s), recall about 2%. P34/P8 excluded. |
| `rf_expanded_experiment03`, job 487607 | Nine training participants; val P34; P8 excluded | Submitted after extraction jobs 487601–487606. Final training status and results **not yet reviewed**. Do not mark this run failed or completed from the later ST-GCN result. |
| `stgcn_expanded_experiment04`, job 492031 | Nine train; val P34/P61; test P8/P39/P71 | COMPLETED 0:0, 6m32s. Fresh-test pooled off-task F1 0.42%; historical P8 12.78%; all-test pooled 6.54%. |

**Completed follow-up:** `stgcn_balanced_experiment05`, job 494636, completed 0:0 in 3m21s. Equal 2,202/2,202 majority-label windows per epoch were confirmed in the supplied log. Pooled validation off-task F1 fell 20.09% → 13.09%; P8/P39/P71 pooled F1 rose 6.54% → 13.58%, but false alarms rose 23.13 → 69.10 minutes. See [BALANCED_STGCN.md](BALANCED_STGCN.md) for the full recorded tradeoff and evidence limitations. Selected epoch remains unknown from the supplied tail.

Nine-person training set: **P7, P69, P6, P20, P21, P24, P25, P60, P65**.
Binary labels combine B0/D0/D1 as off_task; None/gaps are on_task under the
existing complete-annotation assumption. P6/P69 changed roles after Experiment 1;
no claim is made that they remain untouched tests in later experiments.

The earlier Qwen evaluation is preserved in [P32 comparison](reports/P32_Ground_Truth_Comparison.md).

## Binary ST-GCN baseline and threshold results

Duration-based percentages; training checkpoint selection used fractional windows.

| Evaluation | Threshold | Off-task precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| P34 baseline | 0.50 | 6.92% | 10.58% | 8.37% | 82.91% |
| P34 macro-F1-selected threshold | 0.70 | 8.82% | 4.96% | 6.35% | 89.21% |
| P8 baseline | 0.50 | 32.00% | 6.21% | 10.41% | 81.74% |

P34 macro F1 rose from 0.4947 to 0.5031 at 0.70 while off-task detection worsened.
False alarms fell from 861 to 310 seconds, but detected off-task time fell from
64 to 30 of 605 seconds. P8 recovered 88 of 1,416.19 off-task seconds and produced
187 false-alarm seconds; always-on-task accuracy was 82.94%. P8 was already
inspected in four-class work, so the binary result is a historical comparison.

The P34 ±2s event match was annotation 6101–6118 vs prediction 6100–6120:
event precision 1.85%, recall 6.25%, F1 2.86%. Duration scores are unaffected by
the separate boundary-tolerance rule. Threshold tuning did not rewrite these
0.50 predictions.

## Random Forest results on P34

Duration-based percentages. Selected thresholds maximize validation off-task F1;
the ST-GCN threshold diagnostic above used macro F1, so objectives differ.

| Preprocessing | Window | Threshold | Precision | Recall | Off-task F1 |
|---|---:|---:|---:|---:|---:|
| Original | 5s | 0.50 | 10.64% | 0.83% | 1.53% |
| Original | 5s | 0.10 selected | 8.78% | 92.73% | 16.05% |
| Original | 10s | 0.50 | 0% | 0% | 0% |
| Original | 10s | 0.08 selected | 8.82% | 96.03% | 16.15% |
| Shoulder reference | 5s | 0.50 | 14.04% | 1.32% | 2.42% |
| Shoulder reference | 5s | 0.06 selected | 7.58% | 96.20% | 14.06% |
| Shoulder reference | 10s | 0.50 | 0% | 0% | 0% |
| Shoulder reference | 10s | 0.07 selected | 8.11% | 94.55% | 14.94% |

At their selected 10s thresholds, original/shoulder RF correctly detect 581/572
seconds but falsely flag 6,007.84/6,481.84 seconds. These high-recall results are
not reliable detection. Shoulder preprocessing addressed a plausible artifact,
but the validation result did not improve.

Coverage diagnostic (reported rounded):

| Participant | Any landmark detected | All seven tracked upper-body joints |
|---|---:|---:|
| P7 | 85.3% | 24.4% |
| P69 | 96.9% | 47.8% |
| P6 | 99.0% | 73.2% |
| P34 | 99.3% | 28.7% |

Missing landmarks may reflect visibility/occlusion and confidence filtering.
Detection availability is not a validation of tracking identity or position.

## RF training-fit and participant-holdout diagnostics

Threshold fixed at 0.50. Training scores are optimistic in-sample diagnostics,
not generalization estimates.

| Model | Pooled training precision | Recall | Off-task F1 | P34 off-task F1 |
|---|---:|---:|---:|---:|
| 5s shoulder RF | 93.24% | 96.61% | 94.90% | 2.42% |
| 10s shoulder RF | 93.51% | 92.43% | 92.97% | 0.00% |

| Held-out participant | 5s off-task F1 | 10s off-task F1 |
|---|---:|---:|
| P6 | 11.76% | 15.32% |
| P69 | 0.00% | 0.00% |
| P7 | 2.65% | 0.00% |
| Pooled | 4.22% | 3.75% |

Pooled holdout precision/recall: 32.96%/2.26% (5s), 38.95%/1.97% (10s).
Each diagnostic model trained on only two people; P34/P8 were not loaded.
The gap supports cross-participant generalization difficulty but does not identify
whether participant diversity, preprocessing, or missing behavioral information
in pose is the dominant cause.

## Expanded ST-GCN results and preserved evidence

See [the detailed results report](reports/MediaPipeExpAndRes.md) and
[STGCN_EXPANDED.md](STGCN_EXPANDED.md) for the full 9/2/3 split, job accounting,
per-participant metrics, confusion matrix, limitations, and remote result paths.
The complete 30-line epoch history and pooled metrics available in the partial
user paste are retained in `reports/evidence/stgcn_expanded_experiment04_summary.json`;
the original partial paste is retained beside it. It is not the complete remote JSON.

## Outstanding records and next work

1. Retrieve `runs/rf_expanded_experiment03/comparison.json` and accounting for job
   487607. Its submission is known, but final results have not been reviewed.
2. Preserve the complete expanded ST-GCN `evaluation/comparison.json`, `config.json`,
   `history.json`, and landmark-quality information from Scholar. The local excerpt
   lacks earlier per-participant event details.
3. Inspect landmark overlays/visibility and preprocessing on P34/P61 clips before
   selecting another model change. The user has already verified annotations.

All run paths above are relative to `/scratch/scholar/ihanda/qwen_video_labeler/`.
Earlier binary evidence was recovered from the chat “Create media_pipe_binary branch”
(thread 01a1cc49-54d4-7f40-a4fa-97c4f9f50829); expanded ST-GCN evidence comes from the
current chat and November 24 attachment. Older Qwen three-label runs or unshared
Scholar jobs are not fully inventoried. This register covers the experiments we
could verify from available reports and chat, not every possible cluster job.

For future runs, record run name, code revision, split, labels/preprocessing,
selection objective, job IDs, final status, artifact paths, per-participant and
pooled metrics, interpretation, and the next decision. Keep unknown results explicit.
