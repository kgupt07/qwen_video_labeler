# P32: Human Ground Truth vs. Qwen Predictions

Prepared November 3, 2026

## Summary

The four-label Qwen run partially recognizes annotated breaks but does not correctly label any annotated digital or non-digital distraction time. Overall duration-based accuracy is 81.38%, but this is dominated by agreement on background intervals. Macro F1 is 31.51%, and only 27.10% of human-annotated event time receives the correct behavioral category. These findings describe one recording and do not establish performance across participants.

## Scope and sources

This report compares only these two files:

- Model predictions: `Qwen testing/logs_ABCD.txt`.
- Human reference annotations: `Qwen testing/eaf/P32.eaf`.

Both files are under `/Users/ishaanhanda/Desktop/Current Classes/CS490 - AIF/`. No earlier three-label predictions are included in the results below. The model is identified from the project documentation as Qwen2.5-VL-7B-Instruct; exact inference and postprocessing settings are not recorded in these two files.

The EAF references `video1205715970.mp4`, the P32 recording. The prediction file contains 141 contiguous segments covering 00:00:00–02:29:15 (8,955 seconds), without gaps or overlaps. It contains no video-identifying metadata; its association with P32 follows the supplied experiment context. We assume both files use the same full-video time origin.

## Evaluation method and assumptions

ELAN annotation timestamps were converted from milliseconds to seconds. Prediction identifiers were mapped as A = B0 (break), B = D0 (digital distraction), C = D1 (non-digital distraction), and D = None. Exact temporal overlaps were summed to form a duration-based confusion matrix. No boundary tolerance was applied. Metrics measure seconds, not counts of matched events.

The human file contains eight non-overlapping target events: two breaks, four digital distractions, and two non-digital distractions. They total 845 seconds (14:05), or 9.44% of the prediction timeline.

**Unannotated intervals are treated as None/background for evaluation.** This assumes the human annotation is exhaustive over the analyzed recording. Blank intervals do not independently prove studying; if the annotation is incomplete, background accuracy and false-positive estimates must be revised. Classification within the eight explicit annotations can be assessed without treating the remaining timeline as confirmed studying.

Precision is correct overlap divided by predicted duration for a category. Recall is correct overlap divided by human-reference duration. F1 is their harmonic mean. Overall accuracy is correctly labeled duration divided by total duration; macro F1 is the unweighted average of the four category F1 scores.

## Duration comparison

| Category | Human-reference duration | Predicted duration | Correct overlap |
|---|---:|---:|---:|
| B0 | 00:10:20 | 00:10:46 | 00:03:49 |
| D0 | 00:03:17 | 00:00:42 | 00:00:00 |
| D1 | 00:00:28 | 00:11:05 | 00:00:00 |
| None | 02:15:10 | 02:06:42 | 01:57:39 |

The predicted break total is close to the human total, but only 229 seconds overlap correctly. Matching total durations therefore does not imply correct temporal localization. The model predicts 665 seconds of D1 despite only 28 seconds being annotated, with no correct D1 overlap.

## Classification metrics

| Category | Precision | Recall | F1 |
|---|---:|---:|---:|
| B0 | 35.45% | 36.94% | 36.18% |
| D0 | 0.00% | 0.00% | 0.00% |
| D1 | 0.00% | 0.00% | 0.00% |
| None | 92.86% | 87.04% | 89.85% |

- Overall accuracy: **81.38%**.
- Macro F1 across four categories: **31.51%**.
- Correct category within human-annotated event time: **27.10%** (229/845 seconds).
- An always-None baseline would have **90.56% accuracy**, but zero target-event recall.

The always-None comparison illustrates class imbalance, not successful behavior recognition. Target-category metrics are more informative than accuracy alone.

## Confusion matrix

Entries are seconds. Rows are human-reference categories; columns are model predictions.

| Human reference | Predicted B0 | Predicted D0 | Predicted D1 | Predicted None |
|---|---:|---:|---:|---:|
| B0 | 229 | 7 | 30 | 354 |
| D0 | 8 | 0 | 0 | 189 |
| D1 | 28 | 0 | 0 | 0 |
| None | 381 | 35 | 635 | 7059 |

Of the 197 annotated digital-distraction seconds, 189 are assigned None and eight are assigned Break. All 28 annotated non-digital-distraction seconds are assigned Break. Of the 620 break seconds, 354 are assigned None.

## Event-by-event comparison

These are within-interval overlaps, not event-matching scores. Partial overlap does not mean the model recovered the whole event or its boundaries.

| Human interval | Label | Duration | Predictions inside the interval | Correct coverage |
|---|---|---:|---|---:|
| 00:09:22–00:09:34 | D0 | 12 s | 8 s B0; 4 s None | 0.00% |
| 01:06:16–01:06:32 | D1 | 16 s | 16 s B0 | 0.00% |
| 01:14:01–01:14:47 | B0 | 46 s | 22 s B0; 7 s D0; 17 s D1 | 47.83% |
| 01:18:19–01:18:39 | D0 | 20 s | 20 s None | 0.00% |
| 01:34:57–01:44:31 | B0 | 574 s | 207 s B0; 13 s D1; 354 s None | 36.06% |
| 01:45:05–01:45:17 | D1 | 12 s | 12 s B0 | 0.00% |
| 02:03:35–02:05:44 | D0 | 129 s | 129 s None | 0.00% |
| 02:16:13–02:16:49 | D0 | 36 s | 36 s None | 0.00% |

Only the two annotated breaks have any correctly labeled overlap. None of the four digital distractions or two non-digital distractions receives its correct label at any point within the annotated interval.

## Detecting any target behavior

Collapsing B0, D0, and D1 into a single event category separates event detection from category selection:

- Human event time flagged as any event: **302 seconds (5:02)**.
- Human event time assigned None: **543 seconds (9:03)**.
- Background time flagged as an event: **1,051 seconds (17:31)**.
- Duration-based event precision: **22.32%**.
- Duration-based event recall: **35.74%**.
- Duration-based event F1: **27.48%**.

Thus, the problem is not solely confusion between break and distraction labels: substantial annotated event time is also assigned None. Conversely, much of the model's flagged time falls outside the supplied annotations.

## Interpretation and targeted follow-up

**Break recognition is partial.** The 46-second break is entirely assigned some target label, but only 22 seconds receive B0. The 574-second break receives B0 for 207 seconds and None for 354 seconds. This suggests both category inconsistency and missed portions of a sustained event.

**Digital distractions are missed.** The 129-second event at 02:03:35–02:05:44 is assigned None throughout. This is not merely a small boundary error. Review the video and sampled frames to determine whether the relevant device activity is visible and distinguishable from academic use; visibility is a hypothesis to investigate, not an established cause.

**Non-digital distraction is confused with break.** Both annotated D1 events are assigned B0 throughout. Compare these clips with the exact model prompt and annotation guidelines to assess whether the category distinction is communicated consistently. Two examples are insufficient to establish a general pattern across the dataset.

**Review apparent false alarms.** Inspect examples from the 17:31 of event predictions outside annotations to distinguish unsupported model predictions from omitted human events. This is especially important before treating every blank interval as confirmed background.

Prioritize reviewing the long digital distraction, the long break, and both D1 events. Confirm inference settings and timestamp alignment, then repeat evaluation on additional annotated participants using the same procedure. Any prompt or configuration tuning should be separated from held-out evaluation.

## Reproducibility

Calculations are saved in `analysis/p32_comparison.json`; this report uses only its `new` result. The script `analysis/compare_p32.py` computes exact overlaps from the source files. Earlier verification independently reproduced the overlap matrix by counting labels second by second; all timestamps in this comparison fall on integer seconds. This report evaluates saved aggregate segments, not raw window probabilities or model confidence calibration.
