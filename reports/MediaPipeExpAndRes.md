# MediaPipe classification: experiment results

This report preserves the detailed four-class Experiments 1–2 and adds the expanded binary ST-GCN results. See [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md) for the complete recovered run/diagnostic index, including the intervening binary and Random Forest experiments. Updated November 24, 2026.

# Experiment 1: Training on one participant

**Quick summary:** We used MediaPipe to track body movements, trained ST-GCN on one student, and tested it on a different student. The model mostly predicted background and missed all annotated breaks and distractions in the test video.

## What we were testing

We wanted to find out whether a model could recognize study-session behaviors from a person's body movements. Instead of sending video images directly to Qwen, this experiment used MediaPipe to turn the video into body landmarks, then trained a separate classifier to recognize four behaviors:

- **B0 — Break:** a pause from studying.
- **D0 — Digital distraction:** a distraction involving electronics.
- **D1 — Non-digital distraction:** a distraction involving a physical object or the environment.
- **None — Background:** time without an annotated break or distraction.

For evaluation, we treated gaps in the human annotations as background. This follows the user's confirmation that blank intervals represent background; the EAF files themselves cannot prove that every interval was reviewed. Background should not be interpreted as independently verified concentration.

The main question was: **Can a classifier trained on one participant's body movements recognize these behaviors in another participant?**

## The full process

```text
Recorded video
    ↓
MediaPipe locates body landmarks in sampled frames
    ↓
Landmark coordinates and detection information are saved
    ↓
EAF annotations supply the human behavior labels
    ↓
ST-GCN learns from short sequences of landmarks
    ↓
The trained model predicts labels on a separate participant
    ↓
Predicted time intervals are compared with human annotations
```

MediaPipe and ST-GCN have different jobs. **MediaPipe finds the body; ST-GCN learns the behavior labels.** MediaPipe does not directly classify our four study behaviors.

## Videos and human annotations

Three recordings were used, each paired with its matching ELAN `.eaf` annotation file. The original video filenames were checked against the media references in those annotation files.

| Participant | Video filename | Recording length | Role | Annotated events |
|---|---|---:|---|---|
| P7 | video1914949190.mp4 | 2:17:36.92 | Training | 2 breaks, 17 digital distractions, 6 non-digital distractions |
| P69 | video1950526979.mp4 | 2:01:30.08 | Validation | 7 breaks, 2 digital distractions, no non-digital distractions |
| P6 | video1500101215.mp4 | 2:24:11.04 | Testing | 6 breaks, 8 digital distractions, no non-digital distractions |

P7 is the **continued P07 recording**, which matches `P7.eaf`. The total video duration was approximately **6 hours 43 minutes**.

The roles were deliberately separate:

- **Training:** P7 supplied the examples used to update model weights.
- **Validation:** P69 was checked after each training epoch to select the best saved model.
- **Testing:** P6 was used after training to assess performance on a different participant. It did not update weights or select the checkpoint in Experiment 1.

Although training produced many overlapping windows, they all came from one participant. They are correlated examples, not many independent participants.

## Step 1: MediaPipe extraction

Extraction ran on **Scholar CPU resources**, using a browser-based VS Code session with four allocated CPU cores. It used the pretrained **MediaPipe Pose Landmarker Full** model. There was no need to train MediaPipe for this experiment.

The extractor sampled approximately **10 frames per second**. For each sampled frame it attempted to locate **33 body landmarks**, such as shoulders, elbows, wrists, hips, knees, and ankles. These include coarse head and hand points, rather than separate detailed face-mesh and hand detectors.

For each landmark, the saved information included:

1. The x, y, and z coordinates provided by MediaPipe.
2. A confidence value based on visibility and presence.
3. A validity mask identifying whether the landmark met the confidence threshold.

Landmarks below the 0.5 confidence threshold were marked missing. Missing detections were stored explicitly rather than replaced with the previous frame's pose. The extractor requested one person per frame.

The extractor saved one compressed `.npz` file per recording, including timestamps and extraction metadata. These caches allow training to be repeated without processing the video again.

### Extraction output

| Participant | Sampled frames | Frames with at least one valid landmark |
|---|---:|---:|
| P7 | 82,570 | 85.3% |
| P69 | 72,901 | 96.9% |
| P6 | 86,511 | 99.0% |

These percentages measure whether **any landmark was valid**, not whether the entire skeleton was accurately tracked. P7 had no valid landmarks in about 14.7% of sampled frames. That could reflect the participant leaving view, occlusion, or tracking failure; we have not established the cause through visual inspection.

During P7 extraction, the user observed progress of about 100 video seconds every 10 processing seconds, approximately 10 times real time. At that rate the total extraction estimate was around 40 minutes, but a precise end-to-end elapsed time was not recorded.

## Step 2: Preparing training examples

The landmark sequences were divided into **10-second windows**, advancing by **5 seconds** during training. At the sampling rate of 10 FPS, a full window contained approximately **100 sampled frames**.

Coordinates were centered and scaled within each frame so that the model could focus on relative pose instead of absolute location in the image. Confidence and missing-landmark masks were retained. This normalization also removes information about absolute image position and body scale.

Human annotation overlap determined each window's training target. For example, if a window contained two seconds of digital distraction and eight seconds of background, its target was:

```text
20% Digital distraction
80% None
```

This avoids assigning the entire window to background simply because the event was short. Tail windows shorter than ten seconds were padded with zeros and invalid masks.

## Step 3: Training ST-GCN

The classifier was a **compact adaptation of ST-GCN**, short for Spatial Temporal Graph Convolutional Network. It was trained from scratch; it did not use pretrained ST-GCN weights.

The model connects body joints as a graph. Its spatial operations learn relationships between joints, while temporal operations learn how those relationships change across frames. In everyday terms, it learns patterns of posture and movement over time.

The implementation uses three graph-and-time processing blocks with 32, 64, and 64 channels, followed by a four-class output layer. It takes five input channels: x, y, z, confidence, and validity. It is a smaller adaptation rather than an exact reproduction of the original ST-GCN architecture.

| Training setting | Value |
|---|---|
| Training participant | P7 |
| Validation participant | P69 |
| Epochs | 30 |
| Batch size | 16 windows |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Class imbalance handling | Inverse-square-root class weights from training targets |
| Checkpoint selection | Highest validation macro F1 |

One **epoch** is one pass through the training windows. Class weighting increased the importance of less frequent classes in the loss. This helped address imbalance but did not guarantee that rare behaviors would be learned.

Validation used non-overlapping windows. Its confusion matrix assigned fractional ground-truth mass for mixed windows. Consequently, the validation macro F1 in the training logs is a **window-based selection measure**, distinct from the duration-based final test metrics below.

### Scholar execution

Training was submitted as a separate Slurm job requesting **one GPU and four CPU cores**. The first attempt, job **487046**, failed before a training update because the installed PyTorch CUDA build did not support the assigned Tesla V100 GPU.

The environment was changed to **PyTorch 2.10.0 with CUDA 12.6**, and the retry, job **487060**, completed all 30 epochs. This was an environment fix, not a change to the learning method. MediaPipe extraction did not need to be repeated.

The retry saved:

```text
Scratch project/runs/experiment01_retry/
├── best.pt       — weights from the best validation epoch
├── config.json   — settings and dataset split
└── history.json  — training and validation history
```

The shared log excerpt showed training loss falling from 0.3110 at epoch 14 to 0.1619 at epoch 30. Validation macro F1 fluctuated across those epochs; the final epoch scored 0.1788. The best epoch across the complete run cannot be identified from that excerpt alone. The test used `best.pt`, which was selected across all epochs, rather than automatically using epoch 30.

## Step 4: Testing on P6

The saved model predicted probabilities for windows of P6's cached landmarks. Overlapping window probabilities were combined into one-second timeline bins, and adjacent bins with the same label were merged into segments. No smoothing or minimum-duration segment removal was applied in this prediction path.

The one-second timeline is derived from window predictions; it does not mean the model independently inspected each second. Predicted intervals were compared with the human EAF annotations using their exact temporal overlap. Scores therefore measure **duration**, rather than the number of correctly matched events. No boundary tolerance was applied.

## Results

**Quick summary:** The model scored 95.93% accuracy because most of the video was background. It correctly detected none of the annotated breaks or distractions, so that high accuracy did not mean useful behavior recognition.

**The model predicted background for almost the whole test video and missed every annotated break and digital distraction.**

| Human category | Human-reference duration | Predicted duration | Correctly labeled overlap |
|---|---:|---:|---:|
| Break | 147.96 sec | 0 sec | 0 sec |
| Digital distraction | 199.23 sec | 5 sec | 0 sec |
| Non-digital distraction | 0 sec | 0 sec | No reference examples |
| None/background | 8,303.84 sec | 8,646.04 sec | 8,298.84 sec |

The five predicted digital-distraction seconds occurred outside the annotated events. All 347.20 seconds of annotated break or digital-distraction time were assigned None.

### Metrics in plain language

- **Precision:** Of the time assigned a label by the model, how much truly belonged to that label?
- **Recall:** Of the time assigned that label by the human, how much did the model recover?
- **F1:** A combined measure of precision and recall.
- **Accuracy:** The share of the whole timeline with the correct category.
- **Macro F1:** The average F1 across categories, giving each category equal weight.

| Category | Precision | Recall | F1 |
|---|---:|---:|---:|
| Break | 0% | 0% | 0% |
| Digital distraction | 0% | 0% | 0% |
| Non-digital distraction | Not assessable from this test | Not assessable from this test | Evaluator records 0 |
| None/background | 95.98% | 99.94% | 97.92% |

P6 contains no human D1 examples and the model predicted no D1. The evaluator fills zero-denominator metrics with zero; these zeros are not evidence that the model missed D1 examples in this recording.

| Overall measure | Result |
|---|---:|
| Duration-based accuracy | 95.93% |
| Four-class macro F1, including zero for absent D1 | 24.48% |
| Correct category within annotated target-event time | 0% |
| Accuracy from always predicting None | 95.99% |

### Why the high accuracy is misleading

About 96% of P6 is background under the annotation assumption. A model can obtain high accuracy simply by choosing None throughout. Our model's 95.93% accuracy was slightly lower than the **95.99% always-None baseline**.

Therefore, high accuracy here does not demonstrate useful break or distraction recognition. The important result is that **target-event recall was zero**.

## What this experiment tells us

The pipeline successfully completed landmark extraction, classifier training, checkpoint saving, prediction, and evaluation on Scholar. However, the trained classifier did not recover the annotated target behaviors in P6.

Several explanations should be investigated, rather than treated as established causes:

- Training examples came from only one participant, which may have limited generalization.
- Background was much more common than target events, despite using class weights.
- Missing detections or differences in camera view and posture may affect landmark inputs.
- Label timing and pose quality still need visual spot checks.
- Body landmarks may not contain enough information to distinguish academic device use from digital distraction.

A decreasing training loss does not resolve these issues: it shows the model fits the training targets better, not that it recognizes behaviors in new participants.

## How Experiment 2 follows from this

Experiment 2 trains on P7, P69, and P6, validates on P34, and reserves P8 for testing. Its process and current validation results are explained in the second part of this file. Existing landmark caches can be reused. Adding participants tests whether broader training data helps, although D1 training examples still come only from P7.

P6 becomes training data for Experiment 2 and is no longer its test participant. Because the experiments use different test participants, their final test scores alone will not isolate the effect of adding training data. A controlled comparison would evaluate both approaches on the same predefined held-out participants.

## Evidence used for this write-up

This document summarizes the implemented `media_pipe` pipeline, EAF event counts and timestamps, the extraction coverage output, training logs, and the P6 evaluation JSON shared in this chat. The remote training history and checkpoint were not downloaded for independent inspection. Exact full-run timings, Experiment 1's best validation epoch, and visual landmark quality remain unverified.

---

# Experiment 2: Training on three participants

**Quick summary:** We trained on three students, selected the best checkpoint using P34, and tested on P8. The model recovered about one-third of digital-distraction time, almost none of the break time, and no non-digital-distraction time. A five-second timing buffer recovered no complete test events, although some predictions overlapped real events.

## What changed and why

Experiment 1 missed every target event on its test participant. Experiment 2 asked whether training on more participants would help the same classifier recognize behavior in a different participant. The model still used body landmarks rather than video pixels, and it still learned its behavior classifier from scratch.

The main change was the dataset split. We kept the same compact ST-GCN architecture, ten-second windows, five-second training stride, fractional window labels, and training defaults. We reused the three existing landmark caches and extracted landmarks for two additional recordings.

## Videos used

| Participant | Role in Experiment 2 | Break events | Digital-distraction events | Non-digital-distraction events |
|---|---|---:|---:|---:|
| P7 | Training | 2 | 17 | 6 |
| P69 | Training | 7 | 2 | 0 |
| P6 | Training | 6 | 8 | 0 |
| P34 | Validation | 1 | 8 | 7 |
| P8 | Reserved test | 4 | 7 | 2 |

The training set therefore contained **three participants and 48 annotated target events: 15 breaks, 27 digital distractions, and six non-digital distractions**. Background time was also used for training. All six D1 training events still came from P7, so adding participants did not broaden participant coverage for every category.

P34 and P8 were chosen because their annotations included all three target categories. This was deliberate class-coverage selection, not random sampling.

P6's role changed from testing in Experiment 1 to training in Experiment 2. That is valid for a new experiment, but P6 can no longer serve as its held-out test. P8 was reserved for that purpose.

## MediaPipe extraction for the additional videos

| Participant | Video filename | Recording length | Annotation file |
|---|---|---:|---|
| P34 | video1752911593.mp4 | 2:16:43.84 | P34.eaf |
| P8 | video1199632081.mp4 | 2:18:20.04 | P8.eaf |

The two new videos and their annotations were uploaded in `experiment02_data` on Scholar Scratch. Configuration checked all five video/EAF pairs. Existing P7/P69/P6 caches remained in the same landmark folder.

The new extractions used the same MediaPipe pose model and ten-FPS sampling. They were submitted as separate CPU batch jobs: **487086 for P34** and **487087 for P8**. The user reported that both completed. Unlike a command attached directly to a browser terminal, these jobs could run independently of the laptop connection.

The extraction process and saved landmark schema were the same as Experiment 1. P34/P8 detection-coverage percentages were not supplied, so no coverage values are claimed here. Extracting P8 landmarks does not itself train on P8; the training program excludes test recordings from its dataset loading.

## Training process

Training job **487098** requested a separate GPU allocation on Scholar and completed 30 epochs. It loaded landmark sequences and annotations for P7/P69/P6, updated model weights, and checked P34 after each epoch. P8 remained reserved for testing.

The important settings remained: batch size 16, AdamW learning rate 0.001, weight decay 0.0001, dropout, gradient clipping, and class weighting calculated from training targets. The checkpoint with the best validation macro F1 was saved under:

```text
Scratch project/runs/experiment02/
├── best.pt
├── config.json
└── history.json
```

### What the training log showed

| Point in training | Training loss | Validation macro F1 |
|---|---:|---:|
| Epoch 1 | 0.7009 | 24.04% |
| Epoch 6 — best checkpoint | 0.4541 | **29.11%** |
| Epoch 15 | 0.2778 | 15.47% |
| Epoch 30 | 0.1364 | 23.25% |

Training loss declined while validation performance peaked at epoch 6 and fluctuated below that peak afterward. This is consistent with overfitting: improved fit to training participants did not consistently improve recognition on P34. It is not proof of a single underlying cause. The saved checkpoint was epoch 6, not epoch 30.

The 29.11% score is the window-based validation selection measure. We subsequently generated a continuous P34 prediction timeline, which gave slightly different duration-based scores. These are two evaluation procedures, not contradictory results.

## Validation results on the P34 timeline

**Quick summary:** The model correctly labeled 82 of 435 digital-distraction seconds, but none of the break or non-digital-distraction time. Allowing five seconds of timing error recovered one complete digital-distraction event; a two-second allowance recovered none. These are validation results, not final test results.

The saved checkpoint was run on P34, producing window probabilities that were combined into segments. These segments were compared with the P34 EAF annotations over **8,203.84 seconds**.

| Category | Human duration | Predicted duration | Correct overlap | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Break | 70 sec | 395 sec | 0 sec | 0% | 0% | 0% |
| Digital distraction | 435 sec | 185 sec | 82 sec | **44.32%** | **18.85%** | **26.45%** |
| Non-digital distraction | 100 sec | 135 sec | 0 sec | 0% | 0% | 0% |
| Background | 7,598.84 sec | 7,488.84 sec | 6,983.84 sec | 93.26% | 91.91% | 92.58% |

Overall duration-based accuracy was **86.13%**, four-class macro F1 was **29.76%**, and correct-category coverage within human target-event time was **13.55%**. Always predicting background would achieve **92.63% accuracy** under the complete-annotation assumption.

The classifier recovered some digital-distraction time. However, break and D1 predictions did not overlap any corresponding human events. Their nonzero predicted durations show that the model sometimes chose these categories, but chose them at incorrect times.

These are **validation results**, used for investigation and model decisions. They are not results on the reserved P8 test participant.

## Checking whether predictions were only a few seconds off

We added a second evaluation question: **Did the model predict the right event, with approximately the right start and end times?**

A prediction counts as a complete-event match when:

1. Its category agrees with the human category.
2. Its start and end are both within the allowed timing buffer.
3. Each human event and each prediction are credited at most once.

Matching maximizes the number of valid one-to-one matches. Background is excluded from event matching. A long prediction cannot count merely because it touches a real event. The nearest-candidate timestamps in the diagnostic output are examples for inspection, not automatically validated matches.

### Event scores with and without the buffer

P34 has 16 human target events. The model produced 36 target segments: 18 breaks, 13 digital distractions, and five non-digital distractions.

| Category | Human events | Predicted events | Buffer at each boundary | Matches | Event precision | Event recall | Event F1 |
|---|---:|---:|---|---:|---:|---:|---:|
| Break | 1 | 18 | None — exact boundaries | 0 | 0% | 0% | 0% |
| Break | 1 | 18 | ±2 seconds | 0 | 0% | 0% | 0% |
| Break | 1 | 18 | ±5 seconds | 0 | 0% | 0% | 0% |
| Digital distraction | 8 | 13 | None — exact boundaries | 0 | 0% | 0% | 0% |
| Digital distraction | 8 | 13 | ±2 seconds | 0 | 0% | 0% | 0% |
| Digital distraction | 8 | 13 | ±5 seconds | **1** | **7.69%** | **12.50%** | **9.52%** |
| Non-digital distraction | 7 | 5 | None — exact boundaries | 0 | 0% | 0% | 0% |
| Non-digital distraction | 7 | 5 | ±2 seconds | 0 | 0% | 0% | 0% |
| Non-digital distraction | 7 | 5 | ±5 seconds | 0 | 0% | 0% | 0% |

Across all three categories, the ±5-second rule matches **one of 16 human events**: event precision is **2.78%**, recall **6.25%**, and F1 **3.85%**. These pooled event scores use 36 predicted segments and 16 reference events; they are not four-class macro F1.

The exact-boundary and ±2-second results came from the supplied Scholar output. The ±5-second results were recalculated locally using the same matching function and the complete human/predicted event lists in that output. The model was not retrained or changed.

The ±5-second analysis is exploratory because we inspected P34 results before selecting that allowance. A five-second window stride motivates checking this scale, but does not establish a universal acceptable error. The evaluation rule should be fixed before scoring P8.

### A genuine near miss

| Human interval | Predicted interval | Category | Start error | End error |
|---|---|---|---:|---:|
| 01:15:43–01:16:26 | 01:15:40–01:16:25 | Digital distraction | 3 sec early | 1 sec early |

This prediction covers 42 of the 43 human-labeled seconds. It fails the ±2-second complete-event criterion because its start is three seconds early, but passes a ±3- or ±5-second criterion. The original duration metrics already credit its 42 correctly overlapping seconds.

### A partially detected long event

The digital distraction at **01:32:31–01:35:59** lasts 208 seconds. The model labels **01:33:15–01:33:25** and **01:33:45–01:34:05** as digital distraction, totaling 30 correctly labeled seconds inside it.

That is partial recognition, not a complete event with a small boundary shift. Duration recall credits the 30 seconds. A five-second complete-event buffer does not turn these short fragments into a correct reconstruction of the whole event.

### Errors too large for a small buffer

The actual break is **01:04:52–01:06:02**. Its nearest predicted break by the diagnostic boundary-distance rule is **01:07:50–01:08:05**: 178 seconds late at the start and 123 seconds late at the end.

For the D1 event at **01:42:07–01:42:13**, the nearest D1 prediction is **01:41:50–01:42:00**, with start/end errors of 17 and 13 seconds. Most other D1 candidates are much farther away.

These are not two- or five-second alignment errors. The timing analysis therefore explains one near miss but does not resolve the overall recognition problem.

## What the buffer changes—and what it does not

| Evaluation | Without buffer | ±2-second buffer | ±5-second buffer |
|---|---:|---:|---:|
| Complete target-event matches | 0 / 16 | 0 / 16 | 1 / 16 |
| Digital-distraction event F1 | 0% | 0% | 9.52% |
| Duration-based digital-distraction F1 | 26.45% | 26.45% | 26.45% |
| Four-class duration-based macro F1 | 29.76% | 29.76% | 29.76% |

The unchanged duration scores are intentional: the buffer changes a separate complete-event matching rule, not the predictions or the original time-overlap accounting. Duration and event scores answer different questions and should both be reported with clear labels.

No buffered evaluation of Experiment 1's P6 timeline has been supplied or calculated for this document. Its existing table remains an unbuffered duration-based result; P34's new scores must not be attributed to P6.

## Interpretation and next steps

Experiment 2 demonstrates some digital-distraction recognition on validation data, plus substantial false alarms and missed behaviors. The small buffer recovers one complete event; most errors require improvements in input quality, training, or label recognition rather than more generous timing credit.

Before further model changes, visually inspect a small set of P34 annotated events, false alarms, and landmark overlays. This can identify whether the pose tracks the intended person and whether annotation/video time origins align. Then investigate event-focused training sampling, regularization, and additional participants with D1 examples. These are proposed next steps, not demonstrated improvements.

P8 was reserved until final testing, reported below. Results reported here cannot establish that adding training participants caused an improvement over Experiment 1 because the validation and test participants differ between experiments. Use shared held-out evaluation data for a controlled future comparison.

## Evidence and scope of Experiment 2

This section uses the five-video configuration, supplied 30-epoch log, saved best-epoch validation summary, and the pasted P34 and P8 duration/timing evaluation outputs. Predictions and timestamps were analyzed as supplied; video content and remote checkpoints were not independently inspected.


## Final testing on P8

**Quick summary:** The model recovered 123 seconds of digital distraction, only 10 seconds of breaks, and no non-digital distraction on P8. No complete events matched even with a five-second timing allowance.

After checkpoint selection using P34, the saved model was applied to P8's landmarks. P8 was excluded from weight updates and checkpoint selection. Its prediction timeline covers **8,300.04 seconds (2:18:20.04)**, with 13 human-annotated events: four breaks, seven digital distractions, and two non-digital distractions. Evaluation treats unannotated intervals as background under the same complete-annotation assumption used above.

### Duration-based test scores

| Category | Human duration | Predicted duration | Correct overlap | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Break | 965.00 sec | 50.00 sec | 10.00 sec | 20.00% | 1.04% | 1.97% |
| Digital distraction | 375.12 sec | 345.00 sec | 123.00 sec | 35.65% | 32.79% | 34.16% |
| Non-digital distraction | 76.08 sec | 0.00 sec | 0.00 sec | 0.00% | 0.00% | 0.00% |
| Background | 6883.85 sec | 7905.04 sec | 6656.85 sec | 84.21% | 96.70% | 90.02% |

| Overall test measure | Result |
|---|---:|
| Duration-based accuracy | 81.81% |
| Four-class macro F1 | 31.54% |
| Correct category within annotated target-event time | 9.39% |
| Always-background accuracy | 82.94% |

The model recovered about one-third of digital-distraction time, but almost all break time was assigned background. It produced no D1 predictions. Of its 345 predicted digital-distraction seconds, 222 fell in human-reference background. Accuracy was below the always-background baseline, despite some useful digital-distraction recognition.

These test scores are duration-based. They differ from the window-based validation metric used to select epoch 6, both in procedure and evaluated participant.

### Event scores with and without the timing buffer

The same-category, one-to-one rule requires both start and end boundaries to fall within the allowance. The five-second allowance was selected on P34 validation before evaluating P8.

| Category | Human events | Predicted segments | Exact matches | Exact event F1 | ±5-second matches | ±5-second event F1 |
|---|---:|---:|---:|---:|---:|---:|
| Break | 4 | 4 | 0 | 0.00% | 0 | 0.00% |
| Digital distraction | 7 | 24 | 0 | 0.00% | 0 | 0.00% |
| Non-digital distraction | 2 | 0 | 0 | 0.00% | 0 | 0.00% |
| **Total** | **13** | **28** | **0** | **0%** | **0** | **0%** |

Event precision and recall are zero under both rules. Zero complete-event matches does **not** mean zero correct overlap. The duration scores credit partially recognized events and remain unchanged when the separate timing-buffer rule is applied.

### Examples: near misses versus partial detections

- **Digital distraction at 44.192–90.615 seconds:** predicted at 50–90 seconds. It correctly covers 40 of 46.423 seconds, but starts 5.808 seconds late and ends 0.615 seconds early. This narrowly fails the five-second rule. The threshold stays fixed rather than being expanded after inspecting test results.
- **Digital distraction at 6,994–7,090 seconds:** predicted D0 at 7,040–7,090 seconds, recovering the final 50 seconds but missing the beginning. This is partial recognition rather than a small shift of the entire event.
- **Break at 3,292–3,340 seconds:** predicted B0 at 3,295–3,305 seconds, recovering only 10 of 48 seconds. Its start is close, but its end is 35 seconds early. Requiring both boundaries avoids counting a short fragment as a complete event.

### What the final test establishes

Experiment 2 shows limited transfer of digital-distraction recognition to P8, with poor break recall and no recovered D1 time. A small timing buffer does not resolve the main problems: missed events, false alarms, and short fragments of longer behaviors.

These are now the final test results for the chosen Experiment 2 configuration. Future changes informed by P8 must treat it as an inspected evaluation participant rather than an untouched test set. The different test participants in Experiments 1 and 2 prevent attributing differences in their test scores solely to adding training videos. A controlled comparison needs shared held-out participants.

This section uses the supplied P8 evaluation JSON. Video content, landmark quality, and the remote checkpoint were not independently inspected.

## Experiment 2: short explanation for peers

We used MediaPipe to extract body movements, then trained the same compact ST-GCN classifier on three participants, selected the best checkpoint using P34, and tested it on a new participant, P8. On P8, the model correctly labeled 123 of 375 seconds of digital distraction, giving digital-distraction F1 of 34.16%, but recovered only 10 of 965 break seconds and none of the non-digital distractions. Overall accuracy was 81.81%, slightly below the 82.94% score from always predicting background. A five-second timing buffer recovered no complete events, although some predictions captured substantial parts of real events. The model learned some useful digital-distraction patterns, but reliable recognition across all behaviors still needs improvement.


# Expanded binary ST-GCN: nine training participants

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
