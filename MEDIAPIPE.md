> **Binary branch:** Follow [BINARY.md](BINARY.md) for the active two-label pipeline and Scholar commands. The instructions below document the earlier four-class experiments.

# MediaPipe + compact ST-GCN

This branch adds a supervised, four-class pose baseline. It keeps the Qwen scripts unchanged. The new path is:

local MP4 -> cached MediaPipe pose -> EAF-aligned windows -> trained ST-GCN -> window probabilities -> segments -> evaluation

## 1. Isolated environment

Use Python 3.12. From this repository:

```bash
python3.12 -m venv .venv-mediapipe
source .venv-mediapipe/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-mediapipe.txt
python -c "import mediapipe, cv2, torch; print('Imports OK')"
```

Your existing Anaconda environment was found to contain MediaPipe but its import failed due to a NumPy/Matplotlib binary incompatibility. This separate environment avoids modifying it. Requirements are compatibility ranges, not a tested lockfile; record the resolved environment after installation with `python -m pip freeze > requirements-mediapipe.lock.txt`. Training also records key versions.

Download a **Pose Landmarker Full** `.task` model from the official [model page](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models) and save it as `models/pose_landmarker_full.task`. The Python package and the task model are separate. This code does not automatically download assets.

## 2. Describe the downloaded recordings

Copy `dataset.example.json` to `dataset.json` and replace placeholder paths/participant IDs. Paths can be absolute or relative to the manifest. Set `annotations_complete` to true only after confirming the entire recording has been reviewed and blank intervals represent no target event. The example intentionally fails validation until this is confirmed.

Assign participants to train, val, and test. For four participants, start with two train, one val, one test; for three, use one in each split. Every recording from one participant must stay in the same split. Validation chooses the checkpoint; test is never used by the training command. With very few participants, results are exploratory. For later cross-validation create explicit manifests per fold, keeping model selection separate from the test fold.

The selected EAF tier (default: `default`) must contain time-aligned B0, D0, D1, or None annotations without overlap. Unknown labels, time offsets, annotations extending beyond the recording, and mismatched media filenames fail rather than silently being ignored. If a video was renamed, reconcile its EAF media reference deliberately. Reference annotations and variable-frame-rate timing are not supported in this first version. Use constant-frame-rate source videos with matching full-video EAF timestamps.

## 3. Extract landmarks once

```bash
python -m mp_pipeline.extract --manifest dataset.json --model models/pose_landmarker_full.task --out-dir landmarks --sample-fps 10
```

Use `--recording P32` to start with one recording. Existing caches are not silently reused or replaced; use `--overwrite` intentionally. Extraction is a CPU MediaPipe operation and can be run locally independently of Slurm. It reads video sequentially and samples at 10 FPS by default; that is a new baseline choice, not the old Qwen rate.

Each compressed NPZ contains timestamps, 33 normalized image-coordinate landmarks, confidence, detection masks, duration, source file metadata, model hash, and extraction settings. Coordinates below 0.5 visibility/presence are zeroed with a zero mask. No detections remain explicit zeros rather than carrying a previous pose forward. Exactly one pose is requested; this assumes a single target person. Multiple people require a tracking/selection policy before using these features.

## 4. Train

```bash
python -m mp_pipeline.train --manifest dataset.json --cache-dir landmarks --out-dir runs/experiment01 --window-sec 10 --stride-sec 5 --epochs 30 --device auto
```

`auto` selects CUDA if available, otherwise CPU. An explicit `--device mps` is available for Apple Silicon if the installed PyTorch supports the operations; CPU is the default local fallback. Use a new run directory for each experiment. All four classes must occur in training annotations; the command reports an error otherwise.

The model is a compact ST-GCN adaptation, **not an exact reproduction or pretrained original ST-GCN**. Three graph-temporal blocks use 32/64/64 channels, temporal kernels of nine samples, residual connections, dropout, and learned edge importance. The 33-node MediaPipe body topology has separate self, directed, and reverse adjacency partitions. There are five channels: normalized x/y/z, confidence, and validity. Per-frame valid-joint centering and RMS scaling removes translation and scale; consequently this baseline does not retain absolute image location. It includes coarse body-model head/hand points, not separate face-mesh or hand detectors.

Window targets are the exact duration proportions of B0/D0/D1/None within the window. Training uses soft-target cross-entropy with inverse-square-root class frequency weights computed only on training windows. No majority label discards brief events. AdamW uses learning rate 0.001 and weight decay 0.0001; gradients are clipped at norm 1. Defaults are batch size 16 and seed 42. Tail windows use zero padding with validity zero.

Validation uses non-overlapping windows and a fractional-reference confusion matrix to choose the best macro F1 checkpoint. This **window-level selection metric is distinct from final duration-based evaluation**. `best.pt`, `config.json`, and `history.json` record the model, class order, preprocessing, splits, extraction signature, annotation hashes, arguments, and versions. Seeds are set but hardware-level bitwise determinism is not promised. Training windows are held in RAM; reduce sampling/overlap for large datasets or extend to a lazy dataset.

For the two-folder Scholar upload workflow, follow UPLOAD_README.md. After upload, environment setup, and extraction, cluster training uses:

```bash
python3 configure_scholar.py
sbatch run_mediapipe.sbatch experiment01
```

## 5. Predict a recording

```bash
python -m mp_pipeline.predict --cache landmarks/participant_4.npz --checkpoint runs/experiment01/best.pt --out-prefix outputs_mp/participant_4
```

Predictions use the checkpoint's sampling/window/preprocessing settings and reject incompatible extraction caches. Outputs include `.windows.jsonl`, `.segments.csv`, `.segments.json`, and `.metadata.json`. Metadata flags recordings seen during training/validation. Using a renamed duplicate of a training video is still leakage: participant identities and manifest paths must be maintained honestly.

Window probabilities are averaged onto one-second bins using exact overlap weights, with the final bin clipped to the real duration. Gaps fail instead of becoming a default class. Adjacent identical labels are merged. **No smoothing or short-event removal is applied by default**, to avoid conflating model errors with postprocessing. Timestamps at one-second resolution are derived from window predictions, not independent per-second model decisions. `mean_prob` is an aggregated model score, not calibrated correctness.

The original `aggregate.py` can still be used for explicitly documented smoothing experiments on saved JSONL, but has legacy uncovered-bin and duration-rounding behavior; the new prediction path uses its own checked aggregation.

## 6. Evaluate against human annotations

```bash
python -m mp_pipeline.evaluate --segments outputs_mp/participant_4.segments.json --eaf /absolute/path/to/participant4.eaf --annotations-complete --out outputs_mp/participant_4.metrics.json
```

This evaluates exact duration overlap, per-class precision/recall/F1, macro F1, accuracy, the always-None accuracy baseline, and correct category within annotated target-event time. It applies no temporal tolerance. Gaps in the EAF are background only under the explicit complete-annotation assumption. Avoid reporting validation/tuning performance as held-out test performance.

## Checks before real recordings

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python tests/smoke_pipeline.py
```

Tests cover annotation alignment/overlap, split leakage, missing poses, partial windows, graph-model gradients, checkpoint serialization, aggregation, and a complete synthetic training/prediction/evaluation pass. Synthetic performance has no research meaning. Real MediaPipe extraction requires the task asset and a working installation and must be checked on a short known video before long runs.

References: [MediaPipe Python video API](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python), [original ST-GCN implementation](https://github.com/yysijie/st-gcn).
