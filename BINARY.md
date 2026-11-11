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
