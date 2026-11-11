> **Binary branch:** Follow [BINARY.md](BINARY.md) for the active two-label pipeline and Scholar commands. The instructions below document the earlier four-class experiments.

# Experiment 2: three training participants

Training: P7, P69, P6. Validation: P34. Test: P8. This changes the participant split only; the compact model, default training parameters, and landmark processing stay the same. P6 is now training data and is no longer a held-out test for this experiment. The previously extracted P7/P69/P6 caches are reused. Only P7 currently supplies D1 training annotations.

P34/P8 were selected for annotation class coverage, not randomly: P34 has 1 B0, 8 D0, 7 D1 events; P8 has 4 B0, 7 D0, 2 D1 events. These are small numbers and selection should be disclosed in reporting. Unannotated time is treated as background under the same complete-annotation assumption as Experiment 1; the files alone cannot certify annotation exhaustiveness.

## Upload once

Upload the entire local **experiment02_data** folder directly into Scholar's **Scratch** location, alongside the existing **qwen_video_labeler** folder:

```text
Scratch/
├── qwen_video_labeler/
│   ├── videos/          # existing P7, P69, P6
│   ├── landmarks/       # existing caches; new ones go here too
│   ├── models/
│   └── runs/
└── experiment02_data/
    ├── videos/
    │   ├── P34/video1752911593.mp4
    │   └── P8/video1199632081.mp4
    └── annotations/
        ├── P34.eaf
        └── P8.eaf
```

No new files need uploading into Home: code arrives through Git. The original three EAFs remain in the Home project's `annotations` folder. Videos and EAF files are excluded from Git.

## Pull and configure

In the Scholar terminal:

```bash
cd ~/qwen_video_labeler
git pull --ff-only origin media_pipe
source .venv-mediapipe/bin/activate
python configure_scholar.py --experiment experiment02
```

Configuration reuses `scholar_paths.json` to find your existing Scratch project. It verifies all five video/EAF pairs and writes `dataset.scholar.experiment02.json`. The old `dataset.scholar.json` is preserved. The active `scholar_paths.json` now points to Experiment 2. A different upload location can be supplied using `--additions-dir /actual/path/experiment02_data`. Do not change active configurations while extraction or training jobs are queued.

The existing Scholar environment and downloaded pose model can be reused. Do not reinstall all dependencies or upgrade MediaPipe: new extraction must match the existing caches. The previously corrected PyTorch CUDA 12.6 installation remains applicable.

## Extract only the new recordings

Inside an allocated CPU VS Code session:

```bash
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
python -u scholar_run.py extract --recording P34 &&
python -u scholar_run.py extract --recording P8
```

Or submit separate CPU jobs instead of running directly in the interactive session:

```bash
sbatch run_extract.sbatch P34
sbatch run_extract.sbatch P8
```

Use one method, not both. Wait for `Saved` messages for both recordings. Do not re-extract P7, P69, or P6. Existing caches are protected from overwriting. Extraction does not resume mid-video after a timeout.

## Train

After both new caches exist, submit from the Home project:

```bash
sbatch run_mediapipe.sbatch experiment02
```

Use the returned job id to follow `mp-train-JOB_ID.out`. The batch script allocates its own GPU; your browser session can remain CPU-only. Training selects a checkpoint using P34 and never loads P8's landmarks or labels during training. Saved files appear under `qwen_video_labeler/runs/experiment02` in Scratch. Use a new run name if an attempt has already created that directory.

## Final test (after choosing settings)

Use P8 once decisions are fixed. From an allocated CPU session:

```bash
SCRATCH_PROJECT=$(python -c "import json; print(json.load(open('scholar_paths.json'))['scratch'])")
TEST_EAF=$(python -c "import json; p=json.load(open('scholar_paths.json')); r=json.load(open(p['manifest'])); print(next(x['eaf'] for x in r if x['id']=='P8'))")
python -m mp_pipeline.predict --cache "$SCRATCH_PROJECT/landmarks/P8.npz" --checkpoint "$SCRATCH_PROJECT/runs/experiment02/best.pt" --out-prefix "$SCRATCH_PROJECT/outputs_mp/P8_experiment02" --device cpu
python -m mp_pipeline.evaluate --segments "$SCRATCH_PROJECT/outputs_mp/P8_experiment02.segments.json" --eaf "$TEST_EAF" --annotations-complete --out "$SCRATCH_PROJECT/outputs_mp/P8_experiment02.metrics.json"
```

Experiment 1 and Experiment 2 use different test participants, so their test scores are not a controlled comparison of the effect of adding training videos. Preserve Experiment 1 as its own result. Use a shared, predefined held-out evaluation set for a controlled future comparison.
