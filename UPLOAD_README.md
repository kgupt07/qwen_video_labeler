> **Binary branch:** Follow [BINARY.md](BINARY.md) for the active two-label pipeline and Scholar commands. The instructions below document the earlier four-class experiments.

# Scholar upload: two folders

Upload the `qwen_video_labeler` folder inside **HOME_UPLOAD** into your Scholar Home Directory. Upload the `qwen_video_labeler` folder inside **SCRATCH_UPLOAD** into Scholar Scratch. Do not upload the outer HOME_UPLOAD/SCRATCH_UPLOAD wrappers themselves unless you intentionally adjust paths.

Home contains code, EAF annotations, and setup scripts. Scratch contains the three videos and initially empty models, landmarks, runs, and outputs_mp directories. Keep the original laptop files as backups; Scratch is temporary storage.

## Configure actual remote paths

Open the uploaded Home project in VS Code, then use its terminal:

```bash
cd ~/qwen_video_labeler
python3 configure_scholar.py
```

This uses Scholar's `RCAC_SCRATCH` environment variable. If it is unavailable, use the path copied from the gateway:

```bash
python3 configure_scholar.py --scratch-project /actual/scratch/path/qwen_video_labeler
```

The script verifies the three video/EAF pairs and generates `dataset.scholar.json` and `scholar_paths.json`. No Mac absolute paths are used. It records the confirmed assumption that unannotated intervals are background. P7 is training, P69 validation, and P6 test. Neither held-out recording has D1 examples, so this split cannot establish held-out D1 recall.

## Python environment

Use a Scholar Python 3.12 installation/module. If `python3.12` is unavailable, select the appropriate Python module before running these commands; do not copy the Mac virtual environment.

```bash
python3.12 -m venv .venv-mediapipe
source .venv-mediapipe/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-mediapipe.txt
python -m pip install -r requirements-scholar.txt
python -c "import mediapipe, cv2, torch; print('Imports OK'); print('CUDA available:', torch.cuda.is_available())"
python -m pip check
python -m unittest discover -s tests -v
```

CUDA availability must be checked inside a GPU allocation, not a CPU session. The Scholar requirements select PyTorch 2.10.0 with CUDA 12.6 for V100 compatibility; the default CUDA 13 build does not support V100. The package ranges have been tested locally on macOS; the Linux installation must be verified separately.

## Pose model asset

Download the **Pose Landmarker Full** `.task` model from Google's official model page:
https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models

Save it in the Scratch project as `models/pose_landmarker_full.task`. The model asset is not included in this upload bundle.

## Extract and train

From the Home project folder, submit CPU extraction jobs:

```bash
sbatch run_extract.sbatch P7
sbatch run_extract.sbatch P69
sbatch run_extract.sbatch P6
```

Each job requests four CPU cores, 16 GB RAM, and four hours. They can be scheduled independently. Four hours is an initial allocation, not a benchmark; adjust QOS/time if needed. Extraction is not resumable mid-video, so interrupted jobs need restarting. Outputs appear in the Scratch landmark folder. Existing complete caches are not overwritten.

After all three jobs succeed:

```bash
sbatch run_mediapipe.sbatch experiment01
```

Training requests one GPU, four CPU cores, 16 GB RAM, and four hours. Use a fresh experiment name for each run. The launcher reads the configured Scratch path and writes the checkpoint there. Model selection uses validation only.

If already inside an allocated interactive compute session, avoid requesting a second allocation: activate the environment and run `python scholar_run.py extract --recording P7` on CPU or `python scholar_run.py train --run-name experiment01 --device cuda` on GPU directly. Do not run full extraction/training on a shared login node.

## Evaluate

After training, substitute the actual Scratch project path below:

```bash
python -m mp_pipeline.predict --cache /actual/scratch/path/qwen_video_labeler/landmarks/P6.npz --checkpoint /actual/scratch/path/qwen_video_labeler/runs/experiment01/best.pt --out-prefix /actual/scratch/path/qwen_video_labeler/outputs_mp/P6
python -m mp_pipeline.evaluate --segments /actual/scratch/path/qwen_video_labeler/outputs_mp/P6.segments.json --eaf annotations/P6.eaf --annotations-complete --out /actual/scratch/path/qwen_video_labeler/outputs_mp/P6.metrics.json
```

Copy valuable results/checkpoints to backed-up storage after the run. See MEDIAPIPE.md for model and evaluation details; use this file's Scholar launcher commands instead of the older generic examples.
