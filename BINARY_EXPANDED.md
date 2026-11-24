# Expanded binary training experiment

Adds six participants to the original three, keeping P34 validation and P8 test unchanged.
No existing annotations were edited or fabricated. Selection was based on available
matching recordings, valid annotations, and coverage of original behavior categories,
not model performance. This is a purposive addition, not a random participant sample.
P32 was excluded because it has already been used in earlier evaluation work.
P1 was excluded from consideration due to a composite annotation label the current
parser does not support. Existing complete-annotation assumptions still apply.

| Participant | B0 events | D0 events | D1 events | Off-task minutes |
|---|---:|---:|---:|---:|
| P20 | 2 | 9 | 0 | 47.0 |
| P21 | 1 | 26 | 2 | 9.9 |
| P24 | 0 | 0 | 16 | 11.5 |
| P25 | 1 | 17 | 3 | 44.6 |
| P60 | 5 | 4 | 1 | 11.4 |
| P65 | 22 | 2 | 0 | 30.5 |

P20/P25 supply longer digital-distraction intervals; P21 supplies many shorter
ones. P24 adds 16 non-digital-distraction episodes. P60 covers all three original
categories; P65 supplies many breaks. These are behavior categories already in
the human annotations, all collapsed to off_task during training.

Verified: EAF media filenames match, timestamps are within video duration,
annotations are non-overlapping and supported by the parser, extracted ZIP members
pass CRC checks, and frames decode at 10%, 50%, and 90% of each recording. Sample
inspection is not exhaustive landmark or annotation QA. P20 samples include an
empty chair and another person near the end; the single-pose extractor can select
another visible person, so quality diagnostics should be reviewed after extraction.
No claimed improvement is implied by selection. Hashes and statistics are in
binary_expanded_selection.json.

## Upload the prepared folder once

Upload local `Scholar Upload/binary_expanded_data` to Scholar Scratch alongside
`qwen_video_labeler` and `experiment02_data`. Preserve this layout:

```
Scratch/
  qwen_video_labeler/       # existing caches and outputs
  experiment02_data/       # existing P34/P8 upload
  binary_expanded_data/
    videos/P20/...
    videos/P21/...
    videos/P24/...
    videos/P25/...
    videos/P60/...
    videos/P65/...
    annotations/           # six matching .eaf files
```

Videos and annotations are local upload files, not included in Git.

## Configure, extract only additions, then train

```bash
cd ~/qwen_video_labeler
git pull --ff-only origin media_pipe_binary
source .venv-mediapipe/bin/activate
python configure_scholar.py --experiment binary_expanded
python submit_expanded_rf.py rf_expanded_experiment03
```

The submitter schedules a CPU extraction job for each new participant whose cache
is absent, then schedules the same 5s/10s shoulder-based forests with an `afterok`
dependency on all submitted extraction jobs. Existing five caches must be present.
No GPU is needed. Do not change the active configuration while these jobs are
queued or running. If extraction fails, the training job will not run; inspect
`mp-extract-JOB_ID.out` before retrying. Submission receipts prevent accidental
resubmission with the same run name. A partial submission can leave jobs queued;
inspect the receipt and queue before submitting another run.

Training output: `rf-train-JOB_ID.out`. The comparison is saved in Scratch
`qwen_video_labeler/runs/rf_expanded_experiment03/comparison.json`.
Training expands to P7/P69/P6/P20/P21/P24/P25/P60/P65. Validation remains P34;
P8 is not loaded by training. Classifier hyperparameters and selection objective
are unchanged, so compare baseline and selected-threshold scores to the previous
shoulder-based forest. P34 has already informed development; its scores are not a
fresh unbiased test estimate. Existing manifests and result folders are preserved.


## Recorded experiment results

See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for the consolidated run history, recovered results, and outstanding records.

Run `rf_expanded_experiment03` was submitted as job 487607. As of the November 24 review, its final status and metrics have not been supplied; the later expanded ST-GCN results do not establish this RF run’s outcome.
