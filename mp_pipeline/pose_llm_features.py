"""Label-free, chronological summaries of existing MediaPipe pose caches."""
import numpy as np

SCHEMA = 'pose-llm-shoulder-xy-v1'
JOINTS = {'nose': 0, 'left_shoulder': 11, 'right_shoulder': 12,
          'left_elbow': 13, 'right_elbow': 14, 'left_wrist': 15, 'right_wrist': 16}

SYSTEM_PROMPT = """You classify observed student study-session behavior using only numeric
body-pose summaries. You do not see video, objects, audio, screen content or human labels.
A = off_task: a break, digital distraction, or non-digital distraction.
B = on_task: study activity/background without an annotated break or distraction.
Infer the best label for the majority of the CURRENT window, not the student's mental state.
Features are chronological 2-second bins. Positions are image-plane x/y relative to the
shoulder midpoint, divided by image-plane shoulder distance; x increases right and y down.
These are approximate image-coordinate ratios, not meters or camera-calibrated geometry.
Speed is change in that relative position per second, not absolute body motion.
valid_fraction and reference_fraction are proportions from 0 to 1. null means unavailable,
not zero movement. Low visibility alone does not establish a break or off-task behavior.
Head/wrist movements can occur during study as well as distraction. Nose position is not
measured gaze. Do not invent phone use, reading, or other object-specific evidence.
Return exactly one letter: A or B. Do not output an explanation."""


def mean_or_none(values):
    if not len(values):
        return None
    result = np.mean(values, axis=0)
    return np.round(result, 4).tolist()


def summarize(raw, fps, duration):
    """raw is an untransformed resampled window; exclude padded tail frames."""
    count = int(np.count_nonzero(np.arange(len(raw)) / fps < duration - 1e-9))
    pose = raw[:count]
    valid = pose[:, :, 4] > 0
    center = (pose[:, 11, :2] + pose[:, 12, :2]) / 2
    width = np.linalg.norm(pose[:, 11, :2] - pose[:, 12, :2], axis=1)
    reference = valid[:, 11] & valid[:, 12] & (width >= .001)
    xy = (pose[:, :, :2] - center[:, None]) / np.maximum(width, .001)[:, None, None]
    bins = []
    for start in np.arange(0., duration, 2.):
        end = min(start + 2., duration)
        select = (np.arange(count) / fps >= start) & (np.arange(count) / fps < end)
        v, ref, coords = valid[select], reference[select], xy[select]
        item = dict(relative_start_sec=float(start), relative_end_sec=float(end),
                    reference_fraction=round(float(ref.mean()), 4) if len(ref) else 0.,
                    valid_fraction={name: round(float(v[:, j].mean()), 4) if len(v) else 0.
                                    for name, j in JOINTS.items()}, posture={})
        for name in ['nose', 'left_wrist', 'right_wrist']:
            j = JOINTS[name]
            usable = v[:, j] & ref
            pairs = usable[1:] & usable[:-1]
            speed = np.linalg.norm(np.diff(coords[:, j], axis=0), axis=1) * fps
            item['posture'][name] = dict(
                mean_xy=mean_or_none(coords[usable, j]),
                mean_speed=mean_or_none(speed[pairs]))
        bins.append(item)
    return dict(schema=SCHEMA, duration_sec=float(duration), bins=bins)


def messages(features):
    import json
    return [dict(role='system', content=SYSTEM_PROMPT),
            dict(role='user', content='Classify this current window.\n' +
                 json.dumps(features, separators=(',', ':'), allow_nan=False))]
