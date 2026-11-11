import json
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

LABELS = ['off_task', 'on_task']
IDS = LABELS.copy()
LABEL_MAP = {'B0': 0, 'D0': 0, 'D1': 0, 'None': 1, 'off_task': 0, 'on_task': 1}
VERSION = 1


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def manifest(path):
    path = Path(path).resolve()
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('Manifest must be a nonempty list.')
    participants, videos, ids = {}, set(), set()
    for row in rows:
        for key in ['id', 'participant', 'video', 'eaf', 'split', 'annotations_complete']:
            if key not in row:
                raise ValueError(f'Missing {key} in manifest entry')
        if row['split'] not in ['train', 'val', 'test']:
            raise ValueError('split must be train, val, or test')
        if row['annotations_complete'] is not True:
            raise ValueError('Explicit annotations_complete=true is required before treating gaps as on_task.')
        if not row['id'] or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in row['id']):
            raise ValueError('Use a simple alphanumeric id with underscores or hyphens.')
        if row['id'] in ids:
            raise ValueError('Duplicate recording id')
        ids.add(row['id'])
        for key in ['video', 'eaf']:
            row[key] = str((path.parent / row[key]).resolve())
        if row['video'] in videos:
            raise ValueError('Same video listed twice')
        videos.add(row['video'])
        old = participants.setdefault(row['participant'], row['split'])
        if old != row['split']:
            raise ValueError(f'Participant leakage: {row["participant"]}')
    return rows


def annotations(path, duration, tier='default', video=None):
    root = ET.parse(path).getroot()
    media = root.findall('./HEADER/MEDIA_DESCRIPTOR')
    if any(float(m.get('TIME_ORIGIN', '0')) != 0 for m in media):
        raise ValueError('Nonzero EAF media time origin needs explicit alignment.')
    if video and media:
        from urllib.parse import unquote
        names = [Path(unquote(m.get('MEDIA_URL', ''))).name for m in media]
        if Path(video).name not in names:
            raise ValueError(f'EAF references {names}, not {Path(video).name}')
    times = {t.get('TIME_SLOT_ID'): float(t.get('TIME_VALUE')) / 1000
             for t in root.findall('./TIME_ORDER/TIME_SLOT') if t.get('TIME_VALUE') is not None}
    tiers = [t for t in root.findall('TIER') if t.get('TIER_ID') == tier]
    if len(tiers) != 1:
        raise ValueError(f'Expected exactly one annotation tier named {tier!r}')
    if tiers[0].findall('.//REF_ANNOTATION'):
        raise ValueError('Reference annotations unsupported; export a time-aligned tier.')
    events = []
    for a in tiers[0].findall('.//ALIGNABLE_ANNOTATION'):
        label = (a.findtext('ANNOTATION_VALUE') or '').strip()
        if label not in LABEL_MAP:
            raise ValueError(f'Unknown label {label!r}; expected {list(LABEL_MAP)}')
        s, e = times[a.get('TIME_SLOT_REF1')], times[a.get('TIME_SLOT_REF2')]
        if not 0 <= s < e <= duration + 0.001:
            raise ValueError(f'Annotation outside recording: {s}, {e}; duration={duration}')
        events.append((s, min(e, duration), LABEL_MAP[label]))
    events.sort()
    if any(a[1] > b[0] for a, b in zip(events, events[1:])):
        raise ValueError('Overlapping annotations cannot be assigned a single ground-truth class.')
    # Adjacent original categories form one continuous binary event.
    merged = []
    for s, e, label in events:
        if merged and merged[-1][1] == s and merged[-1][2] == label:
            merged[-1] = (merged[-1][0], e, label)
        else:
            merged.append((s, e, label))
    return merged


def coverage(events, start, end):
    y = np.zeros(len(LABELS), dtype=np.float32)
    y[1] = end - start
    for s, e, label in events:
        amount = max(0, min(e, end) - max(s, start))
        y[1] -= amount
        y[label] += amount
    return np.maximum(y, 0) / (end - start)


def load_cache(path):
    with np.load(path, allow_pickle=False) as f:
        pose, times = f['pose'].copy(), f['timestamps'].copy()
        meta = json.loads(str(f['metadata']))
    if meta['version'] != VERSION or pose.shape != (len(times), 33, 5):
        raise ValueError('Unsupported landmark cache schema')
    if len(times) == 0 or not np.all(np.diff(times) > 0) or not np.isfinite(pose).all():
        raise ValueError('Invalid landmark timestamps or coordinates')
    if not 0 <= times[0] < meta['duration'] or times[-1] >= meta['duration']:
        raise ValueError('Landmark timestamps outside duration')
    return pose, times, meta


def features(pose):
    """Per-frame centering/scaling; retain confidence and explicit detection masks."""
    x = pose.astype(np.float32).copy()
    valid = x[:, :, 4] > 0
    weights = valid.astype(np.float32)
    center = (x[:, :, :3] * weights[:, :, None]).sum(1) / weights.sum(1).clip(1)[:, None]
    xyz = (x[:, :, :3] - center[:, None]) * weights[:, :, None]
    scale = np.sqrt((xyz ** 2).sum((1, 2)) / weights.sum(1).clip(1)).clip(0.001)
    x[:, :, :3] = xyz / scale[:, None, None]
    return x.transpose(2, 0, 1)  # channels, time, joints


def windows(pose, times, duration, window, stride, fps, transform=features):
    if min(window, stride, fps) <= 0 or stride > window:
        raise ValueError('Require positive settings and stride <= window (no coverage gaps).')
    length = round(window * fps)
    if length < 2:
        raise ValueError('A window must have at least two samples.')
    for start in np.arange(0, duration, stride):
        end = min(start + window, duration)
        grid = start + np.arange(length) / fps
        idx = np.searchsorted(times, grid)
        right = np.minimum(idx, len(times) - 1)
        left = np.maximum(idx - 1, 0)
        idx = np.where(abs(times[left] - grid) <= abs(times[right] - grid), left, right)
        out = pose[idx].copy()
        out[(grid >= end) | (abs(times[idx] - grid) > 0.75 / fps)] = 0
        yield float(start), float(end), transform(out)
