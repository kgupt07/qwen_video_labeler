"""Turn per-window probabilities into labeled segments on the full-video timeline. CPU only."""
import argparse
import csv
import json
from pathlib import Path
import math

import numpy as np


def hms(t):
    t = int(round(t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--windows", required=True, help="*.windows.jsonl from label_video.py")
    p.add_argument("--labels", default=str(Path(__file__).resolve().parent.parent / "configs" / "labels.json"))
    p.add_argument("--out-prefix", default=None, help="defaults to the windows path minus .windows.jsonl")
    p.add_argument("--bin-sec", type=float, default=1.0)
    p.add_argument("--smooth-sec", type=float, default=0.0, help="moving-average width over probabilities (0 = off)")
    p.add_argument("--min-segment-sec", type=float, default=0.0, help="absorb segments shorter than this")
    return p.parse_args()


def build_timeline(wins, ids, bin_sec):
    """Per-bin mean probabilities. The timeline starts at the first window (a task-span run starts after 0),
    so unlabeled lead-in time does not become a segment. Returns (P, offset_bins)."""
    b0 = int(min(w["start"] for w in wins) // bin_sec)
    n = math.ceil(max(w["end"] for w in wins) / bin_sec) - b0
    acc, cnt = np.zeros((n, len(ids))), np.zeros(n)
    for w in wins:
        i0, i1 = int(w["start"] // bin_sec) - b0, min(math.ceil(w["end"] / bin_sec) - b0, n)
        acc[i0:i1] += [w["probs"][i] for i in ids]
        cnt[i0:i1] += 1
    cnt[cnt == 0] = 1  # bins no window covered stay all-zero
    return acc / cnt[:, None], b0


def smooth(P, k):
    if k <= 1:
        return P
    pad = k // 2
    Pp = np.pad(P, ((pad, k - 1 - pad), (0, 0)), mode="edge")
    kern = np.ones(k) / k
    return np.stack([np.convolve(Pp[:, j], kern, mode="valid") for j in range(P.shape[1])], axis=1)


def to_segments(P):
    lab = P.argmax(1)
    segs = []  # [label_idx, start_bin, end_bin)
    for i, l in enumerate(lab):
        if segs and segs[-1][0] == l:
            segs[-1][2] = i + 1
        else:
            segs.append([int(l), i, i + 1])
    return segs


def absorb_short(segs, P, min_bins):
    while len(segs) > 1:
        k = min(range(len(segs)), key=lambda i: segs[i][2] - segs[i][1])
        if segs[k][2] - segs[k][1] >= min_bins:
            break
        l, s, e = segs[k]
        mean = P[s:e].mean(0)
        nbrs = [j for j in (k - 1, k + 1) if 0 <= j < len(segs)]
        j = max(nbrs, key=lambda j: mean[segs[j][0]])  # neighbour label the segment itself favours most
        segs[j][1], segs[j][2] = min(segs[j][1], s), max(segs[j][2], e)
        del segs[k]
        merged = []  # re-merge adjacent segments that now share a label
        for sg in segs:
            if merged and merged[-1][0] == sg[0]:
                merged[-1][2] = sg[2]
            else:
                merged.append(sg)
        segs = merged
    return segs


def main():
    a = parse_args()
    labels = json.load(open(a.labels))
    ids, names = [l["id"] for l in labels], {l["id"]: l["name"] for l in labels}
    wins = [json.loads(l) for l in open(a.windows)]

    P, b0 = build_timeline(wins, ids, a.bin_sec)
    P = smooth(P, max(1, round(a.smooth_sec / a.bin_sec)))
    segs = to_segments(P)
    if a.min_segment_sec > 0:
        segs = absorb_short(segs, P, math.ceil(a.min_segment_sec / a.bin_sec))

    rows = []
    for l, s, e in segs:
        t0, t1 = (s + b0) * a.bin_sec, (e + b0) * a.bin_sec   # back on the video timeline
        rows.append({
            "start_sec": t0, "end_sec": t1,
            "start": hms(t0), "end": hms(t1),
            "label_id": ids[l], "label": names[ids[l]],
            "mean_prob": round(float(P[s:e, l].mean()), 4),
        })

    prefix = a.out_prefix or a.windows.replace(".windows.jsonl", "")
    with open(prefix + ".segments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(prefix + ".segments.json", "w"), indent=2)
    print(f"{len(rows)} segments -> {prefix}.segments.csv")


if __name__ == "__main__":
    main()

