"""Compare model window labels against human ELAN (.eaf) annotations.

For every model window [start, end) the ground truth is the label (B0 / D0 / D1 / NONE) covering the
most seconds of that window. Unannotated time counts as NONE. Prints and saves a confusion matrix,
per-label precision / recall / F1, accuracy, macro-F1, Cohen's kappa, and predicted-vs-true minutes.

usage:
  python src/evaluate.py --pair P07 testing/P07/P7.eaf outputs/p07-video1914949190_w10_s10.windows.jsonl \
                     --pair P06 testing/P06/P6.eaf outputs/<p06>_w10_s10.windows.jsonl \
                     --pair P69 testing/P69/P69.eaf outputs/<p69>_w10_s10.windows.jsonl
"""
import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from spans import DEFAULT_SPANS, hms, load_spans

LABELS = ["B0", "D0", "D1", "NONE"]                       # tie-break order for the majority vote
CODED = ["B0", "D0", "D1"]
MODEL_TO_CODE = {"A": "B0", "B": "D0", "C": "D1", "D": "NONE"}   # must match the ids in configs/labels.json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=3, action="append", required=True, metavar=("NAME", "EAF", "WINDOWS_JSONL"))
    p.add_argument("--tier", default=None, help="only use this ELAN tier (default: all tiers pooled)")
    p.add_argument("--eaf-offset-sec", type=float, default=0.0,
                   help="added to every annotation time, if the .eaf and video timelines are offset")
    p.add_argument("--purity", type=float, default=0.8,
                   help="a window is 'pure' if one label covers at least this fraction of it")
    p.add_argument("--spans", default=DEFAULT_SPANS,
                   help="study-task spans (task_spans.csv); only windows inside a participant's span are scored")
    p.add_argument("--whole-video", action="store_true", help="ignore the span file and score every window")
    p.add_argument("--out-dir", default="eval_out")
    return p.parse_args()


def load_eaf(path, tier, offset):
    root = ET.parse(path).getroot()
    slots = {t.get("TIME_SLOT_ID"): int(t.get("TIME_VALUE"))
             for t in root.iter("TIME_SLOT") if t.get("TIME_VALUE") is not None}
    rows, unknown, tiers = [], Counter(), Counter()
    for t in root.iter("TIER"):
        tid = t.get("TIER_ID")
        if tier and tid != tier:
            continue
        for ann in t.iter("ALIGNABLE_ANNOTATION"):
            s, e = slots.get(ann.get("TIME_SLOT_REF1")), slots.get(ann.get("TIME_SLOT_REF2"))
            if s is None or e is None:
                continue
            raw = (ann.findtext("ANNOTATION_VALUE") or "").strip()
            m = re.match(r"\s*([BD]\d)(?!\d)", raw.upper())
            code = m.group(1) if m else None
            if code in CODED:
                tiers[tid] += 1
                rows.append((s / 1000 + offset, e / 1000 + offset, code))
            elif raw:
                unknown[raw] += 1
    return rows, unknown, tiers


def union_len(ivs, a, b):
    segs = sorted((max(s, a), min(e, b)) for s, e in ivs if e > a and s < b)
    total, cs, ce = 0.0, None, None
    for s, e in segs:
        if ce is None or s > ce:
            if ce is not None:
                total += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if ce is not None:
        total += ce - cs
    return total


def join_windows(name, eaf_rows, jsonl_path, spans_by_p, whole, log):
    by_label = {l: [(s, e) for s, e, lab in eaf_rows if lab == l] for l in CODED}
    all_iv = [(s, e) for s, e, _ in eaf_rows]
    recs = {}
    for line in open(jsonl_path):
        r = json.loads(line)
        recs[r["start"]] = r                       # dedupe on start time
    recs = restrict_to_span(name, recs, spans_by_p, whole, log)
    out = []
    for start in sorted(recs):
        r = recs[start]
        a, b = r["start"], r["end"]
        cov = {l: union_len(by_label[l], a, b) for l in CODED}
        cov["NONE"] = max(0.0, (b - a) - union_len(all_iv, a, b))
        true = max(LABELS, key=lambda l: cov[l])
        out.append({"participant": name, "start": a, "end": b, "dur": b - a,
                    "true": true, "purity": cov[true] / (b - a),
                    **{f"cov_{l}": cov[l] for l in LABELS},
                    "pred": MODEL_TO_CODE[r["pred"]]})
    return pd.DataFrame(out)


def restrict_to_span(name, recs, spans_by_p, whole, out):
    """Keep the windows inside the participant's study-task span; note what was scored in the report."""
    span = None if whole else spans_by_p.get(name)
    if span is None:
        if not whole:
            out.append(f"  WARNING: no entry for {name} in the span file; scoring the whole video")
        out.append(f"  scoring all {len(recs)} windows (whole video)")
        return recs
    s, e = span
    kept = {k: r for k, r in recs.items() if r["start"] >= s - 1e-6 and r["end"] <= e + 1e-6}
    out.append(f"  scoring task span {hms(s)}-{hms(e)}: {len(kept)} windows "
               f"({len(recs) - len(kept)} outside the span dropped)")
    if not kept:
        out.append("  WARNING: no windows inside the task span")
    return kept


def metrics(y_true, y_pred):
    cm = (pd.crosstab(pd.Series(list(y_true), name="true"), pd.Series(list(y_pred), name="pred"))
          .reindex(index=LABELS, columns=LABELS, fill_value=0))
    tp = pd.Series({l: cm.loc[l, l] for l in LABELS}, dtype=float)
    fp, fn = cm.sum(axis=0) - tp, cm.sum(axis=1) - tp
    prec = tp / (tp + fp).replace(0, np.nan)
    rec = tp / (tp + fn).replace(0, np.nan)
    f1 = 2 * prec * rec / (prec + rec)
    n = cm.values.sum()
    acc = tp.sum() / n
    pe = (cm.sum(axis=1) * cm.sum(axis=0)).sum() / n**2
    kappa = (acc - pe) / (1 - pe) if pe < 1 else float("nan")
    report = pd.DataFrame({"precision": prec, "recall": rec, "f1": f1, "support": cm.sum(axis=1)})
    return cm, report.round(3), acc, f1.mean(), kappa


def summary(title, d, out):
    out.append(f"\n{'=' * 8} {title}  ({len(d)} windows) {'=' * 8}")
    cm, report, acc, macro, kappa = metrics(d.true, d.pred)
    base = d.true.value_counts(normalize=True).max()
    out += ["confusion matrix (rows = human, cols = model):", cm.to_string(), "", report.to_string(), "",
            f"accuracy {acc:.3f}   (always-predict-most-common baseline {base:.3f})",
            f"macro-F1 {macro:.3f}   Cohen's kappa {kappa:.3f}"]
    t = pd.DataFrame({"human_min": [d[f"cov_{l}"].sum() / 60 for l in LABELS],
                      "model_min": [d.loc[d.pred == l, "dur"].sum() / 60 for l in LABELS]}, index=LABELS)
    t["diff_min"] = t.model_min - t.human_min
    out += ["", "total time per label (human uses exact covered seconds, model uses whole windows):", t.round(1).to_string()]
    return cm


def main():
    a = parse_args()
    out, frames = [], []
    spans_by_p = {} if a.whole_video else load_spans(a.spans)[0]
    for name, eaf, jsonl in a.pair:
        rows, unknown, tiers = load_eaf(eaf, a.tier, a.eaf_offset_sec)
        out.append(f"{name}: {len(rows)} annotations from tiers {dict(tiers)}")
        if len(tiers) > 1:
            out.append(f"  WARNING: several tiers pooled ({list(tiers)}); use --tier to pick one")
        if unknown:
            out.append(f"  WARNING: annotation values not recognized as B0/D0/D1, treated as unlabeled: {dict(unknown)}")
        if not rows:
            out.append("  WARNING: no usable annotations found")
        frames.append(join_windows(name, rows, jsonl, spans_by_p, a.whole_video, out))
    data = pd.concat(frames, ignore_index=True)

    Path(a.out_dir).mkdir(exist_ok=True)
    data.to_csv(Path(a.out_dir) / "windows_joined.csv", index=False)

    cm = summary("ALL PARTICIPANTS", data, out)
    for name, d in data.groupby("participant"):
        summary(name, d, out)
    pure = data[data.purity >= a.purity]
    if len(pure):
        summary(f"PURE WINDOWS ONLY (one label covers >= {a.purity:.0%})", pure, out)

    text = "\n".join(out)
    print(text)
    (Path(a.out_dir) / "metrics.txt").write_text(text)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        norm = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(norm.fillna(0).values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(4)); ax.set_xticklabels(LABELS)
        ax.set_yticks(range(4)); ax.set_yticklabels(LABELS)
        ax.set_xlabel("model"); ax.set_ylabel("human"); ax.set_title("Confusion matrix (row-normalised, counts shown)")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, int(cm.iloc[i, j]), ha="center", va="center",
                        color="white" if norm.fillna(0).iloc[i, j] > 0.5 else "black")
        fig.tight_layout()
        fig.savefig(Path(a.out_dir) / "confusion_matrix.png", dpi=200)
    except ImportError:
        print("\n(matplotlib not installed: skipped confusion_matrix.png)")


if __name__ == "__main__":
    main()
