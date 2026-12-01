"""On-task vs off-task evaluation of model window labels against human ELAN (.eaf) annotations.

Ground truth: any annotated interval is OFF_TASK, all unannotated time is ON_TASK. A model window [start, end)
is OFF_TASK if annotated time covers at least half of it (a tie counts as OFF_TASK), otherwise ON_TASK.
The model's ids are mapped A -> ON_TASK, B -> OFF_TASK (see configs/labels_binary.json). The model calls a window (or a
second) OFF_TASK when P(off) > --off-threshold (default 0.7); 0.5 reproduces the plain argmax (ties go to ON_TASK).

usage:
  python src/evaluate_binary.py --pair P07 testing/P07/P7.eaf outputs_binary/p07-video..._w10_s10.windows.jsonl \
                            --pair P69 testing/P69/P69.eaf outputs_binary/p69-video..._w10_s10.windows.jsonl
"""
import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from aggregate import build_timeline
from spans import DEFAULT_SPANS, hms, load_spans

LABELS = ["ON_TASK", "OFF_TASK"]
MODEL_TO_CLASS = {"A": "ON_TASK", "B": "OFF_TASK"}        # must match ids in configs/labels_binary.json
OFF_ID = "B"                                               # model id whose probability = P(off task)
SUBTYPES = ["B0", "D0", "D1", "OTHER"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=3, action="append", required=True, metavar=("NAME", "EAF", "WINDOWS_JSONL"))
    p.add_argument("--tier", default=None, help="only use this ELAN tier (default: all tiers pooled)")
    p.add_argument("--eaf-offset-sec", type=float, default=0.0,
                   help="added to every annotation time, if the .eaf and video timelines are offset")
    p.add_argument("--purity", type=float, default=0.8,
                   help="a window is 'pure' if one class covers at least this fraction of it")
    p.add_argument("--spans", default=DEFAULT_SPANS,
                   help="study-task spans (task_spans.csv); only windows inside a participant's span are scored")
    p.add_argument("--whole-video", action="store_true", help="ignore the span file and score every window")
    p.add_argument("--per-second", action="store_true",
                   help="also score on a 1 s timeline: each second gets the mean probability of the windows covering "
                        "it (aggregate.py's build_timeline, no smoothing) and is compared with the human label for "
                        "that second. Same ground truth for every window size and stride.")
    p.add_argument("--off-threshold", type=float, default=0.7,
                   help="call a window/second OFF_TASK when P(off) > this (0.5 = plain argmax). 0.7 was the best "
                        "off-task F1 on the validation set with 2 min of text context.")
    p.add_argument("--out-dir", default="eval_binary_out")
    return p.parse_args()


def load_eaf(path, tier, offset):
    root = ET.parse(path).getroot()
    slots = {t.get("TIME_SLOT_ID"): int(t.get("TIME_VALUE"))
             for t in root.iter("TIME_SLOT") if t.get("TIME_VALUE") is not None}
    rows, values, tiers, empty = [], Counter(), Counter(), 0
    for t in root.iter("TIER"):
        tid = t.get("TIER_ID")
        if tier and tid != tier:
            continue
        for ann in t.iter("ALIGNABLE_ANNOTATION"):
            s, e = slots.get(ann.get("TIME_SLOT_REF1")), slots.get(ann.get("TIME_SLOT_REF2"))
            if s is None or e is None:
                continue
            raw = (ann.findtext("ANNOTATION_VALUE") or "").strip()
            if not raw:
                empty += 1
                continue
            m = re.match(r"\s*([BD]\d)(?!\d)", raw.upper())
            sub = m.group(1) if m and m.group(1) in SUBTYPES else "OTHER"
            tiers[tid] += 1
            values[raw] += 1
            rows.append((s / 1000 + offset, e / 1000 + offset, sub))
    return rows, values, tiers, empty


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


def model_label(r, th):
    """OFF_TASK if the window's P(off) > th; falls back to the saved argmax if probabilities are missing."""
    p_off = (r.get("probs") or {}).get(OFF_ID)
    if p_off is None:
        return MODEL_TO_CLASS[r["pred"]]
    return "OFF_TASK" if p_off > th else "ON_TASK"


def join_windows(name, rows, jsonl_path, spans_by_p, whole, log, th):
    all_iv = [(s, e) for s, e, _ in rows]
    by_sub = {k: [(s, e) for s, e, sub in rows if sub == k] for k in SUBTYPES}
    recs = {}
    for line in open(jsonl_path):
        r = json.loads(line)
        recs[r["start"]] = r                      # dedupe on start time
    recs = restrict_to_span(name, recs, spans_by_p, whole, log)
    out = []
    for start in sorted(recs):
        r = recs[start]
        a, b = r["start"], r["end"]
        off = union_len(all_iv, a, b)
        on = max(0.0, (b - a) - off)
        sub_cov = {k: union_len(by_sub[k], a, b) for k in SUBTYPES}
        out.append({"participant": name, "start": a, "end": b, "dur": b - a,
                    "off_sec": off, "on_sec": on,
                    "true": "OFF_TASK" if off >= on else "ON_TASK",
                    "purity": max(on, off) / (b - a),
                    "subtype": max(SUBTYPES, key=lambda k: sub_cov[k]) if off > 0 else "",
                    "pred": model_label(r, th),
                    "p_off": (r.get("probs") or {}).get(OFF_ID, np.nan)})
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


def per_second(name, rows, jsonl_path, spans_by_p, whole, th):
    """One row per second covered by a scored window. The model's label for a second is OFF_TASK when the mean
    window P(off) over it is > th; with non-overlapping windows that is just the label of the window holding it.
    A second is OFF_TASK for the human if annotations cover at least half of it."""
    recs = {}
    for line in open(jsonl_path):
        r = json.loads(line)
        recs[r["start"]] = r
    wins = list(restrict_to_span(name, recs, spans_by_p, whole, []).values())
    if not wins:
        return pd.DataFrame()
    ids = list(MODEL_TO_CLASS)
    P, b0 = build_timeline(wins, ids, 1.0)
    covered = P.sum(axis=1) > 0                  # build_timeline leaves bins no window covered at all-zero
    all_iv = [(s, e) for s, e, _ in rows]
    out = []
    for i in np.flatnonzero(covered):
        t = b0 + i
        off = union_len(all_iv, t, t + 1)
        p_off = P[i, ids.index(OFF_ID)]
        out.append({"participant": name, "sec": t,
                    "true": "OFF_TASK" if off >= 0.5 else "ON_TASK",
                    "pred": "OFF_TASK" if p_off > th else "ON_TASK",
                    "p_off": p_off})
    return pd.DataFrame(out)


def per_second_summary(sec, out):
    out.append(f"\n{'=' * 8} PER-SECOND TIMELINE  ({len(sec)} seconds) {'=' * 8}")
    out.append("each second takes the mean probability of the windows covering it; human label = annotation covers "
               ">= half the second")
    rows = []
    for name, d in [("ALL", sec)] + list(sec.groupby("participant")):
        cm, report, acc, macro, kappa = metrics(d.true, d.pred)
        rows.append({"participant": name, "seconds": len(d),
                     "off_recall": report.loc["OFF_TASK", "recall"],
                     "off_precision": report.loc["OFF_TASK", "precision"],
                     "off_f1": report.loc["OFF_TASK", "f1"], "kappa": round(kappa, 3), "accuracy": round(acc, 3),
                     "human_off_min": round((d.true == "OFF_TASK").sum() / 60, 1),
                     "model_off_min": round((d.pred == "OFF_TASK").sum() / 60, 1)})
        if name == "ALL":
            out += ["confusion matrix in seconds (rows = human, cols = model):", cm.to_string(), ""]
    out.append(pd.DataFrame(rows).to_string(index=False))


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


def summary(title, d, out, extras=False):
    out.append(f"\n{'=' * 8} {title}  ({len(d)} windows) {'=' * 8}")
    cm, report, acc, macro, kappa = metrics(d.true, d.pred)
    base = d.true.value_counts(normalize=True).max()
    out += ["confusion matrix (rows = human, cols = model):", cm.to_string(), "", report.to_string(), "",
            f"accuracy {acc:.3f}   (always-predict-most-common baseline {base:.3f})",
            f"macro-F1 {macro:.3f}   Cohen's kappa {kappa:.3f}"]
    t = pd.DataFrame({"human_min": [d.on_sec.sum() / 60, d.off_sec.sum() / 60],
                      "model_min": [d.loc[d.pred == l, "dur"].sum() / 60 for l in LABELS]}, index=LABELS)
    t["diff_min"] = t.model_min - t.human_min
    out += ["", "total time (human uses exact covered seconds, model uses whole windows):", t.round(1).to_string()]
    if extras:
        off = d[d.true == "OFF_TASK"]
        if len(off):
            r = off.groupby("subtype").apply(
                lambda g: pd.Series({"windows": len(g), "model_caught": (g.pred == "OFF_TASK").mean()}))
            out += ["", "off-task windows by dominant human code, and how often the model said OFF_TASK:",
                    r.round(3).to_string()]
        if d.p_off.notna().all():
            rows = []
            for th in np.arange(0.1, 0.91, 0.1):
                pr = np.where(d.p_off >= th, "OFF_TASK", "ON_TASK")
                tp = ((pr == "OFF_TASK") & (d.true == "OFF_TASK")).sum()
                fp = ((pr == "OFF_TASK") & (d.true == "ON_TASK")).sum()
                fn = ((pr == "ON_TASK") & (d.true == "OFF_TASK")).sum()
                p_ = tp / (tp + fp) if tp + fp else np.nan
                r_ = tp / (tp + fn) if tp + fn else np.nan
                rows.append({"threshold": round(th, 1), "precision": p_, "recall": r_,
                             "f1": 2 * p_ * r_ / (p_ + r_) if p_ == p_ and r_ == r_ and p_ + r_ else np.nan})
            out += ["", "OFF_TASK precision/recall if you call a window off-task when P(off) >= threshold "
                        "(0.5 is roughly the plain argmax):", pd.DataFrame(rows).round(3).to_string(index=False)]
    return cm


def main():
    a = parse_args()
    out, frames, sec_frames = [], [], []
    spans_by_p = {} if a.whole_video else load_spans(a.spans)[0]
    out.append(f"model calls OFF_TASK when P(off) > {a.off_threshold:g}")
    for name, eaf, jsonl in a.pair:
        rows, values, tiers, empty = load_eaf(eaf, a.tier, a.eaf_offset_sec)
        out.append(f"{name}: {len(rows)} annotations (all counted as OFF_TASK) from tiers {dict(tiers)}")
        out.append(f"  annotation values seen: {dict(values)}")
        if len(tiers) > 1:
            out.append(f"  WARNING: several tiers pooled ({list(tiers)}); use --tier to pick one")
        if empty:
            out.append(f"  WARNING: {empty} annotations had empty text and were skipped")
        if not rows:
            out.append("  WARNING: no usable annotations found")
        frames.append(join_windows(name, rows, jsonl, spans_by_p, a.whole_video, out, a.off_threshold))
        if a.per_second:
            sec_frames.append(per_second(name, rows, jsonl, spans_by_p, a.whole_video, a.off_threshold))
    data = pd.concat(frames, ignore_index=True)

    Path(a.out_dir).mkdir(exist_ok=True)
    data.to_csv(Path(a.out_dir) / "windows_joined.csv", index=False)

    cm = summary("ALL PARTICIPANTS", data, out, extras=True)
    for name, d in data.groupby("participant"):
        summary(name, d, out)
    pure = data[data.purity >= a.purity]
    if len(pure):
        summary(f"PURE WINDOWS ONLY (one class covers >= {a.purity:.0%})", pure, out)
    if a.per_second:
        sec = pd.concat(sec_frames, ignore_index=True)
        sec.to_csv(Path(a.out_dir) / "seconds_joined.csv", index=False)
        per_second_summary(sec, out)

    text = "\n".join(out)
    (Path(a.out_dir) / "metrics.txt").write_text(text)
    print(text)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        norm = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(2)); ax.set_xticklabels(LABELS)
        ax.set_yticks(range(2)); ax.set_yticklabels(LABELS)
        ax.set_xlabel("model"); ax.set_ylabel("human"); ax.set_title("On vs off task (row-normalised, counts shown)")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm.iloc[i, j]), ha="center", va="center",
                        color="white" if norm.iloc[i, j] > 0.5 else "black")
        fig.tight_layout()
        fig.savefig(Path(a.out_dir) / "confusion_matrix.png", dpi=200)
    except ImportError:
        print("\n(matplotlib not installed: skipped confusion_matrix.png)")


if __name__ == "__main__":
    main()
