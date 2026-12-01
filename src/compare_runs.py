"""Compare several per-second evaluation runs on the same seconds (CPU only).

Reads seconds_joined.csv from each eval folder (written by evaluate_binary.py --per-second) and reports, per run:
  - average precision (AP) of P(off): how well the scores rank off-task seconds above on-task ones, no cutoff needed
  - kappa at cutoffs 0.5 / 0.6 / 0.7, plus off-task recall, precision and model off-task minutes at 0.7
  - the same per participant
  - a paired bootstrap of the difference from a reference run: 5-minute chunks per participant are resampled with
    replacement (the same chunks for both runs), so the range reflects how much the gap could be luck

usage:
  python src/compare_runs.py --run A eval_binary_validation_w20_persec --run B eval_binary_validation_w20_ctx120_persec \
                         --run C eval_binary_validation_w20_v2_persec --ref A --out results/compare_v2.txt
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFFS = [0.5, 0.6, 0.7]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs=2, action="append", required=True, metavar=("NAME", "EVAL_DIR"))
    p.add_argument("--ref", default=None, help="run to compare the others against (default: the first)")
    p.add_argument("--chunk-sec", type=int, default=300)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="also write the report to this file")
    return p.parse_args()


def avg_precision(y, s):
    if y.sum() == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    hits = np.cumsum(y)
    prec = hits / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def kappa_from(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def counts(y, s, th):
    pred = s > th
    return (np.sum(pred & y), np.sum(pred & ~y), np.sum(~pred & y), np.sum(~pred & ~y))


def metrics(y, s):
    out = {"AP": avg_precision(y, s)}
    for th in CUTOFFS:
        out[f"kappa@{th}"] = kappa_from(*counts(y, s, th))
    tp, fp, fn, tn = counts(y, s, 0.7)
    out["recall@0.7"] = tp / (tp + fn) if tp + fn else np.nan
    out["precision@0.7"] = tp / (tp + fp) if tp + fp else np.nan
    out["model_off_min@0.7"] = (tp + fp) / 60
    out["human_off_min"] = y.sum() / 60
    return out


def main():
    a = parse_args()
    names = [n for n, _ in a.run]
    ref = a.ref or names[0]
    lines = []
    say = lambda s="": lines.append(s)

    frames = {}
    for name, d in a.run:
        df = pd.read_csv(Path(d) / "seconds_joined.csv")
        frames[name] = df.set_index(["participant", "sec"])
    common = None
    for name, df in frames.items():
        common = df.index if common is None else common.intersection(df.index)
    for name, df in frames.items():
        if len(df) != len(common):
            say(f"WARNING: {name} has {len(df)} seconds, {len(df) - len(common)} not shared by every run (dropped)")
    truth = frames[ref].loc[common, "true"].eq("OFF_TASK").to_numpy()
    for name in names:
        t = frames[name].loc[common, "true"].eq("OFF_TASK").to_numpy()
        if not np.array_equal(t, truth):
            say(f"WARNING: {name}'s human labels differ from {ref}'s on {np.sum(t != truth)} seconds")
    scores = {n: frames[n].loc[common, "p_off"].to_numpy(dtype=float) for n in names}
    part = common.get_level_values(0).to_numpy()
    sec = common.get_level_values(1).to_numpy()
    say(f"{len(common)} seconds compared, {truth.sum()} off task per the coders ({truth.sum() / 60:.1f} min)")
    say(f"runs: " + ", ".join(f"{n} = {d}" for n, d in a.run))

    say("\n== POOLED ==")
    say(pd.DataFrame({n: metrics(truth, scores[n]) for n in names}).T.round(3).to_string())

    say("\n== PER PARTICIPANT (AP / kappa@0.7) ==")
    rows = []
    for p in sorted(set(part)):
        m = part == p
        row = {"participant": p}
        for n in names:
            mm = metrics(truth[m], scores[n][m])
            row[f"{n} AP"] = mm["AP"]
            row[f"{n} k@0.7"] = mm["kappa@0.7"]
        rows.append(row)
    say(pd.DataFrame(rows).set_index("participant").round(3).to_string())

    # paired bootstrap over chunks: resample the same chunks for the reference and each other run
    chunk_keys = pd.Series(list(zip(part, sec // a.chunk_sec)))
    chunk_id = pd.factorize(chunk_keys)[0]
    n_chunks = chunk_id.max() + 1
    members = [np.flatnonzero(chunk_id == c) for c in range(n_chunks)]
    rng = np.random.default_rng(a.seed)
    draws = [np.concatenate([members[c] for c in rng.integers(0, n_chunks, n_chunks)]) for _ in range(a.boot)]
    say(f"\n== DIFFERENCE FROM {ref} (paired bootstrap, {n_chunks} chunks of {a.chunk_sec // 60} min, {a.boot} resamples) ==")
    say("value = observed difference; [95% range]; share of resamples where the run beats the reference")
    rows = []
    for n in names:
        if n == ref:
            continue
        row = {"run": n}
        for key, fn in [("AP", lambda y, s: avg_precision(y, s)),
                        ("kappa@0.5", lambda y, s: kappa_from(*counts(y, s, 0.5))),
                        ("kappa@0.7", lambda y, s: kappa_from(*counts(y, s, 0.7)))]:
            obs = fn(truth, scores[n]) - fn(truth, scores[ref])
            diffs = np.array([fn(truth[i], scores[n][i]) - fn(truth[i], scores[ref][i]) for i in draws])
            diffs = diffs[~np.isnan(diffs)]
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            row[key] = f"{obs:+.3f} [{lo:+.3f}, {hi:+.3f}] {np.mean(diffs > 0):.0%}"
        rows.append(row)
    if rows:
        say(pd.DataFrame(rows).set_index("run").to_string())

    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
