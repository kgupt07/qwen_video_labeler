"""Gate check for structured descriptions (CPU only): do they carry the on/off-task signal by themselves?

Reads windows.jsonl files with a 'desc' field (e.g. from label_video.py --describe-only), parses the template's
"Person:" and "Device in use:" lines, and compares them with the human label for each window (off task if
annotations cover at least half of it, the same rule as evaluate_binary.py). Reports:
  - how often descriptions follow the template, use guess words, or look cut off
  - device and person categories vs the human label, pooled and per participant
  - a description-only rule (off task = phone, side tablet, or person standing / not visible) scored against the
    human labels

Suggested gate: the off-task categories should cover at least half of the human off-task windows and under 5% of
the on-task ones. If they don't, structured context has nothing extra to pass on, and run E can be skipped.

usage:
  python src/check_descriptions.py --pair P34 ../videos/validation/P34/P34.eaf outputs_binary_v2/p34-..._desconly_task.windows.jsonl ...
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

from evaluate_binary import load_eaf, union_len

GUESS = re.compile(r"\b(possibly|appears?|seems?|likely|probably|perhaps|might)\b", re.I)
OFF_DEVICES = {"phone", "side tablet"}
OFF_PERSON = {"standing", "not visible"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=3, action="append", required=True, metavar=("NAME", "EAF", "WINDOWS_JSONL"))
    return p.parse_args()


def field(desc, name):
    m = re.search(rf"{name}\s*:\s*([^|\n]*)", desc, re.I)
    return m.group(1).strip().lower() if m else None


def device_cat(v):
    if v is None:
        return "missing"
    if v.count("/") >= 2:            # the model copied the option list instead of choosing
        return "copied options"
    if "phone" in v and "tablet" not in v:
        return "phone"
    if "side" in v:
        return "side tablet"
    if "tablet" in v:
        return "own tablet"
    if "laptop" in v:
        return "own laptop"
    if "none" in v:
        return "none"
    if "unclear" in v:
        return "unclear"
    return "other"


def person_cat(v):
    if v is None:
        return "missing"
    if v.count("/") >= 2:
        return "copied options"
    for c in ["not visible", "standing", "in chair", "unclear"]:
        if c in v:
            return c
    return "other"


def kappa(y, p):
    tp, fp, fn, tn = np.sum(p & y), np.sum(p & ~y), np.sum(~p & y), np.sum(~p & ~y)
    n = tp + fp + fn + tn
    po, pe = (tp + tn) / n, ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan, tp, fp, fn


def main():
    a = parse_args()
    rows = []
    for name, eaf, jsonl in a.pair:
        ann = [(s, e) for s, e, _ in load_eaf(eaf, None, 0.0)[0]]
        for line in open(jsonl):
            r = json.loads(line)
            d = r.get("desc", "")
            s, e = r["start"], r["end"]
            off = union_len(ann, s, e)
            rows.append({"participant": name, "start": s, "desc": d,
                         "human": "OFF" if off >= (e - s) - off else "ON",
                         "device": device_cat(field(d, "device in use")),
                         "person": person_cat(field(d, "person")),
                         "template": all(field(d, f) is not None for f in ["person", "hands", "eyes", "device in use"]),
                         "guess": bool(GUESS.search(d))})
    df = pd.DataFrame(rows)
    print(f"{len(df)} windows, {np.sum(df.human == 'OFF')} off task per the coders")
    print(f"follow the 4-line template: {df.template.mean():.0%}   use guess words: {df.guess.mean():.0%}")

    print("\n== DEVICE IN USE vs HUMAN LABEL (windows) ==")
    print(pd.crosstab(df.device, df.human, margins=True).to_string())
    print("\n== PERSON vs HUMAN LABEL ==")
    print(pd.crosstab(df.person, df.human, margins=True).to_string())
    print("\n== DEVICE by participant ==")
    print(pd.crosstab([df.participant, df.device], df.human).to_string())

    y = df.human.eq("OFF").to_numpy()
    rule = (df.device.isin(OFF_DEVICES) | df.person.isin(OFF_PERSON)).to_numpy()
    k, tp, fp, fn = kappa(y, rule)
    print("\n== DESCRIPTION-ONLY RULE: off = phone / side tablet / standing / not visible ==")
    print(f"recall {tp / max(tp + fn, 1):.0%}  precision {tp / max(tp + fp, 1):.0%}  kappa {k:.2f}")
    for p in sorted(df.participant.unique()):
        m = (df.participant == p).to_numpy()
        kk, tp_, fp_, fn_ = kappa(y[m], rule[m])
        print(f"  {p}: recall {tp_ / max(tp_ + fn_, 1):.0%}  precision {tp_ / max(tp_ + fp_, 1):.0%}  kappa {kk:.2f}")

    off_cov = rule[y].mean() if y.any() else np.nan
    on_cov = rule[~y].mean()
    verdict = "PASS" if off_cov >= 0.5 and on_cov < 0.05 else "FAIL"
    print(f"\nGATE: off-task categories cover {off_cov:.0%} of human off-task windows (want >= 50%) and "
          f"{on_cov:.0%} of on-task windows (want < 5%) -> {verdict}")


if __name__ == "__main__":
    main()
