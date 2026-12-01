"""Study-task spans: the part of each recording that is the actual task (no lead-in / wrap-up).

Spans live in task_spans.csv (participant,video,start,end; times as hh:mm:ss, mm:ss or seconds, on the video
timeline). label_video.py labels only the span and evaluate*.py score only the span, unless --whole-video is
given. A video or participant with no row is processed whole, with a warning. Standard library only, so the
shell scripts can call it with plain python3 on the login node:

  python3 src/spans.py tag <video_stem> [--whole]   -> prints "_task" if a span applies, else nothing
"""
import csv
import sys
from pathlib import Path

DEFAULT_SPANS = str(Path(__file__).resolve().parent.parent / "configs" / "task_spans.csv")
TASK_TAG = "_task"          # added to output filenames of span-restricted runs


def parse_time(s):
    """'01:02:03' / '02:03' / '123' / '123.5' -> seconds."""
    parts = str(s).strip().split(":")
    if not 1 <= len(parts) <= 3 or any(p.strip() == "" for p in parts):
        raise ValueError(f"bad time {s!r} (use hh:mm:ss, mm:ss or seconds)")
    sec = 0.0
    for p in parts:
        sec = sec * 60 + float(p)
    return sec


def hms(sec):
    sec = int(round(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def load_spans(path=DEFAULT_SPANS):
    """-> (by_participant, by_video): dicts of name/stem -> (start_sec, end_sec). Missing file -> empty."""
    by_p, by_v = {}, {}
    if not Path(path).exists():
        return by_p, by_v
    with open(path, newline="") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            if not any((v or "").strip() for v in row.values()):
                continue
            try:
                p, v = row["participant"].strip(), row["video"].strip()
                s, e = parse_time(row["start"]), parse_time(row["end"])
            except (KeyError, AttributeError, ValueError) as err:
                raise SystemExit(f"{path} line {n}: {err} (columns: participant,video,start,end)")
            if not 0 <= s < e:
                raise SystemExit(f"{path} line {n}: start {row['start']} must be before end {row['end']}")
            if p in by_p or v in by_v:
                raise SystemExit(f"{path} line {n}: duplicate entry for {p} / {v}")
            by_p[p], by_v[v] = (s, e), (s, e)
    return by_p, by_v


def span_for_video(stem, path=DEFAULT_SPANS):
    return load_spans(path)[1].get(stem)


def span_for_participant(name, path=DEFAULT_SPANS):
    return load_spans(path)[0].get(name)


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) not in (2, 3) or args[0] != "tag" or (len(args) == 3 and args[2] != "--whole"):
        raise SystemExit("usage: python3 src/spans.py tag <video_stem> [--whole]")
    print("" if len(args) == 3 or span_for_video(args[1]) is None else TASK_TAG)
