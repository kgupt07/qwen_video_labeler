"""Slide a window over a long video, score each clip with Qwen2.5-VL, write per-window label probabilities.

Optional text context (--context-sec > 0): every window is first described in a sentence or two (what the person
is doing, what they are looking at). The descriptions of the preceding context-sec seconds are then given to the
model as text, together with the current clip, when it picks the label. Descriptions are generated from the clip
alone (never from the context or from earlier labels), so errors do not compound from window to window.

Only the study task is labeled: the span for the video in task_spans.csv (see spans.py). --whole-video labels the
full recording; a video with no row there is labeled whole, with a warning. Window times are always on the full
video timeline, so they line up with the .eaf annotations.

Output: <out_dir>/<video_stem>_w{W}_s{S}[_ctx{C}][_task].windows.jsonl  (one line per window, resumable;
_task marks a span-restricted run, so it never shares a file with a whole-video run)
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from spans import DEFAULT_SPANS, TASK_TAG, hms, span_for_video

DESCRIBE_PROMPT = (
    "Fill in exactly these four lines about the person in this clip, and write nothing else:\n"
    "Person: in chair / standing / not visible\n"
    "Hands: <what the hands are touching or holding>\n"
    "Eyes: <what they are looking at>\n"
    "Device in use: own laptop (in front) / own tablet (in front) / tablet at side of desk / phone / none\n\n"
    "Rules: report only what is visible. Never use the words possibly, appears, seems or likely. Never say why "
    "they are doing it or whether it is work. If you cannot tell, write unclear."
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--labels", default=str(Path(__file__).resolve().parent.parent / "configs" / "labels.json"))
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--stride-sec", type=float, default=None, help="defaults to window-sec (no overlap)")
    p.add_argument("--sample-fps", type=float, default=2.0)
    p.add_argument("--max-pixels", type=int, default=360 * 420)
    p.add_argument("--context-sec", type=float, default=0.0,
                   help="seconds of text history (descriptions of earlier windows) given with each window; 0 = off")
    p.add_argument("--describe-tokens", type=int, default=80, help="max length of each window description")
    p.add_argument("--reuse-desc", default=None, metavar="WINDOWS_JSONL",
                   help="build the context from the 'desc' fields saved in this earlier windows.jsonl instead of "
                        "running the describe pass (needs --context-sec; the window grid must match)")
    p.add_argument("--describe-only", action="store_true",
                   help="only run the describe pass and save each window's 'desc' (no labels); its output can be "
                        "fed back with --reuse-desc")
    p.add_argument("--run-tag", default="", help="extra tag added to the output filename, e.g. _newdesc")
    p.add_argument("--max-windows", type=int, default=None, help="only process the first N pending windows (smoke tests)")
    p.add_argument("--min-window-sec", type=float, default=1.0, help="drop trailing windows shorter than this")
    p.add_argument("--spans", default=DEFAULT_SPANS, help="study-task spans per video (participant,video,start,end)")
    p.add_argument("--whole-video", action="store_true", help="ignore the span file and label the whole video")
    return p.parse_args()


def build_prompt(labels, context=""):
    opts = "\n".join(f"{l['id']}: {l['name']} - {l['description']}" for l in labels)
    ids = ", ".join(l["id"] for l in labels)
    return (
        "Watch this video clip and choose the single label that best describes it.\n\n"
        f"{opts}\n\n"
        f"Answer with only one letter ({ids})."
    )


def build_context(history, start, window, k):
    """Text history for the window starting at `start`: the descriptions of the k previous windows, oldest first.

    history maps a window's end time (rounded to 3 decimals) to its description. The window that ends exactly at
    `start` is 1 window ago, the one ending at start - window is 2 windows ago, and so on. With overlapping strides,
    this still picks non-overlapping windows. Windows that are missing are skipped.
    """
    lines = []
    for j in range(k, 0, -1):
        d = history.get(round(start - (j - 1) * window, 3))
        if d:
            lines.append(f"[{j * window:g}s to {(j - 1) * window:g}s ago] {d}")
    if not lines:
        return ""
    return (
        "Background notes on the preceding clips of this same recording, oldest first. They were written "
        "automatically and may be wrong:\n"
        + "\n".join(lines)
        + "\n\nUse these notes only to know where the devices are and whether a break is already going on. "
        "Judge ONLY the current clip (the video in this message), from what you see in it."
    )


def make_windows(t0, t1, window, stride, min_window):
    starts = np.arange(t0, t1, stride)
    wins = []
    for s in starts:
        e = min(s + window, t1)
        if e - s >= min_window:
            wins.append((round(float(s), 3), round(float(e), 3)))
    return wins


def read_clip(cap, fps, n_frames, start, end, sample_fps):
    """Return a list of PIL frames sampled at sample_fps from [start, end). Reads sequentially (no per-frame seeking)."""
    times = np.arange(start, end, 1.0 / sample_fps)
    idxs = sorted({min(int(round(t * fps)), n_frames - 1) for t in times})
    if not idxs:
        return []
    wanted = set(idxs)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idxs[0])
    frames = []
    for i in range(idxs[0], idxs[-1] + 1):
        if not cap.grab():
            break
        if i in wanted:
            ok, f = cap.retrieve()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    if len(frames) == 1:
        frames.append(frames[0])
    if len(frames) % 2:  # Qwen's temporal patching wants an even count
        frames.append(frames[-1])
    return frames


def _inputs(model, processor, frames, text_before, text_after, sample_fps, max_pixels):
    content = []
    if text_before:
        content.append({"type": "text", "text": text_before})
    content.append({"type": "video", "video": frames, "max_pixels": max_pixels, "fps": sample_fps})
    content.append({"type": "text", "text": text_after})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    return processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt", **video_kwargs,
    ).to(model.device)


@torch.inference_mode()
def score_clip(model, processor, frames, prompt, sample_fps, max_pixels, letter_ids, context=""):
    inputs = _inputs(model, processor, frames, context, prompt, sample_fps, max_pixels)
    logits = model(**inputs).logits[0, -1]
    return torch.softmax(logits[letter_ids].float(), dim=-1).cpu().tolist()


@torch.inference_mode()
def describe_clip(model, processor, frames, sample_fps, max_pixels, max_new_tokens):
    inputs = _inputs(model, processor, frames, "", DESCRIBE_PROMPT, sample_fps, max_pixels)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = out[:, inputs.input_ids.shape[1]:]
    text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    lines = [" ".join(l.split()) for l in text.splitlines() if l.strip()]   # keep the template's lines apart
    return " | ".join(lines)


def main():
    a = parse_args()
    stride = a.stride_sec or a.window_sec
    labels = json.load(open(a.labels))
    ids = [l["id"] for l in labels]
    k = max(1, int(round(a.context_sec / a.window_sec))) if a.context_sec > 0 else 0   # windows of history
    if a.reuse_desc and not k:
        raise SystemExit("--reuse-desc needs --context-sec > 0")
    if a.describe_only and (k or a.reuse_desc):
        raise SystemExit("--describe-only takes no --context-sec or --reuse-desc")

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps
    stem = Path(a.video).stem
    span = None if a.whole_video else span_for_video(stem, a.spans)
    if span is None:
        t0, t1, task_tag = 0.0, duration, ""
        if not a.whole_video:
            print(f"WARNING: no entry for {stem} in {a.spans}; labeling the whole video", flush=True)
    else:
        t0, t1, task_tag = span[0], span[1], TASK_TAG
        if t0 >= duration:
            raise SystemExit(f"task span for {stem} starts at {hms(t0)}, after the video ends ({hms(duration)})")
        if t1 > duration:
            print(f"WARNING: task span for {stem} ends at {hms(t1)}, after the video ends; clipped to {hms(duration)}",
                  flush=True)
            t1 = duration
    windows = make_windows(t0, t1, a.window_sec, stride, a.min_window_sec)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx_tag = f"_ctx{a.context_sec:g}" if k else ""
    mode_tag = "_desconly" if a.describe_only else ""
    out_path = out_dir / f"{stem}_w{a.window_sec:g}_s{stride:g}{ctx_tag}{mode_tag}{a.run_tag}{task_tag}.windows.jsonl"

    done, history = set(), {}   # history: window end time -> description, rebuilt from the file on resume
    if a.reuse_desc:
        for line in open(a.reuse_desc):
            r = json.loads(line)
            if r.get("desc"):
                history[round(r["end"], 3)] = r["desc"]
        missing = sum(round(e, 3) not in history for _, e in windows)
        print(f"reusing {len(history)} descriptions from {a.reuse_desc}"
              + (f"; WARNING: {missing} of {len(windows)} windows have none" if missing else ""), flush=True)
    if out_path.exists():
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["start"], r["end"]))
            if r.get("desc"):
                history[round(r["end"], 3)] = r["desc"]
    todo = [w for w in windows if w not in done]
    print(f"{stem}: {duration:.1f}s, labeling {hms(t0)}-{hms(t1)}{' (task span)' if span else ' (whole video)'}, {len(windows)} windows, {len(done)} done, {len(todo)} to go"
          + (f", text context = previous {k} windows" if k else ""), flush=True)
    if a.max_windows:
        todo = todo[: a.max_windows]
    if not todo:
        return

    processor = AutoProcessor.from_pretrained(a.model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa",
    ).eval()

    letter_ids = []
    for i in ids:
        t = processor.tokenizer.encode(i, add_special_tokens=False)
        assert len(t) == 1, f"label id {i!r} is not a single token"
        letter_ids.append(t[0])
    letter_ids = torch.tensor(letter_ids, device=model.device)
    prompt = build_prompt(labels)

    with open(out_path, "a") as f:
        for n, (s, e) in enumerate(todo):   # todo is in time order, which the context relies on
            frames = read_clip(cap, fps, n_frames, s, e, a.sample_fps)
            if not frames:
                print(f"no frames for {s}-{e}, skipping", flush=True)
                continue
            rec = {"start": s, "end": e}
            if a.describe_only:
                rec["desc"] = describe_clip(model, processor, frames, a.sample_fps, a.max_pixels, a.describe_tokens)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if n % 20 == 0:
                    print(f"[{n + 1}/{len(todo)}] {s:.0f}-{e:.0f}s | {rec['desc'][:120]}", flush=True)
                continue
            context = ""
            if k:
                context = build_context(history, s, a.window_sec, k)
                if a.reuse_desc:
                    desc = history.get(round(e, 3), "")
                else:
                    desc = describe_clip(model, processor, frames, a.sample_fps, a.max_pixels, a.describe_tokens)
                    history[round(e, 3)] = desc
                rec["desc"] = desc
                rec["context"] = context
            probs = score_clip(model, processor, frames, prompt, a.sample_fps, a.max_pixels, letter_ids, context)
            rec.update({"probs": dict(zip(ids, probs)), "pred": ids[int(np.argmax(probs))]})
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 20 == 0:
                extra = f" | {rec['desc'][:80]}" if k else ""
                print(f"[{n + 1}/{len(todo)}] {s:.0f}-{e:.0f}s -> {rec['pred']} {max(probs):.2f}{extra}", flush=True)


if __name__ == "__main__":
    main()
