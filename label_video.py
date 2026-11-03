"""Slide a window over a long video, score each clip with Qwen2.5-VL, write per-window label probabilities.

Output: <out_dir>/<video_stem>_w{W}_s{S}.windows.jsonl  (one line per window, resumable)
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--labels", default="labels.json")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--stride-sec", type=float, default=None, help="defaults to window-sec (no overlap)")
    p.add_argument("--sample-fps", type=float, default=2.0)
    p.add_argument("--max-pixels", type=int, default=360 * 420)
    p.add_argument("--max-windows", type=int, default=None, help="only process the first N pending windows (smoke tests)")
    p.add_argument("--min-window-sec", type=float, default=1.0, help="drop trailing windows shorter than this")
    return p.parse_args()


def build_prompt(labels):
    opts = "\n".join(f"{l['id']}: {l['name']} - {l['description']}" for l in labels)
    ids = ", ".join(l["id"] for l in labels)
    return (
        "Watch this video clip and choose the single label that best describes it.\n\n"
        f"{opts}\n\n"
        f"Answer with only one letter ({ids})."
    )


def make_windows(duration, window, stride, min_window):
    starts = np.arange(0.0, duration, stride)
    wins = []
    for s in starts:
        e = min(s + window, duration)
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


@torch.inference_mode()
def score_clip(model, processor, frames, prompt, sample_fps, max_pixels, letter_ids):
    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "video": frames, "max_pixels": max_pixels, "fps": sample_fps},
            {"type": "text", "text": prompt},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt", **video_kwargs,
    ).to(model.device)
    logits = model(**inputs).logits[0, -1]
    return torch.softmax(logits[letter_ids].float(), dim=-1).cpu().tolist()


def main():
    a = parse_args()
    stride = a.stride_sec or a.window_sec
    labels = json.load(open(a.labels))
    ids = [l["id"] for l in labels]

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps
    windows = make_windows(duration, a.window_sec, stride, a.min_window_sec)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(a.video).stem
    out_path = out_dir / f"{stem}_w{a.window_sec:g}_s{stride:g}.windows.jsonl"

    done = set()
    if out_path.exists():
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["start"], r["end"]))
    todo = [w for w in windows if w not in done]
    print(f"{stem}: {duration:.1f}s, {len(windows)} windows, {len(done)} done, {len(todo)} to go", flush=True)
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
        for n, (s, e) in enumerate(todo):
            frames = read_clip(cap, fps, n_frames, s, e, a.sample_fps)
            if not frames:
                print(f"no frames for {s}-{e}, skipping", flush=True)
                continue
            probs = score_clip(model, processor, frames, prompt, a.sample_fps, a.max_pixels, letter_ids)
            rec = {"start": s, "end": e, "probs": dict(zip(ids, probs)), "pred": ids[int(np.argmax(probs))]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"[{n + 1}/{len(todo)}] {s:.0f}-{e:.0f}s -> {rec['pred']} {max(probs):.2f}", flush=True)


if __name__ == "__main__":
    main()
