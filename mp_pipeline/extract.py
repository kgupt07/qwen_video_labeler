import argparse
import importlib.metadata
import json
from pathlib import Path
import numpy as np
from .data import manifest, digest, VERSION


def main():
    p = argparse.ArgumentParser(description='Extract and cache MediaPipe pose from local videos.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--model', required=True, help='Local pose_landmarker_*.task asset')
    p.add_argument('--out-dir', default='landmarks')
    p.add_argument('--sample-fps', type=float, default=10)
    p.add_argument('--recording', help='Process only this manifest id')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if not 0 < a.sample_fps <= 100:
        p.error('sample-fps must be in (0,100]')
    import cv2
    import mediapipe as mp
    if not hasattr(mp, 'tasks') or not hasattr(mp, 'Image'):
        raise RuntimeError('Install the official mediapipe package with the Tasks API.')
    rows = manifest(a.manifest)
    if a.recording:
        rows = [r for r in rows if r['id'] == a.recording]
        if not rows:
            raise ValueError('Unknown recording id')
    model_hash = digest(a.model)
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        out = out_dir / (row['id'] + '.npz')
        if out.exists() and not a.overwrite:
            raise FileExistsError(f'{out}: use --overwrite explicitly to regenerate')
        cap = cv2.VideoCapture(row['video'])
        fps = cap.get(cv2.CAP_PROP_FPS); count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or count <= 0:
            cap.release(); raise ValueError(f'Cannot read video: {row["video"]}')
        if a.sample_fps > fps:
            cap.release(); raise ValueError('sample-fps cannot exceed source frame rate')
        duration = count / fps
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=a.model),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
        poses, timestamps = [], []
        indices = np.unique(np.rint(np.arange(0, duration, 1/a.sample_fps) * fps).astype(int))
        indices = indices[indices < count]
        target_index = 0
        try:
            with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
                for frame_index in range(count):
                    if not cap.grab():
                        raise RuntimeError(f'Decode stopped at frame {frame_index}/{count}; no cache saved.')
                    if target_index >= len(indices) or frame_index != indices[target_index]:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise RuntimeError(f'Unable to decode sampled frame {frame_index}')
                    t = frame_index / fps
                    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    result = detector.detect_for_video(image, round(t * 1000))
                    pose = np.zeros((33, 5), dtype=np.float32)
                    if result.pose_landmarks:
                        for j, lm in enumerate(result.pose_landmarks[0]):
                            confidence = min(lm.visibility, lm.presence)
                            if confidence >= 0.5:
                                pose[j] = [lm.x, lm.y, lm.z, confidence, 1]
                    poses.append(pose); timestamps.append(t); target_index += 1
                    if target_index % 1000 == 0:
                        print(f'{row["id"]}: {t:.1f}/{duration:.1f} sec', flush=True)
        finally:
            cap.release()
        stat = Path(row['video']).stat()
        metadata = dict(version=VERSION, video=row['video'], source_size=stat.st_size,
            source_mtime_ns=stat.st_mtime_ns, duration=duration, source_fps=fps,
            sample_fps=a.sample_fps, model_sha256=model_hash,
            mediapipe_version=importlib.metadata.version('mediapipe'),
            confidence_threshold=0.5, num_poses=1, timestamp_mode='frame_index/source_fps')
        temp = out.with_suffix('.tmp.npz')
        np.savez_compressed(temp, pose=np.asarray(poses), timestamps=np.asarray(timestamps),
                            metadata=json.dumps(metadata))
        temp.replace(out)
        print(f'Saved {out}: {len(poses)} frames; detected fraction '
              f'{np.asarray(poses)[:,:,4].any(axis=1).mean():.3f}', flush=True)


if __name__ == '__main__':
    main()
