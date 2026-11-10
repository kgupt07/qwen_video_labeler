"""Resolve Scholar paths after upload; preserves the laptop's dataset.json."""
import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
from urllib.parse import unquote


def configure(project, scratch):
    project, scratch = Path(project).resolve(), Path(scratch).resolve()
    if not scratch.is_dir():
        raise ValueError(f'Upload the Scratch project folder first: {scratch}')
    source = project / 'dataset.example.scholar.json'
    rows = json.loads(source.read_text())
    for row in rows:
        video = scratch / row['video']
        annotation = project / row['eaf']
        if not video.is_file() or not annotation.is_file():
            raise FileNotFoundError(f'Missing video or EAF for {row["id"]}: {video}, {annotation}')
        root = ET.parse(annotation).getroot()
        names = [Path(unquote(m.get('MEDIA_URL', ''))).name
                 for m in root.findall('./HEADER/MEDIA_DESCRIPTOR')]
        if video.name not in names:
            raise ValueError(f'{row["id"]}: video filename does not match its EAF')
        row.update(video=str(video), eaf=str(annotation))
    for name in ['models', 'landmarks', 'runs', 'outputs_mp']:
        (scratch / name).mkdir(exist_ok=True)
    manifest = project / 'dataset.scholar.json'
    manifest.write_text(json.dumps(rows, indent=2) + '\n')
    config = dict(scratch=str(scratch), manifest=str(manifest),
                  cache_dir=str(scratch / 'landmarks'),
                  model=str(scratch / 'models/pose_landmarker_full.task'))
    (project / 'scholar_paths.json').write_text(json.dumps(config, indent=2) + '\n')
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch-project', help='Actual path to qwen_video_labeler in Scratch')
    a = p.parse_args()
    scratch = a.scratch_project
    if not scratch:
        root = os.environ.get('RCAC_SCRATCH')
        if not root:
            p.error('RCAC_SCRATCH is unset. Supply --scratch-project with the path copied from Scholar.')
        scratch = str(Path(root) / 'qwen_video_labeler')
    config = configure(Path(__file__).resolve().parent, scratch)
    print('Verified all three video/EAF pairs. Saved dataset.scholar.json and scholar_paths.json.')
    print(json.dumps(config, indent=2))


if __name__ == '__main__':
    main()
