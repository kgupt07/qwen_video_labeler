"""Resolve Scholar paths after upload; preserves the laptop's dataset.json."""
import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
from urllib.parse import unquote


def configure(project, scratch, experiment="binary", additions=None, expanded=None, stgcn=None):
    project, scratch = Path(project).resolve(), Path(scratch).resolve()
    if not scratch.is_dir():
        raise ValueError(f'Upload the Scratch project folder first: {scratch}')
    if experiment not in ['experiment01', 'experiment02', 'binary', 'binary_expanded', 'stgcn_expanded']:
        raise ValueError('Unknown experiment')
    additions = Path(additions).resolve() if additions else scratch.parent / 'experiment02_data'
    source = project / ('dataset.experiment02.json' if experiment in ['experiment02', 'binary'] else 'dataset.example.scholar.json')
    if experiment == 'binary_expanded':
        source = project / 'dataset.binary_expanded.json'
    if experiment == 'stgcn_expanded':
        source = project / 'dataset.stgcn_expanded.json'
    stgcn = Path(stgcn).resolve() if stgcn else scratch.parent / 'stgcn_expanded_data'
    expanded = Path(expanded).resolve() if expanded else scratch.parent / 'binary_expanded_data'
    rows = json.loads(source.read_text())
    for row in rows:
        storage = row.pop('storage', 'existing')
        if storage not in ['existing', 'additions', 'expanded', 'stgcn']:
            raise ValueError(f'Unknown storage location: {storage}')
        video_root = {'existing': scratch, 'additions': additions, 'expanded': expanded, 'stgcn': stgcn}[storage]
        annotation_root = {'existing': project, 'additions': additions, 'expanded': expanded, 'stgcn': stgcn}[storage]
        video = (video_root / row['video']).resolve()
        annotation = (annotation_root / row['eaf']).resolve()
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
    manifest = project / ('dataset.scholar.binary.json' if experiment == 'binary' else ('dataset.scholar.experiment02.json' if experiment == 'experiment02' else 'dataset.scholar.json'))
    if experiment == 'binary_expanded':
        manifest = project / 'dataset.scholar.binary_expanded.json'
    if experiment == 'stgcn_expanded':
        manifest = project / 'dataset.scholar.stgcn_expanded.json'
    manifest.write_text(json.dumps(rows, indent=2) + '\n')
    config = dict(experiment=experiment, scratch=str(scratch), manifest=str(manifest),
                  cache_dir=str(scratch / 'landmarks'),
                  model=str(scratch / 'models/pose_landmarker_full.task'))
    (project / 'scholar_paths.json').write_text(json.dumps(config, indent=2) + '\n')
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=['experiment01', 'experiment02', 'binary', 'binary_expanded', 'stgcn_expanded'], default='binary')
    p.add_argument('--additions-dir', help='Defaults to experiment02_data beside the Scratch project')
    p.add_argument('--stgcn-dir', help='Defaults to stgcn_expanded_data beside the Scratch project')
    p.add_argument('--expanded-dir', help='Defaults to binary_expanded_data beside the Scratch project')
    p.add_argument('--scratch-project', help='Actual path to qwen_video_labeler in Scratch')
    a = p.parse_args()
    scratch = a.scratch_project
    project = Path(__file__).resolve().parent
    existing = project / 'scholar_paths.json'
    if not scratch and existing.is_file():
        scratch = json.loads(existing.read_text())['scratch']
    if not scratch:
        root = os.environ.get('RCAC_SCRATCH')
        if not root:
            p.error('RCAC_SCRATCH is unset. Supply --scratch-project with the path copied from Scholar.')
        scratch = str(Path(root) / 'qwen_video_labeler')
    config = configure(project, scratch, a.experiment, a.additions_dir, a.expanded_dir, a.stgcn_dir)
    rows = json.loads(Path(config['manifest']).read_text())
    print(f'Verified {len(rows)} video/EAF pairs for {a.experiment}.')
    for row in rows:
        print(f"  {row['id']}: {row['split']}")
    print(json.dumps(config, indent=2))


if __name__ == '__main__':
    main()
