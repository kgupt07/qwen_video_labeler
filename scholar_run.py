"""Launch the pipeline using verified Scholar paths; no laptop paths."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings', help='Frozen settings file for a submitted experiment')
    sub = p.add_subparsers(dest='command', required=True)
    extraction = sub.add_parser('extract')
    extraction.add_argument('--recording', required=True, help='Recording id from the active manifest, e.g. P34')
    training = sub.add_parser('train')
    training.add_argument('--run-name', required=True)
    training.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    a = p.parse_args()
    project = Path(__file__).resolve().parent
    settings = Path(a.settings).resolve() if a.settings else project / 'scholar_paths.json'
    if not settings.is_file():
        p.error('Run python configure_scholar.py first.')
    config = json.loads(settings.read_text())
    if a.command == 'extract':
        rows = json.loads(Path(config['manifest']).read_text())
        if a.recording not in [r['id'] for r in rows]:
            p.error(f'Recording {a.recording} is not in the active manifest.')
        if not Path(config['model']).is_file():
            p.error(f'Download the Pose Landmarker Full asset to {config["model"]}; see UPLOAD_README.md.')
        cmd = [sys.executable, '-m', 'mp_pipeline.extract', '--manifest', config['manifest'],
               '--model', config['model'], '--out-dir', config['cache_dir'],
               '--sample-fps', '10', '--recording', a.recording]
    else:
        if not a.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in a.run_name):
            p.error('Use an alphanumeric run name, optionally with underscores or hyphens.')
        cmd = [sys.executable, '-m', 'mp_pipeline.train', '--manifest', config['manifest'],
               '--cache-dir', config['cache_dir'], '--out-dir',
               str(Path(config['scratch']) / 'runs' / a.run_name), '--device', a.device,
               '--sampling', config.get('training_sampling','natural')]
    # Respect the CPU allocation rather than using all cores on a shared node.
    env = os.environ.copy()
    if env.get('SLURM_CPUS_PER_TASK'):
        env['OMP_NUM_THREADS'] = env['SLURM_CPUS_PER_TASK']
        env['OPENBLAS_NUM_THREADS'] = env['SLURM_CPUS_PER_TASK']
    subprocess.run(cmd, cwd=project, env=env, check=True)


if __name__ == '__main__':
    main()
