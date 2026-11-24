"""Submit missing pose caches followed by binary ST-GCN training/evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
from mp_pipeline.data import manifest, load_cache, digest


def submit(project, run_name, sampling='natural'):
    project = Path(project).resolve()
    if sampling not in ['natural','balanced']:raise ValueError('Unknown training sampling mode')
    if not run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_name):
        raise ValueError('Use a simple alphanumeric run name')
    config = json.loads((project/'scholar_paths.json').read_text())
    if config['experiment'] != 'stgcn_expanded':
        raise ValueError('Configure --experiment stgcn_expanded first')
    rows = manifest(config['manifest'])
    counts = {split: sum(r['split'] == split for r in rows) for split in ['train','val','test']}
    if counts != dict(train=9,val=2,test=3):
        raise ValueError(f'Expected the frozen 9/2/3 split, got {counts}')
    scratch = Path(config['scratch'])
    if (scratch/'runs'/run_name).exists():
        raise FileExistsError('Choose a new run name')
    model_hash = digest(config['model'])
    missing = []; signatures = set()
    for row in rows:
        cache = Path(config['cache_dir'])/(row['id']+'.npz')
        if not cache.exists():
            missing.append(row['id']); continue
        _, _, meta = load_cache(cache)
        stat = Path(row['video']).stat()
        if (Path(meta['video']).resolve() != Path(row['video']).resolve()
                or (meta['source_size'],meta['source_mtime_ns']) != (stat.st_size,stat.st_mtime_ns)
                or meta['model_sha256'] != model_hash or meta['sample_fps'] != 10
                or meta['confidence_threshold'] != .5):
            raise ValueError(f'Stale/incompatible cache: {cache}; inspect before regenerating')
        signatures.add(meta['mediapipe_version'])
    if len(signatures)>1:
        raise ValueError('Existing caches use different MediaPipe versions')
    if missing and signatures:
        from importlib.metadata import version
        if version('mediapipe') not in signatures:
            raise ValueError('Installed MediaPipe differs from existing caches; use their environment')
    receipt = project/(run_name+'.submission.json')
    with receipt.open('x') as f:
        json.dump(dict(status='preparing',extraction_jobs={}),f)
    # Jobs keep their own manifest/settings even if another experiment is configured.
    snapshot = scratch/'submissions'/run_name
    snapshot.mkdir(parents=True,exist_ok=False)
    frozen_manifest = snapshot/'manifest.json'
    frozen_manifest.write_text(json.dumps(rows,indent=2)+'\n')
    config['manifest'] = str(frozen_manifest)
    config['training_sampling'] = sampling
    settings = snapshot/'settings.json'
    settings.write_text(json.dumps(config,indent=2)+'\n')
    record = dict(settings=str(settings),training_sampling=sampling,extraction_jobs={},status='submitting')
    def save(): receipt.write_text(json.dumps(record,indent=2)+'\n')
    def sbatch(args):
        job = subprocess.check_output(['sbatch','--parsable',*args],cwd=project,text=True).strip().split(';')[0]
        if not job.isdigit(): raise ValueError(f'Unexpected sbatch result: {job}')
        return job
    save()
    try:
        for recording in missing:
            job = sbatch(['run_extract.sbatch',recording,str(settings)])
            record['extraction_jobs'][recording] = job; save()
            print(f'Extraction {recording}: {job}',flush=True)
        jobs = list(record['extraction_jobs'].values())
        dependency = ['--dependency=afterok:'+':'.join(jobs)] if jobs else []
        job = sbatch([*dependency,'run_stgcn_expanded.sbatch',run_name,str(settings)])
        record.update(training_job=job,status='submitted');save()
        print(f'ST-GCN training + fixed-threshold evaluation: {job}; log stgcn-expanded-{job}.out')
        print(f'Receipt: {receipt}. Do not resubmit or change code/environment while queued.')
    except Exception:
        record['status']='partial_submission';save()
        raise
    return record


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_name',nargs='?',default='stgcn_expanded_experiment04')
    p.add_argument('--sampling',choices=['natural','balanced'],default='natural')
    a=p.parse_args();submit(Path(__file__).resolve().parent,a.run_name,a.sampling)
