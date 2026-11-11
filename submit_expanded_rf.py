"""Submit missing new-recording extraction jobs, then RF after all succeed."""
import json
from pathlib import Path
import subprocess
import sys


def main(project=None, run_name=None):
    project=Path(project) if project else Path(__file__).resolve().parent
    config=json.loads((project/'scholar_paths.json').read_text())
    if config['experiment']!='binary_expanded':
        raise ValueError('Run configure_scholar.py --experiment binary_expanded first')
    rows=json.loads(Path(config['manifest']).read_text())
    new={'P20','P21','P24','P25','P60','P65'}
    for row in rows:
        if row['id'] not in new and not (Path(config['cache_dir'])/(row['id']+'.npz')).is_file():
            raise FileNotFoundError(f'Expected existing cache for {row["id"]}')
    run_name=run_name or (sys.argv[1] if len(sys.argv)>1 else 'rf_expanded_experiment03')
    if not run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_name):
        raise ValueError('Use a simple run name')
    if (Path(config['scratch'])/'runs'/run_name).exists():
        raise FileExistsError('Choose a new run name')
    # Receipt prevents accidentally submitting duplicate jobs with the same run name.
    receipt=project/f'{run_name}.submission.json'
    with receipt.open('x') as f:json.dump(dict(jobs=[]),f)
    jobs=[]
    def submit(args):
        answer=subprocess.check_output(['sbatch','--parsable',*args],cwd=project,text=True).strip()
        job=answer.split(';')[0]
        if not job.isdigit():raise ValueError(f'Unexpected sbatch response: {answer}')
        return job
    for row in rows:
        if row['id'] in new and not (Path(config['cache_dir'])/(row['id']+'.npz')).exists():
            job=submit(['run_extract.sbatch',row['id']]);jobs.append(job)
            receipt.write_text(json.dumps(dict(extraction_jobs=jobs),indent=2))
            print(f'Extraction {row["id"]}: {job}',flush=True)
    args=([f'--dependency=afterok:{":".join(jobs)}'] if jobs else [])+['run_random_forest.sbatch',run_name]
    train=submit(args)
    receipt.write_text(json.dumps(dict(extraction_jobs=jobs,training_job=train),indent=2))
    print(f'Random Forest: {train}; starts after successful extraction. Log: rf-train-{train}.out')
    print('Keep the active Scholar configuration unchanged until these jobs finish.')


if __name__=='__main__':main()
