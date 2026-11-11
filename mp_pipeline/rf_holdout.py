"""Participant holdout diagnostic within the original training split only."""
import argparse
import json
import os
from pathlib import Path
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from .data import manifest, digest, LABELS
from .random_forest import dataset, load_recording, FEATURE_SCHEMA
from .predict import segments
from .evaluate import evaluate_segments, metrics


def folds(rows):
    train=[r for r in rows if r['split']=='train']
    participants=sorted({r['participant'] for r in train})
    if len(participants)<3:
        raise ValueError('Need at least three original training participants')
    return [(person,[r for r in train if r['participant']!=person],
                    [r for r in train if r['participant']==person]) for person in participants]


def run(manifest_path,cache_dir,out_dir,trees=300,jobs=4):
    rows=manifest(manifest_path); splits=folds(rows)
    out=Path(out_dir)
    if out.exists() and any(out.iterdir()): raise FileExistsError('Use a fresh run directory')
    out.mkdir(parents=True,exist_ok=True)
    train=[r for r in rows if r['split']=='train']
    loaded={r['id']:load_recording(r,cache_dir) for r in train}
    keys=['sample_fps','model_sha256','confidence_threshold','mediapipe_version']
    if len({tuple(v[2][k] for k in keys) for v in loaded.values()})!=1:
        raise ValueError('Cache extraction settings must match')
    config=dict(feature_schema=FEATURE_SCHEMA,labels=LABELS,threshold=.5,
                manifest=rows,manifest_sha256=digest(manifest_path),
                eaf_sha256={r['id']:digest(r['eaf']) for r in train},
                extraction={k:next(iter(loaded.values()))[2][k] for k in keys},
                sklearn_version=sklearn.__version__,numpy_version=np.__version__,
                forest=dict(n_estimators=trees,max_depth=12,min_samples_leaf=5,
                            class_weight='balanced',random_state=42),
                target='majority window duration; ties off_task')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    report=dict(threshold=.5,validation_loaded=False,test_loaded=False,
                note='Exploratory participant holdout within original training split; no threshold or model selection.',windows=[])
    print('window held_out off_precision off_recall off_F1 macro_F1 accuracy',flush=True)
    for window in [5,10]:
        print(f'Preparing {window}s features for original training recordings',flush=True)
        batches={r['id']:dataset(loaded[r['id']],window) for r in train}
        results=[];pooled=np.zeros((2,2))
        for index,(person,fit_rows,held_rows) in enumerate(splits):
            x=np.concatenate([batches[r['id']][0] for r in fit_rows])
            y=np.concatenate([batches[r['id']][1] for r in fit_rows]).argmax(1)
            counts=np.bincount(y,minlength=2)
            if np.any(counts==0): raise ValueError(f'Fold holding out {person} lacks a training class')
            model=RandomForestClassifier(**config['forest'],n_jobs=jobs)
            model.fit(x,y)
            cm=np.zeros((2,2));recordings=[]
            for row in held_rows:
                hx,_,intervals=batches[row['id']]
                probabilities=model.predict_proba(hx)
                records=[dict(start=s,end=e,probs=dict(zip(LABELS,p.tolist()))) for (s,e),p in zip(intervals,probabilities)]
                rec=loaded[row['id']]
                predicted=segments(records,rec[2]['duration'],.5)
                score=evaluate_segments(predicted,rec[3])
                cm+=np.asarray(score['confusion'])
                recordings.append(dict(id=row['id'],**score))
                (out/f'{window}s_fold{index}_{row["id"]}.segments.json').write_text(json.dumps(predicted,indent=2))
            score=dict(units='seconds',duration=float(cm.sum()),**metrics(cm))
            result=dict(held_out_participant=person,training_participants=sorted({r['participant'] for r in fit_rows}),
                        training_ids=[r['id'] for r in fit_rows],held_out_ids=[r['id'] for r in held_rows],
                        training_class_counts=counts.tolist(),recordings=recordings,**score)
            results.append(result);pooled+=cm
            joblib.dump(dict(model=model,config=config,window_sec=window,stride_sec=window/2,threshold=.5,
                             training_ids=result['training_ids'],held_out_ids=result['held_out_ids']),out/f'{window}s_fold{index}.joblib')
            c=score['per_class']['off_task']
            print(f'{window:>2}s {person:8} {c["precision"]:.4f} {c["recall"]:.4f} {c["f1"]:.4f} {score["macro_f1"]:.4f} {score["accuracy"]:.4f}',flush=True)
        aggregate=dict(units='seconds',duration=float(pooled.sum()),**metrics(pooled))
        report['windows'].append(dict(window_sec=window,folds=results,pooled=aggregate))
        c=aggregate['per_class']['off_task']
        print(f'{window:>2}s POOLED   {c["precision"]:.4f} {c["recall"]:.4f} {c["f1"]:.4f} {aggregate["macro_f1"]:.4f} {aggregate["accuracy"]:.4f}',flush=True)
        (out/'holdout_report.json').write_text(json.dumps(report,indent=2))
    print(f'Saved {out}/holdout_report.json. P34/P8 files were not loaded.',flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings',default='scholar_paths.json')
    p.add_argument('--run-name',default='rf_participant_holdout')
    p.add_argument('--jobs',type=int,default=int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    a=p.parse_args()
    if a.jobs<1 or not a.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in a.run_name):
        p.error('Require positive jobs and a simple run name')
    settings=json.loads(Path(a.settings).read_text())
    run(settings['manifest'],settings['cache_dir'],Path(settings['scratch'])/'runs'/a.run_name,jobs=a.jobs)


if __name__=='__main__':main()
