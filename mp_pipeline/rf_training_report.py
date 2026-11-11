"""Measure saved shoulder-based forests on training and validation recordings."""
import argparse
import json
import os
from pathlib import Path
import joblib
import numpy as np
import sklearn
from .data import LABELS, digest
from .random_forest import FEATURE_SCHEMA, dataset, load_recording
from .predict import segments
from .evaluate import evaluate_segments, metrics


def validate_bundle(bundle):
    config=bundle['config']
    if config['feature_schema'] != FEATURE_SCHEMA or config['labels'] != LABELS:
        raise ValueError('This diagnostic requires shoulder-based v2 binary forests')
    if config['sklearn_version'] != sklearn.__version__:
        raise ValueError('Use the scikit-learn version that trained the saved forest')
    if bundle['stride_sec'] != bundle['window_sec']/2:
        raise ValueError('Unsupported saved window stride')
    if not np.array_equal(bundle['model'].classes_,[0,1]):
        raise ValueError('Unexpected classifier class order')
    if not np.isfinite(bundle['threshold']) or not 0 <= bundle['threshold'] <= 1:
        raise ValueError('Invalid saved threshold')
    return config


def run(run_dir,cache_dir,out_path,jobs=4):
    run_dir=Path(run_dir);out=Path(out_path)
    if out.exists(): raise FileExistsError('Use a fresh report path')
    report=dict(note='Training scores are in-sample fit diagnostics, not generalization estimates. Validation thresholds were already selected on P34.',
                test_loaded=False,models=[])
    print('window split recording threshold off_precision off_recall off_F1 macro_F1 accuracy',flush=True)
    for window in [5,10]:
        path=run_dir/f'rf_{window}s.joblib'
        bundle=joblib.load(path)
        config=validate_bundle(bundle)
        if bundle['window_sec'] != window: raise ValueError('Model window does not match filename')
        model=bundle['model'];model.n_jobs=jobs
        result=dict(window_sec=window,model_sha256=digest(path),selected_threshold=bundle['threshold'],recordings=[],pooled={})
        rows=[r for r in config['manifest'] if r['split'] in ['train','val']]
        if not any(r['split']=='train' for r in rows) or not any(r['split']=='val' for r in rows):
            raise ValueError('Saved manifest must contain training and validation recordings')
        sums={split:{name:np.zeros((2,2)) for name in ['baseline','selected']} for split in ['train','val']}
        for row in rows:
            if row['annotations_complete'] is not True: raise ValueError('Complete annotations required')
            if digest(row['eaf']) != config['eaf_sha256'][row['id']]:
                raise ValueError('Annotations changed since training')
            recording=load_recording(row,cache_dir)
            if any(recording[2][k]!=v for k,v in config['extraction'].items()):
                raise ValueError('Extraction settings differ from model')
            x,y,intervals=dataset(recording,window)
            probs=model.predict_proba(x)
            records=[dict(start=s,end=e,probs=dict(zip(LABELS,p.tolist()))) for (s,e),p in zip(intervals,probs)]
            item=dict(id=row['id'],participant=row['participant'],split=row['split'])
            # Majority-window fit mirrors the training target; duration metrics
            # below match the validation pipeline and preserve mixed intervals.
            cm=np.zeros((2,2));np.add.at(cm,(y.argmax(1),probs.argmax(1)),1)
            item['majority_window_metrics']=dict(units='overlapping windows',**metrics(cm))
            for name,threshold in [('baseline',.5),('selected',bundle['threshold'])]:
                score=evaluate_segments(segments(records,recording[2]['duration'],threshold),recording[3])
                item[name]=dict(threshold=threshold,**score)
                sums[row['split']][name]+=np.asarray(score['confusion'])
                print_line(window,row['split'],row['id'],threshold,score)
            result['recordings'].append(item)
        for split,groups in sums.items():
            result['pooled'][split]={}
            for name,cm in groups.items():
                threshold=.5 if name=='baseline' else bundle['threshold']
                score=dict(units='seconds',duration=float(cm.sum()),**metrics(cm))
                result['pooled'][split][name]=dict(threshold=threshold,**score)
                print_line(window,split,'POOLED',threshold,score)
        report['models'].append(result)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(f'Saved {out}. No training or threshold selection performed; test data not loaded.',flush=True)
    return report


def print_line(window,split,recording,threshold,score):
    c=score['per_class']['off_task']
    print(f'{window:>2}s {split:5} {recording:8} {threshold:.2f} {c["precision"]:.4f} {c["recall"]:.4f} {c["f1"]:.4f} {score["macro_f1"]:.4f} {score["accuracy"]:.4f}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings',default='scholar_paths.json')
    p.add_argument('--run-name',default='rf_shoulders_experiment02')
    p.add_argument('--out',help='Default: training_performance.json in the run directory')
    p.add_argument('--jobs',type=int,default=int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    a=p.parse_args()
    if a.jobs<1 or not a.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in a.run_name):
        p.error('Require positive jobs and a simple run name')
    settings=json.loads(Path(a.settings).read_text())
    directory=Path(settings['scratch'])/'runs'/a.run_name
    run(directory,settings['cache_dir'],a.out or directory/'training_performance.json',a.jobs)


if __name__=='__main__':main()
