"""CPU Random Forest comparison on cached poses; test split is never opened."""
import argparse
import json
import os
from pathlib import Path
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from .data import annotations, coverage, digest, load_cache, manifest, windows, LABELS
from .predict import segments
from .evaluate import evaluate_segments
from .event_timing import event_timing


# Pose indices 0..22 cover head, shoulders, arms and coarse hand landmarks.
UPPER_JOINTS = tuple(range(23))
FEATURE_SCHEMA = 'shoulder-upper-body-summary-v2'
MIN_SHOULDER_WIDTH = 0.001


def shoulder_features(pose):
    """Normalize raw cached poses, independent of which non-reference joints exist.

    Shoulder midpoint and 3D shoulder distance define the frame reference.
    Missing/degenerate references invalidate the entire frame: no imputation and
    no velocity across these gaps. Lower-body joints never enter features.
    """
    pose = pose.astype(np.float32)
    delta = pose[:,11,:3] - pose[:,12,:3]
    scale = np.linalg.norm(delta,axis=1)
    reference = (pose[:,11,4]>0) & (pose[:,12,4]>0) & (scale>=MIN_SHOULDER_WIDTH)
    valid = (pose[:,:,4]>0) & reference[:,None]
    valid[:,23:] = False
    center = (pose[:,11,:3]+pose[:,12,:3])/2
    out = np.zeros_like(pose)
    xyz = (pose[:,:,:3]-center[:,None,:])/np.maximum(scale,MIN_SHOULDER_WIDTH)[:,None,None]
    out[:,:,:3] = np.where(valid[:,:,None],xyz,0)
    out[:,:,3] = np.where(valid,pose[:,:,3],0)
    out[:,:,4] = valid
    return out.transpose(2,0,1)


def summary(values, valid):
    values = np.asarray(values)
    selected = values[np.asarray(valid)]
    return [float(selected.mean()), float(selected.std())] if selected.size else [0., 0.]


def describe(x, fps):
    """Masked posture/motion summaries; never differentiate across missing frames."""
    valid = x[4] > 0
    result = []
    for joint in UPPER_JOINTS:
        result.append(float(valid[:, joint].mean()))
        for channel in range(4):
            result.extend(summary(x[channel, :, joint], valid[:, joint]))
        speed = np.linalg.norm(np.diff(x[:3, :, joint], axis=1), axis=0)*fps
        result.extend(summary(speed, valid[1:, joint] & valid[:-1, joint]))
    # Relative head, shoulder and wrist position vectors.
    for a,b in [(0,11),(0,12),(11,12),(15,11),(16,12),(15,0),(16,0)]:
        mask = valid[:,a] & valid[:,b]
        delta = x[:3,:,a]-x[:3,:,b]
        for channel in range(3):
            result.extend(summary(delta[channel],mask))
        result.extend(summary(np.linalg.norm(delta,axis=0),mask))
    # Elbow and shoulder angle cosines, invariant to global orientation.
    for a,b,c in [(11,13,15),(12,14,16),(13,11,12),(14,12,11)]:
        u,v = x[:3,:,a]-x[:3,:,b], x[:3,:,c]-x[:3,:,b]
        denom = np.linalg.norm(u,axis=0)*np.linalg.norm(v,axis=0)
        cosine = np.sum(u*v,axis=0)/np.maximum(denom,1e-8)
        result.extend(summary(cosine,valid[:,a]&valid[:,b]&valid[:,c]&(denom>1e-8)))
    return np.asarray(result,dtype=np.float32)


def diagnostics(pose):
    valid = pose[:,:,4] > 0
    return dict(sampled_frames=len(pose), any_landmark_fraction=float(valid.any(1).mean()),
                upper_body_complete_fraction=float(valid[:,[0,11,12,13,14,15,16]].all(1).mean()),
                per_joint_valid_fraction=valid.mean(0).tolist(),
                shoulder_reference_valid_fraction=float(shoulder_features(pose)[4,:,11].mean()),
                mean_valid_confidence=float(pose[:,:,3][valid].mean()) if valid.any() else 0.)


def load_recording(row, cache_dir):
    pose,times,meta = load_cache(Path(cache_dir)/(row['id']+'.npz'))
    if Path(meta['video']).resolve() != Path(row['video']).resolve():
        raise ValueError('Cache video does not match manifest')
    stat = Path(row['video']).stat() if Path(row['video']).exists() else None
    if stat and (stat.st_size != meta['source_size'] or stat.st_mtime_ns != meta['source_mtime_ns']):
        raise ValueError('Video changed since extraction')
    events = annotations(row['eaf'],meta['duration'],row.get('tier','default'),row['video'])
    return pose,times,meta,events


def dataset(recording, window):
    pose,times,meta,events = recording
    entries=list(windows(pose,times,meta['duration'],window,window/2,meta['sample_fps'],transform=shoulder_features))
    x=np.stack([describe(v,meta['sample_fps']) for s,e,v in entries])
    y=np.stack([coverage(events,s,e) for s,e,v in entries])
    return x,y,[(s,e) for s,e,v in entries]


def choose_threshold(records, duration, events):
    reports=[]
    for t in np.linspace(0,1,101):
        report=evaluate_segments(segments(records,duration,float(t)),events)
        reports.append(dict(threshold=float(t),**report))
    best=max(reports,key=lambda r:(r['per_class']['off_task']['f1'],r['macro_f1'],-abs(r['threshold']-.5),r['threshold']))
    return dict(baseline=reports[50],selected=best,sweep=reports)


def run(manifest_path, cache_dir, out_dir, trees=300, jobs=4):
    rows=manifest(manifest_path)
    train=[r for r in rows if r['split']=='train']; val=[r for r in rows if r['split']=='val']
    if not train or len(val)!=1:
        raise ValueError('Require training participants and exactly one validation recording')
    out=Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new empty run directory')
    out.mkdir(parents=True,exist_ok=True)
    loaded={r['id']:load_recording(r,cache_dir) for r in train+val}
    signature_keys=['sample_fps','model_sha256','confidence_threshold','mediapipe_version']
    if len({tuple(v[2][k] for k in signature_keys) for v in loaded.values()})!=1:
        raise ValueError('All caches must use identical extraction settings')
    quality={r['id']:dict(split=r['split'],**diagnostics(loaded[r['id']][0])) for r in train+val}
    (out/'landmark_quality.json').write_text(json.dumps(quality,indent=2))
    config=dict(labels=LABELS,feature_schema=FEATURE_SCHEMA,seed=42,
                preprocessing=dict(reference='shoulder midpoint and 3D distance',
                                   minimum_shoulder_width=MIN_SHOULDER_WIDTH,
                                   joints=list(UPPER_JOINTS),invalid_reference='mask entire frame'),
                objective='validation duration-based off_task F1',
                threshold_ties='macro F1, closest to 0.5, then higher threshold',
                window_ties='macro F1, then shorter window',
                target='majority duration per window; ties off_task',
                manifest=rows,manifest_sha256=digest(manifest_path),
                eaf_sha256={r['id']:digest(r['eaf']) for r in train+val},
                extraction={k:next(iter(loaded.values()))[2][k] for k in signature_keys},
                sklearn_version=sklearn.__version__,numpy_version=np.__version__)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    comparison=[]
    for window in [5,10]:
        print(f'Preparing {window}-second windows',flush=True)
        batches=[dataset(loaded[r['id']],window) for r in train]
        x=np.concatenate([b[0] for b in batches]); targets=np.concatenate([b[1] for b in batches])
        y=targets.argmax(1)
        counts=np.bincount(y,minlength=2)
        if np.any(counts==0): raise ValueError('Training windows must contain both majority classes')
        model=RandomForestClassifier(n_estimators=trees,max_depth=12,min_samples_leaf=5,
                                     class_weight='balanced',random_state=42,n_jobs=jobs)
        model.fit(x,y)
        vx,vy,intervals=dataset(loaded[val[0]['id']],window)
        probs=model.predict_proba(vx)
        records=[dict(start=s,end=e,probs=dict(zip(LABELS,p.tolist()))) for (s,e),p in zip(intervals,probs)]
        duration=loaded[val[0]['id']][2]['duration']; events=loaded[val[0]['id']][3]
        tuning=choose_threshold(records,duration,events)
        threshold=tuning['selected']['threshold']
        predicted=segments(records,duration,threshold)
        result=dict(window_sec=window,stride_sec=window/2,training_class_counts=counts.tolist(),
                    validation_recording=val[0]['id'],**tuning)
        result['event_timing_buffer2']=event_timing(predicted,events,2)
        prefix=out/f'rf_{window}s'
        Path(str(prefix)+'.validation.json').write_text(json.dumps(result,indent=2))
        Path(str(prefix)+'.windows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        Path(str(prefix)+'.segments.json').write_text(json.dumps(predicted,indent=2))
        joblib.dump(dict(model=model,config=config,window_sec=window,stride_sec=window/2,
                         threshold=threshold),str(prefix)+'.joblib')
        comparison.append({k:v for k,v in result.items() if k not in ['sweep','event_timing_buffer2']})
        print(f'{window}s: threshold={threshold:.2f}, off_task F1={tuning["selected"]["per_class"]["off_task"]["f1"]:.4f}',flush=True)
    best=max(comparison,key=lambda r:(r['selected']['per_class']['off_task']['f1'],r['selected']['macro_f1'],-r['window_sec']))
    report=dict(objective=config['objective'],selected_window_sec=best['window_sec'],
                selected_threshold=best['selected']['threshold'],
                selected_model=f'rf_{best["window_sec"]}s.joblib',comparison=comparison,
                test_loaded=False)
    (out/'comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    print(f'Saved comparison and landmark diagnostics to {out}. Test split was not loaded.',flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings',default='scholar_paths.json')
    p.add_argument('--run-name',default='rf_shoulders_experiment02')
    p.add_argument('--jobs',type=int,default=int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    a=p.parse_args()
    if a.jobs<1 or not a.run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in a.run_name):
        p.error('Require positive jobs and a simple run name')
    settings=json.loads(Path(a.settings).read_text())
    run(settings['manifest'],settings['cache_dir'],Path(settings['scratch'])/'runs'/a.run_name,jobs=a.jobs)


if __name__=='__main__':main()
