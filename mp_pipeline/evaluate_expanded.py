"""Evaluate the fixed ST-GCN checkpoint at threshold 0.50 on val/test participants."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from .data import manifest, load_cache, digest, annotations
from .evaluate import evaluate_segments, metrics
from .event_timing import event_timing


def summarize(records):
    cm = sum((np.asarray(r['duration_metrics']['confusion']) for r in records),np.zeros((2,2)))
    result = metrics(cm)
    result.update(units='seconds',duration=float(cm.sum()),participants=[r['id'] for r in records],
                  participant_mean_off_task_f1=float(np.mean([r['duration_metrics']['per_class']['off_task']['f1'] for r in records])),
                  false_alarm_minutes=float(cm[1,0]/60),missed_off_task_minutes=float(cm[0,1]/60),
                  always_on_task_accuracy=float(cm[1].sum()/cm.sum()))
    return result


def run(settings, run_name, device='cuda'):
    if not run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_name):
        raise ValueError('Use a simple run name')
    config=json.loads(Path(settings).read_text())
    if config['experiment']!='stgcn_expanded':raise ValueError('Expected stgcn_expanded settings')
    directory=Path(config['scratch'])/'runs'/run_name
    checkpoint=directory/'best.pt'
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if digest(config['manifest'])!=saved['config']['manifest_sha256']:
        raise ValueError('Evaluation manifest differs from training')
    rows=manifest(config['manifest'])
    selected=[r for r in rows if r['split'] in ['val','test']]
    if not selected:raise ValueError('No evaluation participants')
    output=directory/'evaluation'
    output.mkdir(exist_ok=False)
    report=dict(checkpoint_sha256=digest(checkpoint),selected_epoch=saved['epoch'],
                threshold=0.5,threshold_policy='Fixed before evaluation; no test tuning',
                checkpoint_selection='Pooled validation fractional-window macro F1',
                training_sampling=saved['config'].get('training_sampling',dict(mode='natural')),
                note='P8 was previously inspected. P39/P71 were fresh for experiment04 only; follow-up runs reuse inspected evaluation participants. Unannotated time assumes on_task.',recordings=[])
    for row in selected:
        cache=Path(config['cache_dir'])/(row['id']+'.npz')
        _,_,meta=load_cache(cache)
        stat=Path(row['video']).stat()
        if (Path(meta['video']).resolve()!=Path(row['video']).resolve()
                or (meta['source_size'],meta['source_mtime_ns'])!=(stat.st_size,stat.st_mtime_ns)):
            raise ValueError(f'Cache source mismatch: {row["id"]}')
        if row['split']=='val' and digest(row['eaf'])!=saved['config']['eaf_sha256'][row['id']]:
            raise ValueError('Validation annotations changed after training')
        prefix=output/row['id']
        subprocess.run([sys.executable,'-m','mp_pipeline.predict','--cache',str(cache),
                        '--checkpoint',str(checkpoint),'--out-prefix',str(prefix),
                        '--off-task-threshold','0.5','--device',device],check=True)
        segments=json.loads(Path(str(prefix)+'.segments.json').read_text())
        events=annotations(row['eaf'],meta['duration'],row.get('tier','default'),row['video'])
        score=evaluate_segments(segments,events)
        item=dict(id=row['id'],split=row['split'],previously_inspected_test=row['id']=='P8',
                  eaf_sha256=digest(row['eaf']),duration_metrics=score,
                  event_timing_exact=event_timing(segments,events,0),
                  event_timing_5s=event_timing(segments,events,5))
        report['recordings'].append(item)
        (output/(row['id']+'.metrics.json')).write_text(json.dumps(item,indent=2)+'\n')
        off=score['per_class']['off_task']
        print(f'{row["split"]} {row["id"]}: precision={off["precision"]:.4f}, recall={off["recall"]:.4f}, F1={off["f1"]:.4f}',flush=True)
    groups=dict(validation=[r for r in report['recordings'] if r['split']=='val'],
                all_tests=[r for r in report['recordings'] if r['split']=='test'],
                fresh_tests=[r for r in report['recordings'] if r['split']=='test' and not r['previously_inspected_test']],
                historical_P8=[r for r in report['recordings'] if r['id']=='P8'])
    report['pooled']={name:summarize(records) for name,records in groups.items() if records}
    (output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['pooled'],indent=2),flush=True)
    print(f'Saved {output}/comparison.json')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings',required=True);p.add_argument('--run-name',required=True)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    a=p.parse_args();run(a.settings,a.run_name,a.device)
