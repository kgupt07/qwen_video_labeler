import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch
from .data import load_cache, windows, IDS, LABELS, VERSION
from .model import STGCN
from .train import device

NAMES=LABELS


def segments(records,duration,off_task_threshold=0.5):
    if not math.isfinite(off_task_threshold) or not 0 <= off_task_threshold <= 1:
        raise ValueError("off_task_threshold must be between zero and one")
    # Exact overlap weighting for partial seconds; no fabricated missing-bin labels.
    n=math.ceil(duration);acc=np.zeros((n,len(LABELS)));weight=np.zeros(n)
    for r in records:
        for i in range(int(r['start']), min(math.ceil(r['end']),n)):
            amount=max(0,min(i+1,r['end'])-max(i,r['start']))
            acc[i]+=amount*np.array([r['probs'][k] for k in IDS]);weight[i]+=amount
    if np.any(weight==0):raise ValueError('Prediction coverage gap')
    probabilities=acc/weight[:,None];pred=np.where(probabilities[:,0] >= off_task_threshold,0,1)
    rows=[]
    for i,k in enumerate(pred):
        if rows and rows[-1]['label_id']==IDS[k]:rows[-1]['end_sec']=min(i+1,duration)
        else:rows.append(dict(start_sec=float(i),end_sec=min(i+1,duration),label_id=IDS[k],label=NAMES[k]))
    for r in rows:
        k=IDS.index(r['label_id']);s=int(r['start_sec']);e=math.ceil(r['end_sec'])
        widths=np.minimum(np.arange(s,e)+1,duration)-np.arange(s,e)
        r['mean_prob']=float(np.average(probabilities[s:e,k],weights=widths))
        for key in ['start','end']:
            t=int(round(r[key+'_sec']));r[key]=f'{t//3600:02}:{t%3600//60:02}:{t%60:02}'
    return rows


def main():
    p=argparse.ArgumentParser(description='Predict cached poses using a trained ST-GCN.')
    p.add_argument('--cache',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--out-prefix',required=True);p.add_argument('--stride-sec',type=float)
    p.add_argument('--off-task-threshold',type=float,default=0.5)
    p.add_argument('--device',default='auto');a=p.parse_args()
    if not math.isfinite(a.off_task_threshold) or not 0 <= a.off_task_threshold <= 1:
        p.error('--off-task-threshold must be between zero and one')
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    config=checkpoint['config']
    if config['version']!=VERSION or config['labels']!=LABELS or config['model']!='compact-stgcn-binary-v1':
        raise ValueError('Incompatible checkpoint')
    pose,times,meta=load_cache(a.cache)
    if any(meta[k]!=v for k,v in config['extraction'].items()):
        raise ValueError('Landmark extraction settings differ from training')
    dev=device(a.device);model=STGCN().to(dev);model.load_state_dict(checkpoint['state_dict']);model.eval()
    prefix=Path(a.out_prefix);prefix.parent.mkdir(parents=True,exist_ok=True)
    suffixes=['.windows.jsonl','.segments.json','.segments.csv','.metadata.json']
    if any(Path(str(prefix)+s).exists() for s in suffixes):raise FileExistsError('Use a fresh output prefix')
    records=[]
    with torch.no_grad():
        for s,e,x in windows(pose,times,meta['duration'],config['window_sec'],
                             a.stride_sec if a.stride_sec is not None else config['stride_sec'],meta['sample_fps']):
            probs=model(torch.from_numpy(x)[None].to(dev)).softmax(1)[0].cpu().tolist()
            records.append(dict(start=s,end=e,probs=dict(zip(IDS,probs)),pred=IDS[0 if probs[0] >= a.off_task_threshold else 1]))
    rows=segments(records,meta['duration'],a.off_task_threshold)
    Path(str(prefix)+'.windows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    Path(str(prefix)+'.segments.json').write_text(json.dumps(rows,indent=2))
    with open(str(prefix)+'.segments.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    from .data import digest
    Path(str(prefix)+'.metadata.json').write_text(json.dumps(dict(checkpoint_sha256=digest(a.checkpoint),
        cache_metadata=meta,arguments=vars(a),smoothing=False,min_segment_sec=0,
        seen_in_training_or_validation=any(Path(r['video']).resolve()==Path(meta['video']).resolve() and r['split'] in ['train','val'] for r in config['manifest'])),indent=2))
    print(f'Saved {len(records)} windows and {len(rows)} segments to {prefix}.*')


if __name__=='__main__':main()
