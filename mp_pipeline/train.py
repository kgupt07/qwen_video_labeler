import argparse
import json
import random
import importlib.metadata
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .data import manifest, annotations, coverage, load_cache, windows, LABELS, VERSION, digest
from .model import STGCN
from .evaluate import metrics


class WindowDataset(Dataset):
    def __init__(self, rows, cache_dir, window, stride):
        self.items=[]; self.metadata=[]
        for row in rows:
            pose,times,meta=load_cache(Path(cache_dir)/(row['id']+'.npz'))
            if Path(meta['video']).resolve() != Path(row['video']).resolve():
                raise ValueError('Cache video does not match manifest')
            if Path(row['video']).exists():
                stat=Path(row['video']).stat()
                if stat.st_size != meta['source_size'] or stat.st_mtime_ns != meta['source_mtime_ns']:
                    raise ValueError('Video changed since landmark extraction; regenerate cache')
            events=annotations(row['eaf'],meta['duration'],row.get('tier','default'),row['video'])
            self.metadata.append(meta)
            for s,e,x in windows(pose,times,meta['duration'],window,stride,meta['sample_fps']):
                self.items.append((x,coverage(events,s,e)))
        if not self.items:raise ValueError('No windows in selected split')

    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        x,y=self.items[i];return torch.from_numpy(x),torch.from_numpy(y)


def device(name):
    if name=='auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def balanced_indices(targets, seed, epoch):
    """Equal majority-label window counts; sample without replacement each epoch."""
    targets=np.asarray(targets)
    if targets.ndim!=2 or targets.shape[1]!=2 or not np.isfinite(targets).all():
        raise ValueError('Expected finite two-class targets')
    labels=targets.argmax(1)  # A 50/50 mixed window belongs to off_task for sampling only.
    pools=[np.flatnonzero(labels==i) for i in range(2)]
    count=min(map(len,pools))
    if not count:raise ValueError('Balanced sampling needs both majority-window classes')
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]))
    indices=np.concatenate([rng.choice(pool,count,replace=False) for pool in pools])
    rng.shuffle(indices)
    return indices.tolist()


def main():
    p=argparse.ArgumentParser(description='Train compact ST-GCN; validation selects checkpoint; test remains untouched.')
    p.add_argument('--manifest',required=True);p.add_argument('--cache-dir',default='landmarks')
    p.add_argument('--out-dir',required=True);p.add_argument('--window-sec',type=float,default=10)
    p.add_argument('--stride-sec',type=float,default=5);p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='auto')
    p.add_argument('--sampling',choices=['natural','balanced'],default='natural',
                   help='Balanced: equal majority-label training windows, unweighted fractional loss; val/test unchanged.')
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.lr<=0:p.error('epochs, batch-size, lr must be positive')
    rows=manifest(a.manifest)
    train_rows=[r for r in rows if r['split']=='train'];val_rows=[r for r in rows if r['split']=='val']
    if not train_rows or not val_rows:raise ValueError('Separate train and val participants are required')
    out=Path(a.out_dir)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new, empty run directory')
    out.mkdir(parents=True,exist_ok=True)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    train=WindowDataset(train_rows,a.cache_dir,a.window_sec,a.stride_sec)
    val=WindowDataset(val_rows,a.cache_dir,a.window_sec,a.window_sec)
    signatures={(m['sample_fps'],m['model_sha256'],m['confidence_threshold'],m['mediapipe_version']) for m in train.metadata+val.metadata}
    if len(signatures)!=1:raise ValueError('All caches must use identical extraction settings/version')
    targets=np.asarray([y for x,y in train.items])
    support=targets.sum(axis=0)
    if np.any(support==0):raise ValueError(f'Training split lacks classes: {[LABELS[i] for i in np.where(support==0)[0]]}')
    # Inverse square-root frequency weights calculated from training targets only.
    weights=(support.sum()/support)**0.5;weights/=weights.mean()
    counts=np.bincount(targets.argmax(1),minlength=2)
    if a.sampling=='balanced':
        balanced_indices(targets,a.seed,0)  # Fail before training if a pool is empty.
        # Sampling already balances exposure; do not also apply imbalance weights.
        weights=np.ones(len(LABELS),dtype=np.float32)
    sampling=dict(mode=a.sampling,majority_class_counts=counts.tolist(),
                  windows_per_epoch=int(2*counts.min()) if a.sampling=='balanced' else len(train),
                  replacement=False,balanced_by='majority-window label, not exact seconds',
                  mixed_targets='Original fractional targets retained; argmax tie goes to off_task')
    print('Training sampling: '+json.dumps(sampling),flush=True)
    dev=device(a.device);model=STGCN().to(dev);w=torch.tensor(weights,dtype=torch.float32,device=dev)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    loader=DataLoader(train,batch_size=a.batch_size,shuffle=True)
    validation=DataLoader(val,batch_size=a.batch_size)
    config=dict(version=VERSION,labels=LABELS,window_sec=a.window_sec,stride_sec=a.stride_sec,
        extraction={k:train.metadata[0][k] for k in ['sample_fps','model_sha256','confidence_threshold','mediapipe_version']},
        preprocessing='frame-centroid-rms-xyz-confidence-mask-v1',model='compact-stgcn-binary-v1',
        arguments=vars(a),manifest=rows,manifest_sha256=digest(a.manifest),
        eaf_sha256={r['id']:digest(r['eaf']) for r in train_rows+val_rows},
        class_weights=weights.tolist(),training_support_windows=support.tolist(),
        training_sampling=sampling,
        versions={k:importlib.metadata.version(k) for k in ['torch','numpy']})
    (out/'config.json').write_text(json.dumps(config,indent=2))
    best=-1;history=[]
    for epoch in range(a.epochs):
        if a.sampling=='balanced':
            loader=DataLoader(train,batch_size=a.batch_size,sampler=balanced_indices(targets,a.seed,epoch))
        model.train();total=0;seen=0
        epoch_counts=np.zeros(2,dtype=int);epoch_mass=np.zeros(2)
        for x,y in loader:
            seen+=len(x)
            epoch_counts+=np.bincount(y.numpy().argmax(1),minlength=2)
            epoch_mass+=y.numpy().sum(axis=0)
            x=x.to(dev);y=y.to(dev);opt.zero_grad()
            weighted=y*w
            loss=-(weighted*model(x).log_softmax(1)).sum()/weighted.sum()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            total+=loss.item()*len(x)
        model.eval();cm=np.zeros((len(LABELS),len(LABELS)))
        with torch.no_grad():
            for x,y in validation:
                pred=model(x.to(dev)).argmax(1).cpu().numpy()
                # Fractional reference mass preserves mixed-window labels.
                for target,k in zip(y.numpy(),pred):cm[:,k]+=target
        report=metrics(cm);report.update(epoch=epoch+1,train_loss=total/seen,units='fractional window mass',
            training_windows_seen=seen,training_majority_class_counts=epoch_counts.tolist(),
            training_fractional_target_mass=epoch_mass.tolist())
        history.append(report);(out/'history.json').write_text(json.dumps(history,indent=2))
        if report['macro_f1']>best:
            best=report['macro_f1']
            state={k:v.detach().cpu() for k,v in model.state_dict().items()}
            torch.save(dict(state_dict=state,config=config,epoch=epoch+1),out/'best.pt')
        print(f'Epoch {epoch+1}: loss={total/seen:.4f}, val macro F1={report["macro_f1"]:.4f}, train windows={seen}, class counts={epoch_counts.tolist()}',flush=True)
    print(f'Saved {out}/best.pt. Test participants were not loaded.')


if __name__=='__main__':main()
