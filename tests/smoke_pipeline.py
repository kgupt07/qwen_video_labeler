"""Synthetic CLI integration test; no videos, weights download, or accuracy claim."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from test_pipeline import eaf


def main():
    with tempfile.TemporaryDirectory() as d:
        base=Path(d);cache=base/'cache';cache.mkdir();rows=[]
        for i,split in enumerate(['train','val','test']):
            video=base/f'{i}.mp4';annotation=base/f'{i}.eaf'
            eaf(annotation,[(0,2,'B0'),(2,4,'D0'),(4,6,'D1')])
            rows.append(dict(id=str(i),participant=f'P{i}',video=str(video),eaf=str(annotation),split=split,annotations_complete=True))
            rng=np.random.default_rng(i)
            pose=rng.random((80,33,5),dtype=np.float32);pose[:,:,4]=1
            meta=dict(version=1,video=str(video),duration=8,sample_fps=10,source_size=0,source_mtime_ns=0,
                model_sha256='synthetic',confidence_threshold=.5,mediapipe_version='synthetic')
            np.savez_compressed(cache/f'{i}.npz',pose=pose,timestamps=np.arange(80)/10,metadata=json.dumps(meta))
        m=base/'manifest.json';m.write_text(json.dumps(rows))
        def run(module,*args):
            subprocess.run([sys.executable,'-m',module,*map(str,args)],check=True,
                           env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        run('mp_pipeline.train','--manifest',m,'--cache-dir',cache,'--out-dir',base/'run',
            '--window-sec',2,'--stride-sec',1,'--epochs',1,'--batch-size',4,'--device','cpu')
        run('mp_pipeline.predict','--cache',cache/'2.npz','--checkpoint',base/'run/best.pt',
            '--out-prefix',base/'pred','--device','cpu')
        run('mp_pipeline.evaluate','--segments',base/'pred.segments.json','--eaf',base/'2.eaf',
            '--annotations-complete','--out',base/'metrics.json')
        run('mp_pipeline.predict','--cache',cache/'1.npz','--checkpoint',base/'run/best.pt',
            '--out-prefix',base/'val','--device','cpu')
        run('mp_pipeline.tune_threshold','--prediction-prefix',base/'val',
            '--checkpoint',base/'run/best.pt','--out',base/'threshold.json')
        tuning=json.loads((base/'threshold.json').read_text())
        assert tuning['validation_recording']=='1'
        assert tuning['selected']['macro_f1'] >= tuning['baseline']['macro_f1']
        run('mp_pipeline.predict','--cache',cache/'2.npz','--checkpoint',base/'run/best.pt',
            '--out-prefix',base/'tuned','--device','cpu','--off-task-threshold',tuning['threshold'])
        report=json.loads((base/'metrics.json').read_text())
        assert report['duration']==8
        assert set(report['per_class']) == {'off_task','on_task'}
        assert len(report['confusion']) == 2
        predictions=json.loads((base/'pred.segments.json').read_text())
        assert all(r['label_id'] in ['off_task','on_task'] for r in predictions)
        meta=json.loads((base/'pred.metadata.json').read_text())
        assert not meta['seen_in_training_or_validation']
        print('Synthetic training, checkpoint loading, held-out prediction, and evaluation passed.')


if __name__=='__main__':main()
