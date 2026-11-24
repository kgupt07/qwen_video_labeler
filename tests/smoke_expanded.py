"""CPU integration: multi-participant validation and fresh/historical test reporting."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_pipeline import eaf


def main():
    sampling='balanced' if '--balanced' in sys.argv else 'natural'
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp);cache=base/'landmarks';cache.mkdir();rows=[]
        for i,(recording,split) in enumerate([('train','train'),('v1','val'),('v2','val'),('P8','test'),('t1','test'),('t2','test')]):
            video=base/(recording+'.mp4');video.touch();annotation=base/(recording+'.eaf')
            eaf(annotation,[(0,2,'B0'),(2,4,'D0')])
            rows.append(dict(id=recording,participant=recording,video=str(video),eaf=str(annotation),split=split,annotations_complete=True))
            pose=np.random.default_rng(i).random((80,33,5),dtype=np.float32);pose[:,:,4]=1
            meta=dict(version=1,video=str(video),duration=8,sample_fps=10,source_size=0,source_mtime_ns=video.stat().st_mtime_ns,
                      model_sha256='synthetic',confidence_threshold=.5,mediapipe_version='synthetic')
            # Test caches are deliberately absent until AFTER training finishes.
            if split!='test':np.savez_compressed(cache/(recording+'.npz'),pose=pose,timestamps=np.arange(80)/10,metadata=json.dumps(meta))
        manifest=base/'manifest.json';manifest.write_text(json.dumps(rows))
        env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
        subprocess.run([sys.executable,'-m','mp_pipeline.train','--manifest',str(manifest),'--cache-dir',str(cache),
                        '--out-dir',str(base/'runs/smoke'),'--window-sec','2','--stride-sec','1','--epochs','1',
                        '--batch-size','4','--device','cpu','--sampling',sampling],env=env,check=True)
        training_config=json.loads((base/'runs/smoke/config.json').read_text())
        history=json.loads((base/'runs/smoke/history.json').read_text())
        assert training_config['training_sampling']['mode']==sampling
        if sampling=='balanced':
            assert training_config['class_weights']==[1.,1.]
            counts=history[0]['training_majority_class_counts']
            assert counts[0]==counts[1] and counts[0]>0
            assert history[0]['training_windows_seen']==sum(counts)
        for row in rows:
            if row['split']=='test':
                meta.update(video=row['video'],source_mtime_ns=Path(row['video']).stat().st_mtime_ns)
                np.savez_compressed(cache/(row['id']+'.npz'),pose=pose,timestamps=np.arange(80)/10,metadata=json.dumps(meta))
        settings=base/'settings.json';settings.write_text(json.dumps(dict(experiment='stgcn_expanded',manifest=str(manifest),scratch=str(base),cache_dir=str(cache))))
        subprocess.run([sys.executable,'-m','mp_pipeline.evaluate_expanded','--settings',str(settings),'--run-name','smoke','--device','cpu'],env=env,check=True)
        report=json.loads((base/'runs/smoke/evaluation/comparison.json').read_text())
        assert report['threshold']==.5
        assert report['training_sampling']['mode']==sampling
        assert len(report['recordings'])==5
        assert report['pooled']['fresh_tests']['participants']==['t1','t2']
        assert report['pooled']['fresh_tests']['duration']==16
        assert report['pooled']['historical_P8']['duration']==8
        assert report['pooled']['validation']['duration']==16
        assert report['pooled']['all_tests']['duration']==24
        print('Expanded CPU smoke passed: training excludes test caches; multi-participant evaluation and pooling verified.')


if __name__=='__main__':main()
