import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from mp_pipeline.rf_holdout import run, folds
from test_pipeline import eaf


class HoldoutTests(unittest.TestCase):
    def test_participant_grouping(self):
        rows=[dict(id=str(i),participant=p,split=s) for i,(p,s) in enumerate([
            ('A','train'),('A','train'),('B','train'),('C','train'),('V','val'),('T','test')])]
        for person,train,held in folds(rows):
            self.assertTrue(all(r['participant']!=person for r in train))
            self.assertTrue(all(r['participant']==person for r in held))
            self.assertEqual({r['split'] for r in train+held},{'train'})
            if person=='A': self.assertEqual(len(held),2)

    def test_six_fits_without_validation_or_test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);cache=base/'cache';cache.mkdir();rows=[]
            for i,split in enumerate(['train','train','train','val','test']):
                video=base/f'{i}.mp4';annotation=base/f'{i}.eaf'
                rows.append(dict(id=str(i),participant=str(i),video=str(video),eaf=str(annotation),split=split,annotations_complete=True))
                if split!='train': continue
                eaf(annotation,[(0,10,'D0')])
                pose=np.random.default_rng(i).random((200,33,5),dtype=np.float32);pose[:,:,4]=1
                meta=dict(version=1,video=str(video),duration=20,sample_fps=10,model_sha256='synthetic',confidence_threshold=.5,mediapipe_version='synthetic')
                np.savez_compressed(cache/f'{i}.npz',pose=pose,timestamps=np.arange(200)/10,metadata=json.dumps(meta))
            m=base/'m.json';m.write_text(json.dumps(rows));out=base/'run'
            with contextlib.redirect_stdout(io.StringIO()):report=run(m,cache,out,trees=3,jobs=1)
            self.assertEqual(len(list(out.glob('*.joblib'))),6)
            self.assertFalse(report['validation_loaded']);self.assertFalse(report['test_loaded'])
            for window in report['windows']:
                self.assertEqual({f['held_out_participant'] for f in window['folds']},{'0','1','2'})
                self.assertAlmostEqual(window['pooled']['duration'],60)
                for fold in window['folds']:
                    self.assertTrue(set(fold['training_ids']).isdisjoint(fold['held_out_ids']))
                    self.assertEqual(len(fold['training_participants']),2)
            with self.assertRaises(FileExistsError):run(m,cache,out,trees=3,jobs=1)
