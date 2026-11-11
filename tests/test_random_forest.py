import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
from mp_pipeline.random_forest import describe, diagnostics, run, dataset
from test_pipeline import eaf


class RandomForestTests(unittest.TestCase):
    def test_missing_frames_do_not_create_motion(self):
        x=np.zeros((5,4,33),dtype=np.float32)
        self.assertTrue(np.isfinite(describe(x,10)).all())
        x[4,[0,2],:]=1
        x[0,0,:]=1; x[0,2,:]=100
        f=describe(x,10)
        # First joint: valid fraction, four channels' mean/std, speed mean/std.
        np.testing.assert_array_equal(f[9:11],[0,0])
        self.assertEqual(f[0],.5)
        pose=x.transpose(1,2,0)
        self.assertEqual(diagnostics(pose)['any_landmark_fraction'],.5)

    def test_full_comparison_never_opens_test_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); cache=base/'cache';cache.mkdir();rows=[]
            for i,split in enumerate(['train','val','test']):
                video=base/f'{i}.mp4'; annotation=base/f'{i}.eaf'
                rows.append(dict(id=str(i),participant=str(i),video=str(video),eaf=str(annotation),split=split,annotations_complete=True))
                if split=='test': continue  # Neither cache nor annotation exists.
                eaf(annotation,[(0,10,'D0')])
                pose=np.random.default_rng(i).random((200,33,5),dtype=np.float32)
                pose[:,:,4]=1
                meta=dict(version=1,video=str(video),duration=20,sample_fps=10,
                          model_sha256='synthetic',confidence_threshold=.5,mediapipe_version='synthetic')
                np.savez_compressed(cache/f'{i}.npz',pose=pose,timestamps=np.arange(200)/10,metadata=json.dumps(meta))
            m=base/'manifest.json';m.write_text(json.dumps(rows));out=base/'run'
            with contextlib.redirect_stdout(io.StringIO()):
                report=run(m,cache,out,trees=5,jobs=1)
            self.assertFalse(report['test_loaded'])
            self.assertEqual([r['window_sec'] for r in report['comparison']],[5,10])
            quality=json.loads((out/'landmark_quality.json').read_text())
            self.assertEqual(set(quality),{'0','1'})
            for r in report['comparison']:
                self.assertGreaterEqual(r['selected']['per_class']['off_task']['f1'],r['baseline']['per_class']['off_task']['f1'])
            saved=joblib.load(out/report['selected_model'])
            self.assertEqual(saved['model'].class_weight,'balanced')
            self.assertEqual(saved['threshold'],report['selected_threshold'])
            self.assertEqual(saved['model'].predict_proba(np.zeros((1,435))).shape,(1,2))
            with self.assertRaises(FileExistsError):run(m,cache,out,trees=5,jobs=1)
