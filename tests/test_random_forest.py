import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
from mp_pipeline.random_forest import describe, diagnostics, run, dataset, shoulder_features, FEATURE_SCHEMA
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
            self.assertEqual(saved['config']['feature_schema'],FEATURE_SCHEMA)
            self.assertEqual(saved['model'].class_weight,'balanced')
            self.assertEqual(saved['threshold'],report['selected_threshold'])
            self.assertEqual(saved['model'].predict_proba(np.zeros((1,saved['model'].n_features_in_))).shape,(1,2))
            from mp_pipeline.rf_training_report import run as report_run, validate_bundle
            with contextlib.redirect_stdout(io.StringIO()):
                diagnostic=report_run(out,cache,out/'training_performance.json',jobs=1)
            self.assertFalse(diagnostic['test_loaded'])
            for model_report in diagnostic['models']:
                self.assertEqual({r['id'] for r in model_report['recordings']},{'0','1'})
                self.assertAlmostEqual(model_report['pooled']['train']['baseline']['duration'],20)
                original=next(r for r in report['comparison'] if r['window_sec']==model_report['window_sec'])
                self.assertAlmostEqual(model_report['pooled']['val']['selected']['macro_f1'],original['selected']['macro_f1'])
            with self.assertRaises(FileExistsError):report_run(out,cache,out/'training_performance.json',jobs=1)
            saved['config']['feature_schema']='masked-pose-summary-v1'
            with self.assertRaises(ValueError):validate_bundle(saved)
            with self.assertRaises(FileExistsError):run(m,cache,out,trees=5,jobs=1)


class ShoulderPreprocessingTests(unittest.TestCase):
    def pose(self):
        pose=np.zeros((4,33,5),dtype=np.float32)
        pose[:,:,3:]=1
        pose[:,11,:3]=[.3,.5,0]
        pose[:,12,:3]=[.7,.5,0]
        pose[:,0,:3]=[.5,.2,0]
        pose[:,15,:3]=[.2,.6,0]
        return pose

    def test_missing_lower_body_cannot_move_upper_body(self):
        pose=self.pose(); original=shoulder_features(pose)
        pose[1:,23:,:3]=100
        pose[::2,23:,4]=0
        np.testing.assert_array_equal(shoulder_features(pose),original)
        np.testing.assert_array_equal(describe(shoulder_features(pose),10),describe(original,10))
        # A disappearing wrist cannot alter head/shoulder coordinates.
        pose[1,15,:]=0
        np.testing.assert_array_equal(shoulder_features(pose)[:3,:,0],original[:3,:,0])
        self.assertEqual(describe(shoulder_features(pose),10)[9],0)

    def test_invalid_reference_and_no_motion_across_gap(self):
        pose=self.pose();pose[1,11,4]=0;pose[2,0,0]=.9
        pose[3,12,:3]=pose[3,11,:3]
        x=shoulder_features(pose)
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x[:,[1,3],:]==0).all())
        np.testing.assert_array_equal(describe(x,10)[9:11],[0,0])

    def test_translation_scale_and_partial_window(self):
        pose=self.pose(); shifted=pose.copy();shifted[:,:,:3]=pose[:,:,:3]*2+3
        np.testing.assert_allclose(shoulder_features(shifted),shoulder_features(pose),atol=2e-6)
        recording=(pose,np.arange(4)/10,dict(duration=.4,sample_fps=10),[])
        x,y,intervals=dataset(recording,5)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(intervals,[(0.,.4)])
        np.testing.assert_allclose(y,[[0,1]])
