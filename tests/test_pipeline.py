import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from mp_pipeline.data import annotations, coverage, manifest, features, windows
from mp_pipeline.model import STGCN
from mp_pipeline.predict import segments
from mp_pipeline.evaluate import evaluate_segments


def eaf(path, intervals):
    slots='';ann=''
    for i,(s,e,l) in enumerate(intervals):
        slots+=f'<TIME_SLOT TIME_SLOT_ID="s{i}" TIME_VALUE="{s*1000}"/><TIME_SLOT TIME_SLOT_ID="e{i}" TIME_VALUE="{e*1000}"/>'
        ann+=f'<ANNOTATION><ALIGNABLE_ANNOTATION TIME_SLOT_REF1="s{i}" TIME_SLOT_REF2="e{i}"><ANNOTATION_VALUE>{l}</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>'
    path.write_text(f'<ANNOTATION_DOCUMENT><TIME_ORDER>{slots}</TIME_ORDER><TIER TIER_ID="default">{ann}</TIER></ANNOTATION_DOCUMENT>')


class PipelineTests(unittest.TestCase):
    def test_eaf_mixed_window_and_overlap_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.eaf';eaf(p,[(2,4,'D0'),(6,7,'B0')])
            np.testing.assert_allclose(coverage(annotations(p,10),0,10),[.3,.7])
            eaf(p,[(2,5,'D0'),(4,7,'B0')])
            with self.assertRaises(ValueError):annotations(p,10)
            eaf(p,[(2,12,'D0')])
            with self.assertRaises(ValueError):annotations(p,10)

    def test_participant_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.json'
            p.write_text(json.dumps([dict(id=str(i),participant='P1',video=f'{i}.mp4',eaf='x.eaf',split=s,annotations_complete=True) for i,s in enumerate(['train','test'])]))
            with self.assertRaises(ValueError):manifest(p)

    def test_missing_pose_and_partial_window(self):
        pose=np.zeros((15,33,5),dtype=np.float32)
        self.assertTrue(np.isfinite(features(pose)).all())
        self.assertTrue((features(pose)==0).all())
        result=list(windows(pose,np.arange(15)/10,1.5,1,1,10))
        self.assertEqual(result[-1][1],1.5)
        self.assertEqual(result[-1][2].shape,(5,10,33))
        with self.assertRaises(ValueError):list(windows(pose,np.arange(15)/10,1.5,1,2,10))

    def test_aggregation_and_duration_evaluation(self):
        records=[dict(start=0,end=1,probs=dict(off_task=1,on_task=0)),
                 dict(start=1,end=2.5,probs=dict(off_task=0,on_task=1))]
        rows=segments(records,2.5)
        self.assertEqual(rows[-1]['end_sec'],2.5)
        result=evaluate_segments(rows,[(0,1,0)])
        self.assertAlmostEqual(result['accuracy'],1)
        self.assertAlmostEqual(sum(sum(r) for r in result['confusion']),2.5)
        with self.assertRaises(ValueError):segments(records[:1],2.5)

    def test_model_gradient_and_checkpoint(self):
        torch.set_num_threads(1)
        model=STGCN();x=torch.randn(2,5,20,33);y=model(x)
        self.assertEqual(tuple(y.shape),(2,2))
        loss=torch.nn.functional.cross_entropy(y,torch.tensor([0,1]));loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        model.eval()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'weights.pt';torch.save(model.state_dict(),p)
            other=STGCN();other.load_state_dict(torch.load(p,weights_only=True));other.eval()
            torch.testing.assert_close(model(x),other(x))





class BinaryTests(unittest.TestCase):
    def test_mapping_and_contiguous_events(self):
        from mp_pipeline.event_timing import event_timing
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'binary.eaf'
            eaf(path, [(0,1,'B0'),(1,2,'D0'),(2,3,'D1'),(4,5,'None')])
            events = annotations(path,6)
            self.assertEqual(events, [(0,3,0),(4,5,1)])
            np.testing.assert_allclose(coverage(events,0,6), [.5,.5])
            result = event_timing([dict(start_sec=0,end_sec=3,label_id='off_task')],events,0)
            self.assertEqual(result['per_class']['off_task']['matches'],1)
            eaf(path, [(0,1,'unknown')])
            with self.assertRaises(ValueError): annotations(path,6)

    def test_experiment02_split(self):
        rows = json.loads((Path(__file__).resolve().parents[1]/'dataset.experiment02.json').read_text())
        self.assertEqual({r['id']:r['split'] for r in rows},
                         {'P7':'train','P69':'train','P6':'train','P34':'val','P8':'test'})


if __name__=='__main__':unittest.main()
