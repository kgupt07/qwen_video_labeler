import tempfile
import unittest
from pathlib import Path
from mp_pipeline.data import digest
from mp_pipeline.predict import segments
from mp_pipeline.tune_threshold import sweep, validation_row


class ThresholdTests(unittest.TestCase):
    def test_threshold_selection_and_partial_second(self):
        records = [dict(start=0,end=1,probs=dict(off_task=.4,on_task=.6)),
                   dict(start=1,end=2.5,probs=dict(off_task=.1,on_task=.9))]
        self.assertEqual(segments(records,2.5)[0]['label_id'],'on_task')
        report = sweep(records,2.5,[(0,1,0)])
        self.assertAlmostEqual(report['threshold'],.4)
        self.assertAlmostEqual(report['selected']['macro_f1'],1)
        self.assertAlmostEqual(report['selected']['duration'],2.5)
        for t in [-.1,1.1,float('nan')]:
            with self.assertRaises(ValueError): segments(records,2.5,t)

    def test_test_split_and_changed_annotations_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            eaf=Path(tmp)/'a.eaf';eaf.write_text('original')
            row=dict(id='P34',split='val',video='/tmp/P34.mp4',eaf=str(eaf),annotations_complete=True)
            config=dict(manifest=[row],eaf_sha256={'P34':digest(eaf)})
            meta=dict(video=row['video'])
            self.assertEqual(validation_row(config,meta),row)
            row['split']='test'
            with self.assertRaises(ValueError): validation_row(config,meta)
            row['split']='val';eaf.write_text('changed')
            with self.assertRaises(ValueError): validation_row(config,meta)
