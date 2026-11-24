import unittest
import numpy as np
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import scholar_run
from mp_pipeline.train import balanced_indices


class BalancedSamplingTests(unittest.TestCase):
    def test_balanced_unique_reproducible_rotating_subsets(self):
        targets=np.array([[1.,0.]]*5+[[0.,1.]]*50)
        first=balanced_indices(targets,42,0)
        second=balanced_indices(targets,42,1)
        self.assertEqual(first,balanced_indices(targets,42,0))
        self.assertEqual(len(first),10)
        self.assertEqual(len(set(first)),10)
        self.assertEqual(np.bincount(targets[first].argmax(1)).tolist(),[5,5])
        self.assertEqual(set(range(5)) & set(first),set(range(5)))
        self.assertNotEqual(set(first),set(second))

    def test_mixed_targets_are_not_changed(self):
        targets=np.array([[.5,.5],[.8,.2],[.1,.9],[0,1],[0,1]])
        original=targets.copy()
        selected=balanced_indices(targets,42,0)
        np.testing.assert_equal(targets,original)
        self.assertIn(0,selected)
        self.assertEqual(np.bincount(targets[selected].argmax(1)).tolist(),[2,2])

    def test_missing_majority_class_fails(self):
        with self.assertRaisesRegex(ValueError,'both majority-window classes'):
            balanced_indices([[.1,.9],[.2,.8]],42,0)

    def test_off_task_can_be_the_majority_pool(self):
        targets=np.array([[1.,0.]]*20+[[0.,1.]]*3)
        selected=balanced_indices(targets,42,0)
        self.assertEqual(np.bincount(targets[selected].argmax(1)).tolist(),[3,3])

    def test_scholar_forwards_frozen_sampling_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings=Path(tmp)/'settings.json'
            settings.write_text(json.dumps(dict(manifest='manifest.json',cache_dir='cache',scratch=tmp,training_sampling='balanced')))
            args=['scholar_run.py','--settings',str(settings),'train','--run-name','balanced_test','--device','cpu']
            with patch('sys.argv',args),patch('scholar_run.subprocess.run') as call:
                scholar_run.main()
            cmd=call.call_args.args[0]
            self.assertEqual(cmd[cmd.index('--sampling')+1],'balanced')


if __name__=='__main__':unittest.main()
