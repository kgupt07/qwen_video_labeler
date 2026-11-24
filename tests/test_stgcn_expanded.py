import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import configure_scholar
import submit_stgcn_expanded
from mp_pipeline.evaluate_expanded import summarize

ROOT=Path(__file__).resolve().parents[1]


class ExpandedSTGCNTests(unittest.TestCase):
    def setup_project(self,base):
        project=base/'home';project.mkdir();scratch=base/'scratch/qwen_video_labeler';scratch.mkdir(parents=True)
        rows=json.loads((ROOT/'dataset.stgcn_expanded.json').read_text())
        (project/'dataset.stgcn_expanded.json').write_text(json.dumps(rows))
        for row in rows:
            location=row.get('storage','existing')
            extras={key:scratch.parent/name for key,name in [('additions','experiment02_data'),('expanded','binary_expanded_data'),('stgcn','stgcn_expanded_data')]}
            video=(scratch if location=='existing' else extras[location])/row['video']
            eaf=(project if location=='existing' else extras[location])/row['eaf']
            video.parent.mkdir(parents=True,exist_ok=True);video.touch()
            eaf.parent.mkdir(parents=True,exist_ok=True)
            eaf.write_text(f'<ANNOTATION_DOCUMENT><HEADER><MEDIA_DESCRIPTOR MEDIA_URL="file:///{video.name}"/></HEADER></ANNOTATION_DOCUMENT>')
        config=configure_scholar.configure(project,scratch,'stgcn_expanded')
        Path(config['model']).write_bytes(b'fake asset')
        return project,config,rows

    def test_split_and_frozen_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            project,config,rows=self.setup_project(Path(tmp))
            splits={s:{r['participant'] for r in rows if r['split']==s} for s in ['train','val','test']}
            self.assertEqual(splits['train'],{'P7','P69','P6','P20','P21','P24','P25','P60','P65'})
            self.assertEqual(splits['val'],{'P34','P61'})
            self.assertEqual(splits['test'],{'P8','P39','P71'})
            self.assertFalse(splits['train'] & (splits['val']|splits['test']))
            self.assertFalse(splits['val'] & splits['test'])
            with patch('submit_stgcn_expanded.subprocess.check_output',side_effect=[str(i) for i in range(101,116)]) as call:
                result=submit_stgcn_expanded.submit(project,'example',sampling='balanced')
            self.assertEqual(len(result['extraction_jobs']),14)
            args=call.call_args_list[-1].args[0]
            self.assertIn('--dependency=afterok:'+':'.join(str(i) for i in range(101,115)),args)
            self.assertIn('run_stgcn_expanded.sbatch',args)
            frozen=json.loads(Path(result['settings']).read_text())
            self.assertEqual(frozen['training_sampling'],'balanced')
            self.assertNotEqual(frozen['manifest'],config['manifest'])
            original=Path(frozen['manifest']).read_text()
            Path(config['manifest']).write_text('[]')
            self.assertEqual(Path(frozen['manifest']).read_text(),original)
            Path(config['manifest']).write_text(original)
            with patch('submit_stgcn_expanded.subprocess.check_output') as call:
                with self.assertRaises(FileExistsError):submit_stgcn_expanded.submit(project,'example')
                call.assert_not_called()

    def test_partial_submission_records_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            project,_,_=self.setup_project(Path(tmp))
            with patch('submit_stgcn_expanded.subprocess.check_output',side_effect=['101',RuntimeError('queue error')]):
                with self.assertRaises(RuntimeError):submit_stgcn_expanded.submit(project,'partial')
            receipt=json.loads((project/'partial.submission.json').read_text())
            self.assertEqual(receipt['status'],'partial_submission')
            self.assertEqual(receipt['extraction_jobs'],{'P7':'101'})
            self.assertNotIn('training_job',receipt)

    def test_reuses_valid_cache_and_rejects_stale_cache(self):
        from mp_pipeline.data import digest
        with tempfile.TemporaryDirectory() as tmp:
            project,config,_=self.setup_project(Path(tmp))
            row=json.loads(Path(config['manifest']).read_text())[0]
            (Path(config['cache_dir'])/(row['id']+'.npz')).touch()
            meta=dict(video=row['video'],source_size=0,source_mtime_ns=Path(row['video']).stat().st_mtime_ns,
                      model_sha256=digest(config['model']),sample_fps=10,confidence_threshold=.5,mediapipe_version='test')
            with patch('submit_stgcn_expanded.load_cache',return_value=(None,None,meta)), patch('importlib.metadata.version',return_value='test'), patch('submit_stgcn_expanded.subprocess.check_output',side_effect=[str(i) for i in range(101,115)]):
                result=submit_stgcn_expanded.submit(project,'reuse')
            self.assertNotIn('P7',result['extraction_jobs'])
            self.assertEqual(len(result['extraction_jobs']),13)
            meta['source_size']=999
            with patch('submit_stgcn_expanded.load_cache',return_value=(None,None,meta)), patch('submit_stgcn_expanded.subprocess.check_output') as call:
                with self.assertRaisesRegex(ValueError,'Stale/incompatible'):
                    submit_stgcn_expanded.submit(project,'stale')
                call.assert_not_called()

    def test_pooling_weights_seconds_not_participant_f1(self):
        from mp_pipeline.evaluate import metrics
        records=[dict(id='a',duration_metrics=metrics([[1,0],[0,1]])),
                 dict(id='b',duration_metrics=metrics([[0,9],[0,90]]))]
        report=summarize(records)
        self.assertEqual(report['confusion'],[[1.,9.],[0.,91.]])
        self.assertAlmostEqual(report['per_class']['off_task']['f1'],2/11)
        self.assertEqual(report['participant_mean_off_task_f1'],.5)


if __name__=='__main__':unittest.main()
