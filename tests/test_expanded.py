import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import configure_scholar
import submit_expanded_rf

ROOT=Path(__file__).resolve().parents[1]


class ExpandedTests(unittest.TestCase):
    def test_configure_and_submit_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);project=base/'home';project.mkdir();scratch=base/'scratch/qwen_video_labeler';scratch.mkdir(parents=True)
            additions=scratch.parent/'experiment02_data';expanded=scratch.parent/'binary_expanded_data'
            rows=json.loads((ROOT/'dataset.binary_expanded.json').read_text())
            original=json.loads((ROOT/'dataset.experiment02.json').read_text())
            self.assertEqual(rows[:len(original)],original)
            self.assertEqual(len([r for r in rows if r['split']=='train']),9)
            (project/'dataset.binary_expanded.json').write_text(json.dumps(rows))
            (project/'dataset.scholar.binary.json').write_text('preserved')
            for row in rows:
                location=row.get('storage','existing')
                vr={'existing':scratch,'additions':additions,'expanded':expanded}[location]
                ar={'existing':project,'additions':additions,'expanded':expanded}[location]
                video=vr/row['video'];video.parent.mkdir(parents=True,exist_ok=True);video.touch()
                ann=ar/row['eaf'];ann.parent.mkdir(parents=True,exist_ok=True)
                ann.write_text(f'<ANNOTATION_DOCUMENT><HEADER><MEDIA_DESCRIPTOR MEDIA_URL="file:///{video.name}"/></HEADER></ANNOTATION_DOCUMENT>')
            config=configure_scholar.configure(project,scratch,'binary_expanded')
            resolved=json.loads(Path(config['manifest']).read_text())
            self.assertEqual([r['id'] for r in resolved if r['split']=='val'],['P34'])
            self.assertEqual([r['id'] for r in resolved if r['split']=='test'],['P8'])
            self.assertEqual((project/'dataset.scholar.binary.json').read_text(),'preserved')
            for row in original:(scratch/'landmarks'/f'{row["id"]}.npz').touch()
            # Skip one already-extracted addition; only the other five get jobs.
            (scratch/'landmarks/P20.npz').touch()
            with patch('submit_expanded_rf.subprocess.check_output',side_effect=[f'{n}\n' for n in range(101,107)]) as call:
                submit_expanded_rf.main(project,'test_expanded')
                self.assertEqual(call.call_count,6)
                self.assertEqual(call.call_args_list[-1].args[0],['sbatch','--parsable','--dependency=afterok:101:102:103:104:105','run_random_forest.sbatch','test_expanded'])
                ids=[c.args[0][-1] for c in call.call_args_list[:-1]]
                self.assertEqual(set(ids),{'P21','P24','P25','P60','P65'})
            with patch('submit_expanded_rf.subprocess.check_output') as call:
                with self.assertRaises(FileExistsError):submit_expanded_rf.main(project,'test_expanded')
                call.assert_not_called()
