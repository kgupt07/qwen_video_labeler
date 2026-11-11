import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('configure_scholar', ROOT / 'configure_scholar.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ScholarConfigurationTests(unittest.TestCase):
    def test_experiment_switch_preserves_first_manifest_and_resolves_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); project = base/'home'; scratch = base/'scratch/qwen_video_labeler'
            additions = base/'scratch/experiment02_data'
            project.mkdir(); scratch.mkdir(parents=True); additions.mkdir()
            for name in ['dataset.example.scholar.json', 'dataset.experiment02.json']:
                (project/name).write_text((ROOT/name).read_text())
            rows = json.loads((project/'dataset.experiment02.json').read_text())
            for row in rows:
                video_root = additions if row.get('storage') == 'additions' else scratch
                eaf_root = additions if row.get('storage') == 'additions' else project
                video = video_root/row['video']; video.parent.mkdir(parents=True,exist_ok=True);video.touch()
                eaf = eaf_root/row['eaf'];eaf.parent.mkdir(parents=True,exist_ok=True)
                eaf.write_text(f'<ANNOTATION_DOCUMENT><HEADER><MEDIA_DESCRIPTOR MEDIA_URL="file:///old/{video.name}"/></HEADER></ANNOTATION_DOCUMENT>')
            first=module.configure(project,scratch,'experiment01')
            saved=Path(first['manifest']).read_text()
            second=module.configure(project,scratch,'experiment02')
            resolved=json.loads(Path(second['manifest']).read_text())
            self.assertEqual([r['id'] for r in resolved if r['split']=='train'],['P7','P69','P6'])
            self.assertEqual([r['id'] for r in resolved if r['split']=='val'],['P34'])
            self.assertEqual([r['id'] for r in resolved if r['split']=='test'],['P8'])
            self.assertEqual(Path(first['manifest']).read_text(),saved)
            self.assertTrue(all(Path(r['video']).is_file() and Path(r['eaf']).is_file() for r in resolved))
            binary=module.configure(project,scratch,'binary')
            self.assertEqual(json.loads(Path(binary['manifest']).read_text()),resolved)
            self.assertEqual(Path(binary['manifest']).name,'dataset.scholar.binary.json')
            config_before=(project/'scholar_paths.json').read_text()
            (additions/rows[-1]['video']).unlink()
            with self.assertRaises(FileNotFoundError):module.configure(project,scratch,'experiment02')
            self.assertEqual((project/'scholar_paths.json').read_text(),config_before)


if __name__=='__main__':unittest.main()
