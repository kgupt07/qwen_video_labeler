import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from mp_pipeline.data import digest
from mp_pipeline.pose_llm_features import summarize, messages
from mp_pipeline.pose_llm import (prepare, inputs, read_predictions, evaluate, timeline, save,
                                  MATCHED_INFERENCE_KEYS, code_hashes)


def pose_frames(count):
    pose = np.zeros((count, 33, 5), dtype=np.float32)
    pose[:, :, 3:] = 1
    pose[:, 11, :2] = [.3, .5]
    pose[:, 12, :2] = [.7, .5]
    pose[:, 0, :2] = [.5, .2]
    pose[:, 15, :2] = [.2, .8]
    pose[:, 16, :2] = [.8, .8]
    return pose


class FeaturesTests(unittest.TestCase):
    def test_missing_is_null_not_stationary(self):
        data = summarize(np.zeros((100, 33, 5)), 10, 10)
        self.assertEqual(len(data['bins']), 5)
        self.assertEqual(data['bins'][0]['reference_fraction'], 0)
        self.assertIsNone(data['bins'][0]['posture']['nose']['mean_xy'])
        self.assertIsNone(data['bins'][0]['posture']['nose']['mean_speed'])
        stationary = summarize(pose_frames(100), 10, 10)
        self.assertEqual(stationary['bins'][0]['posture']['nose']['mean_speed'], 0)

    def test_tail_excludes_padding(self):
        raw = np.zeros((100, 33, 5)); raw[:15] = pose_frames(15)
        data = summarize(raw, 10, 1.5)
        self.assertEqual(len(data['bins']), 1)
        self.assertEqual(data['bins'][0]['reference_fraction'], 1)
        self.assertEqual(data['bins'][0]['relative_end_sec'], 1.5)

    def test_no_velocity_across_missing_frame(self):
        raw = pose_frames(3)
        raw[1, 15, 4] = 0
        raw[2, 15, 0] = 100
        data = summarize(raw, 10, .3)
        self.assertIsNone(data['bins'][0]['posture']['left_wrist']['mean_speed'])

    def test_translation_scale_invariance_and_chronology(self):
        raw = pose_frames(40)
        raw[20:, 0, 0] = .6
        transformed = raw.copy(); transformed[:, :, :2] = raw[:, :, :2] * 2 + 3
        first = summarize(raw, 10, 4)
        self.assertEqual(first, summarize(transformed, 10, 4))
        self.assertNotEqual(first['bins'][0]['posture']['nose']['mean_xy'],
                            first['bins'][1]['posture']['nose']['mean_xy'])
        prompt = messages(first)
        self.assertNotIn('P34', str(prompt))
        self.assertNotIn('annotations', prompt[1]['content'])


class PipelineTests(unittest.TestCase):
    def fixture(self, base, include_test=False):
        cache = base / 'cache'; cache.mkdir()
        rows = []
        test_ids = ['P8', 'P39', 'P71'] if include_test else ['TEST_SECRET']
        split_rows = [('P34', 'val'), ('P61', 'val'), ('TRAIN_SECRET', 'train')]
        for identifier, split in split_rows + [(name, 'test') for name in test_ids]:
            video = base / (identifier + '.mp4'); video.touch()
            eaf = base / (identifier + '.eaf')
            rows.append(dict(id=identifier, participant=identifier, video=str(video),
                             eaf=str(eaf), split=split, annotations_complete=True))
            if split != 'val' and not (include_test and split == 'test'):
                continue  # Unselected fixtures can omit caches and annotations.
            eaf.write_text('<ANNOTATION_DOCUMENT><TIME_ORDER>'
                '<TIME_SLOT TIME_SLOT_ID="s" TIME_VALUE="0"/>'
                '<TIME_SLOT TIME_SLOT_ID="e" TIME_VALUE="1000"/>'
                '</TIME_ORDER><TIER TIER_ID="default"><ANNOTATION><ALIGNABLE_ANNOTATION '
                'TIME_SLOT_REF1="s" TIME_SLOT_REF2="e"><ANNOTATION_VALUE>D0</ANNOTATION_VALUE>'
                '</ALIGNABLE_ANNOTATION></ANNOTATION></TIER></ANNOTATION_DOCUMENT>')
            meta = dict(version=1, video=str(video), duration=2.5, sample_fps=10,
                        source_size=0, source_mtime_ns=video.stat().st_mtime_ns,
                        model_sha256='test', confidence_threshold=.5, mediapipe_version='synthetic')
            np.savez(cache / (identifier + '.npz'), pose=pose_frames(25),
                     timestamps=np.arange(25)/10, metadata=json.dumps(meta))
        manifest = base / 'manifest.json'; manifest.write_text(json.dumps(rows))
        settings = base / 'settings.json'
        settings.write_text(json.dumps(dict(experiment='stgcn_expanded', manifest=str(manifest), cache_dir=str(cache))))
        return settings, base / 'run'

    def test_prepare_excludes_test_and_train_and_no_labels_in_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, out = self.fixture(Path(tmp))
            with patch('mp_pipeline.pose_llm.annotations', side_effect=AssertionError('labels read during prepare')):
                prepared = prepare(settings, out)
            self.assertEqual(prepared['windows'], 2)
            text = (out / 'features.jsonl').read_text()
            for secret in ['TRAIN_SECRET', 'TEST_SECRET', 'D0', 'eaf', 'label']:
                self.assertNotIn(secret, text)
            self.assertEqual(len(inputs(out)[2]), 2)
            with self.assertRaises(FileExistsError): prepare(settings, out)

    def test_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, out = self.fixture(Path(tmp)); prepare(settings, out)
            with (out / 'features.jsonl').open('a') as f: f.write('\n')
            with self.assertRaisesRegex(ValueError, 'changed'): inputs(out)

    def test_stale_cache_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); settings, out = self.fixture(base)
            (base / 'P34.mp4').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Stale cache'): prepare(settings, out)

    def test_wrong_validation_split_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); settings, out = self.fixture(base)
            path = base / 'manifest.json'; rows = json.loads(path.read_text())
            rows[1]['split'] = 'test'; path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, 'exactly P34/P61'): prepare(settings, out)

    def test_resume_and_full_duration_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); settings, out = self.fixture(base); prepare(settings, out)
            _, _, records = inputs(out)
            predictions = [dict(**{k: r[k] for k in ['id','recording','start','end']},
                                probs=dict(off_task=.9, on_task=.1)) for r in records]
            path = out / 'predictions.jsonl'
            path.write_text(json.dumps(predictions[0]) + '\n' + '{"partial":')
            with self.assertRaisesRegex(ValueError, 'Incomplete final'): read_predictions(path, records)
            self.assertEqual(read_predictions(path, records, True), predictions[:1])
            save(out / 'inference.json', dict(prepared_sha256=digest(out / 'prepared.json')))
            with self.assertRaisesRegex(ValueError, 'Incomplete run'): evaluate(out)
            with path.open('a') as f: f.write(json.dumps(predictions[1]) + '\n')
            report = evaluate(out)
            # Each recording has 1 off-task and 1.5 on-task seconds; all predicted off-task.
            self.assertEqual(report['pooled']['confusion'], [[2., 0.], [3., 0.]])
            self.assertAlmostEqual(report['pooled']['per_class']['off_task']['f1'], 4/7)
            self.assertAlmostEqual(report['pooled']['false_alarm_minutes'], .05)
            self.assertEqual(report['pooled']['duration'], 5)
            (out / 'references/P34.eaf').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'annotations changed'): evaluate(out)

    def test_matched_test_uses_completed_legacy_validation_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings, validation = self.fixture(base, include_test=True)
            legacy_hashes = {**code_hashes(), 'pose_llm.py': 'legacy-runner'}
            protocol = {key: 'frozen' for key in MATCHED_INFERENCE_KEYS}

            def predictions_for(out, protocol):
                _, _, rows = inputs(out)
                save(out / 'inference.json',
                     dict(prepared_sha256=digest(out / 'prepared.json'), **protocol))
                (out / 'predictions.jsonl').write_text(''.join(json.dumps({
                    **{key: row[key] for key in ('id', 'recording', 'start', 'end')},
                    'probs': {'off_task': .9, 'on_task': .1},
                }) + '\n' for row in rows))

            with patch('mp_pipeline.pose_llm.code_hashes', return_value=legacy_hashes):
                prepare(settings, validation)
                predictions_for(validation, protocol)
                evaluate(validation)
            out = base / 'test-run'
            prepared = prepare(settings, out, 'test', validation)
            self.assertEqual({r['id'] for r in prepared['recordings']}, {'P8', 'P39', 'P71'})
            predictions_for(out, {**protocol, 'model_files': 'changed'})
            with self.assertRaisesRegex(ValueError, 'differ from the completed validation'):
                evaluate(out)
            predictions_for(out, protocol)
            result = evaluate(out)
            self.assertTrue(result['test_loaded'])
            self.assertEqual(result['split'], 'test')
            self.assertEqual(result['pooled']['confusion'], [[3., 0.], [4.5, 0.]])
            self.assertEqual(result['matched_validation_report_sha256'],
                             digest(validation / 'comparison.json'))

    def test_video_descriptions_prepare_without_pose_caches(self):
        from mp_pipeline.description_llm import prepare as prepare_text, description_messages
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings, out = self.fixture(base)
            for cache in (base / 'cache').glob('*.npz'):
                cache.unlink()
            for identifier in ('P34', 'P61'):
                (base / f'{identifier}_w20_s20_desconly.windows.jsonl').write_text(
                    json.dumps(dict(start=0, end=2.5, desc='Hands: typing', label='off_task')) + '\n')
            with patch('mp_pipeline.description_llm.DURATIONS', {'P34': 2.5, 'P61': 2.5}):
                prepare_text(settings, out, base)
            _, _, records = inputs(out)
            self.assertEqual(len(records), 2)
            self.assertEqual(json.loads(description_messages(records[0]['description'])[1]['content']),
                             {'clip_observations': 'Hands: typing'})
            self.assertNotIn('label', records[0])

    def test_matched_video_description_split_keeps_subsecond_tail(self):
        from mp_pipeline.description_llm import prepare as prepare_text
        from mp_pipeline.pose_llm import check_matched_inference
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings, validation = self.fixture(base, include_test=True)
            for identifier in ('P34', 'P61', 'P8', 'P39', 'P71'):
                rows = [dict(start=0, end=2.5, desc='Hands: typing')]
                if identifier == 'P8':
                    rows = [dict(start=0, end=20, desc='Hands: typing'),
                            dict(start=20, end=20.04, desc='Hands: still')]
                (base / f'{identifier}_w20_s20_desconly.windows.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in rows))
            with patch('mp_pipeline.description_llm.DURATIONS', {'P34': 2.5, 'P61': 2.5}):
                prepare_text(settings, validation, base)
            protocol = {key: 'frozen' for key in MATCHED_INFERENCE_KEYS}
            _, _, rows = inputs(validation)
            save(validation / 'inference.json',
                 dict(prepared_sha256=digest(validation / 'prepared.json'), **protocol))
            (validation / 'predictions.jsonl').write_text(''.join(json.dumps({
                **{key: row[key] for key in ('id', 'recording', 'start', 'end')},
                'probs': {'off_task': .9, 'on_task': .1},
            }) + '\n' for row in rows))
            evaluate(validation)
            test = base / 'test-run'
            with patch('mp_pipeline.description_llm.TEST_DURATIONS', {'P8': 20.04, 'P39': 2.5, 'P71': 2.5}):
                prepare_text(settings, test, base, 'test', validation)
            _, prepared, rows = inputs(test)
            self.assertEqual({row['recording'] for row in rows}, {'P8', 'P39', 'P71'})
            self.assertEqual(rows[1]['end'], 20.04)
            check_matched_inference(prepared, protocol)
            with self.assertRaisesRegex(ValueError, 'differ from the completed validation'):
                check_matched_inference(prepared, {**protocol, 'model_files': 'changed'})

    def test_resume_rejects_wrong_order_or_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'p.jsonl'
            row = dict(id='a', recording='P34', start=0, end=1)
            path.write_text(json.dumps(dict(**row, probs=dict(off_task=float('nan'), on_task=1))) + '\n')
            with self.assertRaisesRegex(ValueError, 'Invalid prediction'): read_predictions(path, [row])
            path.write_text(json.dumps(dict(id='b', recording='P34', start=0, end=1,
                                           probs=dict(off_task=1, on_task=0))) + '\n')
            with self.assertRaisesRegex(ValueError, 'order'): read_predictions(path, [row])

    def test_overlap_fractional_tail_and_gap(self):
        records = [dict(start=0., end=2., probs=dict(off_task=.8)),
                   dict(start=1., end=2.5, probs=dict(off_task=.0))]
        result = timeline(records, 2.5)
        self.assertEqual(result, [dict(start_sec=0., end_sec=1., label_id='off_task', label='off_task'),
                                  dict(start_sec=1., end_sec=2.5, label_id='on_task', label='on_task')])
        with self.assertRaisesRegex(ValueError, 'gap'): timeline(records[:1], 2.5)


if __name__ == '__main__':
    unittest.main()
