"""Prepare, score, and evaluate a pose-to-text-LLM baseline."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import time
import numpy as np
from .data import manifest, load_cache, windows, digest, annotations, LABELS
from .evaluate import evaluate_segments, metrics
from .event_timing import event_timing
from .pose_llm_features import SCHEMA, SYSTEM_PROMPT, summarize, messages
from .description_llm import DESCRIPTION_SCHEMA, DESCRIPTION_PROMPT, description_messages, prepare as prepare_descriptions


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def code_hashes():
    base = Path(__file__).parent
    return {name: digest(base / name) for name in
            ['pose_llm.py', 'pose_llm_features.py', 'description_llm.py', 'data.py', 'evaluate.py', 'event_timing.py']}


def validation_protocol(run_dir, manifest_hash, hashes, schema=SCHEMA):
    source = Path(run_dir)
    config = json.loads((source / 'prepared.json').read_text())
    inference = json.loads((source / 'inference.json').read_text())
    report = json.loads((source / 'comparison.json').read_text())
    if (report['split'] != 'validation' or report['test_loaded'] or
            report['runtime']['windows'] != config['windows'] or
            {row['id'] for row in config['recordings']} != {'P34', 'P61'} or
            report['prepared_sha256'] != digest(source / 'prepared.json') or
            report['inference_sha256'] != digest(source / 'inference.json') or
            inference['prepared_sha256'] != report['prepared_sha256']):
        raise ValueError('Use the completed P34/P61 validation run.')
    prompt, window, stride = (DESCRIPTION_PROMPT, 20., 20.) if schema == DESCRIPTION_SCHEMA else (SYSTEM_PROMPT, 10., 5.)
    if (config['manifest_sha256'] != manifest_hash or config['schema'] != schema or
            (config['window_sec'], config['stride_sec'], config['threshold']) != (window, stride, .5) or
            (source / 'prompt.txt').read_text() != prompt + '\n' or
            config['prompt_sha256'] != digest(source / 'prompt.txt') or
            any(config['code_sha256'].get(name) != value for name, value in hashes.items()
                if name not in {'pose_llm.py', 'description_llm.py'})):
        raise ValueError('Validation manifest, prompt, or feature/evaluation settings differ.')
    protocol = {
        'report_sha256': digest(source / 'comparison.json'),
        'inference': {key: inference[key] for key in MATCHED_INFERENCE_KEYS},
    }
    if schema == SCHEMA:
        protocol['extraction'] = [config['recordings'][0]['metadata'][key] for key in EXTRACTION_KEYS]
    return protocol


MATCHED_INFERENCE_KEYS = ('model_files', 'dtype', 'versions', 'scoring',
                          'max_input_tokens', 'threshold', 'calibrated_probability')
EXTRACTION_KEYS = ('sample_fps', 'model_sha256', 'confidence_threshold', 'mediapipe_version')


def prepare(settings, run_dir, split='val', validation_run=None):
    config = json.loads(Path(settings).read_text())
    if config.get('experiment') != 'stgcn_expanded':
        raise ValueError('Configure stgcn_expanded first.')
    rows = manifest(config['manifest'])
    manifest_hash = digest(config['manifest'])
    hashes = code_hashes()
    expected = {'val': {'P34', 'P61'}, 'test': {'P8', 'P39', 'P71'}}[split]
    selected = [row for row in rows if row['split'] == split]
    if {row['id'] for row in selected} != expected:
        raise ValueError(f'Expected exactly {"/".join(sorted(expected))} for {split}.')
    if split == 'test' and not validation_run:
        raise ValueError('Supply --validation-run with the completed P34/P61 run.')
    if split == 'val' and validation_run:
        raise ValueError('--validation-run applies only to --split test.')
    matched = validation_protocol(validation_run, manifest_hash, hashes) if validation_run else None
    out = Path(run_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'references').mkdir()
    records, provenance = [], []
    extraction = set()
    for row in selected:
        cache = Path(config['cache_dir']) / (row['id'] + '.npz')
        pose, timestamps, meta = load_cache(cache)
        stat = Path(row['video']).stat()
        if (Path(meta['video']).resolve() != Path(row['video']).resolve() or
                (meta['source_size'], meta['source_mtime_ns']) != (stat.st_size, stat.st_mtime_ns)):
            raise ValueError(f'Stale cache for {row["id"]}')
        if not np.isfinite(timestamps).all() or not math.isfinite(meta['sample_fps']) or meta['sample_fps'] <= 0:
            raise ValueError('Invalid cache sampling metadata')
        extraction.add(tuple(meta[key] for key in EXTRACTION_KEYS))
        reference = out / 'references' / (row['id'] + '.eaf')
        shutil.copyfile(row['eaf'], reference)
        # References are frozen for later evaluation, never used by feature extraction/prompting.
        provenance.append(dict(id=row['id'], participant=row['participant'], split=split,
                               video=row['video'], duration=meta['duration'],
                               eaf=str(reference), tier=row.get('tier', 'default'),
                               eaf_sha256=digest(reference), cache_sha256=digest(cache), metadata=meta))
        for index, (start, end, raw) in enumerate(windows(
                pose, timestamps, meta['duration'], 10., 5., meta['sample_fps'], transform=lambda x: x)):
            records.append(dict(id=f'{row["id"]}_{index:06d}', recording=row['id'], start=start, end=end,
                                features=summarize(raw, meta['sample_fps'], end-start)))
    if len(extraction) != 1:
        raise ValueError('Selected caches have different extraction settings')
    if matched and list(next(iter(extraction))) != matched['extraction']:
        raise ValueError('Test cache extraction settings differ from validation')
    feature_path = out / 'features.jsonl'
    feature_path.write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in records))
    (out / 'prompt.txt').write_text(SYSTEM_PROMPT + '\n')
    saved = dict(schema=SCHEMA, window_sec=10., stride_sec=5., threshold=.5,
                 prompt_sha256=digest(out / 'prompt.txt'), features_sha256=digest(feature_path),
                 code_sha256=hashes, recordings=provenance, windows=len(records),
                 manifest_sha256=manifest_hash, test_loaded=(split == 'test'),
                 objective='Zero-shot inference with a fixed threshold and prompt')
    if matched:
        saved['matched_validation'] = matched
    save(out / 'prepared.json', saved)
    print(f'Prepared {len(records)} windows from {"/".join(sorted(expected))} in {out}')
    print('No LLM inference or training has run.')
    return saved


def inputs(run_dir):
    out = Path(run_dir).resolve()
    config = json.loads((out / 'prepared.json').read_text())
    prompt = DESCRIPTION_PROMPT if config['schema'] == DESCRIPTION_SCHEMA else SYSTEM_PROMPT
    if (digest(out / 'features.jsonl') != config['features_sha256'] or
            digest(out / 'prompt.txt') != config['prompt_sha256'] or
            (out / 'prompt.txt').read_text().rstrip() != prompt.rstrip() or
            config['code_sha256'] != code_hashes()):
        raise ValueError('Prepared inputs/prompt/code changed; prepare a new run.')
    records = [json.loads(line) for line in (out / 'features.jsonl').read_text().splitlines()]
    if len(records) != config['windows'] or len({r['id'] for r in records}) != len(records):
        raise ValueError('Invalid prepared window inventory')
    return out, config, records


def read_predictions(path, records, repair_tail=False):
    """Resume only a validated prefix. Recover a killed write, never silently skip bad rows."""
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        if not repair_tail:
            raise ValueError('Incomplete final prediction write; resume inference first.')
        raw = raw[:raw.rfind(b'\n') + 1]
        path.write_bytes(raw)
    predictions = [json.loads(line) for line in raw.splitlines()]
    if len(predictions) > len(records):
        raise ValueError('Too many predictions')
    for expected, actual in zip(records, predictions):
        if any(actual[k] != expected[k] for k in ['id', 'recording', 'start', 'end']):
            raise ValueError('Predictions do not match prepared window order')
        probs = np.asarray([actual['probs'][k] for k in LABELS])
        if not np.isfinite(probs).all() or np.any(probs < 0) or not np.isclose(probs.sum(), 1.):
            raise ValueError('Invalid prediction scores')
    return predictions


def check_matched_inference(prepared, inference):
    matched = prepared.get('matched_validation')
    if matched and any(inference.get(key) != value for key, value in matched['inference'].items()):
        raise ValueError('Model files or inference settings differ from the completed validation run.')


def score(run_dir, model_dir, limit=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if limit is not None and limit < 1:
        raise ValueError('max-new-windows must be positive')
    out, prepared, records = inputs(run_dir)
    model_dir = Path(model_dir).resolve()
    weights = sorted(model_dir.glob('*.safetensors'))
    if not weights:
        raise ValueError('Expected a downloaded Hugging Face safetensors model directory')
    if not torch.cuda.is_available():
        raise RuntimeError('Run inference inside an allocated Scholar GPU job.')
    # Hash actual model/tokenizer files, not merely a mutable model name.
    files = weights + sorted(model_dir.glob('*.json')) + sorted(model_dir.glob('*.txt')) + sorted(model_dir.glob('*.jinja'))
    provenance = dict(prepared_sha256=digest(out / 'prepared.json'), model_dir=str(model_dir),
                      model_files={p.name: digest(p) for p in files}, dtype='float16',
                      versions={k: importlib.metadata.version(k) for k in ['torch', 'transformers', 'numpy']},
                      scoring='softmax of next-token logits A(off_task), B(on_task)',
                      max_input_tokens=4096, threshold=.5, calibrated_probability=False,
                      code_sha256=code_hashes())
    check_matched_inference(prepared, provenance)
    metadata = out / 'inference.json'
    lock = open(out / '.inference.lock', 'a')
    import fcntl
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another inference process is writing this run')
    try:
        if metadata.exists():
            if json.loads(metadata.read_text()) != provenance:
                raise ValueError('Model, inputs, environment, or code differ from the existing run')
        else:
            if (out / 'predictions.jsonl').exists():
                raise ValueError('Predictions exist without inference provenance')
            save(metadata, provenance)
        path = out / 'predictions.jsonl'
        done = read_predictions(path, records, repair_tail=True)
        pending = records[len(done):]
        if limit:
            pending = pending[:limit]
        if not pending:
            print(f'Already complete: {len(done)}/{len(records)} windows')
            return
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in ['A', 'B']]
        if any(len(i) != 1 for i in ids) or ids[0] == ids[1]:
            raise ValueError('Classifier requires distinct one-token A/B labels')
        torch.manual_seed(42)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.float16, attn_implementation='eager').to('cuda').eval()
        with path.open('a') as stream, torch.inference_mode():
            for n, row in enumerate(pending, len(done) + 1):
                started = time.monotonic()
                prompt_messages = (description_messages(row['description'])
                                   if prepared['schema'] == DESCRIPTION_SCHEMA else messages(row['features']))
                encoded = tokenizer.apply_chat_template(prompt_messages, tokenize=True,
                    add_generation_prompt=True, return_tensors='pt').to('cuda')
                if encoded.shape[-1] > 4096:
                    raise ValueError('Prompt exceeds 4096 tokens; no silent truncation. Prepare a shorter feature schema.')
                logits = model(input_ids=encoded, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                label_ids = [i[0] for i in ids]
                probs = logits[label_ids].softmax(0).cpu().tolist()
                if not np.isfinite(probs).all():
                    raise ValueError('Nonfinite model scores')
                result = {k: row[k] for k in ['id', 'recording', 'start', 'end']}
                result.update(probs=dict(zip(LABELS, probs)), label=LABELS[0 if probs[0] >= .5 else 1],
                              gpu=torch.cuda.get_device_name(0),
                              label_token_mass=float(logits.softmax(0)[label_ids].sum().cpu()),
                              input_tokens=int(encoded.shape[-1]), elapsed_sec=time.monotonic()-started)
                stream.write(json.dumps(result, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                print(f'{n}/{len(records)} {row["id"]}: {result["label"]}, off-task score={probs[0]:.4f}, {result["elapsed_sec"]:.2f}s', flush=True)
        print('Inference pass complete. Evaluation requires every prepared window.')
    finally:
        lock.close()


def timeline(records, duration):
    """Same overlap-weighted 1-second decision rule as the ST-GCN predictor."""
    acc = np.zeros(math.ceil(duration))
    weight = np.zeros_like(acc)
    for row in records:
        for i in range(int(row['start']), min(math.ceil(row['end']), len(acc))):
            overlap = max(0., min(i+1, row['end'])-max(i, row['start']))
            acc[i] += overlap * row['probs']['off_task']
            weight[i] += overlap
    if np.any(weight == 0):
        raise ValueError('Prediction coverage gap')
    result = []
    for i, value in enumerate(acc / weight):
        label = 'off_task' if value >= .5 else 'on_task'
        if result and result[-1]['label_id'] == label:
            result[-1]['end_sec'] = min(i+1, duration)
        else:
            result.append(dict(start_sec=float(i), end_sec=min(i+1, duration), label_id=label, label=label))
    return result


def evaluate(run_dir):
    out, prepared, records = inputs(run_dir)
    inference = json.loads((out / 'inference.json').read_text())
    if inference['prepared_sha256'] != digest(out / 'prepared.json'):
        raise ValueError('Inference provenance mismatch')
    check_matched_inference(prepared, inference)
    predicted = read_predictions(out / 'predictions.jsonl', records)
    if len(predicted) != len(records):
        raise ValueError(f'Incomplete run ({len(predicted)}/{len(records)}); resume inference before evaluation.')
    test = prepared['test_loaded']
    context = ('Previously inspected participants for matched comparison.' if test
               else 'Development validation on P34/P61.')
    report = dict(threshold=.5, split='test' if test else 'validation', test_loaded=test,
                  note=context + ' Label scores are not calibrated probabilities.',
                  prepared_sha256=digest(out / 'prepared.json'), inference_sha256=digest(out / 'inference.json'),
                  predictions_sha256=digest(out / 'predictions.jsonl'), recordings=[])
    if test:
        report['matched_validation_report_sha256'] = prepared['matched_validation']['report_sha256']
    cm = np.zeros((2, 2))
    for row in prepared['recordings']:
        if digest(row['eaf']) != row['eaf_sha256']:
            raise ValueError('Frozen validation annotations changed' if not test else 'Frozen test annotations changed')
        selected = [p for p in predicted if p['recording'] == row['id']]
        segments = timeline(selected, row['duration'])
        events = annotations(row['eaf'], row['duration'], row['tier'], row['video'])
        measured = evaluate_segments(segments, events)
        confusion = np.asarray(measured['confusion'])
        cm += confusion
        item = dict(id=row['id'], duration_metrics=measured,
                    false_alarm_minutes=float(confusion[1, 0]/60), missed_off_task_minutes=float(confusion[0, 1]/60),
                    event_timing_exact=event_timing(segments, events, 0),
                    event_timing_5s=event_timing(segments, events, 5))
        report['recordings'].append(item)
        save(out / (row['id'] + '.segments.json'), segments)
    report['pooled'] = dict(**metrics(cm), units='seconds', duration=float(cm.sum()),
                            false_alarm_minutes=float(cm[1, 0]/60), missed_off_task_minutes=float(cm[0, 1]/60),
                            always_on_task_accuracy=float(cm[1].sum()/cm.sum()))
    report['runtime'] = dict(windows=len(predicted), total_scoring_sec=sum(p.get('elapsed_sec', 0) for p in predicted),
                             note='Excludes model load, preparation, and scheduler wait.')
    save(out / 'comparison.json', report)
    print(json.dumps(report['pooled'], indent=2))
    print(f'Saved {out / "comparison.json"}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--settings', default='scholar_paths.json')
    prep.add_argument('--run-dir', required=True)
    prep.add_argument('--split', choices=['val', 'test'], default='val')
    prep.add_argument('--validation-run', help='Completed P34/P61 run required for test preparation')
    desc = sub.add_parser('prepare-descriptions')
    desc.add_argument('--settings', default='scholar_paths.json')
    desc.add_argument('--run-dir', required=True)
    desc.add_argument('--description-dir', required=True)
    desc.add_argument('--split', choices=['val', 'test'], default='val')
    desc.add_argument('--validation-run', help='Completed description-based validation run for test preparation')
    infer = sub.add_parser('infer')
    infer.add_argument('--run-dir', required=True)
    infer.add_argument('--model-dir', required=True)
    infer.add_argument('--max-new-windows', type=int)
    score_parser = sub.add_parser('evaluate')
    score_parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.settings, args.run_dir, args.split, args.validation_run)
    elif args.command == 'prepare-descriptions':
        prepare_descriptions(args.settings, args.run_dir, args.description_dir, args.split, args.validation_run)
    elif args.command == 'infer':
        score(args.run_dir, args.model_dir, args.max_new_windows)
    else:
        evaluate(args.run_dir)


if __name__ == '__main__':
    main()
