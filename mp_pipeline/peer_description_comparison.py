"""Score Khushi's saved task-span descriptions with the text-only classifier."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .data import digest
from .description_llm import DESCRIPTION_PROMPT, DESCRIPTION_SCHEMA, WINDOW
from .pose_llm import code_hashes, inputs, read_predictions, save, validation_protocol


def seconds(value):
    total = 0
    for part in value.split(':'):
        total = 60 * total + int(part)
    return total


def prepare(args):
    source = Path(args.validation_run)
    previous = json.loads((source / 'prepared.json').read_text())
    hashes = code_hashes()
    matched = validation_protocol(source, previous['manifest_sha256'], hashes, DESCRIPTION_SCHEMA)
    out = Path(args.run_dir).resolve()
    spans = Path(args.peer_repo) / 'configs/task_spans.csv'
    with spans.open() as stream:
        specs = {row['participant']: row for row in csv.DictReader(stream)}
    pairs = {row[0]: row[1:] for row in args.pair}
    if set(pairs) != set(specs) or len(pairs) != len(args.pair):
        raise ValueError('Supply exactly one --pair each for P34, P48 and P61')
    records, sources = [], {}
    for participant, (eaf, notes) in pairs.items():
        start, end = (seconds(specs[participant][key]) for key in ('start', 'end'))
        expected = [(t, min(t + WINDOW, end)) for t in range(start, end, WINDOW)]
        notes = Path(notes)
        raw = [json.loads(line) for line in notes.read_text().splitlines()]
        if sorted((row['start'], row['end']) for row in raw) != expected:
            raise ValueError(f'{participant}: descriptions must cover every clip on Khushi’s task grid')
        for index, row in enumerate(sorted(raw, key=lambda row: row['start'])):
            description = row.get('desc')
            if not isinstance(description, str) or not description.strip():
                raise ValueError(f'{participant}: description missing at {row["start"]}')
            records.append(dict(id=f'{participant}_{index:06d}', recording=participant,
                                start=row['start'], end=row['end'], description=description.strip()))
        sources[participant] = dict(description_sha256=digest(notes), eaf_sha256=digest(eaf))
    out.mkdir(parents=True, exist_ok=False)
    for participant, (eaf, _) in pairs.items():
        shutil.copyfile(eaf, out / f'{participant}.eaf')
    shutil.copyfile(spans, out / 'task_spans.csv')
    (out / 'features.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
    (out / 'prompt.txt').write_text(DESCRIPTION_PROMPT + '\n')
    save(out / 'prepared.json', dict(schema=DESCRIPTION_SCHEMA, windows=len(records),
         features_sha256=digest(out / 'features.jsonl'), prompt_sha256=digest(out / 'prompt.txt'),
         code_sha256=hashes, matched_validation=matched, sources=sources,
         spans_sha256=digest(out / 'task_spans.csv')))
    print(f'Prepared {len(records)} clips across {sum(r["end"] - r["start"] for r in records)} task seconds')


def evaluate(args):
    out, config, records = inputs(args.run_dir)
    predictions = read_predictions(out / 'predictions.jsonl', records)
    if len(predictions) != len(records):
        raise ValueError('Finish scoring every clip before evaluation')
    spans = out / 'task_spans.csv'
    if digest(spans) != config['spans_sha256']:
        raise ValueError('Task spans changed after preparation')
    pairs = []
    for participant, source in config['sources'].items():
        eaf = out / f'{participant}.eaf'
        if digest(eaf) != source['eaf_sha256']:
            raise ValueError(f'Annotation changed for {participant}')
        path = out / f'{participant}.peer.windows.jsonl'
        with path.open('w') as stream:
            for row in predictions:
                if row['recording'] != participant:
                    continue
                # The peer evaluator uses B for off-task. Map by meaning.
                probs = {'A': row['probs']['on_task'], 'B': row['probs']['off_task']}
                stream.write(json.dumps(dict(start=row['start'], end=row['end'], probs=probs)) + '\n')
        pairs.extend(['--pair', participant, str(eaf), str(path)])
    for threshold in ('0.5', '0.7'):
        subprocess.run([sys.executable, str(Path(args.peer_repo) / 'src/evaluate_binary.py'),
                        '--spans', str(spans), '--per-second', '--off-threshold', threshold,
                        '--out-dir', str(out / f'eval_at_{threshold}'), *pairs], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    prep = subparsers.add_parser('prepare')
    prep.add_argument('--validation-run', required=True)
    prep.add_argument('--pair', nargs=3, action='append', required=True,
                      metavar=('PARTICIPANT', 'EAF', 'DESCRIPTIONS'))
    ev = subparsers.add_parser('evaluate')
    for sub in (prep, ev):
        sub.add_argument('--peer-repo', required=True)
        sub.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    (prepare if args.command == 'prepare' else evaluate)(args)


if __name__ == '__main__':
    main()
