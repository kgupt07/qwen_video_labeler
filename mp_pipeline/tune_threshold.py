"""Select a binary decision threshold using validation predictions only."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .data import annotations, digest
from .predict import segments
from .evaluate import evaluate_segments


def sweep(records, duration, events):
    # Predeclared grid/objective; ties prefer the threshold closest to 0.5.
    results = []
    for threshold in np.linspace(0, 1, 101):
        report = evaluate_segments(segments(records, duration, float(threshold)), events)
        results.append(dict(threshold=float(threshold), **report))
    selected = max(results, key=lambda r: (r['macro_f1'], -abs(r['threshold']-0.5), r['threshold']))
    return dict(threshold=selected['threshold'], objective='duration-weighted macro_f1',
                tie_break='closest to 0.5, then higher threshold',
                baseline=results[50], selected=selected, sweep=results)


def validation_row(config, meta):
    matches = [r for r in config['manifest']
               if Path(r['video']).resolve() == Path(meta['video']).resolve()]
    if len(matches) != 1 or matches[0]['split'] != 'val':
        raise ValueError('Threshold selection requires a validation recording from the checkpoint manifest')
    row = matches[0]
    if row['annotations_complete'] is not True:
        raise ValueError('Complete annotations required')
    if digest(row['eaf']) != config['eaf_sha256'][row['id']]:
        raise ValueError('Validation annotations changed since training')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction-prefix', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError('Use a fresh tuning output path')
    prefix = args.prediction_prefix
    metadata = json.loads(Path(prefix+'.metadata.json').read_text())
    if metadata['checkpoint_sha256'] != digest(args.checkpoint):
        raise ValueError('Predictions were produced by a different checkpoint')
    config = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['config']
    if config['labels'] != ['off_task', 'on_task']:
        raise ValueError('Binary checkpoint required')
    meta = metadata['cache_metadata']
    row = validation_row(config, meta)
    records = [json.loads(line) for line in Path(prefix+'.windows.jsonl').read_text().splitlines() if line.strip()]
    events = annotations(row['eaf'], meta['duration'], row.get('tier','default'), row['video'])
    result = sweep(records, meta['duration'], events)
    result.update(validation_recording=row['id'], checkpoint_sha256=metadata['checkpoint_sha256'],
                  eaf_sha256=digest(row['eaf']), prediction_arguments=metadata['arguments'])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'sweep'}, indent=2))
    print(f'Saved full threshold sweep to {out}. No test annotations loaded.')


if __name__ == '__main__':
    main()
