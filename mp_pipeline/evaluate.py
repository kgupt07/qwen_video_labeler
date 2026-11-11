import argparse
import csv
import json
import numpy as np
from .data import annotations, LABELS, IDS


def metrics(cm):
    cm = np.asarray(cm, dtype=float)
    support = cm.sum(1); predicted = cm.sum(0); tp = cm.diagonal()
    precision = np.divide(tp, predicted, out=np.zeros(len(LABELS)), where=predicted>0)
    recall = np.divide(tp, support, out=np.zeros(len(LABELS)), where=support>0)
    f1 = np.divide(2*tp, support+predicted, out=np.zeros(len(LABELS)), where=support+predicted>0)
    return dict(confusion=cm.tolist(), accuracy=float(tp.sum()/cm.sum()) if cm.sum() else 0,
        macro_f1=float(f1.mean()), per_class={l:dict(precision=float(precision[i]),
        recall=float(recall[i]), f1=float(f1[i]), support=float(support[i])) for i,l in enumerate(LABELS)})


def evaluate_segments(rows, events):
    rows = sorted(rows, key=lambda r: r['start_sec'])
    if not rows or abs(rows[0]['start_sec']) > 1e-6:
        raise ValueError('Predictions must begin at zero')
    last = 0.; cm = np.zeros((len(LABELS),len(LABELS)))
    from .data import coverage
    for r in rows:
        s,e = r['start_sec'],r['end_sec']
        if abs(s-last)>1e-6 or e<=s:
            raise ValueError('Prediction gaps, overlaps, or invalid interval')
        cm[:,IDS.index(r['label_id'])] += coverage(events,s,e)*(e-s)
        last=e
    out=metrics(cm);out['units']='seconds';out['duration']=last
    out['always_on_task_accuracy']=float(cm[1].sum()/cm.sum())
    out['off_task_recall']=float(cm[0,0]/cm[0].sum()) if cm[0].sum() else None
    out['assumption']='Unannotated time is on_task; annotations must be exhaustive.'
    return out


def main():
    p=argparse.ArgumentParser(description='Duration-based evaluation against a fully annotated EAF.')
    p.add_argument('--segments',required=True);p.add_argument('--eaf',required=True)
    p.add_argument('--tier',default='default');p.add_argument('--out',required=True)
    p.add_argument('--boundary-tolerance-sec',type=float,default=None,help='Also report one-to-one event scores with this start/end timing buffer; original duration scores are preserved.')
    p.add_argument('--annotations-complete',action='store_true',required=True)
    a=p.parse_args()
    if a.segments.endswith('.json'):
        rows=json.load(open(a.segments))
    else:
        rows=list(csv.DictReader(open(a.segments)))
    for r in rows:
        r['start_sec']=float(r['start_sec']);r['end_sec']=float(r['end_sec'])
    if not rows:raise ValueError('Empty predictions')
    events=annotations(a.eaf,max(r['end_sec'] for r in rows),a.tier)
    result=evaluate_segments(rows,events)
    if a.boundary_tolerance_sec is not None:
        from .event_timing import event_timing
        result['event_timing_exact'] = event_timing(rows,events,0)
        result['event_timing_buffered'] = event_timing(rows,events,a.boundary_tolerance_sec)
    from pathlib import Path
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
