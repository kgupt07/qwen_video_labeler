"""One-to-one event matching with a start/end boundary collar."""
import math
from .data import LABELS, IDS


def event_timing(rows, events, tolerance):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Boundary tolerance must be finite and nonnegative')
    predicted = [(float(r['start_sec']), float(r['end_sec']), IDS.index(r['label_id']))
                 for r in rows if r['label_id'] != 'on_task']
    human = [(s,e,k) for s,e,k in events if k == 0]
    edges = {}
    for i,(s,e,k) in enumerate(human):
        edges[i] = [j for j,(ps,pe,pk) in enumerate(predicted)
                    if pk == k and abs(ps-s) <= tolerance and abs(pe-e) <= tolerance]
        edges[i].sort(key=lambda j: abs(predicted[j][0]-s)+abs(predicted[j][1]-e))
    # Maximum-cardinality bipartite matching: each event can be credited once.
    owners = {}
    def assign(i, seen):
        for j in edges[i]:
            if j in seen: continue
            seen.add(j)
            if j not in owners or assign(owners[j], seen):
                owners[j] = i
                return True
        return False
    for i in range(len(human)): assign(i,set())
    matched = {i:j for j,i in owners.items()}
    per_class = {}
    for k in range(1):
        tp = sum(human[i][2] == k for i in matched)
        nh = sum(l == k for s,e,l in human)
        npred = sum(l == k for s,e,l in predicted)
        per_class[LABELS[k]] = dict(human_events=nh,predicted_events=npred,matches=tp,
            precision=tp/npred if npred else 0,recall=tp/nh if nh else None,
            f1=2*tp/(npred+nh) if npred+nh else None)
    details = []
    for i,(s,e,k) in enumerate(human):
        candidates = [j for j,p in enumerate(predicted) if p[2] == k]
        nearest = min(candidates,key=lambda j:max(abs(predicted[j][0]-s),abs(predicted[j][1]-e))) if candidates else None
        j = matched.get(i,nearest)
        d = dict(label=LABELS[k],human_start_sec=s,human_end_sec=e,matched=i in matched,
                 candidate_type='matched' if i in matched else 'nearest same-label (unmatched)')
        if j is not None:
            ps,pe,_ = predicted[j]
            d.update(predicted_start_sec=ps,predicted_end_sec=pe,start_error_sec=ps-s,
                     end_error_sec=pe-e,required_buffer_sec=max(abs(ps-s),abs(pe-e)))
        details.append(d)
    return dict(tolerance_sec=tolerance,rule='Same category, both start and end within tolerance; one-to-one maximum-cardinality matching. on_task excluded.',
                per_class=per_class,human_event_details=details,
                predicted_events=[dict(label=LABELS[k],start_sec=s,end_sec=e,matched=j in owners) for j,(s,e,k) in enumerate(predicted)])
