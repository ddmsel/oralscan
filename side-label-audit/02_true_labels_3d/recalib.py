# Recalibrate the scan evidence. Problem found: the control (another patient's scan) fits BOTH sides equally badly, so its
# spread (MAD 0.032) understates how much the real scan's side difference varies; real differences of 0.2 became z = -4.
# Fix: (1) drop camera fits where neither side fits well (min error > 0.4 tooth widths); (2) calibrate each evidence source
# on anchor patients the audit calls reversed with strength >= 3 (taken as swapped): density f(e) from anchors,
# as-released density = mirror f(-e). Likelihood ratios multiply (sources assumed independent); audit LR as before
# (empirical density of all audit strengths vs its mirror, anchors excluded from nothing). Prior 0.5% as released.
import json, csv, collections, numpy as np
C = json.load(open('study/v15_scans/combine.json'))['rows']; PN = json.load(open('study/v15_scans/pnp_match5.json')); PR = json.load(open('study/v15_scans/pnp_retry.json'))
for k, v in PR.items():   # retried fits (incisors added, more focal lengths) replace failed ones when they fit
    if k in PN and min(PN[k]['er'], PN[k]['el']) > 0.4 and min(v['er'], v['el']) <= 0.4: PN[k] = v
AU = {int(k): v for k, v in json.load(open('study/v14_v2/v3/audit_v3_results.json'))['patients'].items()}
QMAX = 0.4; prior = 0.005
def e1q(p):
    a, b = PN.get(f'{p}|Left'), PN.get(f'{p}|Right'); parts = []
    if a and min(a['er'], a['el']) <= QMAX and abs(a['d']) < 10: parts.append(a['d'])
    if b and min(b['er'], b['el']) <= QMAX and abs(b['d']) < 10: parts.append(-b['d'])
    return float(np.sum(parts)) if parts else None
def kde(x):
    x = np.asarray(x); bw = 1.06 * x.std() * len(x) ** -0.2; return lambda v: float(np.mean(np.exp(-0.5 * ((v - x) / bw) ** 2))) + 1e-12
PC = {int(k): v for k, v in json.load(open('study/v15_scans/presence_cue.json'))['scan'].items()}
for r in C: r['e1q'] = e1q(r['v2']); r['e4'] = PC.get(r['v2']) if PC.get(r['v2']) else None   # tooth presence (scan): only when informative
anch = [r for r in C if r['e3'] >= 3]
f1 = kde([r['e1q'] for r in anch if r['e1q'] is not None]); f2 = kde([r['e2'] for r in anch if r.get('e2') is not None]); f4 = kde([r['e4'] for r in C if r.get('e4') is not None and r['e3'] >= 1.5]); f3 = kde([v['toward_reversal'] for v in AU.values()])
OUT = dict(n_anchor=len(anch), e1_anchor_pos=round(float(np.mean([r['e1q'] > 0 for r in anch if r['e1q'] is not None])) * 100, 1), e2_anchor_pos=round(float(np.mean([r['e2'] > 0 for r in anch if r.get('e2') is not None])) * 100, 1))
for r in C:
    lr = 1.0; parts = {}
    for k, fn in (('e1q', f1), ('e2', f2), ('e4', f4)):
        v = r.get(k)
        if v is not None: l = fn(-v) / fn(v); lr *= l; parts[k] = l
    l3 = f3(-r['e3']) / f3(r['e3']); lr *= l3
    r['lr_scan'] = float(np.prod(list(parts.values()))) if parts else None; r['lr_audit'] = l3
    r['p_new'] = prior * lr / (prior * lr + 1 - prior)
    r['lab_new'] = 'swapped' if r['p_new'] < 0.01 else 'correct as is' if r['p_new'] > 0.5 else 'unknown'
OUT['labels'] = dict(collections.Counter(r['lab_new'] for r in C))
OUT['scan_alone'] = dict(collections.Counter('swapped' if (r['lr_scan'] or 1) < 0.1 else 'as released' if (r['lr_scan'] or 1) > 10 else 'weak' for r in C))
print(json.dumps(OUT, indent=1))
json.dump(dict(OUT=OUT, rows=C), open('study/v15_scans/recalib.json', 'w'), indent=1, default=float)
