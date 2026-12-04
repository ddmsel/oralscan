# Held-out accuracy of the fine-tuned audit restricted to test patients whose labels used a 3D scan (evidence audit+scan).
import json, csv, collections, numpy as np
exec(open('study/v20_relabel/relabel.py').read().split('G = {int(k)')[0])
split = {int(k): v for k, v in json.load(open('study/v15_scans/matcher_split.json')).items()}
L = collections.defaultdict(list)
for r in csv.DictReader(open('study/v15_scans/iop_compass_v2_side_labels.csv')): L[int(r['patient_v2'])].append(r)
for name, keep in (('all test', lambda p: True), ('test with scan', lambda p: L[p][0]['evidence'] == 'audit+scan')):
    P = [p for p, rs in L.items() if split.get(p) == 'test' and len(rs) == 2 and all(r['label'] in ('swapped', 'correct as is') for r in rs) and keep(p)]
    okp, okf = [], []
    for p in P:
        y = {r['released_label']: (1 if r['label'] == 'correct as is' else -1) for r in L[p]}
        zl, zr = ZP.get((p, 'Left')), ZP.get((p, 'Right'))
        if zl is None or zr is None: continue
        okf += [np.sign(zl) == y['Left'], np.sign(zr) == y['Right']]; okp.append(np.sign(zl + zr) == y['Left'])
    print(name, 'patients', len(okp), sum(okp), round(100 * np.mean(okp), 1), '| photos', len(okf), sum(okf), round(100 * np.mean(okf), 1))
