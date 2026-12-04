# Confidence for the fine-tuned audit: share of correct calls by strength, on certain-label patients NOT used in fine-tuning
# (tune + test split). Photo: |z| bands; patient: |zL + zR|/sqrt(2) bands (anatomy + shade, as in relabel.py, no groups).
import json, csv, collections, numpy as np
exec(open('study/v20_relabel/relabel.py').read().split('G = {int(k)')[0])
split = {int(k): v for k, v in json.load(open('study/v15_scans/matcher_split.json')).items()}
TR = {}
for r in csv.DictReader(open('study/v15_scans/iop_compass_v2_side_labels.csv')):
    if r['label'] in ('swapped', 'correct as is'): TR[(int(r['patient_v2']), r['released_label'])] = 1 if r['label'] == 'correct as is' else -1
K = [k for k in ZP if k in TR and split.get(k[0]) in ('tune', 'test')]; z = np.array([ZP[k] for k in K]); y = np.array([TR[k] for k in K]); ok = np.sign(z) == y
out = {'photo': {}, 'patient': {}}
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 99)):
    m = (np.abs(z) >= lo) & (np.abs(z) < hi); out['photo'][f'{lo}-{hi}'] = dict(n=int(m.sum()), correct=round(100 * float(ok[m].mean()), 1) if m.any() else None)
P = collections.defaultdict(dict)
for k in K: P[k[0]][k[1]] = (ZP[k], TR[k])
S = np.array([(d['Left'][0] + d['Right'][0]) / np.sqrt(2) for d in P.values() if len(d) == 2]); Y = np.array([d['Left'][1] for d in P.values() if len(d) == 2]); okp = np.sign(S) == Y
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 99)):
    m = (np.abs(S) >= lo) & (np.abs(S) < hi); out['patient'][f'{lo}-{hi}'] = dict(n=int(m.sum()), correct=round(100 * float(okp[m].mean()), 1) if m.any() else None)
out['photo_all'] = round(100 * float(ok.mean()), 1); out['patient_all'] = round(100 * float(okp.mean()), 1)
for p in (798, 277): out[f'z_{p}'] = dict(Left=round(ZP[(p, 'Left')], 2), Right=round(ZP[(p, 'Right')], 2), patient=round((ZP[(p, 'Left')] + ZP[(p, 'Right')]) / np.sqrt(2), 2), split=split.get(p))
print(json.dumps(out, indent=1)); json.dump(out, open('study/v24_fig/calib_ft.json', 'w'), indent=1)
