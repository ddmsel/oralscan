# Parameterised copy of v17_ft/evaluate_ft.py: NAME, EMB (embedding file), SPLITS (default tune only), RES (output json).
# Truth = certain labels of the original label file, so all models are compared on the same patients.
# Step 3: audit score with base vs fine-tuned embeddings (same crops), anatomy part and anatomy + shade.
# Score per lateral photo = sum over teeth (e_lat - mean of lateral teeth with the same view and FDI) . (e_F[f] - e_F[con f]),
# scaled by the SD of a random-other-frontal negative control (as the audit). Shade from the audit's per-photo Lab z
# (side_emb.npz, v1 numbering). Truth: certain labels; reported on the tune and test patients (test scored once).
import json, csv, collections, numpy as np
W = 'study/v17_ft/'; I = json.load(open(W + 'crops_index.json')); IDX = [tuple(x) for x in I['idx']]
split = {int(k): v for k, v in json.load(open('study/v15_scans/matcher_split.json')).items()}
M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}
d = np.load('study/v14_v2/D/side_emb.npz'); ZS = {(int(p), str(v), int(f)): z for p, v, f, z in zip(d['patient'], d['view'], d['fdi'], d['z'])}
TR = {}
for r in csv.DictReader(open('study/v15_scans/iop_compass_v2_side_labels.csv')):
    if r['label'] in ('swapped', 'correct as is'): TR[(int(r['patient_v2']), r['released_label'])] = 1 if r['label'] == 'correct as is' else -1
SW = {1: 2, 2: 1, 3: 4, 4: 3}; con = lambda f: SW[f // 10] * 10 + f % 10
by = collections.defaultdict(dict)
for i, (p, v, f) in enumerate(IDX): by[(p, v)][f] = i
pts = sorted({p for p, v, f in IDX}); rng = np.random.default_rng(0); perm = dict(zip(pts, rng.permutation(pts)))
def run(E, use_shade):
    ME = collections.defaultdict(list)
    for (p, v), D in by.items():
        if v != 'Center':
            for f, i in D.items(): ME[(v, f)].append(i)
    ME = {k: E[v].mean(0) for k, v in ME.items()}
    def rows(p, v, ref):
        F = by.get((ref, 'Center'), {}); out = []
        for f, i in by.get((p, v), {}).items():
            g = con(f)
            if f in F and g in F:
                an = float((E[i] - ME[(v, f)]) @ (E[F[f]] - E[F[g]])); sh = 0.0
                if use_shade:
                    zi, za, zb = ZS.get((M.get(p), v, f)), ZS.get((M.get(ref), 'Center', f)), ZS.get((M.get(ref), 'Center', g))
                    if zi is not None and za is not None and zb is not None: sh = float(zi @ (za - zb))
                out.append((an, sh))
        return out
    R = {(p, v): rows(p, v, p) for p in pts for v in ('Left', 'Right')}; NR = [rows(p, v, int(perm[p])) for p in pts for v in ('Left', 'Right') if perm[p] != p]
    sa = np.std([sum(x[0] for x in r) for r in R.values() if r]); ss = np.std([sum(x[1] for x in r) for r in R.values() if r]) or 1
    tot = lambda r: sum(x[0] / sa + (x[1] / ss if use_shade else 0) for x in r)
    nz = np.array([tot(r) for r in NR if r]); ns = nz.std(); z = {k: tot(r) / ns for k, r in R.items() if r}
    res = {'negctl_pct_own': round(100 * float((nz > 0).mean()), 1)}
    for s in SPL:
        keys = [k for k in z if k in TR and split.get(k[0]) == s]; acc = np.mean([np.sign(z[k]) == TR[k] for k in keys])
        P = collections.defaultdict(dict)
        for k in keys: P[k[0]][k[1]] = z[k] * TR[k]
        S = np.array([(d_['Left'] + d_['Right']) / np.sqrt(2) for d_ in P.values() if len(d_) == 2])
        res[s] = dict(photo_acc=round(100 * float(acc), 2), patient_acc=round(100 * float((S > 0).mean()), 2), weak_pct=round(100 * float((np.abs(S) < 1).mean()), 1), n_photos=len(keys), n_patients=len(S))
    return res
OUT = {}
import os
SPL = os.environ.get('SPLITS', 'tune').split(',')
for name, path in ((os.environ['NAME'], os.environ['EMB']),):
    E = np.load(path).astype(np.float32)
    for sh in (False, True): OUT[f'{name} | {"anatomy+shade" if sh else "anatomy only"}'] = r = run(E, sh); print(f'{name} | {"anatomy+shade" if sh else "anatomy only"}', json.dumps(r), flush=True)
json.dump(OUT, open(os.environ['RES'], 'w'), indent=1)
