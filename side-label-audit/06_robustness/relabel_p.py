# Parameterised copy of v20_relabel/relabel.py: EMB, OUTCSV. previous_label compares with the pre-rerun file as before.
# Rerun of the per-photo side labels with the improved audit (pre-specified before looking at the result):
# (1) audit strength from the fine-tuned DINOv2 embeddings (study/v17_ft/emb_ft.npy), anatomy + shade, scored exactly as in
#     study/v17_ft/evaluate_ft.py, per photo in negative-control SD units (z > 0 = as released);
#     patient strength toward reversal = -(zL + zR)/sqrt(2);
# (2) plus the upper-jaw tooth-group windows, X = (S_left - S_right)/SD, weight 0.3 (the CV weight found in study/v19_groups/group_upper);
# (3) everything else as in recalib.py and labels.py: scan sources calibrated on the same anchors (old audit strength >= 3),
#     audit LR from the empirical density of the new strength vs its mirror, prior 0.5% as released, same thresholds and rules.
# Patients without fine-tuned crops or group scores keep the missing part at 0 (fine-tuned) or fall back to the old audit.
# Caveat: patients in the fine-tuning train split were scored by a model trained on their earlier labels (not independent);
# the earlier-unknown patients were never used in training.
import json, csv, collections, numpy as np
W = 'study/v17_ft/'; I = json.load(open(W + 'crops_index.json')); IDX = [tuple(x) for x in I['idx']]
M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}
d = np.load('study/v14_v2/D/side_emb.npz'); ZS = {(int(p), str(v), int(f)): z for p, v, f, z in zip(d['patient'], d['view'], d['fdi'], d['z'])}
SW = {1: 2, 2: 1, 3: 4, 4: 3}; con = lambda f: SW[f // 10] * 10 + f % 10
by = collections.defaultdict(dict)
for i, (p, v, f) in enumerate(IDX): by[(p, v)][f] = i
pts = sorted({p for p, v, f in IDX}); rng = np.random.default_rng(0); perm = dict(zip(pts, rng.permutation(pts)))
import os
E = np.load(os.environ['EMB']).astype(np.float32)
ME = collections.defaultdict(list)
for (p, v), D in by.items():
    if v != 'Center':
        for f, i in D.items(): ME[(v, f)].append(i)
ME = {k: E[v].mean(0) for k, v in ME.items()}
def rows_(p, v, ref):
    F = by.get((ref, 'Center'), {}); out = []
    for f, i in by.get((p, v), {}).items():
        g = con(f)
        if f in F and g in F:
            an = float((E[i] - ME[(v, f)]) @ (E[F[f]] - E[F[g]])); sh = 0.0
            zi, za, zb = ZS.get((M.get(p), v, f)), ZS.get((M.get(ref), 'Center', f)), ZS.get((M.get(ref), 'Center', g))
            if zi is not None and za is not None and zb is not None: sh = float(zi @ (za - zb))
            out.append((an, sh))
    return out
R = {(p, v): rows_(p, v, p) for p in pts for v in ('Left', 'Right')}; NR = [rows_(p, v, int(perm[p])) for p in pts for v in ('Left', 'Right') if perm[p] != p]
sa = np.std([sum(x[0] for x in r) for r in R.values() if r]); ss = np.std([sum(x[1] for x in r) for r in R.values() if r]) or 1
tot = lambda r: sum(x[0] / sa + x[1] / ss for x in r)
ns = np.array([tot(r) for r in NR if r]).std(); ZP = {k: tot(r) / ns for k, r in R.items() if r}
G = {int(k): v for k, v in json.load(open('study/v19_groups/group_upper/group_scores.json')).items()}
gx = {p: v[0] - v[1] for p, v in G.items() if v[0] is not None and v[1] is not None}; gsd = np.std(list(gx.values()))
AU = {int(k): v for k, v in json.load(open('study/v14_v2/v3/audit_v3_results.json'))['patients'].items()}
NEW = {}
for p in AU:
    zl, zr = ZP.get((p, 'Left')), ZP.get((p, 'Right'))
    if zl is None and zr is None: NEW[p] = (AU[p]['toward_reversal'], 'old audit'); continue
    ft = -((zl or 0) + (zr or 0)) / np.sqrt(2 if zl is not None and zr is not None else 1)
    NEW[p] = (ft + 0.3 * gx.get(p, 0) / gsd, 'fine-tuned + upper groups' if p in gx else 'fine-tuned')
# ---- recalib with the new audit strength
C = json.load(open('study/v15_scans/recalib.json'))['rows']
def kde(x):
    x = np.asarray(x); bw = 1.06 * x.std() * len(x) ** -0.2; return lambda v: float(np.mean(np.exp(-0.5 * ((v - x) / bw) ** 2))) + 1e-12
anch = [r for r in C if r['e3'] >= 3]
f1 = kde([r['e1q'] for r in anch if r['e1q'] is not None]); f2 = kde([r['e2'] for r in anch if r.get('e2') is not None]); f4 = kde([r['e4'] for r in C if r.get('e4') is not None and r['e3'] >= 1.5])
f3 = kde([v[0] for v in NEW.values()]); prior = 0.005
for r in C:
    lr = 1.0
    for k, fn in (('e1q', f1), ('e2', f2), ('e4', f4)):
        v = r.get(k)
        if v is not None: lr *= fn(-v) / fn(v)
    e3n = NEW[r['v2']][0] if r['v2'] in NEW else r['e3']; r['e3n'] = e3n
    lr *= f3(-e3n) / f3(e3n); r['p2'] = prior * lr / (prior * lr + 1 - prior)
byv2 = {r['v2']: r for r in C}
post = lambda z: prior * f3(-z) / (prior * f3(-z) + (1 - prior) * f3(z))
# ---- labels, same rules as labels.py
OLD = {r['file']: r for r in csv.DictReader(open('study/v15_scans/iop_compass_v2_side_labels.csv'))}
CONF = {118, 481, 899, 69, 259, 210, 711}; DISP = {69, 259}; out = []
for o in OLD.values():
    p2 = int(o['patient_v2']); view = o['released_label']; r = byv2.get(p2)
    s, src = NEW.get(p2, (float(o['audit_strength']), 'old audit'))
    pa = r['p2'] if r else post(s)
    lab = 'swapped' if pa < 0.01 else 'correct as is' if pa > 0.5 else 'unknown'
    z = ZP.get((p2, view)); note = [x for x in o['notes'].split(' | ') if x and not x.startswith('this photo alone')]
    if p2 in CONF: lab = 'correct as is'
    elif lab == 'swapped' and z is not None and z >= 2: lab = 'unknown'; note.append('this photo alone looks as released (fine-tuned audit z >= 2)')
    n = dict(o); n.update(label=lab, corrected_view=('Right' if view == 'Left' else 'Left') if lab == 'swapped' else (view if lab == 'correct as is' else ''),
             p_as_released=round(pa, 4), evidence=('audit+scan' if r else 'audit only'), audit_strength_v2=round(s, 2), audit_v2_source=src,
             photo_audit_z_v2=None if z is None else round(z, 2), previous_label=o['label'], notes=' | '.join(note))
    out.append(n)
with open(os.environ['OUTCSV'], 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
tr = collections.Counter((o['previous_label'], o['label']) for o in out)
res = dict(photos=len(out), new=dict(collections.Counter(o['label'] for o in out)), old=dict(collections.Counter(o['previous_label'] for o in out)),
           transitions={f'{a} -> {b}': c for (a, b), c in sorted(tr.items())},
           patients_new=dict(collections.Counter(o['label'] for o in out[::2])), sources=dict(collections.Counter(v[1] for v in NEW.values())),
           old_vs_new_strength_sign_agree=round(100 * float(np.mean([np.sign(NEW[p][0]) == np.sign(AU[p]['toward_reversal']) for p in AU])), 1))
print(json.dumps(res, indent=1)); json.dump(res, open(os.environ['OUTCSV'][:-4] + '_summary.json', 'w'), indent=1)
