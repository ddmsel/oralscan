# Paper statistics for the fine-tuned audit (anatomy + shade, scored as relabel.py, no group channel), on patients NOT used in
# fine-tuning (tune + test), and on the test patients alone. Truth = certain labels (pre-rerun label file).
import json, csv, collections, numpy as np
exec(open('study/v20_relabel/relabel.py').read().split('G = {int(k)')[0])
split = {int(k): v for k, v in json.load(open('study/v15_scans/matcher_split.json')).items()}
TRp = {}
for r in csv.DictReader(open('study/v15_scans/iop_compass_v2_side_labels.csv')):
    if r['label'] in ('swapped', 'correct as is'): TRp[(int(r['patient_v2']), r['released_label'])] = 1 if r['label'] == 'correct as is' else -1
# per-tooth terms (with tooth number)
def rows_f(p, v):
    F = by.get((p, 'Center'), {}); out = []
    for f, i in by.get((p, v), {}).items():
        g = con(f)
        if f in F and g in F:
            an = float((E[i] - ME[(v, f)]) @ (E[F[f]] - E[F[g]])); sh = 0.0
            zi, za, zb = ZS.get((M.get(p), v, f)), ZS.get((M.get(p), 'Center', f)), ZS.get((M.get(p), 'Center', g))
            if zi is not None and za is not None and zb is not None: sh = float(zi @ (za - zb))
            out.append((f, an, sh))
    return out
RF = {k: rows_f(*k) for k in R}
T = []
for (p, v), rows in RF.items():
    if (p, v) not in TRp or split.get(p) not in ('tune', 'test'): continue
    qc = collections.Counter(f // 10 for f, _, _ in rows); near = {max((1, 2), key=lambda q: qc[q]), max((3, 4), key=lambda q: qc[q])}
    for f, an, sh in rows: T.append(dict(p=p, v=v, f=f, a=an / sa / ns, s=sh / ss / ns, y=TRp[(p, v)], near=(f // 10) in near))
def grp(t):
    if not t['near']: return 'Opposite side, seen across the midline'
    return 'Photographed side, ' + {1: 'central incisor', 2: 'lateral incisor', 3: 'canine', 4: 'first premolar', 5: 'second premolar'}[t['f'] % 10]
G = collections.defaultdict(list)
for t in T: G[grp(t)].append(t); G['All teeth'].append(t)
tot = sum((t['a'] + t['s']) * t['y'] for t in T)
tab = {}
for k, L in G.items():
    a = np.array([t['a'] for t in L]); s = np.array([t['s'] for t in L]); y = np.array([t['y'] for t in L])
    tab[k] = dict(n=len(L), anat=round(100 * float(np.mean(np.sign(a) == y)), 1), shade=round(100 * float(np.mean(np.sign(s) == y)), 1),
                  comb=round(100 * float(np.mean(np.sign(a + s) == y)), 1), share=round(100 * float(np.sum((a + s) * y) / tot), 1),
                  share_anat=round(100 * float(np.sum(a * y) / np.sum((a + s) * y)), 1))
out = {'tooth_table_tune_test': tab}
# photo / patient accuracy and confidence, tune+test and test
for nm, ss_ in (('tune+test', ('tune', 'test')), ('test', ('test',))):
    K = [k for k in ZP if k in TRp and split.get(k[0]) in ss_]; z = np.array([ZP[k] for k in K]); y = np.array([TRp[k] for k in K]); ok = np.sign(z) == y
    P = collections.defaultdict(dict)
    for k in K: P[k[0]][k[1]] = (ZP[k], TRp[k])
    S = np.array([(d['Left'][0] + d['Right'][0]) / np.sqrt(2) for d in P.values() if len(d) == 2]); Y = np.array([d['Left'][1] for d in P.values() if len(d) == 2]); okp = np.sign(S) == Y
    out[nm] = dict(n_photos=len(K), photo_acc=round(100 * float(ok.mean()), 1), photo_correct=int(ok.sum()), n_pat=len(S), pat_acc=round(100 * float(okp.mean()), 1), pat_correct=int(okp.sum()),
                   photos_absz_ge1=int((np.abs(z) >= 1).sum()), acc_absz_ge1=round(100 * float(ok[np.abs(z) >= 1].mean()), 1), photos_absz_ge2=int((np.abs(z) >= 2).sum()), acc_absz_ge2=round(100 * float(ok[np.abs(z) >= 2].mean()), 1),
                   pats_ge2=int((np.abs(S) >= 2).sum()), acc_pats_ge2=round(100 * float(okp[np.abs(S) >= 2].mean()), 1), median_teeth=float(np.median([len(R[k]) for k in K])))
# negative control share own side, all photos
negz = np.array([sum(x[0] / sa + x[1] / ss for x in r) / ns for r in NR if r]); out['negctl_pos_pct'] = round(100 * float((negz > 0).mean()), 1)
# whole dataset (all patients): direction of calls
allz = np.array(list(ZP.values())); out['all_photos'] = dict(n=len(allz), pct_reversed_call=round(100 * float((allz < 0).mean()), 1))
print(json.dumps(out, indent=1)); json.dump(out, open('study/v26_paper/ft_stats.json', 'w'), indent=1)
