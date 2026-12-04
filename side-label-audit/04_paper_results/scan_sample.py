# Paper numbers restricted to patients whose labels used a 3D scan (drops the 49 photo-only certain patients).
import json, csv, collections, numpy as np, re
L = collections.defaultdict(list)
for r in csv.DictReader(open('study/v15_scans/iop_compass_v2_side_labels.csv')): L[int(r['patient_v2'])].append(r)
SCAN = {p for p, rs in L.items() if rs[0]['evidence'] == 'audit+scan'}
split = {int(k): v for k, v in json.load(open('study/v15_scans/matcher_split.json')).items()}
cert = {p for p, rs in L.items() if len(rs) == 2 and all(r['label'] in ('swapped', 'correct as is') for r in rs)}
out = {'counts': dict(collections.Counter(split.get(p) for p in cert & SCAN))}
pre = open('study/v20_relabel/relabel.py').read().split('G = {int(k)')[0]
def acc(embfile):
    g = {}; exec(pre.replace("W + 'emb_ft.npy'", repr(embfile)), g); ZP = g['ZP']; res = {}
    for s in ('tune', 'test'):
        P = [p for p in cert & SCAN if split.get(p) == s]; okp, okf, zs, Ss = [], [], [], []
        for p in P:
            y = {r['released_label']: (1 if r['label'] == 'correct as is' else -1) for r in L[p]}
            zl, zr = ZP.get((p, 'Left')), ZP.get((p, 'Right'))
            if zl is None or zr is None: continue
            okf += [np.sign(zl) == y['Left'], np.sign(zr) == y['Right']]; zs += [zl, zr]; S = (zl + zr) / np.sqrt(2); Ss.append(S); okp.append(np.sign(S) == y['Left'])
        okf, zs, okp, Ss = map(np.array, (okf, zs, okp, Ss))
        res[s] = dict(pat=len(okp), pat_ok=int(okp.sum()), pat_acc=round(100 * okp.mean(), 1), ph=len(okf), ph_ok=int(okf.sum()), ph_acc=round(100 * okf.mean(), 1),
                      ph_ge1=int((abs(zs) >= 1).sum()), ph_ge1_pct=round(100 * (abs(zs) >= 1).mean()), ph_ge1_acc=round(100 * okf[abs(zs) >= 1].mean(), 1),
                      ph_ge2=int((abs(zs) >= 2).sum()), ph_ge2_acc=round(100 * okf[abs(zs) >= 2].mean(), 1), pat_ge2=int((abs(Ss) >= 2).sum()), pat_ge2_acc=round(100 * okp[abs(Ss) >= 2].mean(), 1))
    return res, g
out['ft'], g = acc('study/v17_ft/emb_ft.npy'); out['base'], _ = acc('study/v17_ft/emb_base.npy')
# Table 1 on tune+test scan patients (fine-tuned)
E, ME, by, con, ZS, M, sa, ss, ns = (g[k] for k in ('E', 'ME', 'by', 'con', 'ZS', 'M', 'sa', 'ss', 'ns'))
T = []
for p in cert & SCAN:
    if split.get(p) not in ('tune', 'test'): continue
    F = by.get((p, 'Center'), {})
    for r in L[p]:
        v = r['released_label']; y = 1 if r['label'] == 'correct as is' else -1; rows = []
        for f, i in by.get((p, v), {}).items():
            gg = con(f)
            if f in F and gg in F:
                an = float((E[i] - ME[(v, f)]) @ (E[F[f]] - E[F[gg]])); sh = 0.0
                zi, za, zb = ZS.get((M.get(p), v, f)), ZS.get((M.get(p), 'Center', f)), ZS.get((M.get(p), 'Center', gg))
                if zi is not None and za is not None and zb is not None: sh = float(zi @ (za - zb))
                rows.append((f, an / sa / ns, sh / ss / ns))
        qc = collections.Counter(f // 10 for f, _, _ in rows)
        if not rows: continue
        near = {max((1, 2), key=lambda q: qc[q]), max((3, 4), key=lambda q: qc[q])}
        for f, a, s_ in rows: T.append((('Photographed side, ' + {1: 'central incisor', 2: 'lateral incisor', 3: 'canine', 4: 'first premolar', 5: 'second premolar'}[f % 10]) if f // 10 in near else 'Opposite side', a, s_, y))
G = collections.defaultdict(list)
for t in T: G[t[0]].append(t); G['All teeth'].append(t)
tot = sum((a + s_) * y for _, a, s_, y in T); tab = {}
for k, Lt in G.items():
    a = np.array([t[1] for t in Lt]); s_ = np.array([t[2] for t in Lt]); y = np.array([t[3] for t in Lt])
    tab[k] = [len(Lt), round(100 * np.mean(np.sign(a) == y), 1), round(100 * np.mean(np.sign(s_) == y), 1), round(100 * np.mean(np.sign(a + s_) == y), 1), round(100 * np.sum((a + s_) * y) / tot, 1), round(100 * np.sum(a * y) / np.sum((a + s_) * y), 1)]
out['table'] = tab; out['tune_test_patients'] = len({p for p in cert & SCAN if split.get(p) in ('tune', 'test')})
out['in_798_277_scan'] = [p in SCAN for p in (798, 277)]
print(json.dumps(out, indent=1, default=float)); json.dump(out, open('study/v26_paper/scan_sample.json', 'w'), indent=1, default=float)
