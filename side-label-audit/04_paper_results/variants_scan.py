# v21_fable/variants.py restricted to scan-labelled patients.
# Tests of the Fable reviewer's suggestions on top of the rerun audit (fine-tuned DINOv2 anatomy + shade, + 0.3 upper-jaw groups).
# Pre-specified before scoring: truth = certain labels from study/v15_scans/iop_compass_v2_side_labels.csv (pre-rerun);
# fine-tuning train patients excluded (in-sample); reported on tune and test (test scored once per variant);
# "uncertain" = old audit category uncertain. Dead zone 0.25 on the patient strength. Negative control recomputed per variant.
# V0 baseline (rerun). V1 drop teeth whose frontal right/left partners are most alike (bottom 30% of ||F_f - F_con f||).
# V2 near-side incisors and canines only (tooth types 1-3 in the photo's majority quadrants), type 4 at weight 0.5, 5-8 dropped,
#    and teeth whose frontal mask (either partner) is in the smallest 15% dropped. V3 = V1 + V2.
# V4 numbering gate: patients flagged for numbering problems sent to "cannot tell". V5 joint pair: patients whose two photos
#    disagree (opposite signs, both |z| > 1) sent to "cannot tell". V6 adds the tooth-plus-neighbours channel, weight chosen on tune.
# ALL = best of V0-V3 scoring + V4 + V5 (+ V6 if it helped on tune).
import json, csv, collections, numpy as np
W = 'study/v17_ft/'; IDX = [tuple(x) for x in json.load(open(W + 'crops_index.json'))['idx']]
M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}
split = {int(k): v for k, v in json.load(open('study/v15_scans/matcher_split.json')).items()}
d = np.load('study/v14_v2/D/side_emb.npz'); ZS = {(int(p), str(v), int(f)): z for p, v, f, z in zip(d['patient'], d['view'], d['fdi'], d['z'])}
AU = {int(k): v for k, v in json.load(open('study/v14_v2/v3/audit_v3_results.json'))['patients'].items()}
TR = {}
for r in csv.DictReader(open('study/v15_scans/iop_compass_v2_side_labels.csv')):
    if r['label'] in ('swapped', 'correct as is') and r['released_label'] == 'Left' and r['evidence'] == 'audit+scan': TR[int(r['patient_v2'])] = 1 if r['label'] == 'swapped' else -1
SW = {1: 2, 2: 1, 3: 4, 4: 3}; con = lambda f: SW[f // 10] * 10 + f % 10
by = collections.defaultdict(dict)
for i, (p, v, f) in enumerate(IDX): by[(p, v)][f] = i
pts = sorted({p for p, v, f in IDX}); rng = np.random.default_rng(0); perm = dict(zip(pts, rng.permutation(pts)))
E = np.load(W + 'emb_ft.npy').astype(np.float32); ME = collections.defaultdict(list)
for (p, v), D in by.items():
    if v != 'Center':
        for f, i in D.items(): ME[(v, f)].append(i)
ME = {k: E[v].mean(0) for k, v in ME.items()}
AREA = {}
for p in pts:
    try:
        for t in json.load(open(f'iop_v2/shadow/IOP-Compass/Patient_{p}/IOP_Center_{p}.json'))['teeth']: AREA[(p, int(t['FDI_NUM']))] = float(t['pixel_area'])
    except Exception: pass
def terms(p, v, ref):
    F = by.get((ref, 'Center'), {}); out = []; D = by.get((p, v), {})
    qc = collections.Counter(f // 10 for f in D); upq = max((1, 2), key=lambda q: qc[q]); loq = max((3, 4), key=lambda q: qc[q])
    for f, i in D.items():
        g = con(f)
        if f in F and g in F:
            dF = E[F[f]] - E[F[g]]; an = float((E[i] - ME[(v, f)]) @ dF); sh = 0.0
            zi, za, zb = ZS.get((M.get(p), v, f)), ZS.get((M.get(ref), 'Center', f)), ZS.get((M.get(ref), 'Center', g))
            if zi is not None and za is not None and zb is not None: sh = float(zi @ (za - zb))
            out.append(dict(f=f, an=an, sh=sh, dn=float(np.linalg.norm(dF)), near=(f // 10) in (upq, loq), typ=f % 10,
                            area=min(AREA.get((ref, f), np.nan), AREA.get((ref, g), np.nan))))
    return out
RT = {(p, v): terms(p, v, p) for p in pts for v in ('Left', 'Right')}; NT = {(p, v): terms(p, v, int(perm[p])) for p in pts for v in ('Left', 'Right') if perm[p] != p}
alld = np.array([t['dn'] for r in RT.values() for t in r]); DN30 = np.quantile(alld, 0.3)
alla = np.array([t['area'] for r in RT.values() for t in r if t['area'] == t['area']]); A15 = np.quantile(alla, 0.15)
def wt(t, mode):
    w = 1.0
    if mode in ('V1', 'V3') and t['dn'] < DN30: return 0
    if mode in ('V2', 'V3'):
        if not t['near'] or t['typ'] >= 5: return 0
        if t['typ'] == 4: w = 0.5
        if not (t['area'] == t['area']) or t['area'] < A15: return 0
    return w
def photo_z(mode):
    def raw(r): return [(wt(t, mode) * t['an'], wt(t, mode) * t['sh']) for t in r]
    R = {k: raw(r) for k, r in RT.items()}; N = [raw(r) for r in NT.values()]
    sa = np.std([sum(x[0] for x in r) for r in R.values() if r]) or 1; ss = np.std([sum(x[1] for x in r) for r in R.values() if r]) or 1
    tot = lambda r: sum(x[0] / sa + x[1] / ss for x in r)
    ns = np.array([tot(r) for r in N if r]).std(); return {k: tot(r) / ns for k, r in R.items() if r and any(x != (0, 0) for x in r)}
def grp(path):
    G = {int(k): v for k, v in json.load(open(path)).items()}; X = {p: v[0] - v[1] for p, v in G.items() if v[0] is not None and v[1] is not None}
    s = np.std(list(X.values())); return {p: x / s for p, x in X.items()}
GU = grp('study/v19_groups/group_upper/group_scores.json'); GT = grp('study/v19_groups/tooth_context/group_scores.json')
FLAG = {p for p, a in AU.items() if any(('numbering' in x or 'shifted' in x or 'renumber' in x) for x in a['flags'])}
def strength(Z, wt_t=0.0):
    S, Zp = {}, {}
    for p in AU:
        zl, zr = Z.get((p, 'Left')), Z.get((p, 'Right'))
        if zl is None and zr is None: continue
        n = (zl is not None) + (zr is not None); S[p] = -((zl or 0) + (zr or 0)) / np.sqrt(n) + 0.3 * GU.get(p, 0) + wt_t * GT.get(p, 0); Zp[p] = (zl, zr)
    return S, Zp
def evaluate(S, Zp, gate_num=False, joint=False, dz=0.25):
    res = {}
    for s in ('tune', 'test'):
        P = [p for p in S if p in TR and split.get(p) == s]; y = np.array([TR[p] for p in P]); v = np.array([S[p] for p in P])
        unc = np.array([AU[p]['category'] == 'uncertain' for p in P])
        cant = np.abs(v) < dz
        if gate_num: cant |= np.array([p in FLAG for p in P])
        if joint: cant |= np.array([(Zp[p][0] is not None and Zp[p][1] is not None and Zp[p][0] * Zp[p][1] < 0 and min(abs(Zp[p][0]), abs(Zp[p][1])) > 1) for p in P])
        ok = np.sign(v) == y; dec = ~cant
        res[s] = dict(n=len(P), acc_all=round(100 * ok.mean(), 2), acc_uncertain=round(100 * ok[unc].mean(), 1), n_uncertain=int(unc.sum()),
                      decided_pct=round(100 * dec.mean(), 1), acc_decided=round(100 * ok[dec].mean(), 2),
                      unc_decided_pct=round(100 * dec[unc].mean(), 1), acc_unc_decided=round(100 * ok[unc & dec].mean(), 1) if (unc & dec).any() else None)
    return res
OUT = {}; ZM = {}
for mode in ('V0', 'V1', 'V2', 'V3'):
    ZM[mode] = photo_z(mode); S, Zp = strength(ZM[mode]); OUT[mode] = evaluate(S, Zp)
S, Zp = strength(ZM['V0']); OUT['V4 numbering gate'] = evaluate(S, Zp, gate_num=True); OUT['V5 joint pair'] = evaluate(S, Zp, joint=True)
# V6: tooth_context weight chosen on tune (accuracy on uncertain, tie -> smaller)
best = max(np.arange(0, 1.01, 0.1), key=lambda w: (round(evaluate(*strength(ZM['V0'], w))['tune']['acc_uncertain'], 1), -w)); OUT['V6 + tooth_context'] = dict(weight=round(float(best), 1), **evaluate(*strength(ZM['V0'], best)))
bm = max(('V0', 'V1', 'V2', 'V3'), key=lambda m: (OUT[m]['tune']['acc_uncertain'], OUT[m]['tune']['acc_all']))
wt6 = best if OUT['V6 + tooth_context']['tune']['acc_uncertain'] > OUT['V0']['tune']['acc_uncertain'] else 0.0
OUT['ALL'] = dict(scoring=bm, tooth_context_weight=round(float(wt6), 1), **evaluate(*strength(ZM[bm], wt6), gate_num=True, joint=True))
OUT['_info'] = dict(dn30=float(DN30), area15=float(A15), n_flag_numbering=len(FLAG), train_excluded=True)
json.dump(OUT, open('study/v26_paper/variants_scan.json', 'w'), indent=1)
