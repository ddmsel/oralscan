# Audit v3 on IOP-Compass v2 (v1 numbering; 747 = v1 265 and the 6 patients removed in v2 excluded).
# Truth: corrected labels with the 7 hand-confirmed exceptions set to "released correct" (v2 118 481 899 69 259 210 711).
# Steps, added cumulatively and evaluated with the audit's negative-control pairing:
#  S0 baseline (rerun_v2 scoring); S1 frontal renumbered by position from the midline, failing quadrants excluded;
#  S2 + frontal shade detrended for a left-right lighting gradient; S3 + sliver down-weighting; S4 + per-tooth cap.
#  Sliver exponent and cap chosen by 5-fold cross-validation by patient. Flags: lateral disagreement, anatomy-shade
#  disagreement, orientation oddities. Cross-fitted calibration and three-way categories for every step.
import sys, json, struct, collections, numpy as np, cv2
sys.argv = ['rerun_v2.py', '--no265', '--skip-mixture']
exec(open('study/v14_v2/rerun_v2.py').read().split('def photo(')[0])
CONFIRMED = (807, 830, 937, 965, 468, 912, 766)
for p in CONFIRMED:
    for v in ('Left', 'Right'): FIN[(p, v)] = dict(FIN[(p, v)], call='released correct')
M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}; V2 = {v: k for k, v in M.items()}
pids = [p for p in pids if p in V2]
ORIG = {(o['patient'], o['view']): o for o in json.load(open('study/v14_v2/D/side_audit.json'))}
# ---------------- per-tooth geometry and raw Lab (same crop as side_emb.py) from the v2 working copy
G = {}
def geo(p, v):
    p2 = V2[p]; js = json.load(open(f'iop_v2/shadow/IOP-Compass/Patient_{p2}/IOP_{v}_{p2}.json'))['teeth']
    img = cv2.imread(f'iop_v2/out/full/IOP-Compass__Patient_{p2}__IOP_{v}_{p2}.jpg')
    W, H = struct.unpack('>II', open(f'iop_v2/shadow/IOP-Compass/Patient_{p2}/IOP_{v}_{p2}.png', 'rb').read(24)[16:24]); s = img.shape[1] / W
    out = {}
    for t in js:
        f = int(t['FDI_NUM'])
        if f % 10 > 5: continue
        m = np.zeros(img.shape[:2], np.uint8)
        for c in t['contours']: cv2.fillPoly(m, [np.round(np.array(c, float).reshape(-1, 2) * s).astype(np.int32)], 1)
        a = int(m.sum())
        if a < 150: continue
        ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        lab = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).reshape(-1, 3)[m[y0:y1, x0:x1].reshape(-1) > 0].astype(float)
        out[f] = dict(x=xs.mean() / img.shape[1], area=a / (img.shape[0] * img.shape[1]), lab=np.r_[lab.mean(0), lab.std(0)])
    return out
for i, p in enumerate(pids):
    for v in ('Center', 'Left', 'Right'): G[(p, v)] = geo(p, v)
    if i % 200 == 0: print('geo', i, flush=True)
def stdz(T, detrend=False):
    ks = list(T)
    if len(ks) <= 2: return {k: np.zeros(6) for k in ks}
    L = np.stack([T[k]['lab'] for k in ks]).copy()
    if detrend and len(ks) >= 4:
        x = np.array([T[k]['x'] for k in ks]); X = np.c_[np.ones(len(x)), x - x.mean()]
        beta = np.linalg.lstsq(X, L[:, :3], rcond=None)[0]; L[:, :3] -= np.outer(x - x.mean(), beta[1])   # remove a linear left-right trend in mean L, a, b
    L = (L - L.mean(0)) / (L.std(0) + 1e-6); return dict(zip(ks, L))
# ---------------- frontal renumbering by position from the midline
QS = ((1, 2), (4, 3))   # (patient right, patient left) quadrant pairs: upper, lower
def renumber(p):
    T = G[(p, 'Center')]; out = {}; status = {}
    for qr, ql in QS:
        teeth = [(f, T[f]['x']) for f in T if f // 10 in (qr, ql)]
        if not teeth: continue
        xr = [x for f, x in teeth if f // 10 == qr]; xl = [x for f, x in teeth if f // 10 == ql]
        if not xr or not xl: status[qr] = status[ql] = 'one side empty'; continue
        mid = (max(xr) + min(xl)) / 2 if max(xr) < min(xl) else None
        if mid is None: status[qr] = status[ql] = 'quadrants overlap the midline'; continue
        for q, side in ((qr, -1), (ql, 1)):
            ts = sorted([(abs(x - mid), f) for f, x in teeth if f // 10 == q]); nums = [f % 10 for _, f in ts]
            if len(set(nums)) < len(nums): status[q] = 'duplicate number'; continue
            if any(b <= a for a, b in zip(nums, nums[1:])): status[q] = 'numbers out of order'; continue
            if nums[0] != 1:
                if nums == list(range(nums[0], nums[0] + len(nums))): status[q] = f'shifted by {nums[0] - 1}, renumbered'; nums = list(range(1, len(nums) + 1))
                else: status[q] = 'innermost tooth not a central'; continue
            else: status[q] = 'ok'
            for (_, f), n in zip(ts, nums): out[q * 10 + n] = f   # new number -> annotated number
    return out, status
RN = {}; RS = collections.Counter()
for p in pids:
    RN[p], st = renumber(p)
    for q, s in st.items(): RS[s.split(',')[0] if 'shifted' in s else s] += 1
print('frontal quadrant check', dict(RS), flush=True)
# ---------------- scoring
def build(renum, detrend):
    Zs = {}
    for (p, v), T in G.items(): Zs[(p, v)] = stdz(T, detrend=(detrend and v == 'Center'))
    FR = {}
    for p in pids:
        T = idx.get((p, 'Center'), {})
        if renum: FR[p] = {n: (T[f], f) for n, f in RN[p].items() if f in T and f in Zs[(p, 'Center')]}
        else: FR[p] = {f: (i, f) for f, i in T.items() if f in Zs[(p, 'Center')]}
    MEz = collections.defaultdict(list)
    for p in pids:
        for v in ('Left', 'Right'):
            for f, i in idx.get((p, v), {}).items():
                if f in Zs[(p, v)]: MEz[(v, f)].append(Zs[(p, v)][f])
    MZ2 = {k: np.mean(a, 0) for k, a in MEz.items()}
    return Zs, FR, MZ2
def rows(p, v, ref, Zs, FR, MZ2):
    F = FR.get(ref if ref is not None else p, {}); L = idx.get((p, v), {}); out = []
    for f, i in L.items():
        g = con(f)
        if f % 10 > 5 or f not in F or g not in F or f not in Zs[(p, v)]: continue
        (ia, fa), (ib, fb) = F[f], F[g]; rp = ref if ref is not None else p
        an = float((E[i] - ME[(v, f)]) @ (E[ia] - E[ib])); sh = float((Zs[(p, v)][f] - MZ2[(v, f)]) @ (Zs[(rp, 'Center')][fa] - Zs[(rp, 'Center')][fb]))
        aw = min(G[(p, v)][f]['area'] / AMED[(v, f)], 1.0); af = min(G[(rp, 'Center')][fa]['area'] / AMED[('Center', fa % 10)], G[(rp, 'Center')][fb]['area'] / AMED[('Center', fb % 10)], 1.0)
        out.append((f, an, sh, aw, af))
    return out
AM = collections.defaultdict(list)
for (p, v), T in G.items():
    for f, t in T.items(): AM[(v, f) if v != 'Center' else ('Center', f % 10)].append(t['area'])
AMED = {k: float(np.median(a)) for k, a in AM.items()}
rng = np.random.default_rng(0); perm = rng.permutation(pids)
def truth(p, v): return 1 if FIN[(p, v)]['call'] == 'released correct' else -1
def evaluate(name, renum, detrend, gam=0.0, cap=None):
    Zs, FR, MZ2 = build(renum, detrend)
    R = {(p, v): rows(p, v, None, Zs, FR, MZ2) for p in pids for v in ('Left', 'Right')}
    NR = [rows(p, v, int(q), Zs, FR, MZ2) for p, q in zip(pids, perm) for v in ('Left', 'Right') if p != q]
    sa = np.std([sum(r[1] for r in rr) for rr in R.values() if rr]); ss = np.std([sum(r[2] for r in rr) for rr in R.values() if rr])
    def tot(rr, part=None):
        s = 0.0
        for f, an, sh, aw, af in rr:
            c = (an / sa if part != 'shade' else 0) + (sh / ss if part != 'anat' else 0); w = (aw * af) ** gam
            c *= w
            if cap is not None: c = float(np.clip(c, -cap, cap))
            s += c
        return s
    nz = np.array([tot(rr) for rr in NR if rr]); ns = nz.std()
    z = {k: tot(rr) / ns for k, rr in R.items() if rr}; za = {k: tot(rr, 'anat') / ns for k, rr in R.items() if rr}; zs = {k: tot(rr, 'shade') / ns for k, rr in R.items() if rr}
    keys = [k for k in z]; tr = np.array([truth(*k) for k in keys]); zz = np.array([z[k] for k in keys])
    pts = [p for p in pids if (p, 'Left') in z and (p, 'Right') in z and p not in (511, 471)]
    S = np.array([(z[(p, 'Left')] * truth(p, 'Left') + z[(p, 'Right')] * truth(p, 'Right')) for p in pts])   # >0: patient call right
    st = S / np.sqrt(2)
    return dict(name=name, photo_pct=round(float(np.mean(np.sign(zz) == tr) * 100), 2), patient_pct=round(float(np.mean(S > 0) * 100), 2), negctl_pct_own=round(float((nz > 0).mean() * 100), 1),
                weak_pct=round(float(np.mean(np.abs(st) < 1) * 100), 1), median_abs_strength=round(float(np.median(np.abs(st))), 2), n_patients=len(pts)), dict(z=z, za=za, zs=zs, pts=pts)
# ---------------- cross-validated choice of sliver exponent and cap (by patient folds, maximising photo accuracy)
fold = dict(zip(pids, np.random.default_rng(1).permutation(np.arange(len(pids)) % 5)))
RES = []; KEEP = {}
for name, rn, dt in (('S0 baseline', False, False), ('S1 frontal renumbered', True, False), ('S2 + shade detrended', True, True)):
    r, k = evaluate(name, rn, dt); RES.append(r); KEEP[name] = k; print(json.dumps(r), flush=True)
grid = [(g, c) for g in (0.0, 0.5, 1.0) for c in (None, 2.0, 1.0, 0.5)]
cache = {gc: evaluate('grid', True, True, gam=gc[0], cap=gc[1]) for gc in grid}
def acc_on(gc, fset):
    z = cache[gc][1]['z']; ks = [k for k in z if fold[k[0]] in fset]
    return np.mean([np.sign(z[k]) == truth(*k) for k in ks])
chosen = []
for f in range(5):
    tr = [x for x in range(5) if x != f]; best = max(grid, key=lambda gc: acc_on(gc, tr)); chosen.append(best)
print('cv choices', chosen, flush=True)
# cross-fitted: each fold scored with the setting chosen on the other folds
zc = {}
for f, gc in enumerate(chosen):
    for k, v in cache[gc][1]['z'].items():
        if fold[k[0]] == f: zc[k] = v
gS3 = evaluate('S3 + sliver weights (CV exponent)', True, True, gam=max(set(c[0] for c in chosen), key=[c[0] for c in chosen].count))
RES.append(gS3[0]); print(json.dumps(gS3[0]), flush=True)
keys = list(zc); tr = np.array([truth(*k) for k in keys]); zz = np.array([zc[k] for k in keys])
pts = [p for p in pids if (p, 'Left') in zc and (p, 'Right') in zc and p not in (511, 471)]
S = np.array([zc[(p, 'Left')] * truth(p, 'Left') + zc[(p, 'Right')] * truth(p, 'Right') for p in pts]); st = S / np.sqrt(2)
RES.append(dict(name='S4 + sliver weights and cap (cross-fitted CV choice)', photo_pct=round(float(np.mean(np.sign(zz) == tr) * 100), 2), patient_pct=round(float(np.mean(S > 0) * 100), 2),
                negctl_pct_own=cache[chosen[0]][0]['negctl_pct_own'], weak_pct=round(float(np.mean(np.abs(st) < 1) * 100), 1), median_abs_strength=round(float(np.median(np.abs(st))), 2), n_patients=len(pts)))
print(json.dumps(RES[-1]), flush=True)
# ---------------- calibration, categories and flags for the final scores
def pava(y, w):
    v, ww, n = [], [], []
    for yi, wi in zip(y, w):
        v.append(float(yi)); ww.append(float(wi)); n.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            a = (v[-2] * ww[-2] + v[-1] * ww[-1]) / (ww[-2] + ww[-1]); W = ww[-2] + ww[-1]; k = n[-2] + n[-1]
            v[-2:] = [a]; ww[-2:] = [W]; n[-2:] = [k]
    return np.repeat(v, n)
def calib(x, c, nb=20):
    o = np.argsort(x, kind='stable'); b = np.empty(len(x), int); b[o] = np.arange(len(x)) * nb // len(x)
    n = np.bincount(b, minlength=nb); k = np.bincount(b, c.astype(float), minlength=nb)
    return [round(float(np.median(x[b == i])), 3) for i in range(nb)], [float(v) for v in pava(k / n, n)]

def calib_cf(a_, y):
    K = 10; f_ = np.array([fold[p] * 2 + (hash(p) % 2) for p in pts]) % K; prob = np.empty(len(a_))
    for k in range(K):
        m = f_ != k; ka, kp = calib(a_[m], y[m]); prob[~m] = np.interp(a_[~m], ka, kp)
    return prob
def categories(zmap):
    rawS = np.array([zmap[(p, 'Left')] + zmap[(p, 'Right')] for p in pts])   # released-label direction: <0 toward reversal
    toward_rev = -rawS / np.sqrt(2); y = np.array([(rawS[j] < 0) == (truth(p, 'Left') < 0) for j, p in enumerate(pts)])
    prob = calib_cf(np.abs(toward_rev), y)
    cat = np.where((toward_rev > 0) & (prob >= 0.8), 'reversed', np.where(toward_rev <= -2, 'as released (review)', 'uncertain'))
    return dict(collections.Counter(cat.tolist())), prob, toward_rev, cat
CAT = {}
for name, zmap in (('S0 baseline', KEEP['S0 baseline']['z']), ('final (S4)', zc)):
    c, prob, trv, cat = categories(zmap); CAT[name] = c; print(name, 'categories', c, flush=True)
final = dict(zip(pts, zip(trv.tolist(), prob.tolist(), cat.tolist())))
za, zs_ = KEEP['S2 + shade detrended']['za'], KEEP['S2 + shade detrended']['zs']
flags = {}
for p in pts:
    fl = []
    if abs(zc[(p, 'Left')]) >= 1 and abs(zc[(p, 'Right')]) >= 1 and np.sign(zc[(p, 'Left')]) != np.sign(zc[(p, 'Right')]): fl.append('laterals disagree')
    A_ = za[(p, 'Left')] + za[(p, 'Right')]; Sh = zs_[(p, 'Left')] + zs_[(p, 'Right')]
    if abs(A_) >= 0.7 and abs(Sh) >= 0.7 and np.sign(A_) != np.sign(Sh): fl.append('anatomy and shade disagree')
    oL, oR = ORIG[(p, 'Left')].get('orient'), ORIG[(p, 'Right')].get('orient')
    if oL and oR and oL == oR: fl.append('both laterals face the same way')
    elif oL == 'ant_left' and oR == 'ant_right': fl.append('orientation opposite to the dataset norm')
    if any(s != 'ok' for s in renumber(p)[1].values()): fl.append('frontal numbering: ' + '; '.join(f'q{q} {s}' for q, s in renumber(p)[1].items() if s != 'ok'))
    if fl: flags[V2[p]] = fl
fc = collections.Counter(f.split(':')[0] for v in flags.values() for f in v)
out = dict(steps=RES, cv_choices=[list(map(str, c)) for c in chosen], frontal_quadrant_check=dict(RS), categories=CAT, flag_counts=dict(fc),
           orientation_flagged=sorted([p for p, v in flags.items() if any('orientation' in f or 'same way' in f for f in v)]),
           patients={str(V2[p]): dict(v1=p, toward_reversal=round(t, 2), conf=round(c, 3), category=k, flags=flags.get(V2[p], [])) for p, (t, c, k) in final.items()})
json.dump(out, open('study/v14_v2/v3/audit_v3_results.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'patients'}, indent=1))
