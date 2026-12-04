# Rerun of the lateral side audit with patient 265 excluded (duplicate of patient 110: identical Left lateral photo).
# Usage (from the work folder):  python3 study/v13/rerun_no265.py [--check | --no265] [--skip-mixture]
#   --check : no exclusion; recomputes every paper number and compares with the original files (writes nothing but
#             study/v13/rerun_no265_check.json)
#   --no265 : excludes patient 265 everywhere (centering means, negative-control pool, SD normalisation, mixture,
#             calibration, tooth table, counts); writes *_no265 outputs. Default.
# Same seeds and settings as side_audit.py, side_mixture.py, side_xai.py and xai_px/tooth_table.py.
# Calibration: no script for side_photo_calib.json / side_tooth_calib.json was found, so the isotonic calibration
# is reconstructed (20 equal-count bins of |score|, pooled-adjacent-violators on bin accuracy, knots at bin medians,
# linear interpolation). Its output is reported next to the stored calibration curve applied to the new scores.
import json, csv, sys, os, collections, numpy as np
D = 'study/v14_v2/D/'  # v2 replication: v2 embeddings renumbered to v1 patients
MODE = 'check' if '--check' in sys.argv else 'no265'
EXCL = tuple(int(x) for x in os.environ.get('V2_EXCL', '265').split(',') if x) + (472, 507, 520, 533, 973, 974)  # 6 patients absent from v2
SUF = '_check' if MODE == 'check' else '_no265'
SW = {1: 2, 2: 1, 3: 4, 4: 3}; con = lambda f: SW[f // 10] * 10 + f % 10

d = np.load(D + 'side_emb.npz'); keep = ~np.isin(d['patient'], list(EXCL))
P, V, Fd = d['patient'][keep], d['view'][keep], d['fdi'][keep]; E = d['e'][keep].astype(np.float32); Z = d['z'][keep]
idx = collections.defaultdict(dict)
for i in range(len(P)): idx[(int(P[i]), str(V[i]))][int(Fd[i])] = i
pids = sorted(set(int(p) for p in P))
FIN = {(int(r['patient']), r['file']): r for r in csv.DictReader(open(D + 'lateral_side_audit.csv'))}
ORIG = {(o['patient'], o['view']): o for o in json.load(open(D + 'side_audit.json'))}

# ---------------------------------------------------------------- side_audit.py (with optional centering variants)
def means(views):
    ME, MZ, SE, SZ, N = {}, {}, {}, {}, {}
    for v in views:
        for f in set(int(x) for x in Fd[V == v]):
            s = (V == v) & (Fd == f); ME[(v, f)] = E[s].mean(0); MZ[(v, f)] = Z[s].mean(0)
            SE[(v, f)] = E[s].sum(0); SZ[(v, f)] = Z[s].sum(0); N[(v, f)] = int(s.sum())
    return ME, MZ, SE, SZ, N
ME, MZ, SE, SZ, N = means(('Left', 'Right', 'Upper', 'Down'))
def photo(p, v, ref=None, center='mean', arch=None):
    F = idx.get((ref if ref is not None else p, 'Center'), {}); L = idx.get((p, v), {}); rows = []
    for f, i in L.items():
        g = con(f)
        if f % 10 > 5 or f not in F or g not in F: continue
        if arch == 'upper' and f // 10 not in (1, 2): continue
        if arch == 'lower' and f // 10 not in (3, 4): continue
        a, b = F[f], F[g]
        if center == 'mean': me, mz = ME[(v, f)], MZ[(v, f)]
        elif center == 'loo': n = N[(v, f)]; me, mz = (SE[(v, f)] - E[i]) / (n - 1), (SZ[(v, f)] - Z[i]) / (n - 1)
        else: me, mz = 0, 0
        rows.append((f, float((E[i] - me) @ (E[a] - E[b])), float((Z[i] - mz) @ (Z[a] - Z[b]))))
    return rows
res = {}
for v in ('Left', 'Right', 'Upper', 'Down'):
    for p in pids: res[(p, v)] = photo(p, v)
def sums(rows): return (sum(r[1] for r in rows), sum(r[2] for r in rows))
lat = [sums(res[(p, v)]) for p in pids for v in ('Left', 'Right') if res[(p, v)]]
sdd = np.std([x[0] for x in lat]); sdc = np.std([x[1] for x in lat])
def zf(rows): a, b = sums(rows); return a / sdd + b / sdc, a / sdd, b / sdc
R = {}
for v in ('Upper', 'Down'):
    zz = np.array([zf(res[(p, v)])[0] for p in pids if res[(p, v)]])
    R[f'occlusal_{v}_pct_own_label'] = round(float(np.mean(zz > 0) * 100), 2); R[f'occlusal_{v}_n'] = int(len(zz))
rng = np.random.default_rng(0); perm = rng.permutation(pids)
nz = np.array([zf(photo(p, v, ref=int(q)))[0] for p, q in zip(pids, perm) for v in ('Left', 'Right') if p != q])
R['negative_control_pct_own_label'] = round(float(np.mean(nz > 0) * 100), 2); R['negative_control_sd'] = round(float(nz.std()), 4)
out = []
for p in pids:
    for v in ('Left', 'Right'):
        r = res[(p, v)]
        if not r: out.append(dict(patient=p, view=v, n=0)); continue
        c, dd, cc = zf(r); out.append(dict(patient=p, view=v, n=len(r), z=round(c, 3), dino=round(dd, 3), col=round(cc, 3)))
ns = nz.std()
for o in out:
    if o['n']:
        o['z_null'] = round(o['z'] / ns, 2)
        for k in ('missing', 'orient', 'labels'):   # per-photo fields from the original file (do not depend on other patients)
            if k in ORIG[(o['patient'], o['view'])]: o[k] = ORIG[(o['patient'], o['view'])][k]
u = [o for o in out if o['n']]
R['lateral_photos'] = len(u)

# ---------------------------------------------------------------- robustness battery (share of laterals matching opposite side)
def share(center='mean', arch=None, feat='z', sub=None):
    rr = {(p, v): (res[(p, v)] if center == 'mean' and arch is None else photo(p, v, center=center, arch=arch)) for p in pids for v in ('Left', 'Right')}
    lt = [sums(x) for x in rr.values() if x]; s1 = np.std([x[0] for x in lt]); s2 = np.std([x[1] for x in lt])
    ks = [k for k in rr if rr[k] and (sub is None or sub(k[0]))]
    f = {'dino': lambda a, b: a / s1, 'col': lambda a, b: b / s2, 'z': lambda a, b: a / s1 + b / s2}[feat]
    return round(float(np.mean([f(*sums(rr[k])) < 0 for k in ks]) * 100), 2)
RB = {'main': share(), 'loo_centering': share(center='loo'), 'no_centering': share(center='none'),
      'dino_only': share(feat='dino'), 'colour_only': share(feat='col'), 'upper_arch': share(arch='upper'), 'lower_arch': share(arch='lower'),
      'patients_1_500': share(sub=lambda p: p <= 500), 'patients_501_1000': share(sub=lambda p: p > 500)}
GRID = {f'{c}|{a}|{f}': share(center=c, arch=None if a == 'all' else a, feat=f) for c in ('mean', 'none') for a in ('all', 'upper', 'lower') for f in ('dino', 'col', 'z')}
R['robustness'] = RB; R['robustness_range'] = [min(RB.values()), max(RB.values())]; R['robustness_grid'] = GRID

# ---------------------------------------------------------------- orientation and missing-tooth checks (per photo)
R['orient_left_file_ant_right'] = sum(1 for o in u if o['view'] == 'Left' and o.get('orient') == 'ant_right')
R['orient_right_file_ant_left'] = sum(1 for o in u if o['view'] == 'Right' and o.get('orient') == 'ant_left')
R['orient_n_left'] = sum(1 for o in u if o['view'] == 'Left'); R['orient_n_right'] = sum(1 for o in u if o['view'] == 'Right')
R['missing_photos_fit_reversed'] = sum(1 for o in u if o.get('missing', 0) < 0); R['missing_photos_fit_released'] = sum(1 for o in u if o.get('missing', 0) > 0)
R['missing_patient265_evidence'] = [ORIG[(265, v)]['missing'] for v in ('Left', 'Right')]

# ---------------------------------------------------------------- photo-level accuracy against final labels
rel = lambda o: FIN[(o['patient'], o['view'])]['call'] == 'released correct'
zn = np.array([o['z_null'] for o in u]); zz = np.array([o['z'] for o in u]); RL = np.array([rel(o) for o in u])
corr = np.where(RL, zz > 0, zz < 0)
R['photo_called_reversed'] = int((zz < 0).sum()); R['photo_pct_opposite'] = round(float(np.mean(zz < 0) * 100), 2)
R['photo_correct'] = int(corr.sum()); R['photo_pct_correct'] = round(float(corr.mean() * 100), 2)
zu = np.abs(zz) / ns   # unrounded |z| in negative-control SD units, as in the bins printed by side_audit.py
R['photo_wrong'] = int((~corr).sum()); R['photo_wrong_within_2sd'] = int(((~corr) & (zu < 2)).sum())
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 99)):
    b = (zu >= lo) & (zu < hi); R[f'band_{lo}_{hi}'] = [int(corr[b].sum()), int(b.sum()), round(float(corr[b].mean() * 100), 1)]

# ---------------------------------------------------------------- mixture (side_mixture.py)
if '--skip-mixture' not in sys.argv:
    zm = zn
    def ll(p, m, s): return np.log(p * np.exp(-(zm - m) ** 2 / 2 / s ** 2) + (1 - p) * np.exp(-(zm + m) ** 2 / 2 / s ** 2) + 1e-300).sum() - len(zm) * np.log(s)
    best = max((ll(p, m, s), m, s, p) for m in np.arange(0.5, 2.5, 0.02) for s in np.arange(0.6, 2.0, 0.02) for p in np.arange(0, 0.31, 0.005))
    L0, m, s, p = best
    prof = lambda q: max(ll(q, mm, ss) for mm in np.arange(m - 0.2, m + 0.21, 0.02) for ss in np.arange(s - 0.2, s + 0.21, 0.02))
    ci = [q for q in np.arange(0, 0.15, 0.0025) if prof(q) > L0 - 1.92]
    R['mixture'] = dict(pi=round(float(p), 4), mean=round(float(m), 2), sd=round(float(s), 2), ci=[round(float(min(ci)), 4), round(float(max(ci)), 4)])

# ---------------------------------------------------------------- calibration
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
PCs = json.load(open(D + 'side_photo_calib.json')); TCs = json.load(open(D + 'side_tooth_calib.json'))
pa, pp = calib(np.abs(zn), corr); PC = dict(abs_z=pa, p_correct=pp)
def psum(prob):
    return dict(min=round(float(prob.min()) * 100, 1), max=round(float(prob.max()) * 100, 1), n_ge80=int((prob >= 0.8).sum()), pct_ge80=round(float((prob >= 0.8).mean() * 100), 1),
                n_ge95=int((prob >= 0.95).sum()), pct_ge95=round(float((prob >= 0.95).mean() * 100), 1), mean=round(float(prob.mean()) * 100, 1))
R['photo_calib_stored_curve'] = psum(np.interp(np.abs(zn), PCs['abs_z'], PCs['p_correct']))
R['photo_calib_reconstructed'] = psum(np.interp(np.abs(zn), pa, pp))

# ---------------------------------------------------------------- patient level
Lz = {o['patient']: o['z_null'] for o in u if o['view'] == 'Left'}; Rz = {o['patient']: o['z_null'] for o in u if o['view'] == 'Right'}
pp_ = [p for p in pids if p in Lz and p in Rz and p not in (511, 471)]
zl = np.array([Lz[p] for p in pp_]); zr = np.array([Rz[p] for p in pp_]); S = zl + zr
R['patient_n'] = len(pp_); R['patient_correct'] = int((S < 0).sum()); R['patient_pct'] = round(float(np.mean(S < 0) * 100), 2)
a = np.abs(S) / np.sqrt(2)
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 99)):
    b = (a >= lo) & (a < hi); R[f'patient_band_{lo}_{hi}'] = [int((S[b] < 0).sum()), int(b.sum()), round(float(np.mean(S[b] < 0) * 100), 1)]
R['lr_corr'] = round(float(np.corrcoef(zl, zr)[0, 1]), 3)
zs = np.r_[zl, zr]; R['effect_single'] = round(float(-zs.mean() / zs.std()), 3); R['effect_pair'] = round(float(-S.mean() / S.std()), 3)
R['flagged'] = [p for p in pids if p in Lz and p in Rz and abs(Lz[p]) >= 2 and abs(Rz[p]) >= 2 and Lz[p] * Rz[p] < 0]
pa2, pp2 = calib(a, S < 0)

# ---------------------------------------------------------------- side_xai.py (per-tooth contributions)
ME2, MZ2, *_ = means(('Left', 'Right'))
def xrows(p, v):
    F = idx.get((p, 'Center'), {}); o = []
    for f, i in idx.get((p, v), {}).items():
        g = con(f)
        if f % 10 > 5 or f not in F or g not in F: continue
        a_, b_ = F[f], F[g]
        o.append((f, float((E[i] - ME2[(v, f)]) @ (E[a_] - E[b_])), (Z[i] - MZ2[(v, f)]) * (Z[a_] - Z[b_])))
    return o
XR = {(p, v): xrows(p, v) for p in pids for v in ('Left', 'Right')}
lat2 = [(sum(r[1] for r in XR[k]), sum(float(r[2].sum()) for r in XR[k])) for k in XR]
sdd2 = np.std([x[0] for x in lat2]); sdc2 = np.std([x[1] for x in lat2])
nsx = np.median([o['z'] / o['z_null'] for o in u if o.get('z_null')])
X = {}
for o in u:
    X[f"{o['patient']}_{o['view']}"] = dict(z=o['z_null'], teeth={str(f): round((an / sdd2 + float(cd.sum()) / sdc2) / nsx, 3) for f, an, cd in XR[(o['patient'], o['view'])]})

# ---------------------------------------------------------------- tooth table (xai_px/tooth_table.py)
rows = []
for p in pids:
    for v in ('Left', 'Right'):
        F = idx.get((p, 'Center'), {}); rev = FIN[(p, v)]['call'] != 'released correct'; Rr = []
        for f, an, cd in XR[(p, v)]:
            an = an / sdd2 / nsx; cd = cd / sdc2 / nsx; s_ = -1 if rev else 1; cf = con(f) if rev else f
            Rr.append((cf, s_ * an, s_ * cd))
        if not Rr: continue
        q = collections.Counter(('R' if t[0] // 10 in (1, 4) else 'L') for t in Rr if t[0] % 10 >= 3)
        side = q.most_common(1)[0][0] if q else None
        for cf, an, cd in Rr:
            own = ('R' if cf // 10 in (1, 4) else 'L') == side
            rows.append(dict(p=p, v=v, f=cf, type=cf % 10, arch='upper' if cf // 10 in (1, 2) else 'lower', own=own, an=float(an),
                             L=float(cd[0] + cd[3]), a=float(cd[1] + cd[4]), b=float(cd[2] + cd[5])))
TOT = sum(r['an'] + r['L'] + r['a'] + r['b'] for r in rows)
def summ(sel):
    an = np.array([r['an'] for r in sel]); sh = np.array([r['L'] + r['a'] + r['b'] for r in sel]); t = an + sh
    return [len(sel), round(float((an > 0).mean() * 100), 1), round(float((sh > 0).mean() * 100), 1), round(float((t > 0).mean() * 100), 1), round(float(t.sum() / TOT * 100), 1)]
TN = {1: 'central incisor', 2: 'lateral incisor', 3: 'canine', 4: 'first premolar', 5: 'second premolar'}
T = {TN[t]: summ([r for r in rows if r['own'] and r['type'] == t]) for t in range(1, 6)}
T['opposite side'] = summ([r for r in rows if not r['own']]); T['all'] = summ(rows)
R['tooth_table'] = T; R['tooth_n'] = len(rows)
an_ = sum(r['an'] for r in rows); sh_ = sum(r['L'] + r['a'] + r['b'] for r in rows)
R['share_anatomy'] = round(an_ / (an_ + sh_) * 100, 2); R['share_shade'] = round(sh_ / (an_ + sh_) * 100, 2)
R['shade_share_L_a_b'] = [round(sum(r[k] for r in rows) / sh_ * 100, 1) for k in ('L', 'a', 'b')]
R['median_teeth_per_photo'] = float(np.median([o['n'] for o in u]))
R['own_side_combined_pct'] = summ([r for r in rows if r['own']])[3]
for arch in ('upper', 'lower'):
    sel = [r for r in rows if r['arch'] == arch]; a1 = sum(r['an'] for r in sel); s1 = sum(r['L'] + r['a'] + r['b'] for r in sel)
    R[f'{arch}_anatomy_share'] = round(a1 / (a1 + s1) * 100, 1); R[f'{arch}_correct_an_sh'] = summ(sel)[1:3]
tv = np.array([r['an'] + r['L'] + r['a'] + r['b'] for r in rows])
ta, tp = calib(np.abs(tv), tv > 0); TC = dict(abs_score=ta, p_correct=tp)

# ---------------------------------------------------------------- figure examples
ppc = lambda zv, C_: float(np.interp(abs(zv), C_['abs_z'], C_['p_correct']))
R['examples'] = {}
for k in ('221_Left', '221_Right', '115_Left', '115_Right'):
    R['examples'][k] = dict(z=X[k]['z'], p_stored=round(ppc(X[k]['z'], PCs) * 100, 1), p_recon=round(ppc(X[k]['z'], PC) * 100, 1))
s115 = Lz[115] + Rz[115]; R['examples']['115_patient'] = dict(sum=round(s115, 2), abs_over_sqrt2=round(abs(s115) / np.sqrt(2), 3),
    band_accuracy=R['patient_band_1_2'][2] if 1 <= abs(s115) / np.sqrt(2) < 2 else None, p_patient_isotonic=round(float(np.interp(abs(s115) / np.sqrt(2), pa2, pp2)) * 100, 1))
s221 = Lz[221] + Rz[221]; R['examples']['221_patient'] = dict(sum=round(s221, 2), p_patient_isotonic=round(float(np.interp(abs(s221) / np.sqrt(2), pa2, pp2)) * 100, 1))
tt = {str(con(int(f))): c for f, c in X['221_Left']['teeth'].items()}   # corrected numbers; reversed photo, so c<0 supports the true side
R['examples']['221_Left_teeth_corrected'] = sorted(((f, round(-c, 3), round(float(np.interp(abs(c), TCs['abs_score'], TCs['p_correct'])) * 100), round(float(np.interp(abs(c), ta, tp)) * 100)) for f, c in tt.items()), key=lambda t: -t[1])

# ---------------------------------------------------------------- outputs
R['mode'] = MODE; R['excluded'] = list(EXCL)
if MODE == 'no265':
    json.dump(out, open(D + 'side_audit_no265.json', 'w'))
    json.dump(X, open(D + 'side_xai_no265.json', 'w'))
    json.dump(PC, open(D + 'side_photo_calib_no265.json', 'w')); json.dump(TC, open(D + 'side_tooth_calib_no265.json', 'w'))
    json.dump(rows, open(D + 'xai_px/tooth_rows_no265.json', 'w'))
else:   # reproduction checks against the original files
    chk = {}
    chk['side_audit_json_identical'] = all(all(o.get(k) == ORIG[(o['patient'], o['view'])].get(k) for k in ('n', 'z', 'dino', 'col', 'z_null')) for o in out)
    XO = json.load(open(D + 'side_xai.json'))
    chk['side_xai_max_abs_diff'] = max(abs(XO[k]['teeth'][f] - X[k]['teeth'][f]) for k in XO for f in XO[k]['teeth'])
    TRO = json.load(open(D + 'xai_px/tooth_rows.json'))
    chk['tooth_rows_max_abs_diff'] = max(max(abs(a_[k] - b_[k]) for k in ('an', 'L', 'a', 'b')) for a_, b_ in zip(TRO, rows)) if len(TRO) == len(rows) else 'length differs'
    chk['tooth_rows_keys_identical'] = len(TRO) == len(rows) and all((a_['p'], a_['v'], a_['f'], a_['own']) == (b_['p'], b_['v'], b_['f'], b_['own']) for a_, b_ in zip(TRO, rows))
    R['reproduction_checks'] = chk
json.dump(R, open(D + f'rerun{SUF}_results.json' if MODE == 'check' else D + 'rerun_v2_' + os.environ.get('V2_TAG', 'no265') + '_results.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in R.items() if k not in ('robustness_grid',)}, default=float)[:6000])
