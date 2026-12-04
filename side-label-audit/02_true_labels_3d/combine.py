# Per-patient combination of three independent kinds of evidence that the released lateral labels are SWAPPED (> 0):
#  E1 scan fit: perspective-camera fit of each photo to each scan side (pnp_match5.json), summed over both photos.
#  E2 bite: 3D per-side molar and canine relation (measure_seg.json) vs the same relation measured in each lateral photo
#     (2D, IOP annotation contours; molar mesiobuccal cusp vs groove, first premolar centroids). Swapped means the
#     Right file's relation tracks the patient's LEFT side: E2 = -sum_k z(d3D_k) * z(dPhoto_k), d = right minus left.
#  E3 audit: patient strength toward reversal from the side audit (audit_v3), already in negative-control SD units.
# E1 and E2 are put in null-SD units with their controls (E1: another patient's scan; E2: 3D measures from a shuffled
# patient). Combined Z = (E1 + E2 + E3) / sqrt(k). Call: swapped if Z >= 2.5, as released if Z <= -2.5, else unknown.
import json, os, sys, collections, numpy as np
sys.path.insert(0, 'study/v15_scans')
C2I = json.load(open('study/v15_scans/case_to_iop_v2.json')); M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}
AU = {int(k): v for k, v in json.load(open('study/v14_v2/v3/audit_v3_results.json'))['patients'].items()}   # keyed by v2
PN = json.load(open('study/v15_scans/pnp_match5.json')); MS = json.load(open('study/v15_scans/measure_seg.json'))
CONF2 = {118, 481, 899, 69, 259, 210, 711}
# photo 2D bite measures (from photo_side.py, v1 annotations)
SH = 'iop/shadow/IOP-Compass'
def pfeat(p1, v):
    try: js = json.load(open(f'{SH}/Patient_{p1}/IOP_{v}_{p1}.json'))['teeth']
    except FileNotFoundError: return {}
    up, lo = {}, {}
    for t in js:
        f = int(t['FDI_NUM'])
        if f // 10 in (1, 2, 3, 4): (up if f // 10 in (1, 2) else lo).setdefault(f % 10, t)
    ant = [t['centroid_x'] for d_ in (up, lo) for k, t in d_.items() if k <= 2]; post = [t['centroid_x'] for d_ in (up, lo) for k, t in d_.items() if k >= 6]
    if not ant or not post: return {}
    d = np.sign(np.mean(ant) - np.mean(post)); o = {}; w = lambda t: t['x_max'] - t['x_min']; mes = lambda t: t['x_max'] if d > 0 else t['x_min']
    if 6 in up and 6 in lo: o['molar'] = float(d * ((mes(up[6]) - d * 0.25 * w(up[6])) - (mes(lo[6]) - d * 0.45 * w(lo[6]))) / max(w(lo[6]), 1))
    if 4 in up and 4 in lo: o['canine'] = float(d * (up[4]['centroid_x'] - lo[4]['centroid_x']) / max((w(up[4]) + w(lo[4])) / 2, 1))   # PM1 stands in for the canine region
    return o
rows = {}
for c, p2 in C2I.items():
    if c not in MS or 'err' in MS[c] or p2 not in AU: continue
    p1 = M.get(p2); r = dict(case=c, v2=p2, v1=p1)
    a, b = PN.get(f'{p2}|Left'), PN.get(f'{p2}|Right')
    ok_ = lambda x: x and max(abs(x['d']), abs(x['cd']), x['er'], x['el']) < 1e3   # 9e9 marks a failed camera fit
    if ok_(a) and ok_(b): r['e1'] = a['d'] - b['d']; r['e1c'] = a['cd'] - b['cd']   # Left file favouring RIGHT side + Right file favouring LEFT = swapped
    fR, fL = pfeat(p1, 'Right'), pfeat(p1, 'Left'); m = MS[c]
    r['d3'] = {k: m[f'right_{k}'] - m[f'left_{k}'] for k in ('molar', 'canine') if f'right_{k}' in m and f'left_{k}' in m}
    r['dp'] = {k: fR[k] - fL[k] for k in ('molar', 'canine') if k in fR and k in fL}
    r['e3'] = AU[p2]['toward_reversal']; r['cat'] = AU[p2]['category']; rows[p2] = r
R = list(rows.values())
mad = lambda a: 1.4826 * np.median(np.abs(np.array(a) - np.median(a)))
sd3 = {k: mad([r['d3'][k] for r in R if k in r['d3']]) for k in ('molar', 'canine')}; sdp = {k: mad([r['dp'][k] for r in R if k in r['dp']]) for k in ('molar', 'canine')}
cl = lambda x: float(np.clip(x, -2.5, 2.5))   # robust scale and clipping: photo measures have heavy-tailed outliers
def e2(d3, dp):
    ks = [k for k in ('molar', 'canine') if k in d3 and k in dp]
    return -sum(cl(d3[k] / sd3[k]) * cl(dp[k] / sdp[k]) for k in ks) if ks else None
rng = np.random.default_rng(0); perm = rng.permutation(len(R))
for r, j in zip(R, perm): r['e2'] = e2(r['d3'], r['dp']); r['e2c'] = e2(R[j]['d3'], r['dp'])
s1 = mad([r['e1c'] for r in R if 'e1c' in r]); s2 = np.std([r['e2c'] for r in R if r.get('e2c') is not None])
OUT = {'n_patients': len(R)}
for r in R:
    zs = []
    if 'e1' in r: r['z1'] = float(np.clip(r['e1'] / s1, -4, 4)); zs.append(r['z1'])
    if r.get('e2') is not None: r['z2'] = r['e2'] / s2; zs.append(r['z2'])
    r['z3'] = r['e3']; zs.append(r['z3'])
    r['zscan'] = sum(zs[:-1]) / np.sqrt(len(zs) - 1) if len(zs) > 1 else None
    r['Z'] = sum(zs) / np.sqrt(len(zs)); r['call'] = 'swapped' if r['Z'] >= 2.5 else 'as released' if r['Z'] <= -2.5 else 'unknown'
    r['scan_call'] = None if r['zscan'] is None else ('swapped' if r['zscan'] >= 2.5 else 'as released' if r['zscan'] <= -2.5 else 'unknown')
for k in ('z1', 'z2', 'zscan'):
    v = np.array([r[k] for r in R if r.get(k) is not None]); OUT[k] = dict(n=len(v), pct_positive=round(100 * float((v > 0).mean()), 1), median=round(float(np.median(v)), 2))
c1 = np.array([np.clip(r['e1c'] / s1, -4, 4) for r in R if 'e1c' in r]); c2 = np.array([r['e2c'] / s2 for r in R if r.get('e2c') is not None])
OUT['control_pct_positive'] = dict(z1=round(100 * float((c1 > 0).mean()), 1), z2=round(100 * float((c2 > 0).mean()), 1))
OUT['scan_only_calls'] = dict(collections.Counter(r['scan_call'] for r in R)); OUT['combined_calls'] = dict(collections.Counter(r['call'] for r in R))
OUT['audit_category_vs_combined'] = {f'{a}|{b}': n for (a, b), n in collections.Counter((r['cat'], r['call']) for r in R).items()}
OUT['audit_uncertain_resolved_by_scan'] = dict(collections.Counter(r['scan_call'] for r in R if r['cat'] == 'uncertain'))
OUT['exceptions'] = {p: {k: (round(rows[p][k], 2) if isinstance(rows[p].get(k), float) else rows[p].get(k)) for k in ('z1', 'z2', 'z3', 'zscan', 'Z', 'call', 'scan_call')} for p in sorted(CONF2 | {308}) if p in rows}
for k, v in OUT.items(): print(k, v)
json.dump(dict(OUT=OUT, rows=R), open('study/v15_scans/combine.json', 'w'), indent=1, default=float)
