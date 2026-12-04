# Per-side sagittal class from the clinicians' Bite2Text reports (scan reports: 3D, cannot be mirrored; photo reports),
# compared with the per-file canine/PM1/M1 relation measured in the IOP-Compass lateral photos (annotation geometry).
# Report side score: Class I 0, end-to-end/edge-to-edge/half-cusp Class II 0.5, Class II (full) 1, Class III -1,
# end-to-end Class III -0.5. Asymmetry = right minus left (mean of molar and canine where given).
# Photo asymmetry = Class II-ward relation in the Right file minus the Left file. Released labels agree with the report
# if the signs match; truth = corrected labels (reversed, 7 confirmed exceptions released correct).
import zipfile, json, re, os, collections, numpy as np
z = zipfile.ZipFile(os.environ.get('B2T', os.path.expanduser('~/Downloads/Bite2Text.zip')))
C2I = json.load(open('study/v15_scans/case_to_iop_v2.json'))
M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}
CONF1 = {807, 830, 937, 965, 468, 912, 766}
PAT = re.compile(r'((?:full|complete|end[- ]to[- ]end|edge[- ]to[- ]edge|half[- ]cusp|cusp[- ]to[- ]cusp|weak|mild|slight|incomplete|partial)\s+)?class\s+(iii|ii|i|3|2|1)\b(?:\s+(?:division|div\.?)\s+\d)?\s*((?:full|end[- ]to[- ]end|edge[- ]to[- ]edge|half[- ]cusp)\s+)?((?:molar|canine)(?:\s+(?:and|&)\s+(?:molar|canine))?)')
def val(mod1, cls, mod2):
    c = {'i': 0, '1': 0, 'ii': 1, '2': 1, 'iii': -1, '3': -1}[cls]; m = (mod1 or '') + (mod2 or '')
    if c != 0 and re.search(r'end|edge|half|cusp|incomplete|partial', m): c *= 0.5
    return c
def parse(t):
    t = t.lower().replace('\n', ' '); out = {'right': [], 'left': []}
    for cl in re.split(r'[.;]|,\s*(?:and|while|whereas)\s|\swhile\s|\swhereas\s', t):
        sides = [s for s in ('right', 'left') if re.search(rf'\b{s}\b', cl)]
        if len(sides) != 1 and not re.search(r'bilateral|both sides', cl): continue
        for m in PAT.finditer(cl):
            v = val(m.group(1), m.group(2), m.group(3))
            for s in (sides if len(sides) == 1 else ['right', 'left']): out[s].append(v)
    return out
REP = collections.defaultdict(lambda: collections.defaultdict(list))
for i in z.infolist():
    f = i.filename
    if not f.endswith('.txt') or '_en/' not in f: continue
    c = f.split('/')[0]; kind = 'ios' if 'reports_ios_en' in f else 'photo'
    p = parse(z.read(i).decode('utf-8', 'ignore'))
    if p['right'] and p['left']: REP[c][kind].append(np.mean(p['right']) - np.mean(p['left']))
# photo geometry per file (v1 annotations), as in midline_test.py
SH = 'iop/shadow/IOP-Compass'
def load(p, v):
    try: js = json.load(open(f'{SH}/Patient_{p}/IOP_{v}_{p}.json'))['teeth']
    except FileNotFoundError: return {}
    return {int(t['FDI_NUM']): t for t in js if int(t['FDI_NUM']) // 10 in (1, 2, 3, 4)}
def sag(p, v):
    T = load(p, v); up = {}; lo = {}
    for f, t in T.items(): (up if f // 10 in (1, 2) else lo).setdefault(f % 10, t)
    ant = [t['centroid_x'] for f, t in T.items() if f % 10 <= 2]; post = [t['centroid_x'] for f, t in T.items() if f % 10 >= 6]
    if not ant or not post: return {}
    dirn = np.sign(np.mean(ant) - np.mean(post)); o = {}
    for k in (3, 4):
        if k in up and k in lo:
            w = (up[k]['x_max'] - up[k]['x_min'] + lo[k]['x_max'] - lo[k]['x_min']) / 2; o[k] = float(dirn * (up[k]['centroid_x'] - lo[k]['centroid_x']) / max(w, 1))
    if 6 in up and 6 in lo:
        mes = (lambda t: t['x_max']) if dirn > 0 else (lambda t: t['x_min']); o[6] = float(dirn * (mes(up[6]) - mes(lo[6])) / max(lo[6]['x_max'] - lo[6]['x_min'], 1))
    return o
rows = []
for c, p2 in C2I.items():
    p1 = M.get(p2)
    if p1 is None or p1 in (265,): continue
    sR, sL = sag(p1, 'Right'), sag(p1, 'Left'); d = {k: sR[k] - sL[k] for k in (3, 4, 6) if k in sR and k in sL}
    rows.append(dict(case=c, v2=p2, v1=p1, truth=1 if p1 in CONF1 else -1, ios=REP[c].get('ios', []), photo=REP[c].get('photo', []), d=d))
SD = {k: np.std([r['d'][k] for r in rows if k in r['d']]) for k in (3, 4, 6)}
for r in rows: r['geo'] = sum(r['d'][k] / SD[k] for k in (4, 6) if k in r['d']) if any(k in r['d'] for k in (4, 6)) else None
OUT = dict(n_linked=len(rows), n_with_ios_side=sum(bool(r['ios']) for r in rows), n_with_photo_side=sum(bool(r['photo']) for r in rows))
def agree(sel, key, thr=0.5, ctrl=False):
    R = [r for r in rows if r[key] and r['geo'] is not None and abs(np.mean(r[key])) >= thr]
    if ctrl:
        perm = np.random.default_rng(0).permutation(len(R)); A = [np.mean(R[j][key]) for j in perm]
    else: A = [np.mean(r[key]) for r in R]
    rel = [np.sign(a) == np.sign(r['geo']) for a, r in zip(A, R) if r['geo'] != 0]   # report agrees with released file names
    tru = [ (1 if x else -1) == r['truth'] for x, r in zip(rel, R)]                    # ... with the corrected labels
    return dict(n=len(rel), pct_agree_released=round(100 * float(np.mean(rel)), 1), pct_agree_corrected=round(100 * float(np.mean(tru)), 1))
for key in ('ios', 'photo'):
    for thr in (0.25, 0.5, 1.0):
        OUT[f'{key}_thr{thr}'] = agree(rows, key, thr); OUT[f'{key}_thr{thr}_ctrl'] = agree(rows, key, thr, True)
both = [r for r in rows if r['ios'] and r['photo'] and abs(np.mean(r['ios'])) >= 0.5 and abs(np.mean(r['photo'])) >= 0.5]
OUT['ios_vs_photo_reports_same_sign_pct'] = round(100 * float(np.mean([np.sign(np.mean(r['ios'])) == np.sign(np.mean(r['photo'])) for r in both])), 1); OUT['ios_vs_photo_n'] = len(both)
for k, v in OUT.items(): print(k, v)
json.dump(dict(OUT=OUT, rows=rows), open('study/v15_scans/report_sides.json', 'w'), indent=1, default=float)
