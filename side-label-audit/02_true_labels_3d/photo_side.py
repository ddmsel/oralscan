# Step 2 (option 3): which lateral photo is which side, judged against the clinicians' per-side classes from the 3D scan
# reports. Per lateral FILE, class measures from the IOP annotation contours (v1 numbering, 2D, no scale):
#  canine_tip: upper canine cusp tip (most occlusal contour point) vs the lower canine/PM1 embrasure, along the anterior
#    direction, / upper canine width (Class I ~ 0, Class II > 0).
#  molar_mb: upper M1 mesiobuccal cusp (mesial edge + 0.25 width) vs lower M1 buccal groove (mesial edge + 0.45 width),
#    / lower M1 width.  pm1_cent, m1_mesial: earlier measures.
# Report per side: Class I 0, end-to-end Class II 0.5, Class II 1, Class III -1 (scan reports; photo reports as backup).
# Evaluation per measure and combined: sign of (report right - left) vs sign of (Right file - Left file); agreement with
# the released names, the corrected labels, and a shuffled-report control. Also an assignment test that uses both
# sides' absolute classes (rank-based) instead of only the asymmetry.
import json, re, zipfile, os, sys, collections, numpy as np
src = open('study/v15_scans/report_sides.py').read()
exec('PAT = ' + src.split('PAT = ')[1].split('\ndef parse')[0]); exec('def val' + src.split('def val')[1].split('REP = collections')[0])
TOOTH = os.environ.get('TOOTH', '')
def parse2(t):
    t = t.lower().replace('\n', ' '); out = {'right': [], 'left': []}
    for cl in re.split(r'[.;]|,\s*(?:and|while|whereas)\s|\swhile\s|\swhereas\s', t):
        sides = [s_ for s_ in ('right', 'left') if re.search(rf'\b{s_}\b', cl)]
        if len(sides) != 1 and not re.search(r'bilateral|both sides', cl): continue
        for m in PAT.finditer(cl):
            if TOOTH and TOOTH not in m.group(4): continue
            v = val(m.group(1), m.group(2), m.group(3))
            for s_ in (sides if len(sides) == 1 else ['right', 'left']): out[s_].append(v)
    return out
z = zipfile.ZipFile(os.environ['B2T']); C2I = json.load(open('study/v15_scans/case_to_iop_v2.json'))
M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}
CONF1 = {807, 830, 937, 965, 468, 912, 766}
REPS = collections.defaultdict(lambda: {'ios': [], 'photo': []})
for i in z.infolist():
    f = i.filename
    if f.endswith('.txt') and '_en/' in f:
        p = parse2(z.read(i).decode('utf-8', 'ignore'))
        if p['right'] and p['left']: REPS[f.split('/')[0]]['ios' if 'reports_ios' in f else 'photo'].append((np.mean(p['right']), np.mean(p['left'])))
SH = 'iop/shadow/IOP-Compass'
def teeth(p, v):
    try: js = json.load(open(f'{SH}/Patient_{p}/IOP_{v}_{p}.json'))['teeth']
    except FileNotFoundError: return {}
    T = {}
    for t in js:
        f = int(t['FDI_NUM'])
        if f // 10 not in (1, 2, 3, 4): continue
        pts = np.concatenate([np.array(c, float).reshape(-1, 2) for c in (t['contours'] if isinstance(t['contours'], list) and t['contours'] and isinstance(t['contours'][0], list) else [t['contour']])]) if t.get('contour') else None
        if pts is None: continue
        T[f] = dict(p=pts, xmin=t['x_min'], xmax=t['x_max'], cx=t['centroid_x'], cy=t['centroid_y'])
    return T
def feats(p, v):
    T = teeth(p, v); up = {}; lo = {}
    for f, t in T.items(): (up if f // 10 in (1, 2) else lo).setdefault(f % 10, t)
    ant = [t['cx'] for f, t in T.items() if f % 10 <= 2]; post = [t['cx'] for f, t in T.items() if f % 10 >= 6]
    if not ant or not post: return {}
    d = np.sign(np.mean(ant) - np.mean(post)); o = {}
    mes = lambda t: t['xmax'] if d > 0 else t['xmin']; dis = lambda t: t['xmin'] if d > 0 else t['xmax']; w = lambda t: t['xmax'] - t['xmin']
    if 3 in up and 3 in lo and 4 in lo:
        tip = up[3]['p'][np.argmax(up[3]['p'][:, 1])][0]   # upper tooth: most occlusal = largest y
        emb = (dis(lo[3]) + mes(lo[4])) / 2
        o['canine_tip'] = float(d * (tip - emb) / max(w(up[3]), 1))
    if 6 in up and 6 in lo:
        mb = mes(up[6]) - d * 0.25 * w(up[6]); gr = mes(lo[6]) - d * 0.45 * w(lo[6])
        o['molar_mb'] = float(d * (mb - gr) / max(w(lo[6]), 1)); o['m1_mesial'] = float(d * (mes(up[6]) - mes(lo[6])) / max(w(lo[6]), 1))
    if 4 in up and 4 in lo: o['pm1_cent'] = float(d * (up[4]['cx'] - lo[4]['cx']) / max((w(up[4]) + w(lo[4])) / 2, 1))
    return o
rows = []
for c, p2 in C2I.items():
    p1 = M.get(p2)
    if p1 is None or p1 == 265 or c not in REPS: continue
    r = REPS[c]; src_ = 'ios' if r['ios'] else 'photo'
    if not r[src_]: continue
    rR = float(np.mean([x[0] for x in r[src_]])); rL = float(np.mean([x[1] for x in r[src_]]))
    rows.append(dict(case=c, v1=p1, v2=p2, src=src_, repR=rR, repL=rL, truth=1 if p1 in CONF1 else -1, fR=feats(p1, 'Right'), fL=feats(p1, 'Left')))
KEYS = ('canine_tip', 'molar_mb', 'm1_mesial', 'pm1_cent')
SD = {k: np.nanstd([r['fR'][k] for r in rows if k in r['fR']] + [r['fL'][k] for r in rows if k in r['fL']]) for k in KEYS}
def comb(f, keys): v = [f[k] / SD[k] for k in keys if k in f]; return float(np.mean(v)) if v else None
OUT = {'n_rows': len(rows), 'sd': SD}
rng = np.random.default_rng(0)
for name, keys in [(k, (k,)) for k in KEYS] + [('canine+molar', ('canine_tip', 'molar_mb')), ('all4', KEYS)]:
    for thr in (0.25, 0.5):
        R = [r for r in rows if abs(r['repR'] - r['repL']) >= thr and comb(r['fR'], keys) is not None and comb(r['fL'], keys) is not None]
        if not R: continue
        rep = np.array([r['repR'] - r['repL'] for r in R]); ph = np.array([comb(r['fR'], keys) - comb(r['fL'], keys) for r in R]); tr = np.array([r['truth'] for r in R])
        rel = np.sign(rep) == np.sign(ph); cor = np.where(rel, 1, -1) == tr
        sh = rng.permutation(len(R)); relc = np.sign(rep[sh]) == np.sign(ph); corc = np.where(relc, 1, -1) == tr
        # strong-photo subset
        top = np.abs(ph) >= np.percentile(np.abs(ph), 50)
        OUT[f'{name}|thr{thr}'] = dict(n=len(R), agree_released=round(100 * rel.mean(), 1), agree_corrected=round(100 * cor.mean(), 1), ctrl_corrected=round(100 * corc.mean(), 1),
                                       agree_corrected_top50=round(100 * cor[top].mean(), 1))
        print(name, thr, OUT[f'{name}|thr{thr}'], flush=True)
# assignment using both sides' absolute classes: compare Pearson of (fRight, fLeft) with (repR, repL) vs swapped, over patients (rank)
json.dump(dict(OUT=OUT, rows=rows), open(f'study/v15_scans/photo_side{TOOTH}.json', 'w'), indent=1, default=float)
