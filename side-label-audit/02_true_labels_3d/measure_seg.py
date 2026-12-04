# Step 1 on segmented scans (ToothGroupNetwork FDI labels). Per side, using FDI numbers (quadrant from the scan's own
# geometry): molar = upper 16/26 mesiobuccal cusp vs lower 46/36 buccal groove; canine = upper 13/23 tip vs lower
# 43-44 / 33-34 embrasure. Frame from occl3d.frame on the scan itself (x = patient right if not mirrored; checked by
# the FDI quadrants: Q1/Q4 should sit at +x). Also overjet, overbite, midline offset (11/21 vs 31/41 contact, along x),
# per-side transverse (16/46 buccal surfaces). Validated against clinicians' per-side molar and canine classes.
import os, sys, json, glob, zipfile, collections, numpy as np
sys.path.insert(0, 'study/v15_scans'); from occl3d import frame; from reports import parse
S = 'study/v15_scans/seg2/'; OUT = {}
def meas(c):
    d = np.load(S + c + '.npz'); U = d['upper_v'].astype(np.float64); L = d['lower_v'].astype(np.float64); lu = d['upper_lab']; ll = d['lower_lab']
    R, A, Sx = frame(U, L); o = L.mean(0); T = lambda P: np.c_[(P - o) @ R, (P - o) @ A, (P - o) @ Sx]; U, L = T(U), T(L)
    r = dict(q1_x=float(U[lu // 10 == 1, 0].mean()) if (lu // 10 == 1).any() else None, q4_x=float(L[ll // 10 == 4, 0].mean()) if (ll // 10 == 4).any() else None)
    for side, qu, ql, sg in (('right', 1, 4, 1), ('left', 2, 3, -1)):
        u6 = U[lu == qu * 10 + 6]; l6 = L[ll == ql * 10 + 6]
        if len(u6) > 100 and len(l6) > 100:
            b = u6[sg * u6[:, 0] > np.median(sg * u6[:, 0])]; mz = b[b[:, 1] > np.median(b[:, 1])]; ymb = mz[np.argmin(mz[:, 2]), 1]
            bl = l6[sg * l6[:, 0] > np.median(sg * l6[:, 0])]; ym, yd = np.percentile(bl[:, 1], 98), np.percentile(bl[:, 1], 2)
            r[f'{side}_molar'] = float((ymb - (ym - 0.45 * (ym - yd))) / max(ym - yd, 1)); r[f'{side}_molar_mm'] = float(ymb - (ym - 0.45 * (ym - yd)))
            r[f'{side}_transverse'] = float(np.percentile(sg * l6[:, 0], 98) - np.percentile(sg * u6[:, 0], 98))
        u3 = U[lu == qu * 10 + 3]; l3 = L[ll == ql * 10 + 3]; l4 = L[ll == ql * 10 + 4]
        if len(u3) > 50 and len(l3) > 50 and len(l4) > 50:
            yu = u3[np.argmin(u3[:, 2]), 1]; y3 = l3[np.argmax(l3[:, 2]), 1]; y4 = l4[np.argmax(l4[:, 2]), 1]
            r[f'{side}_canine'] = float((yu - (y3 + y4) / 2) / max(abs(y3 - y4), 1)); r[f'{side}_canine_mm'] = float(yu - (y3 + y4) / 2)
    if all((lu == k).any() for k in (11, 21)) and all((ll == k).any() for k in (31, 41)):
        um = (U[lu == 11, 0].max() + U[lu == 21, 0].min()) / 2 if U[lu == 11, 0].mean() > U[lu == 21, 0].mean() else (U[lu == 11, 0].min() + U[lu == 21, 0].max()) / 2
        lm = (L[ll == 41, 0].max() + L[ll == 31, 0].min()) / 2 if L[ll == 41, 0].mean() > L[ll == 31, 0].mean() else (L[ll == 41, 0].min() + L[ll == 31, 0].max()) / 2
        r['midline_lower_minus_upper_x'] = float(lm - um)
        ui = U[(lu == 11) | (lu == 21)]; li = L[(ll == 31) | (ll == 41)]
        r['overjet'] = float(np.percentile(ui[:, 1], 99) - np.percentile(li[:, 1], 99)); r['overbite'] = float(np.percentile(li[:, 2], 99) - np.percentile(ui[:, 2], 1))
    return r
for f in [f for f in sorted(glob.glob(S + '*.npz')) if os.path.getsize(f) > 0]:
    c = os.path.basename(f)[:-4]
    try: OUT[c] = meas(c)
    except Exception as e: OUT[c] = dict(err=repr(e)[:150])
json.dump(OUT, open('study/v15_scans/measure_seg.json', 'w'), indent=1)
ok = [v for v in OUT.values() if 'err' not in v]
print('cases', len(OUT), 'Q1 at +x', sum(1 for v in ok if v['q1_x'] and v['q1_x'] > 0), 'Q4 at +x', sum(1 for v in ok if v['q4_x'] and v['q4_x'] > 0), 'of', len(ok))
z = zipfile.ZipFile(os.environ['B2T']); rk = lambda a: np.argsort(np.argsort(a)); cr = lambda a, b: round(float(np.corrcoef(rk(a), rk(b))[0, 1]), 3)
for t in ('molar', 'canine'):
    REP = collections.defaultdict(list)
    for i in z.infolist():
        fn = i.filename
        if fn.endswith('.txt') and 'reports_ios_en' in fn and fn.split('/')[0] in OUT:
            p = parse(z.read(i).decode('utf-8', 'ignore'), t)
            if p['right'] and p['left']: REP[fn.split('/')[0]].append((np.mean(p['right']), np.mean(p['left'])))
    rows = np.array([(np.mean([x[0] for x in REP[c]]), np.mean([x[1] for x in REP[c]]), OUT[c][f'right_{t}'], OUT[c][f'left_{t}']) for c in REP if f'right_{t}' in OUT[c] and f'left_{t}' in OUT[c]])
    if len(rows) < 10: print(t, 'n', len(rows)); continue
    asym = np.abs(rows[:, 0] - rows[:, 1]) >= 0.5
    print(t, 'n', len(rows), 'same R', cr(rows[:, 2], rows[:, 0]), 'same L', cr(rows[:, 3], rows[:, 1]), '| opp', cr(rows[:, 2], rows[:, 1]), cr(rows[:, 3], rows[:, 0]),
          '| asym n', int(asym.sum()), 'side agree %', round(100 * float(np.mean(np.sign(rows[asym, 0] - rows[asym, 1]) == np.sign(rows[asym, 2] - rows[asym, 3]))), 1) if asym.any() else None)
