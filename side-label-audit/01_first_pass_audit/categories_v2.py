# Three-way patient categories on IOP-Compass v2 (747 excluded) from the cross-fitted patient-level confidence
# (isotonic on |S|/sqrt2, 10 folds by patient, as crossfit_calib_v2.py). Reversed / correct as released (needs hand
# review) / uncertain. Writes study/v14_v2/categories_v2.json with one row per patient (v2 numbers).
import sys, json, numpy as np
sys.argv = ['rerun_v2.py', '--no265', '--skip-mixture']
exec(open('study/v14_v2/rerun_v2.py').read().split('# ---------------------------------------------------------------- side_xai.py')[0])
K = 10; rng = np.random.default_rng(2026)
pts = np.array(sorted(set(o['patient'] for o in u))); fold = dict(zip(pts, rng.permutation(np.arange(len(pts)) % K)))
pfp = np.array([fold[p] for p in pp_]); probp = np.empty(len(pp_))
for k in range(K):
    tr = pfp != k; ka, kp = calib(a[tr], (S < 0)[tr]); probp[~tr] = np.interp(a[~tr], ka, kp)
M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}; V2 = {v: k for k, v in M.items()}
CONF = {807, 830}
rows = []
for j, p in enumerate(pp_):
    d = 'reversed' if S[j] < 0 else 'as released' if S[j] > 0 else 'none'
    rows.append(dict(p=V2[p], p1=p, strength=round(float(-S[j] / np.sqrt(2)), 2), direction=d, conf=round(float(probp[j]), 3), confirmed=p in CONF))
out = {}
for cut in (0.8, 0.9, 0.95):
    c = {'reversed': 0, 'as released (review)': 0, 'uncertain': 0}
    for r in rows:
        if r['conf'] >= cut and r['direction'] == 'reversed': c['reversed'] += 1
        elif r['conf'] >= cut and r['direction'] == 'as released': c['as released (review)'] += 1
        else: c['uncertain'] += 1
    unc = [r for r in rows if not (r['conf'] >= cut and r['direction'] != 'none')]
    c['uncertain leaning reversed'] = sum(r['direction'] == 'reversed' for r in unc); c['uncertain leaning as released'] = sum(r['direction'] == 'as released' for r in unc)
    c['as released candidates'] = sorted([(r['p'], r['conf'], -r['strength']) for r in rows if r['conf'] >= cut and r['direction'] == 'as released'], key=lambda t: t[2], reverse=True)
    out[str(cut)] = c
# accuracy of the confident reversed calls against the corrected labels, by cut, and the lowest strength that reaches each cut
for cut in (0.8, 0.9, 0.95):
    sel = probp >= cut; out[str(cut)]['min_strength'] = round(float(a[sel].min()), 2); out[str(cut)]['correct_among_confident'] = [int((S[sel] < 0).sum()), int(sel.sum())]
json.dump(dict(rows=rows, summary=out), open('study/v14_v2/categories_v2.json', 'w'), indent=1)
for k, v in out.items(): print(k, json.dumps(v))
