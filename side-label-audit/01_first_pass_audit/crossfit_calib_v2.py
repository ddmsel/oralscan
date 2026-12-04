# Cross-fitted isotonic calibration (10 folds by patient): each photograph's (and patient's) probability comes from a
# curve fitted only on the other folds. Reuses rerun_no265.py up to the calibration step (265 excluded).
import sys, json, numpy as np
sys.argv = ['rerun_no265.py', '--no265', '--skip-mixture']
src = open('study/v14_v2/rerun_v2.py').read().split('# ---------------------------------------------------------------- side_xai.py')[0]
exec(src)
K = 10; rng = np.random.default_rng(2026)
pts = np.array(sorted(set(o['patient'] for o in u))); fold = dict(zip(pts, rng.permutation(np.arange(len(pts)) % K)))
pf = np.array([fold[o['patient']] for o in u]); ax = np.abs(zn); prob = np.empty(len(u))
for k in range(K):
    tr = pf != k; ka, kp = calib(ax[tr], corr[tr]); prob[~tr] = np.interp(ax[~tr], ka, kp)
out = dict(photo_crossfit=psum(prob), photo_insample=R['photo_calib_reconstructed'])
# Brier and calibration check
out['brier_crossfit'] = round(float(np.mean((prob - corr) ** 2)), 4)
pin = np.interp(ax, pa, pp); out['brier_insample'] = round(float(np.mean((pin - corr) ** 2)), 4)
ex = {}
for i, o in enumerate(u):
    if o['patient'] in (115, 221): ex[f"{o['patient']}_{o['view']}"] = dict(z=round(float(zn[i]), 2), p_cf=round(prob[i] * 100, 1), p_in=round(float(pin[i]) * 100, 1))
# patient level
pfp = np.array([fold[p] for p in pp_]); probp = np.empty(len(pp_))
for k in range(K):
    tr = pfp != k; ka, kp = calib(a[tr], (S < 0)[tr]); probp[~tr] = np.interp(a[~tr], ka, kp)
out['patient_crossfit'] = psum(probp); out['patient_insample'] = psum(np.interp(a, pa2, pp2))
for p in (115, 221):
    j = pp_.index(p); ex[f'{p}_patient'] = dict(p_cf=round(probp[j] * 100, 1), p_in=round(float(np.interp(a[j], pa2, pp2)) * 100, 1))
out['examples'] = ex
json.dump(out, open('study/v14_v2/crossfit_calib_v2.json', 'w'), indent=1); print(json.dumps(out, indent=1))
