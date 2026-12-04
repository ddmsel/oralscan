# Step 2 v2: per-photo side check by fitting a perspective camera (PnP) from the numbered 3D teeth to the photo's teeth.
# Correspondences by (jaw, tooth type 3-7) only; the photo's quadrant digits are not used. Two keypoints per tooth:
# buccal-surface centroid and cusp tip (photo: centroid and most occlusal contour point). For each scan side, fit
# cv2.solvePnP for focal lengths {0.8, 1.2, 1.8, 2.7} x image width, photo as is and mirrored; score = RMS reprojection
# error / median tooth width in the photo. d = err(left side) - err(right side): > 0 means the photo shows the RIGHT.
# Control: the same photo against another patient's scan.
import os, sys, json, glob, numpy as np, cv2
sys.path.insert(0, 'study/v15_scans'); from occl3d import frame
C2I = json.load(open('study/v15_scans/case_to_iop_v2.json')); SH = 'iop_v2/shadow/IOP-Compass'
def scan_pts(c):
    d = np.load(f'study/v15_scans/seg2/{c}.npz'); U = d['upper_v'].astype(np.float64); L = d['lower_v'].astype(np.float64)
    R, A, S = frame(U, L); o = L.mean(0); M_ = np.stack([R, A, S]); U = (U - o) @ M_.T; L = (L - o) @ M_.T; out = {}
    for side, sg, qu, ql in (('right', 1, 1, 4), ('left', -1, 2, 3)):
        K = {}
        for jaw, P, lab, q, zs in (('U', U, d['upper_lab'], qu, -1), ('L', L, d['lower_lab'], ql, 1)):
            for t in range(1, 8):
                T = P[lab == q * 10 + t]
                if len(T) < 100: continue
                b = T[sg * T[:, 0] >= np.percentile(sg * T[:, 0], 60)]   # buccal part
                K[(jaw, t)] = (b.mean(0), T[np.argmax(zs * T[:, 2])], b[np.argmax(-zs * b[:, 2])], b[np.argmax(b[:, 1])], b[np.argmin(b[:, 1])])   # centroid, tip, gingival, mesial, distal
        out[side] = K
    return out
def photo_pts(p2, view):
    js = json.load(open(f'{SH}/Patient_{p2}/IOP_{view}_{p2}.json'))['teeth']; best = {}
    for t in js:
        f = int(t['FDI_NUM']); q, k = f // 10, f % 10
        if q not in (1, 2, 3, 4) or not 1 <= k <= 7: continue
        key = ('U' if q in (1, 2) else 'L', k); C = np.array(t['contour'], float).reshape(-1, 2)
        tip = C[np.argmax(C[:, 1])] if key[0] == 'U' else C[np.argmin(C[:, 1])]; gin = C[np.argmin(C[:, 1])] if key[0] == 'U' else C[np.argmax(C[:, 1])]
        if key not in best or t['pixel_area'] > best[key][2]: best[key] = (np.array([t['centroid_x'], t['centroid_y']]), tip, t['pixel_area'], t['x_max'] - t['x_min'], gin, C[np.argmin(C[:, 0])], C[np.argmax(C[:, 0])])
    W = int.from_bytes(open(f'{SH}/Patient_{p2}/IOP_{view}_{p2}.png', 'rb').read()[16:20], 'big'); H = int.from_bytes(open(f'{SH}/Patient_{p2}/IOP_{view}_{p2}.png', 'rb').read()[20:24], 'big')
    # anterior direction in the image from canine vs first molar x; mesial = toward anterior
    xs3 = [v[0][0] for k, v in best.items() if k[1] == 3]; xs6 = [v[0][0] for k, v in best.items() if k[1] == 6]
    ant = np.sign(np.mean(xs3) - np.mean(xs6)) if xs3 and xs6 else 0
    out = {}
    for k, v in best.items():
        if ant == 0: out[k] = (v[0], v[1], v[4], None, None, v[3]); continue
        mes, dis = (v[6], v[5]) if ant > 0 else (v[5], v[6])
        out[k] = (v[0], v[1], v[4], mes, dis, v[3])
    return out, W, H
def fit(K3, PK, W, H):
    keys = [k for k in PK if k in K3]
    if len(keys) < 4: return None
    use = [i for i in range(5) if all(PK[k][i] is not None for k in keys)]
    obj = np.array([K3[k][i] for k in keys for i in use], np.float64); tw = np.median([PK[k][5] for k in keys]); best = 9e9
    for mir in (False, True):
        img = np.array([PK[k][i] for k in keys for i in use], np.float64)
        if mir: img[:, 0] = W - img[:, 0]
        for fm in (0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.5):
            Kc = np.array([[fm * W, 0, W / 2], [0, fm * W, H / 2], [0, 0, 1]])
            ok, rv, tv = cv2.solvePnP(obj, img, Kc, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok: continue
            ok, rv, tv = cv2.solvePnP(obj, img, Kc, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
            pr, _ = cv2.projectPoints(obj, rv, tv, Kc, None); e = np.sqrt(((pr.reshape(-1, 2) - img) ** 2).sum(1).mean()) / tw
            if (obj @ cv2.Rodrigues(rv)[0].T + tv.T)[:, 2].min() <= 0: continue   # points must be in front of the camera
            best = min(best, e)
    return best, len(keys)
cases = [os.path.basename(f)[:-4] for f in sorted(glob.glob('study/v15_scans/seg2/*.npz')) if os.path.getsize(f) > 0 and os.path.basename(f)[:-4] in C2I]
RETRY = set(open('study/v15_scans/pnp_retry_cases.txt').read().split())
SP = {c: scan_pts(c) for c in cases}; rng = np.random.default_rng(0); res = {}
for c in [c for c in cases if c in RETRY]:
    p2 = C2I[c]; ctrl = cases[int(rng.integers(len(cases)))]
    if ctrl == c: continue
    for view in ('Left', 'Right'):
        try: PK, W, H = photo_pts(p2, view)
        except FileNotFoundError: continue
        a = {s: fit(SP[c][s], PK, W, H) for s in ('right', 'left')}; b = {s: fit(SP[ctrl][s], PK, W, H) for s in ('right', 'left')}
        if a['right'] and a['left'] and b['right'] and b['left']:
            res[f'{p2}|{view}'] = dict(case=c, er=a['right'][0], el=a['left'][0], n=min(a['right'][1], a['left'][1]), d=a['left'][0] - a['right'][0], cd=b['left'][0] - b['right'][0])
json.dump(res, open('study/v15_scans/pnp_retry.json', 'w'), indent=1)
v = np.array([k.split('|')[1] for k in res]); d = np.array([r['d'] for r in res.values()]); cd = np.array([r['cd'] for r in res.values()])
sw = np.where(v == 'Left', d, -d); cs = np.where(v == 'Left', cd, -cd)   # > 0: photo shows the side opposite its file name
print('scans', len(cases), 'photos', len(res), 'median err right/left', np.round(np.median([[r['er'], r['el']] for r in res.values()], 0), 3))
print('swapped-direction share: real scan', round(float((sw > 0).mean() * 100), 1), '| control', round(float((cs > 0).mean() * 100), 1))
for q in (90, 95, 97.5):
    t = np.percentile(np.abs(cs), q); m = np.abs(sw) >= t
    print(f'thr ctrl{q}={t:.3f}: decided {m.sum()} ({m.mean()*100:.1f}%), swapped {(sw[m] > 0).sum()}, as-is {(sw[m] < 0).sum()}')
