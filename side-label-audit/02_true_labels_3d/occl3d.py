# Step 1: per-side occlusion measured on registered Bite2Text scans (no tooth labels). All lengths in mm.
# Frame from geometry: S = lower->upper centroid; lateral = widest in-plane axis; A = toward the arch's midline end;
# R = A x S (right-handed; correct if the scan file is not mirrored). Coordinates: x along R, y along A, z along S.
# Arch: lower crown points (top 7 mm of lower jaw near the occlusal interface) give an arch centre; each point gets an
# angle about it and an arc position s (mm from the midline, + on the patient's right) via the median radius per bin.
# Occlusal profiles per side: lower = max z per 0.5 mm arc bin (cusp tips up), upper = min z (cusp tips down).
# canine: most prominent profile peak with arc 7-24 mm (lower: max z; upper: min z) -> offset = s_upper - s_lower,
#   positive = upper canine further from the midline = more distal; Class II moves the upper canine mesially, so
#   class2_canine = -(offset). lag: shift of upper profile against lower over arc 14-45 mm maximizing correlation of
#   detrended cusp patterns; class2_lag = shift that moves the upper mesially. transverse: lower buccal extent minus
#   upper buccal extent at arc 20-40 mm (> 0 suggests crossbite). overjet: upper minus lower most-anterior y within
#   |x| < 6 mm at crown level; overbite: lower incisal top minus upper incisal bottom (z) there.
import numpy as np
def read_stl_bytes(b):
    if b[:5] == b'solid' and b'facet' in b[:400]:
        v = [list(map(float, l.split()[1:4])) for l in b.decode(errors='ignore').splitlines() if l.strip().startswith('vertex')]
        return np.array(v, np.float32).reshape(-1, 3)
    n = int.from_bytes(b[80:84], 'little')
    a = np.frombuffer(b, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)
    return a['v'].reshape(-1, 3)
def frame(pu, pl):
    # superior = smallest-variance axis of the combined arch (occlusal plane normal), signed lower -> upper
    Q = np.concatenate([pu, pl]); Q = Q - Q.mean(0); w_, v_ = np.linalg.eigh(Q.T @ Q); sup = v_[:, 0]
    if (pu.mean(0) - pl.mean(0)) @ sup < 0: sup = -sup
    P = pl - pl.mean(0); P -= np.outer(P @ sup, sup)
    w, vec = np.linalg.eigh(P.T @ P); lat = vec[:, -1]; dep = np.cross(sup, lat)
    x = P @ lat; y = P @ dep; h = np.abs(x).max()
    ant = dep if y[np.abs(x) < 0.1 * h].mean() > y[np.abs(x) > 0.8 * h].mean() else -dep
    return np.cross(ant, sup), ant, sup
def measure(pu, pl, step=3):
    pu = pu[::step]; pl = pl[::step]
    R, A, S = frame(pu, pl); o = pl.mean(0)
    U = np.c_[(pu - o) @ R, (pu - o) @ A, (pu - o) @ S]; L = np.c_[(pl - o) @ R, (pl - o) @ A, (pl - o) @ S]
    # occlusal interface height: between lower crown tops and upper crown bottoms
    zl = np.percentile(L[:, 2], 99.5); zu = np.percentile(U[:, 2], 0.5); z0 = (zl + zu) / 2
    Lc = L[L[:, 2] > zl - 7]; Uc = U[U[:, 2] < zu + 7]
    # arch centre and arc parametrization from lower crowns
    yc = (Lc[:, 1].max() + Lc[:, 1].min()) / 2 - 5
    def ang(P): return np.arctan2(P[:, 0], P[:, 1] - yc)
    th = ang(Lc); bins = np.linspace(-np.pi, np.pi, 361); rad = np.full(360, np.nan)
    r = np.hypot(Lc[:, 0], Lc[:, 1] - yc); bi = np.clip(np.digitize(th, bins) - 1, 0, 359)
    for b in np.unique(bi): rad[b] = np.median(r[bi == b])
    ok = ~np.isnan(rad); mids = (bins[:-1] + bins[1:]) / 2
    rad_i = np.interp(mids, mids[ok], rad[ok])
    arc = np.cumsum(rad_i * np.diff(bins)); arc -= np.interp(0.0, mids, arc)
    def s_of(P): return np.interp(ang(P), mids, arc)
    sL, sU = s_of(Lc), s_of(Uc)
    out = dict(z_gap=float(zu - zl), arch_halfwidth=float(np.abs(Lc[:, 0]).max()))
    for side, sg in (('right', 1), ('left', -1)):
        e = np.arange(0, 50.01, 0.5)
        def prof(s, z, fn):
            m = sg * s; v = np.full(len(e) - 1, np.nan); idx = np.digitize(m, e) - 1
            for k in range(len(e) - 1):
                sel = idx == k
                if sel.sum() > 3: v[k] = fn(z[sel])
            return v
        pl_ = prof(sL, Lc[:, 2], np.max); pu_ = prof(sU, Uc[:, 2], np.min); cen = (e[:-1] + e[1:]) / 2
        def peak(v, lo, hi, sign):
            m = (cen >= lo) & (cen <= hi) & ~np.isnan(v)
            if m.sum() < 5: return None
            j = np.argmax(sign * v[m]); return float(cen[m][j])
        cl = peak(pl_, 7, 24, 1); cu = peak(pu_, 7, 24, -1)
        out[f'{side}_canine_lower'] = cl; out[f'{side}_canine_upper'] = cu
        out[f'{side}_class2_canine'] = None if cl is None or cu is None else float(-(cu - cl))
        m = (cen >= 14) & (cen <= 45)
        a = pl_[m]; b = pu_[m]
        if np.isnan(a).mean() < 0.3 and np.isnan(b).mean() < 0.3:
            a = np.nan_to_num(a - np.nanmean(a)); b = np.nan_to_num(b - np.nanmean(b)); a -= np.convolve(a, np.ones(9) / 9, 'same'); b -= np.convolve(b, np.ones(9) / 9, 'same')
            best = None
            for lag in range(-14, 15):   # 0.5 mm steps, +-7 mm; upper shifted by lag bins toward distal
                bb = np.roll(b, lag); c = np.corrcoef(-bb[15:-15], a[15:-15])[0, 1]   # upper cusps (minima) vs lower cusps (maxima)
                if best is None or c > best[1]: best = (lag, c)
            out[f'{side}_class2_lag'] = float(-best[0] * 0.5); out[f'{side}_lag_corr'] = float(best[1])
        else: out[f'{side}_class2_lag'] = None
        mt = (sg * sL >= 20) & (sg * sL <= 40); mu = (sg * sU >= 20) & (sg * sU <= 40)
        out[f'{side}_transverse'] = float(np.percentile(sg * Lc[mt, 0], 98) - np.percentile(sg * Uc[mu, 0], 98)) if mt.sum() > 50 and mu.sum() > 50 else None
    fu = Uc[np.abs(Uc[:, 0]) < 6]; fl = Lc[np.abs(Lc[:, 0]) < 6]
    if len(fu) > 50 and len(fl) > 50:
        out['overjet'] = float(np.percentile(fu[:, 1], 99) - np.percentile(fl[:, 1], 99))
        out['overbite'] = float(np.percentile(fl[:, 2], 99) - np.percentile(fu[:, 2], 1))
    out['frame'] = dict(R=R.round(3).tolist(), A=A.round(3).tolist(), S=S.round(3).tolist())
    return out
