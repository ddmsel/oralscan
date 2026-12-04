# Step 1: tooth crops (same masking/padding as side_emb_v2.py) for frontal and lateral photos of all v2 patients,
# stored as a uint8 memmap (N x 224 x 224 x 3) with an index (patient v2, view, fdi) and per-photo Lab shade stats.
import os, json, glob, struct, numpy as np, cv2
SH = 'iop_v2/shadow/IOP-Compass'; IM = 'iop_v2/out/full'; OUT = 'study/v17_ft/'
def osize(p, v): return struct.unpack('>II', open(f'{SH}/Patient_{p}/IOP_{v}_{p}.png', 'rb').read(24)[16:24])
def teeth(p, v):
    js = json.load(open(f'{SH}/Patient_{p}/IOP_{v}_{p}.json'))['teeth']; img = cv2.imread(f'{IM}/IOP-Compass__Patient_{p}__IOP_{v}_{p}.jpg')
    if img is None: return []
    W, H = osize(p, v); s = img.shape[1] / W; out = []
    for t in js:
        f = int(t['FDI_NUM'])
        if f % 10 > 5 or f // 10 not in (1, 2, 3, 4): continue
        msk = np.zeros(img.shape[:2], np.uint8)
        for c in t['contours']: cv2.fillPoly(msk, [np.round(np.array(c, float).reshape(-1, 2) * s).astype(np.int32)], 1)
        if msk.sum() < 150: continue
        ys, xs = np.nonzero(msk); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = img[y0:y1, x0:x1].copy(); mk = msk[y0:y1, x0:x1]; crop[mk == 0] = (124, 116, 104)
        h, w = crop.shape[:2]; S = max(h, w); pad = np.full((S, S, 3), (124, 116, 104), np.uint8); pad[(S - h) // 2:(S - h) // 2 + h, (S - w) // 2:(S - w) // 2 + w] = crop
        out.append((f, cv2.resize(pad, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1]))
    return out
pids = sorted(int(d.split('_')[-1]) for d in glob.glob(f'{SH}/Patient_*'))
idx = []; N = 0; mm = np.lib.format.open_memmap(OUT + 'crops.npy', mode='w+', dtype=np.uint8, shape=(60000, 224, 224, 3))
for i, p in enumerate(pids):
    for v in ('Center', 'Left', 'Right'):
        for f, c in teeth(p, v): mm[N] = c; idx.append((p, v, f)); N += 1
    if i % 100 == 0: print(i, N, flush=True)
mm.flush(); json.dump(dict(n=N, idx=idx), open(OUT + 'crops_index.json', 'w')); print('DONE', N)
