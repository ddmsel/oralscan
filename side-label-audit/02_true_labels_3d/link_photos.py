# Link Bite2Text cases to IOP-Compass v2 patients by photo content, read directly from the zip (no extraction).
# Thumbnail = 48x36 grayscale, z-scored; compared with every IOP v2 photo (out/full jpgs) as-is and mirrored, and
# rotated 180 (occlusal shots). Records best match, its score, the runner-up, and the transform.
import zipfile, glob, os, json, io, numpy as np, cv2, collections
ZP = os.path.expanduser('~/Downloads/Bite2Text.zip'); IM = 'iop_v2/out/full'
def th(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = g.shape
    if h > w: g = cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE)
    t = cv2.resize(g, (48, 36), interpolation=cv2.INTER_AREA).astype(np.float32); t = (t - t.mean()) / (t.std() + 1e-6)
    return t
iop = sorted(glob.glob(f'{IM}/*.jpg')); IT = np.stack([th(cv2.imread(f)).ravel() for f in iop]); IT /= np.linalg.norm(IT, axis=1, keepdims=True)
names = [os.path.basename(f).split('__')[-1][:-4] for f in iop]   # IOP_View_p
print('iop', len(iop), flush=True)
z = zipfile.ZipFile(ZP); ph = [i for i in z.infolist() if '/intraoral-photo/' in i.filename and not i.is_dir()]
out = []
for k, i in enumerate(ph):
    b = np.frombuffer(z.read(i), np.uint8); img = cv2.imdecode(b, cv2.IMREAD_REDUCED_COLOR_4)
    if img is None: out.append(dict(f=i.filename, err='decode')); continue
    t = th(img); best = None
    for tf, tt in (('same', t), ('hflip', t[:, ::-1]), ('vflip', t[::-1]), ('rot180', t[::-1, ::-1])):
        v = tt.ravel() / np.linalg.norm(tt); s = IT @ v; o = np.argsort(-s)[:2]
        if best is None or s[o[0]] > best['s']: best = dict(s=float(s[o[0]]), m=names[o[0]], s2=float(s[o[1]]), m2=names[o[1]], tf=tf)
    out.append(dict(f=i.filename, **best))
    if k % 500 == 0: print(k, out[-1], flush=True)
json.dump(out, open('study/v15_scans/link_photos.json', 'w'))
S = np.array([o['s'] for o in out if 's' in o]); print('scores pct >0.95', round(float((S > 0.95).mean() * 100), 1), 'median', round(float(np.median(S)), 3))
print('transforms', collections.Counter(o.get('tf') for o in out))
