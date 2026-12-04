# Segment every Bite2Text scan with the CUDA-free ToothGroupNetwork. Upper jaws are rotated 180 deg about y (x->-x, z->-z),
# a proper rotation (no mirroring), to face like the lower jaws as the model expects; labels map back vertex by vertex.
# v2: every scan is first rotated into the Teeth3DS frame from its own geometry (occl3d.frame: x patient left, y posterior,
# z superior; a proper rotation, det +1, never a mirror), because Bite2Text scans come in several orientations.
# Output per case: seg2/<case>.npz with merged vertices (original scan frame, float16) and FDI label per vertex.
import os, sys, time, zipfile, json, numpy as np
sys.path.insert(0, os.path.expanduser('~/Documents/OralScan/ext/tgn_pkg')); os.chdir(os.path.expanduser('~/Documents/OralScan/ext/tgn_pkg'))
import run_tgn as R
sys.path.insert(0, os.path.expanduser('~/Documents/OralScan/work/study/v15_scans')); from occl3d import frame
from inference_pipelines.inference_pipeline_maker import make_inference_pipeline
W = os.path.expanduser('~/Documents/OralScan/work/study/v15_scans/'); os.makedirs(W + 'seg2', exist_ok=True)
Z = zipfile.ZipFile(os.path.expanduser('~/Downloads/Bite2Text.zip'))
pipe = make_inference_pipeline('tgnet', ['ckpts/tgnet_fps.h5', 'ckpts/tgnet_bdl.h5'])
cases = sys.argv[1:] or sorted({i.filename.split('/')[0] for i in Z.infolist() if i.filename.endswith('ios_upper.stl')})
order = W + 'lt_order.txt'
if not sys.argv[1:] and os.path.exists(order):
    first = [c for c in open(order).read().split() if c in set(cases)]; cases = first + [c for c in cases if c not in set(first)]
t0 = time.time(); k_done = 0
for k, c in enumerate(cases):
    if os.path.exists(W + f'seg2/{c}.npz') and os.path.getsize(W + f'seg2/{c}.npz') > 0: continue
    if int(os.environ.get('MAXN', 0)) and k_done >= int(os.environ['MAXN']): break
    k_done += 1
    out = {}
    try:
        MS = {}
        for jaw in ('upper', 'lower'):
            b = Z.read(f'{c}/ios/ios_{jaw}.stl'); n = int.from_bytes(b[80:84], 'little')
            a = np.frombuffer(b, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)['v']
            MS[jaw] = R.mesh_from_tris(a)
        Rr, Aa, Ss = frame(MS['upper'].vertices[::5], MS['lower'].vertices[::5]); Q = np.stack([-Rr, -Aa, Ss], 1)   # columns
        assert np.linalg.det(Q) > 0.99; o = MS['lower'].vertices.mean(0); out['rot'] = Q; out['origin'] = o
        for jaw in ('upper', 'lower'):
            m = MS[jaw]; V = m.vertices.copy(); X = (m.vertices - o) @ Q
            if jaw == 'upper': X = X * [-1, 1, -1]
            m = R._Mesh(X, m.faces)
            r = pipe(m); sem = np.asarray(r['sem']).reshape(-1).astype(np.int16)
            if jaw == 'lower': sem[sem > 0] += 20
            out[f'{jaw}_v'] = V.astype(np.float16); out[f'{jaw}_lab'] = sem
        np.savez_compressed(W + f'seg2/{c}.npz', **out)
    except Exception as e:
        open(W + 'seg2/errors.txt', 'a').write(f'{c} {e!r}\n')
    print(k, c, round(time.time() - t0), 's', flush=True)
print('DONE')
