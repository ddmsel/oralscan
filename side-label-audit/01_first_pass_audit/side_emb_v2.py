# Lateral side audit: for every lateral photo, do its x1-x5 teeth look more like the frontal photo's
# teeth with the SAME FDI number (labels as released) or the CONTRALATERAL number (labels side-swapped)?
# Flip-invariant DINOv2 embeddings of masked tooth crops + per-photo normalised Lab colour.
import os, sys, json, glob, struct
os.environ['HF_HUB_OFFLINE'] = '1'  # v2 copy of iop/side_emb.py (paths only changed)
import numpy as np, cv2, torch, timm
SH = 'iop_v2/shadow/IOP-Compass'; IM = 'iop_v2/out/full'; OUT = sys.argv[1] if len(sys.argv) > 1 else 'study/v13/side_emb.npz'
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
m = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224).eval().to(dev)
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])
SW = {1: 2, 2: 1, 3: 4, 4: 3}
def osize(p, v):
    return struct.unpack('>II', open(f'{SH}/Patient_{p}/IOP_{v}_{p}.png', 'rb').read(24)[16:24])
def teeth(p, v):
    js = json.load(open(f'{SH}/Patient_{p}/IOP_{v}_{p}.json'))['teeth']
    img = cv2.imread(f'{IM}/IOP-Compass__Patient_{p}__IOP_{v}_{p}.jpg')
    if img is None: return {}
    W, H = osize(p, v); s = img.shape[1] / W
    out = {}
    for t in js:
        f = int(t['FDI_NUM'])
        if f % 10 > 5: continue
        msk = np.zeros(img.shape[:2], np.uint8)
        for c in t['contours']:
            cv2.fillPoly(msk, [np.round(np.array(c, float).reshape(-1, 2) * s).astype(np.int32)], 1)
        if msk.sum() < 150: continue
        ys, xs = np.nonzero(msk); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = img[y0:y1, x0:x1].copy(); mk = msk[y0:y1, x0:x1]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)[mk.reshape(-1) > 0].astype(float)
        crop[mk == 0] = (124, 116, 104)  # ImageNet mean grey (BGR)
        h, w = crop.shape[:2]; S = max(h, w); pad = np.full((S, S, 3), (124, 116, 104), np.uint8)
        pad[(S - h) // 2:(S - h) // 2 + h, (S - w) // 2:(S - w) // 2 + w] = crop
        pad = cv2.resize(pad, (224, 224), interpolation=cv2.INTER_AREA)
        out[f] = dict(px=pad[:, :, ::-1], lab=np.r_[lab.mean(0), lab.std(0)], area=int(msk.sum()))
    return out
@torch.no_grad()
def embed(tt):
    keys = list(tt)
    if not keys: return
    x = np.stack([tt[k]['px'] for k in keys]) / 255.0; x = (x - MEAN) / STD
    x = torch.tensor(x, dtype=torch.float32).permute(0, 3, 1, 2).to(dev)
    e = m(x) + m(torch.flip(x, dims=[3]))  # flip invariant
    e = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
    labs = np.stack([tt[k]['lab'] for k in keys]); labs = (labs - labs.mean(0)) / (labs.std(0) + 1e-6) if len(keys) > 2 else labs * 0
    for k, v, l in zip(keys, e, labs): tt[k]['e'] = v; tt[k]['z'] = l; del tt[k]['px']
pids = sorted(int(d.split('_')[-1]) for d in glob.glob(f'{SH}/Patient_*'))
P=[];V=[];Fd=[];E=[];Z=[]
for i, p in enumerate(pids):
    for v in ('Center','Left','Right','Upper','Down'):
        T = teeth(p, v); embed(T)
        for f, t in T.items():
            P.append(p); V.append(v); Fd.append(f); E.append(t['e'].astype(np.float16)); Z.append(t['z'])
    if i % 100 == 0: print('done', i, flush=True)
np.savez_compressed(OUT, patient=np.array(P), view=np.array(V), fdi=np.array(Fd), e=np.stack(E), z=np.stack(Z))
print('DONE')
