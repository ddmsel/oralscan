# Figure 1 with the fine-tuned model: anatomy occlusion maps for patients 798 and 277 (v2), both lateral photographs.
# Scoring exactly as in study/v20_relabel/relabel.py (fine-tuned DINOv2 anatomy + shade, per-photo negative-control SD units).
# Each 32-px window of a tooth crop (stride 16) is greyed out and the drop in the tooth's anatomy score is spread over it.
import os, json, struct, collections, pickle, numpy as np, cv2, torch, timm
os.environ['HF_HUB_OFFLINE'] = '1'; DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
W = 'study/v17_ft/'; IDX = [tuple(x) for x in json.load(open(W + 'crops_index.json'))['idx']]
M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}
d = np.load('study/v14_v2/D/side_emb.npz'); ZS = {(int(p), str(v), int(f)): z for p, v, f, z in zip(d['patient'], d['view'], d['fdi'], d['z'])}
SW = {1: 2, 2: 1, 3: 4, 4: 3}; con = lambda f: SW[f // 10] * 10 + f % 10
by = collections.defaultdict(dict)
for i, (p, v, f) in enumerate(IDX): by[(p, v)][f] = i
pts = sorted({p for p, v, f in IDX}); rng = np.random.default_rng(0); perm = dict(zip(pts, rng.permutation(pts)))
E = np.load(W + 'emb_ft.npy').astype(np.float32); ME = collections.defaultdict(list)
for (p, v), D in by.items():
    if v != 'Center':
        for f, i in D.items(): ME[(v, f)].append(i)
ME = {k: E[v].mean(0) for k, v in ME.items()}
def rows_(p, v, ref):
    F = by.get((ref, 'Center'), {}); out = []
    for f, i in by.get((p, v), {}).items():
        g = con(f)
        if f in F and g in F:
            an = float((E[i] - ME[(v, f)]) @ (E[F[f]] - E[F[g]])); sh = 0.0
            zi, za, zb = ZS.get((M.get(p), v, f)), ZS.get((M.get(ref), 'Center', f)), ZS.get((M.get(ref), 'Center', g))
            if zi is not None and za is not None and zb is not None: sh = float(zi @ (za - zb))
            out.append((f, an, sh))
    return out
R = {(p, v): rows_(p, v, p) for p in pts for v in ('Left', 'Right')}; NR = [rows_(p, v, int(perm[p])) for p in pts for v in ('Left', 'Right') if perm[p] != p]
sa = np.std([sum(x[1] for x in r) for r in R.values() if r]); ss = np.std([sum(x[2] for x in r) for r in R.values() if r])
ns = np.array([sum(x[1] / sa + x[2] / ss for x in r) for r in NR if r]).std()
m = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224)
sd = torch.load(W + 'best_blocks.pt', map_location='cpu'); print('load', m.load_state_dict(sd, strict=False).unexpected_keys); m = m.eval().to(DEV)
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225]); GREY = np.array([104, 116, 124], np.uint8)
@torch.no_grad()
def emb(px):
    x = torch.tensor((np.asarray(px) / 255.0 - MEAN) / STD, dtype=torch.float32).permute(0, 3, 1, 2).to(DEV)
    return torch.nn.functional.normalize(m(x) + m(torch.flip(x, dims=[3])), dim=1).cpu().numpy()
SH = 'iop_v2/shadow/IOP-Compass'; IM = 'iop_v2/out/full'
def teeth(p, v):
    js = json.load(open(f'{SH}/Patient_{p}/IOP_{v}_{p}.json'))['teeth']; img = cv2.imread(f'{IM}/IOP-Compass__Patient_{p}__IOP_{v}_{p}.jpg')
    Wd, H = struct.unpack('>II', open(f'{SH}/Patient_{p}/IOP_{v}_{p}.png', 'rb').read(24)[16:24]); s = img.shape[1] / Wd; out = {}
    for t in js:
        f = int(t['FDI_NUM'])
        if f % 10 > 5 or f // 10 not in (1, 2, 3, 4): continue
        msk = np.zeros(img.shape[:2], np.uint8)
        for c in t['contours']: cv2.fillPoly(msk, [np.round(np.array(c, float).reshape(-1, 2) * s).astype(np.int32)], 1)
        if msk.sum() < 150: continue
        ys, xs = np.nonzero(msk); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = img[y0:y1, x0:x1].copy(); mk = msk[y0:y1, x0:x1]; crop[mk == 0] = (124, 116, 104)
        h, w = crop.shape[:2]; S = max(h, w); oy, ox = (S - h) // 2, (S - w) // 2
        pad = np.full((S, S, 3), (124, 116, 104), np.uint8); pm = np.zeros((S, S), np.uint8); pad[oy:oy + h, ox:ox + w] = crop; pm[oy:oy + h, ox:ox + w] = mk
        out[f] = dict(px=cv2.resize(pad, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy(), m=cv2.resize(pm, (224, 224), interpolation=cv2.INTER_NEAREST), box=(y0, x0, h, w, S, oy, ox))
    return out
OUT = {}; WIN, STR = 32, 16
for p in (798, 277):
    for v in ('Left', 'Right'):
        F = by[(p, 'Center')]; T = teeth(p, v); rows = {f: (an, sh) for f, an, sh in R[(p, v)]}
        z = sum(an / sa + sh / ss for an, sh in rows.values()) / ns; OUT[(p, v, 'z')] = z; print(p, v, 'photo z (as released +)', round(z, 2), flush=True)
        for f, t in T.items():
            if f not in rows: continue
            dF = E[F[f]] - E[F[con(f)]]; sc = lambda e: float((e - ME[(v, f)]) @ dF) / sa / ns
            e0 = emb([t['px']])[0]; base = sc(e0); chk = float(e0 @ E[by[(p, v)][f]])
            B, pos = [], []
            for y in range(0, 224 - WIN + 1, STR):
                for x in range(0, 224 - WIN + 1, STR):
                    if t['m'][y:y + WIN, x:x + WIN].sum() < 20: continue
                    q = t['px'].copy(); r_ = q[y:y + WIN, x:x + WIN]; mm = t['m'][y:y + WIN, x:x + WIN] > 0; r_[mm] = GREY; B.append(q); pos.append((y, x))
            es = np.concatenate([emb(B[i:i + 64]) for i in range(0, len(B), 64)]) if B else np.zeros((0, 768))
            Hm = np.zeros((224, 224)); N = np.zeros((224, 224))
            for (y, x), e in zip(pos, es): Hm[y:y + WIN, x:x + WIN] += base - sc(e); N[y:y + WIN, x:x + WIN] += 1
            Hm = np.where(N > 0, Hm / np.maximum(N, 1), 0) * (t['m'] > 0)
            OUT[(p, v, f)] = dict(H=Hm.astype(np.float32), m=t['m'], box=t['box'], anat=base, shade=rows[f][1] / ss / ns, anat_store=rows[f][0] / sa / ns, cos_check=chk)
            print(p, v, f, 'anat %.3f (stored %.3f) shade %.3f cos %.4f' % (base, rows[f][0] / sa / ns, rows[f][1] / ss / ns, chk), flush=True)
pickle.dump(OUT, open('study/v24_fig/occl_ft.pkl', 'wb')); print('DONE')
