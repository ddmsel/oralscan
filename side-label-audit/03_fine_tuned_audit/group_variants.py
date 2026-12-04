# Tooth-GROUP channel. For each side of the frontal photo and for each lateral photo: windows of three neighbouring tooth
# types (k-1, k, k+1 for k = 2..5), upper and lower teeth together, cropped as the bounding box of their masks with a 10%
# margin and NOT masked (spacing, steps, rotation, crowding and the bite stay visible). Lateral photos: the largest tooth
# of each type (the visible side; quadrant digits never used). Flip-invariant DINOv2 ViT-B/14 CLS (normalize(f(x)+f(flip x))).
# Score per lateral photo = sum_k (e_lat_k - mean over lateral photos of the same view, k) . (e_frontalRIGHT_k - e_frontalLEFT_k);
# > 0 = matches the patient's RIGHT. Negative control: another patient's frontal. Truth: certain labels.
# Then added to the audit (patient level) with a 5-fold patient-CV weight; reported overall and for audit-uncertain patients.
import os, json, csv, struct, collections, numpy as np, cv2, torch, timm
os.environ['HF_HUB_OFFLINE'] = '1'; DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
SH = 'iop_v2/shadow/IOP-Compass'; IM = 'iop_v2/out/full'; MODE = os.environ.get('MODE', 'group3'); W = f'study/v19_groups/{MODE}/'; os.makedirs(W, exist_ok=True)
SPAN = 2 if MODE == 'group5' else 0 if MODE == 'tooth_context' else 1; JAWS = {'group_upper': (1, 2), 'group_lower': (3, 4)}.get(MODE, (1, 2, 3, 4)); MASKED = MODE == 'group_masked'; PATCH = MODE == 'group_patch'
m = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224).eval().to(DEV)
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])
@torch.no_grad()
def emb(crops):
    x = torch.tensor((np.stack(crops) / 255.0 - MEAN) / STD, dtype=torch.float32).permute(0, 3, 1, 2).to(DEV)
    if PATCH:   # flip-symmetric patch tokens (16 x 16 grid), each normalized
        a = m.forward_features(x)[:, 1:]; b = m.forward_features(torch.flip(x, dims=[3]))[:, 1:]
        a = a.reshape(-1, 16, 16, 768); b = torch.flip(b.reshape(-1, 16, 16, 768), dims=[2]); t = (a + b).permute(0, 3, 1, 2); t = torch.nn.functional.avg_pool2d(t, 2).permute(0, 2, 3, 1).reshape(-1, 64, 768); t = torch.nn.functional.normalize(t, dim=2)   # 8 x 8 pooled tokens to fit in memory
        return t.half().cpu().numpy()
    e = m(x) + m(torch.flip(x, dims=[3])); return torch.nn.functional.normalize(e, dim=1).cpu().numpy()
TRUE = {}
for r in csv.DictReader(open('study/v15_scans/iop_compass_v2_side_labels.csv')):
    p = int(r['patient_v2']); v = r['released_label']
    TRUE[(p, v)] = ('right' if v == 'Left' else 'left') if r['label'] == 'swapped' else (v.lower() if r['label'] == 'correct as is' else None)
pts = sorted({p for p, _ in TRUE})
def windows(p, v):
    js = json.load(open(f'{SH}/Patient_{p}/IOP_{v}_{p}.json'))['teeth']; img = cv2.imread(f'{IM}/IOP-Compass__Patient_{p}__IOP_{v}_{p}.jpg')
    if img is None: return {}
    Wo = struct.unpack('>II', open(f'{SH}/Patient_{p}/IOP_{v}_{p}.png', 'rb').read(24)[16:24])[0]; s = img.shape[1] / Wo
    T = collections.defaultdict(list)
    for t in js:
        f = int(t['FDI_NUM']); q = f // 10
        if q not in JAWS or not 1 <= f % 10 <= 6: continue
        side = ('R' if q in (1, 4) else 'L') if v == 'Center' else 'X'
        T[(side, f % 10)].append((t['pixel_area'], [t['x_min'] * s, t['y_min'] * s, t['x_max'] * s, t['y_max'] * s], [np.round(np.array(c, float).reshape(-1, 2) * s).astype(np.int32) for c in (t['contours'] if isinstance(t.get('contours'), list) else [])]))
    out = {}
    for side in (('R', 'L') if v == 'Center' else ('X',)):
        for k in (2, 3, 4, 5):
            boxes = []
            polys = []
            for kk in range(k - SPAN, k + SPAN + 1):
                g = sorted(T.get((side, kk), []), key=lambda x: -x[0])[:(2 if len(JAWS) == 4 else 1)]   # largest tooth of that type per jaw
                boxes += [b for _, b, _ in g]; polys += [pp for _, _, ps in g for pp in ps]
            if len(boxes) < (1 if SPAN == 0 else 2 if len(JAWS) == 2 else 3): continue
            b = np.array(boxes); x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max(); fm = 0.35 if SPAN == 0 else 0.1; mx, my = fm * (x1 - x0), fm * (y1 - y0)
            x0, y0, x1, y1 = int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(img.shape[1], x1 + mx)), int(min(img.shape[0], y1 + my))
            crop = img[y0:y1, x0:x1].copy()
            if MASKED:
                mk = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(mk, polys, 1); mk = cv2.dilate(mk, np.ones((9, 9), np.uint8))[y0:y1, x0:x1]; crop[mk == 0] = (124, 116, 104)
            h, w = crop.shape[:2]; S = max(h, w); pad = np.full((S, S, 3), (124, 116, 104), np.uint8)
            pad[(S - h) // 2:(S - h) // 2 + h, (S - w) // 2:(S - w) // 2 + w] = crop
            out[(side, k)] = cv2.resize(pad, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    return out
E = {}
for i, p in enumerate(pts):
    for v in ('Center', 'Left', 'Right'):
        try: wd = windows(p, v)
        except FileNotFoundError: continue
        if wd:
            ks = list(wd); es = emb([wd[k] for k in ks])
            for k, e in zip(ks, es): E[(p, v) + k] = e
    if i % 100 == 0: print('embedded', i, flush=True)
MU = collections.defaultdict(list)
if not PATCH:
    for (p, v, side, k), e in E.items():
        if v != 'Center': MU[(v, k)].append(e)
MU = {k: np.mean(x, 0) for k, x in MU.items()}
def score(p, v, ref):
    s = 0.0; n = 0
    for k in (2, 3, 4, 5):
        a, R_, L_ = E.get((p, v, 'X', k)), E.get((ref, 'Center', 'R', k)), E.get((ref, 'Center', 'L', k))
        if a is not None and R_ is not None and L_ is not None:
            if PATCH:
                a32, r32, l32 = a.astype(np.float32), R_.astype(np.float32), L_.astype(np.float32)
                s += float((a32 @ r32.T).max(1).mean() - (a32 @ l32.T).max(1).mean())
            else: s += float((a - MU[(v, k)]) @ (R_ - L_))
            n += 1
    return s if n else None
rng = np.random.default_rng(0); ctrl = dict(zip(pts, rng.permutation(pts)))
SC = {p: (score(p, 'Left', p), score(p, 'Right', p)) for p in pts}; CC = {p: (score(p, 'Left', int(ctrl[p])), score(p, 'Right', int(ctrl[p]))) for p in pts if ctrl[p] != p}
ph = [((s > 0) == (TRUE[(p, v)] == 'right')) for p, (sL, sR) in SC.items() for v, s in (('Left', sL), ('Right', sR)) if s is not None and TRUE.get((p, v))]
pa = [(((sL - sR) > 0) == (TRUE[(p, 'Left')] == 'right')) for p, (sL, sR) in SC.items() if sL is not None and sR is not None and TRUE.get((p, 'Left'))]
ca = [(((sL - sR) > 0) == (TRUE[(p, 'Left')] == 'right')) for p, (sL, sR) in CC.items() if sL is not None and sR is not None and TRUE.get((p, 'Left'))]
RES = dict(photos=len(ph), photo_acc=round(100 * float(np.mean(ph)), 1), patients=len(pa), patient_acc=round(100 * float(np.mean(pa)), 1), control_patient_acc=round(100 * float(np.mean(ca)), 1))
print('group channel alone', RES, flush=True)
# add to the audit
AU = {int(k): v for k, v in json.load(open('study/v14_v2/v3/audit_v3_results.json'))['patients'].items()}
P = [p for p in pts if p in AU and TRUE.get((p, 'Left')) and SC[p][0] is not None and SC[p][1] is not None]
A = np.array([AU[p]['toward_reversal'] for p in P]); y = np.array([1 if TRUE[(p, 'Left')] == 'right' else -1 for p in P])
X = np.array([SC[p][0] - SC[p][1] for p in P]); X = X / X.std(); fold = {p: i % 5 for i, p in enumerate(np.random.default_rng(3).permutation(P))}; fo = np.array([fold[p] for p in P])
wts = np.where(y > 0, 1.0, (y > 0).sum() / max((y < 0).sum(), 1)); comb = np.zeros(len(P)); grid = np.arange(0, 3.01, 0.1); ws = []
for k in range(5):
    tr = fo != k; acc = [np.sum(wts[tr] * (np.sign(A[tr] + w * X[tr]) == y[tr])) for w in grid]; w = grid[int(np.argmax(acc))]; ws.append(round(float(w), 1)); comb[~tr] = A[~tr] + w * X[~tr]
unc = np.array([AU[p]['category'] == 'uncertain' for p in P])
RES['audit_alone'] = dict(all=round(100 * float(np.mean(np.sign(A) == y)), 2), uncertain=round(100 * float(np.mean(np.sign(A[unc]) == y[unc])), 1))
RES['audit_plus_groups'] = dict(all=round(100 * float(np.mean(np.sign(comb) == y)), 2), uncertain=round(100 * float(np.mean(np.sign(comb[unc]) == y[unc])), 1), cv_weights=ws, n_uncertain=int(unc.sum()))
print(json.dumps(RES, indent=1)); json.dump(RES, open(W + 'results.json', 'w'), indent=1)
json.dump({str(p): v for p, v in SC.items()}, open(W + 'group_scores.json', 'w'))
