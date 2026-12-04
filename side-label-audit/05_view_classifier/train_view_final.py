# Copy of v16_viewcls/train_view.py trained on the final (rerun) labels for release; outputs to study/v27_overnight/viewcls_corrected.
# Five-view classifier, IOP-Compass recipe C1 (ImageNet ResNet18, 256 px, AdamW 1e-4, wd 1e-5, cosine, 40 epochs,
# early stop 8, clinically plausible augmentation; horizontal flip p 0.5 WITH left<->right label swap).
# LABELS=released : as distributed (replicates their model). LABELS=corrected : lateral labels from our per-photo label
# file (swapped -> exchanged, correct as is -> kept, unknown -> excluded from all splits).
# Split: their scheme (seed 42, 200 val, 100 test patients), applied to the 994 v2 patients; the same split for both runs.
# Evaluation on the test patients against the CORRECTED labels (and the released ones), plus a mirror test.
import os, sys, json, csv, random, hashlib, numpy as np, torch, torchvision
from PIL import Image, ImageFilter
from torchvision import transforms as T
LAB = os.environ.get('LABELS', 'corrected'); DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
IM = 'iop_v2/out/full'; OUT = f'study/v27_overnight/viewcls_{LAB}'; os.makedirs(OUT, exist_ok=True)
CLS = ['frontal', 'left_buccal', 'right_buccal', 'upper_occlusal', 'lower_occlusal']; VM = {'Center': 0, 'Left': 1, 'Right': 2, 'Upper': 3, 'Down': 4}; FLIP = [0, 2, 1, 3, 4]
L = {(int(r['patient_v2']), r['released_label']): r['label'] for r in csv.DictReader(open(os.environ.get('LABELFILE', 'study/v20_relabel/iop_compass_v2_side_labels_r2.csv')))}
pts = sorted({p for p, _ in L}); rng = random.Random(42); order = pts[:]; rng.shuffle(order)
test = set(order[-100:]); val = set(order[-300:-100]); split = {p: 'test' if p in test else 'val' if p in val else 'train' for p in pts}
json.dump({str(p): s for p, s in split.items()}, open(OUT + '/split.json', 'w'))
def items(which):
    out = []
    for p in pts:
        if split[p] != which: continue
        for v, y in VM.items():
            yc = y
            if v in ('Left', 'Right'):
                lab = L.get((p, v))
                if lab == 'unknown': yc = None
                elif lab == 'swapped': yc = 2 if v == 'Left' else 1
            yr = y
            out.append((f'{IM}/IOP-Compass__Patient_{p}__IOP_{v}_{p}.jpg', yr, yc, p, v))
    return out
TR, VA, TE = items('train'), items('val'), items('test')
pick = (lambda it: it[2]) if LAB == 'corrected' else (lambda it: it[1])
TRn = [it for it in TR if pick(it) is not None]; VAn = [it for it in VA if pick(it) is not None]
norm = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
aug = T.Compose([T.RandomAffine(20, translate=(0.1, 0.1), scale=(0.9, 1.1)), T.ColorJitter(0.25, 0.25, 0.25, 0.03)])
cache = {}
def load(path):
    if path not in cache: cache[path] = Image.open(path).convert('RGB').resize((256, 256), Image.BILINEAR)
    return cache[path]
class DS(torch.utils.data.Dataset):
    def __init__(s, it, train): s.it, s.train = it, train
    def __len__(s): return len(s.it)
    def __getitem__(s, i):
        path, yr, yc, p, v = s.it[i]; y = pick(s.it[i]); img = load(path)
        if s.train:
            img = aug(img)
            if random.random() < 0.2: img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.0)))
            if random.random() < 0.5: img = img.transpose(Image.FLIP_LEFT_RIGHT); y = FLIP[y]
        x = norm(T.functional.to_tensor(img))
        if s.train and random.random() < 0.2: x = x + 0.02 * torch.randn_like(x)
        return x, y
m = torchvision.models.resnet18(); m.load_state_dict(torch.load('study/v16_viewcls/resnet18-f37072fd.pth')); m.fc = torch.nn.Linear(512, 5); m = m.to(DEV)
opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=1e-5); E = 40; sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, E)
dl = torch.utils.data.DataLoader(DS(TRn, True), batch_size=32, shuffle=True, num_workers=0)
@torch.no_grad()
def predict(it, flip=False):
    m.eval(); P = []
    for i in range(0, len(it), 64):
        xs = []
        for path, *_ in it[i:i + 64]:
            img = load(path); img = img.transpose(Image.FLIP_LEFT_RIGHT) if flip else img; xs.append(norm(T.functional.to_tensor(img)))
        P.append(torch.softmax(m(torch.stack(xs).to(DEV)), 1).cpu().numpy())
    return np.concatenate(P)
best, bad = -1, 0
for ep in range(E):
    m.train()
    for x, y in dl:
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(m(x.to(DEV)), y.to(DEV)); loss.backward(); opt.step()
    sch.step(); pv = predict(VAn); acc = float(np.mean(pv.argmax(1) == np.array([pick(it) for it in VAn])))
    print('epoch', ep, 'val acc', round(acc, 4), flush=True)
    if acc > best: best, bad = acc, 0; torch.save(m.state_dict(), f'{OUT}/best.pt')
    else:
        bad += 1
        if bad >= 8: break
m.load_state_dict(torch.load(f'{OUT}/best.pt')); np.save(f'{OUT}/test_probs.npy', predict(TE)); np.save(f'{OUT}/test_probs_flipped.npy', predict(TE, flip=True))
json.dump([dict(path=a, released=b, corrected=c, patient=p, view=v) for a, b, c, p, v in TE], open(f'{OUT}/test_items.json', 'w'))
print('DONE best val', best)
