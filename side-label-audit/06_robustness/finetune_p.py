# Parameterised copy of v17_ft/finetune.py for the overnight runs: LABELFILE (certain labels), OUT (output dir),
# NBLK (number of final blocks trained), EPOCHS. Crops and base embeddings are read from study/v17_ft/.
# Step 2: fine-tune the last two blocks of DINOv2 ViT-B/14 on certain labels only (swapped with P(as released) < 1%,
# or correct as is; unknowns and AI review calls excluded). Embedding = normalize(f(x) + f(flip x)) as in the audit, so
# image orientation cannot be learned. Objective per lateral tooth: cos(lat, frontal same type on the TRUE side) minus
# cos(lat, frontal same type on the other side) > 0 (softplus, temperature 20). Split = study/v15_scans/matcher_split.json
# (train / tune / test by patient). Checkpoint chosen on tune; then embeddings for all crops are written for step 3.
import os, json, csv, random, collections, numpy as np, torch, timm
os.environ['HF_HUB_OFFLINE'] = '1'; DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'; W = 'study/v17_ft/'; OUT = os.environ['OUT']; NBLK = int(os.environ.get('NBLK', '2')); EPOCHS = int(os.environ.get('EPOCHS', '4')); os.makedirs(OUT, exist_ok=True)
I = json.load(open(W + 'crops_index.json')); N = I['n']; IDX = [tuple(x) for x in I['idx']]; CR = np.load(W + 'crops.npy', mmap_mode='r')
split = {int(k): v for k, v in json.load(open('study/v15_scans/matcher_split.json')).items()}
TRUE = {}
for r in csv.DictReader(open(os.environ['LABELFILE'])):
    if r['label'] == 'swapped': TRUE[(int(r['patient_v2']), r['released_label'])] = 'right' if r['released_label'] == 'Left' else 'left'
    elif r['label'] == 'correct as is': TRUE[(int(r['patient_v2']), r['released_label'])] = r['released_label'].lower()
by = collections.defaultdict(dict)
for i, (p, v, f) in enumerate(IDX): by[(p, v)][f] = i
Q = {('U', 'right'): 1, ('U', 'left'): 2, ('L', 'right'): 4, ('L', 'left'): 3}
def triples(p, v):
    side = TRUE.get((p, v)); F = by.get((p, 'Center'), {}); out = []
    if side is None: return out
    other = 'left' if side == 'right' else 'right'
    for f, i in by.get((p, v), {}).items():
        jaw = 'U' if f // 10 in (1, 2) else 'L'; t = f % 10; a = F.get(Q[(jaw, side)] * 10 + t); b = F.get(Q[(jaw, other)] * 10 + t)
        if a is not None and b is not None: out.append((i, a, b))
    return out
photos = {s: [(p, v) for (p, v) in TRUE if split.get(p) == s and triples(p, v)] for s in ('train', 'tune', 'test')}
print({k: len(v) for k, v in photos.items()}, flush=True)
m = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224).to(DEV)
for prm in m.parameters(): prm.requires_grad = False
train_mods = list(m.blocks[-NBLK:]) + [m.norm]
for mod in train_mods:
    for prm in mod.parameters(): prm.requires_grad = True
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
def enc(ids, grad):
    x = torch.tensor(np.stack([CR[i] for i in ids]), device=DEV).permute(0, 3, 1, 2).float() / 255; x = (x - MEAN) / STD
    x = torch.cat([x, torch.flip(x, dims=[3])])
    with torch.no_grad():
        h = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(x))))
        for b in m.blocks[:-NBLK]: h = b(h)
    with torch.set_grad_enabled(grad):
        for b in m.blocks[-NBLK:]: h = b(h)
        e = m.forward_head(m.norm(h)); n = len(ids); e = e[:n] + e[n:]
        return torch.nn.functional.normalize(e, dim=1)
def batch_loss(ph, grad):
    T = [t for pv in ph for t in triples(*pv)]; ids = sorted({j for t in T for j in t}); pos = {j: k for k, j in enumerate(ids)}
    E = enc(ids, grad); a = E[[pos[t[0]] for t in T]]; s = (a * E[[pos[t[1]] for t in T]]).sum(1) - (a * E[[pos[t[2]] for t in T]]).sum(1)
    return torch.nn.functional.softplus(-20 * s).mean(), s.detach()
@torch.no_grad()
def tune_eval():
    m.eval(); acc_t, acc_p = [], []
    for k in range(0, len(photos['tune']), 6):
        ph = photos['tune'][k:k + 6]
        for pv in ph:
            _, s = batch_loss([pv], False); acc_t += (s > 0).tolist(); acc_p.append(float(s.sum() > 0))
    return float(np.mean(acc_t)), float(np.mean(acc_p))
def all_emb(path):
    m.eval(); EMB = np.zeros((N, 768), np.float16)
    with torch.no_grad():
        for k in range(0, N, 64): EMB[k:k + 64] = enc(list(range(k, min(N, k + 64))), False).cpu().numpy()
    np.save(path, EMB)
pass
opt = torch.optim.AdamW([p for mod in train_mods for p in mod.parameters()], lr=1e-5, weight_decay=0.05)
base = tune_eval(); print('tune before fine-tuning: tooth acc %.4f photo acc %.4f' % base, flush=True)
best = base[1]; torch.save({k: v.cpu() for k, v in m.state_dict().items() if any(k.startswith(x) for x in tuple(f'blocks.{i}' for i in range(12 - NBLK, 12)) + ('norm.',))}, OUT + 'best_blocks.pt')
step = 0
for ep in range(EPOCHS):
    random.shuffle(photos['train']); m.train()
    for k in range(0, len(photos['train']), 4):
        loss, _ = batch_loss(photos['train'][k:k + 4], True); opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 50 == 0: print('step', step, 'loss %.4f' % loss.item(), flush=True)
    r = tune_eval(); print('epoch', ep, 'tune tooth acc %.4f photo acc %.4f' % r, flush=True)
    if r[1] > best: best = r[1]; torch.save({k: v.cpu() for k, v in m.state_dict().items() if any(k.startswith(x) for x in tuple(f'blocks.{i}' for i in range(12 - NBLK, 12)) + ('norm.',))}, OUT + 'best_blocks.pt')
print('best tune photo acc', best, flush=True)
sd = torch.load(OUT + 'best_blocks.pt'); m.load_state_dict(sd, strict=False); m.eval()
all_emb(OUT + 'emb_ft.npy'); print('DONE', flush=True)
