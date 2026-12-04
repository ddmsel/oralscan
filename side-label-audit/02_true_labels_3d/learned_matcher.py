# Learned side matcher (photo inputs only), trained on the scan-backed labels.
# Per lateral photo x = sum over its teeth of (lateral tooth feature - pooled lateral mean for that jaw/type) * (frontal
# same-type tooth on the patient's RIGHT - on the LEFT), elementwise; features = flip-invariant DINOv2 embedding (768) +
# per-photo standardized shade (6). Target y = +1 if the photo truly shows the patient's right. The audit is the same
# score with all weights 1 (sum of x). Lateral FDI digits are used only for jaw and tooth type, never for side.
# Patient split fixed once (seed 2026): train 70 / tune 15 / test 15; the test set is scored once at the end.
import json, csv, collections, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
d = np.load('study/v14_v2/D/side_emb.npz'); P, V, Fd = d['patient'], d['view'], d['fdi']; E = d['e'].astype(np.float32); Z = d['z'].astype(np.float32)
X_all = np.concatenate([E, Z], 1)
M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}; V2 = {v: k for k, v in M.items()}
Y = {}
for r in csv.DictReader(open('study/v15_scans/iop_compass_v2_side_labels.csv')):
    if r['label'] in ('swapped', 'correct as is'):
        shows_right = (r['released_label'] == 'Right') == (r['label'] == 'correct as is')
        Y[(M[int(r['patient_v2'])], r['released_label'])] = 1 if shows_right else 0
idx = collections.defaultdict(dict)
for i in range(len(P)): idx[(int(P[i]), str(V[i]))][int(Fd[i])] = i
lat = (V == 'Left') | (V == 'Right'); key = lambda f: ('U' if f // 10 in (1, 2) else 'L', f % 10)
MU = {}
for k in {key(int(f)) for f in Fd[lat]}:
    s = lat & np.array([key(int(f)) == k for f in Fd]); MU[k] = X_all[s].mean(0)
def feat(p, v):
    F = idx.get((p, 'Center'), {}); L = idx.get((p, v), {}); x = np.zeros(X_all.shape[1], np.float32); n = 0
    for f, i in L.items():
        jaw, t = key(f)
        if t > 5: continue
        qr, ql = (1, 2) if jaw == 'U' else (4, 3)
        a, b = F.get(qr * 10 + t), F.get(ql * 10 + t)
        if a is None or b is None: continue
        x += (X_all[i] - MU[(jaw, t)]) * (X_all[a] - X_all[b]); n += 1
    return x, n
rows = [(p, v) for (p, v) in Y]; pts = sorted({p for p, _ in rows}); rng = np.random.default_rng(2026); perm = rng.permutation(pts)
n = len(pts); split = {p: ('train' if i < 0.7 * n else 'tune' if i < 0.85 * n else 'test') for i, p in enumerate(perm)}
json.dump({str(V2.get(p, p)): s for p, s in split.items()}, open('study/v15_scans/matcher_split.json', 'w'))
XS, YS, G, K = [], [], [], []
for p, v in rows:
    x, m = feat(p, v)
    if m == 0: continue
    XS.append(x); YS.append(Y[(p, v)]); G.append(split[p]); K.append((p, v))
XS = np.array(XS); YS = np.array(YS); G = np.array(G)
sc = XS[G == 'train'].std(0) + 1e-6; Xn = XS / sc
def pat_acc(score, sel):
    D = collections.defaultdict(dict)
    for k, s, y, g in zip(K, score, YS, G):
        if g == sel: D[k[0]][k[1]] = (s, y)
    ok = []
    for p, dd in D.items():
        if len(dd) == 2:
            s = dd['Right'][0] - dd['Left'][0]; ok.append((s > 0) == (dd['Right'][1] == 1))   # joint decision: which file is the right side
    return round(100 * float(np.mean(ok)), 2), len(ok)
def report(name, score, sel):
    m = G == sel; acc = 100 * float(np.mean((score[m] > 0) == (YS[m] == 1))); auc = roc_auc_score(YS[m], score[m])
    pa, npat = pat_acc(score, sel); return dict(model=name, set=sel, photos=int(m.sum()), photo_acc=round(acc, 2), auc=round(float(auc), 4), patient_acc=pa, patients=npat)
OUT = []
audit = XS.sum(1)   # all weights 1 (shade and embedding on raw scale), the audit's form
for sel in ('tune',): OUT.append(report('audit form (weights 1)', audit, sel))
best = None
for C in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1):
    lr = LogisticRegression(C=C, max_iter=3000).fit(Xn[G == 'train'], YS[G == 'train'])
    r = report(f'learned C={C}', lr.decision_function(Xn), 'tune'); OUT.append(r)
    if best is None or r['auc'] > best[0]['auc']: best = (r, lr, C)
print(json.dumps(OUT, indent=0))
# final: refit on train+tune at the chosen C, score the test set once
m = G != 'test'; lr = LogisticRegression(C=best[2], max_iter=3000).fit(Xn[m], YS[m])
FINAL = [report('audit form (weights 1)', audit, 'test'), report(f'learned C={best[2]}', lr.decision_function(Xn), 'test')]
print('TEST (touched once):', json.dumps(FINAL, indent=0))
json.dump(dict(tune=OUT, test=FINAL, n_train=int((G == 'train').sum()), n_tune=int((G == 'tune').sum()), n_test=int((G == 'test').sum())), open('study/v15_scans/learned_matcher.json', 'w'), indent=1)
np.save('study/v15_scans/learned_matcher_w.npy', np.r_[lr.coef_.ravel() / sc, lr.intercept_])
