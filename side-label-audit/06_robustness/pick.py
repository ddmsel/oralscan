# Pick the model with the best tune patient accuracy (then photo accuracy) among the fine-tuned runs, on tune results only.
import json, os, glob
R = {}
for f in glob.glob('study/v27_overnight/res_*_tune.json'):
    d = json.load(open(f)); k = [x for x in d if 'anatomy+shade' in x][0]; R[k.split(' |')[0]] = d[k]['tune']
R['ft_v1 (current paper)'] = json.load(open('study/v17_ft/results.json'))['fine-tuned DINOv2 | anatomy+shade']['tune']
best = max(R, key=lambda k: (R[k]['patient_acc'], R[k]['photo_acc']))
EMB = {'ft_v1 (current paper)': 'study/v17_ft/emb_ft.npy'}
for k in R:
    if k not in EMB: EMB[k] = f'study/v27_overnight/{k}/emb_ft.npy'
json.dump(dict(tune=R, best=best, emb=EMB[best]), open('study/v27_overnight/pick.json', 'w'), indent=1); print(json.dumps(R, indent=1)); print('BEST', best)
open('study/v27_overnight/best_emb.txt', 'w').write(EMB[best])
