import json, numpy as np, collections
CLS = ['frontal', 'left_buccal', 'right_buccal', 'upper_occlusal', 'lower_occlusal']; FLIP = [0, 2, 1, 3, 4]; OUT = {}
for run in ('corrected',):
    try: it = json.load(open(f'study/v27_overnight/viewcls_{run}/test_items.json')); P = np.load(f'study/v27_overnight/viewcls_{run}/test_probs.npy'); PF = np.load(f'study/v27_overnight/viewcls_{run}/test_probs_flipped.npy')
    except FileNotFoundError: continue
    pred = P.argmax(1); pf = PF.argmax(1); r = {}
    known = [i for i, x in enumerate(it) if x['corrected'] is not None]; lat = [i for i in known if it[i]['view'] in ('Left', 'Right')]
    r['all views vs corrected'] = round(100 * float(np.mean([pred[i] == it[i]['corrected'] for i in known])), 1)
    r['all views vs released'] = round(100 * float(np.mean([pred[i] == it[i]['released'] for i in range(len(it))])), 1)
    r['laterals vs corrected (true side)'] = round(100 * float(np.mean([pred[i] == it[i]['corrected'] for i in lat])), 1)
    r['laterals vs released names'] = round(100 * float(np.mean([pred[i] == it[i]['released'] for i in lat])), 1)
    r['non-lateral views'] = round(100 * float(np.mean([pred[i] == it[i]['corrected'] for i in known if it[i]['view'] not in ('Left', 'Right')])), 1)
    r['mirror test: flipped lateral predicted as the other side'] = round(100 * float(np.mean([pf[i] == FLIP[pred[i]] for i in lat])), 1)
    unk = [i for i, x in enumerate(it) if x['corrected'] is None]
    r['unknown photos in test'] = len(unk); r['unknown: predicted side matches released name'] = round(100 * float(np.mean([pred[i] == it[i]['released'] for i in unk])), 1) if unk else None
    r['n test photos'] = len(it); r['n test laterals with known side'] = len(lat)
    OUT[run] = r; print(run, json.dumps(r, indent=1))
json.dump(OUT, open('study/v27_overnight/viewcls_results.json', 'w'), indent=1)
