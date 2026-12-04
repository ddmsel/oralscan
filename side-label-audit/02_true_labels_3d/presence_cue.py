# Tooth-presence cue (prompted by the blinded review: decisive calls rested on missing / unerupted / extra teeth).
# Reference per side: which (jaw, type) teeth exist, from (a) the 3D scan segmentation, (b) the frontal photo's FDI masks
# (types 1-4 only; premolar 2 and molars are often hidden in the frontal). Photo: which (jaw, type) appear in the lateral
# (types from the IOP masks; quadrant digits ignored). Score per photo = matches with the right side - matches with the
# left side over keys where the two sides differ. Patient score = Left-file score - Right-file score (> 0: swapped).
# Truth for evaluation: the label file (swapped / correct as is); controls = another patient's reference.
import json, glob, os, csv, collections, numpy as np
C2I = json.load(open('study/v15_scans/case_to_iop_v2.json')); SH = 'iop_v2/shadow/IOP-Compass'
LAB = {}
for r in csv.DictReader(open('study/v15_scans/iop_compass_v2_side_labels.csv')): LAB.setdefault(int(r['patient_v2']), r['label'])
def photo(p2, v, types):
    try: js = json.load(open(f'{SH}/Patient_{p2}/IOP_{v}_{p2}.json'))['teeth']
    except FileNotFoundError: return None
    s = set()
    for t in js:
        f = int(t['FDI_NUM'])
        if f // 10 in (1, 2, 3, 4) and f % 10 in types and t['pixel_area'] > 2000: s.add(('U' if f // 10 in (1, 2) else 'L', f % 10))
    return s
def scan_ref(c):
    d = np.load(f'study/v15_scans/seg2/{c}.npz'); out = {}
    for side, qu, ql in (('right', 1, 4), ('left', 2, 3)):
        s = set()
        for jaw, lab, q in (('U', d['upper_lab'], qu), ('L', d['lower_lab'], ql)):
            for t in range(1, 8):
                if (lab == q * 10 + t).sum() > 300: s.add((jaw, t))
        out[side] = s
    return out
def frontal_ref(p2):
    try: js = json.load(open(f'{SH}/Patient_{p2}/IOP_Center_{p2}.json'))['teeth']
    except FileNotFoundError: return None
    out = {'right': set(), 'left': set()}
    for t in js:
        f = int(t['FDI_NUM']); q, k = f // 10, f % 10
        if q in (1, 2, 3, 4) and 1 <= k <= 4 and t['pixel_area'] > 1500: out['right' if q in (1, 4) else 'left'].add(('U' if q in (1, 2) else 'L', k))
    return out
def score(ref, ph, types):
    keys = {(j, t) for j in 'UL' for t in types} - {(j, t) for j in 'UL' for t in (1, 2)}   # incisors: both sides visible in a lateral
    diff = [k for k in keys if (k in ref['right']) != (k in ref['left'])]
    if not diff: return None
    return sum((k in ph) == (k in ref['right']) for k in diff) - sum((k in ph) == (k in ref['left']) for k in diff)
def run(name, refs, types):
    pts = sorted(refs); rng = np.random.default_rng(0); perm = dict(zip(pts, rng.permutation(pts))); S = []; Cs = []
    for p in pts:
        a, b = photo(p, 'Left', types), photo(p, 'Right', types)
        if a is None or b is None or refs[p] is None: continue
        sa, sb = score(refs[p], a, types), score(refs[p], b, types)
        if sa is None: continue
        S.append((p, sa - sb)); q = perm[p]
        if refs.get(q) is not None:
            ca, cb = score(refs[q], a, types), score(refs[q], b, types)
            if ca is not None: Cs.append(ca - cb)
    s = np.array([x[1] for x in S]); cs = np.array(Cs); tr = np.array([1 if LAB.get(p) != 'correct as is' else -1 for p, _ in S])
    nz = s != 0
    print(f'{name}: patients with a one-sided presence difference {len(s)}, informative (score != 0) {nz.sum()}, '
          f'agree with labels {100 * np.mean(np.sign(s[nz]) == tr[nz]):.1f}%, swapped share {100 * np.mean(s[nz] > 0):.1f}% vs control {100 * np.mean(cs[cs != 0] > 0):.1f}% (n {int((cs != 0).sum())})')
    return dict(S)
cases = [os.path.basename(f)[:-4] for f in glob.glob('study/v15_scans/seg2/*.npz') if os.path.getsize(f) > 0 and os.path.basename(f)[:-4] in C2I]
SCAN = run('scan reference', {C2I[c]: scan_ref(c) for c in cases}, range(1, 8))
FRONT = run('frontal-photo reference (no scan needed)', {p: frontal_ref(p) for p in LAB}, range(1, 5))
json.dump(dict(scan={str(k): v for k, v in SCAN.items()}, frontal={str(k): v for k, v in FRONT.items()}), open('study/v15_scans/presence_cue.json', 'w'))
R = json.load(open('study/v15_scans/recalib.json'))['rows']; unk = {r['v2'] for r in R if r['lab_new'] != 'swapped'}
print('unresolved 49 with a presence call: scan', {p: v for p, v in SCAN.items() if p in unk and v != 0}, '| frontal', {p: v for p, v in FRONT.items() if p in unk and v != 0})
