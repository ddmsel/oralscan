# Compare IOP-Compass v1 (iop/shadow) with v2 (zip): patient mapping, removed patients, annotation changes.
import zipfile, json, os, hashlib, struct, collections, sys
Z = zipfile.ZipFile(os.path.expanduser(sys.argv[1])); SH = 'iop/shadow/IOP-Compass'; VIEWS = ('Center', 'Left', 'Right', 'Upper', 'Down')
def geo(js):   # geometry-only key: sorted polygon point lists, ignoring labels
    return hashlib.sha1(json.dumps(sorted(json.dumps(t['contours']) for t in js['teeth'])).encode()).hexdigest()
def full(js): return hashlib.sha1(json.dumps(js, sort_keys=True).encode()).hexdigest()
v1 = {}; v2 = {}
for d in os.listdir(SH):
    p = int(d.split('_')[1])
    for v in VIEWS:
        f = f'{SH}/{d}/IOP_{v}_{p}.json'
        if os.path.exists(f): js = json.load(open(f)); W, H = struct.unpack('>II', open(f'{SH}/{d}/IOP_{v}_{p}.png', 'rb').read(24)[16:24]); v1[(p, v)] = (js, W, H)
names = Z.namelist()
for n in names:
    if n.endswith('.json'):
        p = int(n.split('/')[1].split('_')[1]); v = n.rsplit('/', 1)[1].split('_')[1]
        js = json.loads(Z.read(n)); W, H = struct.unpack('>II', Z.open(n[:-5] + '.png').read(24)[16:24]); v2[(p, v)] = (js, W, H)
print('v1 photos', len(v1), 'v2 photos', len(v2))
g1 = collections.defaultdict(list); [g1[(v, geo(js))].append(p) for (p, v), (js, W, H) in v1.items()]
# map v2 patient -> v1 patient by geometry of all 5 views (majority)
M = {}; amb = []
for p2 in sorted({p for p, v in v2}):
    c = collections.Counter()
    for v in VIEWS:
        if (p2, v) in v2:
            for p1 in g1.get((v, geo(v2[(p2, v)][0])), []): c[p1] += 1
    if c: best, k = c.most_common(1)[0]; M[p2] = (best, k)
    else: amb.append(p2)
v1p = {p for p, v in v1}; used = collections.Counter(b for b, k in M.values())
print('mapped', len(M), 'unmapped v2', amb, 'v1 used twice', [p for p, n in used.items() if n > 1])
print('views matched per patient', collections.Counter(k for b, k in M.values()))
removed = sorted(v1p - set(used)); print('v1 patients not in v2', removed)
same_num = sum(1 for p2, (p1, k) in M.items() if p1 == p2); print('same number in both', same_num)
# annotation changes for matched photos
ch = collections.Counter(); ex = collections.defaultdict(list); keys1 = collections.Counter(); keys2 = collections.Counter()
for p2, (p1, k) in M.items():
    for v in VIEWS:
        if (p2, v) not in v2 or (p1, v) not in v1: ch['view missing'] += 1; continue
        a, W1, H1 = v1[(p1, v)]; b, W2, H2 = v2[(p2, v)]
        keys1.update(a.keys()); keys2.update(b.keys())
        if (W1, H1) != (W2, H2): ch['image size'] += 1; ex['image size'].append((p1, p2, v))
        if full(a) == full(b): ch['identical'] += 1; continue
        A = sorted((int(t['FDI_NUM']), json.dumps(t['contours'])) for t in a['teeth']); B = sorted((int(t['FDI_NUM']), json.dumps(t['contours'])) for t in b['teeth'])
        if len(a['teeth']) != len(b['teeth']): ch['tooth count'] += 1; ex['tooth count'].append((p1, p2, v, len(a['teeth']), len(b['teeth'])))
        if geo(a) != geo(b): ch['polygon geometry'] += 1; ex['polygon geometry'].append((p1, p2, v))
        ga = {json.dumps(t['contours']): int(t['FDI_NUM']) for t in a['teeth']}; gb = {json.dumps(t['contours']): int(t['FDI_NUM']) for t in b['teeth']}
        diff = [(ga[c], gb[c]) for c in ga if c in gb and ga[c] != gb[c]]
        if diff:
            q = collections.Counter((x // 10, y // 10) for x, y in diff)
            kind = 'quadrant swap' if all(x // 10 != y // 10 and x % 10 == y % 10 for x, y in diff) else 'FDI renumbered'
            ch[f'FDI {kind} ({v in ("Left","Right") and "lateral" or v})'] += 1; ex[f'FDI {kind}'].append((p1, p2, v, sorted(q.items())[:4]))
        if geo(a) == geo(b) and not diff and len(a['teeth']) == len(b['teeth']): ch['other field change'] += 1; ex['other'].append((p1, p2, v))
print('changes', dict(ch)); print('json keys v1', dict(keys1)); print('json keys v2', dict(keys2))
for k, l in ex.items(): print(k, len(l), l[:6])
json.dump(dict(map_v2_to_v1={p2: p1 for p2, (p1, k) in M.items()}, removed_v1=removed, changes=dict(ch), examples={k: l[:50] for k, l in ex.items()}), open('study/v14_v2/v1_v2_compare.json', 'w'), indent=1, default=str)
