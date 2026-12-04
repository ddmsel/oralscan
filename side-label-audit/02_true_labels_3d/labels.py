# Per-photo side labels for IOP-Compass v2: swapped / correct as is / unknown, with evidence columns.
# Patient posterior: prior 0.5% not reversed (audit mixture estimate); combined Z from combine.py (scan fit, bite match,
# audit) where a scan exists, else the audit alone; likelihood ratio from the empirical density of Z vs its mirror.
# Patient label: swapped if P(as released) < 1%, as released if > 50%, else unknown. Photo label = patient label, except
# (a) David's 7 hand-confirmed exceptions -> correct as is (69 and 259 flagged: clinician reports lean the other way);
# (b) a photo whose own audit score points strongly to "as released" (z >= 2) inside a swapped patient -> unknown.
import json, csv, collections, numpy as np
C = json.load(open('study/v15_scans/recalib.json'))['rows']; byv2 = {r['v2']: r for r in C}
PN = json.load(open('study/v15_scans/pnp_match5.json'))
EX = json.load(open('study/v15_scans/exif.json')); LK = json.load(open('study/v15_scans/link_photos.json'))
MIR = {o['m']: EX.get(o['f'], {}).get('orient') for o in LK if 'm' in o and o['s'] > 0.98}
AU = {int(k): v for k, v in json.load(open('study/v14_v2/v3/audit_v3_results.json'))['patients'].items()}
M = {int(k): v for k, v in json.load(open('study/v14_v2/v1_v2_compare.json'))['map_v2_to_v1'].items()}
PH = {(o['patient'], o['view']): o.get('z_null') for o in json.load(open('study/v14_v2/D/side_audit_no265.json')) if o.get('n')}
I2C = {v: k for k, v in json.load(open('study/v15_scans/case_to_iop_v2.json')).items()}
CONF = {118, 481, 899, 69, 259, 210, 711}; DISP = {69, 259}; prior = 0.005
def dens(arr):
    a = np.array(arr); bw = 1.06 * a.std() * len(a) ** -0.2; return lambda z: float(np.mean(np.exp(-0.5 * ((z - a) / bw) ** 2)))
fZ = dens([r['Z'] for r in C]); fA = dens([v['toward_reversal'] for v in AU.values()])
post = lambda z, f: prior * f(-z) / (prior * f(-z) + (1 - prior) * f(z))
rows = []
for p2 in sorted(set(M) | set(AU)):
    if p2 not in AU: continue
    a = AU[p2]; r = byv2.get(p2); p1 = M.get(p2)
    if r: Z, src, pa = r['Z'], 'audit+scan', r['p_new']
    else: Z, src, pa = a['toward_reversal'], 'audit only', post(a['toward_reversal'], fA)
    plab = 'swapped' if pa < 0.01 else 'correct as is' if pa > 0.5 else 'unknown'
    for view in ('Left', 'Right'):
        z = PH.get((p1, view)); lab = plab; note = []
        if p2 in CONF: lab = 'correct as is'; note.append('hand-confirmed exception' + ('; clinician reports lean swapped' if p2 in DISP else ''))
        elif lab == 'swapped' and z is not None and z >= 2: lab = 'unknown'; note.append('this photo alone looks as released (audit z >= 2)')
        if a['flags']: note.append('flags: ' + '; '.join(a['flags']))
        o_ = MIR.get(f'IOP_{view}_{p2}')
        if o_ in (2, 4, 5, 7): note.append(f'camera metadata marks this photo mirrored (EXIF orientation {o_})')
        pk = PN.get(f'{p2}|{view}')
        if r and pk and min(pk['er'], pk['el']) > 0.4: note.append('camera fit to scan failed for this photo')
        rows.append(dict(patient_v2=p2, file=f'IOP_{view}_{p2}', released_label=view, label=lab,
                         corrected_view=('Right' if view == 'Left' else 'Left') if lab == 'swapped' else (view if lab == 'correct as is' else ''),
                         p_as_released=round(pa, 4), evidence=src, Z=round(Z, 2), audit_strength=round(a['toward_reversal'], 2), audit_category=a['category'],
                         photo_audit_z=None if z is None else round(z, 2), scan_fit=round(r['e1q'], 3) if r and r.get('e1q') is not None else None, scan_LR_as_released=round(r['lr_scan'], 3) if r and r.get('lr_scan') is not None else None,
                         bite_match_z=round(r['z2'], 2) if r and r.get('z2') is not None else None, bite2text_case=I2C.get(p2, ''), notes=' | '.join(note)))
with open('study/v15_scans/iop_compass_v2_side_labels.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
cnt = collections.Counter(r['label'] for r in rows); pat = collections.Counter(r['evidence'] for r in rows[::2])
print('photos', len(rows), dict(cnt), '| patients by evidence', dict(pat))
print('patients by label', dict(collections.Counter((rows[i]['label'], rows[i + 1]['label']) for i in range(0, len(rows), 2))))
