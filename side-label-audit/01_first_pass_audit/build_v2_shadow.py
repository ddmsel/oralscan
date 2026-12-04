# v2 working copy, built like the v1 one: annotation JSONs plus the first 64 bytes of each PNG (header, for image size)
# under iop_v2/shadow, and 1,024-px (long side) JPEGs under iop_v2/out/full, read straight from the zip (v2 numbers).
# Usage: build_v2_shadow.py START END  (index range into the sorted v2 patient list)
import zipfile, os, sys, numpy as np, cv2
Z = zipfile.ZipFile(os.path.expanduser('~/Downloads/IOP-Compass-v2.zip'))
P = sorted({int(n.split('/')[1].split('_')[1]) for n in Z.namelist() if n.count('/') >= 2 and n.split('/')[1]})
a, b = int(sys.argv[1]), int(sys.argv[2])
for p in P[a:b]:
    d = f'iop_v2/shadow/IOP-Compass/Patient_{p}'; os.makedirs(d, exist_ok=True)
    for v in ('Center', 'Left', 'Right', 'Upper', 'Down'):
        base = f'IOP-Compass-v2/Patient_{p}/IOP_{v}_{p}'
        open(f'{d}/IOP_{v}_{p}.json', 'wb').write(Z.read(base + '.json'))
        raw = Z.read(base + '.png'); open(f'{d}/IOP_{v}_{p}.png', 'wb').write(raw[:64])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR); h, w = img.shape[:2]; s = 1024 / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f'iop_v2/out/full/IOP-Compass__Patient_{p}__IOP_{v}_{p}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(p, flush=True)
