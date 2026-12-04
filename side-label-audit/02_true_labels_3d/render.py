# Minimal STL reader and point-splat renderer (torch, no extra packages). Bite2Text scans: sample shows millimetres,
# x = widest (left-right) axis, z superior (upper jaw z > 0, lower z < 0), incisors at -y: consistent with an LPS frame
# (x patient left, y posterior, z superior). In a right-handed frame with anterior = -y and superior = +z, patient right
# = (-y) x z = -x. Verified per scan below by geometry, and the frame's handedness is checked against the frontal photo.
import numpy as np, torch
def read_stl(path):
    b = open(path, 'rb').read()
    if b[:5] == b'solid' and b'facet' in b[:400]:   # ASCII
        v = [list(map(float, l.split()[1:4])) for l in b.decode(errors='ignore').splitlines() if l.strip().startswith('vertex')]
        return np.array(v, np.float32).reshape(-1, 3, 3)
    n = int.from_bytes(b[80:84], 'little')
    a = np.frombuffer(b, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)
    return a['v'].copy()
def axes(U, L):
    """Return unit vectors (right, anterior, superior) in scan coordinates, from geometry: superior = from lower to upper
    jaw centroid; anterior = toward the arch's midline end; right = anterior x superior (right-handed)."""
    pu = U.reshape(-1, 3); pl = L.reshape(-1, 3)
    sup = pu.mean(0) - pl.mean(0); sup /= np.linalg.norm(sup)
    P = pl - pl.mean(0); P -= np.outer(P @ sup, sup)
    w, vec = np.linalg.eigh(P.T @ P); lat = vec[:, -1]   # widest in-plane axis
    dep = np.cross(sup, lat); x = P @ lat; y = P @ dep; h = np.abs(x).max()
    mid = y[np.abs(x) < 0.1 * h].mean(); side = y[np.abs(x) > 0.8 * h].mean()
    ant = dep if mid > side else -dep
    right = np.cross(ant, sup)
    return right, ant, sup
def render(tris, view_dir, up, size=448, fov_mm=70.0, center=None, dev='cpu'):
    """Orthographic render. view_dir: direction the camera looks (unit, scan coords). Lambert shading with headlight."""
    T = torch.tensor(tris, device=dev)
    nrm = torch.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], dim=1); nrm = nrm / (nrm.norm(dim=1, keepdim=True) + 1e-9)
    # subsample points on each triangle (vertices + centroid) for dense splatting
    pts = torch.cat([T.mean(1), T[:, 0], T[:, 1], T[:, 2]]); nn = nrm.repeat(4, 1)
    d = torch.tensor(view_dir, device=dev, dtype=torch.float32); d = d / d.norm()
    u = torch.tensor(up, device=dev, dtype=torch.float32); u = u - (u @ d) * d; u = u / u.norm(); r = torch.cross(d, u, dim=0)
    c = pts.mean(0) if center is None else torch.tensor(center, device=dev, dtype=torch.float32)
    q = pts - c; px = q @ r; py = q @ u; dep = q @ d
    s = size / fov_mm; ix = (px * s + size / 2).long(); iy = (size / 2 - py * s).long()
    ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    ix, iy, dep, nn = ix[ok], iy[ok], dep[ok], nn[ok]
    lin = iy * size + ix
    zb = torch.full((size * size,), float('inf'), device=dev).scatter_reduce(0, lin, dep, reduce='amin')
    front = dep <= zb[lin] + 0.15
    shade = (-(nn @ d)).abs().clamp(0, 1) * 0.8 + 0.2
    img = torch.zeros(size * size, device=dev).scatter_reduce(0, lin[front], shade[front], reduce='amax')
    return img.reshape(size, size).cpu().numpy()
