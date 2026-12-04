# ToothGroupNetwork (tgnet_fps + tgnet_bdl) inference without CUDA or open3d. Mesh handling with numpy/trimesh.
# Usage: run_tgn.py <ckpt_dir> <out_dir> <mesh files...>   (mesh: .stl/.obj; must be in the Teeth3DS frame:
# y toward the back, z the same direction for both jaws; Bite2Text sample frame matches: x left, y posterior, z up)
import sys, os, types, json, time, numpy as np, torch
DEV = os.environ.get('DEV', 'mps' if torch.backends.mps.is_available() else 'cpu')
torch.Tensor.cuda = lambda self, *a, **k: self.to(DEV)
torch.nn.Module.cuda = lambda self, *a, **k: self.to(DEV)
_load = torch.load; torch.load = lambda f, *a, **k: _load(f, map_location='cpu', weights_only=False)
sys.modules.setdefault('open3d', types.ModuleType('open3d'))   # not used on this path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trimesh
from inference_pipelines.inference_pipeline_maker import make_inference_pipeline
import inference_pipelines.inference_pipeline_tgn as ipt
class _V:   # tiny stand-in for open3d mesh attributes used by the pipeline
    pass
def load_mesh(path):
    m = trimesh.load(path, process=False, force='mesh'); m.merge_vertices(); return m
def subdivide(m): v, f = trimesh.remesh.subdivide(m.vertices, m.faces); return trimesh.Trimesh(v, f, process=False)
def call(self, path, max_fps_input=int(os.environ.get('FPS_IN', 80000))):
    gu = ipt.gu; mesh = load_mesh(path)
    vertices = np.array(mesh.vertices, dtype=np.float64)
    vertices -= vertices.mean(0)
    vertices = ((vertices - np.min(vertices[:, 1])) / (np.max(vertices[:, 1]) - np.min(vertices[:, 1]))) * self.scaler - self.shifter
    mesh = trimesh.Trimesh(vertices, mesh.faces, process=False)
    org_feats = np.concatenate([np.array(mesh.vertices), np.array(mesh.vertex_normals)], 1)
    if len(mesh.vertices) < 24000:
        mesh = subdivide(mesh); bdl_feats = np.concatenate([np.array(mesh.vertices), np.array(mesh.vertex_normals)], 1)
    else: bdl_feats = org_feats.copy()
    allv = np.concatenate([np.array(mesh.vertices), np.array(mesh.vertex_normals)], 1)
    src = allv if len(allv) <= max_fps_input else allv[np.random.default_rng(0).choice(len(allv), max_fps_input, replace=False)]
    sampled_feats = gu.resample_pcd([src.copy()], 24000, 'fps')[0]
    return _rest(self, sampled_feats, bdl_feats, org_feats)
# reuse the original body after sampling: exec the original __call__ source from the sampling line onward
import inspect, textwrap
_src = textwrap.dedent(inspect.getsource(ipt.InferencePipeLine.__call__))
_i = _src.index('input_cuda_feats'); _i = _src.rindex('\n', 0, _i) + 1; _body = textwrap.dedent(_src[_i:])
exec('def _rest(self, sampled_feats, bdl_feats, org_feats):\n    DEBUG=False\n    n_vertices=org_feats.shape[0]\n    import numpy as np\n    from sklearn.neighbors import KDTree\n    from sklearn.decomposition import PCA\n    import gen_utils as gu\n' + textwrap.indent(_body, '    '), ipt.__dict__)
_rest = ipt.__dict__['_rest']
ipt.InferencePipeLine.__call__ = call
if __name__ == '__main__':
    ck, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    pipe = make_inference_pipeline('tgnet', [os.path.join(ck, 'tgnet_fps.h5'), os.path.join(ck, 'tgnet_bdl.h5')])
    for f in sys.argv[3:]:
        t = time.time(); r = pipe(f)
        if 'lower' in os.path.basename(f).lower(): r['sem'][r['sem'] > 0] += 20
        name = os.path.basename(f).rsplit('.', 1)[0]
        json.dump({k: (np.asarray(v).reshape(-1).astype(int).tolist()) for k, v in r.items() if k in ('sem', 'ins')}, open(os.path.join(out, name + '.json'), 'w'))
        print(name, 'labels', sorted(set(np.asarray(r['sem']).reshape(-1).astype(int).tolist())), round(time.time() - t, 1), 's', flush=True)
