# Figure 1 rebuilt with the fine-tuned DINOv2 audit (study/v24_fig/occl_ft.py maps), v2 patients 798 (A) and 277 (B).
import pickle, json, numpy as np, cv2
U = '/mnt/user-data/uploads/Documents/OralScan/work'
pre = open('fig2.py').read().split('EX=[')[0]
pre = pre.replace("SH=W+'/iop/shadow/IOP-Compass'", "SH=W+'/iop_v2/shadow/IOP-Compass'").replace("res=pickle.load(open('occl.pkl','rb'))", "res={}")
pre = pre.replace("PC=json.load(open(W+'/study/v13/side_photo_calib.json')); X=json.load(open(W+'/study/v13/side_xai.json'))", "PC=None; X={}")
pre = pre.replace("/iop/out/full/", "/iop_v2/out/full/")
exec(pre)
CAL = json.load(open(U + '/study/v24_fig/calib_ft.json'))
def pphoto(z):
    a = abs(z); k = '0-1' if a < 1 else '1-2' if a < 2 else '2-3' if a < 3 else '3-99'; v = CAL['photo'][k]['correct']; return f'{round(v)}%'
O = pickle.load(open(U + '/study/v24_fig/occl_ft.pkl', 'rb'))
for p in (798, 277):
    for v in ('Left', 'Right'):
        res[(p, v)] = {'img': cv2.imread(f'{U}/iop_v2/out/full/IOP-Compass__Patient_{p}__IOP_{v}_{p}.jpg'), 'teeth': {}}
        for k, t in O.items():
            if k[0] == p and k[1] == v and k[2] != 'z':
                res[(p, v)]['teeth'][k[2]] = dict(H=t['H'], m=t['m'], box=t['box'], dino=t['anat'], col=np.array([t['shade']]))
        X[f'{p}_{v}'] = {'z': O[(p, v, 'z')]}
src = open('fig3.py').read().split("PATS=")[1]
src = "PATS=" + src
src = src.replace("[(221,'A'),(115,'B')]", "[(798,'A'),(277,'B')]")
src = src.replace("ORIENT={(221,'Left'):'right',(221,'Right'):'left',(115,'Left'):'right',(115,'Right'):'left'}", "ORIENT={(798,'Left'):'right',(798,'Right'):'left',(277,'Left'):'right',(277,'Right'):'left'}")
src = src.replace("if p==115 and v=='Right'", "if p==277 and v=='Right'").replace("if p==115:", "if p==277:")
src = src.replace("""    z=abs(sum(zs))/np.sqrt(2)
    return '>99%' if z>=3 else '96%' if z>=2 else '94%' if z>=1 else '81%'""", """    z=abs(sum(zs))/np.sqrt(2)
    return '>99%' if z>=1 else f"{round(CAL['patient']['0-1']['correct'])}%\"""")
src = src.replace("d.text((24,18),'Audit result',", "d.text((24,18),'Audit result (fine-tuned model)',")
src = src.replace("o=stack(blocks,None); o.save('fig1_patient.png')", "o=stack(blocks,None); o.save('fig1_ft.png')").replace("o.save('figS1_shade.png')", "o.save('figS1_ft.png')")
assert "798" in src and "fig1_ft" in src
exec(src)
