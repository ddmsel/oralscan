import glob, hashlib, cv2, numpy as np, collections, json, re
fs=sorted(glob.glob('iop_v2/out/full/IOP-Compass__Patient_*__IOP_*.jpg'))
md5=collections.defaultdict(list); H=[]; names=[]
def dh(img):
    g=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(17,16),interpolation=cv2.INTER_AREA)
    return np.packbits((g[:,1:]>g[:,:-1]).flatten())
for f in fs:
    b=open(f,'rb').read(); md5[hashlib.md5(b).hexdigest()].append(f)
    img=cv2.imread(f); H.append((dh(img),dh(img[:,::-1]))); names.append(re.search(r'Patient_(\d+)__IOP_(\w+)_',f).groups())
print('files',len(fs),'exact dup groups',sum(1 for v in md5.values() if len(v)>1))
for v in md5.values():
    if len(v)>1: print('EXACT',[x.split('__',1)[1] for x in v])
A=np.stack([h[0] for h in H]); B=np.stack([h[1] for h in H])
popc=np.array([bin(i).count('1') for i in range(256)],np.uint8)
def ham(X,Y): return popc[np.bitwise_xor(X[:,None,:],Y[None,:,:])].sum(-1)
res=[]
for i in range(0,len(fs),500):
    d=ham(A[i:i+500],A); df=ham(A[i:i+500],B)
    for a in range(d.shape[0]):
        ia=i+a
        for j in np.where(d[a]<=8)[0]:
            if j>ia: res.append(('same',names[ia],names[j],int(d[a,j])))
        for j in np.where(df[a]<=8)[0]:
            if j>ia: res.append(('mirrored',names[ia],names[j],int(df[a,j])))
print('near-duplicate pairs',len(res))
for r in sorted(res,key=lambda r:r[3])[:60]: print(r)
json.dump(res,open('study/v14_v2/dup_pairs_v2.json','w'))
